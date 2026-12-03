import json
import math
import os
import sqlite3
from datetime import datetime, timezone
import requests
from google import genai
from dotenv import load_dotenv
from google.genai import types

DB_PATH = "agent_memory.db"
USER_AGENT = "RouteWeatherAgent/1.0"

load_dotenv()
# ---------------------------------------------------------------------------
# 1. SQLite Long-Term Memory Store
# ---------------------------------------------------------------------------
class MemoryStore:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS user_memories (
                    user_id TEXT NOT NULL,
                    memory_key TEXT NOT NULL,
                    memory_value TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, memory_key)
                )
            """)

    def upsert_memory(self, user_id: str, key: str, value: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_memories (user_id, memory_key, memory_value, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, memory_key) DO UPDATE SET
                    memory_value = excluded.memory_value,
                    updated_at = excluded.updated_at
                """,
                (user_id, key.lower().strip(), value.strip(), now),
            )

    def get_all_memories(self, user_id: str) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT memory_key, memory_value FROM user_memories WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        return {k: v for k, v in rows}


# ---------------------------------------------------------------------------
# 2. Geographic & Route Weather Helpers
# ---------------------------------------------------------------------------
WMO_RAIN_CODES = {
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def _geocode_city(city: str) -> dict:
    resp = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "en", "format": "json"},
        timeout=10,
    )
    resp.raise_for_status()
    results = resp.json().get("results")
    if not results:
        raise ValueError(f"Could not find location: '{city}'")
    return results[0]


def _reverse_geocode(lat: float, lon: float) -> str:
    """Resolves a lat/lon waypoint along the route to a readable city/town name."""
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"lat": lat, "lon": lon, "format": "json", "zoom": 10},
            headers={"User-Agent": USER_AGENT},
            timeout=8,
        )
        resp.raise_for_status()
        addr = resp.json().get("address", {})
        return (
            addr.get("city")
            or addr.get("town")
            or addr.get("municipality")
            or addr.get("county")
            or f"({lat:.2f}, {lon:.2f})"
        )
    except requests.RequestException:
        return f"({lat:.2f}, {lon:.2f})"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _point_weather(lat: float, lon: float) -> dict:
    resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,precipitation,rain,showers,weather_code,wind_speed_10m",
            "hourly": "precipitation_probability,precipitation",
            "forecast_hours": 6,
        },
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json()
    curr = data.get("current", {})
    hourly = data.get("hourly", {})

    code = curr.get("weather_code", 0)
    rain_mm = (curr.get("rain") or 0.0) + (curr.get("showers") or 0.0)
    probs = hourly.get("precipitation_probability", [])[:6]
    max_prob_next_6h = max(probs) if probs else 0

    is_raining_now = (code in WMO_RAIN_CODES) or (rain_mm > 0)

    return {
        "is_raining_now": is_raining_now,
        "condition": WMO_RAIN_CODES.get(code, f"Dry / Clear-Cloudy (WMO {code})"),
        "current_rain_mm": rain_mm,
        "max_rain_prob_next_6h_pct": max_prob_next_6h,
        "temp_c": curr.get("temperature_2m"),
        "wind_kmh": curr.get("wind_speed_10m"),
    }


def check_route_rain(origin: str, destination: str, max_waypoints: int = 6) -> str:
    """
    Computes the driving route between origin and destination, identifies intermediate
    cities along the route, and checks live rain and 6-hour rain probability at each stop.
    """
    try:
        start = _geocode_city(origin)
        end = _geocode_city(destination)

        # Fetch road geometry from OSRM (lon,lat order)
        osrm_url = (
            f"https://router.project-osrm.org/route/v1/driving/"
            f"{start['longitude']},{start['latitude']};{end['longitude']},{end['latitude']}"
        )
        route_resp = requests.get(
            osrm_url,
            params={"overview": "simplified", "geometries": "geojson"},
            timeout=12,
        )
        route_resp.raise_for_status()
        route_data = route_resp.json()

        if route_data.get("code") != "Ok" or not route_data.get("routes"):
            # Fallback to straight-line interpolation if no road route exists (e.g., islands)
            coords = [
                [
                    start["longitude"] + (end["longitude"] - start["longitude"]) * (i / (max_waypoints - 1)),
                    start["latitude"] + (end["latitude"] - start["latitude"]) * (i / (max_waypoints - 1)),
                ]
                for i in range(max_waypoints)
            ]
            distance_km = round(
                _haversine_km(start["latitude"], start["longitude"], end["latitude"], end["longitude"]),
                1,
            )
            routing_note = "Direct great-circle path (no continuous road route found)."
        else:
            primary_route = route_data["routes"][0]
            coords = primary_route["geometry"]["coordinates"]  # [[lon, lat], ...]
            distance_km = round(primary_route["distance"] / 1000.0, 1)
            routing_note = "Primary driving route via OSRM."

        # Sample evenly spaced indices from origin to destination
        total_pts = len(coords)
        sample_count = min(max_waypoints, max(2, int(distance_km // 65) + 2))
        indices = [round(i * (total_pts - 1) / (sample_count - 1)) for i in range(sample_count)]
        # Deduplicate while preserving order
        indices = list(dict.fromkeys(indices))

        checkpoints = []
        seen_names = set()

        for idx_pos, coord_idx in enumerate(indices):
            lon, lat = coords[coord_idx]
            if idx_pos == 0:
                place_name = f"{start['name']} (Origin)"
            elif idx_pos == len(indices) - 1:
                place_name = f"{end['name']} (Destination)"
            else:
                raw_name = _reverse_geocode(lat, lon)
                if raw_name in seen_names:
                    continue
                place_name = raw_name

            seen_names.add(place_name.replace(" (Origin)", "").replace(" (Destination)", ""))
            weather = _point_weather(lat, lon)
            checkpoints.append({
                "stop_order": len(checkpoints) + 1,
                "city": place_name,
                "coordinates": {"lat": round(lat, 4), "lon": round(lon, 4)},
                **weather,
            })

        any_rain_now = any(cp["is_raining_now"] for cp in checkpoints)
        rainy_stops = [cp["city"] for cp in checkpoints if cp["is_raining_now"] or cp["max_rain_prob_next_6h_pct"] >= 50]

        return json.dumps({
            "origin": f"{start['name']}, {start.get('country', '')}",
            "destination": f"{end['name']}, {end.get('country', '')}",
            "approx_distance_km": distance_km,
            "routing_note": routing_note,
            "rain_detected_along_route": any_rain_now,
            "cities_with_rain_or_high_risk": rainy_stops,
            "route_checkpoints": checkpoints,
        })

    except Exception as exc:
        return json.dumps({"error": f"Failed to analyze route weather: {exc}"})


# ---------------------------------------------------------------------------
# 3. Tool Wiring & Schemas
# ---------------------------------------------------------------------------
def make_memory_tools(store: MemoryStore, user_id: str):
    def save_user_preference(key: str, value: str) -> str:
        store.upsert_memory(user_id, key, value)
        return json.dumps({"status": "saved", "key": key, "value": value})

    def recall_user_preferences() -> str:
        return json.dumps({"user_id": user_id, "saved_preferences": store.get_all_memories(user_id)})

    return {
        "save_user_preference": save_user_preference,
        "recall_user_preferences": recall_user_preferences,
    }


TOOL_SCHEMAS = [
    {
        "type": "function",
        "name": "check_route_rain",
        "description": (
            "Automatically finds the travel route and intermediate cities between an origin city "
            "and a destination city, then checks live rain and 6-hour rain probability for the origin, "
            "all intermediate cities, and the destination."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "origin": {
                    "type": "string",
                    "description": "Starting city, e.g., 'Makati' or 'Manila'.",
                },
                "destination": {
                    "type": "string",
                    "description": "Final destination city, e.g., 'Baguio' or 'Tagaytay'.",
                },
            },
            "required": ["origin", "destination"],
        },
    },
    {
        "type": "function",
        "name": "save_user_preference",
        "description": "Save a lasting user preference (e.g., vehicle type like motorcycle/car, temperature units, rain sensitivity).",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Short snake_case key, e.g., 'transport_mode'."},
                "value": {"type": "string", "description": "Preference detail, e.g., 'Rides a motorcycle'."},
            },
            "required": ["key", "value"],
        },
    },
    {
        "type": "function",
        "name": "recall_user_preferences",
        "description": "Retrieve all stored preferences for the current user.",
        "parameters": {"type": "object", "properties": {}},
    },
]


# ---------------------------------------------------------------------------
# 4. Agent Loop
# ---------------------------------------------------------------------------
def run_session(user_id: str, user_prompt: str, max_iterations: int = 8) -> str:
    '''Define a narrow, clear goal {user_prompt}'''
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client(
        http_options=types.HttpOptions(
            timeout=30_000  # 30 seconds in milliseconds (not seconds!)
        )
    )
    store = MemoryStore()
    existing_memories = store.get_all_memories(user_id)

    '''Add memory and human-in-the-loop guardrails'''
    memory_block = json.dumps(existing_memories, indent=2) if existing_memories else "None saved yet."

    '''Write clear system instructions'''
    system_instruction = (
        "You are a route-weather travel assistant.\n"
        "When a user asks about rain or weather while traveling from one city to another:\n"
        "1. Immediately call `check_route_rain(origin, destination)`—NEVER ask the user to list the cities in between.\n"
        "2. Report clearly whether it is raining now or likely to rain within the next 2 hours at the origin, "
        "each intermediate city discovered along the route, and the final destination.\n"
        "3. Highlight wet segments so the traveler knows where along the drive they will hit rain.\n"
        "4. If the user mentions lasting travel habits (e.g., rides a motorcycle, prefers Fahrenheit), call `save_user_preference`.\n"
        f"<known_user_preferences>\n{memory_block}\n</known_user_preferences>"
    )

    '''Create focused tools with strict schemas'''
    tool_registry = {
        "check_route_rain": check_route_rain,
        **make_memory_tools(store, user_id),
    }

    print(f"\n=== Session for user='{user_id}' ===")
    print(f"Loaded preferences: {existing_memories}")
    print(f"User: {user_prompt}\n")

    print(f"Interaction creating...\n")

    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        system_instruction=system_instruction,
        input=user_prompt,
        tools=TOOL_SCHEMAS,
    )

    print(f"Interaction created...\n")

    '''Build the Think-Act-Observe loop'''
    for step in range(1, max_iterations + 1):
        print(f"Iteration #{step}...\n")
        tool_calls = [s for s in interaction.steps if s.type == "function_call"]
        if not tool_calls:
            return interaction.output_text

        print(f"--- Iteration {step}: {len(tool_calls)} tool call(s) ---")
        tool_results = []

        for call in tool_calls:
            print(f"  -> {call.name}({call.arguments})")
            func = tool_registry.get(call.name)
            output = func(**call.arguments) if func else json.dumps({"error": "Unknown tool"})
            print(f"  <- {output}")

            tool_results.append({
                "type": "function_result",
                "name": call.name,
                "call_id": call.id,
                "result": [{"type": "text", "text": output}],
            })

        interaction = client.interactions.create(
            model="gemini-3.5-flash-lite",
            previous_interaction_id=interaction.id,
            tools=TOOL_SCHEMAS,
            input=tool_results,
        )

    return "Stopped: reached maximum reasoning iterations."


if __name__ == "__main__":
    USER = "enzo_01"

    # Example: Manila to Baguio automatically samples intermediate cities (e.g., Bulacan, Pampanga, Tarlac, Pangasinan)
    answer = run_session(
        USER,
        "I'm riding my motorcycle from Makati to Las Pinas right now. Will I hit any rain along the way?",
    )
    print(f"\nAgent:\n{answer}\n")