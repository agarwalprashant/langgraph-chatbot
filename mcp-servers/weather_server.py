"""A local stdio MCP server for current weather and today's forecast."""

from collections.abc import Callable

import requests
from mcp.server.fastmcp import FastMCP


mcp = FastMCP("Weather Server", log_level="WARNING")

WEATHER_DESCRIPTIONS = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
}


def fetch_weather(city: str, request_get: Callable = requests.get) -> dict:
    """Fetch weather data from Open-Meteo. Kept separate for deterministic tests."""
    try:
        location_response = request_get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=15,
        )
        location_response.raise_for_status()
        locations = location_response.json().get("results", [])
        if not locations:
            return {"error": f"No location was found for '{city}'."}

        location = locations[0]
        weather_response = request_get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "current": (
                    "temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "weather_code,wind_speed_10m"
                ),
                "daily": (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max"
                ),
                "timezone": "auto",
                "forecast_days": 1,
            },
            timeout=15,
        )
        weather_response.raise_for_status()
        weather = weather_response.json()
    except requests.RequestException as error:
        return {"error": f"Weather request failed: {error}"}

    current = weather["current"]
    daily = weather["daily"]
    weather_code = current["weather_code"]
    today_code = daily["weather_code"][0]
    return {
        "location": ", ".join(
            part
            for part in [location["name"], location.get("admin1"), location.get("country")]
            if part
        ),
        "observed_at": current["time"],
        "temperature_celsius": current["temperature_2m"],
        "feels_like_celsius": current["apparent_temperature"],
        "humidity_percent": current["relative_humidity_2m"],
        "wind_speed_kmh": current["wind_speed_10m"],
        "condition": WEATHER_DESCRIPTIONS.get(weather_code, f"Weather code {weather_code}"),
        "today": {
            "date": daily["time"][0],
            "condition": WEATHER_DESCRIPTIONS.get(today_code, f"Weather code {today_code}"),
            "min_celsius": daily["temperature_2m_min"][0],
            "max_celsius": daily["temperature_2m_max"][0],
            "precipitation_probability_percent": daily["precipitation_probability_max"][0],
        },
        "source": "Open-Meteo",
    }


@mcp.tool()
def get_weather(city: str) -> dict:
    """Get current weather and today's forecast for a city."""
    return fetch_weather(city)


if __name__ == "__main__":
    mcp.run(transport="stdio")
