import os

import requests
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv()

mcp = FastMCP("Weather MCP Server")

_REQUEST_TIMEOUT = 10

_WMO_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "slight snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "rain showers",
    81: "moderate rain showers",
    82: "heavy rain showers",
    95: "thunderstorm",
}


def _api_key() -> str:
    return (os.getenv("OPENWEATHER_API_KEY") or "").strip()


def _open_meteo_lookup(city: str) -> tuple[dict | None, dict | None]:
    """Keyless Open-Meteo fallback when OpenWeather key is unset or fails."""

    try:
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=_REQUEST_TIMEOUT,
        )
        if geo_resp.status_code != 200:
            return None, None
        results = (geo_resp.json() or {}).get("results") or []
        if not results:
            return None, None
        place = results[0]
        lat, lon = place["latitude"], place["longitude"]
        resolved_name = place.get("name") or city

        wx_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
                "hourly": "temperature_2m,weather_code",
                "forecast_days": 2,
                "timezone": "auto",
            },
            timeout=_REQUEST_TIMEOUT,
        )
        if wx_resp.status_code != 200:
            return None, None
        payload = wx_resp.json() or {}
        cur = payload.get("current") or {}
        current_out = {
            "city": resolved_name,
            "temperature_c": cur.get("temperature_2m"),
            "feels_like_c": cur.get("apparent_temperature"),
            "humidity": cur.get("relative_humidity_2m"),
            "condition": _WMO_CODES.get(cur.get("weather_code"), "clear"),
            "wind_speed": cur.get("wind_speed_10m"),
            "source": "open-meteo",
        }
        hourly = payload.get("hourly") or {}
        times = hourly.get("time") or []
        temps = hourly.get("temperature_2m") or []
        codes = hourly.get("weather_code") or []
        forecast_items = []
        for idx in range(0, min(len(times), 15), 3):
            forecast_items.append(
                {
                    "datetime": times[idx],
                    "temperature": temps[idx] if idx < len(temps) else None,
                    "weather": _WMO_CODES.get(codes[idx] if idx < len(codes) else None, "clear"),
                }
            )
            if len(forecast_items) >= 5:
                break
        forecast_out = {"city": resolved_name, "forecast": forecast_items, "source": "open-meteo"}
        return current_out, forecast_out
    except Exception:
        return None, None


@mcp.tool()
def get_current_weather(city: str):
    key = _api_key()
    if key:
        try:
            response = requests.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={"q": city, "appid": key, "units": "metric"},
                timeout=_REQUEST_TIMEOUT,
            )
            if response.status_code == 200:
                data = response.json()
                return {
                    "city": data["name"],
                    "temperature_c": data["main"]["temp"],
                    "feels_like_c": data["main"]["feels_like"],
                    "humidity": data["main"]["humidity"],
                    "condition": data["weather"][0]["description"],
                    "wind_speed": data["wind"]["speed"],
                }
        except Exception:
            pass

    fallback, _ = _open_meteo_lookup(city)
    if fallback is not None:
        return fallback
    return {"error": f"Weather data unavailable for {city}"}


@mcp.tool()
def get_forecast(city: str):
    key = _api_key()
    if key:
        try:
            response = requests.get(
                "https://api.openweathermap.org/data/2.5/forecast",
                params={"q": city, "appid": key, "units": "metric"},
                timeout=_REQUEST_TIMEOUT,
            )
            if response.status_code == 200:
                data = response.json()
                if "list" in data:
                    forecast = [
                        {
                            "datetime": item["dt_txt"],
                            "temperature": item["main"]["temp"],
                            "weather": item["weather"][0]["description"],
                        }
                        for item in data["list"][:5]
                    ]
                    return {"city": city, "forecast": forecast}
        except Exception:
            pass

    _, fallback = _open_meteo_lookup(city)
    if fallback is not None:
        return fallback
    return {"city": city, "forecast": []}


if __name__ == "__main__":
    mcp.run()
