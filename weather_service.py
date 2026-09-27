"""
Tiny weather tool for the voice assistant's LLM tool-calling.

Exposes a single endpoint the LLM's `get_weather` tool call resolves to:

    GET /weather?location=<name>
    -> {"location", "temperature_c", "feels_like_c", "condition",
        "humidity_percent", "wind_speed_kmh", "today_high_c", "today_low_c"}

Uses Open-Meteo (geocoding + forecast) — free, no API key required. Falls
back to DEFAULT_LOCATION if none is given (the model is told this default
in SYSTEM_PROMPT, but a location-less request can still reach here if it
forgets). Runs on the Fedora inference box alongside the other tool/backend
services (see ansible/backend.yml).

Run with:
    uvicorn weather_service:app --host 0.0.0.0 --port 8091
"""

import logging

import requests
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("weather-service")

DEFAULT_LOCATION = "Portishead"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# WMO weather interpretation codes -> plain English, per Open-Meteo's docs
WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "depositing rime fog",
    51: "light drizzle", 53: "moderate drizzle", 55: "dense drizzle",
    61: "slight rain", 63: "moderate rain", 65: "heavy rain",
    71: "slight snow", 73: "moderate snow", 75: "heavy snow",
    80: "slight rain showers", 81: "moderate rain showers", 82: "violent rain showers",
    95: "thunderstorm", 96: "thunderstorm with slight hail", 99: "thunderstorm with heavy hail",
}

app = FastAPI()
# LAN-trust, no-auth model throughout this project — open CORS so a
# browser-based test page (e.g. services_playground.html) can call this
# cross-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
session = requests.Session()


@app.get("/weather")
def weather(location: str = Query(default="")):
    location = location.strip() or DEFAULT_LOCATION
    # Open-Meteo's geocoder matches place names, not "City, Country" style
    # strings (e.g. "Portishead, UK" returns zero results but "Portishead"
    # works) — take just the part before the first comma.
    geocode_name = location.split(",")[0].strip()
    logger.info(f"location: {location!r} (geocoding as {geocode_name!r})")

    geo = session.get(GEOCODE_URL, params={"name": geocode_name, "count": 1}, timeout=10).json()
    results = geo.get("results")
    if not results:
        logger.info(f"no geocoding match for {location!r}")
        return {"error": f"couldn't find a location matching {location!r}"}

    place = results[0]
    resolved_name = ", ".join(filter(None, [place.get("name"), place.get("country")]))

    fc = session.get(FORECAST_URL, params={
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m,relative_humidity_2m",
        "daily": "temperature_2m_max,temperature_2m_min",
        "forecast_days": 1,
        "timezone": "auto",
    }, timeout=10).json()

    current = fc["current"]
    daily = fc["daily"]
    result = {
        "location": resolved_name,
        "temperature_c": current["temperature_2m"],
        "feels_like_c": current["apparent_temperature"],
        "condition": WEATHER_CODES.get(current["weather_code"], "unknown"),
        "humidity_percent": current["relative_humidity_2m"],
        "wind_speed_kmh": current["wind_speed_10m"],
        "today_high_c": daily["temperature_2m_max"][0],
        "today_low_c": daily["temperature_2m_min"][0],
    }
    logger.info(f"result: {result}")
    return result
