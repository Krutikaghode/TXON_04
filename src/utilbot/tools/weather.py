"""A mock weather lookup. No network call: the data is made up, but stable and believable.

A few well-known cities have fixed values. Any other place gets values derived from a
hash of its name, so the same city always gives the same answer.
"""

from __future__ import annotations

import hashlib
from typing import Any


class WeatherError(ValueError):
    """Raised when no city is given or the units are unknown."""


CONDITIONS = ["sunny", "partly cloudy", "cloudy", "light rain", "showers", "thunderstorms", "foggy", "windy"]

# city: (temperature in °C, condition, humidity %, wind km/h)
KNOWN_CITIES: dict[str, tuple[float, str, int, int]] = {
    "london": (11, "light rain", 82, 18),
    "paris": (13, "cloudy", 74, 12),
    "berlin": (8, "partly cloudy", 70, 15),
    "munich": (6, "foggy", 88, 6),
    "new york": (9, "windy", 58, 32),
    "san francisco": (16, "foggy", 80, 20),
    "tokyo": (15, "sunny", 55, 9),
    "sydney": (24, "sunny", 60, 22),
    "mumbai": (31, "partly cloudy", 68, 14),
    "pune": (29, "sunny", 45, 10),
    "delhi": (25, "sunny", 40, 8),
    "bangalore": (26, "showers", 72, 12),
    "bengaluru": (26, "showers", 72, 12),
    "dubai": (30, "sunny", 50, 16),
    "singapore": (30, "thunderstorms", 84, 11),
    "toronto": (3, "cloudy", 65, 19),
}

UNITS = ("celsius", "fahrenheit")


def get_weather(city: str, units: str = "celsius") -> dict[str, Any]:
    """Return the (mock) current weather for a city, in celsius or fahrenheit."""
    name = " ".join(str(city or "").split()).strip(" .,!?")
    if not name:
        raise WeatherError("Which city? For example: weather in Paris.")
    unit = (units or "celsius").strip().lower()
    unit = {"c": "celsius", "metric": "celsius", "f": "fahrenheit", "imperial": "fahrenheit"}.get(unit, unit)
    if unit not in UNITS:
        raise WeatherError("Units must be celsius or fahrenheit.")

    temp_c, condition, humidity, wind = KNOWN_CITIES.get(name.lower()) or _made_up(name)
    temperature = round(temp_c * 9 / 5 + 32) if unit == "fahrenheit" else round(temp_c)
    symbol = "°F" if unit == "fahrenheit" else "°C"
    city_name = name.title() if name.islower() else name
    return {
        "city": city_name,
        "temperature": temperature,
        "units": unit,
        "condition": condition,
        "humidity_percent": humidity,
        "wind_kph": wind,
        "source": "mock data for demonstration, not a real forecast",
        "answer": (
            f"{city_name}: {temperature}{symbol}, {condition}, humidity {humidity}%, wind {wind} km/h (mock data)"
        ),
    }


def _made_up(name: str) -> tuple[float, str, int, int]:
    digest = hashlib.sha256(name.lower().encode()).digest()
    temp_c = -5 + digest[0] % 38  # -5 to 32 °C
    condition = CONDITIONS[digest[1] % len(CONDITIONS)]
    humidity = 30 + digest[2] % 61  # 30 to 90 %
    wind = 2 + digest[3] % 34  # 2 to 35 km/h
    return temp_c, condition, humidity, wind
