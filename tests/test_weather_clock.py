from __future__ import annotations

from datetime import datetime, timezone

import pytest

from utilbot.tools.clock import ClockError, get_time
from utilbot.tools.weather import WeatherError, get_weather


def test_known_city():
    result = get_weather("london")
    assert result["city"] == "London"
    assert result["temperature"] == 11
    assert result["condition"] == "light rain"
    assert "mock data" in result["answer"]


def test_fahrenheit():
    assert get_weather("Paris", "fahrenheit")["temperature"] == 55
    assert get_weather("Paris", "F")["answer"].startswith("Paris: 55°F")


def test_unknown_city_is_stable_and_plausible():
    first, second = get_weather("Nagpur"), get_weather("  nagpur ")
    assert first["temperature"] == second["temperature"]
    assert -5 <= first["temperature"] <= 32
    assert 30 <= first["humidity_percent"] <= 90


@pytest.mark.parametrize(("city", "units"), [("", "celsius"), ("Paris", "kelvin")])
def test_weather_errors(city, units):
    with pytest.raises(WeatherError):
        get_weather(city, units)


NOON_UTC = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)


def test_time_in_city():
    result = get_time("Tokyo", now=NOON_UTC)
    assert result["time"] == "21:00"
    assert result["timezone"] == "Asia/Tokyo"
    assert result["utc_offset"] == "UTC+09:00"
    assert result["weekday"] == "Thursday"


def test_time_in_india_has_half_hour_offset():
    assert get_time("pune", now=NOON_UTC)["time"] == "17:30"


def test_time_with_iana_name():
    assert get_time("America/New_York", now=NOON_UTC)["time"] == "07:00"


def test_local_time():
    result = get_time(None, now=NOON_UTC)
    assert result["location"] == "your local time"
    assert result["date"]


def test_unknown_place():
    with pytest.raises(ClockError, match="Atlantis"):
        get_time("Atlantis")
