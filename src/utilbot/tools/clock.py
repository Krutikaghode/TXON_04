"""Tell the current date and time, here or in another city or time zone."""

from __future__ import annotations

from datetime import datetime, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class ClockError(ValueError):
    """Raised for places or time zones that are not known."""


CITY_TIMEZONES: dict[str, str] = {
    "london": "Europe/London",
    "paris": "Europe/Paris",
    "berlin": "Europe/Berlin",
    "munich": "Europe/Berlin",
    "amsterdam": "Europe/Amsterdam",
    "madrid": "Europe/Madrid",
    "rome": "Europe/Rome",
    "zurich": "Europe/Zurich",
    "stockholm": "Europe/Stockholm",
    "moscow": "Europe/Moscow",
    "istanbul": "Europe/Istanbul",
    "new york": "America/New_York",
    "boston": "America/New_York",
    "chicago": "America/Chicago",
    "denver": "America/Denver",
    "los angeles": "America/Los_Angeles",
    "san francisco": "America/Los_Angeles",
    "seattle": "America/Los_Angeles",
    "toronto": "America/Toronto",
    "mexico city": "America/Mexico_City",
    "sao paulo": "America/Sao_Paulo",
    "tokyo": "Asia/Tokyo",
    "seoul": "Asia/Seoul",
    "beijing": "Asia/Shanghai",
    "shanghai": "Asia/Shanghai",
    "hong kong": "Asia/Hong_Kong",
    "singapore": "Asia/Singapore",
    "dubai": "Asia/Dubai",
    "mumbai": "Asia/Kolkata",
    "pune": "Asia/Kolkata",
    "delhi": "Asia/Kolkata",
    "new delhi": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata",
    "bengaluru": "Asia/Kolkata",
    "chennai": "Asia/Kolkata",
    "kolkata": "Asia/Kolkata",
    "india": "Asia/Kolkata",
    "sydney": "Australia/Sydney",
    "melbourne": "Australia/Melbourne",
    "auckland": "Pacific/Auckland",
    "cairo": "Africa/Cairo",
    "johannesburg": "Africa/Johannesburg",
    "utc": "UTC",
    "gmt": "UTC",
}


def resolve_timezone(location: str | None) -> tuple[tzinfo, str]:
    """Return the time zone for a city name or an IANA name such as 'Asia/Tokyo'.

    Without a location, the computer's own time zone is used.
    """
    name = " ".join(str(location or "").split()).strip(" .,!?")
    if not name or name.lower() in ("here", "local", "now", "my location"):
        local = datetime.now().astimezone().tzinfo or timezone.utc
        return local, "your local time"
    key = name.lower()
    zone_name = CITY_TIMEZONES.get(key, name)
    try:
        return ZoneInfo(zone_name), name.title() if key in CITY_TIMEZONES else zone_name
    except (ZoneInfoNotFoundError, ValueError):
        raise ClockError(
            f"I don't know the time zone for '{name}'. Try a big city near it, or a time zone name "
            "such as Europe/Berlin or Asia/Kolkata."
        ) from None


def get_time(location: str | None = None, now: datetime | None = None) -> dict[str, Any]:
    """Return the current date and time in a city or time zone (or locally)."""
    zone, label = resolve_timezone(location)
    moment = (now or datetime.now(timezone.utc)).astimezone(zone)
    offset = moment.strftime("%z")
    offset = f"UTC{offset[:3]}:{offset[3:]}" if offset else "UTC"
    return {
        "location": label,
        "timezone": getattr(zone, "key", None) or moment.tzname() or "local",
        "date": moment.strftime("%Y-%m-%d"),
        "time": moment.strftime("%H:%M"),
        "weekday": moment.strftime("%A"),
        "utc_offset": offset,
        "answer": f"It is {moment.strftime('%H:%M on %A, %d %B %Y')} in {label} ({offset}).",
    }
