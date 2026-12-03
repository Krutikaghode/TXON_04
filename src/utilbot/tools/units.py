"""Convert between units of length, mass, volume, speed, time, data size and temperature."""

from __future__ import annotations

import re
from typing import Any

from utilbot.tools.calculator import format_number


class UnitError(ValueError):
    """Raised for unknown units or units that cannot be converted into each other."""


# Each category maps a unit to its size in the category's base unit.
FACTORS: dict[str, dict[str, float]] = {
    "length": {
        "mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0,
        "in": 0.0254, "ft": 0.3048, "yd": 0.9144, "mi": 1609.344, "nmi": 1852.0,
    },
    "mass": {
        "mg": 1e-6, "g": 0.001, "kg": 1.0, "t": 1000.0,
        "oz": 0.028349523125, "lb": 0.45359237, "st": 6.35029318,
    },
    "volume": {
        "ml": 0.001, "cl": 0.01, "l": 1.0, "m3": 1000.0,
        "tsp": 0.00492892159375, "tbsp": 0.01478676478125, "cup": 0.2365882365,
        "floz": 0.0295735295625, "pt": 0.473176473, "qt": 0.946352946, "gal": 3.785411784,
    },
    "speed": {"m/s": 1.0, "km/h": 1 / 3.6, "mph": 0.44704, "kn": 0.514444444},
    "time": {
        "ms": 0.001, "s": 1.0, "min": 60.0, "h": 3600.0, "day": 86400.0,
        "week": 604800.0, "year": 31557600.0,
    },
    "data": {
        "b": 1.0, "kb": 1000.0, "mb": 1e6, "gb": 1e9, "tb": 1e12,
        "kib": 1024.0, "mib": 1024.0**2, "gib": 1024.0**3, "tib": 1024.0**4,
    },
}  # fmt: skip

TEMPERATURE_UNITS = ("c", "f", "k")

# Everyday names and spellings, matched case-insensitively, to the canonical unit.
ALIASES: dict[str, str] = {
    # length
    "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km", "kms": "km",
    "inch": "in", "inches": "in", '"': "in",
    "foot": "ft", "feet": "ft", "'": "ft",
    "yard": "yd", "yards": "yd", "yds": "yd",
    "mile": "mi", "miles": "mi",
    "nautical mile": "nmi", "nautical miles": "nmi",
    # mass
    "milligram": "mg", "milligrams": "mg",
    "gram": "g", "grams": "g", "gramme": "g", "grammes": "g",
    "kilogram": "kg", "kilograms": "kg", "kilo": "kg", "kilos": "kg", "kgs": "kg",
    "tonne": "t", "tonnes": "t", "metric ton": "t", "metric tons": "t",
    "ounce": "oz", "ounces": "oz",
    "pound": "lb", "pounds": "lb", "lbs": "lb",
    "stone": "st", "stones": "st",
    # volume
    "milliliter": "ml", "milliliters": "ml", "millilitre": "ml", "millilitres": "ml",
    "centiliter": "cl", "centiliters": "cl", "centilitre": "cl", "centilitres": "cl",
    "liter": "l", "liters": "l", "litre": "l", "litres": "l",
    "cubic meter": "m3", "cubic meters": "m3", "cubic metre": "m3", "cubic metres": "m3", "m^3": "m3",
    "teaspoon": "tsp", "teaspoons": "tsp",
    "tablespoon": "tbsp", "tablespoons": "tbsp",
    "cups": "cup",
    "fl oz": "floz", "fluid ounce": "floz", "fluid ounces": "floz",
    "pint": "pt", "pints": "pt",
    "quart": "qt", "quarts": "qt",
    "gallon": "gal", "gallons": "gal",
    # speed
    "mps": "m/s", "meters per second": "m/s", "metres per second": "m/s",
    "kph": "km/h", "kmh": "km/h", "kmph": "km/h",
    "kilometers per hour": "km/h", "kilometres per hour": "km/h",
    "miles per hour": "mph",
    "knot": "kn", "knots": "kn", "kt": "kn",
    # time
    "millisecond": "ms", "milliseconds": "ms",
    "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "mins": "min", "minute": "min", "minutes": "min",
    "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
    "days": "day", "d": "day",
    "weeks": "week", "wk": "week", "wks": "week",
    "years": "year", "yr": "year", "yrs": "year",
    # data
    "byte": "b", "bytes": "b",
    "kilobyte": "kb", "kilobytes": "kb",
    "megabyte": "mb", "megabytes": "mb",
    "gigabyte": "gb", "gigabytes": "gb",
    "terabyte": "tb", "terabytes": "tb",
    # temperature
    "celsius": "c", "°c": "c", "degc": "c", "centigrade": "c", "degrees celsius": "c",
    "fahrenheit": "f", "°f": "f", "degf": "f", "degrees fahrenheit": "f",
    "kelvin": "k", "kelvins": "k",
}  # fmt: skip

UNIT_NAMES: dict[str, str] = {
    "mm": "millimeters", "cm": "centimeters", "m": "meters", "km": "kilometers",
    "in": "inches", "ft": "feet", "yd": "yards", "mi": "miles", "nmi": "nautical miles",
    "mg": "milligrams", "g": "grams", "kg": "kilograms", "t": "tonnes",
    "oz": "ounces", "lb": "pounds", "st": "stone",
    "ml": "milliliters", "cl": "centiliters", "l": "liters", "m3": "cubic meters",
    "tsp": "teaspoons", "tbsp": "tablespoons", "cup": "cups", "floz": "fluid ounces",
    "pt": "pints", "qt": "quarts", "gal": "US gallons",
    "m/s": "m/s", "km/h": "km/h", "mph": "mph", "kn": "knots",
    "ms": "milliseconds", "s": "seconds", "min": "minutes", "h": "hours",
    "day": "days", "week": "weeks", "year": "years",
    "b": "bytes", "kb": "KB", "mb": "MB", "gb": "GB", "tb": "TB",
    "kib": "KiB", "mib": "MiB", "gib": "GiB", "tib": "TiB",
    "c": "°C", "f": "°F", "k": "K",
}  # fmt: skip


def canonical_unit(unit: str) -> str:
    """Return the canonical short name of a unit, such as 'km' for 'Kilometres'."""
    key = re.sub(r"\s+", " ", str(unit).strip().lower())
    for candidate in (key, re.sub(r"^degrees? ", "", key)):
        if candidate in ALIASES:
            return ALIASES[candidate]
        if candidate in TEMPERATURE_UNITS or any(candidate in factors for factors in FACTORS.values()):
            return candidate
    # Plurals that are not in the alias list, such as "cms" or "mls".
    if key.endswith("s") and len(key) > 2:
        try:
            return canonical_unit(key[:-1])
        except UnitError:
            pass
    raise UnitError(f"I don't know the unit '{unit}'.")


def category_of(unit: str) -> str:
    if unit in TEMPERATURE_UNITS:
        return "temperature"
    for category, factors in FACTORS.items():
        if unit in factors:
            return category
    raise UnitError(f"I don't know the unit '{unit}'.")  # pragma: no cover - canonical units always match


def _convert_temperature(value: float, source: str, target: str) -> float:
    celsius = {"c": value, "f": (value - 32) * 5 / 9, "k": value - 273.15}[source]
    return {"c": celsius, "f": celsius * 9 / 5 + 32, "k": celsius + 273.15}[target]


def convert_units(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    """Convert ``value`` from one unit to another, for example 5 km to miles."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise UnitError(f"'{value}' is not a number.") from None

    source, target = canonical_unit(from_unit), canonical_unit(to_unit)
    source_category, target_category = category_of(source), category_of(target)
    if source_category != target_category:
        raise UnitError(
            f"Can't convert {UNIT_NAMES[source]} ({source_category}) to {UNIT_NAMES[target]} ({target_category})."
        )

    if source_category == "temperature":
        result = _convert_temperature(number, source, target)
        if _convert_temperature(number, source, "k") < -1e-9:
            raise UnitError("That is below absolute zero.")
    else:
        factors = FACTORS[source_category]
        result = number * factors[source] / factors[target]

    shown_value, shown_result = format_number(number), _round(result)
    source_name = _singular(UNIT_NAMES[source]) if number == 1 else UNIT_NAMES[source]
    target_name = _singular(UNIT_NAMES[target]) if float(shown_result) == 1 else UNIT_NAMES[target]
    return {
        "value": number,
        "from_unit": source,
        "to_unit": target,
        "category": source_category,
        "result": float(shown_result),
        "answer": f"{shown_value} {source_name} = {shown_result} {target_name}",
    }


def _singular(name: str) -> str:
    irregular = {"feet": "foot", "inches": "inch", "US gallons": "US gallon", "stone": "stone"}
    if name in irregular:
        return irregular[name]
    if name.endswith("s") and name[:1].islower() and name not in ("m/s",):
        return name[:-1]
    return name


def _round(value: float) -> str:
    """Six significant digits are plenty for everyday conversions."""
    if value == 0:
        return "0"
    return format_number(float(f"{value:.6g}"))
