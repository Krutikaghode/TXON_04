from __future__ import annotations

import pytest

from utilbot.tools.units import UnitError, canonical_unit, convert_units


@pytest.mark.parametrize(
    ("value", "source", "target", "expected"),
    [
        (5, "km", "miles", 3.10686),
        (1, "mile", "km", 1.60934),
        (12, "inches", "feet", 1),
        (1, "pound", "grams", 453.592),
        (2.5, "kg", "lbs", 5.51156),
        (1, "gallon", "liters", 3.78541),
        (100, "km/h", "mph", 62.1371),
        (90, "minutes", "hours", 1.5),
        (1, "GiB", "MB", 1073.74),
        (100, "F", "C", 37.7778),
        (0, "celsius", "fahrenheit", 32),
        (0, "C", "K", 273.15),
        (-40, "°F", "°C", -40),
    ],
)
def test_converts(value, source, target, expected):
    assert convert_units(value, source, target)["result"] == pytest.approx(expected, rel=1e-5)


def test_answer_reads_naturally():
    assert convert_units(5, "km", "miles")["answer"] == "5 kilometers = 3.10686 miles"
    assert convert_units(1, "pound", "kg")["answer"] == "1 pound = 0.453592 kilograms"
    assert convert_units(12, "in", "ft")["answer"] == "12 inches = 1 foot"


@pytest.mark.parametrize(
    ("unit", "canonical"),
    [("Kilometres", "km"), ("degrees Celsius", "c"), ("cms", "cm"), ("MPH", "mph"), ("fl oz", "floz"), ("kg", "kg")],
)
def test_canonical_unit(unit, canonical):
    assert canonical_unit(unit) == canonical


def test_unknown_unit():
    with pytest.raises(UnitError, match="don't know the unit 'parsecs'"):
        convert_units(1, "parsecs", "km")


def test_incompatible_units():
    with pytest.raises(UnitError, match="Can't convert kilograms"):
        convert_units(1, "kg", "km")


def test_not_a_number():
    with pytest.raises(UnitError, match="not a number"):
        convert_units("ten", "kg", "lb")


def test_below_absolute_zero():
    with pytest.raises(UnitError, match="absolute zero"):
        convert_units(-500, "C", "F")
