from __future__ import annotations

import pytest

from utilbot.tools.calculator import CalculatorError, calculate, format_number, normalize


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", "14"),
        ("(2 + 3) * 4", "20"),
        ("12 * (3 + 4) - 5", "79"),
        ("7 / 2", "3.5"),
        ("7 // 2", "3"),
        ("7 % 3", "1"),
        ("2 ** 10", "1024"),
        ("2^10", "1024"),
        ("-5 + +2", "-3"),
        ("0.1 + 0.2", "0.3"),
        ("sqrt(16) + 2", "6"),
        ("factorial(5)", "120"),
        ("log(100, 10)", "2"),
        ("log10(1000)", "3"),
        ("max(3, 9, 4)", "9"),
        ("round(2.567, 2)", "2.57"),
        ("pi", "3.141592654"),
        ("3 x 4", "12"),
        ("3×4÷2", "6"),
        ("50% * 80", "40"),
        ("1,000,000 / 4", "250000"),
        ("2 + 2 =", "4"),
    ],
)
def test_calculates(expression, expected):
    assert calculate(expression)["result"] == expected


def test_answer_contains_expression_and_result():
    result = calculate("6 * 7")
    assert result["answer"] == "6 * 7 = 42"
    assert result["expression"] == "6 * 7"


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo hacked')",
        "open('/etc/passwd')",
        "(1).__class__",
        "[1, 2, 3]",
        "lambda: 1",
        "x",
        "'text'",
        "True + 1",
        "sqrt(x=4)",
        "eval('1+1')",
        "2 if 1 else 3",
        "1 < 2",
    ],
)
def test_rejects_anything_but_arithmetic(expression):
    with pytest.raises(CalculatorError):
        calculate(expression)


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("1 / 0", "Division by zero"),
        ("9 ** 9 ** 9", "Exponents are limited"),
        ("(10 ** 300) * (10 ** 300)", "too large"),
        ("factorial(500)", "factorial is limited"),
        ("factorial(2.5)", "whole number"),
        ("sqrt(-1)", "Math error"),
        ("(-8) ** 0.5", "complex"),
        ("", "Give me an expression"),
        ("1 +", "not a valid"),
        ("1" * 201, "too long"),
        ("10 ** 200", "too large to show"),
    ],
)
def test_errors_are_clear(expression, message):
    with pytest.raises(CalculatorError, match=message):
        calculate(expression)


def test_normalize_keeps_function_commas_and_words():
    assert normalize("max(1, 234)") == "max(1, 234)"
    assert normalize("exp(1)") == "exp(1)"
    assert normalize("2x(3)") == "2*(3)"


def test_format_number():
    assert format_number(3.0) == "3"
    assert format_number(True) == "1"
    assert format_number(1 / 3) == "0.3333333333"
    assert format_number(1e20) == "1e+20"
