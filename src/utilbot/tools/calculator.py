"""A safe calculator: parses the expression into a syntax tree and evaluates only arithmetic.

``eval`` is never used. Only numbers, the operators + - * / // % **, parentheses, a few
math functions and the constants pi, e and tau are allowed, so an expression cannot
import modules, read attributes or call anything else.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable
from typing import Any

MAX_LENGTH = 200
MAX_EXPONENT = 1000
MAX_FACTORIAL = 170  # 171! no longer fits in a float
MAX_RESULT = 1e100
MAX_INTERMEDIATE = 1e300


class CalculatorError(ValueError):
    """Raised for expressions that are invalid, not allowed or too large."""


_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _factorial(n: float) -> int:
    if n != int(n) or n < 0:
        raise CalculatorError("factorial needs a whole number that is 0 or more.")
    if n > MAX_FACTORIAL:
        raise CalculatorError(f"factorial is limited to numbers up to {MAX_FACTORIAL}.")
    return math.factorial(int(n))


def _log(x: float, base: float | None = None) -> float:
    return math.log(x) if base is None else math.log(x, base)


FUNCTIONS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "exp": math.exp,
    "log": _log,  # natural log, or log(x, base)
    "ln": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "degrees": math.degrees,
    "radians": math.radians,
    "factorial": _factorial,
    "min": min,
    "max": max,
}

CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}


def normalize(expression: str) -> str:
    """Turn everyday notation into Python syntax: ^ for powers, x and × for times, 50% and so on."""
    text = expression.strip().rstrip("=?").strip()
    text = text.replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**")
    # "3 x 4" or "3x4" means multiply; letters inside words such as "exp" are left alone.
    text = re.sub(r"(?<=[\d)])\s*[xX]\s*(?=[\d(])", "*", text)
    # "1,000,000" -> "1000000", but keep the comma in max(1, 2).
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    # "50%" -> "(50/100)", but "7 % 3" stays the remainder.
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%(?!\s*[\d(.])", r"(\1/100)", text)
    return text


def calculate(expression: str) -> dict[str, Any]:
    """Evaluate an arithmetic expression such as ``(3 + 4) * 2`` or ``sqrt(16) + 2^3``."""
    if not isinstance(expression, str) or not expression.strip():
        raise CalculatorError("Give me an expression to calculate, for example 12 * (3 + 4).")
    if len(expression) > MAX_LENGTH:
        raise CalculatorError(f"The expression is too long (more than {MAX_LENGTH} characters).")

    text = normalize(expression)
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        raise CalculatorError(f"'{expression}' is not a valid math expression.") from None

    try:
        value = _eval(tree.body)
    except ZeroDivisionError:
        raise CalculatorError("Division by zero is not defined.") from None
    except OverflowError:
        raise CalculatorError("The result is too large to calculate.") from None
    except (ValueError, TypeError) as exc:
        if isinstance(exc, CalculatorError):
            raise
        raise CalculatorError(f"Math error: {exc}.") from None

    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        raise CalculatorError("The result is not a finite number.")
    if abs(value) > MAX_RESULT:
        raise CalculatorError("The result is too large to show.")

    formatted = format_number(value)
    return {"expression": expression.strip(), "result": formatted, "answer": f"{expression.strip()} = {formatted}"}


def format_number(value: float | int) -> str:
    """Show whole numbers without a decimal point and round away float noise (0.1 + 0.2 = 0.3)."""
    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, int):
        return str(value)
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.10g}"


def _checked(value: Any) -> Any:
    """Stop early when an intermediate result gets huge, so 10**1000**... can't eat CPU and memory."""
    if isinstance(value, complex):
        raise CalculatorError("The result is a complex number, which is not supported.")
    if isinstance(value, (int, float)) and abs(value) > MAX_INTERMEDIATE:
        raise CalculatorError("The result is too large to calculate.")
    return value


def _eval(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise CalculatorError("Only numbers are allowed.")

    if isinstance(node, ast.BinOp):
        op = _BINARY.get(type(node.op))
        if op is None:
            raise CalculatorError("That operator is not supported.")
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalculatorError(f"Exponents are limited to {MAX_EXPONENT}.")
        return _checked(op(left, right))

    if isinstance(node, ast.UnaryOp):
        op = _UNARY.get(type(node.op))
        if op is None:
            raise CalculatorError("That operator is not supported.")
        return op(_eval(node.operand))

    if isinstance(node, ast.Name):
        if node.id in CONSTANTS:
            return CONSTANTS[node.id]
        raise CalculatorError(f"Unknown name '{node.id}'. Allowed constants: {', '.join(CONSTANTS)}.")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            allowed = ", ".join(sorted(FUNCTIONS))
            raise CalculatorError(f"Unknown function. Allowed functions: {allowed}.")
        if node.keywords:
            raise CalculatorError("Keyword arguments are not supported.")
        args = [_eval(arg) for arg in node.args]
        return _checked(FUNCTIONS[node.func.id](*args))

    raise CalculatorError("Only numbers, + - * / // % ** ^, parentheses and math functions are allowed.")
