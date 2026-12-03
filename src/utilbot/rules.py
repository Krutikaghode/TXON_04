"""Rule-based understanding: regular expressions and keywords that map a message to a helper or a reply.

This needs no model and no key. It covers the helpers, small talk, a few questions about
the assistant itself, and follow-ups that use the chat memory ("and in Paris?",
"what's my name?", "what did I ask before?").
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any

from utilbot.memory import ChatMemory
from utilbot.tools import TOOLS
from utilbot.tools.calculator import FUNCTIONS
from utilbot.tools.units import UnitError, canonical_unit


@dataclass
class Plan:
    """What to do with a message: call a helper, or answer directly."""

    intent: str
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    reply: str | None = None


HELP_TEXT = (
    "I can help with:\n"
    "- Math: 'what is 12 * (3 + 4)?', 'square root of 144', '15% of 80'\n"
    "- Weather (mock data): 'weather in Paris', 'is it raining in London?'\n"
    "- Date and time: 'what time is it in Tokyo?', 'what's the date today?'\n"
    "- Unit conversion: 'convert 5 km to miles', '100 F to C', 'how many grams in a pound?'\n"
    "I also remember our recent messages, so you can ask 'and in Berlin?' or 'what did I ask before?'."
)

JOKES = [
    "Why do programmers prefer dark mode? Because light attracts bugs.",
    "I told my computer I needed a break, and it said: 'No problem, I'll go to sleep.'",
    "There are 10 kinds of people: those who understand binary and those who don't.",
    "Why did the data engineer break up with the CSV? Too many commas, not enough commitment.",
]

# A few fixed questions and answers. Patterns are matched against the lower-case message.
FAQ: list[tuple[str, str]] = [
    (
        r"\b(who|what) are you\b|\bwhat is your name\b|\bwhat's your name\b|\byour name\b",
        "I'm UtilBot, a small assistant that answers simple questions and calls helper functions: "
        "a calculator, a weather lookup (mock data), a clock and a unit converter.",
    ),
    (r"\bhow are you\b", "I'm running smoothly, thanks for asking. What can I help you with?"),
    (
        r"\bwhat is (an? )?(ai|artificial intelligence)\b",
        "Artificial intelligence is software that performs tasks that normally need human "
        "intelligence, such as understanding language, recognising images or making decisions.",
    ),
    (
        r"\bwhat is (a |an )?(llm|large language model)s?\b",
        "A large language model is a neural network trained on a lot of text to predict the next "
        "word. That lets it answer questions, write and summarise text, and call tools like mine.",
    ),
    (
        r"\b(function|tool) call(ing)?\b",
        "Function calling means the assistant decides to run a helper (like my calculator), "
        "passes it arguments, and uses the result in its answer. You see a status line each time.",
    ),
    (
        r"\bwhat can you do\b|\bhelp\b|\bcommands\b|\bhow do i use\b",
        HELP_TEXT,
    ),
]

WEATHER_WORDS = (
    r"weather|temperature|forecast|rain(?:ing|y)?|sunny|snow(?:ing)?|humid(?:ity)?|wind(?:y)?|how (?:hot|cold|warm)"
)
TIME_PATTERNS = [
    r"\bwhat(?:'s| is)? the time\b",
    r"\bwhat time\b",
    r"\bcurrent time\b",
    r"\btime (?:is it )?(?:now )?(?:in|at)\b",
    r"\btime now\b",
    r"\b(?:today'?s|current) date\b",
    r"\bwhat(?:'s| is)? (?:the )?date\b",
    r"\bwhat day is\b",
    r"\bwhich day is\b",
    r"^time\??$",
    r"^date\??$",
]

NUMBER = r"[-+]?\d+(?:[.,]\d+)?"
PLACE = r"([A-Za-z][A-Za-z .'/_-]*?)"
TRAILING = r"(?:\s+(?:right now|now|today|currently|at the moment|please|in (?:celsius|fahrenheit|°?[cf])))*"


def parse(text: str, memory: ChatMemory | None = None) -> Plan:
    """Decide what to do with one user message."""
    message = " ".join(text.strip().split())
    lower = message.lower()
    memory = memory or ChatMemory()

    if not message:
        return Plan("empty", reply="Say something and I'll do my best. Type /help to see what I can do.")

    for check in (_small_talk, _name, _history, _conversion, _weather, _time, _follow_up, _math, _faq):
        plan = check(message, lower, memory)
        if plan is not None:
            return plan

    return Plan(
        "unknown",
        reply=(
            "I'm a simple rule-based assistant, so I didn't understand that. I can do math, weather "
            "(mock data), date and time, and unit conversion. Type /help for examples, or switch to a "
            "model provider for open questions."
        ),
    )


# --- small talk and memory ---------------------------------------------------------------


def _small_talk(message: str, lower: str, memory: ChatMemory) -> Plan | None:
    name = remembered_name(memory)
    if re.fullmatch(r"(hi|hello|hey|hiya|good (morning|afternoon|evening)|namaste)( there)?[!. ]*", lower):
        greeting = f"Hello {name}!" if name else "Hello!"
        return Plan("greeting", reply=f"{greeting} Ask me a question, a calculation, the weather or the time.")
    if re.search(r"\b(thanks|thank you|thx|cheers)\b", lower):
        return Plan("thanks", reply="You're welcome!")
    if re.fullmatch(r"(bye|goodbye|see you|see ya|good night)[!. ]*", lower):
        return Plan("bye", reply=f"Goodbye{', ' + name if name else ''}! Type /quit to leave.")
    if re.search(r"\b(tell me a joke|joke)\b", lower):
        return Plan("joke", reply=random.choice(JOKES))
    return None


# "I'm ..." only introduces a name at the start of a message, maybe after a greeting.
NAME_INTRO = re.compile(
    r"^(?:(?:hi|hello|hey|namaste)[,!.]?\s+(?:there[,!.]?\s+)?)?(?:i'm|i am)\s+([A-Za-z][A-Za-z'-]{1,30})[.!]?$"
    r"|\b(?:my name is|i am called|call me)\s+([A-Za-z][A-Za-z'-]{1,30})\b",
    re.I,
)
NOT_NAMES = {
    "fine", "good", "ok", "okay", "great", "here", "back", "done", "not", "sure", "sorry", "tired", "happy",
    "in", "at", "from", "a", "an", "the", "going", "looking", "trying", "just", "also", "so", "very", "still",
    "new", "bored", "hungry", "curious", "interested", "working", "using", "asking", "wondering",
}  # fmt: skip


def remembered_name(memory: ChatMemory) -> str | None:
    """The user's name, if they told it in the recent messages."""
    for content in reversed(memory.user_messages):
        name = _introduced_name(content)
        if name:
            return name
    return None


def _introduced_name(message: str) -> str | None:
    match = NAME_INTRO.search(message.strip())
    if not match:
        return None
    name = match.group(1) or match.group(2)
    return None if name.lower() in NOT_NAMES else name.capitalize()


def _name(message: str, lower: str, memory: ChatMemory) -> Plan | None:
    if re.search(r"\bwhat(?:'s| is) my name\b|\bdo you (?:know|remember) my name\b|\bwho am i\b", lower):
        name = remembered_name(memory)
        if name:
            return Plan("name", reply=f"Your name is {name}.")
        return Plan("name", reply="You haven't told me your name yet. Say 'my name is ...'.")
    name = _introduced_name(message)
    if name:
        return Plan("name", reply=f"Nice to meet you, {name}! I'll remember your name while we chat.")
    return None


def _history(message: str, lower: str, memory: ChatMemory) -> Plan | None:
    if not re.search(
        r"\bwhat (?:did|have) i (?:ask|say|said|asked)\b|\b(?:our|my|chat) (?:history|conversation)\b"
        r"|\bwhat were we talking about\b",
        lower,
    ):
        return None
    earlier = memory.user_messages[:-1]  # the last one is this question
    if not earlier:
        return Plan("history", reply="This is the first thing you've asked me.")
    lines = "\n".join(f"{i}. {text}" for i, text in enumerate(earlier, start=1))
    return Plan("history", reply=f"Here is what you asked recently (oldest first):\n{lines}")


# --- helpers -------------------------------------------------------------------------------


def _unit(text: str) -> str | None:
    try:
        return canonical_unit(text)
    except UnitError:
        return None


def _to_number(text: str) -> float | int:
    value = float(text.replace(",", "."))
    return int(value) if value.is_integer() else value


CONVERT = re.compile(
    rf"^(?:please\s+)?(?:convert|change|turn)?\s*(?:what(?:'s| is)\s+)?({NUMBER})\s*([a-z°/'\"\^0-9 ]+?)\s+"
    r"(?:to|in|into|as|in to)\s+([a-z°/ ]+?)[?.!]*$",
    re.I,
)
HOW_MANY = re.compile(
    rf"^how many\s+([a-z°/ ]+?)\s+(?:are\s+)?(?:in|is|make|per)\s+(?:a|an|one|({NUMBER}))\s+([a-z°/ ]+?)[?.!]*$",
    re.I,
)


def _conversion(message: str, lower: str, memory: ChatMemory) -> Plan | None:
    match = CONVERT.match(message)
    if match:
        value, source, target = match.groups()
        if _unit(source) and _unit(target):
            args = {"value": _to_number(value), "from_unit": source.strip(), "to_unit": target.strip()}
            return Plan("convert", tool="convert_units", arguments=args)
    match = HOW_MANY.match(message)
    if match:
        target, value, source = match.groups()
        if _unit(source) and _unit(target):
            args = {"value": _to_number(value) if value else 1, "from_unit": source.strip(), "to_unit": target.strip()}
            return Plan("convert", tool="convert_units", arguments=args)
    return None


def _place(message: str) -> str | None:
    """The place after 'in', 'at' or 'for', such as 'New York' in 'weather in New York today?'."""
    match = re.search(rf"\b(?:in|at|for)\s+{PLACE}{TRAILING}[?.!]*$", message, re.I)
    if not match:
        return None
    place = match.group(1).strip(" .'")
    if place.lower() in ("celsius", "fahrenheit", "c", "f", "°c", "°f", "the morning", "the evening"):
        return None
    return place or None


def _units_in(lower: str) -> str | None:
    if re.search(r"fahrenheit|°f|\bin f\b|\bimperial\b", lower):
        return "fahrenheit"
    if re.search(r"celsius|°c|\bin c\b|\bmetric\b|centigrade", lower):
        return "celsius"
    return None


def _weather(message: str, lower: str, memory: ChatMemory) -> Plan | None:
    if not re.search(rf"\b(?:{WEATHER_WORDS})\b", lower):
        return None
    city = _place(message)
    if city is None:
        last = memory.last_tool_call()
        if last and last["name"] == "get_weather":
            city = last["arguments"].get("city")
    if city is None:
        return Plan("weather", reply="Which city? For example: 'weather in Paris'.")
    args: dict[str, Any] = {"city": city}
    if units := _units_in(lower):
        args["units"] = units
    return Plan("weather", tool="get_weather", arguments=args)


def _time(message: str, lower: str, memory: ChatMemory) -> Plan | None:
    if not any(re.search(pattern, lower) for pattern in TIME_PATTERNS):
        return None
    place = _place(message)
    return Plan("time", tool="get_time", arguments={"location": place} if place else {})


FOLLOW_UP = re.compile(
    r"^(?:and|what about|how about|same for|and what about|ok and|now)\s+(?:in\s+|for\s+|at\s+)?(.+?)[?.!]*$",
    re.I,
)


def _follow_up(message: str, lower: str, memory: ChatMemory) -> Plan | None:
    """Reuse the last helper with a new place or new units: 'and in Berlin?', 'in fahrenheit?'."""
    last = memory.last_tool_call()
    if not last:
        return None
    match = FOLLOW_UP.match(message) or re.match(r"^in\s+(.+?)[?.!]*$", message, re.I)
    if not match:
        return None
    subject = match.group(1).strip()
    if re.search(r"\d", subject) or not re.search(r"[a-z]", subject, re.I):
        return None
    args = dict(last["arguments"])
    if last["name"] == "get_weather":
        units = _units_in(subject.lower())
        if units and len(subject.split()) <= 2:
            args["units"] = units
        else:
            args["city"] = subject
        return Plan("weather", tool="get_weather", arguments=args)
    if last["name"] == "get_time":
        return Plan("time", tool="get_time", arguments={"location": subject})
    if last["name"] == "convert_units" and _unit(subject):
        args["to_unit"] = subject
        return Plan("convert", tool="convert_units", arguments=args)
    return None


MATH_WORDS = [
    (r"\bsquare root of\s+", "sqrt "),
    (r"\bcube root of\s+(\S+)", r"(\1) ** (1/3)"),
    (r"(\S+)\s+squared\b", r"(\1) ** 2"),
    (r"(\S+)\s+cubed\b", r"(\1) ** 3"),
    (r"\bto the power of\b", "**"),
    (r"\bmultiplied by\b", "*"),
    (r"\bdivided by\b", "/"),
    (r"\btimes\b", "*"),
    (r"\bplus\b", "+"),
    (r"\bminus\b", "-"),
    (r"\bmod(?:ulo)?\b", "%"),
    (r"(\d+(?:\.\d+)?)\s*%\s*of\s*", r"\1 / 100 * "),
    (r"(\d+(?:\.\d+)?)\s+percent\s+of\s+", r"\1 / 100 * "),
    (r"\bfactorial of\s+(\S+)", r"factorial(\1)"),
]
MATH_PREFIX = re.compile(
    r"^(?:please\s+)?(?:calculate|calc|compute|evaluate|solve|work out|what(?:'s| is)|whats|how much is)\s+"
    r"(?:the\s+)?(.+?)[?.!=]*$",
    re.I,
)
MATH_CHARS = re.compile(r"^[\d\s.+\-*/%^()x×÷,]+$")
FUNCTION_CALL = re.compile(rf"\b(?:{'|'.join(FUNCTIONS)})\s*\(|\b(?:pi|tau)\b")


def to_expression(text: str) -> str:
    """Rewrite words into an expression: 'square root of 16 plus 2' -> 'sqrt (16) + 2'."""
    expression = text.strip()
    for pattern, replacement in MATH_WORDS:
        expression = re.sub(pattern, replacement, expression, flags=re.I)
    # "sqrt 16" -> "sqrt(16)"
    expression = re.sub(r"\b(sqrt|log|ln|log10|log2|sin|cos|tan|exp|abs)\s+(\d+(?:\.\d+)?)", r"\1(\2)", expression)
    return expression.strip()


def looks_like_math(expression: str) -> bool:
    if not re.search(r"\d|\bpi\b|\btau\b", expression):
        return False
    if MATH_CHARS.match(expression):
        return bool(re.search(r"[+\-*/%^x×÷(]", expression)) or bool(re.fullmatch(r"\s*\d+(?:\.\d+)?\s*", expression))
    stripped = FUNCTION_CALL.sub("(", expression)
    stripped = re.sub(r"\b(?:sqrt|e)\b", "", stripped)
    return bool(MATH_CHARS.match(stripped))


def _math(message: str, lower: str, memory: ChatMemory) -> Plan | None:
    message = re.sub(r"(\d+)!", r"factorial(\1)", message)  # before "!" is stripped as punctuation
    match = MATH_PREFIX.match(message)
    candidate = match.group(1) if match else message.rstrip("=?! ")
    expression = to_expression(candidate)
    if looks_like_math(expression) and (match or not re.fullmatch(r"\s*\d+(?:\.\d+)?\s*", expression)):
        return Plan("math", tool="calculator", arguments={"expression": expression})
    return None


def _faq(message: str, lower: str, memory: ChatMemory) -> Plan | None:
    for pattern, answer in FAQ:
        if re.search(pattern, lower):
            return Plan("faq", reply=answer)
    if re.search(r"\b(tools?|helpers?|functions?)\b", lower):
        names = ", ".join(TOOLS)
        return Plan("faq", reply=f"My helper functions are: {names}. {HELP_TEXT}")
    return None
