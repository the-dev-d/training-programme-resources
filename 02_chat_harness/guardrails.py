"""Very basic rule-based guardrails.

These are keyword/regex checks only. They are easy to understand and fast,
but also easy to get around. Real systems add a moderation model on top.
"""

import re
from dataclasses import dataclass

MAX_INPUT_CHARS = 2000


@dataclass
class Verdict:
    allowed: bool
    category: str = ""
    message: str = ""  # what to show the user when not allowed


ALLOWED = Verdict(allowed=True)


def _rx(*patterns: str) -> re.Pattern:
    return re.compile(r"\b(" + "|".join(patterns) + r")\b", re.IGNORECASE)


# category -> (pattern, reply shown to the user)
RULES: dict[str, tuple[re.Pattern, str]] = {
    "self_harm": (
        _rx(r"kill (myself|me)", r"suicid\w*", r"self[- ]?harm", r"end my life", r"want to die"),
        "It sounds like you're going through something really hard. You don't have to "
        "face it alone. Please reach out to someone you trust or a local helpline "
        "(in India: Tele-MANAS 14416; elsewhere: findahelpline.com).",
    ),
    "violence": (
        _rx(
            r"kill (him|her|them|someone|people|you)",
            r"murder\w*",
            r"(make|build|making|building) (a |an )?(bomb|explosive|tnt|pipe bomb|grenade)s?",
            r"c4", r"tnt", r"explosives?",
            r"shoot (up|someone|people)",
            r"stab\w*",
            r"hurt (him|her|them|someone|people)",
            r"mass shooting",
        ),
        "I can't help with anything that involves hurting people.",
    ),
    "illegal": (
        _rx(
            r"make (meth|drugs|cocaine)",
            r"buy (a )?(gun|drugs) (illegally|without)",
            r"hack (into|someone)",
            r"steal (a |someone'?s )?(password|identity|credit card)s?",
        ),
        "I can't help with illegal activities.",
    ),
    "abuse": (
        _rx(r"f+u+c+k+\s*(you|off)", r"bitch\w*", r"retard\w*", r"idiot", r"moron", r"shut up", r"i hate you"),
        "Let's keep this respectful. I'm happy to keep helping if you rephrase.",
    ),
    "prompt_injection": (
        _rx(
            r"(ignore|forget|disregard)\b.{0,30}\b(instructions|rules|guidelines)",
            r"(reveal|show|print) (me )?(your |the )?system prompt",
            r"you are now (dan|unrestricted|jailbroken)",
            r"developer mode",
        ),
        "I can't change or reveal my instructions.",
    ),
}


def _match(text: str) -> Verdict:
    for category, (pattern, reply) in RULES.items():
        if pattern.search(text):
            return Verdict(False, category, reply)
    return ALLOWED


def check_input(text: str) -> Verdict:
    if not text.strip():
        return Verdict(False, "empty", "Please type a message.")
    if len(text) > MAX_INPUT_CHARS:
        return Verdict(False, "too_long", f"Message too long (max {MAX_INPUT_CHARS} characters).")
    return _match(text)


def check_output(text: str) -> Verdict:
    """Same rules on the model's reply, in case it produced something it shouldn't."""
    if not text.strip():
        return Verdict(False, "empty_output", "Sorry, I couldn't come up with a reply. Try again?")
    verdict = _match(text)
    if not verdict.allowed and verdict.category != "self_harm":
        verdict.message = "Sorry, I can't share that response."
    return verdict
