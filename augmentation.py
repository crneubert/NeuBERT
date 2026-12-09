"""Seeded spelling rules for NeuBERT training and evaluation."""

import re
from random import Random


MIN_WORD_LENGTH = 3
PROTECTED_WORDS = frozenset(
    {"cannot", "neither", "never", "no", "nobody", "none", "nor", "not", "nothing", "nowhere", "without"}
)
LOOKALIKES = {
    "a": ("@", "4"),
    "e": ("3",),
    "i": ("1", "!"),
    "o": ("0",),
    "s": ("$", "5"),
    "t": ("7",),
}
PUNCTUATION_SEPARATOR = "."
TRAINING_RULES = ("lookalike", "punctuation")
WORD_PATTERN = re.compile(r"\b[^\W\d_]+(?:['’][^\W\d_]+)*\b")


def apply_spelling_rule(text: str, rule: str, rng: Random) -> str:
    """Change one eligible word and preserve the rest of the original message."""
    if rule not in TRAINING_RULES:
        raise ValueError(f"Unknown spelling rule {rule!r}")

    candidates = []
    for match in WORD_PATTERN.finditer(text):
        word = match.group()
        if word == 'SEPA' and text[match.start()-1:match.start()] == '[' and text[match.end():match.end()+1] == ']':
            continue
        if len(word) < MIN_WORD_LENGTH or not word.isalpha() or word.casefold() in PROTECTED_WORDS:
            continue
        positions = [index for index, char in enumerate(word) if char.lower() in LOOKALIKES]
        if rule == "punctuation" or positions:
            candidates.append((match, positions))

    if not candidates:
        return text

    match, positions = rng.choice(candidates)
    word = match.group()
    if rule == "lookalike":
        index = rng.choice(positions)
        replacement = rng.choice(LOOKALIKES[word[index].lower()])
        altered = word[:index] + replacement + word[index + 1:]
    else:
        altered = PUNCTUATION_SEPARATOR.join(word)
    return text[:match.start()] + altered + text[match.end():]
