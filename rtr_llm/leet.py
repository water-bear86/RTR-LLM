"""Match disguised terms locally. Preserve message text and the model's decision."""

import csv
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .task import ACTIONS

# Match against a known spelling. In particular, 1 can stand for i or l.
SUBSTITUTIONS = {
    "a": ("4", "@"),
    "b": ("8",),
    "c": ("(", "<"),
    "e": ("3",),
    "g": ("6", "9"),
    "i": ("1", "!"),
    "l": ("1", "|"),
    "o": ("0",),
    "p": ("|>",),
    "s": ("5", "$"),
    "t": ("7", "+"),
    "u": ("|_|",),
    "z": ("2",),
}
# Native Discord mentions, custom emoji, handles, and links are not message words.
IGNORE = re.compile(r"<(?:[@#][!&]?\d+|a?:\w+:\d+)>|(?:https?://|www\.)\S+")
FOLD = str.maketrans(
    {"’": "'", "‘": "'", "\u200b": None, "\u2060": None, "\ufeff": None}
)
BANK = Path(__file__).with_name("wordlists.tsv")


def terms(path=BANK):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        if next(reader, None) != ["family", "terms"]:
            raise ValueError("Invalid wordlist header")
        for family, bank in reader:
            for term in bank.split("|"):
                if not family or not term.strip():
                    raise ValueError("Empty wordlist entry")
                yield family, term.casefold()


def pattern(term):
    """Literal entries only. Match any mixture of the listed substitutions."""
    parts = []
    for char in term:
        if char == " ":
            parts.append(r"\s+")
        elif char in SUBSTITUTIONS:
            choices = (char, *SUBSTITUTIONS[char])
            parts.append("(?:" + "|".join(map(re.escape, choices)) + ")")
        else:
            parts.append(re.escape(char))
    return "".join(parts)


# Compile at most once per process. Longer alternatives win within each family.
def compile_bank(entries):
    families = {}
    for family, term in entries:
        families.setdefault(family, set()).add(term)
    return {
        family: re.compile(
            r"(?<![\w@])(?:"
            + "|".join(pattern(t) for t in sorted(words, key=lambda t: (-len(t), t)))
            + r")(?!\w)"
        )
        for family, words in families.items()
    }


RULES = compile_bank(terms())
MARKS = frozenset(
    ch for symbols in SUBSTITUTIONS.values() for spelling in symbols for ch in spelling
)


def families(text):
    """Inspect the message body only. Return categories without exposing the message."""
    body = unicodedata.normalize("NFKC", text).casefold().translate(FOLD)
    if MARKS.isdisjoint(body):
        return ()
    # Keep an ignored span from joining two unrelated parts of a phrase.
    body = IGNORE.sub("\x00", body)
    return tuple(
        family
        for family, rule in RULES.items()
        if any(
            not MARKS.isdisjoint(m[0])
            and not m[0].isdecimal()
            and not (m[0].startswith("@") and m[0][1:].isalnum())
            for m in rule.finditer(body)
        )
    )


@dataclass(frozen=True)
class Result:
    model: str
    action: str
    matches: tuple[str, ...]


def combine(prediction, body):
    """A disguised term can request a private check, never an automatic sanction."""
    if prediction not in ACTIONS:
        raise ValueError("Unknown moderation action")
    hits = families(body)
    action = "B" if prediction == "A" and hits else prediction
    return Result(prediction, action, hits)
