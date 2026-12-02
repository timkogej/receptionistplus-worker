"""Slovenian case forms of staff first names, made in code: the model said
"pri Luku" and "pri Gal, Maribor ali Luka" (live call 2026-12-02)."""

from __future__ import annotations

import re

# Female names that end in a consonant stay as they are ("pri Karmen").
_UNDECLINED = {"karmen", "ines", "doris", "nives", "ingrid", "mirjam", "ester", "ruth", "lili", "dolores"}
_SOFT = "cčšžj"


def name_forms(name: str) -> dict[str, str] | None:
    """{"loc": "Luki", "ins": "Luko"} (pri/k ..., z ...), or None when the
    name is left as it is. Only the first word is declined."""
    first, _, rest = (name or "").strip().partition(" ")
    low = first.lower()
    if len(first) < 2 or not first.isalpha() or low in _UNDECLINED:
        return None
    if rest and not low.endswith("a"):
        return None  # a man's surname declines too; not attempted
    if low.endswith("a"):
        stem = first[:-1]
        loc, ins = stem + "i", stem + "o"
    elif low.endswith("o"):
        stem = first[:-1]
        loc, ins = stem + "u", stem + "om"
    elif low.endswith("e"):
        loc, ins = first + "tu", first + "tom"
    elif low[-1] in "aeiou":
        return None
    else:
        loc, ins = first + "u", first + ("em" if low[-1] in _SOFT else "om")
    tail = (" " + rest) if rest else ""
    return {"loc": loc + tail, "ins": ins + tail}


def _wrong(name: str, forms: dict[str, str]) -> list[str]:
    first = name.split(" ")[0]
    stem = first[:-1] if first[-1:].lower() in "ao" else first
    out = {name, first, stem + "u", stem + "om", stem + "i", stem + "o", stem + "em", forms["loc"], forms["ins"]}
    return sorted((w for w in out if w), key=len, reverse=True)


def fix_name_cases(text: str, names) -> str:
    """"pri Luku" -> "pri Luki", "pri Gal" -> "pri Galu", "z Luka" -> "z Luko"."""
    for name in names:
        forms = name_forms(name)
        if not forms or name.split(" ")[0] not in text and name.split(" ")[0][:-1] not in text:
            continue
        alts = "|".join(re.escape(w) for w in _wrong(name, forms))
        text = re.sub(rf"\b([Pp]ri|[Kk]|[Hh])\s+(?:{alts})\b", lambda m: f"{m.group(1)} {forms['loc']}", text)
        text = re.sub(rf"\b([ZzSs])\s+(?:{alts})\b", lambda m: f"{m.group(1)} {forms['ins']}", text)
    return text
