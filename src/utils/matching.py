"""Name & club normalization, short-name generation, and fuzzy matching via rapidfuzz."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from rapidfuzz import fuzz, process

from src.config import BUNDESLIGA_CLUBS, CLUB_BY_SHORT

_GERMAN_MAP = str.maketrans(
    {
        "ä": "ae",
        "ö": "oe",
        "ü": "ue",
        "ß": "ss",
        "æ": "ae",
        "œ": "oe",
        "ø": "o",
        "ł": "l",
        "đ": "d",
        "ð": "d",
        "þ": "th",
    }
)

_SIMPLE_MAP = str.maketrans(
    {
        "ä": "a",
        "ö": "o",
        "ü": "u",
        "ß": "ss",
        "æ": "ae",
        "œ": "oe",
        "ø": "o",
        "ł": "l",
        "đ": "d",
        "ð": "d",
        "þ": "th",
    }
)

_SURNAME_PARTICLES = {"van", "von", "de", "del", "della", "der", "den", "da", "di", "do", "dos", "el", "al", "st", "st.", "le", "la"}


def normalize_name(text: str) -> str:
    """
    Normalize a player or club name: lowercase, expand German umlauts (ä->ae, ö->oe, ü->ue, ß->ss),
    strip accents/diacritics, remove punctuation, and collapse whitespace.
    """
    lowered = text.strip().lower().translate(_GERMAN_MAP)
    nfd = unicodedata.normalize("NFD", lowered)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    cleaned = re.sub(r"['’`´.,\-/()]+", " ", stripped)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_ascii_simple(text: str) -> str:
    """Alternative ASCII fold (ä->a, ö->o, ü->u) to handle both 'Mittelstaedt' and 'Mittelstadt'."""
    lowered = text.strip().lower().translate(_SIMPLE_MAP)
    nfd = unicodedata.normalize("NFD", lowered)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    cleaned = re.sub(r"['’`´.,\-/()]+", " ", stripped)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def make_short_name(full_name: str) -> str:
    """
    Convert a full player name into Kickbase short format:
    - "Florian Wirtz" -> "F. Wirtz"
    - "Matthijs de Ligt" -> "M. de Ligt"
    - "Sepp van den Berg" -> "S. van den Berg"
    - "Xavi" -> "Xavi"
    - "F. Wirtz" -> "F. Wirtz"
    """
    cleaned = re.sub(r"\s+", " ", full_name.strip())
    if not cleaned:
        return ""

    # Handle "Last, First" format
    if "," in cleaned:
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        if len(parts) == 2:
            cleaned = f"{parts[1]} {parts[0]}"

    tokens = cleaned.split(" ")
    if len(tokens) == 1:
        return tokens[0]

    first = tokens[0]
    if len(first) == 2 and first.endswith("."):
        return cleaned

    # Keep surname particles together (e.g. "de Ligt", "van den Berg")
    rest = tokens[1:]
    if len(rest) == 1:
        surname = rest[0]
    else:
        # Walk backwards from the last token including particles
        idx = len(rest) - 1
        while idx > 0 and rest[idx - 1].lower() in _SURNAME_PARTICLES:
            idx -= 1
        surname = " ".join(rest[idx:])

    initial = first[0].upper()
    return f"{initial}. {surname}"


# Precomputed club lookup index
_TEAM_ALIAS_INDEX: dict[str, tuple[str, str]] = {}
for _club in BUNDESLIGA_CLUBS:
    _pair = (_club.canonical_name, _club.short_code)
    for _raw in (_club.canonical_name, _club.short_code, *_club.aliases):
        _TEAM_ALIAS_INDEX[normalize_name(_raw)] = _pair
        _TEAM_ALIAS_INDEX[normalize_ascii_simple(_raw)] = _pair

_TEAM_ALIAS_KEYS = list(_TEAM_ALIAS_INDEX.keys())


def resolve_team(raw_team: str, fallback_short: str | None = None) -> tuple[str, str]:
    """
    Resolve any Bundesliga team name or abbreviation (OpenLigaDB, Understat, ESPN, RSS)
    to `(canonical_name, team_short)`.
    """
    cleaned = raw_team.strip()
    if not cleaned:
        short = (fallback_short or "UNK").upper()[:3]
        if short in CLUB_BY_SHORT:
            c = CLUB_BY_SHORT[short]
            return c.canonical_name, c.short_code
        return "Unbekannt", short

    norm_g = normalize_name(cleaned)
    norm_s = normalize_ascii_simple(cleaned)

    if norm_g in _TEAM_ALIAS_INDEX:
        return _TEAM_ALIAS_INDEX[norm_g]
    if norm_s in _TEAM_ALIAS_INDEX:
        return _TEAM_ALIAS_INDEX[norm_s]

    if fallback_short:
        fb_code = fallback_short.strip().upper()
        if fb_code in CLUB_BY_SHORT:
            c = CLUB_BY_SHORT[fb_code]
            return c.canonical_name, c.short_code

    # Substring check for longer aliases (e.g. "FC Bayern München AG")
    for alias, pair in _TEAM_ALIAS_INDEX.items():
        if len(alias) >= 5 and (alias in norm_g or alias in norm_s):
            return pair

    # Fuzzy fallback via rapidfuzz
    best = process.extractOne(norm_g, _TEAM_ALIAS_KEYS, scorer=fuzz.token_sort_ratio)
    if best and best[1] >= 84.0:
        return _TEAM_ALIAS_INDEX[best[0]]

    generated_short = (fallback_short or re.sub(r"[^A-Za-z0-9]", "", cleaned)[:3] or "UNK").upper()
    return cleaned, generated_short[:5]


def is_bundesliga_club(raw_team: str) -> bool:
    """Return True if raw_team resolves cleanly to a known Bundesliga club in our registry."""
    norm_g = normalize_name(raw_team)
    norm_s = normalize_ascii_simple(raw_team)
    if norm_g in _TEAM_ALIAS_INDEX or norm_s in _TEAM_ALIAS_INDEX:
        return True
    best = process.extractOne(norm_g, _TEAM_ALIAS_KEYS, scorer=fuzz.token_sort_ratio)
    return bool(best and best[1] >= 88.0)


def fuzzy_match_player(
    query: str,
    candidates: Sequence[str],
    threshold: float = 84.0,
) -> tuple[str, float] | None:
    """
    Fuzzy match a player name against candidate names using normalized strings and rapidfuzz.
    Also handles abbreviated names like "R. Andrich" <-> "Robert Andrich".
    """
    if not query or not candidates:
        return None

    q_norm = normalize_name(query)
    q_simple = normalize_ascii_simple(query)
    if not q_norm:
        return None

    norm_to_orig: dict[str, str] = {}
    simple_to_orig: dict[str, str] = {}
    for cand in candidates:
        nc = normalize_name(cand)
        sc = normalize_ascii_simple(cand)
        if nc and nc not in norm_to_orig:
            norm_to_orig[nc] = cand
        if sc and sc not in simple_to_orig:
            simple_to_orig[sc] = cand

    # 1. Exact normalized match
    if q_norm in norm_to_orig:
        return norm_to_orig[q_norm], 100.0
    if q_simple in simple_to_orig:
        return simple_to_orig[q_simple], 99.0

    # 2. Abbreviated initial + last name ("r andrich" <-> "robert andrich")
    q_tokens = q_norm.split()
    if len(q_tokens) >= 2:
        q_initial = q_tokens[0][0]
        q_last = " ".join(q_tokens[1:])
        initial_hits: list[str] = []
        for nc, orig in norm_to_orig.items():
            c_tokens = nc.split()
            if len(c_tokens) >= 2 and c_tokens[0][0] == q_initial:
                c_last = " ".join(c_tokens[1:])
                if c_last == q_last or c_tokens[-1] == q_tokens[-1]:
                    initial_hits.append(orig)
        if len(initial_hits) == 1:
            return initial_hits[0], 95.0

    # 3. RapidFuzz fallback
    best = process.extractOne(q_norm, list(norm_to_orig.keys()), scorer=fuzz.WRatio)
    if best and best[1] >= threshold:
        return norm_to_orig[best[0]], float(best[1])

    best_simple = process.extractOne(q_simple, list(simple_to_orig.keys()), scorer=fuzz.WRatio)
    if best_simple and best_simple[1] >= threshold:
        return simple_to_orig[best_simple[0]], float(best_simple[1])

    return None


def player_match_key(name: str, team_short: str) -> str:
    """Stable composite key `(normalized_name|TEAM_SHORT)` for joining across collectors."""
    return f"{normalize_ascii_simple(name)}|{team_short.strip().upper()}"


def extract_surname(full_name: str) -> str:
    """Return the normalized surname token (last word) of a player name."""
    tokens = normalize_name(full_name).split()
    return tokens[-1] if tokens else ""
