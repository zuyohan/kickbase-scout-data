"""German localization helpers for FotMob / ESPN injury, suspension, and return-date strings."""

from __future__ import annotations

import re

_MONTH_EN_TO_DE: dict[str, str] = {
    "january": "Januar",
    "february": "Februar",
    "march": "März",
    "april": "April",
    "may": "Mai",
    "june": "Juni",
    "july": "Juli",
    "august": "August",
    "september": "September",
    "october": "Oktober",
    "november": "November",
    "december": "Dezember",
}

_EXACT_REASON_MAP: dict[str, str] = {
    # Injuries
    "muscle injury": "Muskelverletzung",
    "muscular injury": "Muskelverletzung",
    "muscle tear": "Muskelfaserriss",
    "thigh injury": "Oberschenkelverletzung",
    "hamstring injury": "Oberschenkelverletzung",
    "hamstring": "Oberschenkelverletzung",
    "knee injury": "Knieverletzung",
    "ankle injury": "Sprunggelenksverletzung",
    "calf injury": "Wadenverletzung",
    "back injury": "Rückenverletzung",
    "shoulder injury": "Schulterverletzung",
    "groin injury": "Leistenverletzung",
    "adductor injury": "Adduktorenverletzung",
    "foot injury": "Fußverletzung",
    "hip injury": "Hüftverletzung",
    "head injury": "Kopfverletzung",
    "rib injury": "Rippenverletzung",
    "eye injury": "Augenverletzung",
    "toe injury": "Zehenverletzung",
    "tooth injury": "Zahnverletzung",
    "jaw injury": "Kieferverletzung",
    "hand injury": "Handverletzung",
    "finger injury": "Fingerverletzung",
    "wrist injury": "Handgelenksverletzung",
    "arm injury": "Armverletzung",
    "shin injury": "Schienbeinverletzung",
    "pelvis injury": "Beckenverletzung",
    "illness": "Krankheit",
    "sick": "Krankheit",
    "flu": "Krankheit",
    "concussion": "Gehirnerschütterung",
    "acl injury": "Kreuzbandriss",
    "cruciate ligament injury": "Kreuzbandriss",
    "cruciate ligament": "Kreuzbandriss",
    "torn acl": "Kreuzbandriss",
    "meniscus injury": "Meniskusverletzung",
    "ligament injury": "Bänderverletzung",
    "achilles tendon injury": "Achillessehnenverletzung",
    "achilles injury": "Achillessehnenverletzung",
    "syndesmosis injury": "Syndesmoseverletzung",
    "physical discomfort": "Körperliche Beschwerden",
    "doubtful": "Fraglich",
    "questionable": "Fraglich",
    "knock": "Angeschlagen",
    "minor knock": "Angeschlagen",
    "broken leg": "Beinbruch",
    "broken ankle": "Knöchelbruch",
    "broken collarbone": "Schlüsselbeinbruch",
    "broken foot": "Fußbruch",
    "broken nose": "Nasenbeinbruch",
    "broken toe": "Zehenbruch",
    "broken hand": "Handbruch",
    "broken wrist": "Handgelenksbruch",
    "broken arm": "Armbruch",
    "broken rib": "Rippenbruch",
    "injured": "Verletzt",
    "injury": "Verletzt",
    "out": "Verletzt",
    "day-to-day": "Fraglich",
    # Suspensions
    "suspended": "Gesperrt",
    "suspension": "Gesperrt",
    "yellow card suspension": "Gelbsperre",
    "accumulated yellows": "Gelbsperre",
    "yellow cards": "Gelbsperre",
    "red card suspension": "Rotsperre",
    "red card": "Rotsperre",
    "indirect card suspension": "Gelb-Rot-Sperre",
    "indirect red card suspension": "Gelb-Rot-Sperre",
    "second yellow": "Gelb-Rot-Sperre",
}

_REGEX_REASON_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"indirect\s+(?:red\s+)?card|second\s+yellow|gelb-?rot", re.IGNORECASE), "Gelb-Rot-Sperre"),
    (re.compile(r"yellow\s+card\s+susp|accumulated\s+yellow", re.IGNORECASE), "Gelbsperre"),
    (re.compile(r"red\s+card\s+susp|direct\s+red", re.IGNORECASE), "Rotsperre"),
    (re.compile(r"\bsuspend\w*|\bsuspension\b", re.IGNORECASE), "Gesperrt"),
    (re.compile(r"cruciate\s+ligament|\bacl\b", re.IGNORECASE), "Kreuzbandriss"),
    (re.compile(r"\bmeniscus\b", re.IGNORECASE), "Meniskusverletzung"),
    (re.compile(r"\bachilles\b", re.IGNORECASE), "Achillessehnenverletzung"),
    (re.compile(r"\bhamstring\b|\bthigh\b", re.IGNORECASE), "Oberschenkelverletzung"),
    (re.compile(r"\bmuscle\b|\bmuscular\b", re.IGNORECASE), "Muskelverletzung"),
    (re.compile(r"\bknee\b", re.IGNORECASE), "Knieverletzung"),
    (re.compile(r"\bankle\b", re.IGNORECASE), "Sprunggelenksverletzung"),
    (re.compile(r"\bcalf\b", re.IGNORECASE), "Wadenverletzung"),
    (re.compile(r"\bback\b", re.IGNORECASE), "Rückenverletzung"),
    (re.compile(r"\bshoulder\b", re.IGNORECASE), "Schulterverletzung"),
    (re.compile(r"\bgroin\b", re.IGNORECASE), "Leistenverletzung"),
    (re.compile(r"\badductor\b", re.IGNORECASE), "Adduktorenverletzung"),
    (re.compile(r"\bfoot\b", re.IGNORECASE), "Fußverletzung"),
    (re.compile(r"\bconcussion\b", re.IGNORECASE), "Gehirnerschütterung"),
    (re.compile(r"\billness\b|\bsick\b", re.IGNORECASE), "Krankheit"),
    (re.compile(r"\bdoubtful\b|\bquestionable\b", re.IGNORECASE), "Fraglich"),
    (re.compile(r"\bknock\b", re.IGNORECASE), "Angeschlagen"),
    (re.compile(r"\bbroken\b|\bfracture\w*\b", re.IGNORECASE), "Bruch"),
)

_VERLETZT_WRAPPER_RE = re.compile(r"^verletzt\s*\((.+)\)$", re.IGNORECASE)


def translate_absence_reason(raw: str | None) -> str:
    """
    Translate English FotMob / ESPN injury or suspension statuses into clean German.
    Preserves already-German strings untouched.
    """
    if not raw or not raw.strip():
        return "Verletzt"

    cleaned = raw.strip()
    wrapped = _VERLETZT_WRAPPER_RE.match(cleaned)
    if wrapped and wrapped.group(1).strip():
        inner = wrapped.group(1).strip()
        translated_inner = translate_absence_reason(inner)
        if translated_inner.lower() != inner.lower():
            return translated_inner
        return cleaned

    low = cleaned.lower()
    if low in _EXACT_REASON_MAP:
        return _EXACT_REASON_MAP[low]

    # Already German? Keep verbatim (e.g. "Gelbsperre (5. Gelbe)", "Muskelfaserriss", "Verletzt (Knie)")
    if any(
        tok in low
        for tok in (
            "verletz",
            "sperre",
            "gesperrt",
            "riss",
            "bruch",
            "krank",
            "infekt",
            "fraglich",
            "angeschlagen",
            "beschwerden",
            "probleme",
            "zerrung",
            "prellung",
            "syndesmose",
            "adduktoren",
            "oberschenkel",
            "muskel",
            "knie",
            "wade",
            "schulter",
            "rücken",
            "leiste",
            "fuß",
            "sprunggelenk",
            "hüfte",
            "operation",
        )
    ):
        return cleaned

    for pattern, replacement in _REGEX_REASON_RULES:
        if pattern.search(cleaned):
            return replacement

    return cleaned


def translate_expected_return(
    raw: str | None,
    *,
    none_if_unknown: bool = False,
) -> str | None:
    """
    Translate English FotMob / ESPN return-date strings into clean German.
    Examples:
    - "Early January 2027" -> "Anfang Januar 2027"
    - "Mid February 2027"  -> "Mitte Februar 2027"
    - "Late December 2026" -> "Ende Dezember 2026"
    - "Unknown"            -> "Unbekannt" (or None if `none_if_unknown=True`)
    - "A few days"         -> "Wenige Tage"
    - "Next match"         -> "Nächstes Spiel"
    """
    if not raw or not raw.strip():
        return None if none_if_unknown else "Unbekannt"

    cleaned = raw.strip()
    low = cleaned.lower()
    if low in {"unknown", "unbekannt", "tbd", "n/a", "-"}:
        return None if none_if_unknown else "Unbekannt"

    out = cleaned
    out = re.sub(r"\bNext match\b", "Nächstes Spiel", out, flags=re.IGNORECASE)
    out = re.sub(r"\bNext game\b", "Nächstes Spiel", out, flags=re.IGNORECASE)
    out = re.sub(r"\bEnd of season\b", "Saisonende", out, flags=re.IGNORECASE)
    out = re.sub(r"\bRest of season\b", "Saisonaus", out, flags=re.IGNORECASE)
    out = re.sub(r"\bA few\b", "Wenige", out, flags=re.IGNORECASE)
    out = re.sub(r"\bFew\b", "Wenige", out, flags=re.IGNORECASE)
    out = re.sub(r"\bEarly\b", "Anfang", out, flags=re.IGNORECASE)
    out = re.sub(r"\bMid\b", "Mitte", out, flags=re.IGNORECASE)
    out = re.sub(r"\bLate\b", "Ende", out, flags=re.IGNORECASE)
    out = re.sub(r"\bAbout\b", "Ca.", out, flags=re.IGNORECASE)
    out = re.sub(r"\bDoubtful\b", "Fraglich", out, flags=re.IGNORECASE)
    out = re.sub(r"\bweeks\b", "Wochen", out, flags=re.IGNORECASE)
    out = re.sub(r"\bweek\b", "Woche", out, flags=re.IGNORECASE)
    out = re.sub(r"\bdays\b", "Tage", out, flags=re.IGNORECASE)
    out = re.sub(r"\bday\b", "Tag", out, flags=re.IGNORECASE)
    out = re.sub(r"\bmonths\b", "Monate", out, flags=re.IGNORECASE)
    out = re.sub(r"\bmonth\b", "Monat", out, flags=re.IGNORECASE)

    for en, de in _MONTH_EN_TO_DE.items():
        out = re.sub(rf"\b{en}\b", de, out, flags=re.IGNORECASE)

    out = re.sub(r"\s+", " ", out).strip()
    return out
