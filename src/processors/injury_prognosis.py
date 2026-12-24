"""
Injury, suspension & fitness prognosis module for Kickbase Scout Data Pipeline.

Estimates remaining days out (`estimated_days_out`), next-match readiness
(`fit_for_next_bl_match`: YES | MAYBE | NO), `status` (FIT | DOUBTFUL | INJURED | SUSPENDED),
and a concise German `prognosis_note` from:
1. Structured return-date text (e.g. "Anfang Januar 2027", "Wenige Tage", "Nächstes Spiel")
2. Injury-type duration heuristics (days) when no return date is available
3. Exact calendar days remaining until the player's club's next Bundesliga match.
"""

from __future__ import annotations

import re
from datetime import date

from src.models import FitForNextMatch, HealthStatus, PlayerHealth, PressItem, TeamUnavailablePlayer
from src.utils.translations import translate_absence_reason, translate_expected_return

_MONTH_NAME_TO_NUM: dict[str, int] = {
    "januar": 1,
    "january": 1,
    "februar": 2,
    "february": 2,
    "märz": 3,
    "maerz": 3,
    "march": 3,
    "april": 4,
    "mai": 5,
    "may": 5,
    "juni": 6,
    "june": 6,
    "juli": 7,
    "july": 7,
    "august": 8,
    "september": 9,
    "oktober": 10,
    "october": 10,
    "november": 11,
    "dezember": 12,
    "december": 12,
}

_MONTH_PATTERN = re.compile(
    r"(?:(anfang|mitte|ende|early|mid|late)\s+)?"
    r"(januar|january|februar|february|märz|maerz|march|april|mai|may|"
    r"juni|june|juli|july|august|september|oktober|october|november|dezember|december)"
    r"(?:\s+(20\d{2}))?",
    re.IGNORECASE,
)

_DOUBTFUL_REASON_RE = re.compile(
    r"\b(?:angeschlagen|erkält\w*|krank\w*|infekt|fraglich|doubtful|belastungssteuerung|"
    r"schlag|knock|körperliche\s+beschwerden|müdigkeit)\b",
    re.IGNORECASE,
)

_DOUBTFUL_PRESS_RE = re.compile(
    r"\b(?:fraglich|angeschlagen|wackelt|trainingspause|belastungssteuerung|erkält\w*|infekt|krank\w*)\b",
    re.IGNORECASE,
)

_PAST_OR_RECOVERY_PRESS_RE = re.compile(
    r"\b(?:wieder\s+fit|topfit|comeback|zurück\s+im\s+(?:mannschafts)?training|"
    r"trainiert\s+wieder|gibt\s+entwarnung|entwarnung|grünes\s+licht|überstanden|"
    r"genesen|war\s+verletzt|hatte\s+probleme|ausgebremst)\b",
    re.IGNORECASE,
)

_DOT_DATE_RE = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(20\d{2})\b")
_DAY_MONTH_RE = re.compile(
    r"\b(\d{1,2})\.?\s+"
    r"(januar|january|februar|february|märz|maerz|march|april|mai|may|"
    r"juni|june|juli|july|august|september|oktober|october|november|dezember|december)"
    r"(?:\s+(20\d{2}))?\b",
    re.IGNORECASE,
)

# Injury-type duration heuristics (midpoint days, ordered from most specific / severe down to mild)
_INJURY_DAYS_HEURISTICS: tuple[tuple[re.Pattern[str], int], ...] = (
    # Tier 5: 120–240 days (ACL, Achilles, Fractures, Surgery)
    (re.compile(r"\b(?:kreuzband\w*|acl)\b", re.IGNORECASE), 210),
    (re.compile(r"\bachillessehnen(?:riss|verletzung)\b", re.IGNORECASE), 180),
    (re.compile(r"\b(?:operation|op\b)\b", re.IGNORECASE), 140),
    (re.compile(r"(?:bruch|fracture|broken)", re.IGNORECASE), 120),
    # Tier 4: 40–65 days (Bundle tear, Ligaments, Ankle, Meniscus, Shoulder, Syndesmosis)
    (re.compile(r"\b(?:muskelbündelriss|außenbandriss|innenbandriss|syndesmose\w*)\b", re.IGNORECASE), 56),
    (re.compile(r"\b(?:meniskus\w*|sprunggelenk\w*|schulter\w*|bänderverletzung)\b", re.IGNORECASE), 48),
    (re.compile(r"\b(?:knie\w*|fuß\w*|hüft\w*)\b", re.IGNORECASE), 42),
    # Tier 3: 18–28 days (Muscle fiber tear, Calf, Thigh/Hamstring, Concussion)
    (re.compile(r"\b(?:muskelfaserriss|oberschenkel\w*|waden\w*|gehirnerschütterung)\b", re.IGNORECASE), 21),
    (re.compile(r"\b(?:muskelverletzung|kopf\w*|rippe\w*)\b", re.IGNORECASE), 21),
    # Tier 2: 7–14 days (Bruise, Strain, Muscular issues, Adductors, Groin, Back)
    (re.compile(r"\b(?:prellung|zerrung|muskulär\w*|adduktoren\w*|leiste\w*|rücken\w*|zehe\w*)\b", re.IGNORECASE), 10),
    # Tier 1: 3–5 days (Knock, Cold, Illness, Doubtful, Load management)
    (
        re.compile(
            r"\b(?:angeschlagen|erkält\w*|krank\w*|infekt|fraglich|belastungssteuerung|"
            r"schlag|körperliche\s+beschwerden|zahn\w*|auge\w*)\b",
            re.IGNORECASE,
        ),
        4,
    ),
)


def parse_expected_return_date(
    expected_return: str | None,
    ref_date: date,
) -> date | None:
    """
    Parse a concrete calendar date from `expected_return` (ISO YYYY-MM-DD, DD.MM.YYYY,
    day+month, or qualifier+month+optional year like 'Anfang Dezember 2026').
    Returns `None` for relative phrases ('Wenige Tage', 'Nächstes Spiel') or unknown values.
    """
    if not expected_return or not expected_return.strip():
        return None

    normalized = translate_expected_return(expected_return, none_if_unknown=True)
    if not normalized:
        return None

    low = normalized.strip().lower()

    # 1. Exact ISO date (YYYY-MM-DD)
    iso_m = re.match(r"^(\d{4}-\d{2}-\d{2})$", low)
    if iso_m:
        try:
            return date.fromisoformat(iso_m.group(1))
        except ValueError:
            return None

    # 2. German numeric date (DD.MM.YYYY)
    dot_m = _DOT_DATE_RE.search(low)
    if dot_m:
        try:
            return date(int(dot_m.group(3)), int(dot_m.group(2)), int(dot_m.group(1)))
        except ValueError:
            return None

    # 3. Day + Month (+ optional year), e.g. "12. November 2026"
    dm_m = _DAY_MONTH_RE.search(low)
    if dm_m:
        day_num = int(dm_m.group(1))
        month_num = _MONTH_NAME_TO_NUM.get(dm_m.group(2).lower())
        year_str = dm_m.group(3)
        if month_num is not None:
            if year_str:
                year_num = int(year_str)
            else:
                # Within 120 days in the past -> same year; otherwise wrap to next year if month < ref_date.month
                try:
                    cand = date(ref_date.year, month_num, min(day_num, 28))
                except ValueError:
                    cand = date(ref_date.year, month_num, 15)
                if (ref_date - cand).days > 120:
                    year_num = ref_date.year + 1
                else:
                    year_num = ref_date.year
            try:
                return date(year_num, month_num, day_num)
            except ValueError:
                return date(year_num, month_num, min(day_num, 28))

    # 4. Month expressions: "Anfang Januar 2027", "Mitte Februar", "Ende Dezember 2026"
    m_month = _MONTH_PATTERN.search(low)
    if m_month:
        qualifier = (m_month.group(1) or "").lower()
        month_name = m_month.group(2).lower()
        year_str = m_month.group(3)

        month_num = _MONTH_NAME_TO_NUM.get(month_name)
        if month_num is None:
            return None

        if qualifier in ("anfang", "early"):
            day_num = 5
        elif qualifier in ("ende", "late"):
            day_num = 26
        else:
            day_num = 15

        if year_str:
            year_num = int(year_str)
        else:
            try:
                cand_same = date(ref_date.year, month_num, day_num)
            except ValueError:
                cand_same = date(ref_date.year, month_num, 25)
            # If the month passed more than 120 days ago, treat as next calendar year;
            # if it passed recently (<= 120 days ago, e.g. "Anfang Dezember" on Dec 24), keep current year.
            if (ref_date - cand_same).days > 120:
                year_num = ref_date.year + 1
            else:
                year_num = ref_date.year

        try:
            return date(year_num, month_num, day_num)
        except ValueError:
            return date(year_num, month_num, 25)

    return None


def is_return_date_expired(
    expected_return: str | None,
    ref_date: date,
    grace_days: int = 7,
) -> bool:
    """Return True when `expected_return` parses to a concrete date more than `grace_days` in the past."""
    target = parse_expected_return_date(expected_return, ref_date)
    if target is None:
        return False
    return (ref_date - target).days > grace_days


def estimate_days_from_return_text(
    expected_return: str | None,
    ref_date: date,
    days_to_next_bl: int,
) -> int | None:
    """
    Parse a localized German (or English) `expected_return` string into estimated remaining days out.
    Returns `None` if unknown or not parseable.
    """
    if not expected_return or not expected_return.strip():
        return None

    normalized = translate_expected_return(expected_return, none_if_unknown=True)
    if not normalized:
        return None

    low = normalized.strip().lower()

    # Exact ISO date (YYYY-MM-DD)
    iso_m = re.match(r"^(\d{4}-\d{2}-\d{2})$", low)
    if iso_m:
        try:
            target = date.fromisoformat(iso_m.group(1))
            return max(0, (target - ref_date).days)
        except ValueError:
            return None

    # Relative German phrases
    if any(tok in low for tok in ("nächstes spiel", "nächster spieltag", "kommender spieltag")):
        return max(0, days_to_next_bl - 2)
    if any(tok in low for tok in ("wenige tage", "kurzfristig")):
        return 4
    if "fraglich" in low:
        return 4
    if any(tok in low for tok in ("nächste woche", "kommende woche")):
        return 7
    if any(tok in low for tok in ("wenige wochen", "mehrere wochen")):
        return 21
    if "mehrere monate" in low:
        return 90
    if any(tok in low for tok in ("saisonaus", "saisonende")):
        return 150

    # Numeric ranges: "Ca. 1-2 Wochen", "2-3 Tage", "3 Wochen", "10 Tage"
    range_weeks = re.search(r"(\d+)\s*[-–]\s*(\d+)\s*woche", low)
    if range_weeks:
        avg_w = (int(range_weeks.group(1)) + int(range_weeks.group(2))) / 2.0
        return max(1, int(round(avg_w * 7.0)))

    single_weeks = re.search(r"(\d+)\s*woche", low)
    if single_weeks:
        return max(1, int(single_weeks.group(1)) * 7)

    range_days = re.search(r"(\d+)\s*[-–]\s*(\d+)\s*tag", low)
    if range_days:
        avg_d = (int(range_days.group(1)) + int(range_days.group(2))) / 2.0
        return max(1, int(round(avg_d)))

    single_days = re.search(r"(\d+)\s*tag", low)
    if single_days:
        return max(1, int(single_days.group(1)))

    range_months = re.search(r"(\d+)\s*[-–]\s*(\d+)\s*monat", low)
    if range_months:
        avg_m = (int(range_months.group(1)) + int(range_months.group(2))) / 2.0
        return max(7, int(round(avg_m * 30.0)))

    single_months = re.search(r"(\d+)\s*monat", low)
    if single_months:
        return max(7, int(single_months.group(1)) * 30)

    # Calendar month / day expressions
    parsed_date = parse_expected_return_date(normalized, ref_date)
    if parsed_date is not None:
        delta = (parsed_date - ref_date).days
        # If date is slightly in the past while player is still listed injured, keep small positive margin
        return max(2, delta) if delta <= 0 else delta

    return None


def estimate_days_from_injury_reason(reason: str | None) -> int:
    """Estimate typical recovery duration in days from a German/English injury description."""
    if not reason or not reason.strip():
        return 14
    translated = translate_absence_reason(reason)
    for pattern, days in _INJURY_DAYS_HEURISTICS:
        if pattern.search(translated) or pattern.search(reason):
            return days
    return 14


def classify_fit_for_next_match(estimated_days_out: int, days_to_next_bl: int) -> FitForNextMatch:
    """
    Compare `estimated_days_out` against days remaining until the next Bundesliga match:
    - `estimated_days_out <= max(0, days_to_next_bl - 2)` -> "YES"
    - `estimated_days_out <= days_to_next_bl + 4`         -> "MAYBE"
    - otherwise                                           -> "NO"
    """
    if estimated_days_out <= max(0, days_to_next_bl - 2):
        return "YES"
    if estimated_days_out <= days_to_next_bl + 4:
        return "MAYBE"
    return "NO"


def compute_player_health(
    own_absence: TeamUnavailablePlayer | None,
    ref_date: date,
    next_bl_date: date | None = None,
    next_bl_matchday: int | None = None,
    recent_press: list[PressItem] | None = None,
    last_played_date: date | None = None,
) -> PlayerHealth:
    """Compute the complete `PlayerHealth` prognosis block for a single player."""
    days_to_next_bl = max(0, (next_bl_date - ref_date).days) if next_bl_date is not None else 7
    st_label = f"ST {next_bl_matchday}" if next_bl_matchday else "nächsten Spieltag"

    # 1. Suspended
    if own_absence is not None and own_absence.type == "SUSPENDED":
        reason = translate_absence_reason(own_absence.reason)
        exp_return = translate_expected_return(own_absence.expected_return, none_if_unknown=True) or "Nächstes Spiel"
        days_out = max(1, days_to_next_bl + 1)
        note = f"Gesperrt ({reason}) – fällt für {st_label} sicher aus."
        return PlayerHealth(
            status="SUSPENDED",
            reason=reason,
            expected_return=exp_return,
            estimated_days_out=days_out,
            fit_for_next_bl_match="NO",
            prognosis_note=note[:175],
        )

    # 2. Injured or Doubtful (from FotMob / ESPN / RSS / Gemini absences)
    if own_absence is not None:
        reason = translate_absence_reason(own_absence.reason)
        exp_return = translate_expected_return(own_absence.expected_return, none_if_unknown=True)

        is_doubtful = bool(_DOUBTFUL_REASON_RE.search(reason)) or (
            exp_return is not None and exp_return.lower() == "fraglich"
        )
        status: HealthStatus = "DOUBTFUL" if is_doubtful else "INJURED"

        days_from_return = estimate_days_from_return_text(exp_return, ref_date, days_to_next_bl)
        estimated_days = (
            days_from_return
            if days_from_return is not None
            else estimate_days_from_injury_reason(reason)
        )
        fit_next = classify_fit_for_next_match(estimated_days, days_to_next_bl)

        if fit_next == "YES":
            if exp_return:
                note = f"{reason} (Rückkehr: {exp_return}) – voraussichtlich fit für {st_label}."
            else:
                note = f"{reason} (~{estimated_days} Tage) – voraussichtlich fit für {st_label}."
        elif fit_next == "MAYBE":
            note = f"{reason} (~{estimated_days} Tage) – Einsatz für {st_label} fraglich."
        else:
            note = f"{reason} (~{estimated_days} Tage) – fällt für {st_label} wohl aus."

        return PlayerHealth(
            status=status,
            reason=reason,
            expected_return=exp_return,
            estimated_days_out=estimated_days,
            fit_for_next_bl_match=fit_next,
            prognosis_note=note[:175],
        )

    # 3. No structured absence, check fresh <= 5-day WARNING press for doubtful status
    if recent_press:
        for item in recent_press:
            if item.sentiment != "WARNING":
                continue
            try:
                item_date = date.fromisoformat(item.date)
                if (ref_date - item_date).days > 5:
                    continue
                if last_played_date is not None and item_date <= last_played_date:
                    continue
            except ValueError:
                continue
            if _PAST_OR_RECOVERY_PRESS_RE.search(item.bullet):
                continue
            if _DOUBTFUL_PRESS_RE.search(item.bullet):
                estimated_days = 4
                fit_next = classify_fit_for_next_match(estimated_days, days_to_next_bl)
                note = (
                    f"Laut Presse angeschlagen (~{estimated_days} Tage) – voraussichtlich fit für {st_label}."
                    if fit_next == "YES"
                    else f"Laut aktueller Presse angeschlagen – Einsatz für {st_label} fraglich."
                )
                return PlayerHealth(
                    status="DOUBTFUL",
                    reason="Angeschlagen / Fraglich",
                    expected_return=None,
                    estimated_days_out=estimated_days,
                    fit_for_next_bl_match=fit_next,
                    prognosis_note=note[:175],
                )

    # 4. Fit & available
    return PlayerHealth(
        status="FIT",
        reason=None,
        expected_return=None,
        estimated_days_out=0,
        fit_for_next_bl_match="YES",
        prognosis_note=f"Voraussichtlich fit für {st_label}.",
    )
