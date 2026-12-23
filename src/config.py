"""Central configuration for Kickbase Scout Data Pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = PROJECT_ROOT / "public"
PUBLIC_OUTPUT_PATH = PUBLIC_DIR / "players_data.json"
MANUAL_OVERRIDES_PATH = PROJECT_ROOT / "data" / "manual_overrides.json"

SCHEMA_VERSION = "2.0"

HTTP_TIMEOUT_SECONDS = 20.0
RATE_LIMIT_PAUSE_SECONDS = 0.35

FOTMOB_BASE_URL = "https://www.fotmob.com"
FOTMOB_BUNDESLIGA_LEAGUE_ID = 54
FOTMOB_MAX_WORKERS = 4
FOTMOB_JITTER_RANGE = (0.04, 0.14)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "de-DE,de;q=0.9,en-US;q=0.8,en;q=0.7",
}

# API Endpoints
OPENLIGADB_BASE_URL = "https://api.openligadb.de"
UNDERSTAT_BASE_URL = "https://understat.com"
FOOTBALL_DATA_BASE_URL = "https://api.football-data.org/v4"
ESPN_SOCCER_BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer"

# Scoring weights (Section 4.E)
SCORING_WEIGHTS = {
    "startelf_workload": 0.35,
    "performance": 0.30,
    "schedule": 0.20,
    "press": 0.10,
    "context": 0.05,
}

# Position-specific weights across the 6 live FotMob performance categories (Section 5)
POSITION_CATEGORY_WEIGHTS: dict[str, dict[str, float]] = {
    "FW": {
        "shooting": 0.35,
        "possession": 0.20,
        "passing": 0.20,
        "physical": 0.15,
        "defending": 0.05,
        "discipline": 0.05,
    },
    "MF": {
        "passing": 0.30,
        "possession": 0.20,
        "shooting": 0.15,
        "defending": 0.15,
        "physical": 0.15,
        "discipline": 0.05,
    },
    "DEF": {
        "defending": 0.35,
        "passing": 0.25,
        "possession": 0.15,
        "physical": 0.15,
        "shooting": 0.05,
        "discipline": 0.05,
    },
    "GK": {
        "defending": 0.60,
        "passing": 0.25,
        "discipline": 0.15,
    },
}

VERDICT_THRESHOLDS = {
    "buy": 72,
    "watch": 50,
}

# Free German Bundesliga RSS feeds (verified public feeds)
RSS_FEEDS: tuple[tuple[str, str], ...] = (
    ("Kicker", "https://newsfeed.kicker.de/news/bundesliga"),
    ("Sportschau", "https://www.sportschau.de/fussball/bundesliga/index~rss2.xml"),
    ("Sportschau", "https://www.sportschau.de/fussball/index~rss2.xml"),
    ("Transfermarkt", "https://www.transfermarkt.de/rss/news"),
    ("Sport1", "https://www.sport1.de/news.rss"),
)

# Optional official Bundesliga club YouTube channels (for public RSS + PK transcript checks)
CLUB_YOUTUBE_CHANNELS: dict[str, str] = {
    "FCB": "UCZkcxFIsqW5htimoUQKA0iA",
    "BVB": "UCK8rTOPTz-09p2lF9gK1y8Q",
    "B04": "UCSM2_67pW2iW4n2K9wY3B0Q",
    "RBL": "UCkZwB4IGoNBv1g2K5w6S9Wg",
    "SGE": "UC5V3cR3J2gF4k9K3B8cW3mA",
    "VFB": "UC3c1zN0hG3c8uK2fR8q2tLA",
    "SCF": "UCv9P5c6Q1R8x0vF4n2t7q9A",
    "SVW": "UCd1lK2m5X8r0yF4p6N3s9LA",
    "BMG": "UCb3pF2n7H6c1xK8q4R2t5PA",
}


@dataclass(frozen=True)
class ClubInfo:
    canonical_name: str
    short_code: str
    aliases: tuple[str, ...]


# Complete mapping covering all 18 Bundesliga clubs across 2024/25, 2025/26, 2026/27+
BUNDESLIGA_CLUBS: tuple[ClubInfo, ...] = (
    ClubInfo(
        "FC Bayern München",
        "FCB",
        (
            "fc bayern muenchen",
            "fc bayern munchen",
            "fc bayern",
            "bayern munich",
            "bayern muenchen",
            "bayern munchen",
            "bayern",
            "fcb",
            "bay",
            "mun",
        ),
    ),
    ClubInfo(
        "Bayer 04 Leverkusen",
        "B04",
        (
            "bayer 04 leverkusen",
            "bayer leverkusen",
            "leverkusen",
            "bayer 04",
            "b04",
            "lev",
        ),
    ),
    ClubInfo(
        "Borussia Dortmund",
        "BVB",
        (
            "borussia dortmund",
            "dortmund",
            "bvb",
            "bvb 09",
            "dor",
        ),
    ),
    ClubInfo(
        "RB Leipzig",
        "RBL",
        (
            "rb leipzig",
            "rasenballsport leipzig",
            "leipzig",
            "rbl",
            "lei",
        ),
    ),
    ClubInfo(
        "VfB Stuttgart",
        "VFB",
        (
            "vfb stuttgart",
            "stuttgart",
            "vfb",
            "stu",
        ),
    ),
    ClubInfo(
        "Eintracht Frankfurt",
        "SGE",
        (
            "eintracht frankfurt",
            "frankfurt",
            "eintracht",
            "sge",
            "ffm",
            "fra",
        ),
    ),
    ClubInfo(
        "SC Freiburg",
        "SCF",
        (
            "sc freiburg",
            "freiburg",
            "scf",
            "fre",
        ),
    ),
    ClubInfo(
        "Borussia Mönchengladbach",
        "BMG",
        (
            "borussia moenchengladbach",
            "borussia monchengladbach",
            "borussia m gladbach",
            "borussia m.gladbach",
            "m gladbach",
            "gladbach",
            "moenchengladbach",
            "monchengladbach",
            "bmg",
            "mgl",
        ),
    ),
    ClubInfo(
        "SV Werder Bremen",
        "SVW",
        (
            "sv werder bremen",
            "werder bremen",
            "werder",
            "bremen",
            "svw",
            "bre",
        ),
    ),
    ClubInfo(
        "TSG Hoffenheim",
        "TSG",
        (
            "tsg hoffenheim",
            "tsg 1899 hoffenheim",
            "1899 hoffenheim",
            "hoffenheim",
            "tsg",
            "hof",
        ),
    ),
    ClubInfo(
        "1. FSV Mainz 05",
        "M05",
        (
            "1 fsv mainz 05",
            "1. fsv mainz 05",
            "fsv mainz 05",
            "mainz 05",
            "mainz",
            "m05",
            "mai",
        ),
    ),
    ClubInfo(
        "FC Augsburg",
        "FCA",
        (
            "fc augsburg",
            "augsburg",
            "fca",
            "aug",
        ),
    ),
    ClubInfo(
        "1. FC Union Berlin",
        "FCU",
        (
            "1 fc union berlin",
            "1. fc union berlin",
            "fc union berlin",
            "union berlin",
            "union",
            "fcu",
            "uni",
        ),
    ),
    ClubInfo(
        "VfL Wolfsburg",
        "WOB",
        (
            "vfl wolfsburg",
            "wolfsburg",
            "wob",
            "wol",
        ),
    ),
    ClubInfo(
        "1. FC Köln",
        "KOE",
        (
            "1 fc koeln",
            "1 fc koln",
            "1. fc koeln",
            "1. fc koln",
            "fc koeln",
            "fc koln",
            "fc cologne",
            "cologne",
            "koeln",
            "koln",
            "koe",
            "effzeh",
        ),
    ),
    ClubInfo(
        "Hamburger SV",
        "HSV",
        (
            "hamburger sv",
            "hamburg",
            "hsv",
        ),
    ),
    ClubInfo(
        "FC Schalke 04",
        "S04",
        (
            "fc schalke 04",
            "schalke 04",
            "schalke",
            "s04",
        ),
    ),
    ClubInfo(
        "SC Paderborn 07",
        "SCP",
        (
            "sc paderborn 07",
            "sc paderborn",
            "paderborn 07",
            "paderborn",
            "scp",
            "pad",
        ),
    ),
    ClubInfo(
        "SV 07 Elversberg",
        "ELV",
        (
            "sv 07 elversberg",
            "sv elversberg",
            "elversberg",
            "elv",
            "sve",
        ),
    ),
    ClubInfo(
        "1. FC Heidenheim",
        "HDH",
        (
            "1 fc heidenheim",
            "1 fc heidenheim 1846",
            "1. fc heidenheim",
            "1. fc heidenheim 1846",
            "fc heidenheim",
            "heidenheim",
            "hdh",
            "hei",
        ),
    ),
    ClubInfo(
        "FC St. Pauli",
        "STP",
        (
            "fc st pauli",
            "fc st. pauli",
            "st pauli",
            "st. pauli",
            "sankt pauli",
            "stp",
            "pau",
        ),
    ),
    ClubInfo(
        "VfL Bochum",
        "BOC",
        (
            "vfl bochum",
            "vfl bochum 1848",
            "bochum",
            "boc",
        ),
    ),
    ClubInfo(
        "Holstein Kiel",
        "KSV",
        (
            "holstein kiel",
            "kiel",
            "ksv",
            "kie",
        ),
    ),
    ClubInfo(
        "Fortuna Düsseldorf",
        "F95",
        (
            "fortuna duesseldorf",
            "fortuna dusseldorf",
            "duesseldorf",
            "dusseldorf",
            "f95",
        ),
    ),
    ClubInfo(
        "Hertha BSC",
        "BSC",
        (
            "hertha bsc",
            "hertha berlin",
            "hertha",
            "bsc",
        ),
    ),
    ClubInfo(
        "Hannover 96",
        "H96",
        (
            "hannover 96",
            "hannover",
            "h96",
        ),
    ),
    ClubInfo(
        "1. FC Nürnberg",
        "FCN",
        (
            "1 fc nuernberg",
            "1 fc nurnberg",
            "nuernberg",
            "nurnberg",
            "fcn",
        ),
    ),
)

CLUB_BY_SHORT: dict[str, ClubInfo] = {club.short_code: club for club in BUNDESLIGA_CLUBS}


def detect_current_season(today: date | None = None) -> int:
    """
    Auto-detect the active Bundesliga season start year.
    Example: December 2026 -> 2026 (season 2026/27); March 2027 -> 2026 (season 2026/27).
    Can be overridden via BUNDESLIGA_SEASON environment variable.
    """
    env_season = os.getenv("BUNDESLIGA_SEASON", "").strip()
    if env_season.isdigit():
        parsed = int(env_season)
        if 2015 <= parsed <= 2040:
            return parsed

    ref = today or datetime.now(timezone.utc).date()
    return ref.year if ref.month >= 7 else ref.year - 1


def get_gemini_api_key() -> str | None:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return key or None


def get_football_data_api_key() -> str | None:
    key = os.getenv("FOOTBALL_DATA_API_KEY", "").strip()
    return key or None
