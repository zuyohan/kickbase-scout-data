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
POSITION_OVERRIDES_PATH = PROJECT_ROOT / "data" / "position_overrides.json"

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

# Position-specific weights across the 5 active FotMob performance categories (sum = 100%)
POSITION_CATEGORY_WEIGHTS: dict[str, dict[str, float]] = {
    "FWD": {
        "shooting": 0.45,
        "possession": 0.22,
        "passing": 0.20,
        "discipline": 0.08,
        "defending": 0.05,
    },
    "MID": {
        "passing": 0.35,
        "possession": 0.25,
        "shooting": 0.18,
        "defending": 0.15,
        "discipline": 0.07,
    },
    "DEF": {
        "defending": 0.45,
        "passing": 0.25,
        "possession": 0.15,
        "discipline": 0.10,
        "shooting": 0.05,
    },
    "GK": {
        "defending": 0.65,
        "passing": 0.25,
        "discipline": 0.10,
        "shooting": 0.00,
        "possession": 0.00,
    },
}

VERDICT_THRESHOLDS = {
    "buy": 72,
    "watch": 50,
}

# Free German Bundesliga RSS feeds (verified HTTP 200 public feeds)
RSS_FEEDS: tuple[tuple[str, str], ...] = (
    ("Kicker", "https://newsfeed.kicker.de/news/bundesliga"),
    ("Sportschau", "https://www.sportschau.de/fussball/bundesliga/index~rss2.xml"),
    ("Sportschau", "https://www.sportschau.de/fussball/index~rss2.xml"),
    ("Transfermarkt", "https://www.transfermarkt.de/rss/news"),
    ("ran.de", "https://www.ran.de/feeds/rss/fussball/bundesliga"),
    ("90min", "https://www.90min.de/posts.rss"),
)

# Verified official YouTube channel IDs for all 1. Bundesliga & typical 2. Bundesliga clubs
# (verified against https://www.youtube.com/feeds/videos.xml?channel_id=<ID>)
CLUB_YOUTUBE_CHANNELS: dict[str, str] = {
    "FCB": "UCZkcxFIsqW5htimoUQKA0iA",  # FC Bayern München
    "BVB": "UCK8rTVgp3-MebXkmeJcQb1Q",  # Borussia Dortmund
    "B04": "UCSMZmPVql528Cph9WPvt0GA",  # Bayer 04 Leverkusen
    "RBL": "UCkZwB4IGoNBvRmVT2gaO4XA",  # RB Leipzig
    "VFB": "UCNjHTx_URHNiZvjW-uzIf4Q",  # VfB Stuttgart
    "SGE": "UCDFp4bscTFm8hYxCBx-tIXg",  # Eintracht Frankfurt
    "SCF": "UC_atVJpGbIdjIa9OC6E3yJA",  # SC Freiburg
    "BMG": "UCcAV1UxgHz4czIBJp9zwNyg",  # Borussia Mönchengladbach
    "SVW": "UCdjedrfgyFQEkqbkq1DJf3w",  # SV Werder Bremen
    "TSG": "UCYnzpk_ECf4E2QWc9DBWjBQ",  # TSG Hoffenheim
    "M05": "UCMT1hwsDgOEMhS2dIfD3e6A",  # 1. FSV Mainz 05
    "FCA": "UCMH-8bjKSpk1eNVwN2U8VLA",  # FC Augsburg
    "FCU": "UCexHeD0RsxZFZoKLhhR_IUQ",  # 1. FC Union Berlin
    "WOB": "UCfdfDFNp50xLjAjD0TKOa4g",  # VfL Wolfsburg
    "KOE": "UCQZhvmm636X6I5rrnLFBp1w",  # 1. FC Köln
    "HSV": "UCUegZz1N_lW_5mKORkYykCw",  # Hamburger SV
    "S04": "UCEa_Oh2Ut2G05AGue5QNUzA",  # FC Schalke 04
    "SCP": "UC-7BCMDgIT65THho_ZBXtTw",  # SC Paderborn 07
    "ELV": "UCCKh_CjS8h8LoisKS-AIehQ",  # SV 07 Elversberg
    "HDH": "UCa3-PdvjgmAb5gBKAMfBHJA",  # 1. FC Heidenheim
    "STP": "UCmjYwKDykQSA9VtqaT-OVdA",  # FC St. Pauli
    "BOC": "UCosWpaTY6_EXtb7OXf8HrhQ",  # VfL Bochum
    "KSV": "UCTjC3TYAW7ilfryQ9Omn6TA",  # Holstein Kiel
    "F95": "UCQTvf-w4e_3XXIMd2LdDEdA",  # Fortuna Düsseldorf
    "BSC": "UCfCZ5o5wnlevqc7O1g1CP6Q",  # Hertha BSC
    "FCN": "UCFWLmp622TIINSPFiv1ivsQ",  # 1. FC Nürnberg
}

# Additional German club nicknames/cities used for club-level RSS matching
CLUB_NICKNAMES: dict[str, tuple[str, ...]] = {
    "FCB": ("rekordmeister", "münchner", "muenchner", "säbener", "saebener"),
    "BVB": ("schwarzgelb", "schwarz-gelb", "westfalen", "borussen"),
    "B04": ("werkself", "rheinländer"),
    "RBL": ("sachsen", "rote bullen"),
    "VFB": ("schwaben", "brustring"),
    "SGE": ("adlerträger", "adlertraeger", "hessen"),
    "SCF": ("breisgauer", "sport-club", "sportclub"),
    "BMG": ("fohlen", "fohlenelf", "niederrhein"),
    "SVW": ("grün-weiß", "gruen-weiss", "hanseaten", "osterdeich"),
    "TSG": ("kraichgauer", "sinsheim"),
    "M05": ("nullfünfer", "nullfuenfer", "rheinhessen"),
    "FCA": ("fuggerstädter", "fuggerstaedter"),
    "FCU": ("eiserne", "köpenick", "koepenick", "alte försterei"),
    "WOB": ("wölfe", "woelfe", "autostadt"),
    "KOE": ("geißböcke", "geissboecke", "effzeh", "domstädter"),
    "HSV": ("rothosen", "volkspark"),
    "S04": ("knappen", "königsblau", "koenigsblau", "gelsenkirchen"),
    "SCP": ("ostwestfalen", "paderborner"),
    "ELV": ("saarländer", "saarlaender", "elversberger"),
    "HDH": ("brenz", "heidenheimer", "schlossberg"),
    "STP": ("kiezkicker", "millerntor"),
    "BOC": ("ruhrpott", "castroper"),
    "KSV": ("störche", "stoerche"),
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
