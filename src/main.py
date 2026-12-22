"""
Main orchestrator for Kickbase Scout Data Pipeline.

Run via: `python -m src.main`
Collects live Bundesliga schedule/standings, player statistics, German news/press quotes,
and injury context, computes Kickbase scouting scores, validates strictly via Pydantic v2,
and atomically writes `public/players_data.json`.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
import httpx

from src.collectors.context_collector import ContextCollector
from src.collectors.press_collector import PressCollector
from src.collectors.schedule_collector import ScheduleCollector
from src.collectors.stats_collector import StatsCollector
from src.config import (
    DEFAULT_HEADERS,
    HTTP_TIMEOUT_SECONDS,
    PUBLIC_OUTPUT_PATH,
    SCHEMA_VERSION,
    detect_current_season,
)
from src.models import Meta, PlayersDataset
from src.processors.press_analyzer import PressAnalyzer
from src.processors.scoring_engine import ScoringEngine

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Keep noisy HTTP libraries calm
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _load_previous_dataset(path: Path) -> PlayersDataset | None:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return PlayersDataset.model_validate(raw)
    except Exception as exc:
        logger.warning("Vorherige %s konnte nicht als Fallback geladen werden: %s", path, exc)
        return None


def _atomic_write_json(dataset: PlayersDataset, output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dataset.model_dump(mode="json")

    # Pretty JSON first; switch to compact if approaching the 3 MB ceiling
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    encoded = serialized.encode("utf-8")
    if len(encoded) > 2_400_000:
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        encoded = serialized.encode("utf-8")

    fd, tmp_name = tempfile.mkstemp(dir=str(output_path.parent), prefix=".players_data_", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return len(encoded)


def run_pipeline(
    output_path: Path = PUBLIC_OUTPUT_PATH,
    enable_youtube_pk: bool = True,
) -> PlayersDataset:
    started_at = time.monotonic()
    now_utc = datetime.now(timezone.utc)
    season = detect_current_season(now_utc.date())
    all_warnings: list[str] = []

    logger.info("=== Kickbase Scout Data Pipeline gestartet (Saison %d/%02d) ===", season, (season + 1) % 100)

    with httpx.Client(
        timeout=HTTP_TIMEOUT_SECONDS,
        follow_redirects=True,
        headers=DEFAULT_HEADERS,
    ) as client:
        # 1. Schedule & Standings (OpenLigaDB + optional football-data.org + ESPN Euro fallback)
        schedule = ScheduleCollector(client=client).collect(season=season, now_utc=now_utc)
        all_warnings.extend(schedule.warnings)
        logger.info(
            "Spielplan geladen: Spieltag %d, %d Vereine in Tabelle.",
            schedule.current_matchday,
            len(schedule.standings),
        )

        # 2. Player Stats (Understat primary + ESPN Bundesliga live fallback)
        raw_players, stats_warnings = StatsCollector(client=client).collect(
            season=schedule.season,
            now_utc=now_utc,
        )
        all_warnings.extend(stats_warnings)

        # 3. Press & News (Free German RSS + optional YouTube PK transcripts)
        articles, press_warnings = PressCollector(
            client=client,
            enable_youtube_pk=enable_youtube_pk,
        ).collect(days_back=7, now_utc=now_utc)
        all_warnings.extend(press_warnings)

    # Graceful fallback to previous valid dataset if all live player stat sources failed
    if not raw_players:
        previous = _load_previous_dataset(output_path)
        if previous is not None:
            logger.warning(
                "Keine Live-Spielerdaten erhalten — übernehme vorhandenen Datensatz (%d Spieler) als Fallback.",
                len(previous.players),
            )
            previous.meta.generated_at = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            _atomic_write_json(previous, output_path)
            return previous
        raise RuntimeError(
            "Keine Spielerdaten von externen Quellen erhalten und kein vorheriger Datensatz vorhanden."
        )

    # 4. Context & Injuries
    context_bundle = ContextCollector().collect(players=raw_players, articles=articles)

    # 5. Press Sentiment & Bullet Analysis (Gemini 2.5 Flash or deterministic keyword fallback)
    press_by_key, analyzer_warnings = PressAnalyzer().analyze(
        players=raw_players,
        articles=articles,
    )
    all_warnings.extend(analyzer_warnings)

    # 6. Scoring Engine
    scored_players = ScoringEngine().score_players(
        raw_players=raw_players,
        schedule=schedule,
        context=context_bundle,
        press_by_key=press_by_key,
        now_utc=now_utc,
    )

    # 7. Strict Pydantic v2 validation of complete output
    dataset = PlayersDataset(
        meta=Meta(
            generated_at=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            matchday=schedule.current_matchday,
            schema_version=SCHEMA_VERSION,
        ),
        players=scored_players,
    )

    # 8. Atomic write
    size_bytes = _atomic_write_json(dataset, output_path)
    elapsed = time.monotonic() - started_at

    # 9. Console summary
    _print_summary(dataset, output_path, size_bytes, elapsed, all_warnings)
    return dataset


def _print_summary(
    dataset: PlayersDataset,
    output_path: Path,
    size_bytes: int,
    elapsed_sec: float,
    warnings: list[str],
) -> None:
    verdict_counts = Counter(p.recommendation.verdict for p in dataset.players)
    teams = sorted({p.team_short for p in dataset.players})
    with_press = sum(1 for p in dataset.players if p.press)
    with_rest_bonus = sum(1 for p in dataset.players if p.workload.rest_bonus)
    with_suspension_risk = sum(1 for p in dataset.players if p.context.suspension_risk)

    print("\n" + "=" * 68)
    print("  KICKBASE SCOUT DATA PIPELINE — ERFOLGREICH ABGESCHLOSSEN")
    print("=" * 68)
    print(f"  Ausgabe-Datei : {output_path} ({size_bytes / 1024:.1f} KB)")
    print(f"  Stand (UTC)   : {dataset.meta.generated_at} | Spieltag {dataset.meta.matchday}")
    print(f"  Spieler       : {len(dataset.players)} Spieler aus {len(teams)} Vereinen")
    print(f"  Vereine       : {', '.join(teams)}")
    print(
        f"  Empfehlungen  : BUY={verdict_counts['BUY']} | "
        f"WATCH={verdict_counts['WATCH']} | AVOID={verdict_counts['AVOID']}"
    )
    print(
        f"  Signale       : Presse={with_press} | Schonungs-Bonus={with_rest_bonus} | "
        f"Gelbsperre-Risiko={with_suspension_risk}"
    )
    print(f"  Laufzeit      : {elapsed_sec:.1f} s")

    print("\n  Top 5 BUY-Kandidaten:")
    for idx, p in enumerate(dataset.players[:5], start=1):
        print(
            f"    {idx}. {p.name} ({p.team_short}, {p.position}) — "
            f"Score {p.recommendation.buy_score} [{p.recommendation.verdict}] | "
            f"Startelf {p.recommendation.startelf_probability}% | "
            f"Index {p.performance.index_score} | {p.recommendation.summary_reason}"
        )

    if warnings:
        print(f"\n  Hinweise / Graceful Degradation ({len(warnings)}):")
        for w in warnings[:8]:
            print(f"    - {w}")
    print("=" * 68 + "\n")


def main() -> int:
    load_dotenv()
    _configure_logging()
    try:
        run_pipeline()
        return 0
    except Exception as exc:
        logger.exception("Pipeline fehlgeschlagen: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
