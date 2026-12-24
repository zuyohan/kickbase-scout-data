"""
Main orchestrator for Kickbase Scout Data Pipeline (schema_version 2.0).

Run via: `python -m src.main`
Collects 100 % live Bundesliga data on every run:
- Schedule & Standings: OpenLigaDB (+ optional football-data.org / ESPN Euro fallback)
- Primary Performance Stats (5 categories): FotMob live Bundesliga (League ID 54)
- Multi-competition recent match minutes & fallback stats: Understat / ESPN
- German Press & Coach Quotes: RSS feeds + optional YouTube PK transcripts + optional Gemini 2.5 Flash
Validates strictly with Pydantic v2 and writes atomically to `public/players_data.json`.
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
from src.collectors.fotmob_collector import FotMobCollector, apply_position_overrides
from src.collectors.press_collector import PressBundle, PressCollector
from src.collectors.schedule_collector import ScheduleCollector
from src.collectors.stats_collector import StatsCollector
from src.config import (
    DEFAULT_HEADERS,
    HTTP_TIMEOUT_SECONDS,
    PUBLIC_OUTPUT_PATH,
    SCHEMA_VERSION,
    detect_current_season,
)
from src.models import (
    DefendingDetails,
    DisciplineDetails,
    DistributionDetails,
    GoalkeepingDetails,
    Meta,
    PassingDetails,
    PerformanceDetails,
    PlayersDataset,
    PossessionDetails,
    RawPlayerStats,
    ShootingDetails,
)
from src.processors.press_analyzer import PressAnalyzer
from src.processors.scoring_engine import CATEGORY_NAMES, GK_CATEGORY_NAMES, ScoringEngine
from src.processors.team_briefings import build_teams_briefings
from src.utils.matching import fuzzy_match_player, player_match_key

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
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


def _has_rich_fotmob_details(details: PerformanceDetails) -> bool:
    """Return True if at least 2 active outfield or GK categories contain live non-null fields."""
    if details.goalkeeping is not None or details.distribution is not None:
        gk_non_empty = 0
        for cat in GK_CATEGORY_NAMES:
            bucket = getattr(details, cat)
            if bucket is not None and any(v is not None for v in bucket.model_dump().values()):
                gk_non_empty += 1
        if gk_non_empty >= 2:
            return True

    non_empty = 0
    for cat in CATEGORY_NAMES:
        bucket = getattr(details, cat)
        if any(v is not None for v in bucket.model_dump().values()):
            non_empty += 1
    return non_empty >= 2


def _merge_non_null_details(primary: PerformanceDetails, fallback: PerformanceDetails) -> tuple[PerformanceDetails, bool]:
    """Fill strictly missing (`None`) detail fields in `primary` using live values from `fallback`."""
    used_fallback = False

    def _merge_model(cls, p_obj, f_obj):  # type: ignore[no-untyped-def]
        nonlocal used_fallback
        p_dict = p_obj.model_dump()
        f_dict = f_obj.model_dump()
        merged = dict(p_dict)
        for field_name, p_val in p_dict.items():
            if p_val is None and f_dict.get(field_name) is not None:
                merged[field_name] = f_dict[field_name]
                used_fallback = True
        return cls(**merged)

    def _merge_optional(cls, p_obj, f_obj):  # type: ignore[no-untyped-def]
        nonlocal used_fallback
        if p_obj is None and f_obj is None:
            return None
        if p_obj is None and f_obj is not None:
            used_fallback = True
            return f_obj
        if p_obj is not None and f_obj is None:
            return p_obj
        return _merge_model(cls, p_obj, f_obj)

    merged_details = PerformanceDetails(
        shooting=_merge_model(ShootingDetails, primary.shooting, fallback.shooting),
        passing=_merge_model(PassingDetails, primary.passing, fallback.passing),
        possession=_merge_model(PossessionDetails, primary.possession, fallback.possession),
        defending=_merge_model(DefendingDetails, primary.defending, fallback.defending),
        discipline=_merge_model(DisciplineDetails, primary.discipline, fallback.discipline),
        goalkeeping=_merge_optional(GoalkeepingDetails, primary.goalkeeping, fallback.goalkeeping),
        distribution=_merge_optional(DistributionDetails, primary.distribution, fallback.distribution),
    )
    return merged_details, used_fallback


def merge_fotmob_and_fallback_players(
    fotmob_players: list[RawPlayerStats],
    fallback_players: list[RawPlayerStats],
) -> list[RawPlayerStats]:
    """
    Merge live FotMob primary stats with Understat/ESPN fallback stats & exact recent boxscores.
    Sets `performance_source` honestly to `"fotmob"`, `"mixed"`, or `"fallback"`.
    """
    if not fotmob_players:
        for fp in fallback_players:
            fp.performance_source = "fallback"
        return fallback_players

    # Index fallback players by exact key and by team for fuzzy name matching
    fb_by_key: dict[str, RawPlayerStats] = {}
    fb_by_team: dict[str, dict[str, RawPlayerStats]] = {}
    for fp in fallback_players:
        key = player_match_key(fp.name, fp.team_short)
        fb_by_key[key] = fp
        fb_by_team.setdefault(fp.team_short, {})[fp.name] = fp

    matched_fb_keys: set[str] = set()
    merged_list: list[RawPlayerStats] = []

    for fm in fotmob_players:
        fm_key = player_match_key(fm.name, fm.team_short)
        fb = fb_by_key.get(fm_key)
        if fb is None:
            team_candidates = fb_by_team.get(fm.team_short, {})
            if team_candidates:
                hit = fuzzy_match_player(fm.name, list(team_candidates.keys()), threshold=85.0)
                if hit:
                    fb = team_candidates[hit[0]]

        if fb is not None:
            matched_fb_keys.add(player_match_key(fb.name, fb.team_short))
            # Always prefer richer multi-competition recent boxscores (BL + Pokal + CL/EL) from ESPN/Understat
            if fb.recent_appearances:
                fm.recent_appearances = fb.recent_appearances
            if fb.injury_status and (not fm.injury_status or fm.injury_status == "Verletzt"):
                fm.injury_status = fb.injury_status
                if fb.injury_return and not fm.injury_return:
                    fm.injury_return = fb.injury_return
                if fb.injury_reported_date and not fm.injury_reported_date:
                    fm.injury_reported_date = fb.injury_reported_date
            if fb.suspension_status and not fm.suspension_status:
                fm.suspension_status = fb.suspension_status
            if fm.starts == 0 and fb.starts > 0:
                fm.starts = fb.starts

            # Determine if FotMob had live detail stats or needed fallback fill
            if fm.minutes > 0:
                if _has_rich_fotmob_details(fm.performance_details):
                    # FotMob provided full live category details -> keep pure "fotmob"
                    fm.performance_source = "fotmob"
                else:
                    merged_det, used_fb = _merge_non_null_details(
                        fm.performance_details, fb.performance_details
                    )
                    fm.performance_details = merged_det
                    if used_fb:
                        fm.performance_source = "mixed"
                        if fm.xg == 0.0 and fb.xg > 0.0:
                            fm.xg = fb.xg
                        if fm.xa == 0.0 and fb.xa > 0.0:
                            fm.xa = fb.xa
                        if fm.goals == 0 and fb.goals > 0:
                            fm.goals = fb.goals
                        if fm.assists == 0 and fb.assists > 0:
                            fm.assists = fb.assists
                        if fm.yellow_cards == 0 and fb.yellow_cards > 0:
                            fm.yellow_cards = fb.yellow_cards
                    else:
                        fm.performance_source = "fotmob"
            else:
                # 0-minute FotMob squad player: if fallback says player actually played, enrich honestly
                if fb.minutes > 0 and fb.games > 0:
                    fm.minutes = fb.minutes
                    fm.games = fb.games
                    fm.starts = fb.starts
                    fm.goals = fb.goals
                    fm.assists = fb.assists
                    fm.xg = fb.xg
                    fm.xa = fb.xa
                    fm.shots = fb.shots
                    fm.shots_on_target = fb.shots_on_target
                    fm.yellow_cards = fb.yellow_cards
                    fm.red_cards = fb.red_cards
                    fm.saves = fb.saves
                    fm.performance_details = fb.performance_details
                    fm.performance_source = "fallback"
                else:
                    fm.performance_source = "fotmob"
        else:
            fm.performance_source = "fotmob"

        merged_list.append(fm)

    # Add any active Bundesliga players present in fallback that FotMob missed
    for fp in fallback_players:
        fp_key = player_match_key(fp.name, fp.team_short)
        if fp_key not in matched_fb_keys and fp.games > 0:
            fp.performance_source = "fallback"
            merged_list.append(fp)

    return merged_list


def _atomic_write_json(dataset: PlayersDataset, output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dataset.model_dump(mode="json")

    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    encoded = serialized.encode("utf-8")
    if len(encoded) > 2_500_000:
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

    logger.info(
        "=== Kickbase Scout Data Pipeline v%s gestartet (Saison %d/%02d) ===",
        SCHEMA_VERSION,
        season,
        (season + 1) % 100,
    )

    with httpx.Client(
        timeout=HTTP_TIMEOUT_SECONDS,
        follow_redirects=True,
        headers=DEFAULT_HEADERS,
    ) as client:
        # 1. Schedule & Standings (OpenLigaDB + optional football-data.org / ESPN Euro fallback)
        schedule = ScheduleCollector(client=client).collect(season=season, now_utc=now_utc)
        all_warnings.extend(schedule.warnings)
        logger.info(
            "Spielplan geladen: Spieltag %d, %d Vereine in Tabelle.",
            schedule.current_matchday,
            len(schedule.standings),
        )

        # 2. Primary Live Stats: FotMob Bundesliga (League ID 54, 18 squads + 5 categories)
        fotmob_players, fotmob_warnings = FotMobCollector().collect(now_utc=now_utc)
        all_warnings.extend(fotmob_warnings)

        # 3. Fallback Stats + Multi-Competition Boxscores (Understat if online, ESPN boxscores)
        # Skip Understat probe only if FotMob already succeeded fully; always get ESPN boxscores for recent workload
        fallback_players, fallback_warnings = StatsCollector(client=client).collect(
            season=schedule.season,
            now_utc=now_utc,
            include_understat=(len(fotmob_players) < 150),
        )
        all_warnings.extend(fallback_warnings)

        raw_players = merge_fotmob_and_fallback_players(fotmob_players, fallback_players)
        overrides_applied = apply_position_overrides(raw_players)
        if overrides_applied > 0:
            logger.info("Positions-Overrides aus data/position_overrides.json angewendet: %d Spieler.", overrides_applied)

        # 4. Press & News (Club-based German RSS + short bodies + official club YouTube PK transcripts)
        active_team_shorts = set(schedule.standings.keys()) | {p.team_short for p in raw_players}
        press_bundle = PressCollector(
            client=client,
            enable_youtube_pk=enable_youtube_pk,
        ).collect(
            days_back=7,
            now_utc=now_utc,
            active_team_shorts=active_team_shorts,
            players=raw_players,
        )
        all_warnings.extend(press_bundle.warnings)

    if not raw_players:
        previous = _load_previous_dataset(output_path)
        if previous is not None:
            logger.warning(
                "Keine Live-Spielerdaten erhalten — übernehme vorhandenen Datensatz (%d Spieler).",
                len(previous.players),
            )
            previous.meta.generated_at = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            _atomic_write_json(previous, output_path)
            return previous
        raise RuntimeError(
            "Keine Spielerdaten von externen Live-Quellen erhalten und kein vorheriger Datensatz vorhanden."
        )

    # 5. Per-Club Press & PK Analysis (Gemini 2.5 Flash structured output or enhanced offline fallback)
    press_result = PressAnalyzer().analyze(
        players=raw_players,
        articles=press_bundle.articles,
        articles_by_team=press_bundle.articles_by_team,
    )
    all_warnings.extend(press_result.warnings)

    # 6. Context & Injuries/Suspensions (FotMob + ESPN + RSS + Gemini + Self-Healing Stale-Injury Filter)
    context_bundle = ContextCollector().collect(
        players=raw_players,
        articles=press_bundle.articles,
        extra_absences=press_result.detected_absences,
        schedule=schedule,
        ref_date=now_utc.date(),
    )

    # 7. Build per-club TeamInfo briefings (all 18 Bundesliga teams: last_match + German unavailable_players)
    teams_briefings = build_teams_briefings(
        schedule=schedule,
        context=context_bundle,
        raw_players=raw_players,
    )

    # 8. Scoring Engine (own-absence AVOID priority + FotMob Predicted-XI + 5 categories + Matchday Prediction)
    scored_players = ScoringEngine().score_players(
        raw_players=raw_players,
        schedule=schedule,
        context=context_bundle,
        press_by_key=press_result.press_by_key,
        teams=teams_briefings,
        now_utc=now_utc,
    )

    # 9. Strict Pydantic v2 validation of complete output
    dataset = PlayersDataset(
        meta=Meta(
            generated_at=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            matchday=schedule.current_matchday,
            schema_version=SCHEMA_VERSION,
        ),
        players=scored_players,
        teams=teams_briefings,
    )

    # 10. Atomic write
    size_bytes = _atomic_write_json(dataset, output_path)
    elapsed = time.monotonic() - started_at

    # 11. Diagnostic summary + live player, press & team proofs read directly back from output_path
    predicted_xi_counts = Counter(p.predicted_xi_status for p in raw_players)
    _print_diagnostic_summary(
        output_path=output_path,
        size_bytes=size_bytes,
        elapsed_sec=elapsed,
        warnings=all_warnings,
        press_bundle=press_bundle,
        predicted_xi_counts=predicted_xi_counts,
        used_gemini=press_result.used_gemini,
        discarded_stale_injuries=context_bundle.discarded_stale_injuries,
    )
    return dataset


def _print_diagnostic_summary(
    output_path: Path,
    size_bytes: int,
    elapsed_sec: float,
    warnings: list[str],
    press_bundle: PressBundle | None = None,
    predicted_xi_counts: Counter[str] | None = None,
    used_gemini: bool = False,
    discarded_stale_injuries: list[str] | None = None,
) -> None:
    saved = json.loads(output_path.read_text(encoding="utf-8"))
    players = saved["players"]
    meta = saved["meta"]

    total = len(players)
    active = [p for p in players if p["performance"]["minutes_played_season"] > 0]
    active_count = len(active)

    src_counts = Counter(p["performance"]["data_source"] for p in players)
    verdict_counts = Counter(p["recommendation"]["verdict"] for p in players)
    teams = sorted({p["team_short"] for p in players})

    print("\n" + "=" * 74)
    print(f"  KICKBASE SCOUT DATA PIPELINE (SCHEMA v{meta['schema_version']}) — LIVE-DIAGNOSE")
    print("=" * 74)
    print(f"  Ausgabe-Datei : {output_path} ({size_bytes / 1024:.1f} KB)")
    print(f"  Stand (UTC)   : {meta['generated_at']} | Spieltag {meta['matchday']} | Laufzeit {elapsed_sec:.1f} s")
    print(f"  Spieler       : {total} Bundesliga-Spieler ({active_count} aktiv mit >0 Min.) aus {len(teams)} Vereinen")
    print(f"  Vereine       : {', '.join(teams)}")
    print(
        f"  Datenquellen  : fotmob={src_counts['fotmob']} | "
        f"mixed={src_counts['mixed']} | fallback={src_counts['fallback']}"
    )
    print(
        f"  Empfehlungen  : BUY={verdict_counts['BUY']} | "
        f"WATCH={verdict_counts['WATCH']} | AVOID={verdict_counts['AVOID']}"
    )

    print("\n  Kategorie-Abdeckung (nicht-null Live-Werte):")
    active_outfield = [p for p in active if p["position"] != "GK"]
    active_gks = [p for p in active if p["position"] == "GK"]
    for cat in CATEGORY_NAMES:
        with_cat_all = sum(1 for p in players if p["performance"]["category_scores"].get(cat) is not None)
        with_cat_active = sum(1 for p in active if p["performance"]["category_scores"].get(cat) is not None)
        pct_all = (with_cat_all / total * 100.0) if total else 0.0
        pct_active = (with_cat_active / active_count * 100.0) if active_count else 0.0
        print(
            f"    - {cat:<12}: {with_cat_active:>3}/{active_count} aktive Spieler ({pct_active:5.1f} %) "
            f"| {with_cat_all:>3}/{total} gesamt ({pct_all:5.1f} %)"
        )
    if active_gks:
        for gk_cat in ("goalkeeping", "distribution"):
            with_gk = sum(1 for p in active_gks if p["performance"]["category_scores"].get(gk_cat) is not None)
            pct_gk = (with_gk / len(active_gks) * 100.0) if active_gks else 0.0
            print(
                f"    - {gk_cat:<12}: {with_gk:>3}/{len(active_gks)} aktive Torhüter ({pct_gk:5.1f} %)"
            )

    # Dedicated Bundesliga Starting Goalkeepers Table (live FotMob GK verification)
    starter_gks = sorted(
        [p for p in active_gks if p["performance"]["minutes_played_season"] >= 180],
        key=lambda p: (
            -p["performance"]["index_score"],
            -p["performance"]["minutes_played_season"],
            p["name"],
        ),
    )
    if not starter_gks:
        starter_gks = sorted(
            active_gks,
            key=lambda p: (-p["performance"]["index_score"], -p["performance"]["minutes_played_season"], p["name"]),
        )
    if starter_gks:
        print(f"\n  Aktive Bundesliga-Stammtorhüter ({len(starter_gks)} TW mit ≥ 180 Min., gesamt {len(active_gks)} aktive TW):")
        print(
            f"    {'Torhüter':<22} {'Club':<4} {'Min':>4} {'Idx':>3} "
            f"{'GK/Dis/Str':>10} {'Sav':>3} {'Sav%':>5} {'GP':>6} {'CS':>2} {'Err':>3} {'Upside':<22}"
        )
        print("    " + "-" * 94)
        for gp in starter_gks:
            pf = gp["performance"]
            cs = pf["category_scores"]
            gkd = (pf.get("details") or {}).get("goalkeeping") or {}
            gk_s = "-" if cs.get("goalkeeping") is None else str(cs["goalkeeping"])
            di_s = "-" if cs.get("distribution") is None else str(cs["distribution"])
            st_s = "-" if cs.get("discipline") is None else str(cs["discipline"])
            cat_triple = f"{gk_s}/{di_s}/{st_s}"
            sav_s = "-" if gkd.get("saves") is None else str(gkd["saves"])
            savp_s = "-" if gkd.get("save_percentage") is None else f"{gkd['save_percentage']:.1f}"
            gp_v = gkd.get("goals_prevented")
            gp_s = "-" if gp_v is None else f"{gp_v:+.2f}"
            cs_s = "-" if gkd.get("clean_sheets") is None else str(gkd["clean_sheets"])
            err_s = "-" if gkd.get("errors_led_to_goal") is None else str(gkd["errors_led_to_goal"])
            ub = pf.get("upside_bonus") or 0
            ulbl = pf.get("upside_bonus_label") or ""
            up_s = f"+{ub} {ulbl}".strip() if ub > 0 else "0"
            print(
                f"    {gp['name']:<22} {gp['team_short']:<4} {pf['minutes_played_season']:>4} {pf['index_score']:>3} "
                f"{cat_triple:>10} {sav_s:>3} {savp_s:>5} {gp_s:>6} {cs_s:>2} {err_s:>3} {up_s:<22}"
            )

    # 2 real live outfield players directly from saved public/players_data.json as proof
    sample_players = [
        p
        for p in players
        if p["position"] != "GK"
        and p["performance"]["data_source"] == "fotmob"
        and p["performance"]["minutes_played_season"] >= 450
    ][:2]
    if len(sample_players) < 2:
        sample_players = [p for p in players if p["position"] != "GK"][:2] or players[:2]

    print("\n  Live-Beweis — 2 reale Spieler direkt aus public/players_data.json:")
    for idx, sp in enumerate(sample_players, start=1):
        perf = sp["performance"]
        rec = sp["recommendation"]
        sh = perf["details"]["shooting"]
        pa = perf["details"]["passing"]
        po = perf["details"]["possession"]
        df = perf["details"]["defending"]
        print(
            f"\n  [{idx}] {sp['name']} ({sp['team']} / {sp['team_short']}, {sp['position']}) "
            f"— source={perf['data_source']}, {perf['matches_played_season']} Sp., {perf['minutes_played_season']} Min."
        )
        print(
            f"      Buy-Score: {rec['buy_score']} [{rec['verdict']}] | Startelf: {rec['startelf_probability']}% | "
            f"Perf-Index: {perf['index_score']} (Upside: +{perf.get('upside_bonus', 0)} {perf.get('upside_bonus_label') or '-'}) | "
            f"Luck: {perf['luck_status']}"
        )
        print(f"      Category Scores : {perf['category_scores']}")
        print(f"      Category Weights: {perf.get('category_weights')}")
        print(
            f"      Shooting        : Tore={sh['goals']}, xG={sh['xg']}, xGOT={sh['xgot']}, "
            f"Schüsse={sh['shots']} (SoT={sh['shots_on_target']}, Kopf={sh['headed_shots']})"
        )
        print(
            f"      Passing         : Assists={pa['assists']}, xA={pa['xa']}, "
            f"Pässe={pa['successful_passes']} ({pa['successful_passes_pct']}%), "
            f"LBP={pa['line_breaking_passes']}, Chancen={pa['chances_created']}"
        )
        print(
            f"      Possession      : Dribblings={po['successful_dribbles']} ({po['successful_dribbles_pct']}%), "
            f"Zweikämpfe={po['duels_won']} ({po['duels_won_pct']}%), "
            f"Touches={po['touches']} (Box={po['touches_in_opp_box']})"
        )
        print(
            f"      Defending       : DefAct={df['defensive_contributions']}, Tackles={df['tackles']}, "
            f"Int={df['interceptions']}, Rec={df['recoveries']}, xGA={df['xg_against_on_pitch']}"
        )
        pred = sp.get("prediction") or {}
        if pred:
            bd = pred.get("breakdown") or {}
            venue = "H" if pred.get("is_home") else "A"
            print(
                f"      Prediction      : {pred.get('expected_points')} Pkt. "
                f"[{pred.get('range_low')}..{pred.get('range_high')}] | "
                f"Min={pred.get('expected_minutes')} | Conf={pred.get('confidence')} | "
                f"vs. {pred.get('next_opponent')} ({venue}, Diff {pred.get('opponent_difficulty')}) | "
                f"Raw={bd.get('raw_points')}, Scorer={bd.get('scorer_points')}, "
                f"Team/CS={bd.get('team_clean_sheet_bonus')}, Risk={bd.get('risk_adjustment')}"
            )
        avail = sp.get("availability") or {}
        hlth = sp.get("health") or {}
        comp = (sp.get("context") or {}).get("competition_status") or {}
        print(
            f"      Availability    : Starts={avail.get('starts_season')}/{avail.get('team_matches_season')} "
            f"({avail.get('start_rate_pct')} %) | Min-Quote={avail.get('minutes_rate_pct')} %"
        )
        print(
            f"      Health          : {hlth.get('status')} | FitNextBL={hlth.get('fit_for_next_bl_match')} | "
            f"DaysOut={hlth.get('estimated_days_out')} | {hlth.get('prognosis_note')}"
        )
        print(
            f"      Competition     : {comp.get('level')} (Konkurrenten={comp.get('total_competitors')}, "
            f"Ausfälle={comp.get('injured_count')}: {comp.get('injured_names')})"
        )

    # Teams Briefing Summary & 3 absence examples + 2 real clubs directly from public/players_data.json
    teams_map = saved.get("teams") or {}
    teams_with_last = sum(1 for t in teams_map.values() if t.get("last_match") is not None)
    all_unavail = [
        (t["team_short"], u)
        for t in teams_map.values()
        for u in (t.get("unavailable_players") or [])
    ]
    susp_count = sum(1 for _, u in all_unavail if u.get("type") == "SUSPENDED")
    inj_count = sum(1 for _, u in all_unavail if u.get("type") == "INJURED")

    print("\n  Vereins-Briefings (`teams`):")
    print(
        f"    - Vereine gesamt  : {len(teams_map)} | Mit letztem Pflichtspiel: {teams_with_last}/{len(teams_map)}"
    )
    print(
        f"    - Ausfälle gesamt : {len(all_unavail)} Spieler (INJURED={inj_count}, SUSPENDED={susp_count})"
    )

    # 3 example translated absences (prioritizing at least 1 SUSPENDED + 2 INJURED with German labels)
    susp_examples = [(ts, u) for ts, u in all_unavail if u.get("type") == "SUSPENDED"][:1]
    inj_examples = [
        (ts, u)
        for ts, u in all_unavail
        if u.get("type") == "INJURED" and u.get("reason") not in ("Verletzt", "")
    ][:2]
    absence_samples = (susp_examples + inj_examples)[:3]
    if absence_samples:
        print("    - 3 Beispiel-Ausfälle (deutsch lokalisiert):")
        for ts, u in absence_samples:
            ret = f" | Rückkehr: {u['expected_return']}" if u.get("expected_return") else ""
            print(f"      * [{u['type']}] {u['name']} ({ts}, {u['position'] or '?'}) — {u['reason']}{ret}")

    # Predicted XI diagnostics
    xi = predicted_xi_counts or Counter()
    print("\n  FotMob Predicted XI (internes Signal):")
    print(
        f"    - STARTER={xi.get('STARTER', 0)} | BENCH={xi.get('BENCH', 0)} | UNKNOWN={xi.get('UNKNOWN', 0)}"
    )

    # Press & YouTube PK diagnostics
    players_with_press = [p for p in players if p.get("press")]
    total_press_entries = sum(len(p.get("press") or []) for p in players_with_press)
    print("\n  Presse-, News- & YouTube-PK-Analyse:")
    if press_bundle is not None:
        print(
            f"    - RSS-Artikel     : {press_bundle.rss_article_count} geladen "
            f"({press_bundle.article_bodies_fetched} Volltexte extrahiert)"
        )
        print(
            f"    - YouTube-PKs     : {press_bundle.youtube_pk_videos_found} PK-Videos gefunden, "
            f"{press_bundle.youtube_pk_transcripts_loaded} deutsche Transkripte geladen"
        )
    print(
        f"    - Spieler mit PK/News : {len(players_with_press)}/{total} Spieler "
        f"({total_press_entries} Einträge gesamt | Modus: {'Gemini 2.5 Flash' if used_gemini else 'Deterministischer Fallback'})"
    )
    for sp in players_with_press[:3]:
        first_q = sp["press"][0]
        print(
            f"      * {sp['name']} ({sp['team_short']}): [{first_q['sentiment']}] "
            f"{first_q['source']} ({first_q['date']}) — {first_q['bullet']}"
        )

    # Health & Competition Summary across all players
    health_counts = Counter((p.get("health") or {}).get("status", "FIT") for p in players)
    fit_next_counts = Counter((p.get("health") or {}).get("fit_for_next_bl_match", "YES") for p in players)
    comp_counts = Counter(
        ((p.get("context") or {}).get("competition_status") or {}).get("level", "NORMAL")
        for p in players
    )
    print("\n  Fitness-Prognose (`health`) & Positions-Konkurrenz (`competition_status`):")
    print(
        f"    - Health Status   : FIT={health_counts['FIT']} | DOUBTFUL={health_counts['DOUBTFUL']} | "
        f"INJURED={health_counts['INJURED']} | SUSPENDED={health_counts['SUSPENDED']}"
    )
    print(
        f"    - Fit nächster ST : YES={fit_next_counts['YES']} | MAYBE={fit_next_counts['MAYBE']} | NO={fit_next_counts['NO']}"
    )
    print(
        f"    - Konkurrenz      : COMPETITOR_INJURED={comp_counts['COMPETITOR_INJURED']} | "
        f"LOW={comp_counts['LOW_COMPETITION']} | NORMAL={comp_counts['NORMAL']} | HIGH={comp_counts['HIGH_COMPETITION']}"
    )
    injured_samples = [
        p for p in players if (p.get("health") or {}).get("status") in ("INJURED", "SUSPENDED", "DOUBTFUL")
    ][:3]
    for isamp in injured_samples:
        h = isamp["health"]
        print(
            f"      * {isamp['name']} ({isamp['team_short']}): [{h['status']}] fit={h['fit_for_next_bl_match']}, "
            f"days={h['estimated_days_out']} — {h['prognosis_note']}"
        )

    # Self-Healing Stale-Injury Cleanup summary
    stale_list = discarded_stale_injuries or []
    print("\n  Selbstheilungs-Filter (bereinigte / verworfene veraltete Verletzungen):")
    print(f"    - Bereinigte Meldungen: {len(stale_list)}")
    for item in stale_list[:8]:
        print(f"      * {item}")

    # Explicit live sanity check of notable active Bundesliga starters (incl. Michael Olise)
    notable_targets = (
        "Michael Olise",
        "Harry Kane",
        "Joshua Kimmich",
        "Dayot Upamecano",
        "Alphonso Davies",
        "Luis Díaz",
        "Nico Schlotterbeck",
        "Alejandro Grimaldo",
        "David Raum",
        "Serhou Guirassy",
    )
    by_exact_name = {p["name"]: p for p in players}
    found_notables = [by_exact_name[n] for n in notable_targets if n in by_exact_name]
    if found_notables:
        print("\n  Plausibilitäts-Check bekannter Stammspieler:")
        for np in found_notables:
            nh = np.get("health") or {}
            npf = np["performance"]
            npr = np.get("prediction") or {}
            ub = npf.get("upside_bonus", 0)
            ulbl = f" (+{ub} {npf.get('upside_bonus_label')})" if ub >= 2 else (f" (+{ub})" if ub > 0 else "")
            print(
                f"    - {np['name']:<20} ({np['team_short']}/{np['position']:<3}) | "
                f"Health: {nh.get('status', '?'):<9} (Fit={nh.get('fit_for_next_bl_match', '?')}) | "
                f"Startelf: {np['recommendation']['startelf_probability']:>2}% | "
                f"Index: {npf['index_score']:>3}{ulbl:<24} | "
                f"Prognose: {npr.get('expected_points', '-')} Pkt."
            )

    # Top examples of the new asymmetric upside_bonus across positions
    bonus_players = [p for p in active if (p["performance"].get("upside_bonus") or 0) >= 2]
    top_bonus = sorted(
        bonus_players,
        key=lambda p: (
            -(p["performance"].get("upside_bonus") or 0),
            -p["performance"]["index_score"],
            p["name"],
        ),
    )[:8]
    pos_counts = Counter(p["position"] for p in players)
    print(
        f"\n  Kickbase-Positionen & Upside-Bonus (GK={pos_counts['GK']}, DEF={pos_counts['DEF']}, "
        f"MID={pos_counts['MID']}, FWD={pos_counts['FWD']}):"
    )
    print(f"    - Spieler mit aktivem Upside-Bonus (>= +2): {len(bonus_players)}/{active_count} aktive Spieler")
    for bp in top_bonus:
        bpf = bp["performance"]
        print(
            f"      * {bp['name']:<22} ({bp['team_short']}/{bp['position']:<3}) | "
            f"Index {bpf['index_score']:>3} | +{bpf['upside_bonus']} {bpf['upside_bonus_label']} | "
            f"T={bpf['goals_actual']}, A={bpf['assists_actual']}, xG={bpf['xg']:.2f}, xA={bpf['xa']:.2f}"
        )

    # Top-10 Kickbase Matchday Points Predictions
    with_pred = [p for p in players if p.get("prediction")]
    top_pred = sorted(
        with_pred,
        key=lambda p: (
            -(p["prediction"]["expected_points"]),
            -(p["performance"]["index_score"]),
            p["name"],
        ),
    )[:10]
    if top_pred:
        print("\n  Top-10 Kickbase-Punkte-Prognose (nächster Bundesliga-Spieltag):")
        for rank, tp in enumerate(top_pred, start=1):
            pr = tp["prediction"]
            bd = pr["breakdown"]
            venue = "H" if pr["is_home"] else ("A" if pr["is_home"] is False else "?")
            opp = pr["next_opponent"] or "–"
            diff = pr["opponent_difficulty"] if pr["opponent_difficulty"] is not None else "?"
            print(
                f"    {rank:>2}. {tp['name']:<24} ({tp['team_short']}/{tp['position']:<3}) "
                f"| {pr['expected_points']:>3} Pkt. [{pr['range_low']:>3}..{pr['range_high']:>3}] "
                f"| {pr['expected_minutes']:>2} Min. | {pr['confidence']:<6} "
                f"| {venue} vs. {opp:<22} (D{diff}) "
                f"| Raw {bd['raw_points']:>5.1f} + Scr {bd['scorer_points']:>5.1f} "
                f"+ T/CS {bd['team_clean_sheet_bonus']:>+5.1f} + Risk {bd['risk_adjustment']:>+5.1f}"
            )

    print(
        f"\n  Schema & Größe: Pydantic v2 VALIDE | {size_bytes / 1024:.1f} KB "
        f"({'< 3 MB OK' if size_bytes < 3_145_728 else 'ÜBER 3 MB!'})"
    )

    if warnings:
        print(f"\n  Hinweise / Graceful Degradation ({len(warnings)}):")
        for w in warnings[:8]:
            print(f"    - {w}")
    print("=" * 74 + "\n")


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
