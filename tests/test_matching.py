"""Unit tests for name/club normalization, short_name formatting, and fuzzy matching."""

from __future__ import annotations

from src.utils.matching import (
    fuzzy_match_player,
    make_short_name,
    normalize_ascii_simple,
    normalize_name,
    player_match_key,
    resolve_team,
)


def test_normalize_umlauts_and_diacritics() -> None:
    assert normalize_name("Maximilian Mittelstädt") == "maximilian mittelstaedt"
    assert normalize_ascii_simple("Maximilian Mittelstädt") == "maximilian mittelstadt"
    assert normalize_name("Benjamin Šeško") == "benjamin sesko"
    assert normalize_name("Pascal Groß") == "pascal gross"
    assert normalize_name("Andrej Kramarić") == "andrej kramaric"


def test_make_short_name_variants() -> None:
    assert make_short_name("Florian Wirtz") == "F. Wirtz"
    assert make_short_name("Robert Andrich") == "R. Andrich"
    assert make_short_name("Matthijs de Ligt") == "M. de Ligt"
    assert make_short_name("Sepp van den Berg") == "S. van den Berg"
    assert make_short_name("Wirtz, Florian") == "F. Wirtz"
    assert make_short_name("Xavi") == "Xavi"
    assert make_short_name("F. Wirtz") == "F. Wirtz"


def test_resolve_bundesliga_clubs() -> None:
    assert resolve_team("Bayer Leverkusen") == ("Bayer 04 Leverkusen", "B04")
    assert resolve_team("Bayern Munich") == ("FC Bayern München", "FCB")
    assert resolve_team("RasenBallsport Leipzig") == ("RB Leipzig", "RBL")
    assert resolve_team("Borussia M.Gladbach") == ("Borussia Mönchengladbach", "BMG")
    assert resolve_team("FC Cologne") == ("1. FC Köln", "KOE")
    assert resolve_team("SV 07 Elversberg") == ("SV 07 Elversberg", "ELV")
    assert resolve_team("Hamburger SV") == ("Hamburger SV", "HSV")
    assert resolve_team("FC Schalke 04") == ("FC Schalke 04", "S04")
    assert resolve_team("SC Paderborn 07") == ("SC Paderborn 07", "SCP")


def test_fuzzy_match_player_handles_abbreviations_and_typos() -> None:
    roster = [
        "Florian Wirtz",
        "Robert Andrich",
        "Maximilian Mittelstädt",
        "Benjamin Šeško",
    ]
    hit_abbr = fuzzy_match_player("R. Andrich", roster)
    assert hit_abbr is not None
    assert hit_abbr[0] == "Robert Andrich"

    hit_umlaut = fuzzy_match_player("Maximilian Mittelstadt", roster)
    assert hit_umlaut is not None
    assert hit_umlaut[0] == "Maximilian Mittelstädt"

    hit_accent = fuzzy_match_player("Benjamin Sesko", roster)
    assert hit_accent is not None
    assert hit_accent[0] == "Benjamin Šeško"

    assert player_match_key("Maximilian Mittelstädt", "vfb") == "maximilian mittelstadt|VFB"
