"""Stable playoff round identities shared by scheduling, picks and results."""

from __future__ import annotations

NFL_ROUNDS = {
    "WC": "Wild Card",
    "DIV": "Divisional Round",
    "CON": "Conference Championships",
    "SB": "Super Bowl",
}
# CFBD restarts at week 1 and can put the entire bracket in that week.
# Fixed keys keep old and new brackets sortable even before later matchups exist.
CFP_ROUNDS = {
    19: "CFP First Round",
    20: "CFP Quarterfinals",
    21: "CFP Semifinals",
    22: "CFP National Championship",
}


def confirmed_matchup(home: object, away: object) -> bool:
    """Unresolved bracket placeholders must never become model participants."""
    for team in (home, away):
        if not isinstance(team, str):
            return False
        name = team.strip().casefold()
        if name in {"", "tbd", "tba", "unknown", "to be determined"} or name.startswith("winner "):
            return False
    return home != away


def nfl_playoff_start(season: int) -> int:
    return 19 if season >= 2021 else 18


def playoff_round(league: str, season: int, week: int) -> str | None:
    """Decode a saved slate without needing the current schedule or a kickoff year."""
    if league == "nfl":
        index = week - nfl_playoff_start(season)
        if 0 <= index < len(NFL_ROUNDS):
            return tuple(NFL_ROUNDS.values())[index]
    if league == "cfb" and season >= 2014 and (week >= 21 or season >= 2024):
        return CFP_ROUNDS.get(week)
    return None


def validate_nfl_week(season: int, week: int, game_type: str) -> None:
    """Require the feed's explicit stage to agree with the stored week contract."""
    if game_type == "REG" and 1 <= week < nfl_playoff_start(season):
        return
    if game_type in NFL_ROUNDS and NFL_ROUNDS[game_type] == playoff_round("nfl", season, week):
        return
    raise ValueError(f"Unexpected NFL game type {game_type!r} for {season} week {week}")
