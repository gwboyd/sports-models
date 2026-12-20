"""Admit only identified College Football Playoff games from the postseason."""

from __future__ import annotations

import re
from typing import Any, Mapping

from src.model_patterns.expected_points.playoffs import CFP_ROUNDS, confirmed_matchup, playoff_round


_CFP_ROUND = re.compile(
    r"\b(?:cfp|college football playoff)\s*(?:[-:–—]\s*)?"
    r"(first round|quarter[ -]?finals?|semi[ -]?finals?|national championship)\b",
    re.IGNORECASE,
)


def cfb_model_week(game: Mapping[str, Any]) -> int | None:
    """Translate one API or archive game. Bowl name, date and rank never imply CFP."""
    season_type = game.get("seasonType", game.get("season_type"))
    if season_type == "regular":
        week = int(game["week"])
        if not 1 <= week < min(CFP_ROUNDS):
            raise ValueError(f"Unexpected CFB regular-season week {week}")
        return week
    if season_type != "postseason":
        return None
    match = _CFP_ROUND.search(str(game.get("notes", "")))
    if not match:
        return None
    stage = match.group(1).lower().replace("-", "").replace(" ", "").removesuffix("s")
    week = {"firstround": 19, "quarterfinal": 20, "semifinal": 21, "nationalchampionship": 22}[stage]
    if not playoff_round("cfb", int(game["season"]), week):
        return None
    if not confirmed_matchup(
        game.get("homeTeam", game.get("home_team")), game.get("awayTeam", game.get("away_team"))
    ):
        return None
    for side in ("home", "away"):
        group = game.get(f"{side}Classification", game.get(f"{side}_classification"))
        if str(group).lower() != "fbs":
            return None
    return week
