"""CFBD/CSV source coverage, independent of the model's training window."""

from __future__ import annotations

import re

import pandas as pd

from src.model_patterns.expected_points.playoffs import CFP_ROUNDS
from .playoffs import cfb_model_week


# Preserve the established source boundary: 2024 onward comes from CFBD even
# when the starter pack happens to contain files for those years.
FIRST_API_SEASON = 2024


def needs_api_season(year: int, archived: pd.DataFrame) -> bool:
    if year >= FIRST_API_SEASON or "season" not in archived:
        return True
    return not pd.to_numeric(archived["season"], errors="raise").eq(year).any()


def camel_to_snake(name: str) -> str:
    first = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", first).lower()


def flatten_advanced_stats(frame: pd.DataFrame) -> pd.DataFrame:
    """Flatten API metrics while accepting an entirely CSV-backed history."""
    output = frame.reset_index(drop=True).copy()
    if output.empty:
        return output
    for side in ("offense", "defense"):
        metrics = output.pop(side).apply(pd.Series)
        nested = ("passingPlays", "rushingPlays", "passingDowns", "standardDowns")
        parts = [metrics.drop(columns=list(nested))]
        parts.extend(metrics[name].apply(pd.Series).add_prefix(camel_to_snake(name) + "_")
                     for name in nested)
        metrics = pd.concat(parts, axis=1)
        metrics.columns = [f"{side}_{camel_to_snake(name)}" for name in metrics.columns]
        output = output.join(metrics)
    return output


def align_csv_to_api(csv: pd.DataFrame, api: pd.DataFrame) -> pd.DataFrame:
    """Use the API schema when present; do not erase a CSV-only history."""
    return csv.reindex(columns=api.columns) if not api.empty else csv.copy()


def combine_historical_frames(csv: pd.DataFrame, api: pd.DataFrame) -> pd.DataFrame:
    """Combine populated sources without empty frames coercing integer keys."""
    if csv.empty:
        return api.reset_index(drop=True).copy()
    if api.empty:
        return csv.reset_index(drop=True).copy()
    return pd.concat([csv, api], ignore_index=True, sort=False)


def select_model_games(games: pd.DataFrame, *, include_playoffs: bool) -> pd.DataFrame:
    """Filter before Elo and efficiency history, including archive warmup games."""
    if games.empty:
        return games.copy()
    regular = games["season_type"].eq("regular")
    selected = games.loc[regular].copy()
    if not selected["week"].between(1, min(CFP_ROUNDS) - 1).all():
        raise ValueError("Regular CFB week collides with a playoff round")
    if include_playoffs:
        postseason = games.loc[games["season_type"].eq("postseason")].copy()
        postseason["week"] = [cfb_model_week(row) for row in postseason.to_dict("records")]
        postseason = postseason.dropna(subset=["week"])
        if not postseason.empty:
            postseason["week"] = postseason["week"].astype(int)
            selected = pd.concat([selected, postseason], ignore_index=True)
    return selected


def align_to_schedule(source: pd.DataFrame, games: pd.DataFrame, *, key: str) -> pd.DataFrame:
    """Use only admitted game IDs, with one consistent week across all CFBD feeds."""
    if source.empty:
        return source.copy()
    weeks = games.set_index("id", verify_integrity=True)["week"]
    output = source.loc[source[key].isin(weeks.index)].copy()
    output["week"] = output[key].map(weeks).astype(int)
    return output
