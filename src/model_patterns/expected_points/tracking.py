from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.sports.football.kickoff import parse_eastern_kickoffs

from .betting import calculate_wins, determine_plays
from .types import ExpectedPointsTrackingConfig

PICK_COLUMNS = [
    "season",
    "week",
    "year_week",
    "game_id",
    "home_team",
    "away_team",
    "home_score_pred",
    "away_score_pred",
    "spread_pred",
    "spread_line",
    "spread_play",
    "spread_win_prob",
    "spread_lock",
    "total_pred",
    "total_line",
    "total_play",
    "total_win_prob",
    "total_lock",
    "date_time",
]

RESULT_COLUMNS = [
    "season",
    "week",
    "year_week",
    "game_id",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "home_score_pred",
    "away_score_pred",
    "spread_pred",
    "spread_line",
    "true_spread",
    "spread_play",
    "spread_win_prob",
    "spread_lock",
    "correct_spread_play",
    "spread_win",
    "total_pred",
    "total_line",
    "true_total",
    "total_play",
    "total_win_prob",
    "total_lock",
    "correct_total_play",
    "total_win",
    "date_time",
]

PICK_COMPARISON_COLUMNS = ["spread_play", "total_play"]
PLAY_COMPARISON_COLUMNS = ["spread_lock", "total_lock"]


@dataclass
class TrackingRun:
    picks: pd.DataFrame
    differences: pd.DataFrame
    locked_game_ids: list[str]
    pick_changes_games: list[str]
    play_changes_games: list[str]
    pick_metadata_columns: tuple[str, ...] = ()
    snapshot_metadata_columns: tuple[str, ...] = ()

    @property
    def pick_changes(self) -> int:
        return len(self.pick_changes_games)

    @property
    def play_changes(self) -> int:
        return len(self.play_changes_games)

    @property
    def updates_skipped(self) -> int:
        return len(self.locked_game_ids)


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def _normalize_keys(frame: pd.DataFrame) -> pd.DataFrame:
    # Model joins may leave duplicate auxiliary feature labels. Tracking only
    # needs one canonical value per column and later narrows to PICK_COLUMNS.
    output = frame.loc[:, ~frame.columns.duplicated()].copy()
    if "game_id" in output.columns:
        output["game_id"] = output["game_id"].map(lambda value: str(value) if pd.notna(value) else None)
    if "week" in output.columns:
        output["week"] = output["week"].map(lambda value: str(value) if pd.notna(value) else None)
    return output


def validate_pick_frame(
    frame: pd.DataFrame,
    expected_game_ids: Iterable[str] | None = None,
    metadata_columns: Iterable[str] = (),
) -> pd.DataFrame:
    output = _normalize_keys(frame)
    metadata_columns = tuple(metadata_columns)
    _require_columns(output, PICK_COLUMNS + list(metadata_columns), "Pick frame")

    if output.empty:
        raise ValueError("Pick frame cannot be empty")
    if output.duplicated(subset=["year_week", "game_id"]).any():
        duplicates = output.loc[
            output.duplicated(subset=["year_week", "game_id"], keep=False), "game_id"
        ].tolist()
        raise ValueError(f"Pick frame contains duplicate game IDs: {duplicates}")

    null_columns = [column for column in PICK_COLUMNS if output[column].isna().any()]
    if null_columns:
        raise ValueError(f"Pick frame contains null required values: {', '.join(null_columns)}")

    parsed_kickoffs = parse_eastern_kickoffs(output["date_time"])
    if parsed_kickoffs.isna().any():
        invalid = output.loc[parsed_kickoffs.isna(), "game_id"].tolist()
        raise ValueError(f"Pick frame contains invalid date_time values for games: {invalid}")

    if expected_game_ids is not None:
        expected = {str(game_id) for game_id in expected_game_ids}
        actual = set(output["game_id"])
        if expected != actual:
            raise ValueError(
                "Prediction game IDs do not match eligible games "
                f"(missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)})"
            )
    return output


def get_current_period_picks(all_picks: pd.DataFrame, year_week: str) -> pd.DataFrame:
    if all_picks.empty:
        return all_picks.copy()
    return _normalize_keys(all_picks[all_picks["year_week"] == year_week].copy())


def get_locked_picks(
    existing_picks: pd.DataFrame,
    config: ExpectedPointsTrackingConfig,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    if existing_picks.empty or not config.lock_started_games:
        return existing_picks.iloc[0:0].copy()

    compare_time = (
        pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    ) + pd.Timedelta(minutes=config.lock_window_minutes)
    if compare_time.tzinfo is None:
        raise ValueError("Tracking comparison time must be timezone-aware")
    compare_time = compare_time.tz_convert("UTC")
    kickoff_times = parse_eastern_kickoffs(existing_picks["date_time"])
    return existing_picks[kickoff_times < compare_time].copy()


def _changed_game_ids(existing: pd.DataFrame, predicted: pd.DataFrame, columns: list[str]) -> list[str]:
    existing_by_id = existing.set_index("game_id") if not existing.empty else pd.DataFrame()
    predicted_by_id = predicted.set_index("game_id") if not predicted.empty else pd.DataFrame()
    game_ids = sorted(set(existing.get("game_id", [])) | set(predicted.get("game_id", [])))
    changed: list[str] = []
    for game_id in game_ids:
        if game_id not in existing_by_id.index or game_id not in predicted_by_id.index:
            changed.append(str(game_id))
            continue
        if any(existing_by_id.at[game_id, column] != predicted_by_id.at[game_id, column] for column in columns):
            changed.append(str(game_id))
    return changed


def summarize_pick_diffs(
    existing: pd.DataFrame,
    predicted: pd.DataFrame,
    metadata_columns: Iterable[str] = (),
) -> tuple[pd.DataFrame, list[str], list[str]]:
    existing = _normalize_keys(existing)
    predicted = _normalize_keys(predicted)
    metadata_columns = tuple(metadata_columns)
    pick_changes = _changed_game_ids(existing, predicted, PICK_COMPARISON_COLUMNS)
    play_changes = _changed_game_ids(existing, predicted, PLAY_COMPARISON_COLUMNS)
    changed_ids = set(pick_changes) | set(play_changes)
    snapshot_columns = PICK_COLUMNS + list(metadata_columns) + ["write_time"]

    frames: list[pd.DataFrame] = []
    if not existing.empty:
        columns = [column for column in snapshot_columns if column in existing.columns]
        frames.append(
            existing.loc[existing["game_id"].isin(changed_ids), columns].assign(source="database")
        )
    if not predicted.empty:
        columns = [column for column in snapshot_columns if column in predicted.columns]
        frames.append(
            predicted.loc[predicted["game_id"].isin(changed_ids), columns].assign(source="predictions")
        )
    if not frames:
        return pd.DataFrame(
            columns=PICK_COLUMNS + list(metadata_columns) + ["write_time", "source"]
        ), pick_changes, play_changes

    differences = pd.concat(frames, ignore_index=True, sort=False)
    return differences.sort_values(["date_time", "home_team", "source"]).reset_index(drop=True), pick_changes, play_changes


def prepare_tracking_run(
    predicted_picks: pd.DataFrame,
    all_existing_picks: pd.DataFrame,
    year_week: str,
    config: ExpectedPointsTrackingConfig,
    now: pd.Timestamp | None = None,
    model_version: str | None = None,
) -> TrackingRun:
    predicted_input = _normalize_keys(predicted_picks)
    expected_game_ids = predicted_input["game_id"].tolist()
    metadata_columns = tuple(config.pick_metadata_columns)
    snapshot_metadata_columns = tuple(config.snapshot_metadata_columns)
    runtime_model_version = model_version or os.getenv("EXPECTED_POINTS_MODEL_VERSION")
    if runtime_model_version and "model_version" not in metadata_columns:
        metadata_columns = metadata_columns + ("model_version",)
    if runtime_model_version and "model_version" not in snapshot_metadata_columns:
        snapshot_metadata_columns = snapshot_metadata_columns + ("model_version",)
    if runtime_model_version:
        predicted_input["model_version"] = runtime_model_version
    pick_columns = PICK_COLUMNS + list(metadata_columns)
    validated = validate_pick_frame(
        predicted_input,
        expected_game_ids,
        metadata_columns,
    )
    _require_columns(validated, snapshot_metadata_columns, "Pick snapshot metadata")
    policy_columns = [
        f"{market}_{suffix}"
        for market in ("spread", "total")
        for suffix in ("push_prob", "locks_enabled", "market_supported")
        if f"{market}_{suffix}" in validated
    ]
    predicted = validated[list(dict.fromkeys(
        pick_columns + list(snapshot_metadata_columns) + policy_columns
    ))].copy()
    existing = get_current_period_picks(all_existing_picks, year_week)
    locked = get_locked_picks(existing, config=config, now=now)

    final_picks = predicted.set_index("game_id")
    if not locked.empty:
        final_picks.update(locked.set_index("game_id"))
    final_picks = final_picks.reset_index()
    # Already-started games are absent from the prediction slate, but their
    # preserved Locks still consume this week's capacity. Include saved rows
    # only for selection, then return exactly the requested prediction keys.
    if config.play_thresholds.max_combined_plays is not None and not locked.empty:
        reserved = locked.loc[~locked["game_id"].isin(final_picks["game_id"])]
        final_picks = pd.concat([final_picks, reserved], ignore_index=True, sort=False)
    final_picks = determine_plays(
        final_picks,
        thresholds=config.play_thresholds,
        dont_update=locked["game_id"].tolist() if not locked.empty else [],
    )
    final_picks = final_picks.loc[final_picks["game_id"].isin(expected_game_ids)].copy()
    final_picks = validate_pick_frame(final_picks, expected_game_ids, metadata_columns)
    # Started picks remain in the database even when absent from this refresh.
    # Include their unchanged values in the audit comparison, not the write batch.
    comparison_picks = pd.concat([
        final_picks,
        locked.loc[~locked["game_id"].isin(final_picks["game_id"])] if not locked.empty else locked,
    ], ignore_index=True, sort=False)
    differences, pick_changes, play_changes = summarize_pick_diffs(
        existing,
        comparison_picks,
        tuple(dict.fromkeys((*metadata_columns, *snapshot_metadata_columns))),
    )
    return TrackingRun(
        picks=final_picks,
        differences=differences,
        locked_game_ids=locked["game_id"].tolist() if not locked.empty else [],
        pick_changes_games=pick_changes,
        play_changes_games=play_changes,
        pick_metadata_columns=metadata_columns,
        snapshot_metadata_columns=snapshot_metadata_columns,
    )


def build_pick_records(
    frame: pd.DataFrame,
    write_time: datetime,
    metadata_columns: Iterable[str] = (),
) -> list[dict[str, Any]]:
    metadata_columns = tuple(metadata_columns)
    output = validate_pick_frame(frame, metadata_columns=metadata_columns)
    if "model_version" in output.columns and "model_version" not in metadata_columns:
        metadata_columns = metadata_columns + ("model_version",)
    records = output[PICK_COLUMNS + list(metadata_columns)].to_dict(orient="records")
    for record in records:
        record["write_time"] = write_time
    return records


def build_result_records(
    frame: pd.DataFrame,
    metadata_columns: Iterable[str] = (),
) -> list[dict[str, Any]]:
    output = _normalize_keys(frame)
    metadata_columns = tuple(metadata_columns)
    _require_columns(output, RESULT_COLUMNS + list(metadata_columns), "Result frame")
    # A result inherits the recipe version of the pick that produced it.  This
    # is especially important when an older pick is graded by a later model
    # deployment; keep the version as ordinary metadata rather than replacing
    # it with the current runtime version.
    if "model_version" in output.columns and "model_version" not in metadata_columns:
        metadata_columns = metadata_columns + ("model_version",)
    records = output[RESULT_COLUMNS + list(metadata_columns)].to_dict(orient="records")
    for record in records:
        record["home_score"] = int(record["home_score"])
        record["away_score"] = int(record["away_score"])
    return records


def serialize_pick_frame(
    frame: pd.DataFrame,
    metadata_columns: Iterable[str] = (),
) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    columns = [
        column
        for column in PICK_COLUMNS + list(metadata_columns) + ["write_time", "source"]
        if column in frame.columns
    ]
    output = _normalize_keys(frame[columns])
    records = output.to_dict(orient="records")
    return [
        {key: None if pd.isna(value) else value for key, value in record.items()}
        for record in records
    ]


def build_update_record(
    run: TrackingRun,
    *,
    year_week: str,
    week: int,
    season: int,
    environment: str,
    client_name: str,
    runtime: float,
    model_version: str | None = None,
    source_git_sha: str | None = None,
    evaluation_metrics: dict[str, float | None] | None = None,
    write_time: datetime | None = None,
) -> dict[str, Any]:
    model_version = model_version or os.getenv("EXPECTED_POINTS_MODEL_VERSION")
    source_git_sha = source_git_sha or os.getenv("SOURCE_GIT_SHA")
    return {
        "year_week": year_week,
        "write_time": write_time or datetime.now(timezone.utc),
        "week": week,
        "season": season,
        "environment": environment,
        "client_name": client_name,
        "runtime": runtime,
        "model_version": model_version,
        "source_git_sha": source_git_sha,
        "evaluation_metrics": evaluation_metrics or {},
        "pick_changes": run.pick_changes,
        "pick_changes_games": run.pick_changes_games,
        "play_changes": run.play_changes,
        "play_changes_games": run.play_changes_games,
        "updates_skipped": run.updates_skipped,
        "picks_num": len(run.picks),
        "difference_df": serialize_pick_frame(
            run.differences,
            run.pick_metadata_columns + run.snapshot_metadata_columns,
        ),
        "picks_df": serialize_pick_frame(
            run.picks,
            run.pick_metadata_columns + run.snapshot_metadata_columns,
        ),
    }


def grade_completed_picks(
    existing_picks: pd.DataFrame,
    existing_results: pd.DataFrame,
    scores: pd.DataFrame,
) -> pd.DataFrame:
    if existing_picks.empty or scores.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    picks = _normalize_keys(existing_picks)
    results = _normalize_keys(existing_results)
    score_frame = _normalize_keys(scores[["game_id", "home_score", "away_score"]])
    completed = score_frame.dropna(subset=["home_score", "away_score"])
    pending = picks.loc[picks["game_id"].isin(completed["game_id"])]
    if not results.empty:
        # Stored results identify a pick by its saved slate as well as its game.
        # Older caller-supplied result frames contain only the game identifier.
        keys = ["year_week", "game_id"] if "year_week" in results else ["game_id"]
        already_graded = pending.set_index(keys).index.isin(results.set_index(keys).index)
        pending = pending.loc[~already_graded]
    if pending.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    pending = pending.merge(completed, on="game_id", how="inner")
    return calculate_wins(pending)
