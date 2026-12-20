"""Grade a registered saved slate without fitting or publishing new predictions."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from time import monotonic

import pandas as pd

from src.model_patterns.expected_points.tracking import (
    TrackingRun, build_result_records, build_update_record, grade_completed_picks,
)
from src.model_patterns.expected_points.types import ExpectedPointsLeague
from src.model_patterns.expected_points.write_policy import is_aws_lambda_runtime
from src.sports.football.schedule_coordinator import load_schedule
from src.utils.db.sports_models_db import (
    get_expected_points_picks, get_expected_points_results, write_expected_points_run,
)


def grade_saved_picks(
    league: ExpectedPointsLeague, *, season: int, week: int, run_key: str,
    now: datetime | None = None,
) -> dict:
    if not is_aws_lambda_runtime():
        raise PermissionError("Scheduled grading requires the deployed AWS trainer")
    batch = prepare_grading_batch(
        league, season=season, week=week, now=now, client_name="aws-scheduler-grading",
        model_version=os.getenv(f"{league.value.upper()}_EXPECTED_POINTS_VERSION"),
        source_git_sha=os.getenv("SOURCE_GIT_SHA"),
    )
    write_expected_points_run(league, [], batch["update"], batch["results"], run_key=run_key)
    return {"database_updated": True, "graded_games": len(batch["results"])}


def prepare_grading_batch(
    league: ExpectedPointsLeague, *, season: int, week: int, now: datetime | None,
    client_name: str, model_version: str | None, source_git_sha: str | None,
) -> dict:
    """Calculate grades without granting permission to publish them."""
    started = monotonic()
    now = now or datetime.now(timezone.utc)
    picks = pd.DataFrame(get_expected_points_picks(league, season=season, week=week))
    if picks.empty:
        raise ValueError("The registered grading slate has no saved picks")
    # Select the feed years from the saved slate, including a season that has
    # just ended in January. No model inputs or sportsbook lines are needed.
    feed_now = datetime(season, 7, 1, tzinfo=timezone.utc)
    saved_ids = set(picks["game_id"].astype(str))
    scores = pd.DataFrame([
        {"game_id": game.game_id, "home_score": game.home_score, "away_score": game.away_score}
        for game in load_schedule(league, now=feed_now)
        if game.season == season and game.game_id in saved_ids and game.completed
        and game.kickoff + timedelta(hours=8) <= now
    ], columns=["game_id", "home_score", "away_score"])
    saved_results = pd.DataFrame(get_expected_points_results(league, season=season, week=week))
    results = grade_completed_picks(picks, saved_results, scores)
    metadata = ("home_conference", "away_conference") if league is ExpectedPointsLeague.CFB else ()
    tracking = TrackingRun(
        picks=picks, differences=pd.DataFrame(), locked_game_ids=[],
        pick_changes_games=[], play_changes_games=[], pick_metadata_columns=metadata,
        snapshot_metadata_columns=("model_version",),
    )
    update = build_update_record(
        tracking, year_week=str(picks.iloc[0]["year_week"]), week=week, season=season,
        environment=os.getenv("ENVIRONMENT", "AWS"), client_name=client_name,
        runtime=monotonic() - started, model_version=model_version,
        source_git_sha=source_git_sha, write_time=now,
    )
    records = build_result_records(results, metadata_columns=metadata) if not results.empty else []
    return {"picks": [], "update": update, "results": records}
