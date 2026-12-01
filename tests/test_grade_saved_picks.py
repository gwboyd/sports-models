from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from src.model_patterns.expected_points.types import ExpectedPointsLeague
from src.sports.football import grade_saved_picks as grading
from src.sports.football.schedule_coordinator import ScheduledGame
from tests.test_expected_points_tracking import pick


@pytest.mark.parametrize("league", list(ExpectedPointsLeague))
def test_grading_only_writes_completed_available_results_and_preserves_pick_version(monkeypatch, league):
    now = datetime(2026, 9, 2, 12, tzinfo=timezone.utc)
    rows = [dict(pick(key), model_version="1.0", home_conference="SEC", away_conference="ACC")
            for key in ["final", "unfinished", "too-recent", "already-graded"]]
    base = ScheduledGame(league, 2026, 1, now - timedelta(hours=9), True, "final", 28, 20)
    games = [replace(base, week=2), replace(base, game_id="unfinished", completed=False),
             replace(base, game_id="too-recent", kickoff=now - timedelta(hours=7)),
             replace(base, game_id="already-graded")]
    monkeypatch.setattr(grading, "is_aws_lambda_runtime", lambda: True)
    monkeypatch.setenv(f"{league.value.upper()}_EXPECTED_POINTS_VERSION", "2.2")

    def saved_picks(request_league, *, season, week):
        assert (request_league, season, week) == (league, 2026, 1)
        return rows

    def saved_results(request_league, *, season, week):
        assert (request_league, season, week) == (league, 2026, 1)
        return [{"year_week": rows[0]["year_week"], "game_id": "already-graded"}]

    monkeypatch.setattr(grading, "get_expected_points_picks", saved_picks)
    monkeypatch.setattr(grading, "get_expected_points_results", saved_results)
    monkeypatch.setattr(grading, "load_schedule", lambda *_a, **_k: games)
    writes = []
    monkeypatch.setattr(grading, "write_expected_points_run", lambda *a, **kw: writes.append((a, kw)))
    result = grading.grade_saved_picks(league, season=2026, week=1, run_key="plan", now=now)
    assert result == {"database_updated": True, "graded_games": 1}
    args, kwargs = writes[0]
    assert args[1] == []  # No saved picks or their write times are replaced.
    assert args[2]["model_version"] == "2.2"
    assert args[2]["picks_num"] == 4
    assert args[3][0]["game_id"] == "final"
    assert args[3][0]["model_version"] == "1.0"
    assert kwargs == {"run_key": "plan"}
    if league is ExpectedPointsLeague.CFB:
        assert args[3][0]["home_conference"] == "SEC"


def test_grading_cannot_write_from_local_or_sam(monkeypatch):
    monkeypatch.setattr(grading, "is_aws_lambda_runtime", lambda: False)
    with pytest.raises(PermissionError, match="deployed"):
        grading.grade_saved_picks(ExpectedPointsLeague.NFL, season=2026, week=1, run_key="plan")
