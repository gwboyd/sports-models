"""Exercise actual schedule, historical input, selection and refresh paths."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.model_patterns.expected_points.betting import determine_plays
from src.model_patterns.expected_points.lock_policy import LockPolicy, select_weekly_locks
from src.model_patterns.expected_points.lock_replay import build_lock_market_frame
from src.model_patterns.expected_points.tracking import prepare_tracking_run
from src.model_patterns.expected_points.trainer import _build_train_df
from src.model_patterns.expected_points.types import (
    ExpectedPointsConfig, ExpectedPointsLeague as League, ExpectedPointsTrackingConfig, PlayThresholds,
)
from src.sports.football import schedule_coordinator as coordinator
from src.sports.football.cfb.expected_points.features import build_weekly_pregame_elo
from src.sports.football.cfb.expected_points.historical_sources import align_to_schedule, select_model_games
from src.sports.football.cfb.expected_points.playoffs import cfb_model_week
from src.model_patterns.expected_points.playoffs import playoff_round, validate_nfl_week


def game(game_id: int, notes: str, **overrides) -> dict:
    return {
        "season": 2025, "week": 1, "id": game_id, "season_type": "postseason", "notes": notes,
        "home_team": "A", "away_team": "B", "home_classification": "fbs", "away_classification": "fbs",
        "start_date": "2025-12-20T18:00Z", "completed": True, "home_points": 21, "away_points": 10,
        **overrides,
    }


@pytest.mark.parametrize("season,week,code,label", [
    (2020, 17, "REG", None), (2020, 18, "WC", "Wild Card"),
    (2020, 21, "SB", "Super Bowl"), (2021, 18, "REG", None),
    (2025, 19, "WC", "Wild Card"), (2025, 20, "DIV", "Divisional Round"),
    (2025, 21, "CON", "Conference Championships"), (2025, 22, "SB", "Super Bowl"),
])
def test_nfl_rounds_respect_season_length(season, week, code, label):
    validate_nfl_week(season, week, code)
    assert playoff_round("nfl", season, week) == label
    with pytest.raises(ValueError, match="game type"):
        validate_nfl_week(season, week, "WC" if code != "WC" else "REG")


@pytest.mark.parametrize("notes,season,expected", [
    ("ROSE BOWL - CFP SEMIFINAL", 2018, 21),
    ("CFP National Championship Pres. by AT&T", 2023, 22),
    ("College Football Playoff First Round Game", 2024, 19),
    ("College Football Playoff Quarterfinal at the Rose Bowl", 2025, 20),
    ("College Football Playoff Semifinal at the Fiesta Bowl", 2025, 21),
    ("College Football Playoff National Championship", 2025, 22),
    ("Rose Bowl Game", 2025, None), ("National Championship", 2025, None),
    ("FCS Playoff Semifinal", 2025, None), ("CFP First Round", 2022, None),
    ("CFP Selection Show", 2025, None), ("", 2025, None),
])
def test_cfp_requires_positive_round_identification(notes, season, expected):
    assert cfb_model_week(game(1, notes, season=season)) == expected


def test_no_non_playoff_bowl_enters_training_ratings_warmup_or_stat_joins():
    games = pd.DataFrame([
        game(1, "", season_type="regular", week=1, start_date="2025-09-01T18:00Z"),
        game(2, "", season_type="regular", week=14, start_date="2025-12-02T18:00Z"),
        game(3, "Ordinary Bowl", start_date="2025-12-15T18:00Z", home_points=0),
        game(4, "CFP First Round"), game(5, "CFP Quarterfinal", start_date="2026-01-01T18:00Z"),
        game(6, "CFP National Championship", away_team="TBD", completed=False),
        game(7, "CFP Semifinal", away_classification="fcs"),
    ])
    assert select_model_games(games, include_playoffs=False).id.tolist() == [1, 2]
    admitted = select_model_games(games, include_playoffs=True)
    assert admitted.week.tolist() == [1, 14, 19, 20]
    for key in ("game_id", "id"):
        source = pd.DataFrame({key: games.id[::-1], "week": 1})
        aligned = align_to_schedule(source, admitted, key=key)
        assert dict(zip(aligned[key], aligned.week)) == {1: 1, 2: 14, 4: 19, 5: 20}
    schedule = admitted.rename(columns={"id": "game_id", "home_points": "home_score",
                                         "away_points": "away_score"})
    elo = build_weekly_pregame_elo(admitted.assign(game_id=admitted.id))
    assert elo.home_pregame_elo.tolist() == [1500, 1512, 1524, 1535]
    schedule["date_time"] = pd.to_datetime(schedule.start_date, utc=True).dt.tz_convert(
        "America/New_York").dt.strftime("%Y-%m-%d-%H:%M")
    config = ExpectedPointsConfig(2025, 20, ["home_score", "away_score"], [], [], [], [], [],
                                  prediction_now=pd.Timestamp("2025-12-31T12:00Z"))
    assert _build_train_df(schedule, config).game_id.tolist() == [1, 2, 4]
    config.prediction_now = pd.Timestamp("2025-12-21T02:00Z")  # Exact eight-hour boundary.
    assert _build_train_df(schedule, config).game_id.tolist() == [1, 2]


def test_cfbd_schedule_and_grading_use_same_round_keys_when_calendar_year_changes(monkeypatch):
    rows = [
        game(1, "", season_type="regular", week=15, start_date="2025-12-13T18:00Z"),
        game(2, "Liberty Bowl", completed=False),
        game(3, "College Football Playoff First Round Game"),
        game(4, "CFP Quarterfinal", completed=False, start_date="2026-01-01T18:00Z"),
        game(5, "CFP Semifinal", completed=False, away_team="TBD"),
    ]
    class Source:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def get_games(self, year, season_type):
            assert season_type == "both"
            return [dict(row, seasonType=row["season_type"], homeTeam=row["home_team"],
                         awayTeam=row["away_team"], startDate=row["start_date"])
                    for row in rows if row["season"] == year]
    monkeypatch.setenv("CFBD_API_KEY", "fixture")
    monkeypatch.setattr(coordinator, "CFBDClient", Source)
    now = datetime(2026, 1, 1, 11, tzinfo=timezone.utc)
    games = coordinator.load_schedule(League.CFB, now=now)
    assert [(g.game_id, g.week) for g in games] == [("1", 15), ("3", 19), ("4", 20)]
    selected = coordinator.select_plannable_week(
        League.CFB, games=games, latest_picks=[{"season": 2025, "week": "19"}], now=now)
    assert selected.games == (games[-1],)
    assert {(plan.season, plan.week) for plan in coordinator.build_update_plans(selected, now=now)} == {(2025, 20)}
    assert coordinator.next_coordinator_check(
        League.CFB, games=games[:-1], now=now) == now + timedelta(hours=6)


@pytest.mark.parametrize("league", [League.NFL, League.CFB])
def test_lock_minimum_stops_at_playoffs_in_selection_replay_and_refresh(league):
    frame = pd.DataFrame({
        "season": 2025, "week": [14, 22], "game_id": ["regular", "title"],
        "year_week": ["2025_14", "2025_22"], "date_time": ["2025-12-01-12:00", "2026-01-19-19:30"],
        "home_team": "A", "away_team": "B", "home_score_pred": 24., "away_score_pred": 20.,
        "spread_line": -3., "spread_pred": -4., "total_line": 43., "total_pred": 44.,
        "spread_play": "A", "total_play": "over", "spread_win_prob": 51., "total_win_prob": 50.8,
        "spread_lock": 0, "total_lock": 0,
    })
    thresholds = PlayThresholds(league=league, min_combined_plays=3, max_combined_plays=3,
                                min_spread_win_prob=52.5, min_total_win_prob=52.5)
    results = determine_plays(frame, thresholds)
    assert results[["spread_lock", "total_lock"]].values.tolist() == [[1, 1], [0, 0]]
    ledger = build_lock_market_frame(frame, league, "spread", outcomes_known=False)
    ledger = ledger.assign(resolved_win_probability=.51, expected_units=-.01, locks_enabled=True)
    assert select_weekly_locks(ledger, policy=LockPolicy(min_locks_per_week=3)).lock.tolist() == [1, 0]
    final = frame.iloc[[1]].assign(total_win_prob=52.5)
    tracking = prepare_tracking_run(
        final, pd.DataFrame(), "2025_22", ExpectedPointsTrackingConfig(play_thresholds=thresholds),
        now=pd.Timestamp("2026-01-18T17:00Z"),
    )
    assert tracking.picks[["spread_lock", "total_lock"]].values.tolist() == [[0, 1]]
    final = final.assign(spread_win_prob=60., spread_market_supported=False, total_locks_enabled=False)
    assert determine_plays(final, thresholds)[["spread_lock", "total_lock"]].sum().sum() == 0


@pytest.mark.parametrize("league", [League.CFB, League.NFL])
def test_unpublished_matchups_cannot_advance_picks_to_the_next_season(league):
    now = datetime(2026, 1, 10, 14, tzinfo=timezone.utc)
    previous = coordinator.ScheduledGame(league, 2025, 21, now - timedelta(days=1), True)
    later = coordinator.ScheduledGame(league, 2026, 1, now + timedelta(days=230), False)
    latest = [{"season": 2025, "week": "21"}]
    assert coordinator.select_plannable_week(
        league, games=[previous, later], latest_picks=latest, now=now) is None
    assert coordinator.next_coordinator_check(
        league, games=[previous, later], now=now) == now + timedelta(hours=6)
    title = coordinator.ScheduledGame(league, 2025, 22, now + timedelta(days=9), False)
    published = coordinator.select_plannable_week(
        league, games=[previous, title, later], latest_picks=latest, now=now)
    assert published.games == (title,) and published.cadence == "active"
    current = coordinator.select_plannable_week(
        league, games=[previous, title, later], latest_picks=[{"season": 2025, "week": "22"}], now=now)
    assert current.cadence == "active"
    assert coordinator.next_coordinator_check(
        league, games=[title, later], now=now) == now + timedelta(hours=6)
    assert coordinator.next_coordinator_check(
        league, games=[previous, later], now=now + timedelta(days=16)) == now + timedelta(days=23)


def test_only_confirmed_nfl_playoff_matchups_reach_training_inputs():
    from src.sports.football.nfl.expected_points.data_loader import select_scheduled_matchups

    frame = pd.DataFrame({
        "season": 2025, "week": [18, 19, 20, 21, 22], "game_type": ["REG", "WC", "DIV", "CON", "SB"],
        "home_team": ["ATL", "MIA", "SEA", None, "TBD"],
        "away_team": ["CAR", "NYJ", "Winner of game 1", "NE", "TBA"],
    })
    pd.testing.assert_frame_equal(select_scheduled_matchups(frame), frame.iloc[:2])
    with pytest.raises(ValueError, match="Unexpected NFL game type"):
        select_scheduled_matchups(frame.assign(game_type="REG"))


@pytest.mark.parametrize("league,week", [(League.CFB, 15), (League.CFB, 16), (League.NFL, 18)])
def test_pause_for_first_matchup_then_return_to_weekly_after_title(league, week):
    now = datetime(2025, 12, 16, 16, tzinfo=timezone.utc)
    last = coordinator.ScheduledGame(league, 2025, week, now - timedelta(days=2), True)
    upcoming = coordinator.ScheduledGame(league, 2026, 1, now + timedelta(days=250), False)
    for prior, interval in ((last, timedelta(hours=6)),
                             (coordinator.ScheduledGame(league, 2025, 22, last.kickoff, True), timedelta(days=7))):
        picks = [{"season": 2025, "week": str(prior.week)}]
        schedule = [prior, upcoming]
        selected = coordinator.select_plannable_week(league, games=schedule, latest_picks=picks, now=now)
        if prior.week == 22:
            assert selected == coordinator.PlannableWeek((upcoming,), cadence="offseason")
        else:
            assert selected is None
        assert coordinator.next_coordinator_check(league, games=schedule, now=now) == now + interval


def test_playoff_study_uses_earlier_games_for_bye_and_rest_without_reading_scores():
    from scripts.experiment_football_playoffs import add_context

    frame = pd.DataFrame({
        "season": 2025, "week": [15, 19, 20, 21], "game_id": [1, 2, 3, 4],
        "date_time": ["2025-12-06-18:00", "2025-12-20-18:00", "2026-01-01-18:00", "2026-01-08-18:00"],
        "neutral_site": [False, False, True, True], "home_team": ["A", "B", "A", "A"],
        "away_team": ["B", "C", "B", "D"],
    })
    context = add_context(frame, League.CFB)
    assert context.loc[2, "round_name"] == "CFP Quarterfinals"
    assert context.loc[2, ["bye_home", "bye_away"]].tolist() == [1, 0]
    assert context.loc[2, ["rest_home", "rest_away"]].tolist() == [26, 12]
    assert context.loc[2, ["rest_advantage_home", "rest_advantage_away"]].tolist() == [7, -7]
    assert context.venue_home.tolist() == [1, 1, 0, 0]
    pd.testing.assert_frame_equal(context.iloc[:3], add_context(frame.iloc[:3], League.CFB))
