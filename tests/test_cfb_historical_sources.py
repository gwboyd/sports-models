import json
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.sports.football.cfb.expected_points.historical_sources import (
    align_csv_to_api, combine_historical_frames, flatten_advanced_stats, needs_api_season,
)
from src.sports.football.cfb.expected_points.history import CFBHistoryConfig
from src.sports.football.cfb.expected_points.features import build_cfb_efficiency_schedule


def test_source_coverage_is_per_season_and_does_not_depend_on_filtered_training_rows():
    archived = pd.DataFrame({"season": [2017, 2019, 2024]})
    assert not needs_api_season(2017, archived)
    assert needs_api_season(2018, archived)  # A missing interior season needs a fetch too.
    assert needs_api_season(2024, archived)  # Established API boundary wins over the archive.
    assert needs_api_season(2025, pd.DataFrame())
    assert needs_api_season(2025, archived.iloc[:0])


@pytest.mark.parametrize("start", [2024, 2025])
def test_notebook_fetches_games_and_stats_when_training_csv_history_is_empty(start):
    notebook = json.loads(Path("src/sports/football/cfb/expected_points/notebook.ipynb").read_text())
    source = next("".join(c["source"]) for c in notebook["cells"]
                  if "with CFBDClient" in "".join(c["source"]))
    calls = []
    class Client:
        def __init__(self, _key): pass
        def __enter__(self): return self
        def __exit__(self, *_args): pass
        def __getattr__(self, name):
            def get(**kwargs):
                year = kwargs["year"]
                calls.append((name, year))
                return [{"id": year, "gameId": year, "season": year, "week": 1, "team": "A"}]
            return get
    config = CFBHistoryConfig(training_start_season=start)
    namespace = dict(pd=pd, os=type("Env", (), {"environ": {"CFBD_API_KEY": "test"}}),
                     CFBDClient=Client, history_loading_years=config.loading_years(2025),
                     current_year=2025, current_week=1, strict_data_validation=True,
                     games_csv_all=pd.DataFrame({"season": [2023]}),
                     advanced_game_stats_csv=pd.DataFrame({"season": [2023]}) if start == 2024 else pd.DataFrame())
    exec(compile(source, "cfb-acquisition", "exec"), namespace)
    assert namespace["games_api_df"].season.tolist() == [2024, 2025]
    assert pd.api.types.is_integer_dtype(namespace["games_api_df"]["week"])
    assert namespace["advanced_game_stats_api_df"].season.tolist() == [2024, 2025]
    assert ("get_games", 2023) not in calls


def test_csv_only_and_api_only_histories_preserve_their_columns():
    csv = pd.DataFrame({"season": [2023], "offense_ppa": [.2]})
    assert_frame_equal(align_csv_to_api(csv, flatten_advanced_stats(pd.DataFrame())), csv)
    api = pd.DataFrame({"season": [2024], "offense_ppa": [.3], "new_field": [1]})
    assert list(align_csv_to_api(csv.iloc[:0], api)) == list(api)


def test_nested_api_metrics_flatten_without_mutating_the_source():
    metrics = dict(ppa=.2, passingPlays={"successRate": .3}, rushingPlays={"ppa": .1},
                   passingDowns={"explosiveness": .4}, standardDowns={"ppa": .5})
    source = pd.DataFrame([dict(game_id=1, season=2025, offense=metrics, defense=metrics)])
    result = flatten_advanced_stats(source)
    assert result.loc[0, "offense_passing_plays_success_rate"] == .3
    assert result.loc[0, "defense_ppa"] == .2
    assert "offense" in source and "offense" not in result


def test_explicit_no_warmup_history_is_valid():
    schedule = pd.DataFrame([dict(game_id="one", season=2025, week=1, home_team="A", away_team="B",
                                 start_date="2025-09-01T12:00Z", home_classification="fbs",
                                 away_classification="fbs", completed=False)])
    result = build_cfb_efficiency_schedule(schedule, schedule, history_start_season=2025)
    assert result.game_id.tolist() == ["one"]


@pytest.mark.parametrize("csv_only", [True, False])
def test_single_source_history_preserves_integer_keys(csv_only):
    populated = pd.DataFrame({"id": [1], "season": [2023], "week": [1], "start_date": ["2023-09-01"]})
    empty = pd.DataFrame(columns=["id", "season", "start_date"])
    csv, api = (populated, empty) if csv_only else (empty, populated)
    combined = combine_historical_frames(align_csv_to_api(csv, api), api)
    assert_frame_equal(combined, populated)


def test_notebook_csv_only_game_assembly_preserves_keys_and_completion():
    notebook = json.loads(Path("src/sports/football/cfb/expected_points/notebook.ipynb").read_text())
    source = next("".join(c["source"]) for c in notebook["cells"]
                  if "".join(c["source"]).startswith("games = combine_historical_frames"))
    csv = pd.DataFrame(dict(id=[1], season=[2023], week=[1], start_date=["2023-09-01"],
                            home_points=[21], away_points=[14], completed=[True]))
    namespace = dict(combine_historical_frames=combine_historical_frames, games_csv_clean=csv,
                     games_clean=pd.DataFrame(columns=["id", "season", "start_date"]),
                     history_config=CFBHistoryConfig(training_start_season=2023))
    exec(compile(source, "cfb-game-assembly", "exec"), namespace)
    assert_frame_equal(namespace["games"], csv)
