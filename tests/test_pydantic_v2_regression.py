from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg.errors import DatetimeFieldOverflow, InvalidDatetimeFormat, UniqueViolation
import pytest

from src.sports.basketball.nba.first_basket_model import handler as nba_handler
from src.sports.basketball.nba.first_basket_model.data_model import NBAFirstBasketPick
from src.sports.football.expected_points_schemas import GameResult


def test_nullable_game_result_fields_remain_null_when_omitted():
    game = GameResult(
        season=2026,
        week="1",
        home_team="A",
        away_team="B",
        home_score=0,
        away_score=0,
        home_score_pred=21.0,
        away_score_pred=20.0,
        spread_pred=-1.0,
        spread_line=-1.5,
        true_spread=0.0,
        spread_play="A",
        spread_win_prob=50.0,
        spread_lock=0,
        total_pred=41.0,
        total_line=42.0,
        true_total=0.0,
        total_play="under",
        total_win_prob=50.0,
        total_lock=0,
        year_week="2026_1",
        game_id="game",
        date_time="2026-09-01T17:00:00",
    )

    serialized = game.model_dump()
    assert serialized["correct_spread_play"] is None
    assert serialized["spread_win"] is None
    assert serialized["correct_total_play"] is None
    assert serialized["total_win"] is None


def test_nba_upload_serializes_models_with_model_dump(monkeypatch):
    captured = []
    monkeypatch.setattr(
        nba_handler,
        "replace_nba_first_basket_picks",
        lambda rows: captured.extend(rows) or len(rows),
    )
    pick = NBAFirstBasketPick(
        date="2026-01-01",
        player_name="Player",
        team="TEAM",
        fb_model_prob=0.5,
        fb_model_odds=100.0,
        odds=110.0,
        sportsbook="Book",
        units=1.0,
    )

    assert nba_handler.nba_first_basket_upload([pick]) == {
        "message": "Data uploaded successfully",
        "row_count": 1,
    }
    assert captured == [pick.model_dump()]


def nba_upload_client():
    app = FastAPI()
    app.include_router(nba_handler.pick_upload)
    return TestClient(app)


def nba_pick():
    return dict(date="2026-01-01", player_name="Player", team="TEAM", fb_model_prob=0.5,
                fb_model_odds=100, odds=110, sportsbook="Book", units=1)


@pytest.mark.parametrize("rows", [
    [nba_pick(), nba_pick()],
    [dict(nba_pick(), odds="Infinity")],
    [dict(nba_pick(), fb_model_prob="NaN")],
    [dict(nba_pick(), date="infinity")],
])
def test_invalid_nba_upload_rejected_before_write(monkeypatch, rows):
    monkeypatch.setattr(nba_handler, "replace_nba_first_basket_picks",
                        lambda _rows: pytest.fail("invalid upload reached the writer"))
    assert nba_upload_client().post("/nba-first-basket-upload", json=rows).status_code == 422


@pytest.mark.parametrize("error", [DatetimeFieldOverflow, InvalidDatetimeFormat, UniqueViolation])
def test_nba_upload_reports_input_errors_after_database_rollback(monkeypatch, error):
    def fail(_rows):
        raise error("private SQL error detail")

    monkeypatch.setattr(nba_handler, "replace_nba_first_basket_picks", fail)
    response = nba_upload_client().post("/nba-first-basket-upload", json=[nba_pick()])
    assert response.status_code == 422
    assert "private SQL" not in response.text
