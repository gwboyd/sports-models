from fastapi import APIRouter, HTTPException
from typing import List
import logging
from math import isfinite

from psycopg.errors import DatetimeFieldOverflow, InvalidDatetimeFormat, UniqueViolation

from src.sports.basketball.nba.first_basket_model.data_model import NBAFirstBasketPick
from src.utils.db.sports_models_db import (
    get_nba_first_basket_picks,
    replace_nba_first_basket_picks,
)


pick_upload = APIRouter()
picks = APIRouter()
logger = logging.getLogger(__name__)


@pick_upload.post("/nba-first-basket-upload", tags=["NBA"])
def nba_first_basket_upload(data: List[NBAFirstBasketPick]):
    keys = {(pick.date, pick.player_name) for pick in data}
    if len(keys) != len(data):
        raise HTTPException(status_code=422, detail="Each player must appear only once per pick date")
    for pick in data:
        if not all(isfinite(value) for value in (pick.fb_model_prob, pick.fb_model_odds, pick.odds, pick.units)):
            raise HTTPException(status_code=422, detail="Pick probabilities, odds, and units must be finite")
        if pick.date.strip().lower() in {"infinity", "-infinity"}:
            raise HTTPException(status_code=422, detail="Each pick requires a calendar date")
    try:
        row_count = replace_nba_first_basket_picks([item.model_dump() for item in data])
    except (InvalidDatetimeFormat, DatetimeFieldOverflow) as exc:
        raise HTTPException(status_code=422, detail="Each pick requires a valid calendar date") from exc
    except UniqueViolation as exc:
        # PostgreSQL can normalize different date strings to the same date.
        raise HTTPException(status_code=422, detail="A player already has a pick for that date") from exc
    except Exception as exc:
        logger.exception("NBA picks database write failed")
        raise HTTPException(status_code=500, detail="Picks could not be uploaded") from exc

    return {"message": "Data uploaded successfully", "row_count": row_count}


@picks.get("/nba-first-basket-picks", response_model=List[NBAFirstBasketPick], tags=["NBA"])
def get_picks():

    try:
        results = get_nba_first_basket_picks()

    except Exception as exc:
        logger.exception("NBA picks database read failed")
        raise HTTPException(status_code=500, detail="Picks are temporarily unavailable") from exc
    
    if not results:
        raise HTTPException(status_code=404, detail="No picks found")
    
    
    return [NBAFirstBasketPick(**item) for item in results]
