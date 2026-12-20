"""Compare score-training histories on identical playoff slates, offline.

Team form and market inputs are frozen. Only earlier score labels and the
explicit context feature block vary. No model, feature or Lock promotion here.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import logging
from pathlib import Path
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model_patterns.expected_points.backtest_artifacts import (
    load_backtest_frame, write_comparison_artifacts, write_json_atomic, write_run_artifacts,
)
from src.model_patterns.expected_points.backtesting import (
    BacktestRun, compare_backtest_runs, frame_fingerprint, recipe_fingerprint,
    source_bundle_fingerprint, summarize_predictions,
)
from src.model_patterns.expected_points.betting import calculate_wins, determine_plays
from src.model_patterns.expected_points.chronology import RESULT_AVAILABILITY_LAG
from src.model_patterns.expected_points.recipes import get_expected_points_recipe
from src.model_patterns.expected_points.trainer import run_expected_points_at_cutoff
from src.model_patterns.expected_points.types import ExpectedPointsConfig, ExpectedPointsLeague
from src.sports.football.kickoff import parse_eastern_kickoffs
from src.model_patterns.expected_points.playoffs import playoff_round

VARIANTS = ("regular-labels", "pooled", "context")


def add_context(frame: pd.DataFrame, league: ExpectedPointsLeague) -> pd.DataFrame:
    """Compute site, layoff and bye proxies using only earlier scheduled matchups."""
    result = frame.reset_index(drop=True).copy()
    if result.game_id.astype(str).duplicated().any():
        raise ValueError("A playoff study requires unique game IDs")
    result["round_name"] = [
        playoff_round(league.value, int(season), int(week)) or "Regular"
        for season, week in zip(result.season, result.week)
    ]
    nfl = league == ExpectedPointsLeague.NFL
    # The schedule column can acquire a merge suffix when another feed also
    # supplies a venue. Always take the schedule side.
    site = "neutral_site_x" if "neutral_site_x" in result else "neutral_site"
    neutral = result.location.eq("Neutral") if nfl else result[site]
    result["venue_home"] = 1.0 - neutral.astype(float)
    result["venue_away"] = 0.0
    first, second = (("Wild Card", "Divisional Round") if nfl else
                     ("CFP First Round", "CFP Quarterfinals"))
    kickoff = parse_eastern_kickoffs(result.date_time)
    if kickoff.isna().any():
        raise ValueError("Missing historical kickoff")
    start = kickoff.groupby([result.season, result.week]).transform("min")
    appearances = pd.concat([
        pd.DataFrame({"season": result.season, "team": result[f"{side}_team"],
                      "side": side, "round_name": result.round_name, "kickoff": kickoff})
        for side in ("home", "away")
    ]).sort_values("kickoff", kind="stable")
    previous = appearances.groupby(["season", "team"], sort=False).shift()
    for side in ("home", "away"):
        last = previous.loc[appearances.side.eq(side)].sort_index()
        known = (last.kickoff + RESULT_AVAILABILITY_LAG).lt(start)
        if not nfl:
            # Only market-eligible games exist in this frozen frame.
            result[f"rest_{side}"] = ((kickoff - last.kickoff).dt.total_seconds() / 86400).where(known)
        result[f"bye_{side}"] = (result.round_name.eq(second) & known & last.round_name.ne(first)).astype(float)
    result["rest_advantage_home"] = (result.rest_home - result.rest_away).clip(-7, 7)
    result["rest_advantage_away"] = -result["rest_advantage_home"]
    return result


def context_config(config: ExpectedPointsConfig) -> ExpectedPointsConfig:
    added = ["round_name", "venue_home", "venue_away", "rest_advantage_home",
             "rest_advantage_away", "bye_home", "bye_away"]
    if config.league == ExpectedPointsLeague.CFB:
        added += ["rest_home", "rest_away"]
    return replace(
        config, features=config.features + added, input_features=config.input_features + added,
        home_prediction_features=(config.home_prediction_features or config.features) + added,
        away_prediction_features=(config.away_prediction_features or config.input_features) + added,
        cat_features=config.cat_features + ["round_name"],
    )


def run_variant(frame: pd.DataFrame, league: ExpectedPointsLeague, seasons: tuple[int, ...],
                variant: str, output: Path) -> BacktestRun:
    recipe = get_expected_points_recipe(league)
    regular = frame.round_name.eq("Regular")
    targets = frame.loc[~regular & frame.season.isin(seasons)]
    if set(targets.season) != set(seasons) or targets[["home_score", "away_score"]].isna().any().any():
        raise ValueError("Each requested season needs graded playoff targets")
    training = frame.loc[regular] if variant == "regular-labels" else frame
    source = source_bundle_fingerprint(frame)
    periods = targets.groupby(["season", "week"], sort=True)
    configs, predictions, durations, errors = [], [], [], []
    started = time.monotonic()
    fingerprint = hashlib.sha256((
        recipe_fingerprint(recipe, frame, *next(iter(periods.groups))) + variant
        + frame_fingerprint(frame) + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    ).encode()).hexdigest()
    for i, ((season, week), games) in enumerate(periods, 1):
        start = time.monotonic()
        cutoff = parse_eastern_kickoffs(games.date_time).min() - pd.Timedelta(nanoseconds=1)
        config = recipe.build_config(frame, season=int(season), week=int(week), prediction_now=cutoff)
        if variant == "context":
            config = context_config(config)
        configs.append(config)
        run = run_expected_points_at_cutoff(training, config, cutoff=cutoff, prediction_frame=games)
        if (set(run.plays.game_id) != set(games.game_id)
                or not (parse_eastern_kickoffs(run.train_df.date_time) + RESULT_AVAILABILITY_LAG < cutoff).all()):
            raise ValueError("Target coverage or result timing violated")
        result = calculate_wins(run.plays)
        result["backtest_cutoff"] = cutoff.isoformat()
        result["season_phase"] = result.round_name
        result["recipe_name"] = recipe.name
        result["recipe_version"] = variant
        result["recipe_fingerprint"] = fingerprint
        result["prior_playoff_labels"] = int(run.train_df.round_name.ne("Regular").sum())
        # Explicit counterfactual: same prices/probabilities with the old weekly minimum.
        legacy = determine_plays(result, replace(config.play_thresholds, league=None))
        for market in ("spread", "total"):
            result[f"minimum_three_{market}_lock"] = legacy[f"{market}_lock"]
        predictions.append(result)
        errors.append(run.eval_results.assign(lock_training_cutoff=cutoff.isoformat()))
        durations.append(dict(season=int(season), week=str(week), cache_hit=False,
                              rows=len(games), elapsed_seconds=time.monotonic() - start))
        logging.info("%s %s %s/%s %s/%s games=%s ETA %.1fs", league.value, variant, i, len(periods),
                     season, week, len(games), (time.monotonic() - started) / i * (len(periods) - i))
    combined = pd.concat(predictions, ignore_index=True)
    run = BacktestRun(
        league=league, recipe_name=recipe.name, recipe_version=variant, recipe_fingerprint=fingerprint,
        profile="playoffs", seasons=seasons, predictions=combined, summary=summarize_predictions(combined),
        cache_hits=0, trained_cutoffs=len(periods), source_fingerprint=source,
        elapsed_seconds=time.monotonic() - started, cutoff_timings=tuple(durations),
        lock_training=pd.concat(errors, ignore_index=True),
    )
    write_json_atomic(output / variant / "configurations.json", configs)
    write_run_artifacts(run, output / variant)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--league", choices=("nfl", "cfb"), required=True)
    parser.add_argument("--frame", type=Path, required=True)
    parser.add_argument("--seasons", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    league = ExpectedPointsLeague(args.league)
    raw = load_backtest_frame(args.frame)
    metadata = json.loads(args.frame.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata["league"] != league.value:
        raise ValueError("Frame league does not match the requested study")
    frame = add_context(raw, league)
    seasons = tuple(sorted(set(args.seasons)))
    args.output.mkdir(parents=True, exist_ok=False)
    write_json_atomic(args.output / "design.json", {
        **vars(args), "frame_fingerprint": frame_fingerprint(frame),
        "variants": VARIANTS, "bootstrap_samples": 2000, "seed": 31,
        "coverage": frame.groupby(["season", "round_name"]).size().unstack(fill_value=0).to_dict(),
    })
    runs = [run_variant(frame, league, seasons, variant, args.output) for variant in VARIANTS]
    for baseline, candidate in zip(runs, runs[1:]):
        name = f"{baseline.recipe_version}-vs-{candidate.recipe_version}"
        write_comparison_artifacts(compare_backtest_runs(baseline, candidate), output_dir=args.output / name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
