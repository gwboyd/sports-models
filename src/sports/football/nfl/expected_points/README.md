# NFL expected points

The NFL recipe predicts each team’s points and derives a spread and total from the two scores. The notebook builds
the league-specific inputs, calls the shared chronological trainer, and exposes the predictions and intermediate
frames for inspection. See the [public methodology](../../../../../frontend/content/nfl-how-it-works.md) for an
explanation of the model and its limitations.

## Sources and frame construction

- [Data loading](data_loader.py) uses `nflreadpy` to load play-by-play, weekly player statistics, schedules, and
  team metadata. The default schedule starts in 2010. Play-by-play and player stats load one additional year of
  history. It disables caching, selects columns in Polars, and converts to pandas at the notebook boundary. It
  preserves float32 play-by-play fields, normalizes relocated team abbreviations, and maps player-stat fields to
  the names used by the feature code.
- Regular and playoff forecasts use the same NFL training history. Verify `game_type` against the
  [season's weeks](../../../../model_patterns/expected_points/playoffs.py). Wild Card (`WC`), Divisional
  (`DIV`), Conference Championships (`CON`) and Super Bowl (`SB`) occupy weeks 19–22 since 2021 and 18–21
  previously. Skip unresolved opponents. Playoff predictions need a spread and total. Keep `location` for
  diagnostics and offline studies. Rest remains a score input.
- During week one, the loader permits the current season’s play-by-play and player-stat releases to be
  unavailable. Missing historical seasons and later in-season failures are errors.
  [NFL validation](../data_validation.py) checks season coverage, unique keys, kickoff fields, and team plotting
  metadata. Keep strict validation enabled for training. Warning mode supports feed investigations.
- [Frame assembly and recipe](recipe.py) join the schedule, scores, efficiency metrics, and diagnostic quarterback
  histories by game and team, with one-to-one merge checks. Frame assembly excludes week one of 2010, reverses
  nflverse’s spread sign to use away score minus home score, and stores `date_time` as `America/New_York` wall
  time.
- [Feature construction](features.py) aggregates rush and pass attempts by team and game. Expected points added
  measures the change in expected points on each play. Success requires 40% of yards to go on first down, 60% on
  second, and the full distance on third or fourth.

The [opponent adjustment](../../transforms/opponent_adjustment.py) fits ridge offense and defense ratings at the
opening kickoff of each week. Both ratings and efficiency history require kickoff plus eight hours to precede the
snapshot. The recipe applies half the opponent correction to each historical performance before smoothing. EPA
uses an exponentially weighted span of the larger of ten games and the target week number. Success rate uses a
ten-game span. Earlier games from prior seasons can still contribute. The recipe selects rushing and passing
offense and defense for both teams by explicit column name. A missing selected column fails validation.

Starting quarterback and actual roof lack reliable pregame snapshots in this feed. They remain available for
diagnostics. `build_pregame_quarterback_metrics` uses starts strictly before the target kickoff and leaves unknown
starters and debuts missing. Historical comparisons that predate this change cannot measure it.

## Forecasts and Locks

The ridge score model uses team efficiency, rest, division and weekday context, and optional market features
including odds, spread, total and implied points. Set `include_sportsbook_features=False` to refit with all
sportsbook-derived score inputs removed. Lines remain available to choose and grade bets. Coefficients depend on
training-only transformations and correlated features. See the
[shared training and evaluation protocol](../../../../../docs/expected-points-backtesting.md#fidelity-limits) for
score tuning, weekly holdout refits, probability calibration, and the availability cutoff.

In the regular season, `NFLExpectedPointsRecipe` sets `minimum_weekly_locks=3`, `maximum_weekly_locks=3`, and
`extra_lock_min_probability=None`. The selector ranks spread and total together. Model readiness, quote support,
and nonnegative execution edge determine eligibility. An underfilled slate can have fewer than three Locks. The
minimum can select bets below break-even at −110. Started Locks keep their original version and consume weekly
capacity.

Playoff rounds have no minimum. Rank supported markets by expected units and require at least 52.5% resolved-win
probability and positive expected units at −110. The combined cap stays at three. A round can have zero Locks.
Run the [playoff evaluation](../../../../../docs/expected-points-backtesting.md#playoff-evaluation) alongside
the standard comparison when evaluating this behavior.

## Notebook and charts

Start the [notebook](notebook.ipynb) from the repository root or a directory below it. Inspect `scores`,
`schedule_scores`, the complete `df`, `health_results`, and `health_metrics`. Use `inspect_game(game_id)` for the
exact team representations, confidence inputs, and pick, and `inspect_team_history(team, before_game_id=...)` for
the earlier rows. Use a copy of the frame and configuration for experiments.

Power rankings use a separate chronologically tuned LightGBM win classifier with team efficiency inputs. Each team
faces every other team at home and away in the simulation, using its current form or next-week form during a bye.
Those probabilities feed the rankings chart. The notebook also renders offensive and defensive EPA charts.
Direct chart uploads require notebook write authorization. The [Studio worker](../../../../../docs/studio-training.md) exports chart buffers from a read-only run and uploads them only after publishing the corresponding picks. If an optional chart cell fails after export, Studio records a chart warning and publishes the saved batch without uploading charts. The
ridge score pipeline does not produce a tree feature-importance chart.

## Changing or running this model

Run the standard comparison from the repository root for any change to predictions or Locks.

```sh
make backtest-expected-points LEAGUE=nfl
```

The [backtesting guide](../../../../../docs/expected-points-backtesting.md) covers frame export before training,
optional Lock replay, artifact recovery, and the study workflow. For a selected prediction change, update
[the release draft](UNRELEASED.md) and the public methodology, then prepare the release on the feature branch. The
[model release procedure](../../../../../docs/operations.md#model-releases) explains versioning and preparation.

Interactive runs default to read-only. A deliberate local write requires the notebook’s exact
`WRITE NFL <VERSION>` confirmation. The deployed trainer publishes the picks and grades existing picks. For update
times, manual job status, and recovery, see
[automatic scheduling](../../../../../docs/operations.md#automatic-scheduling) and
[on-demand updates](../../../../../docs/operations.md#on-demand-updates).
