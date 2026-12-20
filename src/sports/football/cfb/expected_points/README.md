# CFB expected points

The CFB notebook predicts team scores for eligible regular-season and College Football Playoff games, selects a spread and total against
consensus sportsbook lines, and grades the picks at the chosen execution lines. For the reader-facing explanation,
see the [public methodology](../../../../../frontend/content/cfb-how-it-works.md).

## Sources and historical coverage

The [CFBD client](cfbd_client.py) uses authenticated REST requests with the root `CFBD_API_KEY`. The notebook
combines CFBD games, betting lines and advanced statistics with the [starter-pack archive](../starter_pack_data/).
[Source selection](historical_sources.py) checks requested years against the unfiltered archive. Missing years and
every year from 2024 onward use CFBD. Preserve archive-only and API-only operation.

### Playoff coverage

Normal weeks request regular-season data and use regular-season history only. In a playoff run, set
`current_year` to the football season and `current_week` to 19 (first round), 20 (quarterfinals), 21 (semifinals)
or 22 (national championship). Before the 2024 season only 21 and 22 apply. CFBD may restart its own week
numbers or put the whole bracket in week one. The [game filter](playoffs.py) requires a postseason game,
an explicit CFP stage in the notes and two named FBS teams. A bowl name on its own never qualifies.

Playoff runs request both season types. The archive and feed pass through the same filter before Elo or
efficiency history, including warmup. Admitted game IDs supply the round for lines, PPA and advanced stats.
The score model pools eligible regular-season and prior CFP games. Training and feature snapshots retain the
eight-hour availability rule. For testing, use the [separate playoff evaluation](../../../../../docs/expected-points-backtesting.md#playoff-evaluation)
alongside the regular-season comparison.

[History configuration](history.py) separates score-training seasons from the earlier team efficiency history.

| Notebook parameter | Default | Effect |
| --- | --- | --- |
| `training_start_year` | 2018 | First season admitted to score training. |
| `feature_history_start_year` | One season earlier | Adds warmup observations and opponents. Set equal to the training start to disable warmup. |
| `excluded_history_seasons` | `[2020]` | Removes those years before feed loading, Elo updates, and efficiency construction. |

The separate efficiency schedule supplies opponents for warmup statistics. Overlapping warmup games prefer API
rows and are deduplicated before validation. Warmup rows stay outside score training. Preserve scheduled rows when
masking unfinished scores and statistics. An explicit false completion flag overrides a legacy archive status.
Rows without status retain the archive interpretation. See [completion handling](completion.py) and
[league validation](../data_validation.py).

## Matchup features

[Feature construction](features.py) uses the pregame Elo snapshot from the opening kickoff of each season/week and
opponent-adjusted efficiency. Weekly pregame Elo uses completed results whose kickoffs are more than eight hours
old, with distinct FBS/FCS starting values and rounded K=25 updates. All appearances within the same week share
that snapshot. Postgame ratings are diagnostics.

The [shared adjustment](../../transforms/opponent_adjustment.py) estimates ridge offense/defense effects at the
first kickoff of the week. It applies half the opponent correction to each team’s available historical
performances, then smooths them. Ratings and smoothed history both use the eight-hour availability cutoff. FCS
opponents share a pooled rating by default. Notebook `opponent_adjustment_config` accepts partial overrides,
including `ridge_alpha`, `season_carryover`, `adjustment_strength`, `smoothing_span`, `fcs_policy`,
`rating_snapshot`, and `excluded_seasons`. Adjustment-specific exclusions operate on the already loaded seasons.

The [recipe](recipe.py) selects offensive and defensive explosiveness, overall predicted points added (PPA), and
success rate for both participants. The registry also supports rushing and passing splits for PPA and success
rate. Use the same explicit `efficiency_metrics` selection for both the notebook adapter and recipe. A missing
selected feature fails validation. Team-specific inputs, including prefix-named Elo fields, rotate to the side
whose points are being predicted.

## Eligibility, execution lines, and Locks

At least one participant must be FBS. The game needs a current spread and total, each quoted by at least one real
sportsbook. Opening lines and moneylines are optional. Synthetic provider labels such as `consensus`,
`numberfire`, and `teamrankings` cannot supply executable quotes. The [market assembler](betting_lines.py)
normalizes provider aliases and makes the choice independent of CFBD response order.

1. The score recipe uses implied team points from median sportsbook consensus. Set
   `include_sportsbook_features=False` to refit without sportsbook score inputs while retaining downstream lines
   for selection and grading.
2. Choose the direction against the median for each market. A projected-total tie chooses Over. Shop the selected
   direction inside the largest group of quotes whose full range is at most two points. Equally large groups
   prefer proximity to consensus, then provider priority. Equal offers prefer Bovada, William Hill, ESPN Bet,
   DraftKings, Caesars, then remaining providers alphabetically.
3. Use the execution line for the signed edge, confidence, persistence, display, and grade. A single-provider
   market stays visible and trainable. Becoming a Lock requires two corroborating providers, a ready head, and
   nonnegative execution edge. Actual scoring ties at the line are pushes.
4. In the regular season, the shared selector targets three combined spread/total Locks and permits extras at resolved win probability
   ≥0.57 up to ten total. These settings live in `CFBExpectedPointsRecipe.minimum_weekly_locks`,
   `maximum_weekly_locks`, and `extra_lock_min_probability`. A sparse slate can fall below three. The minimum can
   select negative expected value at −110. Previously started Locks retain their original version and consume
   capacity.
5. CFP rounds have no minimum. Rank eligible bets by expected units. Each needs at least 52.5% resolved-win
   probability and positive expected units at −110. Corroboration and readiness still apply. After three,
   extras still require 57% and the combined cap stays at ten.

The [training protocol](../../../../../docs/expected-points-backtesting.md#fidelity-limits) explains direct ridge
scores, weekly holdout forecasts, residual probabilities, and the health tail. Optional opening-line, movement,
market-depth, and no-vig moneyline groups are evaluated in a separate
[legacy classifier experiment](confidence_gate.py). It always includes execution edge and tunes using log loss.
Promotion requires a ≥1% pooled Brier improvement, non-worse log loss, and no evaluated season worse than 2% over
its baseline Brier. The notebook runs this experiment when `client_name="notebook"`. The production/API path skips
it. No optional group is promoted.

## Notebook and changes

Start the [notebook](notebook.ipynb) at or below the repository root. Inspect `schedule`, `market_lines`,
`joined_features`, the complete `df`, `ep_config`, `health_metrics`, and `plays`. `inspect_game(game_id)` traces
score inputs, quotes, predictions and Locks, and `inspect_team_history` shows earlier team rows. The notebook
defaults to read-only. Deliberate local persistence requires the exact `WRITE CFB <VERSION>` confirmation.

Evaluate a change to predictions, features, training history, or Locks from the repository root.

```sh
make backtest-expected-points LEAGUE=cfb
```

The [backtesting guide](../../../../../docs/expected-points-backtesting.md) covers frame export before training
and validation against the deployed baseline. The
[frozen-history experiment](../../../../../docs/expected-points-backtesting.md#explicit-training-history-experiments)
isolates extra training games while preserving existing features. Record a selected prediction change in the
[release draft](UNRELEASED.md), update the public methodology, and follow the
[release procedure](../../../../../docs/operations.md#model-releases).

The selected trainer publishes picks and grades saved games. The [Studio worker](../../../../../docs/studio-training.md) exports a read-only batch including conferences and quote diagnostics before publication. See
[automatic scheduling](../../../../../docs/operations.md#automatic-scheduling) and
[on-demand updates](../../../../../docs/operations.md#on-demand-updates) for refresh windows, job status, retries
and recovery.
