# CFB Expected Points Model

Start the notebook kernel at the repository root or anywhere beneath it. The bootstrap discovers the checkout
and sets its working directory and import path; no machine-specific directory is required.

The CFB expected-points notebook uses the shared expected-points training, tracking, grading, and Supabase
persistence workflow. CFB-specific acquisition and feature preparation remain in this directory. Production notebook
runs use strict validation, chronological training splits, and the direct CFBD client described in the repository
README and `AGENTS.md`. Use the notebook
inspection helpers for individual games; the shared model frame is displayed once, without hardcoded historical
matchup scratch cells.

Score and confidence validation boundaries require more than eight hours between training and validation kickoffs,
matching historical replay's result-availability assumption. Every game remains in one partition. Historical cutoff
fitting applies the same lag; exact result publication times are not reconstructed. The score pipeline rotates both
suffix-named team inputs and prefix-named pregame Elo inputs toward the team whose points are being predicted.

The CFB recipe uses opponent-adjusted offense/defense explosiveness, overall PPA, and success rate.
Existing explosiveness names stay stable; new efficiency columns use the same descriptive EWMA naming convention.
The shared transform fits ridge offense/defense effects only from results whose kickoff plus eight hours precedes
the snapshot, and applies half of the estimated opponent correction before the established moving average.
The same availability guard applies to the efficiency history being smoothed. FCS teams share one pooled entity by default.
Ratings use the opening kickoff of each game week; per-kickoff snapshots remain an optional historical approximation.

Score training defaults to 2018, with 2017 efficiency warmup. `history.py` owns the explicit policy:
`training_start_year` overrides the first score-training season, `feature_history_start_year` overrides efficiency
warmup (default: one year before training), and `excluded_history_seasons` defaults to `[2020]`. Exclusions apply
before feed loading, Elo updates, and efficiency construction, so COVID games cannot enter any of those paths.
The separate `efficiency_schedule` supplies warmup opponents without making warmup games score-training examples.
Source coverage is independent of the training filter: `historical_sources.py` checks each requested year in the
unfiltered archive and loads missing seasons, plus all years from 2024 onward, from CFBD. API-only and CSV-only
histories retain their schema, API warmup stays outside score training, and explicit no-warmup configurations work.
Warmup schedule overlaps prefer API rows and are deduplicated before validation.
The workflow loads regular-season CFB games; its historical evidence does not cover bowls or playoffs.
Explicit CFBD completion status masks unfinished scores before training, Elo and grading and excludes unfinished
game statistics from efficiency history. Schedule rows are retained. Older status-free inputs retain their legacy
interpretation; a supplied false completion flag cannot be overridden by a historical status field.
Changing the history policy regenerates every feature under that policy; the earlier frozen-feature research
experiment is retained as separate evidence, not used as a production input artifact.

Notebook/Papermill `opponent_adjustment_config` accepts partial overrides of the league defaults, for example
`{"ridge_alpha": 10.0, "season_carryover": 0.25}`. Other controls are `adjustment_strength` (zero to one),
`fcs_policy` (`pooled` or `partial_pool`), `rating_snapshot`, and `excluded_seasons`. An explicit empty
`excluded_seasons` list allows every loaded season in the adjustment engine; it cannot restore seasons already
removed by `excluded_history_seasons`. Zero carryover with no current-season observations uses a
neutral correction. The dynamic moving-average policy is unchanged.

The registry also supports rushing/passing PPA and success-rate splits. Set notebook `efficiency_metrics` to an
explicit sequence of registered names to test another group; the notebook passes that same selection to the
adapter and `CFBExpectedPointsRecipe`. Requested missing features fail rather than silently disappearing.
The canonical observations are offensive per-play measures; their scheduled opponents supply the defensive side.
Registered names are `explosiveness`, `ppa`, `success_rate`, `rushing_plays_ppa`, `passing_plays_ppa`,
`rushing_plays_success_rate`, and `passing_plays_success_rate`.
Research results are recorded in `.backtests/expected_points/reports/expected-points-2.0-evaluation.md` (local, Git-ignored);
the backtesting guide describes experiment settings. `UNRELEASED.md` contains only public release notes.
Older score-training rows can be studied separately with the guide's
[explicit training-history experiment](../../../../../docs/expected-points-backtesting.md#explicit-training-history-experiments).
That runner freezes all existing inputs and evaluated games, excludes 2020 by default, and rejects requested
starts without usable rows. It is a controlled research tool; ordinary source history changes use the normal comparison command.

The notebook remains the interactive analysis surface. Its reproducible configuration lives in `recipe.py`, while
`schedule`, `market_lines`, intermediate feature frames, the complete `df`, `ep_config`, `results`, and `plays` remain
available for direct slicing. After training, `health_metrics` displays chronology-safe score, probability,
calibration, and weekly lock results. `inspect_game(game_id)` returns the market/model row, exact score and confidence
features, selected execution quote, prediction, and lock decision; `inspect_team_history` shows earlier team-game rows.

Interactive users may set `write_backtest_frame=True` and run through the dedicated frame-save cell without running
the normal model train. Training, game inspection, and comparison are separate stages. Set
`run_historical_backtest=True` only to launch `quick`, `standard`, or `full`; Papermill/API runs reject the expensive
option. The standard CLI command automatically prepares its own frames:
`make backtest-expected-points LEAGUE=cfb`. Persistent cutoff artifacts live under
ignored `.backtests/expected_points/` and are invalidated by recipe/configuration or relevant historical-input
changes. Working-tree fits are fresh by default; set notebook parameter `backtest_cache_working_tree=True` or Make
variable `CACHE_WORKING_TREE=1` only when resumable candidate caching is desired. CFBD has no point-in-time provider
snapshots, so reports label this as weekly historical approximation. See
the root [`backtesting guide`](../../../../../docs/expected-points-backtesting.md) for baseline references, expense
controls, artifacts, cache behavior, and metric interpretation.
The guide also documents [frozen-input estimator investigations](../../../../../docs/expected-points-backtesting.md#frozen-input-estimator-investigations),
which keep production settings unchanged and distinguish reproducibility from evidence of future accuracy.

`CFBExpectedPointsRecipe` owns final schedule/pregame-feature/market joins, eligibility filtering, kickoff and column
normalization, validation, feature selection, tuning grids, confidence inputs, betting transform, and lock thresholds.
The notebook keeps `joined_features` and `df` visible. Versions may use different feature columns automatically. Optional `BASELINE_FRAME`/`CANDIDATE_FRAME`
overrides reuse explicit saved inputs; both evaluation universes must still match.

## Picks Update Cadence

A small EventBridge-driven planner derives updates from the CFBD regular-season schedule rather than fixed CFB
weekdays. It keeps the current week active until its applicable games are final and the 5:00 AM Eastern rollover check
has passed on the following morning. A new season switches to active cadence inside the four-day horizon.

An eligible CFB week trains daily at 5:00 AM Eastern through its final game date. Every date containing games receives
up to three additional updates: one hour before the first early game, first afternoon game, and first night game.
Early means before 2:00 PM Eastern, afternoon is 2:00-6:59 PM, and night begins at 7:00 PM. Empty buckets are skipped,
and the same rule covers every weekday without maintaining separate cron rules. Multiple games within one window
share the update before its earliest kickoff.

The planner stores the week in `scheduled_model_updates` and creates or updates stable one-time EventBridge schedules.
Those schedules invoke the training Lambda directly through IAM. Kickoff changes overwrite the future trigger instead
of adding one, and the training Lambda atomically claims its deterministic run identity before Papermill starts. Its
database transaction links the plan's generic `(model_key, update_id)` fields to the persisted CFB update row. It never
uses API Gateway or an API key. With no published future game, weekly schedule-feed checks create no training run.
Once next-season games are published outside the four-day horizon, one weekly offseason training run is created;
inside four days, active cadence replaces it. When ordinary training has stopped, a separate `grading` schedule
sends the trainer to read picks and results for the saved season and week. It matches final scores by game ID
even if a postponed game moved to a later week. At least eight hours must have elapsed since kickoff. Grading
preserves pick versions and links the result transaction to its plan. The coordinator keeps checking pending
started picks. Local and SAM-local coordinator invocations stop before accessing AWS or the database.
Automatic plan expiry waits three hours and uses an atomic SQL condition that protects recent claims and completed runs.

## On-demand refresh

`POST /cfb-update-picks` on the deployed API takes no body (or `{}`) and requires admin `Authorization` and
`client-name` headers. It selects the current eligible slate and schedules the existing trainer 60–120 seconds later.
A confirmed submission returns `202` with the selected season/week, run key, and status URL; no eligible slate returns
`200` / `not_scheduled`. Explicit-week bodies and the reserved client name `notebook` return `422`.

Supply an `Idempotency-Key` for safe retries. Reusing it retrieves the same job; a new key requests another run.
Poll admin-only `GET /model-update-jobs/{run_key}` for state, errors, and the completed update's version/SHA and counts.
Manual jobs retain the requesting client and use the trainer's version at execution time. Older protected picks keep
their original versions.

See [On-demand updates](../../../../../README.md#on-demand-updates) for request examples, retry/status semantics,
and the required database additions and deployment checks under [Scheduled Pick Updates](../../../../../README.md#scheduled-pick-updates).

## Model Release Queue

Keep the public [How It Works explanation](../../../../../frontend/content/cfb-how-it-works.md) current in
the same change as each model version's release notes. It describes the whole model (inputs, training, predictions, confidence, updates, and limitations), with ridge
adjustment as one part; `UNRELEASED.md` describes only user-visible differences. Review the other league's page
when shared behavior changes and coordinate frontend publication with the backend release. Keep large reports in
Git-ignored `.backtests/expected_points/reports/`, with detailed comparisons/experiments in their existing folders.
Those local reports are not shipped or pushed; do not force-add them.

Author CFB release notes in `UNRELEASED.md`; an empty draft means no unprepared changes, not necessarily no prepared
release. Do not add frontend, API-output, infrastructure, or database-only changes to model notes. Use a `#` title,
a plain-language `## Public Summary`, and `## Changes` with 2–3 concise bullets giving meaningful technical detail
(estimator, chronology, shrinkage, thresholds, or bet accounting). Keep evaluation results and experiment controls
in Git-ignored `.backtests/expected_points/reports/`, including the evidence population and its limitations.
Omit source paths, commands, infrastructure details, and separate evaluation/internal headings from public notes.
See the root README for the complete writing guidance.

Before committing/merging a model release, run `make prepare-model-release` on the feature branch. It reads
registered versions, prompts for major/minor for each populated NFL/CFB draft, and confirms before copying the exact
notes to `releases/vN.N.md`, clearing the drafts, and updating root `model-versions.json`. Commit these files and the
updated whole-model How It Works pages with the implementation, then merge once. Preparation writes no Supabase rows
and does not deploy. For any revision to unpublished prepared notes, including wording-only edits, copy the complete
notes back into UNRELEASED.md and edit there; do not hand-edit the archive or manifest. Review How It Works and update
it if behavior changes, then rerun prep. After confirmation it amends that same
unregistered version and clears the draft. Any nonblank draft blocks deployment. After registration, new prediction
changes require a new major/minor version. Do not manually clear drafts to bypass these checks.

Run `make sam-deploy` on clean `main` to deploy the committed versions. It rejects unprepared drafts, stale versions,
and changed registered notes, prints both versions, and requires confirmation. Both commands show changed source
and dependency inputs since the immutable registered SHA. Keeping the version despite those signals requires an
explicit prediction-neutral classification; they never choose a bump automatically. After SAM succeeds it verifies the
API, training, and coordinator Lambdas, registers/verifies releases in Supabase, and clears its ignored recovery plan.
It does not modify tracked files, so there is no second documentation merge. Existing canonical SHAs remain fixed;
a null bootstrap SHA is initialized only once. Supabase records actual deployment metadata and marks a release live
at its first successful AWS pick update (`first_pick_at`). The manifest and notes alone only indicate preparation.

For a failed build/deploy, rerun `make sam-deploy` at the same clean commit to resume its plan. After AWS succeeds,
Deployment rechecks the registry after confirmation and build to reject competing releases. Recovery validates both
league snapshots and their note hashes before verifying AWS or registering releases.
`make sam-register-releases` can recover registration without rebuilding or changing tracked files. See the root
README for recovery and preparation details. Prediction-neutral changes keep the manifest versions and empty drafts.


Only the deployed AWS training Lambda writes automatically. Interactive runs default to `client_name="notebook"`
and `allow_non_aws_write=False`, so they remain read-only. To perform an intentional notebook write, set
`allow_non_aws_write=True`; the notebook resolves the latest registered CFB version and requires the exact
`WRITE CFB <VERSION>` confirmation before using the shared atomic writer. Local API and SAM-local update requests
return `403` and cannot create production schedules. Explicit season/week and non-AWS write options remain available
to the internal notebook runner, not the HTTP endpoint.

### Evaluating local changes against deployed

**For any prediction-affecting change, just run `make backtest-expected-points LEAGUE=cfb` from the repository
root.** Adding, removing, renaming, or recalculating features uses the same command as changing training, estimators,
confidence inputs, or lock rules. It automatically prepares baseline and candidate features using each version's
code, validates their common historical evaluation universe, and runs the standard three-season weekly comparison.
It saves reports, prediction/lock changes, input bundles, notebooks, and logs in a new timestamped job directory.

No notebook run, `prepare-frame`, preflight, or quick run is required beforehand. `PROFILE=quick` is an optional
smaller run and repeats overlapping candidate fits if followed by standard with default caching. Optional controls
for dates/seasons, caching, saved frames, alternate baselines, and recovery are described in the
[backtesting guide](../../../../../docs/expected-points-backtesting.md#evaluate-working-tree-changes-against-deployed).
Keep code/settings fixed during evaluation and run the same command again after another model change. Opponent-adjusted
dynamic smoothing uses the target game's week for its span; older frames need regeneration after that correction.

The optional `smoothing_span` adjustment parameter overrides the base EWMA span (default: each metric's existing
10-game span); dynamic metrics still use the larger of that base span and the target week. Research CLI `--span`
sets the same lever. Changing it requires new candidate features and normal comparison evidence.

## Version 2.2 candidate score and betting models

The score model learns actual team points with ridge regression; sportsbook-implied points are optional inputs. One chronological inner split selects
alpha and relative team-feature shrinkage; training-only imputation/scaling/encoding stays inside the estimator.
Each outer-holdout week refits the selected score parameters on available earlier results without retuning. The
final production score refit uses all eligible completed games. Home/away Elo inputs rotate with the predicted team.

Set `include_sportsbook_features=False` on the league recipe or in the notebook parameters to refit the
score model using analytics alone. This removes every sportsbook-derived score input; it does not fill lines
with zeros or remove markets from downstream betting evaluation. The normal release keeps this parameter true.

Both spread and total probabilities use `q=.5+.1*sign(e)*F(abs(e))`, with pick-aligned execution edge `e` and the
market-specific absolute-error CDF from those chronological weekly forecasts. Trust 0.2 shrinks the symmetric
error estimate 80% toward 50%, matching NFL. Symmetry is a modeling assumption,
not proof of calibration. Negative execution advantage cannot become a Lock even when the quote is corroborated.
The shared selector ranks both markets by resolved win probability, then expected units, edge and stable game
keys. CFB selects three supported picks when available, then adds other picks at q>=.57 up to ten. The first
three can have negative expected units at -110; probabilities remain unchanged. Two corroborating sportsbook
quotes, model readiness and nonnegative execution edge remain mandatory, so the minimum can be underfilled.
Neither market has a separate allocation cap. Started Locks retain
their version/status and consume capacity even when absent from refreshed predictions. Exact projected-total
ties choose Over against consensus before normal quote shopping. At zero execution edge a ready residual head
returns q=0.5; a better execution quote can create a real edge. Actual scoring pushes remain pushes.

### Adjustable weekly selection

`CFBExpectedPointsRecipe` owns independent `minimum_weekly_locks=3`,
`maximum_weekly_locks=10` and `extra_lock_min_probability=.57` settings. The minimum is also the
normal selection count; the maximum caps extras. Changing the count or thresholds is a prediction-affecting recipe change requiring a standard comparison
and release preparation. The notebook and production path both consume `build_config()`.
Shared `PlayThresholds.min_combined_plays` maps to `LockPolicy.min_locks_per_week`; zero retains the legacy
probability/EV floors and expected-units ranking. A positive minimum uses probability-first ranking and waives
only the probability/EV floors until that minimum is filled. Started selections consume both minimum and capacity.

## Lightweight Lock replay

Use `make replay-expected-points-locks LEAGUE=cfb` to anchor to the deployed release's latest matching local
standard score run; `LOCK_SOURCE=version:2.0` or `artifact:<run>` pins another source. No expected-score refit is
needed. `LOCK_SCREEN_CADENCE=1 LOCK_MIN_PROBABILITY=.525` compares combined weekly volume/profit policies and
labels all evaluated seasons as exposed research. New standard runs retain checksummed per-cutoff
`lock_training.parquet` data; CLI `--training-history score-holdout --variants symmetric_residual_0.2` replays
those exact calibration inputs. Older caches support weekly-history research, not identical production calibration
history. The [backtesting guide](../../../../../docs/expected-points-backtesting.md#lightweight-lock-method-replay)
documents controls, provenance, uncertainty and mandatory production-path comparisons.


CFB Elo inputs are built by `build_weekly_pregame_elo` in `features.py`. Every game in a season/week shares the opening-kickoff rating snapshot, using only completed results older than eight hours. Initial FBS/FCS ratings, K25, rounding, history exclusions, and chronological postgame diagnostics are retained. Postgame columns are never score inputs. This prevents opening-week double appearances from using an intervening result in a weekly forecast.
