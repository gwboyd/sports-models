# Expected-points backtesting

## Evaluate working-tree changes against deployed

From the repository root, run the comparison for each league whose predictions could change.

```sh
make backtest-expected-points LEAGUE=nfl
make backtest-expected-points LEAGUE=cfb
```

This covers additions, removals, or changes to features, history, estimators, tuning, probabilities, and Locks.
Install the [development dependencies](../README.md) in `.venv` first. Make loads the checkout’s root `.env` when
present. Deployed/version references need read access to the Supabase release registry via `SUPABASE_DB_URL`,
historical feeds need network access, and CFB frame preparation needs `CFBD_API_KEY`. The referenced commit must
exist locally. The comparison writes only local evidence.

1. Resolve and pin the deployed model’s immutable release SHA. In its own checkout, prepare that recipe’s frame
   and load its dependencies. Prepare the working-tree frame with the candidate’s code.
2. Verify frame integrity, code provenance, seasons, and game/outcome/market coverage before either fit. Different
   feature schemas and earlier training histories are supported. Starting with the first evaluated season, both
   sides must have the same source games, results, and market lines. Consensus lines in new frames can correspond
   to source lines in older frames. Shared older games must agree, and any additional training games must precede
   evaluation. A population change needs its own study design.
3. Fit each recipe before the first kickoff of each selected historical week. The standard profile uses the latest
   three completed evaluable seasons and requires a prior complete season. Each cutoff receives the full tuning
   and refit procedure.
4. Open the printed job directory under `.backtests/expected_points/comparisons/<league>/<timestamp>/`. Begin with
   `report.md` and `lock_changes.parquet`. Each side has its own report, and `resolved_request.json` records the
   pinned references and inputs.

Keep source code, parameters, and notebook cells fixed through preparation and fitting. Put permanent changes in
the league recipe or its input modules and run the standard command again after editing them. The runner prepares
both frames automatically. Notebook execution by hand, quick runs, and a separate preflight are optional.

### Default dates and cost

Automatic preparation defaults to the previous calendar season from March onward and two seasons earlier during
January and February. It loads through that year in notebook week-one context, retaining prior training history.
With fully automatic inputs, explicit `SEASONS` sets the bound to the maximum requested season. `THROUGH_SEASON`
overrides it. With a saved input, the runner uses its last season as the loading context for the other side and
preserves full saved history unless explicitly bounded.

Quick samples every fourth chronological week of the latest evaluable season plus its last week. Full evaluates
four seasons weekly. Profiles change cutoff coverage and leave each fit’s tuning intact. Running quick immediately
before standard repeats overlapping candidate fits under the default cache policy.

## Optional controls

These options apply to the [Make targets](../Makefile) and
[comparison CLI](../scripts/backtest_expected_points.py). Use `LEAGUES=nfl,cfb` to start and wait for two
independent comparisons. Both receive identical options and keep separate jobs and caches. They share local
compute capacity. Explicit frame paths and output directories require a single league.

| Make option | CLI equivalent | When to use it |
|---|---|---|
| `LEAGUE=nfl` or `cfb` | `--league nfl` or `cfb` | Select the model. Make defaults to NFL; CLI requires a league. |
| `LEAGUES=nfl,cfb` | `.venv/bin/python scripts/backtest_expected_points_many.py --leagues nfl,cfb` | Convenience launcher for concurrent NFL and CFB comparisons; sequential cold runs are generally faster. |
| `PROFILE=quick` | `--profile quick` | Optional smaller preliminary comparison; full tuning at fewer cutoffs. |
| `PROFILE=full` | `--profile full` | Evaluate four completed/evaluable seasons rather than standard's three. |
| `SEASONS=2023,2024,2025` | `--seasons 2023,2024,2025` | Explicit evaluation seasons; prior complete warmup history is still required. With fully automatic inputs, their maximum supplies the history end unless overridden. |
| `THROUGH_SEASON=2025` | `--through-season 2025` | Explicit inclusive upper history bound on both frames, retaining earlier training history. |
| `CADENCE=2` | `--cadence 2` | Sample every second chronological week; overrides profile cadence, not tuning fidelity. |
| `BASELINE=version:1.0` | `--baseline version:1.0` | Compare with a particular live registered release instead of `deployed`. |
| `BASELINE=sha:<sha>` | `--baseline sha:<sha>` | Compare with an explicit commit containing the backtest protocol. |
| `CANDIDATE=<reference>` | `--candidate <reference>` | Override `working-tree`; accepts the same references as the baseline. |
| `OUTPUT_DIR=<new-path>` | `--output-dir <new-path>` | Name the job directory instead of using an automatic timestamp. Must not already exist. |
| `CACHE_WORKING_TREE=1` | `--cache-working-tree` | Opt into resumable candidate cutoff caching. Automatic frame preparation still runs. |
| `NO_CACHE=1` | `--no-cache` | Disable reading/writing cutoff caches for both sides; does not discard explicit saved run artifacts. |
| `BOOTSTRAP_SAMPLES=2000` | `--bootstrap-samples 2000` | Change paired uncertainty resampling; default is 2,000 with fixed seed 31. |
| `PREFLIGHT_ONLY=1` | `--preflight-only` | Prepare/check inputs and stop before fitting; useful for investigating feeds or setup. |
| `BASELINE_FRAME=<path>` | `--baseline-frame <path>` | Reuse an explicitly selected baseline frame bundle instead of preparing it. |
| `CANDIDATE_FRAME=<path>` | `--candidate-frame <path>` | Reuse an explicitly selected candidate frame bundle instead of preparing it. |
| `FRAME=<path>` | `--frame <path>` | Advanced shared-frame override, only when both versions have identical feature construction. Side-specific paths take precedence. |
| `CURRENT_YEAR=<year>` | `--current-year <year>` | Advanced notebook loading context; defaults to the history end and must cover it. Usually leave unset. |
| `CURRENT_WEEK=<week>` | `--current-week <week>` | Advanced notebook loading context; default is 1. Does not select backtest weeks. |
| — | `--cache-root <path>` | Override the local cutoff/environment cache root. |

## Fidelity limits

Each historical slate freezes immediately before its first kickoff. The runner loads a prepared frame once and
selects eligible rows in memory. Today’s historical feeds can contain revised scores, lines, or roster
information. These results approximate weekly forecasts. Exact intraday reconstruction would require timestamped
source snapshots.

- **Availability.** A result enters training after kickoff plus eight hours. Ordinary training also filters to
  earlier seasons/weeks. Chronological splits choose the nearest eligible boundary with more than eight hours
  between the final training kickoff and first validation kickoff, keeping every game together. Opponent ratings
  and smoothed efficiency observations respect the same availability lag at their snapshot, even at zero
  correction strength. CFB completion status additionally excludes unfinished results and statistics.
- **Scores.** Both football recipes predict actual points directly with ridge regression. The latest roughly 20% of
  games form the outer score holdout. A single inner chronological split selects ridge penalty and the
  team-feature group’s relative shrinkage. Imputation, missingness indicators, scaling, and categorical encoding
  fit inside each training partition. `include_sportsbook_features=False` refits without sportsbook score inputs.
  Market lines still determine bet selection and settlement.
- **Confidence.** With `score_holdout_method="walk_forward"`, the chosen score settings are refit before each
  holdout week on results available then. These forecasts generate separate historical margin and total error
  distributions. An untouched confidence-health tail assesses heads fitted on earlier holdout forecasts, with Lock
  selection reset for each season/week. The final score estimator refits on all eligible completed games. Legacy
  configurations retain static holdouts and chronological classifier tuning.
- **Locks.** For pick-aligned execution edge `e`, the resolved-win probability is
  `q = .5 + .1 × sign(e) × F(abs(e))`, where `F` is the empirical absolute-error CDF. Trust 0.2 shrinks the
  symmetric residual estimate 80% toward 50%. A ready head gives 50% at zero edge. Projected-total ties choose
  Over, against consensus before shopping a CFB quote. Actual pushes stay pushes. Predictions and expected units
  keep their estimated values even when the weekly minimum admits a below-break-even pick.

In the regular season, the shared selector ranks supported, ready spread and total selections with nonnegative execution edge by resolved
probability, then expected units, edge and stable game keys. The minimum bypasses only the probability and
positive-expected-value floors. Started selections count toward both minimum and capacity, including when absent
from a refreshed slate. Each league configures `minimum_weekly_locks`, `maximum_weekly_locks`, and
`extra_lock_min_probability`. The generic `PlayThresholds.min_combined_plays` and `LockPolicy.min_locks_per_week`
default to zero, retaining expected-units ranking and probability/value eligibility for older policies. See the
[NFL](../src/sports/football/nfl/expected_points/README.md) and
[CFB](../src/sports/football/cfb/expected_points/README.md) guides for inputs, coverage, and current league
settings.

## Playoff evaluation

Run the regular `make backtest-expected-points LEAGUE=...` comparison first for release evidence. Its default
notebook context is week one. NFL includes regular games and playoffs, so compare regular-season outputs
separately as well. CFB uses a regular-season frame. A CFP frame adds games and changes team history.
Never compare it directly against a regular-only frame or silently discard the additional games.

The separate [playoff study](../scripts/experiment_football_playoffs.py) uses fixed playoff targets. The
following example ends in the 2025 season. Start from an unused study path, keep the repository and recipe
fixed, and record the design, exact source and commands as described [below](#manually-written-study-and-report-files).
Week 22 requests a postseason frame, including earlier rounds. To run just one league, run its two commands.

```sh
study=.backtests/expected_points/experiments/$(date +%Y%m%dT%H%M%S)-playoffs
.venv/bin/python scripts/backtest_expected_points.py prepare-frame --league cfb \
  --current-year 2025 --current-week 22 --through-season 2025 --output-dir "$study/playoffs-cfb"
.venv/bin/python scripts/experiment_football_playoffs.py --league cfb \
  --frame "$study/playoffs-cfb/frame.parquet" --seasons 2019 2021 2022 2023 2024 2025 \
  --output "$study/study-cfb"
.venv/bin/python scripts/backtest_expected_points.py prepare-frame --league nfl \
  --current-year 2025 --current-week 22 --through-season 2025 --output-dir "$study/playoffs-nfl"
.venv/bin/python scripts/experiment_football_playoffs.py --league nfl \
  --frame "$study/playoffs-nfl/frame.parquet" --seasons 2017 2018 2019 2020 2021 2022 2023 2024 2025 \
  --output "$study/study-nfl"
```

Each variant refits at the first kickoff of each round using the shared chronological fitter and the same
available lines. The control (`regular-labels`) removes playoff score labels from both fitting stages while
keeping team form fixed. The pooled model uses earlier available playoff outcomes too. The context variant
adds round, site, rest difference and a bye proxy. NFL already uses rest. CFB rest and bye proxies see only
earlier games in the eligible frame. Treat these as retrospective comparisons on the same games. The context
variant is research only.

Inspect `design.json` for observed coverage, each variant's `configurations.json` and `report.md`, and the two
paired comparisons for season sensitivity and season-week intervals. Check scheduled matchups and missing
markets separately. Predictions carry the count of earlier eligible playoff labels and two
`minimum_three_*_lock` columns for the same picks under the regular-season minimum. The actual playoff rule
sets the minimum to zero, requires at least 52.5% probability and positive expected units, then ranks by expected
units. Existing readiness, provider support, caps and CFB extra thresholds still apply. A round with no Locks
has no Lock win rate. The same rule applies in live selection, health evaluation and Lock replay.

## Read results in Python or a notebook

A run records prediction errors, market benchmarks, win/loss/push counts, confidence, calibration, Lock frequency,
per-season records, and per-cutoff timing. Paired comparisons use identical evaluated game keys and fixed-seed
season-week block bootstrap intervals. The default is 2,000 samples with seed 31. Inspect per-season and weekly
changes alongside pooled metrics.

```python
from src.model_patterns.expected_points.inspection import load_backtest_comparison
from src.model_patterns.expected_points.backtesting import load_backtest_run

comparison = load_backtest_comparison(job_dir)
comparison.deltas.query("cut_type == 'overall'")
comparison.lock_changes.query("spread_lock_change != 'neither'")
candidate = load_backtest_run(job_dir / "candidate")
candidate.summary.query("cut_type in ['overall', 'season', 'season_phase']")
```

Pushes count in the record and are excluded from win-rate denominators. A record with no decisions has an
undefined win rate. AUC near 0.5 indicates little confidence ranking power. `*_lock_calibration_gap` measures mean
stated probability minus observed win rate on resolved Locks. Positive `*_mae_advantage_vs_market` means the score
model had lower mean absolute error than its market benchmark. Bootstrap intervals describe the evaluated
population and do not correct for choosing among many experiments.

## Saved results and recovery

All paths below are under Git-ignored `.backtests/expected_points/`. Read its local `AGENTS.md` when present.

| Location | Contents |
| --- | --- |
| `comparisons/<league>/<timestamp>/` | Request, resolved options, preflight, execution log, status, bounded input bundles, executed preparation notebooks, complete runs under `baseline/` and `candidate/`, paired predictions, reports, deltas, and Lock changes. |
| `runs/<league>/<name>/` | Standalone score runs, each with manifest, predictions, summary and report. New runs with complete calibration history also contain the per-cutoff Lock holdout. |
| `frames/<league>/` | Optional notebook exports or named standalone preparation outputs. |
| `cache/<league>/`, `environments/` | Cutoff results and cached Python environments for release references. |
| `experiments/<dated-study>/`, `reports/` | Study design, attempts, analysis, and cross-study assessments. The local `README.md` indexes selected evidence. |

If one side or report fails, reuse the completed side from a fresh job directory. The runner finds a comparison
artifact’s sibling frame automatically. Standalone or older artifacts need an explicit matching frame. Match
profile, seasons, cadence, and source universe. Omit a stale candidate frame to regenerate it after editing code.

```sh
make backtest-expected-points LEAGUE=nfl \
  BASELINE=artifact:/absolute/path/to/previous-job/baseline \
  CANDIDATE_FRAME=/absolute/path/to/previous-job/frames/candidate.parquet
```

The copied fit retains its original manifest, timestamp, source commit, Python and dependency identity,
predictions, summary, and any saved Lock holdout and report. A missing report can be rendered from the completed
fit. Reuse a candidate with `CANDIDATE=artifact:<path>` similarly. Full-history source fingerprints stay with each
saved run. When training spans differ, comparison views share a separate fingerprint for the verified evaluation
population.

A killed process may leave `status.json` at `running`. Check the original process/session and tail its execution
log before retrying. Retain referenced runs, caches, and complete Parquet/JSON bundles when cleaning up. Use a
temporary directory for disposable smoke checks.

## Reference resolution

`deployed` and `version:N.N` read the immutable `source_git_sha` of the release from Supabase. A later retraining
run’s SHA cannot move a version’s baseline. The verified release workflow initializes the bootstrap release’s null
SHA once. `sha:<ref>` pins an explicit Git commit. References predating the runner need saved run artifacts and
matching frames. Baseline and candidate can each use these references, `working-tree`, or
`artifact:<run-directory>`.

Temporary release checkouts use the caller’s interpreter when dependency fingerprints match and a cached
environment when they differ. A reference’s preparation and fitting use the same pinned commit.

## Cache behavior and reproducibility

A cutoff cache entry must match its recipe fingerprint, configuration, input history, target slate, and kickoff.
The recipe identity covers Git SHA, protocol, dependencies and relevant source. Shared expected-points,
selected-league and football-transform modules are discovered recursively so new local Python helpers participate.
A corrected historical input invalidates affected cutoffs and every later fit using that history.

Working-tree caching defaults off. `CACHE_WORKING_TREE=1`, `--cache-working-tree`, notebook
`backtest_cache_working_tree=True`, or the equivalent `BacktestSpec` option enables one rolling namespace per
league. A refit invalidates the previous metadata before replacing its payloads, so interrupted publication
results in a cache miss. Released/version and explicit-SHA caches are enabled by default. `deployed` shares a
`version-N.N` namespace with the corresponding version, and explicit SHAs use fingerprinted namespaces.
`NO_CACHE=1` disables cutoff reads and writes on both sides.

A declared holdout checksum requires the matching file. If a holdout is missing or damaged, remove that cutoff’s
metadata JSON to refit it. Older entries without holdout data remain usable for weekly-history replay.

## Optional frame preparation and notebook inspection

Use standalone preparation to inspect feature construction before fitting.

```sh
.venv/bin/python scripts/backtest_expected_points.py prepare-frame \
  --league nfl --recipe working-tree --current-year 2025 --current-week 1 \
  --through-season 2025 --output-dir .backtests/expected_points/frames/nfl/my-inspection
```

Preparation trims the selected notebook at the unique pre-training export boundary, validates its schema
(including older 4.4 notebooks without cell IDs), and saves the executed preparation notebook, log,
`frame.parquet`, and `frame.json`. It stops before training or persistence. In an interactive league notebook, set
`write_backtest_frame=True` and run through **Save historical backtest frame (optional)** to export `df` without
training. Keep source notebooks free of execution counts and outputs.

Normal notebook training, inspection/experiments, and comparison use separate cells. Use copies of frames and
configurations for experiments. `run_historical_backtest=True` enables a comparison only in interactive mode,
using the current candidate frame and preparing the baseline separately. Papermill/API runs cannot launch that
comparison.

Keep every frame with its JSON sidecar. The loader checks row and column metadata and verifies newer bundles’
Parquet checksums. Code provenance and notebook hashes are checked when present. If legacy provenance is
uncertain, regenerate the frame. To filter an input and preserve structured trace columns, use the frame helpers
and record truthful provenance for the new bundle.

```python
from src.model_patterns.expected_points.backtest_artifacts import load_backtest_frame, save_backtest_frame
from src.model_patterns.expected_points.backtest_workflow import historical_frame

frame = load_backtest_frame("path/to/frame.parquet")
save_backtest_frame(historical_frame(frame, 2025), "nfl", destination="path/to/bounded.parquet")
```

## Run one recipe without comparison

```sh
.venv/bin/python scripts/backtest_expected_points.py run \
  --league nfl --profile standard --recipe-version working-tree \
  --frame .backtests/expected_points/frames/nfl/latest.parquet \
  --output-dir .backtests/expected_points/runs/nfl/my-run
```

Choose a fresh output directory. `--cache-working-tree` enables cutoff reuse. The process logs timing and ETA, and
the run manifest records cache hits and training time by cutoff.

## Lightweight Lock-method replay

The [replay runner](../src/model_patterns/expected_points/lock_replay.py) evaluates probability heads and
selection policies against frozen weekly scores. It requires a completed standard run with at least three seasons.
An explicit run path is fully offline. `LOCK_SOURCE=deployed` (the default) and `version:N.N` resolve the
immutable registry SHA and find the newest matching local standard run under `comparisons/<league>/` or
`runs/<league>/`. `LOCK_EXPECTED_VERSION` can assert the exact recipe label.

```sh
make replay-expected-points-locks LEAGUE=cfb LOCK_SOURCE=artifact:/absolute/path/to/score-run
```

The default `weekly` history uses earlier forecasts whose results were available before the target cutoff. New
runs can replay exact production calibration inputs from checksummed `lock_training.parquet` with CLI
`--training-history score-holdout --variants symmetric_residual_0.2`. Missing exact histories or required recorded
probabilities fail validation. Use the weekly approximation explicitly for older sources. Neither mode refits
scores. Predictor allowlists exclude postgame and prior-pick outcome information.

The strict research screen uses the earliest season(s) for warmup, the penultimate season for development, then
freezes `selection.json` before scoring the final season. It defaults to a 55% minimum probability, positive
expected units, and at most five Locks across both markets per week. At −110 a one-unit bet wins 100/110 units,
loses one unit, or returns zero profit on a push. Pushes remain in turnover and score-error distributions but are
excluded from resolved-win classifier outcomes.

| Phase | Promotion criteria |
| --- | --- |
| Development | At least 25 Locks, ≥0.1% relative Brier improvement versus the chronological shrunken base rate, non-worse log loss, at most five percentage points of overconfidence, and a positive lower 95% bootstrap bound on net units. |
| Confirmation | At least 15 Locks, positive net units, Brier and log loss no worse than the base rate, and a positive lower profit bound when development and confirmation are combined. |

Inspect the source/design manifests, ledger, decisions for each variant, frozen selection, confirmation metrics,
promotion checks, and report in the study directory. The report retains confirmation bets that the frozen rule
selected even when promotion fails. Distinguish the research thresholds above from each production league’s
minimum and maximum.

To investigate weekly volumes instead, use the retrospective cadence screen.

```sh
make replay-expected-points-locks LEAGUE=nfl LOCK_SCREEN_CADENCE=1 LOCK_MIN_PROBABILITY=.525
```

It fits each head once per cutoff and evaluates registered volume, allocation and overflow policies on the same
probabilities. The target is two or more Locks in at least 80% of ordinary weeks (NFL 1–18, CFB 1–14), with
separate empty-week and higher-volume counts. `screen.json` discloses that all evaluated seasons have been
exposed. A policy grid is exploratory. For an exact selection replay, retain the production probabilities,
support, readiness, push estimates, and saved Locks, and build the policy from the league’s recipe. Research at
assumed −110 cannot establish which historical prices were executable.

## From an improvement idea to a release

1. Define the mechanism, fixed games, reference recipe, windows and selection criteria before measuring a variant.
   Test chronology and correctness, record failed and rejected variants, and inspect both pooled and per-season
   results.
2. Run the standard comparison on the selected implementation. If a fresh comparison is explicitly waived after a
   prediction change, annotate the prior evaluation report and index with that gap. Earlier metrics measure the
   previous recipe.
3. Update the affected league’s `UNRELEASED.md` and entire public How It Works explanation. Review both leagues
   for shared changes. Keep changes and assumptions in public notes, the current model and limitations in How It
   Works, and detailed evaluation evidence in local reports.
4. Run `make prepare-model-release` on the feature branch before the original commit/merge. Commit the prepared
   notes, version manifest, cleared drafts and methodology with the implementation. Follow
   [model releases](operations.md#model-releases) and
   [deployment and recovery](operations.md#deployment-and-recovery) for revisions, review, publication timing,
   registration and recovery.

## Manually written study and report files

Create a fresh `experiments/<YYYYMMDD>-<study>/` for a multi-variant question. A useful `PLAN.md` identifies the
mechanism, baseline, provenance, fixed population, dates, and selection/confirmation criteria. In `runs.csv`
record every attempted variant, settings, command, coverage, status, artifact path, and metrics. Use `REPORT.md`
for conclusions and limitations. Reference the generated jobs instead of copying them.

Write cross-study syntheses to `reports/<date>-<league-or-release>-<subject>.md` and link the selected jobs and
narrative from the local index. Include intervals, season sensitivity, search exposure, and outstanding
validation. Generated manifests and reports stay intact. Record evidence limitations in the relevant study and
index. Keep local evidence out of Git and export it separately when sharing is requested. These reports can be
absent from a fresh clone.

## Efficient monitoring for agents

Keep the job directory, process/session ID and execution log. Use per-cutoff progress and ETA to time status
checks and check the process before retrying a quiet job. If concurrent fits oversubscribe local resources, a
process-local limit such as
`env LOKY_MAX_CPU_COUNT=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 make backtest-expected-points LEAGUE=nfl`
bounds workers and threads while retaining full tuning.

## Frozen-input estimator investigations

Use [the estimator study runner](../scripts/experiment_score_models.py) with an explicit checksummed `--frame`,
completed ridge `--baseline`, fresh `--output`, `--league`, and `--variant ridge|tree|compact|blend`.
`--no-sportsbook` refits without sportsbook score inputs. The default evaluation seasons for this script are
2023–2025. The [legacy tree experiment](../scripts/experiment_legacy_score_tree.py) retests the original
direct-tree grid. The [residual tree experiment](../scripts/experiment_residual_score_tree.py) fits a shallow
correction to ridge, permitting zero contribution.

These experiments preserve the weekly fitter, chronological tuning, holdout, selection policy and paired reports.
They disable cutoff caching and save source, settings and per-cutoff tuning. Use frozen inputs only for a defined
research question. A deterministic rerun confirms implementation parity. Check year sensitivity and the effects of
research exposure before drawing conclusions about accuracy.

- [Study analysis](../scripts/analyze_score_model_research.py) builds metrics and forecast-correction tables.
- [Fit diagnostics](../scripts/diagnose_score_model_research.py) inspect the first cutoff’s training fit. Its
  tuning validation has already been used for selection.
- [Season sensitivity](../scripts/score_research_robustness.py) adds paired year-by-year, leave-one-year-out, and
  season-then-week bootstrap estimates. Repeat `--legacy-comparison <league>=<comparison-directory>` for
  comparable ridge/tree runs. The script can pool with a matching `<league>-legacy-tree-earlier` run.

## Controlled opponent-adjustment research

The [adjustment runner](../scripts/experiment_opponent_adjustment.py) uses a completed deployed comparison
(`--baseline`), frozen scalar sources (`--sources`), and a fresh `--output`. Controls include ridge penalty
(`--alpha`), cross-season weight (`--carryover`), correction fraction (`--strength`, zero to one), EWMA base span
(`--span`), FCS pooling, selected metrics, history start and excluded seasons. Dynamic metrics use the larger of
the base span and target week. Zero season carryover and no current observations produce a neutral correction.
Exclusions here remove rating and efficiency history while preserving the score-training population.

`--prepare-only` saves a source-fingerprinted frame. Use `--prepared-frame` to reuse it. Matching `--raw-frame`
and `--adjusted-frame` endpoints can be blended at the requested strength when ratings, observations and smoothing
agree. The script verifies evaluated games, preserves unchanged features, and saves source checksums, frame and
paired report. Its default quick screen uses explicit 2023–2024 seasons. Confirm a selection on later seasons with
full tuning and disclose any prior exposure. A changed production feature calculation requires regenerated
candidate inputs and the standard comparison.

### Explicit training-history experiments

The [CFB history experiment](../scripts/experiment_cfb_training_history.py) isolates changes to training rows.
Supply `--reference-frame`, its completed `--reference-run`, a checksummed `--history-frame` with identical
existing values and only strictly earlier additional games, and a fresh `--output`. `--starts 2018 2015 2013`
selects candidate first seasons. `--exclude-seasons 2020` removes those training rows. Mask excluded seasons
during feature construction too if the study requires their influence removed from ratings. The source policy is
documented in the
[CFB guide](../src/sports/football/cfb/expected_points/README.md#sources-and-historical-coverage).

The default evaluation profile is standard on 2023–2025. Each requested start must have usable games. Verify
historical quote coverage before fitting. Synthetic provider labels alone do not establish executable sportsbook
prices. A proxy-data study requires an explicit policy and retains the real sportsbook evaluation population. The
runner checks every variant before fitting, saves each full-history fingerprint, and records the common evaluation
identity in `design.json`. Use the normal comparison to evaluate a production history change with regenerated
features.
