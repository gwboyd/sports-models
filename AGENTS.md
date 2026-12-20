# Working in sports-models

This repository serves NFL and college football expected-points predictions and NBA first-basket picks. Start with the [project README](README.md) for local setup and a map of the runtime.

## Choose the guide for your change

| Working on | Read first |
| --- | --- |
| Football inputs, features, notebook behavior | [NFL model](src/sports/football/nfl/expected_points/README.md) or [CFB model](src/sports/football/cfb/expected_points/README.md) |
| Training, historical comparisons, experiments, cache or report changes | [Backtesting guide](docs/expected-points-backtesting.md). Also read the local `.backtests/expected_points/AGENTS.md` if present before editing research artifacts. |
| API updates, persistence, scheduling, release preparation or deployment | [Operations](docs/operations.md) |
| Frontend, mobile behavior, team assets, API types or browser tests | [Frontend README](frontend/README.md) and [Next.js instructions](frontend/AGENTS.md) |

## Implementation boundaries

- Put shared modeling and tracking behavior in `src/model_patterns/expected_points/`, shared football transforms in `src/sports/football/transforms/`, and league-specific feed handling beside its notebook. Keep notebooks usable interactively and through Papermill. Reuse module code for logic both paths depend on.
- Keep dataframe contracts and feed validation at their existing sport or league boundary. Preserve pregame availability, chronological training splits, and game identity across features, fitting, and evaluation. Use the shared [playoff round mapping](src/model_patterns/expected_points/playoffs.py). Keep non-CFP bowls out of college schedules, ratings, and training.
- Keep SQL access in `src/utils/db/`, model-specific schemas at the API boundary, and write authorization in the transactional writer. Preserve pick versions and started games when refreshing a slate. An operational write, including its scheduled completion link when applicable, must commit or roll back together.
- Follow the [Studio rollout](docs/studio-training.md). Share the football calendar and transactional writer. Only the selected host may publish automatically. Studio shadow runs stay read-only. Keep manual and scheduled Studio entry points under the release lock. Local verification uses fixtures, read-only notebooks, or a disposable database. Keep credentials server-side, out of Git and out of the Docker context.
- Use typed Python interfaces and strict TypeScript. Follow existing module and component naming. Preserve the historical CFB source archive and vendored packages under `python/` unless the task explicitly concerns them.

## Verification and release

- Run the applicable suites from the [setup guide](README.md#verification). Test changes through their normal entry points. For UI changes, exercise the affected workflow on desktop and mobile with local fixtures.
- Version the recipe that produces a pick. Changes to features, fitting, probabilities, or Lock selection require release review. Changes confined to scheduling, grading existing picks, presentation, or tooling normally retain the current version.
- For a prediction-affecting change, run `make backtest-expected-points LEAGUE=nfl` or `LEAGUE=cfb`. For playoff changes, also run the [round-by-round evaluation](docs/expected-points-backtesting.md#playoff-evaluation). Review the evidence, update the league's release draft and public methodology, and prepare the version on the feature branch before committing the release. Follow the [release procedure](docs/operations.md#model-releases).
- Notebook workflow changes require a human-verified update before merge. Packaging, authorization and deployment changes require reviewer approval. Production deployment is a separate, explicit operation from clean main.

## Maintain the documentation

Update the guide that owns a behavior, interface, or workflow in the same change. Review this file as part of that work and revise it when shared conventions, verification requirements, or document ownership change. Keep specialized details in their guide and link to it here. Replace stale instructions, check links, and transfer any lasting decision before removing an obsolete document. Keep review findings in the PR and model experiment evidence in the designated local study directories.
