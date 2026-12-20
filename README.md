# Sports models

Boyd's Picks shows projected scores, spread and total picks, and graded records for NFL and college football, including the NFL playoffs and the College Football Playoff. Other college bowl games are excluded. An NBA first-basket page also displays uploaded picks and sizes suggested stakes using the reader's bankroll.

## Run locally

Use Python 3.11.5 or newer within the 3.11 series, uv, and a Node version supported by the [frontend package](frontend/package.json). On macOS, the Python modeling libraries also require Homebrew's `libomp`.

```sh
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements-dev.txt
uv pip check
npm ci --prefix frontend
```

For a new checkout, copy the [backend environment example](.env.example) to `.env`. Python loads the file at the checkout root. Set `LOCALHOST=True` for loopback development and use a disposable, initialized Postgres database for data-backed workflows. Set `SUPABASE_DB_URL` to its connection string and `SUPABASE_SCHEMA` to the configured schema. A process-health check works without model data.

```sh
make backend
# In another terminal
curl http://127.0.0.1:3000/health
make frontend-local
```

The frontend opens at `http://127.0.0.1:5173`. Local API docs are at `http://127.0.0.1:3000/docs`. The browser tests below supply their own data and work without a database, sports-feed credentials, or AWS access.

## How the pieces fit together

| Component | Responsibility |
| --- | --- |
| [Next.js frontend](frontend/README.md) | Fetches model data on the server and renders games, team favorites, results, and methodology. |
| [FastAPI entry point](main.py) | Authenticates HTTP requests and mounts the NFL, CFB, NBA, and job-status routes. Mangum adapts these routes to API Gateway. |
| [Football scheduling](src/sports/football/schedule_coordinator.py) | Selects slates and grading windows for EventBridge or the [native Studio worker](docs/studio-training.md). AWS remains the publisher throughout shadow testing. |
| [Training runtime](src/model_patterns/expected_points/runtime.py) | Executes the league notebook through Papermill. Shared tracking preserves started picks, records changes and grades completed games. |
| [Database access](src/utils/db/sports_models_db.py) | Reads and writes the backend-only Postgres schema. Production uses Supabase. NBA uploads replace picks for the supplied dates in one transaction. |
| [Infrastructure](template.yaml) | Defines the HTTP API, three Lambda functions, schedules, roles, and failure queues. The functions share a Lambda image built from this repository. |

## Verification

```sh
.venv/bin/python -m pytest
cd frontend
npm run lint
npm run typecheck
npm test
npm run build
npx playwright install chromium
npm run test:e2e
```

The browser suite starts fresh loopback services on ports 4010 and 5173. Stop an existing local frontend before running it. For Lambda image and API Gateway checks, use the SAM commands in [Operations](docs/operations.md#lambda-packaging).

## Guides

- For changing football features or running notebooks, start with the [NFL model guide](src/sports/football/nfl/expected_points/README.md) or the [CFB model guide](src/sports/football/cfb/expected_points/README.md).
- For evaluating a prediction change, running historical studies, or recovering a comparison, use the [backtesting guide](docs/expected-points-backtesting.md).
- For database setup, manual refreshes, scheduling, model releases, deployment and recovery, use the [operations guide](docs/operations.md).
- For UI development, local data, or team catalogs, see the [frontend guide](frontend/README.md). The public model explanations live in [NFL How It Works](frontend/content/nfl-how-it-works.md) and [CFB How It Works](frontend/content/cfb-how-it-works.md).
- For repository conventions and documentation ownership, see [AGENTS.md](AGENTS.md).
