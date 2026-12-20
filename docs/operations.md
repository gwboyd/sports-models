# Operating the sports models

Use this guide when changing the database, submitting or diagnosing an update, preparing a model release, or deploying the backend. Local development and tests are covered by the [setup guide](../README.md). The [SAM template](../template.yaml) defines the deployed resources.

## Database

The backend connects to pooled Postgres using `SUPABASE_DB_URL` and `SUPABASE_SCHEMA` (default `sports_models`). The frontend reads the HTTP API. Keep row-level security enabled and revoke schema, table, view, and sequence access from browser roles. Initial connections use a five-second timeout and up to three attempts. Query execution has a separate lifetime.

Use the [transactional setup SQL](../db/sql/001_create_sports_models_schema.sql) to initialize a fresh database. Supabase supplies the roles named in its privilege revocations. On a fresh, disposable vanilla Postgres instance, first create the missing roles with `CREATE ROLE anon NOLOGIN` and `CREATE ROLE authenticated NOLOGIN`. The script creates the `sports_models` schema. For an existing environment, review the differences and apply only the required statements while model updates are idle. Preserve legacy defaults, pick attribution, and existing history. Confirm schema compatibility before deploying code that uses new fields.

For Studio, also review the [worker role setup and read checks](studio-training.md#database-access-before-shadow-testing) before shadow testing.

| Records | Operational meaning |
| --- | --- |
| League-specific picks, results, pick updates and latest views | A saved pick and its result share `(year_week, game_id)`. Refreshes retain started picks, their original version and write time. The database writer commits picks, grades, audit history and the scheduled completion link in one transaction. |
| `model_releases` | Immutable recipe identity per league and version. Deployment and first publication are distinct. Only publishing a pick from that release sets `first_pick_at`. |
| `football_training_owner`, `studio_publications` | Host ownership, selected Studio revision and commit receipts. The worker leaves unchanged started picks out of the write batch. |
| `schedule_coordinator_state`, `scheduled_model_updates` | Next feed check, planned windows, delivery attempts, completion and update-history link. Use `model_key` with `update_id` to find the model-specific history row. |
| `nba_first_basket_picks` | A batch upload replaces all picks for its supplied dates atomically. Invalid dates, duplicate player/date pairs and non-finite numbers return 422. Reads retain historical dates. |

The deployed training Lambda owns automatic writes through the shadow trial. The [Studio rollout guide](studio-training.md) covers the required additive SQL, local schedule, release commands, cutover and recovery. After handoff only the selected Studio release publishes automatically. The AWS instructions below describe operation while AWS owns training. The coordinator writes plans and scheduling state. Local HTTP/SAM update requests return 403. Interactive notebooks default to read-only. An intentional local write requires `allow_non_aws_write=True` and the exact interactive `WRITE <LEAGUE> <VERSION>` confirmation. `client_name` records attribution.

Picks and result games include a nullable `playoff_round` derived from league, season and stored week. Keep the original football season for January and February kickoffs. The [round mapping](../src/model_patterns/expected_points/playoffs.py) uses NFL weeks 19–22 since 2021 (18–21 earlier) and stable CFP keys 19–22 for first round through title. Only 21 and 22 exist for the four-team CFP. The API and database keep existing game IDs, year-week keys and numeric week filters.

## On-demand updates

The API accepts the applicable key in the `Authorization` header. Keep distinct values for admin, read and NBA credentials. Missing, blank and legacy placeholder keys are disabled. SAM supplies inbound HTTP keys only to the API function. The functions separately receive the database and CFBD credentials they need.

Submit a refresh to `POST /nfl-update-picks` or `POST /cfb-update-picks` with admin access, a `client-name` other than the reserved `notebook`, and no body (or an empty object). The server selects the current eligible slate. Use one stable `Idempotency-Key` per intended request, scoped to the league. Keys accept 1–200 letters, digits, periods, underscores, colons or hyphens.

```sh
curl -i -X POST "$API_URL/nfl-update-picks" \
  -H "Authorization: $ADMIN_API_KEY" -H "client-name: operator" \
  -H "Idempotency-Key: $REQUEST_KEY"

curl "$API_URL/model-update-jobs/$RUN_KEY" -H "Authorization: $ADMIN_API_KEY"
```

| Response | What to do |
| --- | --- |
| 202 | Follow `Location` or `status_url`. The trainer is queued for a UTC minute roughly one to two minutes after selection and may wait for another invocation. |
| 200, `not_scheduled` | No upcoming eligible slate. No job was created. |
| 200 on replay | Inspect the returned completed, cancelled, missed, or unconfirmed outcome. Reusing the key preserves the original job and slate. |
| 503 or connection loss | Retry the same request with the same key. The API also echoes the effective key on a 503. Once an unconfirmed plan's delivery time has passed, inspect its history and AWS delivery before submitting a fresh key. |

Admin job-status reads cover automatic and manual runs. They expose attempts, recorded status and timestamps. Failed attempts receive a generic error summary. Use the run key and request ID in the trainer logs for the exception. Completed rows link to the update's version, SHA when available, runtime and counts. A 404 means the run key was not found. A delayed manual request is cancelled if a newer slate was published.

## Automatic scheduling

While AWS owns training, EventBridge wakes the coordinator at 4:45 a.m. and noon Eastern. Per-league database state determines when it should fetch schedules. For each active slate it schedules a 5 a.m. daily refresh and one refresh an hour before the first kickoff in each populated window on each game date: before 2 p.m., 2 p.m. through 6:59 p.m., and 7 p.m. onward, Eastern time. The named one-time schedules are reconciled when kickoffs move. The coordinator schedules training through a dedicated IAM role.

The currently published week advances once its applicable games finish and 5 a.m. Eastern on the following date has passed. Training selection moves forward from the published slate, including when a postponed game has an earlier week label. A published new-season slate outside the four-day active horizon receives weekly offseason training. With no future games, the coordinator backs off to weekly feed checks unless a started pick on the published slate or a final score for an older ungraded pick requires another check. An unfinished older game remains eligible for routine feed checks.

The coordinator uses the same playoff eligibility and round mapping as the notebooks. CFBD supplies both season types in a single request per year. Skip unmatched bracket slots and all postseason games without an explicit CFP stage. A confirmed playoff slate has a 21-day active horizon to cover longer gaps. When the final regular games or an intermediate round have started and the next matchup is missing, keep checking on the twice-daily schedule for up to 14 days. During this window a future season cannot displace the unfinished bracket. The title game ends this wait. Missing betting lines can delay a pick until a later scheduled refresh.

Ordinary updates grade saved picks. Where ordinary training has stopped or follows offseason cadence, the coordinator checks ungraded pick keys for the seasons in the current feed and can schedule a result-only job for each original saved slate. The trainer matches a final score by season and game, waits until at least eight hours after kickoff, then grades the saved pick's line and version. A new feed week for a postponed game does not change its saved slate. A grading-only write leaves picks and release activation intact.

**Diagnosing a run.** Look up its row in `scheduled_model_updates` and correlate the run key with coordinator and trainer logs. The trainer has reserved concurrency of one. Atomic claims and the completion link handle at-least-once delivery. A claim lasts 15 minutes. A repeated delivery after commit can recover the completed run. A failed attempt can still be retried by AWS. One-time schedules delete themselves after delivery, while Postgres retains history.

For `outcome_unconfirmed=true`, inspect the schedule delivery and the Lambda failure queues before requesting another run. This status applies to unconfirmed planned jobs past their delivery time and nonterminal jobs more than three hours overdue. Automatic expiry also protects claims newer than 30 minutes. A missing completion row alone cannot establish that AWS exhausted retries.

## Model releases

NFL and CFB version independently. Use a major version for a methodology or expected-behavior change and a minor version for a smaller prediction change. Routine retraining uses the same version. The [manifest](../model-versions.json) describes prepared source. The registered `source_git_sha` pins the canonical recipe, while a pick-update SHA identifies a particular execution. Historical records use bootstrap 1.0; its exact pre-versioning revisions are unavailable.

1. Compare a prediction change with the deployed baseline using the [backtesting guide](expected-points-backtesting.md). Maintain the affected league's `UNRELEASED.md`, public How It Works explanation and local evaluation evidence. Include all affected leagues for a shared recipe change. Record any explicitly waived comparison in the existing local report and index.
2. Write a short release title, `## Public Summary`, and `## Changes`. Describe what a reader should expect. Keep experimental metrics and rejected variants in local research records. Update the complete methodology page to match the intended recipe and coordinate its publication with the backend release.
3. Before the release commit, run `make prepare-model-release` on the feature branch. It reads the registry, presents source changes, and asks for version choices and confirmation. It archives each draft under `releases/vN.N.md`, updates the manifest, and empties the prepared drafts. Review and commit those files together. Preparation writes local files only.
4. To amend a prepared, unregistered version, copy its complete release notes back into the draft, edit that draft and rerun preparation. Registered notes are immutable. Keep versions and empty drafts for prediction-neutral work.

If a registered version is kept despite changed source or dependencies, review the changes before selecting `neutral`. Missing Git history needs fetching. If the baseline has no SHA, classification needs manual review. After interrupted preparation, inspect the local diff and restore or finish the affected release files before committing.

## Lambda packaging

All three functions use the [ARM64 Python container](../Dockerfile). The [Docker context rules](../.dockerignore) allowlist runtime inputs, including both football notebooks, the CFB games archive, and advanced game stats. Check the context whenever a runtime input moves. Keep secret files, cached experiments, environments and unused historical datasets out of the image.

Validate the template with `sam validate --lint --template-file template.yaml`. With SAM CLI, Docker, and a configured local environment, run `make sam-build`, then `make sam-invoke-health` or `make sam-api` (port 3001). Sample events live under [events](../events). Check notebook-driven changes with a human-verified update, including pick counts, started games, graded results, attribution, history and reads. Use a disposable data environment for integration work.

**Native dependency upgrades.** The Python 3.11 Lambda base uses Amazon Linux 2 and glibc 2.26. The patched ARM64 wheels identified for Pillow 13.0.0 and PyArrow 23.0.1 require newer glibc. The existing pins have known advisories. Coordinate a Python 3.12/Amazon Linux 2023 and pandas compatibility upgrade, including target-image import, API, notebook and historical prediction checks, before changing these pins. Studio macOS tests alone cannot establish image compatibility.

## Deployment and recovery

Production changes require separate authorization. Review deployment, packaging and auth changes before merge. Deploy one release at a time from a clean `main`, including untracked files. Set the database URL and an explicit `SUPABASE_SCHEMA` along with the API and CFBD keys in the root environment. Use `make sam-deploy`. Direct SAM deployment bypasses release validation and registration.

The command checks the database schema, committed versions and release notes against Supabase, confirms source and version choices, builds and deploys the `sports-models-v2` stack in `us-east-1`. It verifies all three functions are active at the planned Git SHA, the trainer versions, and the API/coordinator target configuration before registering and verifying releases. Kept release SHAs remain fixed. The first verified protocol-capable deployment can initialize a null bootstrap SHA once.

An ignored `.aws-sam/model-release-plan.json` retains the confirmed notes, hashes and versions until verification finishes. Preserve it during recovery.

- **Build or deployment failed.** Inspect AWS and the registry. Fix the external cause and rerun `make sam-deploy` on the same clean commit. Resolve the old plan before deploying different source.
- **Deployment succeeded, verification or registration failed.** Run `make sam-register-releases`. It validates and rechecks the saved plan and AWS configuration before completing registration without rebuilding.
- **Recovery plan damaged.** Restore the original plan and verify actual AWS/registry state. Removing a plan to bypass validation loses the snapshot needed to register the intended release.
- **After deployment.** Check `/health`, verify read endpoints, then verify an authorized keyed refresh on the selected host against its stored picks, grades and linked history. When Studio owns training, confirm that AWS schedules remain disabled and new HTTP refreshes return 403.
