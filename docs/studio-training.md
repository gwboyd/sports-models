# Football training on Studio

The published site, read API, Supabase records and NFL chart URLs stay in place. Studio runs the shared [calendar](../src/sports/football/schedule_coordinator.py), notebooks and grading locally. It reads the sports feeds and saved picks/results over outbound connections. Plans and attempts stay on disk. Only the selected publishing worker commits picks, grades, history and a publication receipt to Postgres. NFL charts go to the existing S3 keys after commit. There is no automatic AWS fallback.

| Phase | Calendar and compute | Publication |
| --- | --- | --- |
| Existing | EventBridge and Lambda | AWS |
| Shadow | AWS plus independent Studio runs ten minutes later | AWS only |
| Cutover | AWS scheduling disabled, Studio held during handoff | Paused |
| Studio | Local calendar, manual jobs and training | Studio only |

## Before enabling a worker

Use isolated fixtures for development. Run `python -m pytest` (including local Jupyter tests), `plutil -lint deployment/studio/*.plist` and `cfn-lint template.yaml`. Review changes to deployment and authorization. Before merging, have a person verify the notebook update workflow in a disposable environment, including started games, model versions, picks, grades, charts, audit records and API reads.

Installation, real feeds and production changes each require authorization. Keep the host job separate from a managed private web app. WB Dev Platform Services reports process observations. The worker writes a static operations page locally. It has no HTTP listener and needs no inbound firewall rule.

## Database access before shadow testing

Apply the reviewed additive `football_training_owner` and `studio_publications` portions of the [setup SQL](../db/sql/001_create_sports_models_schema.sql) before the first shadow or SAM deployment. Include RLS and privilege revocations. Verify the singleton exists and its owner is `aws`. Deployment checks the owner using the release operator's connection.

Review the [worker grants and RLS policies](../db/sql/002_studio_worker_roles.sql) and existing memberships before applying them. These two groups have no login credentials. Use separate private logins with inherited privileges, no other grants and no RLS bypass. As the operator, grant `sports_studio_reader` to the shadow login. Leave the publisher group unassigned until cutover. Never grant either group to a browser role.

## Shadow deployment

1. Use clean `main` with the [project environment](../README.md#run-locally), Python 3.11, Homebrew libomp and uv. Use a persistent Git checkout. Keep release checkouts attached to that repository. The deployment command reads the usual root environment and release registry. Ensure `SUPABASE_SCHEMA=sports_models`. No credentials belong in the detached release.
2. As the Sandbox account, run `make studio-shadow`. Confirm the SHA and both current versions. This refuses pending model bumps and checks AWS ownership both before staging and before switching releases. After cutover it refuses to replace the publishing worker. It installs an isolated environment and kernel under `~/Developer/Services/sports-models/releases/<sha>`. It selects the release via `current` and records the mode in `selected.json`. Keep the service directory private (0700).
3. Privately create `~/Developer/Services/sports-models/worker.env` as the worker user (0600). Supply only `STUDIO_READ_URL` (a read-only pooled connection to the same database) and `CFBD_API_KEY`. The read role needs schema usage and SELECT on both leagues' picks, latest picks and results, including appropriate backend RLS access. Keep browser privileges revoked. Use the same underlying database for reads, publishing and deployment. Never copy the developer environment into a release.
4. Inspect any installed job, staged copy, log and controller inventory before making changes. Stage the [system plist](../deployment/studio/local.wills-studio-sports-models.system.plist) in `~/Developer/Schedules`, validate it and coordinate installation. An administrator installs the root-owned 0644 definition in `/Library/LaunchDaemons/local.wills-studio-sports-models.plist` and prepares `/var/log/WillsStudioJobs/sports-models.log` (0600, worker-owned in a root-controlled directory). The system job runs as `studiosandbox` after FileVault unlock. Verify the loaded definition, actual worker UID, schedule, exit status and output. Coordinate reboot verification separately.
5. Merge the [Services entry](../deployment/studio/service.json) into the operator's existing services array. Validate the complete configuration in isolation before coordinating a controller restart. Check `studio services` for a fresh observation of the correct system label. Registration alone cannot start a job or verify its output.

## Daily operation

The system job checks local state every five minutes and at load. Idle ticks perform no network requests. The shared planner retains the Eastern morning and noon checks, offseason backoff, playoff rules and one-hour pregame windows. Shadow shifts planning and training by ten minutes. Allow up to one tick of jitter plus time for a preceding job. Normal publication has no offset. Jobs and release changes take the same exclusive lock. If busy, wait for the active operation to finish and retry.

Inspect `launchctl print system/local.wills-studio-sports-models`, `studio services`, the job log and the timestamp on `~/Developer/Services/sports-models/status.html`. View this standalone file on Studio or copy just the snapshot over SSH. Never serve the service directory. The local `shadow.json` and `publish.json` histories are independent. Job history and shadow batches are retained for 30 days. Monitor service log and release disk use separately. Retain the current and recovery releases when cleaning old worktrees.

To request the current eligible slate as Sandbox, use the selected release. Reuse the same UUID after an uncertain response. A manual tick also processes due jobs.

```sh
cd ~/Developer/Services/sports-models/current
request=$(uuidgen)
echo "$request"
.venv/bin/python -m scripts.studio_worker --run nfl --request "$request"
```

Use `cfb` for college football. The release mode applies to manual jobs too. A failed plan retries after 15 minutes. A failed or interrupted run retries on the next tick up to three attempts. Known jobs expire after three hours or at the associated pregame kickoff, whichever is earlier. The worker checks receipts before refitting. A receipt confirms the database commit only. Check the public charts after recovery or a chart warning. The next successful NFL refresh republishes them. For a Studio export, a failure in a marked chart cell after a valid batch produces a `chart_error` warning. The worker still publishes picks and skips the incomplete chart upload. Earlier failures in training or tracking remain fatal.

A postponement can return a previously locked game to the prediction slate. The writer compares every persisted pick field except the new run timestamp against the locked database row. It skips unchanged started picks, preserving the original version and timestamp. It rejects new or changed picks at or after either the saved or submitted kickoff.

If Studio loses power or connectivity, the site keeps serving the last published records. Inspect stale, missed and failed jobs after recovery. Initial planning only creates future windows. Request a fresh eligible slate if needed. Use a new UUID for an intentional fresh run. Never backfill a started game. Grading-only jobs use the original saved slate.

## Review shadow evidence

Between updates, run the [reader count check](../db/sql/verify_studio_reader.sql) with the release operator connection and again with the actual `STUDIO_READ_URL` login. Both rows and every count must agree across connections. For each league, `visible_picks` must equal `view_picks`. Compare `visible_results` with the operator's count for the same latest keys. Ungraded games can make it lower than the pick count. Check populated history as well as the latest slate. Empty tables alone cannot establish that RLS permits reads. Stop and inspect grants, memberships and policies on any discrepancy.

Compare the `shadow/<run-key>.json` batches with the corresponding AWS history. Each includes the proposed records and, for predictions, differences against saved picks at comparison time. The snapshot may include started games or a different feed revision. Check missing games, market lines, picks, Locks, confidence, grading, runtime, model version and source revision. Investigate differences using the same inputs before attributing them to the host. Verify restarts, overlapping windows and failure recovery. A delayed comparison cannot demonstrate exact same-input parity. Cut over only after review.

## Switch the publisher

Use a quiet window with no open release plan and no imminent games. Keep the model versions unchanged for this handoff.

1. Verify the [database prerequisites](#database-access-before-shadow-testing) and reader counts again. Run `make sam-deploy` with AWS still owning training so all deployed functions include the guard. Verify the deployed SHA and both versions.
2. Place an empty `hold` file in the service directory to block new ticks. Allow existing work to finish. Pause manual submissions, drain AWS requests and check retries, failure queues and pending one-time schedules. Retire outstanding schedules in the dedicated training group and reconcile their unexecuted plan rows. Preserve all completed history. Check for new deliveries again after disabling the recurring schedules.
3. Grant `sports_studio_publisher` to a distinct backend login and configure its connection as `STUDIO_PUBLISH_URL` in `worker.env`. It needs read and upsert privileges on league picks and results, insert and read on update history and receipts, sequence usage, release reads and update of `first_pick_at`, and SELECT plus UPDATE on the fixed `singleton` column for the control row lock. Reserve changes to `owner` and `studio_sha` for the release operator. Provide an unattended `sports-models-charts` AWS profile restricted to uploading the existing NFL chart keys. Never grant Scheduler or Lambda permissions to the worker.
4. As the operator, switch authority in Postgres. Confirm exactly one returned row.

```sql
update sports_models.football_training_owner
set owner = 'studio', studio_sha = null
where singleton and owner = 'aws'
returning owner, studio_sha;
```

5. Run `make sam-deploy` again. Confirm `DISABLED` for both recurring schedules and the training state of all three functions. Existing one-time deliveries now skip training. New HTTP training requests return 403. Reads, historical job status and NBA uploads remain available. The dormant functions have no fallback role.
6. Run `make studio-deploy` from that same clean commit. Verify `selected.json`, `current`, and the selected SHA in the control row. Release the hold, check the next tick and verify a publication against its `studio_publications` receipt, corresponding league history, stored grades, public reads and NFL charts. Check that no AWS job published. Release activation requires picks. Grading alone leaves activation unchanged.

## Subsequent releases and recovery

Continue the existing [model release procedure](operations.md#model-releases) through `make prepare-model-release`, review and merge. Run `make studio-deploy` from clean main for recipe releases. It verifies the source, environment, archived notes and registry, preserves canonical SHAs on kept versions, registers new releases and selects the execution SHA. Routine model deployments need no SAM build. Use `make sam-deploy` separately for API changes after registering the versions on Studio.

A pending `deployment.json` blocks training. Inspect the plan, selected release and registry. Fix the underlying problem and repeat `make studio-deploy` from the original clean commit. The retry reuses its timestamp and actions. Do not delete a pending plan to unblock training. If the plan is damaged, restore it and reconcile the registry before continuing.

To stop publishing, place the hold, drain the worker and clear the selected Studio SHA under operator control. Restore working code through the normal release process, preserving registered history. An intentional return to AWS requires separate authorization, a verified compatible image and versions, a drained Studio, switching the owner to `aws` with a null Studio SHA, a fresh SAM deployment and reconciliation of outstanding schedules. Never run both publishers together.
