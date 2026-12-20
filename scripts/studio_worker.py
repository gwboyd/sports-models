"""One launchd tick. Idle ticks read only local state and avoid importing the ML stack."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, time, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Callable
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
HOME = Path.home() / "Developer" / "Services" / "sports-models"
EASTERN = ZoneInfo("America/New_York")
UTC = timezone.utc
LEAGUES = ("nfl", "cfb")
SHADOW_DELAY = timedelta(minutes=10)
MAX_AGE = timedelta(hours=3)


def now_utc() -> datetime:
    return datetime.now(UTC)


def save(path: Path, data: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(data, handle, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


@contextmanager
def worker_lock(home: Path):
    """The same lock covers every worker, manual run, and release switch."""
    with (home / "worker.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check_checkout(path: Path, sha: str) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=path, text=True).strip()

    if git("rev-parse", "HEAD") != sha or git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("Release checkout does not match its deployment")


def next_slot(after: datetime) -> datetime:
    local = after.astimezone(EASTERN)
    for day in (local.date(), local.date() + timedelta(days=1)):
        for at in (time(4, 45), time(12)):
            candidate = datetime.combine(day, at, EASTERN).astimezone(UTC)
            if candidate >= after:
                return candidate
    raise AssertionError("No coordinator slot")


def refresh(name: str, now: datetime, delay: timedelta) -> tuple[datetime, dict]:
    from src.sports.football import schedule_coordinator as calendar

    league = calendar.ExpectedPointsLeague(name)
    # Shift the entire calendar in shadow, including the 04:45 rollover lookahead.
    logical = now - delay
    games, plans, grading = calendar.plan_league(league, now=logical)
    after = calendar.next_coordinator_check(league, games=games, now=logical)
    if grading or after <= logical + timedelta(hours=6):
        # A restart at 03:00 still needs today's 04:45 rollover check.
        after = logical + timedelta(microseconds=1)
    jobs = {}
    for plan in plans:
        key = plan.run_key.replace("aws-scheduler:", "studio:", 1)
        jobs[key] = {
            "league": name, "season": plan.season, "week": plan.week, "window": plan.window_key,
            "due": (plan.scheduled_for + delay).astimezone(UTC).isoformat(),
            "kickoff": plan.kickoff_at.isoformat() if plan.kickoff_at else None,
            "status": "planned", "attempts": 0,
        }
    # Keep weekly checks on the same slot despite launchd waking a few minutes late.
    if after == logical + timedelta(days=7):
        after -= timedelta(minutes=5)
    return next_slot(after) + delay, jobs


def manual_job(name: str, now: datetime, request: str) -> tuple[str, dict]:
    from src.sports.football import schedule_coordinator as calendar

    league = calendar.ExpectedPointsLeague(name)
    slate = calendar.select_plannable_week(
        league, games=calendar.load_schedule(league, now=now),
        latest_picks=calendar.get_expected_points_picks(league, latest=True), now=now,
    )
    if not slate or not any(not g.completed and g.kickoff > now for g in slate.games):
        raise ValueError("No upcoming slate")
    game = slate.games[0]
    return f"studio:{name}:{game.season}:{game.week}:manual:{request}", {
        "league": name, "season": game.season, "week": game.week, "window": "manual",
        "due": now.isoformat(), "kickoff": None, "status": "planned", "attempts": 0,
    }


def compare_picks(picks: list[dict], saved: list[dict]) -> dict:
    """Offset feeds can legitimately move. Preserve both key coverage and pick differences."""
    current = {str(p["game_id"]): p for p in picks}
    reference = {str(p["game_id"]): p for p in saved}
    fields = ("home_score_pred", "away_score_pred", "spread_line", "total_line",
              "spread_play", "total_play", "spread_lock", "total_lock",
              "spread_win_prob", "total_win_prob")
    changed = {}
    for key in sorted(current.keys() & reference.keys()):
        diff = [f for f in fields if current[key][f] != reference[key][f]]
        if diff:
            changed[key] = diff
    return {"changed": changed, "only_local": sorted(current.keys() - reference.keys()),
            "only_saved": sorted(reference.keys() - current.keys())}


def publish_charts(charts: dict[str, str]) -> None:
    import base64
    import boto3

    client = boto3.Session(profile_name="sports-models-charts").client("s3", region_name="us-east-1")
    for name in ("power_rankings", "offensive_epa", "defensive_epa", "feature_importance"):
        if name == "feature_importance" and name not in charts:
            continue
        client.put_object(Bucket="nfl-metrics", Key=f"charts/{name}.png",
                          Body=base64.b64decode(charts[name], validate=True),
                          ContentType="image/png", CacheControl="no-cache")


def execute(key: str, job: dict, release: dict, home: Path, publisher: str | None) -> dict:
    from src.model_patterns.expected_points.types import ExpectedPointsLeague
    from src.utils.db import sports_models_db as db
    from src.utils.postgres import json_dumps

    league = ExpectedPointsLeague(job["league"])
    name = league.value
    slate = {"season": job["season"], "week": job["week"]}
    version = release["versions"][db.model_key(league).value]
    identity = {"model_version": version, "source_git_sha": release["sha"]}
    grading = job["window"] == "grading"
    if release["mode"] == "publish" and publisher:
        previous = db.studio_receipt(league, db.StudioPublication(key, publisher))
        if previous:
            return {"picks": previous["picks_num"] if not grading else 0, "grades": None,
                    "version": previous["model_version"], "published": previous["write_time"].isoformat(),
                    "sha": previous["source_git_sha"], "recovered": True}
    if grading:
        from src.sports.football.grade_saved_picks import prepare_grading_batch
        batch = prepare_grading_batch(league, **slate, **identity, now=now_utc(), client_name="studio-grading")
    else:
        from src.model_patterns.expected_points.runtime import execute_expected_points_notebook
        result = execute_expected_points_notebook(
            ROOT / "src" / "sports" / "football" / name / "expected_points" / "notebook.ipynb",
            **slate, **identity, client_name="studio", export_batch=True,
        )
        if result["database_updated"] is not False:
            raise PermissionError("Notebook did not run read-only")
        batch = result["batch"]
    update = batch["update"]
    expected = {**identity, **slate, "year_week": f"{job['season']}_{job['week']}"}
    if any(str(update[k]) != str(v) for k, v in expected.items()):
        raise ValueError("Unexpected update identity")
    if any(p["year_week"] != expected["year_week"] for p in batch["picks"]):
        raise ValueError("Unexpected pick slate")
    summary = {"picks": len(batch["picks"]), "grades": len(batch["results"]), "version": version}
    if not grading and result.get("chart_error"):
        summary["chart_error"] = result["chart_error"]
        print(now_utc().isoformat(), key, "chart rendering failed", result["chart_error"])
    if release["mode"] == "shadow":
        comparison = {} if grading else compare_picks(batch["picks"], db.get_expected_points_picks(league, **slate))
        evidence = json.loads(json_dumps({"batch": batch, "comparison": comparison}))
        save(home / "shadow" / (key + ".json"), evidence)
        if comparison:
            summary["changed"] = len(comparison["changed"])
            summary["only_local"] = len(comparison["only_local"])
            summary["only_saved"] = len(comparison["only_saved"])
    elif release["mode"] == "publish" and publisher:
        if expired(job, now_utc()):
            raise RuntimeError("Expired while computing")
        check_checkout(ROOT, release["sha"])
        stamp = db.write_expected_points_run(league, **batch, studio=db.StudioPublication(key, publisher))
        summary["published"] = stamp.isoformat()
        if name == "nfl" and not grading and "chart_error" not in summary:
            # A chart outage must not turn a committed pick batch into a training retry.
            try:
                publish_charts(result["charts"])
            except Exception as exc:
                summary["chart_error"] = type(exc).__name__
                print(now_utc().isoformat(), key, "chart upload failed", type(exc).__name__)
    else:
        raise PermissionError("No publication authority")
    return summary


def expired(job: dict, now: datetime) -> bool:
    return (now >= datetime.fromisoformat(job["due"]) + MAX_AGE
            or (job["window"] not in ("daily", "grading", "manual", "offseason")
                and job["kickoff"] is not None and now >= datetime.fromisoformat(job["kickoff"])))


def tick(state: dict, *, delay: timedelta, run: Callable, persist: Callable,
         clock: Callable | None = None) -> bool:
    clock = clock or now_utc
    now = clock()
    jobs = state.setdefault("jobs", {})
    checks = state.setdefault("checks", {})
    ok = True
    for name in LEAGUES:
        if name in checks and datetime.fromisoformat(checks[name]["next"]) > now:
            continue
        try:
            next_at, desired = refresh(name, now, delay)
            for key, job in list(jobs.items()):
                if (job["league"] == name and job["status"] == "planned"
                        and job["window"] != "manual" and datetime.fromisoformat(job["due"]) > now):
                    del jobs[key]
            for key, job in desired.items():
                jobs.setdefault(key, job)
            checks[name] = {"at": now.isoformat(), "next": next_at.isoformat()}
        except Exception as exc:
            ok = False
            checks[name] = {"at": now.isoformat(), "next": (now + timedelta(minutes=15)).isoformat(),
                            "error": type(exc).__name__}
            print(now.isoformat(), name, "planning failed", type(exc).__name__)
        persist()

    for key, job in sorted(jobs.items(), key=lambda pair: pair[1]["due"]):
        started = clock()
        if job["status"] in ("completed", "missed", "failed") or datetime.fromisoformat(job["due"]) > started:
            continue
        if expired(job, started) or job["attempts"] >= 3:
            job["status"] = "missed"
            ok = False
            print(started.isoformat(), key, "missed")
            persist()
            continue
        job.update(status="running", started=started.isoformat(), attempts=job["attempts"] + 1)
        persist()
        try:
            job.update(run(key, job))
            if job.get("chart_error"):
                ok = False
            job.pop("error", None)
            job["status"] = "completed"
        except Exception as exc:
            ok = False
            job.update(status="failed" if job["attempts"] >= 3 else "retry", error=type(exc).__name__)
        job["seconds"] = round((clock() - started).total_seconds(), 2)
        print(started.isoformat(), key, job["status"], job.get("error", ""), job["seconds"])
        persist()
    return ok


def main(home: Path = HOME) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=LEAGUES)
    parser.add_argument("--request", help="stable UUID for a manual run")
    args = parser.parse_args()
    if bool(args.run) != bool(args.request):
        parser.error("Supply both --run and --request")
    with worker_lock(home):
        if (home / "deployment.json").exists() or (home / "hold").exists():
            raise RuntimeError("Worker paused for maintenance or deployment recovery")
        release = json.loads((home / "selected.json").read_text())
        if (home / "current").resolve(strict=True) != ROOT or ROOT.name != release["sha"]:
            raise PermissionError("Run from the selected release")
        mode = release["mode"]
        if mode not in ("shadow", "publish") or os.getenv("AWS_LAMBDA_FUNCTION_NAME") or (ROOT / ".env").exists():
            raise PermissionError("Invalid worker environment")
        path = home / (mode + ".json")
        state = json.loads(path.read_text()) if path.exists() else {}
        state["release"] = release
        state["checked"] = now_utc().isoformat()
        from dotenv import dotenv_values

        config_path = home / "worker.env"
        if config_path.stat().st_mode & 0o077 or config_path.stat().st_uid != os.getuid():
            raise PermissionError("worker.env must be private to the worker account")
        config = dotenv_values(config_path, interpolate=False)
        os.environ.update(SUPABASE_DB_URL=config["STUDIO_READ_URL"], CFBD_API_KEY=config["CFBD_API_KEY"],
                          ENVIRONMENT="STUDIO", SUPABASE_SCHEMA="sports_models", MPLBACKEND="Agg")
        publisher = config.get("STUDIO_PUBLISH_URL") if mode == "publish" else None
        if mode == "publish" and (not publisher or publisher == config["STUDIO_READ_URL"]):
            raise PermissionError("Missing publisher connection")
        if args.run:
            from uuid import UUID

            request = str(UUID(args.request))
            if not any(k.startswith(f"studio:{args.run}:") and k.endswith(":manual:" + request)
                       for k in state.get("jobs", {})):
                key, job = manual_job(args.run, now_utc(), request)
                state.setdefault("jobs", {})[key] = job
                save(path, state)

        def run(key: str, job: dict) -> dict:
            check_checkout(ROOT, release["sha"])
            job["sha"] = release["sha"]
            return execute(key, job, release, home, publisher)

        def persist() -> None:
            from scripts.studio_status import render
            save(path, state)
            render(home, state)

        for key, job in list(state.get("jobs", {}).items()):
            if datetime.fromisoformat(job["due"]) < now_utc() - timedelta(days=30):
                del state["jobs"][key]
                if mode == "shadow":
                    (home / "shadow" / (key + ".json")).unlink(missing_ok=True)
        if mode == "publish":
            # Shadow evidence is kept only through the review window after cutover.
            for evidence in (home / "shadow").glob("studio:*.json"):
                if evidence.stat().st_mtime < (now_utc() - timedelta(days=30)).timestamp():
                    evidence.unlink()
        delay = SHADOW_DELAY if mode == "shadow" else timedelta()
        persist()
        return 0 if tick(state, delay=delay, run=run, persist=persist) else 1


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
