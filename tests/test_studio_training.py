"""Exercise local execution with synthetic schedules, data and isolated kernels."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import nbformat
import pytest

from scripts import studio_worker as worker, studio_status
from src.model_patterns.expected_points import runtime
from src.sports.football import schedule_coordinator as calendar, scheduled_updates, manual_updates
from src.utils.db import sports_models_db as db
from tests.test_expected_points_tracking import pick

NOW = datetime(2026, 9, 6, 8, 45, tzinfo=timezone.utc)
SHA = "a" * 40
NFL = calendar.ExpectedPointsLeague.NFL
RELEASE = {"sha": SHA, "mode": "shadow", "versions": {"nfl_expected_points": "2.3", "cfb_expected_points": "3.0"}}


def schedule(monkeypatch):
    game = calendar.ScheduledGame(NFL, 2026, 1, NOW.replace(hour=17, minute=0), False, "1")
    monkeypatch.setattr(calendar, "load_schedule", lambda league, **kw: [game] if league == NFL else [])
    monkeypatch.setattr(calendar, "get_expected_points_picks", lambda *a, **kw: [])
    monkeypatch.setattr(calendar, "get_ungraded_pick_keys", lambda *a, **kw: [])


def test_local_schedule_shadow_delay_recovery_and_no_duplicate(tmp_path, monkeypatch):
    schedule(monkeypatch)
    state = {}
    when = NOW + worker.SHADOW_DELAY
    calls = []

    def run(key, job):
        calls.append(key)
        if len(calls) == 1:
            raise ConnectionError("never expose this message")
        return {"picks": 1, "grades": 0}

    def tick():
        return worker.tick(state, delay=worker.SHADOW_DELAY, run=run,
                           persist=lambda: worker.save(tmp_path / "state", state), clock=lambda: when)

    assert tick()
    assert state["checks"]["nfl"]["next"] == "2026-09-06T16:10:00+00:00"
    daily, early = state["jobs"].values()
    assert daily["due"] == "2026-09-06T09:10:00+00:00"
    assert early["due"] == "2026-09-06T16:10:00+00:00"
    assert not calls
    when += timedelta(minutes=15)
    assert not tick()
    state = json.loads((tmp_path / "state").read_text())
    assert "never expose" not in str(state)
    assert tick() and tick()
    assert calls == ["studio:nfl:2026:1:2026-09-06:daily"] * 2
    when = NOW.replace(hour=17)
    assert not tick()
    assert state["jobs"][next(reversed(state["jobs"]))]["status"] == "missed"
    assert len(calls) == 2
    studio_status.render(tmp_path, dict(state, release=RELEASE, checked=when.isoformat()))
    html = (tmp_path / "status.html").read_text()
    assert "No publishing" in html and "Completed" in html and "Missed" in html


def test_publish_calendar_and_release_lock(tmp_path, monkeypatch):
    schedule(monkeypatch)
    _, plans = worker.refresh("nfl", NOW, timedelta())
    assert [item["due"] for item in plans.values()] == ["2026-09-06T09:00:00+00:00", "2026-09-06T16:00:00+00:00"]
    with worker.worker_lock(tmp_path), pytest.raises(BlockingIOError), worker.worker_lock(tmp_path):
        pytest.fail("concurrent release admitted")
    with worker.worker_lock(tmp_path):
        pass


def test_retired_aws_entry_points(monkeypatch):
    monkeypatch.setenv("AWS_TRAINING_STATE", "DISABLED")
    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "test")
    monkeypatch.setattr(manual_updates, "get_model_update_job", lambda key: None)
    assert calendar.handler({"job": calendar.COORDINATOR_JOB}, None)["status"] == "retired"
    event = {"job": calendar.TRAINING_JOB, "league": "nfl", "season": 2026,
             "week": 1, "run_key": "aws-scheduler:nfl:2026:1:daily"}
    assert scheduled_updates.run_scheduled_expected_points_update(event)["status"] == "skipped"
    with pytest.raises(PermissionError, match="retired"):
        manual_updates.submit_manual_update(NFL, "operator")


def test_shadow_diff_without_publication(tmp_path, monkeypatch):
    schedule(monkeypatch)
    (tmp_path / "shadow").mkdir()
    _, jobs = worker.refresh("nfl", NOW, worker.SHADOW_DELAY)
    key, job = next(iter(jobs.items()))
    update = dict(season=2026, week=1, year_week="2026_1", model_version="2.3", source_git_sha=SHA)
    result = {"database_updated": False, "batch": {"update": update, "picks": [dict(pick(), model_version="2.3")], "results": []}}
    monkeypatch.setattr(runtime, "execute_expected_points_notebook", lambda *a, **kw: result)
    monkeypatch.setattr(db, "get_expected_points_picks", lambda *a, **kw: [pick(spread_lock=0)])
    monkeypatch.setattr(db, "write_expected_points_run", lambda *a, **kw: pytest.fail("unexpected write"))
    summary = worker.execute(key, job, RELEASE, tmp_path, None)
    assert summary["changed"] == 1
    assert json.loads((tmp_path / "shadow" / (key + ".json")).read_text())["comparison"]["changed"] == {
        "1": ["spread_lock"]
    }
    monkeypatch.setattr(db, "studio_receipt", lambda *a: None)
    update["source_git_sha"] = "other"
    with pytest.raises(ValueError, match="identity"):
        worker.execute(key, job, dict(RELEASE, mode="publish"), tmp_path, "unused")


@pytest.mark.parametrize("name,logo_failure", [("nfl", False), ("cfb", False), ("nfl", True)])
def test_read_only_export_through_actual_notebook_cells(tmp_path, monkeypatch, name, logo_failure):
    """Execute the real parameter, tracking and export cells without network or operational data."""
    for key in ("AWS_LAMBDA_FUNCTION_NAME", "SUPABASE_DB_URL", "EXPECTED_POINTS_RUN_KEY"):
        monkeypatch.delenv(key, raising=False)
    kernels = tmp_path / "kernels" / "sports-models-studio"
    kernels.mkdir(parents=True)
    (kernels / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Sports models test", "language": "python",
    }))
    monkeypatch.setenv("JUPYTER_PATH", str(tmp_path))
    path = worker.ROOT / "src/sports/football" / name / "expected_points/notebook.ipynb"
    source = nbformat.read(path, 4)
    setup = """
import datetime, json, time
import pandas as pd
from types import SimpleNamespace
from src.model_patterns.expected_points.types import ExpectedPointsLeague, PlayThresholds
from src.model_patterns.expected_points.tracking import build_pick_records, build_result_records, build_update_record, grade_completed_picks
from src.sports.football.cfb.expected_points.betting_lines import MARKET_DIAGNOSTIC_COLUMNS
from src.utils.db import sports_models_db as db
get_expected_points_results = db.get_expected_points_results = db.get_expected_points_picks = lambda *a: []
start_time = time.time()
environment = "TEST"
current_year_week = "2026_1"
ep_run = SimpleNamespace(metrics={})
ep_config = SimpleNamespace(play_thresholds=PlayThresholds())
df = pd.DataFrame(columns=["game_id", "home_score", "away_score"])
original_picks = pd.DataFrame()
plays = pd.DataFrame([dict(ROW, home_conference=None, away_conference="SEC",
                           **{k: 1 for k in MARKET_DIAGNOSTIC_COLUMNS})])
""".replace("ROW", repr(pick()))
    params = next(c for c in source.cells if "parameters" in c.metadata.get("tags", []))
    tracking = [c for c in source.cells if "write_plan = resolve_expected_points" in c.source
                or "existing_results_for_run =" in c.source]
    if logo_failure:
        monkeypatch.setenv("MPLBACKEND", "Agg")
        tracking.append(nbformat.v4.new_code_cell("""
import urllib.request
def unavailable(*args, **kwargs):
    raise ConnectionError("synthetic logo outage")
urllib.request.urlopen = unavailable
rankings = [{"team": "A", "win_pct": .5}]
teams = pd.DataFrame([dict(team_abbr="A", team_color="red", team_color2="blue", team_logo_espn="fixture")])
"""))
        tracking.append(next(c for c in source.cells if "urllib.request.urlopen(logo_url" in c.source))
    nb = nbformat.v4.new_notebook(cells=[params, nbformat.v4.new_code_cell(setup), *tracking],
                                  metadata=source.metadata)
    synthetic = tmp_path / "fixture.ipynb"
    nbformat.write(nb, synthetic)
    result = runtime.execute_expected_points_notebook(
        synthetic, season=2026, week=1, client_name="studio", model_version="2.3",
        source_git_sha=SHA, export_batch=True,
    )
    assert result["database_updated"] is False
    batch = result["batch"]
    assert batch["picks"][0]["model_version"] == "2.3"
    assert batch["update"]["source_git_sha"] == SHA
    assert batch["update"]["picks_df"][0]["game_id"] == "1"
    if name == "cfb":
        assert batch["picks"][0]["away_conference"] == "SEC"
    if logo_failure:
        assert result["chart_error"] == "ConnectionError"
        monkeypatch.setattr(worker, "check_checkout", lambda *a: None)
        monkeypatch.setattr(worker, "now_utc", lambda: NOW)
        monkeypatch.setattr(worker, "publish_charts", lambda *a: pytest.fail("incomplete charts"))
        monkeypatch.setattr(runtime, "execute_expected_points_notebook", lambda *a, **kw: result)
        monkeypatch.setattr(db, "studio_receipt", lambda *a: None)
        published = []

        def publish(league, **kwargs):
            published.extend(kwargs["picks"])
            return NOW

        monkeypatch.setattr(db, "write_expected_points_run", publish)
        job = dict(league="nfl", season=2026, week=1, window="daily", due=NOW.isoformat())
        summary = worker.execute("studio:nfl:2026:1:daily", job, dict(RELEASE, mode="publish"), tmp_path, "test")
        assert published == batch["picks"]
        assert summary["published"] == NOW.isoformat()
        assert summary["chart_error"] == "ConnectionError"


def test_reject_unselected_writer_and_recover_receipt(monkeypatch):
    from tests.test_expected_points_db import FakeConnection, FakeCursor, update_record
    cursor = FakeCursor()
    update = dict(update_record(cursor), source_git_sha=SHA)
    publication = db.StudioPublication("studio:nfl:2026:1:daily", "test")
    @contextmanager
    def connection(**kwargs):
        yield FakeConnection(cursor)

    monkeypatch.setattr(db, "get_connection", connection)
    cursor.fetchone = lambda: {"owner": "aws", "studio_sha": SHA}
    with pytest.raises(PermissionError):
        db.write_expected_points_run(NFL, [], update, studio=publication)
    rows = iter([{"owner": "studio", "studio_sha": SHA}, {"write_time": NOW}])
    cursor.fetchone = lambda: next(rows)
    assert db.write_expected_points_run(NFL, [], update, studio=publication) == NOW
    assert all("insert into" not in sql for _, sql, _ in cursor.calls)


def test_recover_after_publication_does_not_retrain(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "studio_receipt", lambda *a: dict(
        picks_num=11, model_version="2.3", write_time=NOW, source_git_sha=SHA,
    ))
    monkeypatch.setattr(runtime, "execute_expected_points_notebook", lambda *a, **kw: pytest.fail("refit"))
    job = {"season": 2026, "week": 1, "league": "nfl", "window": "daily"}
    summary = worker.execute("studio:nfl:2026:1:daily", job, dict(RELEASE, mode="publish"), tmp_path, "fixture")
    assert summary["recovered"] and summary["picks"] == 11


def test_selected_worker_tick_persists_calendar_and_refuses_pending_release(tmp_path, monkeypatch):
    schedule(monkeypatch)
    root = tmp_path / SHA
    root.mkdir()
    (tmp_path / "current").symlink_to(root)
    worker.save(tmp_path / "selected.json", RELEASE)
    config = tmp_path / "worker.env"
    config.write_text("STUDIO_READ_URL=fixture\nCFBD_API_KEY=fixture\n")
    config.chmod(0o600)
    monkeypatch.setattr(worker, "ROOT", root)
    monkeypatch.setattr(worker, "now_utc", lambda: NOW)
    monkeypatch.setattr(sys, "argv", ["studio_worker"])
    for key in ("ENVIRONMENT", "CFBD_API_KEY", "MPLBACKEND", "SUPABASE_SCHEMA", "SUPABASE_DB_URL"):
        monkeypatch.delenv(key, raising=False)
    assert worker.main(tmp_path) == 0
    assert "Week 1" in (tmp_path / "status.html").read_text()
    assert len(json.loads((tmp_path / "shadow.json").read_text())["jobs"]) == 2
    (tmp_path / "deployment.json").touch()
    with pytest.raises(RuntimeError, match="paused"):
        worker.main(tmp_path)


AT_PUBLICATION = datetime(2026, 12, 20, 19, tzinfo=timezone.utc)
PAST = "2026-12-20-13:00"
FUTURE = "2026-12-22-19:00"


def publish_fixture(monkeypatch, saved, picks, league=NFL):
    from tests.test_expected_points_db import FakeConnection, FakeCursor, update_record

    cursor = FakeCursor()

    @contextmanager
    def connection(**kwargs):
        yield FakeConnection(cursor)

    def fetchone():
        sql = cursor.calls[-1][1]
        if "football_training_owner" in sql:
            return {"owner": "studio", "studio_sha": SHA}
        if "studio_publications" in sql:
            return None
        if "clock_timestamp" in sql:
            return {"now": AT_PUBLICATION}
        if "order by major_version" in sql:
            return {"version": "2.3"}
        return {"id": 42, "write_time": AT_PUBLICATION}

    def fetchall():
        sql = cursor.calls[-1][1]
        assert "for update" in sql.lower()
        return saved

    cursor.fetchone = fetchone
    cursor.fetchall = fetchall
    monkeypatch.setattr(db, "get_connection", connection)
    update = dict(update_record(cursor), source_git_sha=SHA, model_version="2.3", write_time=AT_PUBLICATION)
    publication = db.StudioPublication(f"studio:{league.value}:2026:1:daily", "fixture")
    db.write_expected_points_run(league, picks, update, studio=publication)
    return cursor.calls


@pytest.mark.parametrize("version", ["1.0", "2.3"])
@pytest.mark.parametrize("with_upcoming", [False, True])
def test_postponed_started_pick_is_not_rewritten(monkeypatch, version, with_upcoming):
    import pandas as pd
    from src.model_patterns.expected_points.tracking import prepare_tracking_run, build_pick_records
    from src.model_patterns.expected_points.types import ExpectedPointsTrackingConfig

    saved = dict(pick(date_time=PAST), week="1", model_version=version, write_time=NOW)
    feed = [pick(date_time=FUTURE, spread_play="B")]
    if with_upcoming:
        feed.append(pick("2", date_time=FUTURE))
    run = prepare_tracking_run(pd.DataFrame(feed), pd.DataFrame([saved]), "2026_1",
                               ExpectedPointsTrackingConfig(), now=AT_PUBLICATION, model_version="2.3")
    batch = build_pick_records(run.picks, AT_PUBLICATION)
    assert run.locked_game_ids == ["1"]
    assert batch[0]["date_time"] == PAST and batch[0]["model_version"] == version
    calls = publish_fixture(monkeypatch, [saved], batch)
    writes = [row["game_id"] for op, sql, rows in calls if op == "executemany" for row in rows]
    assert writes == (["2"] if with_upcoming else [])
    assert any("insert into sports_models.studio_publications" in sql for _, sql, _ in calls)
    assert any("set first_pick_at" in sql for _, sql, _ in calls) == with_upcoming


@pytest.mark.parametrize("saved_time,changes", [
    (None, {}), (None, {"date_time": "2026-12-20-14:00"}), (PAST, {"spread_lock": 0}),
    (PAST, {"total_line": 43.5}), (PAST, {"model_version": "1.0"}),
    (PAST, {"date_time": FUTURE}), (FUTURE, {}), (PAST, {"home_conference": "SEC"}),
])
def test_studio_rejects_new_or_changed_pick_if_either_kickoff_has_passed(monkeypatch, saved_time, changes):
    row = dict(pick(date_time=PAST), week="1", model_version="2.3", home_conference=None, away_conference="ACC")
    saved = [dict(row, date_time=saved_time)] if saved_time else []
    with pytest.raises(ValueError, match="started before publication"):
        publish_fixture(monkeypatch, saved, [dict(row, **changes)], calendar.ExpectedPointsLeague.CFB)


def test_studio_rejects_an_old_recipe_on_a_future_pick(monkeypatch):
    row = dict(pick(date_time=FUTURE), week="1", model_version="1.0")
    with pytest.raises(ValueError, match="model version"):
        publish_fixture(monkeypatch, [], [row])


@pytest.mark.parametrize("export,source", [(True, "train()"), (False, "# Optional Studio chart\nplot()")])
def test_chart_exception_policy_does_not_hide_other_failures(monkeypatch, tmp_path, export, source):
    def fail(*args, parameters, **kwargs):
        payload = dict(write_time=NOW.isoformat(), week=1, season=2026, client_name="fixture",
                       picks_num=1, database_updated=False, batch={"picks": [pick()]})
        Path(parameters["result_path"]).write_text(json.dumps(payload))
        raise runtime.PapermillExecutionError(1, 1, source, "ConnectionError", "fixture", [])

    monkeypatch.setattr(runtime.pm, "execute_notebook", fail)
    with pytest.raises(runtime.PapermillExecutionError):
        runtime.execute_expected_points_notebook(tmp_path / "fixture.ipynb", season=2026, week=1,
                                                 client_name="fixture", export_batch=export)
