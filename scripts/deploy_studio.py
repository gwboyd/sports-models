"""Stage an isolated Studio release and atomically select it under the worker lock."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from scripts import deploy_models as releases
from scripts.studio_worker import HOME, check_checkout, save, worker_lock
from src.utils.db.sports_models_db import select_studio_release, training_owner


def stage(path: Path, sha: str) -> None:
    if not path.exists():
        subprocess.run(["git", "worktree", "add", "--detach", str(path), sha],
                       cwd=releases.ROOT, check=True)
    check_checkout(path, sha)
    venv = path / ".venv"
    python = str(venv / "bin" / "python")
    if not venv.exists():
        subprocess.run(["uv", "venv", "--python", sys.executable, str(venv)], cwd=path, check=True)
    subprocess.run(["uv", "pip", "install", "--python", python, "-r", "requirements.txt"], cwd=path, check=True)
    subprocess.run(["uv", "pip", "check", "--python", python], cwd=path, check=True)
    subprocess.run([python, "-m", "ipykernel", "install", "--prefix", str(venv),
                    "--name", "sports-models-studio"], cwd=path, check=True)
    subprocess.run([python, "-c", (
        "import lightgbm, papermill, polars, sklearn, xgboost; "
        "from src.sports.football import schedule_coordinator, grade_saved_picks; "
        "from scripts import studio_worker, studio_status"
    )], cwd=path, check=True)
    check_checkout(path, sha)


def check_owner(shadow: bool) -> None:
    owner = training_owner()
    if shadow and owner != "aws":
        raise PermissionError("Cannot select shadow mode after Studio takes ownership")
    if not shadow and owner != "studio":
        raise PermissionError("Retire AWS training before deploying a publishing worker")


def deploy(home: Path, *, shadow: bool) -> None:
    os.umask(0o077)
    releases._ensure_clean_tree()
    sha = releases._git("rev-parse", "HEAD")
    registry = {spec.key: releases.get_latest_model_release(spec.key) for spec in releases.MODEL_SPECS}
    choices = releases.build_deployment_choices(registry)
    serialized = [releases._serialize_choice(choice) for choice in choices]
    mode = "shadow" if shadow else "publish"
    if shadow and any(item["action"] != "keep" for item in serialized):
        raise RuntimeError("Shadow the currently registered recipes before promoting changes")
    check_owner(shadow)
    releases.review_source_changes(choices, registry, input_fn=input)
    versions = {item["model_key"]: item["proposed_version"] for item in serialized}
    print(f"Studio {mode} · {sha} · {versions}")
    if input(f"Select Studio {mode} release? [y/N] ").strip().lower() not in {"yes", "y"}:
        return
    home.mkdir(parents=True, exist_ok=True)
    (home / "shadow").mkdir(exist_ok=True)
    path = home / "releases" / sha
    if releases.RECOVERY_PATH.exists():
        raise RuntimeError("Resolve the pending SAM release before deploying to Studio")
    releases.RECOVERY_PATH = home / "deployment.json"
    with worker_lock(home):
        if releases.RECOVERY_PATH.exists():
            saved_sha, _, saved = releases._load_recovery_plan()
            if shadow or saved_sha != sha or {i["model_key"]: i["proposed_version"] for i in saved} != versions:
                raise RuntimeError("Recover the pending publishing deployment from its original clean commit")
            serialized = saved
        if (home / "current").resolve() != path:
            stage(path, sha)
        check_checkout(path, sha)
        releases._ensure_deployment_source(sha)
        releases._verify_deployment_registry(sha, serialized)
        if not shadow:
            if not releases.RECOVERY_PATH.exists():
                releases._write_recovery_plan(choices, sha)
            deployed_at = releases._record_verified_deployment()
            releases.register_releases(sha, deployed_at, serialized)
            releases.verify_registered_releases(sha, serialized)
            select_studio_release(sha)
        else:
            releases.verify_registered_releases(sha, serialized)
            # Ownership may have changed while staging the environment.
            check_owner(shadow)
        link = home / "next"
        link.unlink(missing_ok=True)
        link.symlink_to(path, target_is_directory=True)
        link.replace(home / "current")
        save(home / "selected.json", {"sha": sha, "mode": mode, "versions": versions})
        if not shadow:
            releases.RECOVERY_PATH.unlink()
    print(f"Selected {mode} release at {path}. Verify the next tick in status.html.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shadow", action="store_true")
    deploy(HOME, shadow=parser.parse_args().shadow)
