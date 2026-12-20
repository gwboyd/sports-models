"""Render a local, credential-free operations snapshot. No web server is needed."""

from datetime import datetime
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo


def local(iso: str) -> str:
    return datetime.fromisoformat(iso).astimezone(ZoneInfo("America/New_York")).strftime("%b %d · %H:%M %Z")


def row(job: dict) -> str:
    status = job["status"]
    note = job.get("error", "")
    if status == "completed":
        note = f'{job["picks"]} picks · {job["grades"]} graded · {job["seconds"]:.0f}s'
        if job.get("recovered"):
            note = "Publication confirmed from receipt"
        if "changed" in job:
            note += f' · {job["changed"]} changed'
            if job["only_local"] or job["only_saved"]:
                note += f' · {job["only_local"]} local only · {job["only_saved"]} saved only'

        if "chart_error" in job:
            status = "warning"
            note += " · Charts failed"
    return f"""<li><div><b>{escape(job['league'].upper())} · Week {job['week']}</b>
    <small>{local(job['due'])}</small></div>
    <div>{escape(job['window'].capitalize())}<small>{escape(note)}</small></div>
    <strong class="{escape(status)}">{escape(status.capitalize())}</strong></li>"""


def render(home: Path, state: dict) -> None:
    release = state["release"]
    jobs = sorted(state.get("jobs", {}).values(), key=lambda j: j["due"])
    planned = [j for j in jobs if j["status"] in ("planned", "running", "retry")]
    recent = [j for j in reversed(jobs) if j["status"] in ("completed", "missed", "failed")]
    cards = ""
    for league, version in release["versions"].items():
        name = league.split("_")[0]
        check = state.get("checks", {}).get(name)
        detail = "Awaiting schedule"
        if check:
            detail = ("Retry " if check.get("error") else "Next check ") + local(check["next"])
            if check.get("error"):
                detail = escape(check["error"]) + " · " + detail
        cards += f'<article><b>{escape(name.upper())} {escape(version)}</b><small>{detail}</small></article>'

    def section(title: str, rows: list[dict]) -> str:
        content = "".join(map(row, rows)) or "<li>No runs to show</li>"
        return f"<h2>{title}</h2><ul>{content}</ul>"

    mode = "Shadow · No publishing" if release["mode"] == "shadow" else "Publishing"
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Football training · Studio</title>
<style>
*{{box-sizing:border-box}}body{{background:#f5f7fa;color:#172435;margin:32px auto;max-width:820px;
padding:0 16px;font:15px/1.5 system-ui;font-variant-numeric:tabular-nums}}
header{{color:#0b5fcc;font-weight:650}}h1{{letter-spacing:-.04em;margin:8px 0 0}}
h2{{font-size:18px;margin:26px 0 8px}}small{{color:#58687b;display:block;font-size:13px}}
section{{display:flex;gap:12px;margin-top:24px}}article,ul{{background:white;border:1px solid #dce3eb;
border-radius:8px;flex:1;margin:0;padding:0}}article,li{{padding:14px 16px}}li{{display:grid;
grid-template-columns:1fr 1.5fr auto;gap:10px;align-items:center}}li+li{{border-top:1px solid #e9edf2}}
strong{{font-size:13px;color:#0b5fcc}}.completed{{color:#14734c}}
.retry,.warning,.missed,.failed{{color:#ab361b}}
@media(max-width:560px){{li{{grid-template-columns:1fr auto}}li div+div{{grid-row:2;grid-column:1/-1}}
article,li{{padding:12px}}}}
</style><header>BOYD’S PICKS &nbsp; / &nbsp; {mode}</header>
<h1>Football training</h1><small>Last check {local(state['checked'])} · {escape(release['sha'][:10])}</small>
<section>{cards}</section>{section('Upcoming and active', planned)}{section('Recent runs', recent[:20])}</html>"""
    tmp = home / "status.tmp"
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(home / "status.html")
