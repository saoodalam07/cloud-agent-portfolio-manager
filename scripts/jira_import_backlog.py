"""Create the backlog in Jira from docs/jira_backlog.csv.

    JIRA_BASE_URL=... JIRA_EMAIL=... JIRA_API_TOKEN=... JIRA_PROJECT_KEY=SCRUM \
    python scripts/jira_import_backlog.py [--dry-run] [--skip-done]

Epics are created first; stories/tasks are linked to the epic above them
(parent field, works on team-managed and most company-managed projects).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import settings  # noqa: E402
from app.integrations.jira import _adf, jira  # noqa: E402

CSV = Path(__file__).resolve().parent.parent / "docs" / "jira_backlog.csv"


def main():
    dry = "--dry-run" in sys.argv
    skip_done = "--skip-done" in sys.argv
    if not jira.enabled and not dry:
        sys.exit("Set JIRA_BASE_URL, JIRA_EMAIL, JIRA_API_TOKEN (JIRA_PROJECT_KEY=SCRUM) or use --dry-run")
    epic_key = None
    for row in csv.DictReader(CSV.open()):
        if skip_done and row["Status"] == "Done" and row["Issue Type"] != "Epic":
            continue
        fields = {
            "project": {"key": settings.jira_project_key},
            "summary": row["Summary"],
            "issuetype": {"name": row["Issue Type"]},
            "description": _adf(f"{row['Description']}\n\nSprint: {row['Sprint']} · Points: {row['Story Points']} · Planned status: {row['Status']}"),
            "labels": [l for l in row["Labels"].split(";") if l] + ["cloud-harness"],
        }
        if row["Issue Type"] != "Epic" and epic_key:
            fields["parent"] = {"key": epic_key}
        if dry:
            print(f"[dry] {row['Issue Type']:5} {row['Summary']}" + (f"  (parent {epic_key})" if "parent" in fields else ""))
            if row["Issue Type"] == "Epic":
                epic_key = "EPIC-?"
            continue
        r = jira.client.post("/rest/api/3/issue", json={"fields": fields})
        if r.status_code >= 300 and "parent" in fields:      # project without parent support
            fields.pop("parent")
            r = jira.client.post("/rest/api/3/issue", json={"fields": fields})
        if r.status_code >= 300:
            print(f"FAILED {row['Summary']}: {r.status_code} {r.text[:200]}")
            continue
        key = r.json()["key"]
        if row["Issue Type"] == "Epic":
            epic_key = key
        print(f"created {key}  {row['Summary']}")


if __name__ == "__main__":
    main()
