"""Push entries logged locally (data/jira_outbox.jsonl, written while Jira was not
configured) into Jira, then archive the outbox.

    python scripts/jira_sync_outbox.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.integrations.jira import OUTBOX, jira  # noqa: E402


def main():
    if not jira.enabled:
        sys.exit("Jira is not configured (JIRA_BASE_URL / JIRA_EMAIL / JIRA_API_TOKEN).")
    if not OUTBOX.exists():
        print("outbox empty")
        return
    for line in OUTBOX.read_text().splitlines():
        e = json.loads(line)
        if e["kind"] == "issue":
            print(jira.create_issue(e["summary"], e.get("description", ""), e.get("issue_type", "Task"), e.get("labels")))
        elif e["kind"] == "comment" and not str(e.get("issue", "")).startswith("SCRUM-?"):
            print(jira.add_comment(e["issue"], e["text"]))
    OUTBOX.rename(OUTBOX.with_suffix(f".synced-{int(time.time())}.jsonl"))


if __name__ == "__main__":
    main()
