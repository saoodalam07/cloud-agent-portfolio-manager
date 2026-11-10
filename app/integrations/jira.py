"""Jira Cloud logging for team coordination.

If JIRA_* env vars are set, issues/comments go to Jira via REST v3. Otherwise
entries are appended to data/jira_outbox.jsonl so nothing is lost and the
dashboard can still show the log; `scripts/jira_sync_outbox.py` can push them later.
"""
from __future__ import annotations

import json
import time

import httpx

from app.config import settings

OUTBOX = settings.data_dir / "jira_outbox.jsonl"


def _adf(text: str) -> dict:
    """Plain text -> Atlassian Document Format (one paragraph per line block)."""
    paras = [p for p in text.split("\n\n") if p.strip()] or [" "]
    return {"type": "doc", "version": 1, "content": [
        {"type": "paragraph", "content": [{"type": "text", "text": p[:30000]}]} for p in paras]}


class JiraClient:
    def __init__(self):
        self.enabled = settings.jira_enabled
        self.client = httpx.Client(
            base_url=settings.jira_base_url.strip().rstrip("/"),
            auth=(settings.jira_email.strip(), settings.jira_api_token.strip()),
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            timeout=15) if self.enabled else None

    def _outbox(self, kind: str, payload: dict) -> dict:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, **payload}
        with OUTBOX.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return {"logged_locally": True, "outbox": str(OUTBOX.name), **payload}

    def create_issue(self, summary: str, description: str = "", issue_type: str = "Task",
                     labels: list[str] | None = None) -> dict:
        labels = labels or ["cloud-harness"]
        if not self.enabled:
            return self._outbox("issue", {"summary": summary, "description": description,
                                          "issue_type": issue_type, "labels": labels})
        body = {"fields": {"project": {"key": settings.jira_project_key.strip().upper()}, "summary": summary[:250],
                           "issuetype": {"name": issue_type}, "description": _adf(description),
                           "labels": [l.replace(" ", "-") for l in labels]}}
        r = self.client.post("/rest/api/3/issue", json=body)
        if r.status_code >= 300:
            hint = {401: " (check JIRA_EMAIL and JIRA_API_TOKEN: wrong value or extra spaces)",
                    403: " (this account cannot create issues in the project)",
                    404: f" (project key {settings.jira_project_key!r} not found on this site)"}.get(r.status_code, "")
            raise RuntimeError(f"Jira {r.status_code}{hint}: {r.text[:300]}")
        key = r.json()["key"]
        return {"key": key, "url": f"{settings.jira_base_url.rstrip('/')}/browse/{key}"}

    def add_comment(self, issue_key: str, text: str) -> dict:
        if not self.enabled:
            return self._outbox("comment", {"issue": issue_key, "text": text})
        r = self.client.post(f"/rest/api/3/issue/{issue_key}/comment", json={"body": _adf(text)})
        if r.status_code >= 300:
            raise RuntimeError(f"Jira {r.status_code}: {r.text[:300]}")
        return {"ok": True, "issue": issue_key}

    def recent_local(self, n: int = 30) -> list[dict]:
        if not OUTBOX.exists():
            return []
        return [json.loads(l) for l in OUTBOX.read_text().splitlines()[-n:]][::-1]


jira = JiraClient()
