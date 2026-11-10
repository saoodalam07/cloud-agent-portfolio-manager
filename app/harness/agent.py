"""The agent loop + session store."""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Awaitable, Callable

from app.config import settings
from app.harness.context import ContextManager
from app.harness.llm import get_llm
from app.harness.tools import Registry, ToolCtx, build_registry, to_text
from app.integrations.jira import jira
from app.sandbox.sandbox import get_sandbox

log = logging.getLogger("harness.agent")
Emit = Callable[[dict], Awaitable[None]]

SYSTEM_PROMPT = """You are the Cloud Agent Portfolio Manager - an AI analyst working inside a cloud harness for a product team.

How you work
- Market data comes from Nasdaq (via the MCP market server when connected). Every payload has a `source` field: if it says "synthetic", say clearly that the numbers are demo data.
- For anything that loops over several tickers, joins series or computes statistics, use `run_program` (programmatic tool calling): write Python that calls `tools.<name>(...)`, and print only a compact result. Do not pull long histories into the chat.
- Use the sandbox like an engineer: write files, run them, read errors, fix and re-run until they pass. Keep scripts in the workspace so teammates can reuse them.
- Turn analysis into the dashboard: `publish_chart` for visuals (trends, allocation, risk) and `publish_insight` for decision memos (decision + evidence + confidence).
- Think like a product manager as well as an engineer: state the user problem, the decision being supported, trade-offs and what to ship next.
- Pin durable facts with `save_note` (decisions, constraints, file names). Your context is actively managed; older tool results may be cleared or summarised.
- Log meaningful work to Jira with `jira_log` when asked or when finishing a substantial task.
- Signals are rule-based and educational, never personalised investment advice. Never claim to execute trades.
Be concise. Lead with the answer, then the evidence."""


class Session:
    def __init__(self, sid: str | None = None, title: str = "New session"):
        self.id = sid or uuid.uuid4().hex[:12]
        self.title = title
        self.created = time.strftime("%Y-%m-%d %H:%M:%S")
        self.sandbox = get_sandbox(self.id)
        self.ctx = ContextManager(self.sandbox)
        self.registry: Registry = build_registry()
        self.dashboard: dict = {"charts": [], "insights": []}
        self.usage = {"input": 0, "output": 0, "cache_read": 0, "steps": 0}
        self.lock = asyncio.Lock()

    @property
    def path(self):
        return settings.data_dir / "sessions" / f"{self.id}.json"

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"id": self.id, "title": self.title, "created": self.created,
                                         "ctx": self.ctx.to_dict(), "dashboard": self.dashboard,
                                         "usage": self.usage}, default=str))

    @classmethod
    def load(cls, sid: str) -> "Session":
        d = json.loads((settings.data_dir / "sessions" / f"{sid}.json").read_text())
        s = cls(d["id"], d.get("title", "Session"))
        s.created = d.get("created", s.created)
        s.ctx.load(d.get("ctx", {}))
        s.dashboard = d.get("dashboard", s.dashboard)
        s.usage = d.get("usage", s.usage)
        return s

    def summary(self) -> dict:
        return {"id": self.id, "title": self.title, "created": self.created,
                "context": self.ctx.stats(), "usage": self.usage, "sandbox": self.sandbox.backend}


class SessionStore:
    def __init__(self):
        self.sessions: dict[str, Session] = {}

    def get(self, sid: str | None) -> Session:
        if sid and sid in self.sessions:
            return self.sessions[sid]
        if sid and (settings.data_dir / "sessions" / f"{sid}.json").exists():
            s = Session.load(sid)
        else:
            s = Session(sid)
        self.sessions[s.id] = s
        return s

    def list(self) -> list[dict]:
        d = settings.data_dir / "sessions"
        out = []
        for p in sorted(d.glob("*.json"), key=lambda p: -p.stat().st_mtime)[:50] if d.exists() else []:
            try:
                j = json.loads(p.read_text())
                out.append({"id": j["id"], "title": j.get("title"), "created": j.get("created")})
            except Exception:  # noqa: BLE001
                pass
        return out


store = SessionStore()
_llm = None


def llm():
    global _llm
    if _llm is None:
        _llm = get_llm()
    return _llm


async def run_turn(session: Session, user_text: str, emit: Emit) -> str:
    async with session.lock:
        model = llm()
        if session.title == "New session":
            session.title = user_text[:60]
        session.ctx.messages.append({"role": "user", "content": user_text})
        tctx = ToolCtx(session=session, emit=emit)
        final_text, t0, tool_count = "", time.time(), 0
        await emit({"type": "run_start", "model": getattr(model, "model", model.name),
                    "tools": len(session.registry.tools)})

        for step in range(settings.max_agent_steps):
            await session.ctx.maybe_compact(model, emit)
            system = SYSTEM_PROMPT + "\n\n" + session.ctx.system_suffix()
            try:
                resp = await model.create(system, session.ctx.messages, session.registry.schemas())
            except Exception as e:  # noqa: BLE001
                await emit({"type": "error", "message": f"LLM error: {e}"})
                session.ctx.messages.append({"role": "assistant", "content": [{"type": "text", "text": f"(LLM error: {e})"}]})
                break
            session.usage["steps"] += 1
            for k, v in (resp.get("usage") or {}).items():
                session.usage[k] = session.usage.get(k, 0) + (v or 0)
            session.ctx.messages.append({"role": "assistant", "content": resp["content"]})

            uses = []
            for b in resp["content"]:
                if b["type"] == "text" and b["text"].strip():
                    final_text = b["text"]
                    await emit({"type": "text", "text": b["text"]})
                elif b["type"] == "tool_use":
                    uses.append(b)
            if not uses:
                break

            results = []
            for u in uses:
                tool_count += 1
                await emit({"type": "tool_call", "id": u["id"], "name": u["name"], "input": u["input"]})
                t1 = time.time()
                try:
                    out = await session.registry.call(u["name"], u["input"], tctx)
                    text, is_err = to_text(out), False
                except Exception as e:  # noqa: BLE001
                    text, is_err = f"{type(e).__name__}: {e}", True
                shrunk = session.ctx.shrink(u["name"], text)
                await emit({"type": "tool_result", "id": u["id"], "name": u["name"], "is_error": is_err,
                            "ms": int((time.time() - t1) * 1000), "preview": shrunk[:1500]})
                results.append({"type": "tool_result", "tool_use_id": u["id"], "content": shrunk,
                                **({"is_error": True} if is_err else {})})
            session.ctx.messages.append({"role": "user", "content": results})
            await emit({"type": "context", **session.ctx.stats()})
        else:
            await emit({"type": "error", "message": "step limit reached"})

        session.save()
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "session": session.id, "prompt": user_text[:300],
               "tool_calls": tool_count, "seconds": round(time.time() - t0, 1), "context": session.ctx.stats()["tokens_est"]}
        with (settings.data_dir / "runs.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if settings.jira_log_runs:
            try:
                jira.create_issue(f"[agent run] {user_text[:80]}", f"{final_text[:3000]}\n\n{json.dumps(rec)}",
                                  "Task", ["cloud-harness", "agent-run"])
            except Exception as e:  # noqa: BLE001
                log.warning("jira run log failed: %s", e)
        await emit({"type": "run_end", "seconds": rec["seconds"], "tool_calls": tool_count,
                    "context": session.ctx.stats(), "usage": session.usage})
        return final_text
