"""Context management for long agent sessions.

Four layers, cheapest first:

1. Result shrinking   - any tool result above MAX_TOOL_RESULT_CHARS is clipped
                        (head + tail) and the full text is saved into the session
                        sandbox under .outputs/, with a pointer the agent can read.
2. Tool-result clearing - once the transcript crosses COMPACT_AT_RATIO of the
                        budget, old tool results (all but the most recent K) are
                        replaced by one-line stubs. Tool-use / tool-result pairs
                        stay intact so the API contract holds.
3. Summarise & drop    - if still over budget, older turns are summarised by the
                        LLM into a running "session summary" and removed; the cut
                        is made at a user message and orphaned tool_results are
                        converted to text, so the transcript stays valid.
4. Pinned notes        - the agent can call `save_note` to pin durable facts
                        (decisions, user prefs, file names). Notes + summary are
                        injected into the system prompt every step and survive
                        every compaction.

Programmatic Tool Calling is the fifth, structural layer: bulk data fetched by a
program never enters the context at all - only what the program prints does.
"""
from __future__ import annotations

import hashlib
import json
import time

from app.config import settings


def est_tokens(obj) -> int:
    s = obj if isinstance(obj, str) else json.dumps(obj, default=str)
    return max(1, len(s) // 4)


class ContextManager:
    def __init__(self, sandbox=None):
        self.messages: list[dict] = []
        self.notes: list[str] = []
        self.summary: str = ""
        self.sandbox = sandbox
        self.events: list[dict] = []   # compaction history (shown in UI)

    # ---------- layer 1 ----------
    def shrink(self, tool_name: str, text: str) -> str:
        limit = settings.max_tool_result_chars
        if len(text) <= limit:
            return text
        ref = ""
        if self.sandbox is not None:
            h = hashlib.md5(text.encode()).hexdigest()[:8]
            path = f".outputs/{tool_name}-{h}.txt"
            self.sandbox.write_file(path, text)
            ref = f" Full output saved to sandbox file `{path}` (use sandbox_read_file or a program to inspect)."
        half = limit // 2
        return (text[:half] + f"\n\n...[{len(text) - limit} chars omitted to save context.{ref}]...\n\n" + text[-half:])

    # ---------- accounting ----------
    def tokens(self) -> int:
        return est_tokens(self.messages) + est_tokens(self.summary) + est_tokens(self.notes)

    def stats(self) -> dict:
        t = self.tokens()
        return {"tokens_est": t, "budget": settings.context_budget_tokens,
                "used_pct": round(100 * t / settings.context_budget_tokens, 1),
                "messages": len(self.messages), "notes": len(self.notes),
                "has_summary": bool(self.summary), "compactions": self.events[-10:]}

    def system_suffix(self) -> str:
        parts = []
        if self.summary:
            parts.append("<session_summary>\n" + self.summary + "\n</session_summary>")
        if self.notes:
            parts.append("<pinned_notes>\n" + "\n".join(f"- {n}" for n in self.notes) + "\n</pinned_notes>")
        return "\n\n".join(parts)

    def add_note(self, note: str) -> dict:
        note = note.strip()[:500]
        if note and note not in self.notes:
            self.notes.append(note)
        self.notes = self.notes[-40:]
        return {"pinned": len(self.notes)}

    # ---------- layer 2 ----------
    def _clear_old_tool_results(self) -> int:
        idxs = []
        for i, m in enumerate(self.messages):
            if m["role"] == "user" and isinstance(m["content"], list):
                for j, b in enumerate(m["content"]):
                    if b.get("type") == "tool_result" and not b.get("_cleared"):
                        idxs.append((i, j))
        victims = idxs[: max(0, len(idxs) - settings.keep_recent_tool_results)]
        freed = 0
        for i, j in victims:
            b = self.messages[i]["content"][j]
            old = b.get("content")
            size = len(json.dumps(old, default=str))
            if size < 400:
                continue
            b["content"] = f"[cleared by context manager: {size} chars. Re-run the tool if needed.]"
            b["_cleared"] = True
            freed += size
        return freed

    # ---------- layer 3 ----------
    def _cut_index(self) -> int | None:
        keep = settings.keep_recent_messages
        for i in range(len(self.messages) - keep, 0, -1):
            if self.messages[i]["role"] == "user":
                return i
        return None

    @staticmethod
    def _render(msgs: list[dict]) -> str:
        lines = []
        for m in msgs:
            if isinstance(m["content"], str):
                lines.append(f"{m['role'].upper()}: {m['content']}")
                continue
            for b in m["content"]:
                t = b.get("type")
                if t == "text":
                    lines.append(f"{m['role'].upper()}: {b['text']}")
                elif t == "tool_use":
                    lines.append(f"TOOL CALL {b['name']}({json.dumps(b.get('input'))[:300]})")
                elif t == "tool_result":
                    lines.append(f"TOOL RESULT: {str(b.get('content'))[:600]}")
        return "\n".join(lines)[:60000]

    async def maybe_compact(self, llm, emit=None) -> dict | None:
        limit = settings.context_budget_tokens * settings.compact_at_ratio
        before = self.tokens()
        if before <= limit:
            return None
        freed = self._clear_old_tool_results()
        action = "cleared_tool_results"
        if self.tokens() > limit:
            cut = self._cut_index()
            if cut:
                old, self.messages = self.messages[:cut], self.messages[cut:]
                first = self.messages[0]
                if isinstance(first["content"], list):   # orphaned tool_results -> text
                    first["content"] = [
                        {"type": "text", "text": f"[earlier tool result] {str(b.get('content'))[:500]}"}
                        if b.get("type") == "tool_result" else b for b in first["content"]]
                new_summary = await llm.summarize(self.summary, self._render(old))
                self.summary = new_summary.strip()[:6000]
                action = "summarized_and_dropped"
        ev = {"ts": time.strftime("%H:%M:%S"), "action": action, "tokens_before": before,
              "tokens_after": self.tokens(), "freed_chars": freed}
        self.events.append(ev)
        if emit:
            await emit({"type": "context_compaction", **ev})
        return ev

    # ---------- persistence ----------
    def to_dict(self) -> dict:
        return {"messages": self.messages, "notes": self.notes, "summary": self.summary, "events": self.events}

    def load(self, d: dict):
        self.messages = d.get("messages", [])
        self.notes = d.get("notes", [])
        self.summary = d.get("summary", "")
        self.events = d.get("events", [])
