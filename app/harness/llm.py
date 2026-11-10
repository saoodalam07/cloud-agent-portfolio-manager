"""LLM adapters.

* ClaudeLLM  - Anthropic Messages API with tool use and prompt caching.
* OfflineLLM - deterministic scripted planner used when no API key is set, so the
               harness, sandbox, PTC, MCP, dashboard and Jira flow can be demoed
               and tested end-to-end without spending tokens.
"""
from __future__ import annotations

import json
import textwrap
import uuid

from app.config import settings


def _clean(messages: list[dict]) -> list[dict]:
    """Drop harness-private keys (e.g. `_cleared`) before sending to the API."""
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, list):
            c = [{k: v for k, v in b.items() if not k.startswith("_")} for b in c]
        out.append({"role": m["role"], "content": c})
    return out


class ClaudeLLM:
    name = "claude"

    def __init__(self):
        from anthropic import AsyncAnthropic
        self.client = AsyncAnthropic(api_key=settings.anthropic_api_key)
        self.model = settings.model

    async def create(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        resp = await self.client.messages.create(
            model=self.model, max_tokens=settings.max_output_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=_clean(messages), tools=tools)
        content = []
        for b in resp.content:
            if b.type == "text":
                content.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                content.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
        u = resp.usage
        return {"content": content, "stop_reason": resp.stop_reason,
                "usage": {"input": u.input_tokens, "output": u.output_tokens,
                          "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0}}

    async def summarize(self, previous: str, transcript: str) -> str:
        prompt = ("Update the running summary of an agent session. Keep: user goals, decisions made and why, "
                  "key numbers, files created in the sandbox, open questions, Jira keys. Drop chatter. "
                  "Max 300 words, bullet points.\n\n<previous_summary>\n" + (previous or "(none)") +
                  "\n</previous_summary>\n\n<new_transcript>\n" + transcript + "\n</new_transcript>")
        resp = await self.client.messages.create(model=self.model, max_tokens=800,
                                                 messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in resp.content if b.type == "text")


class OfflineLLM:
    """Scripted demo agent. Picks a plan from the user's words and walks it step by step."""
    name = "offline-demo"

    def _tid(self):
        return "toolu_" + uuid.uuid4().hex[:20]

    def _state(self, messages):
        # last plain user text + number of tool rounds since then
        rounds, text = 0, ""
        for m in reversed(messages):
            if m["role"] == "user":
                if isinstance(m["content"], str):
                    text = m["content"]; break
                if any(b.get("type") == "text" for b in m["content"]) and not any(
                        b.get("type") == "tool_result" for b in m["content"]):
                    text = " ".join(b["text"] for b in m["content"] if b.get("type") == "text"); break
                rounds += 1
        return text.lower(), rounds

    def _last_result(self, messages):
        m = messages[-1]
        if m["role"] == "user" and isinstance(m["content"], list):
            for b in m["content"]:
                if b.get("type") == "tool_result":
                    return str(b.get("content"))
        return ""

    def _say(self, text):
        return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "usage": {}}

    def _call(self, name, args, text=None):
        c = [{"type": "text", "text": text}] if text else []
        c.append({"type": "tool_use", "id": self._tid(), "name": name, "input": args})
        return {"content": c, "stop_reason": "tool_use", "usage": {}}

    async def create(self, system, messages, tools):
        names = {t["name"] for t in tools}
        q = "mcp__market__get_quote" if "mcp__market__get_quote" in names else "get_quote"
        hist = "mcp__market__get_history" if "mcp__market__get_history" in names else "get_history"
        text, n = self._state(messages)

        if any(k in text for k in ("code", "sandbox", "debug", "script")):
            buggy = "import statistics\nprices = [101, 103, 99, 107, 110]\nprint('mean', statistics.mean(price))\n"
            fixed = buggy.replace("mean(price)", "mean(prices)") + "print('stdev', round(statistics.stdev(prices), 3))\n"
            plan = [
                lambda: self._call("sandbox_write_file", {"path": "stats_demo.py", "content": buggy},
                                   "(offline demo) Writing a script into the sandbox."),
                lambda: self._call("sandbox_run", {"command": "python3 stats_demo.py"}),
                lambda: self._call("sandbox_write_file", {"path": "stats_demo.py", "content": fixed},
                                   "The run failed with a NameError (`price` vs `prices`). Fixing it."),
                lambda: self._call("sandbox_run", {"command": "python3 stats_demo.py"}),
                lambda: self._say("Debug loop complete: wrote the script, ran it, read the traceback, "
                                  "fixed the bug and re-ran successfully.\n\n" + self._last_result(messages)[:400]),
            ]
            return plan[min(n, len(plan) - 1)]()

        from app.market.analytics import analyze_portfolio
        from app.market.provider import get_provider
        from app.portfolio import store

        def charts():
            a = analyze_portfolio(store.load()["holdings"], get_provider(), 365)
            return a
        if n == 0:
            return self._call("analyze_portfolio", {"days": 365},
                              "(offline demo - set ANTHROPIC_API_KEY for the real agent) Analysing the portfolio.")
        if n == 1:
            code = textwrap.dedent(f"""
                pf = tools.get_portfolio()
                rows = []
                for h in pf['holdings']:
                    data = tools.{hist}(symbol=h['symbol'], days=90)
                    closes = [r['close'] for r in data['rows']]
                    r1m = closes[-1] / closes[-22] - 1
                    rows.append((h['symbol'], r1m, len(closes), data.get('source')))
                rows.sort(key=lambda r: -r[1])
                print('1-month momentum (computed inside the sandbox):')
                for s, r, n, src in rows:
                    print(f'  {{s:6}} {{r:+.2%}}  ({{n}} daily bars, {{src}})')
            """).strip()
            return self._call("run_program", {"code": code},
                              "Using programmatic tool calling to pull full histories without flooding the context.")
        if n == 2:
            a = charts()
            return self._call("publish_chart", {
                "title": "Allocation by market value", "chart_type": "doughnut",
                "labels": [h["symbol"] for h in a["holdings"]],
                "datasets": [{"label": "Weight %", "data": [round((h["weight"] or 0) * 100, 1) for h in a["holdings"]]}],
                "note": "Concentration check"})
        if n == 3:
            a = charts()
            return self._call("publish_chart", {
                "title": "Trend score per holding (-3..+3)", "chart_type": "bar",
                "labels": [h["symbol"] for h in a["holdings"]],
                "datasets": [{"label": "Trend score", "data": [h["signal"]["score"] for h in a["holdings"]]}],
                "note": "From SMA20/50, RSI14 and drawdown rules"})
        if n == 4:
            a = charts()
            best = max(a["holdings"], key=lambda h: h["signal"]["score"])
            worst = min(a["holdings"], key=lambda h: h["signal"]["score"])
            return self._call("publish_insight", {
                "title": "Weekly portfolio review",
                "body": " ".join(a["insights"]) or "No notable signals.",
                "decision": f"Hold core; strongest trend {best['symbol']}, review {worst['symbol']}.",
                "confidence": "medium"})
        if n == 5:
            return self._call("jira_log", {"summary": "Agent run: weekly portfolio review",
                                           "description": "Analysed portfolio, ran PTC momentum scan, published 2 charts + 1 insight.",
                                           "issue_type": "Task"})
        last = messages[-1]["content"] if messages and isinstance(messages[-1]["content"], list) else []
        jira_err = next((str(b.get("content")) for b in last
                         if b.get("type") == "tool_result" and b.get("is_error")), None)
        jira_line = (f"Logging to Jira FAILED: {jira_err[:300]}" if jira_err
                     else "and logged the run to Jira.")
        return self._say("Done. I analysed the portfolio, scanned momentum with a sandboxed program "
                         "(PTC), published two charts and a decision memo to the dashboard, " + jira_line)

    async def summarize(self, previous, transcript):
        return (previous + "\n" if previous else "") + "- Earlier turns (auto-summary): " + transcript[-1200:].replace("\n", " | ")


def get_llm():
    return OfflineLLM() if settings.offline_llm else ClaudeLLM()
