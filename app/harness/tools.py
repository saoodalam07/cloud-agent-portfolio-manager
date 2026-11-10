"""Tool registry: native tools + MCP tools, with a flag for which ones may be
called from inside a program (Programmatic Tool Calling)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from app.harness.mcp_client import mcp_manager
from app.integrations.jira import jira
from app.market.analytics import analyze_portfolio, symbol_metrics
from app.market.provider import get_provider
from app.portfolio import store


@dataclass
class ToolCtx:
    session: Any                    # app.harness.agent.Session
    emit: Callable[[dict], Awaitable[None]]


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    handler: Callable[[dict, ToolCtx], Awaitable[Any]]
    ptc_allowed: bool = False
    category: str = "general"

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


def obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or []}


S = {"type": "string"}
I = {"type": "integer"}


class Registry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def add(self, t: Tool):
        self.tools[t.name] = t

    def schemas(self) -> list[dict]:
        out = [t.schema() for t in self.tools.values()]
        if out:
            out[-1] = {**out[-1], "cache_control": {"type": "ephemeral"}}  # prompt-cache the tool block
        return out

    def ptc_names(self) -> set[str]:
        return {n for n, t in self.tools.items() if t.ptc_allowed}

    async def call(self, name: str, args: dict, ctx: ToolCtx):
        if name not in self.tools:
            raise KeyError(f"unknown tool {name}")
        return await self.tools[name].handler(args or {}, ctx)


# ---------------------------------------------------------------- handlers
def _hist_payload(sym: str, days: int, limit: int | None):
    df = get_provider().history(sym, days)
    rows = [{"date": d.strftime("%Y-%m-%d"), "close": round(float(r.close), 2), "volume": r.volume}
            for d, r in df.iterrows()]
    return {"symbol": sym.upper(), "source": df.attrs.get("source"), "rows_total": len(rows),
            "rows": rows[-limit:] if limit else rows}


async def h_quote(a, ctx):
    return get_provider().quote(a["symbol"]).to_dict()


async def h_history(a, ctx):
    return _hist_payload(a["symbol"], int(a.get("days", 180)), int(a.get("limit", 30)) or None)


async def h_analyze_symbol(a, ctx):
    p = get_provider()
    d = int(a.get("days", 365))
    df = p.history(a["symbol"], d)
    return {"symbol": a["symbol"].upper(), "source": df.attrs.get("source"), **symbol_metrics(df, p.history("QQQ", d))}


async def h_get_portfolio(a, ctx):
    return store.load()


async def h_analyze_portfolio(a, ctx):
    res = analyze_portfolio(store.load()["holdings"], get_provider(), int(a.get("days", 365)))
    ctx.session.dashboard["last_analysis_at"] = res["as_of"]
    if not a.get("include_series"):
        res["portfolio"].pop("equity_curve", None)
    return res


async def h_publish_chart(a, ctx):
    chart = {"id": f"c{int(time.time()*1000)}", "title": a["title"], "chart_type": a.get("chart_type", "line"),
             "labels": a["labels"], "datasets": a["datasets"], "note": a.get("note", ""),
             "created": time.strftime("%H:%M:%S")}
    ctx.session.dashboard.setdefault("charts", []).insert(0, chart)
    ctx.session.dashboard["charts"] = ctx.session.dashboard["charts"][:12]
    await ctx.emit({"type": "chart", "chart": chart})
    return {"published": chart["id"]}


async def h_publish_insight(a, ctx):
    ins = {"title": a["title"], "body": a["body"], "decision": a.get("decision", ""),
           "confidence": a.get("confidence", "medium"), "created": time.strftime("%H:%M:%S")}
    ctx.session.dashboard.setdefault("insights", []).insert(0, ins)
    await ctx.emit({"type": "insight", "insight": ins})
    return {"published": True}


async def h_write(a, ctx):
    return ctx.session.sandbox.write_file(a["path"], a["content"])


async def h_read(a, ctx):
    return ctx.session.sandbox.read_file(a["path"])


async def h_list(a, ctx):
    return ctx.session.sandbox.list_files()


async def h_run(a, ctx):
    await ctx.emit({"type": "sandbox_exec", "command": a["command"]})
    res = await ctx.session.sandbox.run(a["command"], int(a.get("timeout", 0)) or None)
    await ctx.emit({"type": "sandbox_result", "exit_code": res["exit_code"], "duration_s": res["duration_s"]})
    return res


async def h_program(a, ctx):
    reg: Registry = ctx.session.registry

    async def handler(name, args):
        if name in {"get_history", "mcp__market__get_history"} and "limit" not in args:
            args = {**args, "limit": 0}   # programs get full series by default
        return await reg.call(name, args, ctx)

    await ctx.emit({"type": "ptc_start", "code": a["code"][:4000]})
    res = await ctx.session.sandbox.run_program(a["code"], handler, reg.ptc_names(),
                                                int(a.get("timeout", 0)) or None, on_event=ctx.emit)
    res["note"] = (f"{len(res['tool_calls'])} tool call(s) ran inside the program; their raw results "
                   f"were NOT added to your context - only printed output is shown.")
    await ctx.emit({"type": "ptc_end", "status": res["status"], "tool_calls": len(res["tool_calls"])})
    return res


async def h_note(a, ctx):
    return ctx.session.ctx.add_note(a["note"])


async def h_jira(a, ctx):
    if a.get("issue_key"):
        return jira.add_comment(a["issue_key"], a.get("description") or a["summary"])
    return jira.create_issue(a["summary"], a.get("description", ""), a.get("issue_type", "Task"),
                             a.get("labels") or ["cloud-harness", "agent"])


def build_registry() -> Registry:
    r = Registry()
    mcp_market = any(t["server"] == "market" for t in mcp_manager.tools)

    # Market data: served by the MCP server when connected, otherwise native.
    if not mcp_market:
        r.add(Tool("get_quote", "Latest Nasdaq quote for a ticker.", obj({"symbol": S}, ["symbol"]), h_quote, True, "market"))
        r.add(Tool("get_history", "Daily price history. Returns last `limit` rows (default 30). Inside run_program you get the full series.",
                   obj({"symbol": S, "days": I, "limit": I}, ["symbol"]), h_history, True, "market"))
        r.add(Tool("analyze_symbol", "Trend analytics + rule-based signal for one ticker.",
                   obj({"symbol": S, "days": I}, ["symbol"]), h_analyze_symbol, True, "market"))

    r.add(Tool("get_portfolio", "Current holdings (symbol, shares, cost_basis).", obj({}), h_get_portfolio, True, "portfolio"))
    r.add(Tool("analyze_portfolio", "Full portfolio analytics: value, P&L, weights, Sharpe, drawdown, benchmark comparison, correlation, per-holding trend signals and insights.",
               obj({"days": I, "include_series": {"type": "boolean"}}), h_analyze_portfolio, True, "portfolio"))
    r.add(Tool("publish_chart", "Push a chart to the team dashboard (Agent Insights panel). chart_type: line|bar|doughnut|radar. datasets: [{label, data:[numbers]}].",
               obj({"title": S, "chart_type": S, "labels": {"type": "array", "items": S},
                    "datasets": {"type": "array", "items": {"type": "object"}}, "note": S},
                   ["title", "labels", "datasets"]), h_publish_chart, False, "dashboard"))
    r.add(Tool("publish_insight", "Publish a written market insight / decision memo card to the dashboard. Include the decision and the evidence.",
               obj({"title": S, "body": S, "decision": S, "confidence": {"type": "string", "enum": ["low", "medium", "high"]}},
                   ["title", "body"]), h_publish_insight, False, "dashboard"))
    r.add(Tool("sandbox_write_file", "Create/overwrite a file in your sandbox workspace.",
               obj({"path": S, "content": S}, ["path", "content"]), h_write, False, "sandbox"))
    r.add(Tool("sandbox_read_file", "Read a file from the sandbox workspace.", obj({"path": S}, ["path"]), h_read, False, "sandbox"))
    r.add(Tool("sandbox_list_files", "List files in the sandbox workspace.", obj({}), h_list, False, "sandbox"))
    r.add(Tool("sandbox_run", "Run a shell command in the sandbox (python, pip, pytest, ls...). Returns exit_code, stdout, stderr. Use it to execute and debug code you wrote.",
               obj({"command": S, "timeout": I}, ["command"]), h_run, False, "sandbox"))
    r.add(Tool("run_program", (
        "Programmatic Tool Calling. Run a Python program in the sandbox that calls tools directly: "
        "`tools.<tool_name>(**args)` returns parsed JSON (e.g. tools.get_quote(symbol='AAPL'), "
        "tools.mcp__market__get_history(symbol='NVDA', days=365)). pandas/numpy are available. "
        "Use it for loops over many tickers, joins and calculations: only what you print() comes back, "
        "so print a compact summary. Callable tools: whatever is marked PTC-allowed (market, portfolio, MCP)."),
        obj({"code": S, "timeout": I}, ["code"]), h_program, False, "ptc"))
    r.add(Tool("save_note", "Pin a durable fact (decision, constraint, file name, user preference) so it survives context compaction.",
               obj({"note": S}, ["note"]), h_note, False, "context"))
    r.add(Tool("jira_log", "Log work to Jira for team coordination: create an issue (summary, description, issue_type Task|Story|Bug) or comment on issue_key.",
               obj({"summary": S, "description": S, "issue_type": S, "issue_key": S,
                    "labels": {"type": "array", "items": S}}, ["summary"]), h_jira, False, "jira"))

    for t in mcp_manager.tools:
        async def h(a, ctx, _s=t["server"], _n=t["name"]):
            return await mcp_manager.call(_s, _n, a)
        r.add(Tool(t["full_name"], t["description"], t["input_schema"], h, t["ptc_allowed"], "mcp"))
    return r


def to_text(result) -> str:
    return result if isinstance(result, str) else json.dumps(result, default=str)
