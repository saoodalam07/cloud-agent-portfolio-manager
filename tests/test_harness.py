import asyncio
import json

import pytest

from app.config import settings
from app.harness.context import ContextManager
from app.harness.llm import OfflineLLM
from app.market.analytics import analyze_portfolio
from app.market.provider import SyntheticProvider, _num
from app.portfolio import store
from app.sandbox.sandbox import SubprocessSandbox


def run(coro):
    return asyncio.run(coro)


def test_nasdaq_number_parsing():
    assert _num("$1,234.50") == 1234.5
    assert _num("+1.25%") == 1.25
    assert _num("-0.40") == -0.4
    assert _num("N/A") is None


def test_portfolio_analytics():
    a = analyze_portfolio(store.load()["holdings"], SyntheticProvider(), 365)
    assert a["totals"]["market_value"] > 0
    assert abs(sum(h["weight"] for h in a["holdings"]) - 1) < 0.01
    assert a["data_source"] == ["synthetic"]
    for h in a["holdings"]:
        assert -3 <= h["signal"]["score"] <= 3 and h["signal"]["reasons"]
    n = len(a["correlation"]["symbols"])
    assert n == len(a["holdings"]) and len(a["correlation"]["matrix"]) == n


def test_sandbox_run_and_isolation():
    sb = SubprocessSandbox("t-sbx")
    sb.write_file("hello.py", "print(sum(range(10)))")
    r = run(sb.run("python3 hello.py"))
    assert r["exit_code"] == 0 and r["stdout"].strip() == "45"
    r = run(sb.run("env"))
    assert "ANTHROPIC_API_KEY" not in r["stdout"]
    with pytest.raises(PermissionError):
        sb.write_file("../../escape.txt", "x")
    r = run(sb.run("sleep 5", timeout=1))
    assert r["timed_out"]


def test_debug_loop_error_is_visible():
    sb = SubprocessSandbox("t-dbg")
    sb.write_file("bug.py", "x = [1,2]\nprint(y)")
    r = run(sb.run("python3 bug.py"))
    assert r["exit_code"] != 0 and "NameError" in r["stderr"]


def test_programmatic_tool_calling():
    sb = SubprocessSandbox("t-ptc")
    seen = []

    async def handler(name, args):
        seen.append((name, args))
        return {"symbol": args["symbol"], "price": 100 + len(seen)}

    code = ("tot = 0\nfor s in ['A','B','C']:\n    tot += tools.get_quote(symbol=s)['price']\n"
            "print('total', tot)\ntry:\n    tools.secret_tool()\nexcept ToolError as e:\n    print('blocked')")
    r = run(sb.run_program(code, handler, {"get_quote"}))
    assert r["status"] == "ok", r
    assert "total 306" in r["output"] and "blocked" in r["output"]
    assert len(seen) == 3 and len(r["tool_calls"]) == 4


def test_context_compaction_keeps_transcript_valid(monkeypatch):
    monkeypatch.setattr(settings, "context_budget_tokens", 3000)
    cm = ContextManager()
    cm.messages.append({"role": "user", "content": "start"})
    for i in range(12):
        cm.messages.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"t{i}", "name": "x", "input": {}}]})
        cm.messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": "y" * 2000}]})
    cm.messages.append({"role": "assistant", "content": [{"type": "text", "text": "ok"}]})
    before = cm.tokens()
    ev = run(cm.maybe_compact(OfflineLLM()))
    assert ev and cm.tokens() < before
    assert cm.messages[0]["role"] == "user"
    ids = {b["id"] for m in cm.messages if m["role"] == "assistant" and isinstance(m["content"], list)
           for b in m["content"] if b.get("type") == "tool_use"}
    for m in cm.messages:
        if m["role"] == "user" and isinstance(m["content"], list):
            for b in m["content"]:
                if b.get("type") == "tool_result":
                    assert b["tool_use_id"] in ids, "orphaned tool_result"


def test_shrink_saves_full_output():
    sb = SubprocessSandbox("t-shrink")
    cm = ContextManager(sb)
    out = cm.shrink("big_tool", "z" * 50000)
    assert len(out) < 10000 and ".outputs/big_tool-" in out
    assert any(f["path"].startswith(".outputs") for f in []) or (sb.root / ".outputs").exists()


def test_notes_survive_in_system_prompt():
    cm = ContextManager()
    cm.add_note("Team decided QQQ is the benchmark")
    assert "QQQ is the benchmark" in cm.system_suffix()


def test_full_agent_turn_with_mcp():
    from app.harness import agent
    from app.harness.mcp_client import mcp_manager

    async def go():
        await mcp_manager.start()
        try:
            assert "market" in mcp_manager.sessions, mcp_manager.errors
            s = agent.Session()
            assert "mcp__market__get_history" in s.registry.tools
            assert "get_history" not in s.registry.tools      # served by MCP instead
            events = []

            async def emit(e):
                events.append(e)
            final = await agent.run_turn(s, "weekly portfolio review", emit)
            return s, events, final
        finally:
            await mcp_manager.stop()

    s, events, final = run(go())
    types = [e["type"] for e in events]
    assert "ptc_start" in types and "ptc_tool_call" in types
    ptc_calls = [e for e in events if e["type"] == "ptc_tool_call"]
    assert any(e["name"] == "mcp__market__get_history" for e in ptc_calls)
    assert len(s.dashboard["charts"]) == 2 and len(s.dashboard["insights"]) == 1
    assert "Done" in final
    assert (settings.data_dir / "jira_outbox.jsonl").exists()
    assert not any(e["type"] == "tool_result" and e["is_error"] for e in events), \
        [e for e in events if e["type"] == "tool_result" and e["is_error"]]


def test_sandbox_debug_agent_turn():
    from app.harness import agent

    async def go():
        s = agent.Session()
        ev = []

        async def emit(e):
            ev.append(e)
        final = await agent.run_turn(s, "write code in the sandbox and debug it", emit)
        return s, ev, final

    s, ev, final = run(go())
    results = [e for e in ev if e["type"] == "sandbox_result"]
    assert results[0]["exit_code"] != 0 and results[-1]["exit_code"] == 0
    assert "Debug loop complete" in final


def test_api_endpoints():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        h = c.get("/api/health").json()
        assert h["status"] == "ok" and h["llm"] == "offline-demo"
        a = c.get("/api/analysis?days=180").json()
        assert a["holdings"] and a["portfolio"]["equity_curve"]
        m = c.get("/api/market/NVDA?days=90").json()
        assert len(m["series"]["close"]) == len(m["series"]["dates"])
        with c.stream("POST", "/api/chat", json={"message": "weekly portfolio review"}) as r:
            body = "".join(r.iter_text())
        evs = [json.loads(l[6:]) for l in body.split("\n\n") if l.startswith("data: ")]
        assert evs[0]["type"] == "session" and evs[-1]["type"] == "run_end"
        sid = evs[0]["session_id"]
        d = c.get(f"/api/sessions/{sid}").json()
        assert d["dashboard"]["charts"]
        r = c.post(f"/api/sessions/{sid}/run", json={"command": "echo hi"}).json()
        assert r["stdout"].strip() == "hi"
        bad = c.put("/api/portfolio", json={"holdings": [{"symbol": "../x", "shares": 1}]})
        assert bad.status_code == 400


def test_fallback_chain_uses_next_live_source(monkeypatch):
    from app.market import provider as pv

    class Blocked:
        name = "nasdaq"
        def quote(self, s): raise pv.ProviderError("Nasdaq HTTP 403")
        def history(self, s, d=365): raise pv.ProviderError("Nasdaq HTTP 403")

    class Works(pv.SyntheticProvider):
        name = "yahoo"
        def history(self, s, d=365):
            df = super().history(s, d); df.attrs["source"] = "yahoo"; return df

    fp = pv.FallbackProvider()
    fp.live = [Blocked(), Works()]
    assert fp.history("AAPL", 90).attrs["source"] == "yahoo"
    assert "403" in fp.errors["nasdaq"]
    # blocked source is skipped during cooldown, chain still answers
    assert fp.history("MSFT", 90).attrs["source"] == "yahoo"

    class AlsoBlocked(Blocked):
        name = "yahoo"
    fp2 = pv.FallbackProvider()
    fp2.live = [Blocked(), AlsoBlocked()]
    assert fp2.history("AAPL", 90).attrs["source"] == "synthetic"
    assert "nasdaq" in fp2.last_error and "yahoo" in fp2.last_error


def test_yahoo_parser(monkeypatch):
    from app.market import provider as pv
    import time as _t
    now = int(_t.time())
    ts = [now - 86400 * i for i in range(30, 0, -1)]
    payload = {"chart": {"result": [{"meta": {"regularMarketPrice": 230.5, "chartPreviousClose": 228.0,
               "regularMarketVolume": 1000, "longName": "Apple Inc.", "exchangeName": "NMS", "regularMarketTime": now},
               "timestamp": ts, "indicators": {"quote": [{"open": [1.0] * 30, "high": [2.0] * 30, "low": [0.5] * 30,
               "close": [float(i) for i in range(1, 31)], "volume": [10] * 30}]}}]}}

    class R:
        status_code = 200
        def json(self): return payload
    y = pv.YahooProvider()
    monkeypatch.setattr(y.client, "get", lambda *a, **k: R())
    q = y.quote("AAPL")
    assert q.price == 230.5 and q.source == "yahoo" and q.name == "Apple Inc."
    df = y.history("AAPL", 90)
    assert len(df) == 30 and df["close"].iloc[-1] == 30.0 and df.attrs["source"] == "yahoo"
