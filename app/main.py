"""FastAPI entrypoint: REST + SSE API and the dashboard."""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import ROOT, settings
from app.harness import agent
from app.harness.mcp_client import mcp_manager
from app.integrations.jira import jira
from app.market.analytics import analyze_portfolio, symbol_metrics
from app.market.provider import get_provider
from app.portfolio import store as pstore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await mcp_manager.start()
    yield
    await mcp_manager.stop()


app = FastAPI(title="Cloud Agent Portfolio Manager", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


def auth(request: Request):
    if not settings.app_token:
        return
    tok = request.headers.get("authorization", "").removeprefix("Bearer ").strip() or request.query_params.get("token")
    if tok != settings.app_token:
        raise HTTPException(401, "invalid or missing token")


class ChatIn(BaseModel):
    session_id: str | None = None
    message: str


class RunIn(BaseModel):
    command: str


class PortfolioIn(BaseModel):
    name: str = "Portfolio"
    holdings: list[dict]


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
def health():
    p = get_provider()
    return {"status": "ok", "llm": "offline-demo" if settings.offline_llm else settings.model,
            "market_provider": p.name, "market_last_error": getattr(p, "last_error", None),
            "market_errors": getattr(p, "errors", {}),
            "sandbox_backend": settings.sandbox_backend, "jira": "connected" if settings.jira_enabled else "local outbox",
            "mcp": {"servers": list(mcp_manager.sessions), "tools": [t["full_name"] for t in mcp_manager.tools],
                    "errors": mcp_manager.errors},
            "context_budget_tokens": settings.context_budget_tokens, "auth": bool(settings.app_token)}


@app.get("/api/portfolio", dependencies=[Depends(auth)])
def get_portfolio():
    return pstore.load()


@app.put("/api/portfolio", dependencies=[Depends(auth)])
def put_portfolio(p: PortfolioIn):
    try:
        return pstore.save(p.model_dump())
    except (ValueError, KeyError) as e:
        raise HTTPException(400, str(e))


@app.get("/api/analysis", dependencies=[Depends(auth)])
def analysis(days: int = 365):
    return analyze_portfolio(pstore.load()["holdings"], get_provider(), days)


@app.get("/api/market/{symbol}", dependencies=[Depends(auth)])
def market(symbol: str, days: int = 180):
    p = get_provider()
    df = p.history(symbol, days)
    c = df["close"]
    return {"quote": p.quote(symbol).to_dict(), "source": df.attrs.get("source"),
            "metrics": symbol_metrics(df, p.history(settings.benchmark, days)),
            "series": {"dates": [d.strftime("%Y-%m-%d") for d in df.index], "close": [round(x, 2) for x in c],
                       "sma20": [None if x != x else round(x, 2) for x in c.rolling(20).mean()],
                       "sma50": [None if x != x else round(x, 2) for x in c.rolling(50).mean()]}}


@app.get("/api/sessions", dependencies=[Depends(auth)])
def sessions():
    return agent.store.list()


@app.post("/api/sessions", dependencies=[Depends(auth)])
def new_session():
    s = agent.store.get(None)
    s.save()
    return s.summary()


@app.get("/api/sessions/{sid}", dependencies=[Depends(auth)])
def session_detail(sid: str):
    s = agent.store.get(sid)
    transcript = []
    for m in s.ctx.messages:
        if isinstance(m["content"], str):
            transcript.append({"role": m["role"], "text": m["content"]})
        else:
            for b in m["content"]:
                if b.get("type") == "text":
                    transcript.append({"role": m["role"], "text": b["text"]})
                elif b.get("type") == "tool_use":
                    transcript.append({"role": "tool", "text": f"→ {b['name']}"})
    return {**s.summary(), "dashboard": s.dashboard, "notes": s.ctx.notes, "summary_text": s.ctx.summary,
            "transcript": transcript[-200:]}


@app.get("/api/sessions/{sid}/files", dependencies=[Depends(auth)])
def files(sid: str):
    return agent.store.get(sid).sandbox.list_files()


@app.get("/api/sessions/{sid}/file", dependencies=[Depends(auth)])
def file(sid: str, path: str):
    try:
        return agent.store.get(sid).sandbox.read_file(path, 50000)
    except (FileNotFoundError, PermissionError) as e:
        raise HTTPException(404, str(e))


@app.post("/api/sessions/{sid}/run", dependencies=[Depends(auth)])
async def run_cmd(sid: str, body: RunIn):
    return await agent.store.get(sid).sandbox.run(body.command)


@app.post("/api/chat", dependencies=[Depends(auth)])
async def chat(body: ChatIn):
    s = agent.store.get(body.session_id)
    q: asyncio.Queue = asyncio.Queue()

    async def emit(ev: dict):
        await q.put(ev)

    async def runner():
        try:
            await agent.run_turn(s, body.message, emit)
        except Exception as e:  # noqa: BLE001
            await q.put({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            await q.put(None)

    task = asyncio.create_task(runner())

    async def stream():
        yield f"data: {json.dumps({'type': 'session', 'session_id': s.id})}\n\n"
        while True:
            ev = await q.get()
            if ev is None:
                break
            yield f"data: {json.dumps(ev, default=str)}\n\n"
        await task

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/jira/log", dependencies=[Depends(auth)])
def jira_log():
    return {"mode": "jira" if jira.enabled else "local outbox", "entries": jira.recent_local()}


@app.get("/api/runs", dependencies=[Depends(auth)])
def runs(n: int = 50):
    p = settings.data_dir / "runs.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()[-n:]][::-1] if p.exists() else []
