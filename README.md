# Cloud Agent Portfolio Manager

A cloud **agent harness** that runs a Claude-powered portfolio analyst. Inside one deployable service it has:

| Requirement | Where it lives |
|---|---|
| Cloud harness (agent loop, sessions, streaming API) | `app/harness/agent.py`, `app/main.py` |
| Context management | `app/harness/context.py` |
| Sandbox where the agent writes, runs and debugs code | `app/sandbox/sandbox.py` |
| Programmatic Tool Calling (PTC) | `run_program` tool + PTC runtime in `sandbox.py` |
| MCP | `app/mcp_servers/market_server.py` (server) + `app/harness/mcp_client.py` (client) |
| Live Nasdaq data | `app/market/provider.py` |
| Trend analytics & decision signals | `app/market/analytics.py` |
| Dashboard | `static/index.html` (served at `/`) |
| Jira logging | `app/integrations/jira.py`, `scripts/jira_*.py`, `docs/jira_backlog.csv` |

```
 Browser dashboard ──SSE──▶ FastAPI ──▶ Agent loop ──▶ Claude (Messages API, tool use)
                                          │   ▲
                         context manager ─┘   │ tool calls
                                              ▼
        ┌──────────── tool registry ─────────────────────────────────┐
        │ portfolio · publish_chart · publish_insight · save_note     │
        │ sandbox_write/read/list/run   run_program (PTC)  jira_log   │
        │ mcp__market__*  ◀── MCP (stdio) ──▶ market_server ──▶ Nasdaq│
        └─────────────────────────────────────────────────────────────┘
```

## Run it locally (5 minutes)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add ANTHROPIC_API_KEY (leave empty for the offline demo agent)
set -a; source .env; set +a
uvicorn app.main:app --reload
# open http://localhost:8000
```

No API key? The harness runs a **scripted offline agent** that exercises every part (MCP, PTC, sandbox debugging, dashboard publishing, Jira log) so you can demo and test without spending tokens. The header pill shows `LLM: offline-demo`.

Tests: `pytest -q` (11 tests: analytics, sandbox isolation, debug loop, PTC, context compaction validity, full agent turn over MCP, API + SSE).

## How the pieces work

**Agent loop.** Each user message runs up to `MAX_AGENT_STEPS` model calls. Every step: compact context if needed → call Claude with all tools → execute tool calls → append results. Events stream to the browser (text, tool calls, PTC calls, sandbox commands, compactions). Each run is appended to `data/runs.jsonl`.

**Context management** (`context.py`), cheapest layer first:
1. Tool results over `MAX_TOOL_RESULT_CHARS` are clipped; the full text is saved into the sandbox (`.outputs/…`) with a pointer.
2. Past `COMPACT_AT_RATIO × CONTEXT_BUDGET_TOKENS`, old tool results (all but the last `KEEP_RECENT_TOOL_RESULTS`) become one-line stubs. tool_use/tool_result pairs stay valid.
3. Still over? Older turns are summarised by the model into a running summary and dropped (cut at a user message; orphaned tool results converted to text).
4. `save_note` pins durable facts; summary + notes are injected into the system prompt every step.
5. PTC keeps bulk data out of the context entirely.
The dashboard shows a live context meter and every compaction.

**Sandbox.** Per-session workspace. `subprocess` backend (any host): CPU/memory/file-size limits, hard timeout, scrubbed env (no API keys), path confinement. `docker` backend (VM with Docker): a fresh container per command with `--network none`, memory/CPU/PID limits, `--cap-drop ALL`. Tools: `sandbox_write_file`, `sandbox_read_file`, `sandbox_list_files`, `sandbox_run`. The agent writes code, runs it, reads the traceback, fixes and re-runs.

**Programmatic Tool Calling.** `run_program(code)` runs Python in the sandbox where `tools.<name>(**args)` calls harness tools (market, portfolio, any MCP tool marked `ptc_allowed`). Calls travel over a JSON-lines protocol on stdin/stdout, so it works even with `--network none`. Only what the program `print()`s returns to the model; the trace of tool calls is streamed to the UI.

```python
# what the agent writes
rows = []
for h in tools.get_portfolio()["holdings"]:
    d = tools.mcp__market__get_history(symbol=h["symbol"], days=90)
    c = [r["close"] for r in d["rows"]]
    rows.append((h["symbol"], c[-1] / c[-22] - 1))
print(sorted(rows, key=lambda r: -r[1]))
```

**MCP.** `market_server.py` is a standard MCP server (stdio, or `--sse --port 8765`). The harness connects to every server in `mcp_servers.json` at startup and exposes its tools as `mcp__<server>__<tool>`. When the market server is connected, native market tools are not registered, so market data flows through MCP. Add another server by adding an entry to `mcp_servers.json`. The same server works in Claude Desktop / Claude Code:

```json
{ "mcpServers": { "nasdaq-market": { "command": "python", "args": ["-m", "app.mcp_servers.market_server"], "cwd": "/path/to/cloud-harness" } } }
```

**Nasdaq data.** First choice is `api.nasdaq.com` (the JSON API behind nasdaq.com): quotes from `/api/quote/{sym}/info`, daily history from `/api/quote/{sym}/historical`, sent with full browser headers over HTTP/2. Nasdaq often answers **403 to cloud/datacenter IPs** (seen on Render), so the provider chain falls back to the **Yahoo Finance chart API** for the same tickers, and only then to deterministic synthetic data. A source that fails is skipped for 5 minutes. Every payload carries `source` (`nasdaq` / `yahoo` / `synthetic`); the dashboard header pill shows the source actually used and `/api/health` lists each source's last error under `market_errors`. Set `MARKET_PROVIDER=yahoo` to skip Nasdaq. For production use a licensed feed behind the same `quote()` / `history()` interface.

**Dashboard.** KPIs, portfolio vs QQQ, symbol explorer with SMA20/50, allocation, holdings with signals (hover a row for the reasons), correlation heatmap, insights, and an **Agent insights** board where `publish_chart` and `publish_insight` land. Right side: agent chat with full trace, context meter, sandbox files + terminal, Jira log, runs.

**Jira.** `jira_log` tool creates issues or comments (REST v3). Set `JIRA_LOG_RUNS=true` to log every agent run automatically. Without credentials everything goes to `data/jira_outbox.jsonl`; push it later with `python scripts/jira_sync_outbox.py`. Create the project backlog with `python scripts/jira_import_backlog.py` (`--dry-run` first), or import `docs/jira_backlog.csv` through Jira's CSV importer.

## Deploy

### Option A — Render (simplest, subprocess sandbox)
1. Push this folder to a GitHub repo.
2. Render → **New → Blueprint** → pick the repo (uses `render.yaml`: Docker, health check, 1 GB disk at `/data`).
3. Set `ANTHROPIC_API_KEY` (and `JIRA_*` if you have them). `APP_TOKEN` is generated: open the app once as `https://<app>.onrender.com/?token=<APP_TOKEN>`; the browser remembers it.
4. Check `https://<app>.onrender.com/api/health`: `market_last_error` should be `null` (live Nasdaq) and `mcp.tools` should list 5 tools.

Railway / Fly.io / Cloud Run work the same way with the `Dockerfile` (mount a volume at `/data`; Cloud Run's filesystem is ephemeral, so sessions reset on restart there).

### Option B — VM with Docker (strongest sandbox isolation)
On an Ubuntu VM (EC2, GCE, DigitalOcean):
```bash
git clone <repo> && cd cloud-harness
docker build -f Dockerfile.sandbox -t cloud-harness-sandbox:latest .
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
cp .env.example .env   # SANDBOX_BACKEND=docker, DATA_DIR=/srv/harness-data, ANTHROPIC_API_KEY, APP_TOKEN
set -a; . ./.env; set +a
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Run the harness on the host (or with the same host path mounted at the same path inside its container) so the workspace paths it hands to `docker run -v` exist on the host. Put Caddy or nginx in front for HTTPS.

## Configuration

All settings are environment variables; see `.env.example`. The important ones: `ANTHROPIC_MODEL` (default `claude-sonnet-5-5`), `CONTEXT_BUDGET_TOKENS`, `SANDBOX_BACKEND`, `MARKET_PROVIDER`, `APP_TOKEN`, `JIRA_*`.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | LLM mode, data source, MCP tools, sandbox, Jira |
| POST | `/api/chat` | `{session_id?, message}` → SSE event stream |
| GET | `/api/analysis?days=365` | Full portfolio analytics |
| GET | `/api/market/{symbol}?days=180` | Quote, metrics, price + SMA series |
| GET/PUT | `/api/portfolio` | Holdings |
| GET/POST | `/api/sessions` | List / create sessions |
| GET | `/api/sessions/{id}` | Transcript, dashboard items, notes, context stats |
| GET | `/api/sessions/{id}/files`, `/file?path=` | Sandbox files |
| POST | `/api/sessions/{id}/run` | Run a sandbox command |
| GET | `/api/jira/log`, `/api/runs` | Coordination log, run log |

## Product artifacts

- Ideation board (problem, personas, goals, metrics, use cases, flow, ship plan, risks) and UC1–UC5 wireframes: links in the project hand-off message.
- `docs/jira_backlog.csv`: 39 epics/stories/tasks across Sprint 1, Sprint 2 and Later.

Signals are rule-based and educational. This is not investment advice and the system never executes trades.
