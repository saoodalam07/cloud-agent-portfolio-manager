"""MCP server: Nasdaq market data + analytics.

Run standalone (stdio):   python -m app.mcp_servers.market_server
Run over HTTP (SSE):      python -m app.mcp_servers.market_server --sse --port 8765

The harness connects to it as an MCP client (see mcp_servers.json). Any other
MCP host (Claude Desktop, Claude Code, Cursor) can use the same server.
"""
from __future__ import annotations

import json
import sys

from mcp.server.fastmcp import FastMCP

from app.market.analytics import symbol_metrics
from app.market.provider import get_provider

mcp = FastMCP("nasdaq-market")


def _hist_rows(df, limit: int | None = None):
    rows = [{"date": d.strftime("%Y-%m-%d"), "open": round(r.open, 2), "high": round(r.high, 2),
             "low": round(r.low, 2), "close": round(r.close, 2), "volume": r.volume}
            for d, r in df.iterrows()]
    return rows[-limit:] if limit else rows


@mcp.tool()
def get_quote(symbol: str) -> str:
    """Latest Nasdaq quote for one ticker (price, change, % change, volume, market status)."""
    return json.dumps(get_provider().quote(symbol).to_dict())


@mcp.tool()
def get_quotes(symbols: list[str]) -> str:
    """Latest quotes for several tickers at once."""
    p = get_provider()
    return json.dumps([p.quote(s).to_dict() for s in symbols[:25]])


@mcp.tool()
def get_history(symbol: str, days: int = 180, limit: int = 30) -> str:
    """Daily OHLCV history. Returns the last `limit` rows (use limit=0 for all rows -
    best done inside run_program so the bulk data stays out of the chat context)."""
    df = get_provider().history(symbol, days)
    return json.dumps({"symbol": symbol.upper(), "source": df.attrs.get("source"), "rows_total": len(df),
                       "rows": _hist_rows(df, limit or None)})


@mcp.tool()
def analyze_symbol(symbol: str, days: int = 365) -> str:
    """Trend analytics for one ticker: returns, volatility, Sharpe, drawdown, SMAs, RSI,
    beta vs QQQ and a rule-based trend signal with reasons."""
    p = get_provider()
    df = p.history(symbol, days)
    m = symbol_metrics(df, p.history("QQQ", days))
    m.update(symbol=symbol.upper(), source=df.attrs.get("source"))
    return json.dumps(m)


@mcp.tool()
def compare_symbols(symbols: list[str], days: int = 180) -> str:
    """Side-by-side metrics for several tickers, sorted by trend score."""
    p = get_provider()
    bench = p.history("QQQ", days)
    out = []
    for s in symbols[:15]:
        m = symbol_metrics(p.history(s, days), bench)
        out.append({"symbol": s.upper(), "return_period": m["return_period"], "volatility_ann": m["volatility_ann"],
                    "sharpe": m["sharpe"], "rsi14": m["rsi14"], "signal": m["signal"]["label"],
                    "score": m["signal"]["score"]})
    return json.dumps(sorted(out, key=lambda r: -r["score"]))


if __name__ == "__main__":
    if "--sse" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8765
        mcp.settings.port = port
        mcp.settings.host = "0.0.0.0"
        mcp.run(transport="sse")
    else:
        mcp.run()
