"""Portfolio & trend analytics used by the dashboard, the agent tools and the MCP server.

Signals here are rule-based and educational. They explain *why* a position looks
strong or weak; they are not investment advice.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from app.config import settings

TRADING_DAYS = 252


def _f(x, nd=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, nd)


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def max_drawdown(close: pd.Series) -> float:
    peak = close.cummax()
    return float((close / peak - 1).min())


def symbol_metrics(df: pd.DataFrame, bench: pd.DataFrame | None = None) -> dict:
    c = df["close"].astype(float)
    r = c.pct_change().dropna()
    out = {
        "last": _f(c.iloc[-1], 2),
        "return_1m": _f(c.iloc[-1] / c.iloc[max(-22, -len(c))] - 1),
        "return_3m": _f(c.iloc[-1] / c.iloc[max(-63, -len(c))] - 1),
        "return_period": _f(c.iloc[-1] / c.iloc[0] - 1),
        "volatility_ann": _f(r.std() * math.sqrt(TRADING_DAYS)),
        "sharpe": _f(((r.mean() * TRADING_DAYS) - settings.risk_free_rate) / (r.std() * math.sqrt(TRADING_DAYS))) if r.std() > 0 else None,
        "max_drawdown": _f(max_drawdown(c)),
        "sma20": _f(c.rolling(20).mean().iloc[-1], 2),
        "sma50": _f(c.rolling(50).mean().iloc[-1], 2),
        "sma200": _f(c.rolling(200).mean().iloc[-1], 2) if len(c) >= 200 else None,
        "rsi14": _f(rsi(c).iloc[-1], 1),
    }
    if bench is not None and len(bench) > 30:
        br = bench["close"].pct_change().dropna()
        j = pd.concat([r, br], axis=1, join="inner").dropna()
        if len(j) > 20 and j.iloc[:, 1].var() > 0:
            out["beta"] = _f(j.iloc[:, 0].cov(j.iloc[:, 1]) / j.iloc[:, 1].var(), 2)
    out["signal"] = trend_signal(out)
    return out


def trend_signal(m: dict) -> dict:
    """Score -3..+3 from trend, momentum and risk, with human-readable reasons."""
    score, reasons = 0, []
    last, s20, s50, s200, r = m.get("last"), m.get("sma20"), m.get("sma50"), m.get("sma200"), m.get("rsi14")
    if last and s50:
        if last > s50:
            score += 1; reasons.append("Price above 50-day average (uptrend)")
        else:
            score -= 1; reasons.append("Price below 50-day average (downtrend)")
    if s20 and s50:
        if s20 > s50:
            score += 1; reasons.append("20-day average above 50-day (short-term momentum up)")
        else:
            score -= 1; reasons.append("20-day average below 50-day (momentum fading)")
    if s200 and last:
        reasons.append("Above 200-day average" if last > s200 else "Below 200-day average")
    if r is not None:
        if r > 70:
            score -= 1; reasons.append(f"RSI {r} > 70: overbought, pullback risk")
        elif r < 30:
            score += 1; reasons.append(f"RSI {r} < 30: oversold, possible rebound")
        else:
            reasons.append(f"RSI {r}: neutral momentum")
    dd = m.get("max_drawdown")
    if dd is not None and dd < -0.35:
        score -= 1; reasons.append(f"Deep drawdown {dd:.0%}: high risk")
    label = {3: "Strong uptrend", 2: "Uptrend", 1: "Mild uptrend", 0: "Neutral",
             -1: "Mild downtrend", -2: "Downtrend", -3: "Strong downtrend"}[max(-3, min(3, score))]
    action = "Consider adding" if score >= 2 else "Review / consider trimming" if score <= -2 else "Hold & monitor"
    return {"score": score, "label": label, "action": action, "reasons": reasons}


def analyze_portfolio(holdings: list[dict], provider, days: int = 365) -> dict:
    """holdings: [{symbol, shares, cost_basis}] -> full analytics payload."""
    bench_sym = settings.benchmark
    bench = provider.history(bench_sym, days)
    sources = {bench.attrs.get("source", "?")}
    rows, closes = [], {}
    for h in holdings:
        sym = h["symbol"].upper()
        df = provider.history(sym, days)
        sources.add(df.attrs.get("source", "?"))
        q = provider.quote(sym)
        sources.add(q.source)
        price = q.price if q.price and not math.isnan(q.price) else float(df["close"].iloc[-1])
        shares = float(h.get("shares", 0))
        cost = float(h.get("cost_basis", price))
        m = symbol_metrics(df, bench)
        rows.append({
            "symbol": sym, "name": q.name, "shares": shares, "price": _f(price, 2),
            "change_pct": _f(q.change_pct, 2), "market_value": _f(shares * price, 2),
            "cost_value": _f(shares * cost, 2), "unrealized_pnl": _f(shares * (price - cost), 2),
            "unrealized_pnl_pct": _f(price / cost - 1) if cost else None,
            "day_pnl": _f(shares * q.change, 2), **m,
        })
        closes[sym] = df["close"]

    total = sum(r["market_value"] or 0 for r in rows)
    for r in rows:
        r["weight"] = _f((r["market_value"] or 0) / total) if total else 0

    prices = pd.DataFrame(closes).dropna()
    rets = prices.pct_change().dropna()
    weights = np.array([r["weight"] or 0 for r in rows])
    port = {}
    if len(rets) > 5 and weights.sum() > 0:
        pr = rets.values @ weights
        pr_s = pd.Series(pr, index=rets.index)
        equity = (1 + pr_s).cumprod()
        bench_r = bench["close"].pct_change().reindex(rets.index).fillna(0)
        port = {
            "return_period": _f(equity.iloc[-1] - 1),
            "volatility_ann": _f(pr_s.std() * math.sqrt(TRADING_DAYS)),
            "sharpe": _f((pr_s.mean() * TRADING_DAYS - settings.risk_free_rate) / (pr_s.std() * math.sqrt(TRADING_DAYS))) if pr_s.std() > 0 else None,
            "max_drawdown": _f(max_drawdown(equity)),
            "benchmark_return": _f((1 + bench_r).prod() - 1),
            "equity_curve": [{"date": d.strftime("%Y-%m-%d"), "portfolio": _f(v, 4),
                              "benchmark": _f(b, 4)} for d, v, b in
                             zip(equity.index, equity.values, (1 + bench_r).cumprod().values)][-260:],
        }
    corr = rets.corr().round(2) if len(rets) > 5 else pd.DataFrame()
    concentration = max((r["weight"] or 0) for r in rows) if rows else 0
    insights = _insights(rows, port, concentration, corr)
    return {
        "as_of": pd.Timestamp.now('UTC').isoformat(),
        "data_source": sorted(sources),
        "benchmark": bench_sym,
        "totals": {
            "market_value": _f(total, 2),
            "cost_value": _f(sum(r["cost_value"] or 0 for r in rows), 2),
            "unrealized_pnl": _f(sum(r["unrealized_pnl"] or 0 for r in rows), 2),
            "day_pnl": _f(sum(r["day_pnl"] or 0 for r in rows), 2),
        },
        "portfolio": port,
        "holdings": rows,
        "correlation": {"symbols": list(corr.columns), "matrix": corr.values.tolist()},
        "insights": insights,
        "disclaimer": "Educational analytics, not investment advice.",
    }


def _insights(rows, port, concentration, corr) -> list[str]:
    out = []
    if concentration > 0.35:
        top = max(rows, key=lambda r: r["weight"] or 0)
        out.append(f"Concentration risk: {top['symbol']} is {concentration:.0%} of the portfolio.")
    if port.get("return_period") is not None and port.get("benchmark_return") is not None:
        diff = port["return_period"] - port["benchmark_return"]
        out.append(f"Portfolio {'beat' if diff >= 0 else 'lagged'} the benchmark by {abs(diff):.1%} over the period.")
    if not corr.empty and len(corr) > 1:
        c = corr.where(~np.eye(len(corr), dtype=bool))
        pair = c.stack().idxmax()
        val = c.loc[pair]
        if val >= 0.7:
            out.append(f"High correlation: {pair[0]}/{pair[1]} ({val:.2f}) move together - limited diversification.")
        else:
            out.append(f"Diversification OK: highest pairwise correlation is {pair[0]}/{pair[1]} ({val:.2f}).")
    weak = [r["symbol"] for r in rows if r["signal"]["score"] <= -2]
    strong = [r["symbol"] for r in rows if r["signal"]["score"] >= 2]
    if strong:
        out.append("Strong trend: " + ", ".join(strong))
    if weak:
        out.append("Weak trend, review: " + ", ".join(weak))
    return out
