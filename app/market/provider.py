"""Market data providers.

* NasdaqProvider   - live quotes + daily history from api.nasdaq.com (the JSON API
                     behind nasdaq.com). No key needed; needs a browser User-Agent.
* SyntheticProvider - deterministic random-walk data so tests, demos and offline
                     environments still work.

`get_provider()` returns Nasdaq with automatic fallback to synthetic data when the
network call fails, and marks every payload with its `source` so the UI and the
agent never confuse demo data with live data.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import httpx
import numpy as np
import pandas as pd

from app.config import settings

NASDAQ_BASE = "https://api.nasdaq.com/api"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/",
}
ETFS = {"QQQ", "SPY", "VOO", "IWM", "DIA", "VTI", "TQQQ", "ARKK", "XLK", "SMH"}


def _num(s) -> float | None:
    """'$1,234.50' / '+1.2%' / '45,123' / 'N/A' -> float"""
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s).replace("$", "").replace(",", "").replace("%", "").strip()
    if s in {"", "N/A", "--", "NA"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


@dataclass
class Quote:
    symbol: str
    name: str
    price: float
    change: float
    change_pct: float
    volume: float | None
    market_status: str
    as_of: str
    source: str

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class ProviderError(RuntimeError):
    pass


class NasdaqProvider:
    name = "nasdaq"

    def __init__(self, timeout: float = 10.0):
        self.client = httpx.Client(headers=HEADERS, timeout=timeout, follow_redirects=True)
        self._cache: dict[str, tuple[float, object]] = {}

    def _get(self, path: str, params: dict) -> dict:
        r = self.client.get(f"{NASDAQ_BASE}{path}", params=params)
        if r.status_code != 200:
            raise ProviderError(f"Nasdaq HTTP {r.status_code} for {path}")
        js = r.json()
        if not js or js.get("data") is None:
            msg = (js or {}).get("status", {}).get("bCodeMessage")
            raise ProviderError(f"Nasdaq returned no data for {path}: {msg}")
        return js["data"]

    @staticmethod
    def _asset_class(symbol: str) -> str:
        return "etf" if symbol.upper() in ETFS else "stocks"

    def quote(self, symbol: str) -> Quote:
        symbol = symbol.upper()
        key = f"q:{symbol}"
        hit = self._cache.get(key)
        if hit and time.time() - hit[0] < settings.quote_cache_s:
            return hit[1]  # type: ignore[return-value]
        d = self._get(f"/quote/{symbol}/info", {"assetclass": self._asset_class(symbol)})
        p = d.get("primaryData") or {}
        q = Quote(
            symbol=symbol,
            name=d.get("companyName") or symbol,
            price=_num(p.get("lastSalePrice")) or float("nan"),
            change=_num(p.get("netChange")) or 0.0,
            change_pct=_num(p.get("percentageChange")) or 0.0,
            volume=_num(p.get("volume")),
            market_status=d.get("marketStatus") or "",
            as_of=p.get("lastTradeTimestamp") or datetime.now(timezone.utc).isoformat(),
            source="nasdaq",
        )
        self._cache[key] = (time.time(), q)
        return q

    def history(self, symbol: str, days: int = 365) -> pd.DataFrame:
        symbol = symbol.upper()
        key = f"h:{symbol}:{days}"
        hit = self._cache.get(key)
        if hit and time.time() - hit[0] < 900:
            return hit[1].copy()  # type: ignore[union-attr]
        start = (date.today() - timedelta(days=int(days * 1.5) + 10)).isoformat()
        d = self._get(
            f"/quote/{symbol}/historical",
            {"assetclass": self._asset_class(symbol), "fromdate": start,
             "todate": date.today().isoformat(), "limit": 9999},
        )
        rows = ((d.get("tradesTable") or {}).get("rows")) or []
        if not rows:
            raise ProviderError(f"No history rows for {symbol}")
        df = pd.DataFrame(
            {
                "date": pd.to_datetime([r.get("date") for r in rows], format="%m/%d/%Y"),
                "open": [_num(r.get("open")) for r in rows],
                "high": [_num(r.get("high")) for r in rows],
                "low": [_num(r.get("low")) for r in rows],
                "close": [_num(r.get("close")) for r in rows],
                "volume": [_num(r.get("volume")) for r in rows],
            }
        ).dropna(subset=["close"]).sort_values("date").set_index("date")
        df = df[df.index >= pd.Timestamp(date.today() - timedelta(days=days))]
        df.attrs["source"] = "nasdaq"
        self._cache[key] = (time.time(), df)
        return df.copy()


class SyntheticProvider:
    """Deterministic geometric random walk per symbol (seeded by symbol name)."""
    name = "synthetic"
    BASE = {"AAPL": 225, "MSFT": 430, "NVDA": 135, "AMZN": 200, "GOOGL": 175,
            "META": 570, "TSLA": 250, "QQQ": 500, "AMD": 150, "NFLX": 750}

    def _series(self, symbol: str, days: int) -> pd.DataFrame:
        seed = int(hashlib.md5(symbol.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        n = max(days, 30)
        idx = pd.bdate_range(end=pd.Timestamp(date.today()), periods=int(n * 252 / 365) + 1)
        mu, sigma = 0.0004 + (seed % 7) * 0.0001, 0.012 + (seed % 5) * 0.004
        rets = rng.normal(mu, sigma, len(idx))
        start = self.BASE.get(symbol, 50 + seed % 300)
        close = start * np.exp(np.cumsum(rets) - rets.sum())  # ends near `start`
        spread = np.abs(rng.normal(0, sigma, len(idx))) * close
        df = pd.DataFrame(
            {"open": close * (1 - rets / 2), "high": close + spread, "low": close - spread,
             "close": close, "volume": rng.integers(5e6, 8e7, len(idx)).astype(float)},
            index=idx,
        )
        df.index.name = "date"
        df.attrs["source"] = "synthetic"
        return df

    def quote(self, symbol: str) -> Quote:
        symbol = symbol.upper()
        df = self._series(symbol, 30)
        last, prev = df["close"].iloc[-1], df["close"].iloc[-2]
        return Quote(symbol, symbol, round(float(last), 2), round(float(last - prev), 2),
                     round(float((last / prev - 1) * 100), 2), float(df["volume"].iloc[-1]),
                     "Synthetic (demo data)", datetime.now(timezone.utc).isoformat(), "synthetic")

    def history(self, symbol: str, days: int = 365) -> pd.DataFrame:
        return self._series(symbol.upper(), days)


class FallbackProvider:
    """Try Nasdaq first; on any failure serve synthetic data, flagged as such."""

    def __init__(self):
        self.primary = NasdaqProvider()
        self.backup = SyntheticProvider()
        self.last_error: str | None = None

    @property
    def name(self) -> str:
        return "nasdaq (fallback: synthetic)"

    def quote(self, symbol: str) -> Quote:
        try:
            q = self.primary.quote(symbol)
            if math.isnan(q.price):
                raise ProviderError("price missing")
            self.last_error = None
            return q
        except Exception as e:  # noqa: BLE001
            self.last_error = f"{type(e).__name__}: {e}"
            return self.backup.quote(symbol)

    def history(self, symbol: str, days: int = 365) -> pd.DataFrame:
        try:
            df = self.primary.history(symbol, days)
            self.last_error = None
            return df
        except Exception as e:  # noqa: BLE001
            self.last_error = f"{type(e).__name__}: {e}"
            return self.backup.history(symbol, days)


_provider = None


def get_provider():
    global _provider
    if _provider is None:
        _provider = SyntheticProvider() if settings.market_provider == "synthetic" else FallbackProvider()
    return _provider
