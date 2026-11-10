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
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36")
HEADERS = {
    "User-Agent": UA,
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-site",
    "sec-ch-ua": '"Chromium";v="130", "Google Chrome";v="130", "Not?A_Brand";v="99"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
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
        try:
            self.client = httpx.Client(headers=HEADERS, timeout=timeout, follow_redirects=True, http2=True)
        except ImportError:  # h2 not installed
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


class YahooProvider:
    """Yahoo Finance chart API: live quotes + daily history for the same tickers.
    Used when Nasdaq blocks the cloud server (Nasdaq returns 403 to datacenter IPs)."""
    name = "yahoo"
    BASE = "https://query1.finance.yahoo.com/v8/finance/chart/"

    def __init__(self, timeout: float = 10.0):
        self.client = httpx.Client(headers={"User-Agent": UA, "Accept": "application/json"},
                                   timeout=timeout, follow_redirects=True)
        self._cache: dict[str, tuple[float, object]] = {}

    def _chart(self, symbol: str, rng: str) -> dict:
        key = f"{symbol}:{rng}"
        hit = self._cache.get(key)
        ttl = settings.quote_cache_s if rng == "5d" else 900
        if hit and time.time() - hit[0] < ttl:
            return hit[1]  # type: ignore[return-value]
        r = self.client.get(self.BASE + symbol.upper(), params={"range": rng, "interval": "1d"})
        if r.status_code != 200:
            raise ProviderError(f"Yahoo HTTP {r.status_code} for {symbol}")
        res = ((r.json().get("chart") or {}).get("result") or [None])[0]
        if not res:
            raise ProviderError(f"Yahoo returned no data for {symbol}")
        self._cache[key] = (time.time(), res)
        return res

    def quote(self, symbol: str) -> Quote:
        symbol = symbol.upper()
        res = self._chart(symbol, "5d")
        m = res.get("meta") or {}
        price = m.get("regularMarketPrice")
        closes = [c for c in ((res.get("indicators") or {}).get("quote") or [{}])[0].get("close") or [] if c]
        prev = m.get("chartPreviousClose") if len(closes) < 2 else closes[-2]
        if price is None:
            raise ProviderError(f"Yahoo price missing for {symbol}")
        prev = prev or price
        ts = m.get("regularMarketTime")
        return Quote(symbol, m.get("longName") or m.get("shortName") or symbol, round(float(price), 2),
                     round(float(price - prev), 2), round(float((price / prev - 1) * 100), 2),
                     float(m.get("regularMarketVolume") or 0) or None,
                     f"{m.get('exchangeName', '')} via Yahoo".strip(),
                     datetime.fromtimestamp(ts, timezone.utc).isoformat() if ts else datetime.now(timezone.utc).isoformat(),
                     "yahoo")

    def history(self, symbol: str, days: int = 365) -> pd.DataFrame:
        rng = "1y" if days <= 365 else "2y" if days <= 730 else "5y"
        if days <= 95:
            rng = "6mo"
        res = self._chart(symbol.upper(), rng)
        q = ((res.get("indicators") or {}).get("quote") or [{}])[0]
        ts = res.get("timestamp") or []
        if not ts:
            raise ProviderError(f"Yahoo history empty for {symbol}")
        df = pd.DataFrame({"date": pd.to_datetime(ts, unit="s").normalize(), "open": q.get("open"),
                           "high": q.get("high"), "low": q.get("low"), "close": q.get("close"),
                           "volume": q.get("volume")}).dropna(subset=["close"]).set_index("date")
        df = df[~df.index.duplicated(keep="last")]
        df = df[df.index >= pd.Timestamp(date.today() - timedelta(days=days))]
        df.attrs["source"] = "yahoo"
        return df


class FallbackProvider:
    """Try live sources in order (Nasdaq, then Yahoo); serve synthetic data only if all fail.
    Every payload keeps its `source` so demo data is never mistaken for live data.
    A source that fails is skipped for COOLDOWN_S so a blocked API does not slow every request."""
    COOLDOWN_S = 300

    def __init__(self):
        self.live = [NasdaqProvider(), YahooProvider()]
        self.backup = SyntheticProvider()
        self.last_error: str | None = None
        self.errors: dict[str, str] = {}
        self._down_until: dict[str, float] = {}

    @property
    def name(self) -> str:
        return "nasdaq -> yahoo -> synthetic"

    def _try(self, method: str, *args):
        errs = []
        for p in self.live:
            if time.time() < self._down_until.get(p.name, 0):
                errs.append(f"{p.name}: cooling down after {self.errors.get(p.name)}")
                continue
            try:
                out = getattr(p, method)(*args)
                if method == "quote" and (out.price is None or math.isnan(out.price)):
                    raise ProviderError("price missing")
                self.errors.pop(p.name, None)
                self.last_error = "; ".join(errs) or None
                return out
            except Exception as e:  # noqa: BLE001
                msg = f"{type(e).__name__}: {e}"
                self.errors[p.name] = msg
                self._down_until[p.name] = time.time() + self.COOLDOWN_S
                errs.append(f"{p.name}: {msg}")
        self.last_error = "; ".join(errs)
        return getattr(self.backup, method)(*args)

    def quote(self, symbol: str) -> Quote:
        return self._try("quote", symbol)

    def history(self, symbol: str, days: int = 365) -> pd.DataFrame:
        return self._try("history", symbol, days)


_provider = None


def get_provider():
    global _provider
    if _provider is None:
        _provider = {"synthetic": SyntheticProvider, "yahoo": YahooProvider}.get(settings.market_provider, FallbackProvider)()
    return _provider
