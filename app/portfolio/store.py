"""Tiny JSON-file portfolio store (swap for Postgres later without touching callers)."""
from __future__ import annotations

import json
import threading

from app.config import settings

DEFAULT = {
    "name": "Team Growth Portfolio",
    "holdings": [
        {"symbol": "AAPL", "shares": 40, "cost_basis": 190.0},
        {"symbol": "MSFT", "shares": 20, "cost_basis": 380.0},
        {"symbol": "NVDA", "shares": 60, "cost_basis": 95.0},
        {"symbol": "AMZN", "shares": 30, "cost_basis": 170.0},
        {"symbol": "GOOGL", "shares": 35, "cost_basis": 150.0},
    ],
}
_lock = threading.Lock()
PATH = settings.data_dir / "portfolio.json"


def load() -> dict:
    with _lock:
        if not PATH.exists():
            PATH.write_text(json.dumps(DEFAULT, indent=2))
        return json.loads(PATH.read_text())


def save(p: dict) -> dict:
    clean = {"name": p.get("name", "Portfolio"), "holdings": []}
    for h in p.get("holdings", []):
        sym = str(h["symbol"]).upper().strip()
        if not sym.isalnum() or len(sym) > 6:
            raise ValueError(f"bad symbol {sym!r}")
        clean["holdings"].append({"symbol": sym, "shares": float(h["shares"]),
                                  "cost_basis": float(h.get("cost_basis", 0))})
    with _lock:
        PATH.write_text(json.dumps(clean, indent=2))
    return clean
