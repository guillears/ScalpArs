"""🚫 DECISION_LOG 812 — the Live Terminal reads the Binance ban state as the dict it is: api light + BINANCE BAN line follow a real ban."""
import os
import time

from live_terminal import stream
from services import binance_service as bs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(monkeypatch, until):
    monkeypatch.setattr(bs, "_ban_until", until)
    out = stream._gather_bot_state()
    gate = [g for g in out["state"]["gates"] if g["name"] == "BINANCE BAN"]
    assert len(gate) == 1
    return out["health"], out["state"]["ban_active"], gate[0]["state"]


def test_no_ban_is_green(monkeypatch):
    h, active, gate = _read(monkeypatch, 0)
    assert h["api"] is True and h["ex"] is True and active is False and gate == "pass"


def test_a_real_ban_is_red_and_blocking(monkeypatch):
    h, active, gate = _read(monkeypatch, time.time() + 300)
    assert h["api"] is False and h["ex"] is False and active is True and gate == "block"


def test_an_expired_ban_is_green_again(monkeypatch):
    h, active, gate = _read(monkeypatch, time.time() - 5)
    assert h["api"] is True and active is False and gate == "pass"


def test_empty_performance_is_not_a_warning():
    src = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
    assert src.count('logger.info("[PERF] No closed orders found') == 1 and 'logger.warning("[PERF] No closed orders found' not in src
