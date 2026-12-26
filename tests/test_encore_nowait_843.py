"""⏳ (DECISION_LOG 843) ENCORE skips the same-pair re-entry wait only when the coin's last bot trade is an HT sale at its own target."""
import datetime as dt
import time

import pandas as pd
import pytest

import services.encore as X

HT = dict(entry_strategy="FRENZY_WILLY_HT", close_reason="FRENZY_TP", frenzy_willy_tp_target_pct=6.0, pnl=300.0)


def test_rule():
    ok = X.skips_reentry_wait
    assert ok("FRENZY_WILLY_HT", "FRENZY_TP", 6.0) and ok("FRENZY_WILLY_HT", "FRENZY_TP L1", 6.0)
    for a in (("FRENZY_WILLY_HT", "STOP_LOSS", 6.0), ("FRENZY_WILLY_HT", "MAX_HOLD_TIME", 6.0), ("FRENZY_WILLY_HT", "MANUAL", 6.0), ("FRENZY_WILLY_HT", None, 6.0),
              ("FRENZY_WILLY_HT", "FRENZY_TP", None), ("FRENZY_WILLY_HT", "FRENZY_TP", 1.25), ("FRENZY_WILLY", "FRENZY_TP", 6.0), ("ENCORE_LONG", "FRENZY_TP", 6.0),
              ("EXHAUSTION_SHORT", "FRENZY_TP", 6.0), (None, "FRENZY_TP", 6.0)):
        assert not ok(*a), a


def _open(monkeypatch, closes, encore=True):
    """the REAL open path (paper) after `closes` = [(minutes ago, order fields)] on the coin → (order, block codes)."""
    import models
    import services.trading_engine as TE
    from tests import test_willy_global_hold_switch as W
    from tests.test_encore_long_677 import _patch
    _patch(monkeypatch, TE)
    monkeypatch.setattr(TE.config.trading_config.investment, "cooldown_after_loss_minutes", 5)
    base = W._hold_db

    def seeded(mp, **k):
        async def go():
            eng, SL = await base(mp, **k)()
            async with SL() as s:
                for ago, f in closes:
                    now = dt.datetime.utcnow()
                    s.add(models.Order(**{**dict(pair="ENCUSDT", direction="LONG", status="CLOSED", is_paper=True, confidence="STRONG_BUY", entry_price=0.9, quantity=1.0,
                                                 investment=1.0, leverage=5, notional_value=5.0, opened_at=now - dt.timedelta(hours=2),
                                                 closed_at=now - dt.timedelta(minutes=ago)), **f}))
                await s.commit()
            return eng, SL
        return go
    monkeypatch.setattr(W, "_hold_db", seeded)
    kw = dict(encore_long=True, encore_bar_close_ms=int(time.time() * 1000), entry_enc_kind="REAL", entry_enc_ht_price=0.9, entry_enc_atr1h=0.05,
              entry_enc_decision_price=1.0) if encore else {}
    r, blocks, *_ = W._e2e(monkeypatch, "ENCUSDT", entry_bull_pct=50.0, **kw)
    return r, blocks


def test_encore_buys_right_after_hts_target(monkeypatch):
    r, blocks = _open(monkeypatch, [(4.8, HT)])                                     # SKYAI 2026-12-26: refused at 4.8 of 5 min before this rule
    assert r is not None and r.entry_strategy == "ENCORE_LONG" and "COOLDOWN" not in blocks and "ENC_COOLDOWN" not in blocks


@pytest.mark.parametrize("closes", [
    [(1, dict(HT, close_reason="STOP_LOSS", pnl=-200.0))],                          # an HT stop
    [(1, dict(HT, close_reason="MANUAL"))],                                         # HT closed by hand
    [(1, dict(entry_strategy="EXHAUSTION_SHORT", close_reason="FRENZY_TP", pnl=50.0))],
    [(4, HT), (1, dict(entry_strategy="ENCORE_LONG", close_reason="STOP_LOSS", pnl=-300.0))]])   # HT's sale is no longer the last trade
def test_every_other_last_close_still_waits(monkeypatch, closes):
    r, blocks = _open(monkeypatch, closes)
    assert r is None and "ENC_COOLDOWN" in blocks and "COOLDOWN" in blocks


def test_other_sleeves_still_wait_after_hts_target(monkeypatch):
    r, blocks = _open(monkeypatch, [(1, HT)], encore=False)
    assert r is None and "COOLDOWN" in blocks and "ENC_COOLDOWN" not in blocks


def test_live_reads_binance_before_an_order_that_skipped_the_wait(monkeypatch):
    """review: a close can be booked while coins are left on Binance → no manual close needed, the position is always read; left / unreadable = refused."""
    import asyncio
    import inspect
    from services.trading_engine import TradingEngine

    def go(held):
        e = object.__new__(TradingEngine)

        async def read(sym):
            if isinstance(held, Exception):
                raise held
            return held
        e._add_pos_read = read
        return asyncio.run(e._manual_leftover("ENCUSDT", "ENC/USDT:USDT", after_ht_tp=True))      # no database: it must not look for a manual close
    assert go((None, 0.0, None)) is None
    assert "still holds LONG 12" in go(("LONG", 12.0, 1.0)) and "HT's sale" in go(("LONG", 12.0, 1.0))
    assert "could not be read" in go(None) and "could not be checked" in go(TimeoutError())
    src = inspect.getsource(TradingEngine.open_position)
    a, b = src.index("_after_ht_tp = False"), src.index("recent_close, _after_ht_tp = None, True")
    assert a < src.index("if cooldown_minutes > 0:") < b < src.index("after_ht_tp=_after_ht_tp")


def test_scout_line():
    from tests.test_encore_long_677 import _sc677
    S = _sc677()
    t = pd.Timestamp("2026-12-27 10:00:00")
    ht = pd.DataFrame(dict(HT, pair=[f"C{i}USDT" for i in range(6)], closed_at=[str(t)] * 6))
    f = pd.DataFrame(dict(o=[t + pd.Timedelta(minutes=2)] * 5 + [t + pd.Timedelta(minutes=5)], pair=ht.pair, pnl_percentage=[-10.0, 1, 1, 1, 1, 99]))
    out = S.nowait_line(f, ht)
    assert "TELL THE OPERATOR" in out and "5/5" in out and "+99" not in out          # exactly 5 min later = the old rule would have bought too
    assert "COLLECTING" in S.nowait_line(f[:3], ht) and "0/5" in S.nowait_line(f, ht[:0]) and "0/5" in S.nowait_line(f, ht.assign(close_reason="STOP_LOSS"))
    assert "KEEP" in S.nowait_line(f.assign(pnl_percentage=1.0), ht)
