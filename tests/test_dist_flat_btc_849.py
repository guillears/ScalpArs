"""🫥 DECISION_LOG 849 — DIST_FLAT_BTC: no DISTRIBUTION short when BTC's 1h ADX ≤ 20 and ETH is ≤ −0.5 % over 24 h. Pure rule and indicators, the REAL judge
(study rows), the hourly cache, config / JSON / UI, today's-stack read, the alert scout. No network."""
import asyncio
import json
import os
import sys
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), ROOT]
import tests.test_distribution_short as TD    # noqa: E402
from services import distribution as D        # noqa: E402
import scout_dist_flat_btc_849 as S           # noqa: E402
import today_stack_723 as TS                  # noqa: E402

HR = 3_600_000
ON = NS(distribution_flat_btc_block_enabled=True)


def bars(c, T, w=0.004):
    n, hc = len(c), T // HR * HR
    return [[hc - (n - i) * HR, x, x * (1 + w), x * (1 - w), x, 1.0] for i, x in enumerate(c)]


def test_rule_table():
    f = D.flat_btc_block
    for a, e, want in ((20.0, -0.5, True), (11.0, -3.0, True), (20.01, -3.0, False), (11.0, -0.49, False), (11.0, 2.0, False)):
        assert f(a, e, ON)[0] is want, (a, e)
    assert "ADX 11.0 ≤ 20" in f(11.0, -3.0, ON)[2] and "-3.00 % over 24 h (≤ -0.5 %)" in f(11.0, -3.0, ON)[2]
    for th in (NS(), NS(distribution_flat_btc_block_enabled=False), NS(distribution_flat_btc_block_enabled="yes")):
        assert f(5.0, -9.0, th) == (False, False, "")
    for a, e in ((None, -3.0), (11.0, None), (float("nan"), -3.0), ("x", object())):
        assert f(a, e, ON)[:2] == (False, True)                                # unreadable never blocks, counted
    own = NS(distribution_flat_btc_block_enabled=True, distribution_flat_btc_adx1h_max=30.0, distribution_flat_btc_eth24h_max_pct=0.0)
    assert f(25.0, 0.0, own)[0] is True


def test_adx_is_the_studys_and_reads_closed_hours_only():
    T = 490_000 * HR + 15 * 60_000
    rng = np.random.default_rng(849)
    for _ in range(5):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, 400)))
        h, l = c * (1 + rng.uniform(0, .006, 400)), c * (1 - rng.uniform(0, .006, 400))
        rows = [[T // HR * HR - (400 - i) * HR, c[i], h[i], l[i], c[i], 1.0] for i in range(400)]
        H, L, C = pd.Series(h), pd.Series(l), pd.Series(c)
        tr = pd.concat([H - L, (H - C.shift()).abs(), (L - C.shift()).abs()], axis=1).max(axis=1)
        pm, mm = H.diff(), -L.diff()
        e = lambda x: x.ewm(alpha=1 / 14, adjust=False).mean()
        pi, mi = 100 * e(pm.where((pm > mm) & (pm > 0), 0)) / e(tr), 100 * e(mm.where((mm > pm) & (mm > 0), 0)) / e(tr)
        want = e(100 * (pi - mi).abs() / (pi + mi)).iloc[-1]
        assert D.btc_adx1h(rows, T) == pytest.approx(want, rel=1e-9)
        assert D.btc_adx1h(rows + [[T // HR * HR, 1, 999, 1, 500, 1.0]], T) == pytest.approx(want, rel=1e-9)   # the running hour never counts
    assert D.btc_adx1h(rows[:-1], T) is None and D.btc_adx1h(rows[:50] + rows[51:], T) is None and D.btc_adx1h(rows[-99:], T) is None   # late · gap · short
    assert D.btc_adx1h(None, T) is None and D.btc_adx1h([["x"]], T) is None
    r = bars([100.0] + [90.0] * 23 + [97.0], T)
    assert D.eth_ret24h(r, T) == pytest.approx(-3.0) and D.eth_ret24h(r[1:], T) is None and D.eth_ret24h(r + [[T // HR * HR, 1, 1, 1, 50.0, 1]], T) == pytest.approx(-3.0)


def _judge(market=None, **th_kw):
    from services.trading_engine import TradingEngine as E
    mp = pytest.MonkeyPatch()
    try:
        if market is not None:
            async def m(self, T):
                return market
            mp.setattr(E, "_dist_market_1h", m)
        return TD._run(mp, k=0, th_kw=th_kw)
    finally:
        mp.undo()


SW = dict(distribution_flat_btc_block_enabled=True)


def test_engine_blocks_counts_journals_and_stamps():
    e, opens, sig, calls, _ = _judge()                                         # switch absent → no read, trades
    assert len(opens) == 1 and opens[0]["entry_dist_btc_adx1h"] is None and not [c for c in calls if c[0] in ("BTCUSDT", "ETHUSDT")]
    e, opens, sig, *_ = _judge((12.0, -1.0), **SW)
    assert opens == [] and sig[0].status == "BLOCKED" and sig[0].block == "DIST_FLAT_BTC" and e.blocks.count("DIST_FLAT_BTC") == 1
    assert sig[0].tp_pct and sig[0].sl_pct and sig[0].decision_price and "ADX 12.0" in sig[0].reason
    e, opens, sig, *_ = _judge((31.234567, -1.0), **SW)
    assert len(opens) == 1 and opens[0]["entry_dist_btc_adx1h"] == 31.2346 and opens[0]["entry_dist_eth_ret24h"] == -1.0 and e.blocks == []
    e, opens, sig, *_ = _judge((None, -1.0), **SW)
    assert len(opens) == 1 and e.blocks == ["DIST_FLAT_BTC_UNREAD"]                # fail-open, counted
    e, opens, sig, *_ = _judge((12.0, -1.0), distribution_rsi1h_min=99.0, **SW)
    assert sig[0].block == "DIST_RSI1H"                                         # judged after the other rules


def test_market_read_once_an_hour_and_retried(monkeypatch):
    import services.trading_engine as TE
    T, calls, fail = 490_000 * HR + 15 * 60_000, [], {"ETHUSDT"}

    async def kl(sym, iv, n, end_ms=None, spot=False):
        calls.append((sym, iv, n, end_ms))
        if sym in fail:
            raise RuntimeError("x")
        c = [100.0 + (i % 7) * 0.3 for i in range(n)] if sym == "BTCUSDT" else [100.0] * (n - 1) + [98.0]
        return bars(c, end_ms + 1)
    monkeypatch.setattr(TE.binance_service, "fetch_exh_klines", kl)
    monkeypatch.setattr(TE, "_bs_ban_active", lambda: False)
    e = TE.TradingEngine.__new__(TE.TradingEngine)
    go = lambda t: asyncio.run(e._dist_market_1h(t))
    a, r = go(T)
    assert a is not None and r is None and sorted(c[0] for c in calls) == ["BTCUSDT", "ETHUSDT"] and {c[3] for c in calls} == {T // HR * HR - 1}
    fail.clear()
    assert go(T + 60_000) == (a, pytest.approx(-2.0)) and len(calls) == 4          # retried
    assert go(T + 30 * 60_000)[0] == a and len(calls) == 4                         # cached for the hour
    go(T + HR)
    assert len(calls) == 6                                                      # a new hour reads again
    monkeypatch.setattr(TE, "_bs_ban_active", lambda: True)
    assert go(T + 2 * HR) == (None, None) and len(calls) == 6


def test_config_json_ui_wiring():
    import config as C
    import models
    import scripts.observe_registry as OR
    from services import sleeve_status as SS
    mf = C.SignalThresholds.model_fields
    t = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    ks = ("distribution_flat_btc_block_enabled", "distribution_flat_btc_adx1h_max", "distribution_flat_btc_eth24h_max_pct")
    assert [mf[k].default for k in ks] == [False, 20.0, -0.5] and [t[k] for k in ks] == [True, 20.0, -0.5]
    th = C.trading_config.thresholds
    assert D.distribution_config_errors(th, 20.0) == []
    errs = " | ".join(D.distribution_config_errors(NS(**dict(th.model_dump(), **{ks[0]: "yes", ks[1]: 0, ks[2]: 3})), 20.0))
    assert all(k in errs for k in ks)
    html = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
    for i in ("config-dist-flat-btc-enabled", "config-dist-flat-btc-adx", "config-dist-flat-btc-eth"):
        assert html.count(f'id="{i}"') == 1, i
    assert html.count("'config-dist-flat-btc-enabled'") == 2 and ", 'distribution_flat_btc_adx1h_max', 20.0]" in html and ", 'distribution_flat_btc_eth24h_max_pct', -0.5]" in html
    assert "BTC flat, ETH slipping (DL 849)" in html and {"DIST_FLAT_BTC", "DIST_FLAT_BTC_UNREAD"} <= set(SS.DIST_REASON)
    assert all(r[4] == "OK" for r in OR.status(t) if "dist" in r[0])
    assert "scout_dist_flat_btc_849" in open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()
    db = open(os.path.join(ROOT, "database.py"), encoding="utf-8").read()
    for c in ("entry_dist_btc_adx1h", "entry_dist_eth_ret24h"):
        assert c in models.Order.__table__.columns and f"'{c}'" in db


def test_the_fill_keeps_both_stamps(monkeypatch):
    now_ms = int(pd.Timestamp.utcnow().value // 10**6)
    r, *_ = TD._e2e(monkeypatch, entry_dist_btc_adx1h=31.2, entry_dist_eth_ret24h=-0.4, distribution_short=True, distribution_bar_close_ms=now_ms,
                    entry_dist_tp_pct=8.0, entry_dist_sl_pct=3.0)
    assert (r.entry_dist_btc_adx1h, r.entry_dist_eth_ret24h) == (31.2, -0.4)


def test_today_stack_applies_it(tmp_path):
    import scout_dist_thin_crash_724 as T7
    import scout_distribution_586 as DS
    for c in ("entry_dist_btc_adx1h", "entry_dist_eth_ret24h"):
        assert c in DS.COLS and c in T7.COLS
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps(dict(thresholds=dict(distribution_rsi1h_min=74.07, distribution_flat_btc_block_enabled=True))))
    a = pd.DataFrame(dict(o=pd.to_datetime(["2026-12-28 10:15:20"] * 3), pair=["A", "B", "C"], entry_funding_rate=[0.0] * 3, entry_dist_rsi1h=[80.0] * 3,
                          entry_dist_btc_adx1h=[15.0, 40.0, None], entry_dist_eth_ret24h=[-1.0, -1.0, None], net=[1.0] * 3))
    k, b, _ = TS.dist_today_stack(a, [], str(cfg))
    assert list(k.pair) == ["B", "C"] and [(p, c) for p, _, c in b] == [("A", "DIST_FLAT_BTC")]      # no stamp, no reader → kept
    seen = []
    k, b, _ = TS.dist_today_stack(a, [], str(cfg), mkt1h=lambda t: seen.append(t) or (10.0, -2.0))
    assert list(k.pair) == ["B"] and seen == [int(pd.Timestamp("2026-12-28 10:15").value // 10**6)]


def test_a_failed_kline_read_holds_the_gate_scouts(monkeypatch):
    import scout_long_stop4 as LS
    import scout_distribution_586 as DS
    monkeypatch.setattr(LS, "fapi_klines", lambda *a, **k: None)                 # cooldown / budget halt
    with pytest.raises(RuntimeError, match="unreadable"):
        TS.mkt1h_reader()(490_000 * HR)
    monkeypatch.setattr(LS, "fapi_klines", lambda s, iv, st, n, *a, **k: bars([100.0 + i % 5 for i in range(n)], st + n * HR))
    a, e = TS.mkt1h_reader()(490_000 * HR)
    assert a > 0 and e is not None
    src = open(DS.__file__, encoding="utf-8").read()
    i = src.index("srows, k, blocked, unread = today_stack_rows(")
    assert src.rindex("try:", 0, i) > i - 200 and src.index("srows, k, blocked, unread = None", i) < i + 400        # an error → HOLD, nothing frozen


def test_scout_gate_freezes_once(tmp_path):
    j = lambda n: pd.DataFrame([dict(e="DISTRIBUTION", pair=f"C{i}USDT", dist_signal_at=f"2026-12-{28 + i // 4} {i % 4:02d}:00:00", dist_status="BLOCKED",
                                     dist_block="DIST_FLAT_BTC", dist_decision_price=1.0, dist_tp_pct=7.0, dist_sl_pct=3.0, dist_atr_pct=2.0, dist_q5_usd=1e6,
                                     dist_rsi1h=80.0) for i in range(n)])
    pr = lambda net: (lambda *a, **k: (net, "TP"))
    kw = dict(frame=pd.DataFrame(dict(notional_value=[1000.0])), floor_ms=0, state_path=str(tmp_path / "s.json"), cache_path=None)
    assert "4/5" in S.report(journal=j(4), pricer=pr(2.0), **kw)
    assert "REVERT" in S.report(journal=j(5), pricer=pr(2.0), **kw)
    assert "FROZEN" in S.report(journal=j(7), pricer=pr(-2.0), **kw) and S.gate([("d", -1.0)] * 5)[0] == "KEEP"
    assert "NOT EVALUABLE" in S.report(journal=j(1), frame=kw["frame"], floor_ms=None, state_path=None)
