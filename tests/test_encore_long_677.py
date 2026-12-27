"""🔁💰 DECISION_LOG 677 — ENCORE_LONG: pure rules, the setup ledger / triggers / orders through the real engine pass, both exit chains, size, config, surfaces."""
import asyncio
import datetime as dt
import json
import os
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import services.encore as X            # noqa: E402

MIN, M5, HR, DAYMS = 60_000, 300_000, 3_600_000, 86_400_000
T0 = int(dt.datetime(2026, 12, 3, 12, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
TK = 0.00045


def _th(**kw):
    base = {**{X.FIELDS[k]: v for k, v in X.DEFAULTS.items()}, 'encore_oi_exit_drop_pct': 8.0}   # the exit armed for its own tests; live it is OFF (0)
    return type("T", (), dict(base, encore_long_enabled=True, encore_include_refused=True, **kw))()


def bar(t, o, h=None, lo=None, c=None):
    c = o if c is None else c
    return (t, o, max(o, c) if h is None else h, min(o, c) if lo is None else lo, c)


# ── ① pure rules ──────────────────────────────────────────────────────────────

def test_touch_walk_matches_the_watch_line_ruler():
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import scout_ht_encore_668 as S
    hi, lo = X.touch_levels(100.0)
    assert hi == pytest.approx(100.0 * (100 + 6 + 0.05) / (100 - 0.02) * 1.0005) and lo == pytest.approx(S.net_px(100.0, -4))
    up = [bar(T0 + i * MIN, 100.0) for i in range(5)] + [bar(T0 + 5 * MIN, 100, 107, 99, 106)]
    assert X.walk_touch(up, T0, 100.0) == (X.WAIT_UP, T0 + 5 * MIN) and S.ht_touch([list(b) + [1] for b in up], T0, 100.0)[0] == "TP"
    assert X.walk_touch([bar(T0, 100, 108, 95, 106)], T0, 100.0)[0] == X.E_STOP              # stop first inside a bar
    assert X.walk_touch(up[:3], T0, 100.0) == (X.WAIT_TOUCH, None)
    assert X.walk_touch([bar(T0 + (1440 - 1) * MIN, 100.0)], T0, 100.0) == (X.E_TIME, None)


def test_up_trigger_is_a_finished_5m_close_after_5_minutes_within_24h():
    th = _th()
    mk = lambda i0, px, n=30: [bar(T0 + i * MIN, 107.0 if i < i0 else px) for i in range(1, n)]
    s, u = X.walk_up(mk(12, 110.5), T0, 100.0, th)
    assert s == "UP" and u % M5 == 0 and u == T0 + 15 * MIN                                  # the candle closing at :15, decided at its close
    assert X.walk_up([bar(T0 + i * MIN, 111.0) for i in range(1, 5)], T0, 100.0, th) == (X.WAIT_UP, None)   # the first 4 bars after the touch never trigger
    assert X.walk_up([bar(T0 + 9 * MIN, 109, 115, 108, 109.9)], T0, 100.0, th)[0] == X.WAIT_UP              # a wick does not
    assert X.walk_up([bar(T0 + 1440 * MIN, 120.0)], T0, 100.0, th) == (X.E_NO_UP, None)
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import scout_ht_encore_668 as S
    b = [[T0 - i * MIN, 100, 100, 100, 100, 1] for i in range(5, -1, -1)] + [list(x) + [1] for x in mk(12, 110.5)]
    assert S.triggers(b, 100.0, T0)["UP10"] == u                                             # the watch line and the sleeve buy the same minute


def k5(T, n=2016, q=1e6, share=0.52, last24=None, close=110.0):
    out = []
    for i in range(n):
        t = T - (n - i) * M5
        v = (last24 if (last24 is not None and t >= T - DAYMS) else q)
        out.append([t, "1", "1", "1", str(close), "1", t + M5 - 1, str(v), 5, "0", str(v * share), "0"])
    return out


def test_features_and_decide():
    th = _th()
    f = X.features(k5(T0, q=5e5), T0)
    assert f['vol24'] == pytest.approx(288 * 5e5) and f['taker24'] == pytest.approx(.52) and f['vol24_7d'] == pytest.approx(1.0) and f['close'] == 110.0
    assert X.decide(f, th)[0] is True
    assert X.decide(X.features(k5(T0, q=4e5), T0), th)[1] == X.B_VOL                          # $115M
    ch = X.features(k5(T0, q=3e5, last24=1e6, share=.50), T0)                                  # 24 h volume 2.1 × its week, buys 50.0 %
    assert ch['vol24_7d'] > 1.613 and X.decide(ch, th)[1] == X.B_CHURN
    assert X.decide(X.features(k5(T0, q=3e5, last24=1e6, share=.51), T0), th)[0] is True       # buyers in control: no skip
    assert X.decide(X.features(k5(T0, q=1e6, share=.45), T0), th)[0] is True                   # no volume surge: no skip
    assert X.decide(ch, _th(encore_churn_taker_max=0.0))[0] is True                            # the skip rule switched off
    for bad in ({}, None, X.features(k5(T0)[:-20], T0), X.features(None, T0)):
        assert X.decide(bad, th)[1] == X.B_NO_DATA                                             # fail-closed


def h1(T, n=17, rng=2.0):
    e = T // HR * HR
    return [[e - (n - i) * HR, 100, 100 + rng / 2, 100 - rng / 2, 100, 1] for i in range(n)]


def test_atr1h_closed_hours_only_and_gaps():
    T = T0 + 20 * MIN
    assert X.atr1h(h1(T), T) == pytest.approx(2.0)
    assert X.atr1h(h1(T) + [[T0, 100, 200, 100, 150, 1]], T) == pytest.approx(2.0)            # the running hour is not read
    assert X.atr1h(h1(T, 14), T) is None
    g = h1(T)
    del g[-5]
    assert X.atr1h(g, T) is None and X.atr1h(h1(T - 5 * HR), T) is None and X.atr1h(None, T) is None


def oi(now, o4, o1):
    return [dict(timestamp=now - i * M5, sumOpenInterest=str(o1 if i == 0 else o4)) for i in range(60)]


def test_open_interest_rule():
    th = _th()
    assert X.oi_drop_pct(oi(T0, 100, 91), T0) == pytest.approx(-9.0) and X.oi_exit(-9.0, th) and X.oi_exit(-8.0, th) and not X.oi_exit(-7.9, th)
    assert X.oi_drop_pct([], T0) is None and X.oi_drop_pct(oi(T0, 100, 90)[:20], T0) is None and X.oi_drop_pct(oi(T0 - HR, 100, 90), T0) is None
    assert not X.oi_exit(None, th) and not X.oi_exit(-50.0, _th(encore_oi_exit_drop_pct=0.0))
    fee = 0.00045 * 100
    net = lambda px: ((px - 100) - fee - px * TK) / 100 * 100
    assert X.oi_armed(100.0, 1.0, fee, net(201.0), TK, th) and not X.oi_armed(100.0, 1.0, fee, net(199.0), TK, th)


def test_exit_stop_trail_oi_time_and_order():
    th, fee = _th(), 0.045
    net = lambda px: ((px - 100) - fee - px * TK)
    ex = lambda px, pk, atr=4.0, held=10, oi_=False, **k: X.encore_exit_for(100.0, px, 1.0, fee, net(px), net(pk), held, _th(**k) if k else th, atr=atr, oi_exit=oi_, taker_rate=TK)
    assert X.peak_price(100.0, 1.0, fee, net(150.0), TK) == pytest.approx(150.0) and X.peak_price(100.0, 1.0, fee, 0.0, TK) == 100.0
    assert ex(90.2, 100.0, atr=40.0)[0] is False and ex(90.0, 100.0, atr=40.0)[:2] == (True, X.R_STOP)   # −10 NET of fees
    assert ex(130.1, 150.0)[0] is False and ex(129.9, 150.0)[:2] == (True, X.R_TRAIL)           # 150 − 5 × 4 = 130
    assert ex(129.9, 150.0, atr=8.0)[0] is False                                                # a wider ATR widens the line again
    assert ex(129.9, 150.0, atr=None)[0] is False                                               # no ATR → the stop alone
    assert ex(160.0, 160.0, oi_=True)[:2] == (True, X.R_OI)
    assert ex(120.0, 121.0, held=120 * 60 + 1)[:2] == (True, X.R_TIME) and ex(120.0, 121.0, held=119 * 60)[0] is False
    assert ex(89.0, 150.0, oi_=True)[1] == X.R_STOP
    assert X.encore_exit_for(100.0, 99.0, 1.0, fee, "x", None, 1, th)[0] is False


def test_params_and_config_errors():
    p = X.encore_params(_th(encore_stop_pct=50.0, encore_invest_mult=5, encore_atr_trail_mult="x"))
    assert (p['stop'], p['invest'], p['atr_k']) == (10.0, 0.5, 5.0)                             # a bad value never widens the rule
    import services.trading_engine as TE
    th = TE.config.trading_config.thresholds
    assert X.encore_config_errors(th) == []
    assert any("encore_stop_pct" in e for e in X.encore_config_errors(_th(encore_stop_pct=20.0)))
    assert X.refused_lines_ok("WILLY_FAILED_SPIKE+WILLY_HT_NEAR_HIGH") and not X.refused_lines_ok("WILLY_FAILED_SPIKE+FUNDING_GUARD") and not X.refused_lines_ok("")


def test_revert_gate_is_alert_text_only():
    f = lambda v: [(dt.datetime(2026, 12, 1) + dt.timedelta(hours=i), x) for i, x in enumerate(v)]
    assert X.revert_gate([])[0] == "COLLECTING" and X.revert_gate(f([1] * 14))[0] == "COLLECTING"
    assert X.revert_gate(f([1] * 15))[0] == "KEEP" and X.revert_gate(f([-1] * 15))[0] == "REVIEW"
    assert X.revert_gate(f([-10] * 7))[0] == "REVIEW" and "Σ ≤ -60" in X.revert_gate(f([-10] * 7))[1]
    assert X.revert_gate(f([1] * 15 + [-20] * 10))[0] == "KEEP"                                 # read once


# ── ② the engine pass on a real SQLite ledger ─────────────────────────────────

def _hold_db(mp):
    from tests.test_exhaustion_short import _hold_db as h
    return h(mp)


def _patch(mp, TE, **kw):
    th = TE.config.trading_config.thresholds
    for k, v in {**{X.FIELDS[k]: v for k, v in X.DEFAULTS.items()}, 'encore_long_enabled': True, 'encore_include_refused': True, **kw}.items():
        mp.setattr(th, k, v, raising=False)


class Net:
    """the exchange: 1m bars by function, 5m / 1h / OI canned."""

    def __init__(self, px, share=0.52, q=1e6, oi_rows=None):
        self.px, self.share, self.q, self.oi_rows, self.calls = px, share, q, oi_rows, []

    async def klines(self, pair, iv, limit, end_ms=None, spot=False):
        self.calls.append((iv, limit))
        e = (end_ms + 1)
        if iv == '1m':
            return [[t, *self.px(t), "1", t + MIN - 1, "1", 1, "0", "0", "0"] for t in range(e - limit * MIN, e, MIN)]
        if iv == '5m':
            return k5(e, n=limit, q=self.q, share=self.share, close=110.5)
        return h1(e)

    async def oi(self, pair, end_ms, limit=12):
        return self.oi_rows


def flat(p):
    return (str(p), str(p), str(p), str(p))


def run_pass(monkeypatch, setup, net, T, blocked=(), orders=(), now=None, th_kw=None, opens=True, passes=1):
    import models
    import services.trading_engine as TE
    from sqlalchemy import select
    _patch(monkeypatch, TE, **(th_kw or {}))
    monkeypatch.setattr(TE.binance_service, "fetch_exh_klines", net.klines)
    monkeypatch.setattr(TE.binance_service, "fetch_exh_open_interest", net.oi)
    monkeypatch.setattr(TE, "_bs_ban_active", lambda: False)

    async def fr(*a, **k):
        return 0.0001
    monkeypatch.setattr(TE.binance_service, "fetch_funding_rate", fr)
    monkeypatch.setattr(TE._leash_time, "time", lambda: (now if now is not None else T + 2000) / 1000.0)
    calls, blocks = [], []

    class _D(dt.datetime):
        @classmethod
        def utcnow(cls):
            return cls.utcfromtimestamp((T + 2300) / 1000)
    monkeypatch.setattr(TE, "datetime", _D)

    async def go():
        eng, SL = await _hold_db(monkeypatch)()
        async with SL() as s:
            for o in orders:
                s.add(models.Order(**o))
            for b in blocked:
                s.add(models.BlockedSignal(**b))
            for r in setup:
                s.add(models.EncoreSetup(**r))
            await s.commit()
        e = TE.TradingEngine(); e.is_running = True; e.is_paper_mode = True
        e._record_filter_block = lambda n, d, had_room=True: blocks.append(n)

        async def op(**kw):
            calls.append(kw)
            if not opens:
                e._frenzy_open_refusal = "bot slots full (4 open, max 4)"
                return None
            return type("O", (), dict(id=77))()
        e.open_position = op
        for i in range(passes):
            await e.encore_pass(T + i * M5 if passes > 1 else T)
        async with SL() as s:
            rows = (await s.execute(select(models.EncoreSetup))).scalars().all()
            od = (await s.execute(select(models.Order))).scalars().all()
        await eng.dispose()
        return e, rows, od
    e, rows, od = asyncio.run(go())
    return e, rows, od, calls, blocks


def ts(ms):
    return dt.datetime.utcfromtimestamp(ms / 1000)


def ht(opened, closed=None, reason="FRENZY_TP", pnl=6.0, pair="EVAAUSDT", **k):
    return dict(dict(pair=pair, direction="LONG", status="CLOSED" if closed else "OPEN", is_paper=True, entry_strategy="FRENZY_WILLY_HT", confidence="STRONG_BUY", entry_price=100.0,
                     quantity=1.0, investment=20.0, leverage=5, notional_value=100.0, entry_fee=0.045, opened_at=ts(opened), closed_at=ts(closed) if closed else None,
                     close_reason=reason if closed else None, pnl_percentage=pnl if closed else None, frenzy_willy_tp_target_pct=6.0), **k)


TOUCH, UPAT = T0 - 47 * MIN, T0                                    # HT sold at 11:13; the +10 % candle closes at 12:00


def path(t):
    return flat(107.0 if t < T0 - 2 * MIN else 110.5)


def test_real_sale_then_plus_10_opens_once(monkeypatch):
    e, rows, od, calls, blocks = run_pass(monkeypatch, [], Net(path), T0, orders=[ht(T0 - 75 * MIN, TOUCH)], passes=1)
    assert len(rows) == 1 and rows[0].kind == "REAL" and rows[0].status == "OPENED" and rows[0].order_id == 77 and rows[0].up_at == ts(T0)
    k = calls[0]
    assert len(calls) == 1 and k['encore_long'] is True and k['direction'] == "LONG" and k['encore_bar_close_ms'] == T0 and k['entry_enc_kind'] == "REAL"
    assert k['entry_enc_ht_price'] == 100.0 and k['entry_enc_atr1h'] == pytest.approx(2.0) and k['entry_enc_up_pct'] == pytest.approx(10.5) and k['entry_enc_touch_min'] == 47.0
    assert blocks == []


def test_second_pass_never_buys_the_same_setup_again(monkeypatch):
    e, rows, od, calls, _ = run_pass(monkeypatch, [], Net(path), T0, orders=[ht(T0 - 75 * MIN, TOUCH)], passes=3)
    assert len(calls) == 1 and len(rows) == 1


@pytest.mark.parametrize("o,why", [(ht(T0 - 75 * MIN, TOUCH, reason="STOP_LOSS", pnl=-4.1), "HT_NOT_TP"), (ht(T0 - 75 * MIN, TOUCH, reason="MANUAL", pnl=6.4), "HT_NOT_TP")])
def test_only_a_take_profit_sale_counts(monkeypatch, o, why):
    _, rows, _, calls, _ = run_pass(monkeypatch, [], Net(path), T0, orders=[o])
    assert calls == [] and rows[0].status == "ENDED" and rows[0].block == why


def test_a_tp_sale_that_paid_funding_still_counts_and_another_target_does_not(monkeypatch):
    _, rows, _, calls, _ = run_pass(monkeypatch, [], Net(path), T0, orders=[ht(T0 - 75 * MIN, TOUCH, pnl=4.6)])   # +6 sale, −1.4 funding folded in
    assert len(calls) == 1 and rows[0].status == "OPENED"
    _, rows, _, calls, _ = run_pass(pytest.MonkeyPatch(), [], Net(path), T0, orders=[ht(T0 - 75 * MIN, TOUCH, frenzy_willy_tp_target_pct=2.0)])
    assert calls == [] and rows[0].block == "HT_NOT_TP"


def test_two_refusals_in_one_second_and_the_lookback_edge_never_break_the_sync(monkeypatch):
    a, b = bl(T0 - 120 * MIN), bl(T0 - 120 * MIN)
    b["bar_at"] = ts(T0 - 125 * MIN)
    _, rows, _, calls, _ = run_pass(monkeypatch, [], Net(refused_path), T0, blocked=[a, b])
    assert len(rows) == 1 and len(calls) == 1
    edge = T0 + 2000 - 49 * HR + 700   # (look-back starts at +300 ms of that second, the old setup row is stamped at its start)
    assert edge % 1000 == 700                                                             # the same second as the look-back edge (now = T0 + 2.0 s)
    old = dict(pair="BULLAUSDT", kind="REFUSED", setup_at=ts(edge // 1000 * 1000), is_paper=True, entry_price=100.0, status="ENDED", block="NO_TOUCH_STOP")
    _, rows, _, calls, _ = run_pass(pytest.MonkeyPatch(), [old], Net(path), T0, blocked=[bl(edge)], orders=[ht(T0 - 75 * MIN, TOUCH)])
    assert len(calls) == 1 and len(rows) == 2                                                    # no duplicate insert, the real trigger still traded


def test_old_waiting_rows_are_ended_not_left(monkeypatch):
    old = dict(pair="OLDUSDT", kind="REFUSED", setup_at=ts(T0 - 60 * HR), is_paper=True, entry_price=100.0, status="WAIT_TOUCH")
    mid = dict(pair="MIDUSDT", kind="REFUSED", setup_at=ts(T0 - 40 * HR), is_paper=True, entry_price=100.0, status="WAIT_TOUCH")
    _, rows, _, calls, _ = run_pass(monkeypatch, [old, mid], Net(path), T0)
    assert calls == [] and {(r.pair, r.status, r.block) for r in rows} == {("OLDUSDT", "ENDED", "EXPIRED"), ("MIDUSDT", "ENDED", "EXPIRED")}


def test_a_paused_bot_opens_nothing_but_keeps_the_upkeep(monkeypatch):
    import services.trading_engine as TE
    orig = TE.TradingEngine.encore_pass

    async def paused(self, now_ms=None):
        self.is_running = False
        await orig(self, now_ms)
    monkeypatch.setattr(TE.TradingEngine, "encore_pass", paused)
    o = ht(T0 - 10 * HR, entry_strategy="ENCORE_LONG", encore_atr1h=9.0, peak_pnl=20.0, pair="OTHUSDT")
    _, rows, od, calls, _ = run_pass(monkeypatch, [], Net(path), T0, orders=[ht(T0 - 75 * MIN, TOUCH), o])
    assert calls == [] and rows == [] and [x.encore_atr1h for x in od if x.entry_strategy == "ENCORE_LONG"] == [pytest.approx(2.0)]


def test_a_failed_atr_read_keeps_the_last_one(monkeypatch):
    n = Net(path)

    async def none(*a, **k):
        return None
    n.klines = none
    e, _, od, _, _ = run_pass(monkeypatch, [], n, T0, orders=[ht(T0 - 10 * HR, entry_strategy="ENCORE_LONG", encore_atr1h=9.0, peak_pnl=20.0)])
    assert od[0].encore_atr1h == 9.0 and e.encore_rt(od[0].id) == (9.0, False)


def test_a_failed_ledger_write_is_retried_and_never_judged_twice(monkeypatch):
    import services.trading_engine as TE
    orig, n = TE.TradingEngine._encore_update, []

    async def flaky(self, rid, **v):
        n.append(v.get("status"))
        return False if len(n) == 1 else await orig(self, rid, **v)
    monkeypatch.setattr(TE.TradingEngine, "_encore_update", flaky)
    e, rows, _, calls, _ = run_pass(monkeypatch, [], Net(path), T0, orders=[ht(T0 - 75 * MIN, TOUCH)], passes=2)
    assert len(calls) == 1 and rows[0].status == "OPENED" and rows[0].order_id == 77 and not e._encore_todo


def test_the_refusal_text_of_the_encore_task_never_touches_the_shared_one(monkeypatch):
    import services.trading_engine as TE
    e = TE.TradingEngine()
    e._frenzy_open_refusal, e._depth_cap_last = "frenzy text", dict(pair="A")

    async def enc():
        TE._ENC_OPEN_CV.set({})
        e._frenzy_open_refusal = "encore text"; e._depth_cap_last = dict(pair="B", cap_action="FULL")
        return e._frenzy_open_refusal, e._depth_cap_for("B").get("cap_action")

    async def go():
        return await asyncio.create_task(enc())
    assert asyncio.run(go()) == ("encore text", "FULL")
    assert e._frenzy_open_refusal == "frenzy text" and e._depth_cap_last == dict(pair="A")


def test_restart_mid_wait_touch_reads_the_window_again(monkeypatch):
    r = dict(pair="BULLAUSDT", kind="REFUSED", setup_at=ts(T0 - 120 * MIN), is_paper=True, entry_price=100.0, status="WAIT_TOUCH")
    _, rows, _, calls, _ = run_pass(monkeypatch, [r], Net(refused_path), T0)                     # a fresh engine: no cursor
    assert len(calls) == 1 and rows[0].touch_at == ts(T0 - 90 * MIN)


def test_open_ht_waits(monkeypatch):
    _, rows, _, calls, _ = run_pass(monkeypatch, [], Net(path), T0, orders=[ht(T0 - 75 * MIN)])
    assert calls == [] and rows[0].status == "WAIT_TOUCH"


def bl(at, lines="WILLY_FAILED_SPIKE", price=99.9, pair="BULLAUSDT"):
    return dict(pair=pair, sleeve="FRENZY_WILLY_HT", direction="LONG", at=ts(at), bar_at=ts(at // M5 * M5), price=price, lines=lines, sole=True, is_paper=True)


def refused_path(t):
    m = (t - (T0 - 120 * MIN)) // MIN
    return flat(100.0) if m < 30 else flat(107.0) if m < 118 else flat(110.6)


def test_refused_setup_walks_touch_then_up(monkeypatch):
    _, rows, _, calls, _ = run_pass(monkeypatch, [], Net(refused_path), T0, blocked=[bl(T0 - 120 * MIN)])
    r = rows[0]
    assert r.kind == "REFUSED" and r.status == "OPENED" and r.touch_at == ts(T0 - 90 * MIN) and calls[0]['entry_enc_kind'] == "REFUSED"
    assert calls[0]['entry_enc_ht_price'] == pytest.approx(99.9 * 1.001)


def test_refused_kinds_off_and_foreign_lines(monkeypatch):
    _, rows, _, calls, _ = run_pass(monkeypatch, [], Net(refused_path), T0, blocked=[bl(T0 - 120 * MIN)], th_kw=dict(encore_include_refused=False))
    assert rows == [] and calls == []
    _, rows, _, calls, _ = run_pass(pytest.MonkeyPatch(), [], Net(refused_path), T0, blocked=[bl(T0 - 120 * MIN, lines="FUNDING_GUARD")])
    assert rows == [] and calls == []


def test_refused_setup_that_stopped_first(monkeypatch):
    _, rows, _, calls, _ = run_pass(monkeypatch, [], Net(lambda t: flat(95.0)), T0, blocked=[bl(T0 - 120 * MIN)])
    assert calls == [] and (rows[0].status, rows[0].block) == ("ENDED", "NO_TOUCH_STOP")


@pytest.mark.parametrize("net,code", [(Net(path, q=1e5), "ENC_VOL24_LOW"), (Net(path), None)])
def test_blocks_are_counted_and_journaled(monkeypatch, net, code):
    _, rows, _, calls, blocks = run_pass(monkeypatch, [], net, T0, orders=[ht(T0 - 75 * MIN, TOUCH)])
    assert (rows[0].block, rows[0].status) == ((code, "BLOCKED") if code else (None, "OPENED")) and blocks == ([code] if code else [])
    assert rows[0].vol24 and rows[0].taker24 == pytest.approx(.52) and rows[0].atr1h == pytest.approx(2.0)


def test_pair_held_and_late_and_book_full(monkeypatch):
    other = ht(T0 - 200 * MIN, entry_strategy="MOMENTUM")
    _, rows, _, calls, blocks = run_pass(monkeypatch, [], Net(path), T0, orders=[ht(T0 - 75 * MIN, TOUCH), other])
    assert calls == [] and rows[0].block == "ENC_PAIR_HELD" and blocks == ["ENC_PAIR_HELD"]
    _, rows, _, calls, blocks = run_pass(pytest.MonkeyPatch(), [], Net(path), T0, orders=[ht(T0 - 75 * MIN, TOUCH)], now=T0 + 61_000)
    assert calls == [] and (rows[0].status, rows[0].block) == ("REFUSED", "ENC_LATE")
    _, rows, _, calls, blocks = run_pass(pytest.MonkeyPatch(), [], Net(path), T0, orders=[ht(T0 - 75 * MIN, TOUCH)], opens=False)
    assert rows[0].status == "REFUSED" and rows[0].block is None and "bot slots full" in rows[0].reason and blocks == []


def test_unread_bars_never_decide(monkeypatch):
    n = Net(path)

    async def none(*a, **k):
        return None
    n.klines = none
    monkeypatch.setattr(asyncio, "sleep", (lambda f: (lambda s, *a: f(0)))(asyncio.sleep))
    _, rows, _, calls, _ = run_pass(monkeypatch, [], n, T0, orders=[ht(T0 - 75 * MIN, TOUCH)])
    assert calls == [] and rows[0].status == "WAIT_UP"


def test_sleeve_off_judges_nothing(monkeypatch):
    _, rows, _, calls, _ = run_pass(monkeypatch, [], Net(path), T0, orders=[ht(T0 - 75 * MIN, TOUCH)], th_kw=dict(encore_long_enabled=False))
    assert rows == [] and calls == []


def test_positions_refresh_atr_and_arm_the_oi_exit(monkeypatch):
    o = ht(T0 - 10 * HR, entry_strategy="ENCORE_LONG", encore_atr1h=9.0, peak_pnl=120.0)
    e, _, od, _, _ = run_pass(monkeypatch, [], Net(path, oi_rows=oi(T0, 100, 90)), T0, orders=[o], th_kw=dict(encore_long_enabled=False, encore_oi_exit_drop_pct=8.0))   # upkeep runs with the sleeve off
    assert od[0].encore_atr1h == pytest.approx(2.0) and e.encore_rt(od[0].id) == (pytest.approx(2.0), 'ENCORE_OI')   # 🫗 (689) the flag names its exit
    e, _, od, _, _ = run_pass(pytest.MonkeyPatch(), [], Net(path, oi_rows=oi(T0, 100, 90)), T0, orders=[dict(o, peak_pnl=40.0)])
    assert e.encore_rt(od[0].id)[1] is False                                                    # not armed below +100 %


def test_oi_exit_off_only_stamps_the_shadow(monkeypatch):
    import services.trading_engine as TE
    monkeypatch.setattr(TE.websocket_tracker, "get_tracker", lambda p: type("W", (), dict(last_price=210.0))())
    o = ht(T0 - 10 * HR, entry_strategy="ENCORE_LONG", encore_atr1h=9.0, peak_pnl=120.0)
    e, _, od, _, _ = run_pass(monkeypatch, [], Net(path, oi_rows=oi(T0, 100, 90)), T0, orders=[o])
    assert e.encore_rt(od[0].id)[1] is False                                                    # OFF: never closes
    assert od[0].encore_oi_shadow_at is not None and od[0].encore_oi_shadow_pnl == pytest.approx(110 - 0.045 - 210 * TK)
    e, _, od, _, _ = run_pass(pytest.MonkeyPatch(), [], Net(path, oi_rows=oi(T0, 100, 95)), T0, orders=[o])
    assert od[0].encore_oi_shadow_at is None


def test_rt_falls_back_to_the_row_after_a_restart():
    import services.trading_engine as TE
    e = TE.TradingEngine()
    assert e.encore_rt(5, dict(encore_atr1h=3.5)) == (3.5, False) and e.encore_rt(6, {}) == (None, False)


# ── ③ the real open path and both exit chains ────────────────────────────────

def test_open_position_size_stamps_backstop(monkeypatch):
    import services.trading_engine as TE
    from tests import test_willy_global_hold_switch as W
    _patch(monkeypatch, TE)
    r, blocks, rows, opened = W._e2e(monkeypatch, "ENCUSDT", encore_long=True, encore_bar_close_ms=int(time.time() * 1000), entry_enc_kind="REAL", entry_enc_ht_price=0.9,
                                     entry_enc_atr1h=0.05, entry_enc_vol24_usd=2e8, entry_enc_taker24=.51, entry_enc_vol24_7d=1.2, entry_enc_touch_min=30.0, entry_enc_up_pct=11.0,
                                     entry_enc_decision_price=1.0, entry_bull_pct=50.0)
    assert r is not None and r.entry_strategy == r.cell_multiplier_source == "ENCORE_LONG" and r.leverage == 5 and r.cell_multiplier == pytest.approx(0.5)
    assert (r.entry_enc_kind, r.entry_enc_atr1h, r.encore_atr1h, r.entry_enc_vol24_7d) == ("REAL", 0.05, 0.05, 1.2) and r.resting_tp_price is None
    assert r.backstop_pct == TE.order_backstop_pct(TE.config.trading_config.thresholds, "ENCORE_LONG", leverage=5) > 10.0
    c = TE._open_orders_cache["ENCUSDT"][-1]
    assert c['encore_atr1h'] == 0.05 and c['stop_loss'] == -10.0


def test_open_position_late_is_refused(monkeypatch):
    import services.trading_engine as TE
    from tests import test_willy_global_hold_switch as W
    _patch(monkeypatch, TE)
    r, blocks, *_ = W._e2e(monkeypatch, "ENCUSDT", encore_long=True, encore_bar_close_ms=int(time.time() * 1000) - 61_000, entry_bull_pct=50.0)
    assert r is None and "ENC_LATE" in blocks


@pytest.mark.parametrize("price,peak,held,atr,oi_,want", [(0.899, 0.0, 10, 0.5, False, "STOP_LOSS"), (1.29, 49.8, 10, 0.04, False, "ENCORE_TRAIL"), (1.31, 49.8, 10, 0.04, False, None),
                                                           (1.31, 49.8, 10, 0.04, True, "ENCORE_OI"), (1.05, 6.0, 120 * 60 + 1, 0.5, False, "MAX_HOLD_TIME")])
def test_realtime_exit(monkeypatch, price, peak, held, atr, oi_, want):
    import models
    import services.trading_engine as TE
    _patch(monkeypatch, TE)
    closed = []

    async def go():
        eng, SL = await _hold_db(monkeypatch)()
        opened = dt.datetime.utcnow() - dt.timedelta(minutes=held)
        async with SL() as s:
            o = models.Order(pair="ENXUSDT", direction="LONG", status="OPEN", is_paper=True, entry_strategy="ENCORE_LONG", confidence="STRONG_BUY", entry_price=1.0, quantity=100.0,
                             investment=20.0, leverage=5, notional_value=100.0, entry_fee=0.045, opened_at=opened)
            s.add(o); await s.commit(); oid = o.id
        e = TE.TradingEngine(); e.is_running = True; e.is_paper_mode = True
        e._encore_mem = {oid: dict(atr=atr, oi=oi_)}

        async def cp(db, order, px, reason):
            closed.append(reason); order.status = "CLOSED"; return order
        e.close_position = cp
        TE._open_orders_cache["ENXUSDT"] = [dict(id=oid, direction="LONG", entry_price=1.0, quantity=100.0, entry_fee=0.045, stop_loss=-10.0, entry_strategy="ENCORE_LONG",
                                                 opened_at=opened, peak_pnl=peak, trough_pnl=0.0, confidence="STRONG_BUY")]
        await e.check_realtime_stop_loss("ENXUSDT", price)
        await eng.dispose()
    asyncio.run(go())
    assert closed == ([want] if want else [])


@pytest.mark.parametrize("price,peak,held,want", [(0.89, 0.0, 10, "STOP_LOSS"), (1.29, 49.8, 10, "ENCORE_TRAIL"), (1.31, 49.8, 10, None), (1.45, 49.8, 25 * 60, None),
                                                   (1.45, 49.8, 120 * 60 + 2, "MAX_HOLD_TIME")])
def test_monitor_exit_chain(monkeypatch, price, peak, held, want):
    """the REAL update_open_positions with the row's OWN ATR (a fresh engine = after a restart); 25 h is inside the 5-day hold (never the global cap)."""
    import models
    import services.trading_engine as TE
    from types import SimpleNamespace as NS
    _patch(monkeypatch, TE)
    closed = []

    async def px(pair):
        return price
    monkeypatch.setattr(TE.binance_service, "get_current_price", px)
    monkeypatch.setattr(TE.websocket_tracker, "pair_silence_seconds", lambda p: 1.0)
    monkeypatch.setattr(TE.websocket_tracker, "get_tracker", lambda p: NS(last_price=price))
    monkeypatch.setattr(TE.websocket_tracker, "get_high_low", lambda p: (None, None))
    monkeypatch.setattr(TE.websocket_tracker, "update_price", lambda *a, **k: None)

    async def go():
        eng, SL = await _hold_db(monkeypatch)()
        async with SL() as s:
            s.add(models.Order(pair="ENMUSDT", direction="LONG", status="OPEN", is_paper=True, entry_strategy="ENCORE_LONG", confidence="STRONG_BUY", entry_price=1.0, quantity=100.0,
                               investment=20.0, leverage=5, notional_value=100.0, entry_fee=0.045, opened_at=dt.datetime.utcnow() - dt.timedelta(minutes=held),
                               encore_atr1h=0.04, peak_pnl=peak, trough_pnl=0.0, current_tp_level=1))
            await s.commit()
        e = TE.TradingEngine(); e.is_running = True; e.is_paper_mode = True

        async def cp(db, order, px_, reason):
            closed.append(reason); order.status = "CLOSED"; return order
        e.close_position = cp
        async with SL() as db:
            await e.update_open_positions(db)
        await eng.dispose()
    asyncio.run(go())
    assert [c.split(" ")[0] for c in closed] == ([want] if want else [])


# ── ④ config, surfaces, contracts ─────────────────────────────────────────────

def test_config_defaults_json_and_ui():
    import config as C
    f = type(C.trading_config.thresholds).model_fields
    js = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    html = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
    assert f["encore_long_enabled"].default is False and js["encore_long_enabled"] is True and js["encore_include_refused"] is True
    for k, d in X.DEFAULTS.items():
        assert f[X.FIELDS[k]].default == d == js[X.FIELDS[k]], k
        assert html.count(f"'{X.FIELDS[k]}', ") == 1, k                                        # one list → load + save
    assert js["encore_oi_exit_drop_pct"] == 0.0 and js["encore_invest_mult"] == 0.5 and "invest ?? 0.2}" not in html.split("ENCORE_NUM_FIELDS", 1)[1][:3000] and "encore_invest_mult ?? 0.5}" in html and "e.invest ?? 0.5}" in html and js["encore_lev_mult"] == 0.25
    ids = [m for m in ("enabled", "refused", "up", "min-vol", "churn-taker", "churn-vol", "stop", "atr", "oi-gain", "oi-drop", "max-hold", "invest-mult", "lev-mult")]
    for m in ids:
        assert html.count(f'id="config-enc-{m}"') == 1, m
    assert "encore_long_enabled: document.getElementById('config-enc-enabled')?.checked ?? false" in html and "config.thresholds.encore_long_enabled === true" in html
    assert html.count("ENCORE_NUM_FIELDS") == 3 and "ENCORE_LONG (DECISION_LOG 677" in html and "m.encore_enabled === undefined" in html


def test_main_surfaces():
    m = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
    for s in ("e=\"ENCORE\"", "return 'Encore-Long'", "await _encore_reset_state(db, is_paper)", "async def encore_loop():", "_encore_task = asyncio.create_task(encore_loop())",
              "_enc_cfg_errors(new_config.thresholds, _sb_lev)", "'ENCORE_LONG': ('encore_long_enabled',)", "(\"ENCORE_LONG\", \"🔁💰 ENCORE_LONG"):
        assert s in m, s
    assert m.count("await _encore_reset_state(db, is_paper)") == 2                              # ALL and LONG resets


def test_contracts():
    import services.trading_engine as TE
    th = TE.config.trading_config.thresholds
    assert TE.TradingEngine.stamp_class("entry_enc_vol24_7d") == "sleeve" and TE._ema13_cross_exit_applies("ENCORE_LONG") is False
    assert TE.bot_own_stop_pct(th, "ENCORE_LONG") == 10.0 and TE.pair_reason_stampable("ENC_CHURN") is False
    assert "ENCORE_LONG" not in TE.FRENZY_STRATEGIES
    eng = open(os.path.join(ROOT, "services", "trading_engine.py"), encoding="utf-8").read()
    assert "_fg_exempt = _fg_exempt or _enc" in eng                                             # spec: no funding guard on entry


def test_scout_reads_booked_fills_and_shadow():
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import pandas as pd
    import scout_encore_long_677 as S
    import observe_registry as OR
    f = pd.DataFrame([dict(opened_at="x", pair="A", entry_enc_kind=k, pnl_percentage=v, o=pd.Timestamp(T0 + i * DAYMS, unit="ms")) for i, (k, v) in enumerate([("REAL", 50.0), ("REFUSED", -10.0)])])
    bars = lambda p, a, z: [[t, 100.0 if t < a + HR else 70.0, 100.0, 70.0, 70.0, 1.0] for t in range(a, z, MIN)]
    f["o"] = f.o + pd.Timedelta(milliseconds=max(0, S.ERA_689_MS - T0))   # 🫗 (689) the alert counts fills from the DL 689 exit
    t = "\n".join(S.report(frame=f, dec=pd.DataFrame(dict(enc_status=["BLOCKED"], enc_block=["ENC_CHURN"])), now_ms=S.ERA_689_MS + 60 * DAYMS, bars_fn=bars))
    assert "COLLECTING" in t and "HT sold at +6: 1 · 100 % wins" in t and "refused by HT's filters: 1 · 0 % wins" in t and "ENC_CHURN 1" in t and "on the 2 finished fills" in t
    assert "0/15" in "\n".join(S.report(frame=f[:0], dec=pd.DataFrame(), now_ms=T0))
    cfg = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert all(cfg[k] == v for k, v in OR.BOOKED["scout_encore_long_677.py"].items())
    sc = open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()
    assert "scout_encore_long_677" in sc
    assert "== 'ENCORE_LONG': return None" in open(os.path.join(ROOT, "scripts", "screen_pool.py"), encoding="utf-8").read()


# ⏰ (DL 789) ENCORE_PRESETTLE watch line — frozen rule, fresh count, alert only
def _sc677():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import scout_encore_long_677 as S
    return S


def test_presettle_timing_and_rule_on_the_o_fill():
    import numpy as np
    S = _sc677()
    H = 3_600_000
    t00 = 1797638400000                                           # 2026-12-19 00:00 UTC settlement (−2 %)
    hist = [(t00 - 4 * H, -0.0113), (t00, -0.02), (t00 + H, -0.02)]
    fl, mn = S.presettle_timing("OUSDT", t00 - 5 * 60_000 + 7_000, lambda p, a, b: hist)
    assert abs(fl - (-1.13)) < 1e-9 and abs(mn - (5 - 7 / 60)) < 1e-9
    assert S.presettle_match(fl, mn)
    assert not S.presettle_match(-0.29, 5) and not S.presettle_match(-1.0, 31) and not S.presettle_match(float("nan"), 5)
    # a settlement older than 9 h is not "last funding"; no next settlement yet → NaN (pending)
    assert np.isnan(S.presettle_timing("X", t00, lambda p, a, b: [(t00 - 10 * H, -0.02)])[0])
    assert np.isnan(S.presettle_timing("X", t00 + 10, lambda p, a, b: hist[:2])[1])
    assert np.isnan(S.presettle_timing("X", t00, lambda p, a, b: 1 / 0)[1])       # a failed read never raises


def test_presettle_gate_states():
    S = _sc677()
    assert S.presettle_gate([-5.0] * 7, [3.0])[0] == "COLLECTING"
    assert S.presettle_gate([-5.0] * 8, [3.0])[0] == "FILTER_CANDIDATE"
    assert S.presettle_gate([-5.0] * 8, [-9.0])[0] == "RETIRE"            # below 0 but not below the rest
    assert S.presettle_gate([1.0] * 8, [3.0])[0] == "RETIRE"


def test_presettle_counts_fresh_fills_only():
    S = _sc677()
    import pandas as pd
    H = 3_600_000
    def ms(x):
        return pd.Timestamp(x, unit="ms")
    old = S.PS_FROM_MS - H                                          # the O fill era: excluded
    new = S.PS_FROM_MS + 10 * H
    f = pd.DataFrame(dict(o=[ms(old), ms(new), ms(new + H)], pair=["A", "B", "C"], pnl_percentage=[-8.0, -7.0, 4.0]))
    fund = lambda p, a, b: [(new - 3 * H, -0.01 if p == "B" else 0.0001), (new + 20 * 60_000, -0.02), (new + 2 * H, 0.0001)]
    out = S.presettle_lines(f, fund, cache={})[0]
    assert "COLLECTING" in out and "1/8" in out and "avg -7.00" in out and "avg +4.00" in out


def test_presettle_verdict_frozen_at_the_8th_match_and_cache_used():
    S = _sc677()
    import pandas as pd
    H = 3_600_000
    t = [S.PS_FROM_MS + i * 10 * H for i in range(11)]
    f = pd.DataFrame(dict(o=[pd.Timestamp(x, unit="ms") for x in t], pair=[f"P{i}" for i in range(11)],
                          pnl_percentage=[-5.0] * 8 + [50.0, 50.0, 2.0]))
    def fund(p, a, b):                                   # P0..P7 and P8..P9 match, P10 does not
        e = t[int(p[1:])]
        return [(e - H, -0.01 if p != "P10" else 0.001), (e + 10 * 60_000, -0.02)]
    c = {}
    out = S.presettle_lines(f, fund, cache=c)[0]
    assert "FILTER_CANDIDATE" in out and "+50" not in out       # matches 9–10 (+50) never move the frozen verdict
    assert len(c) == 8                                           # fills after the 8th match are not read
    out2 = S.presettle_lines(f, lambda p, a, b: 1 / 0, cache=c)[0]   # second run reads the cache only
    assert out2 == out
    assert S.presettle_timing("X", t[0], lambda p, a, b: [(t[0] + 7, -0.02)])[0] == -2.0   # a stamp a few ms late = the entry minute's own stamp
