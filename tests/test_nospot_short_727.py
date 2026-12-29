"""🚫🔭 NOSPOT_SHORT (DECISION_LOG 727 — operator-approved PAPER sleeve): the pure rule (services/nospot.py — gate order, thresholds, fail-closed,
the glA_chg1h read, params fallbacks, the revert gate), the REAL engine path on SQLite (exchange reads + open stubbed: a no-spot coin whose gates
pass opens NOSPOT_SHORT with EXHAUSTION's TP / SL; switch off → only EXH's EXH_NO_SPOT row; a coin with spot never reaches NOSPOT; journal rows;
stamps), open_position (tag, own size, EXH exit stamps, resting TP, backstop), the exit chains (EXHAUSTION_CLASS), config / UI / exports, the
630 scout ignoring NOSPOT rows, and the 727 scout's frozen gates."""
import asyncio
import datetime as dt
import json
import os
import sys
from types import SimpleNamespace as NS

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from services import nospot as N  # noqa: E402
from services import exhaustion as X  # noqa: E402
from tests.test_exhaustion_short import _th as _exth, _row, _engine, _patch_th  # noqa: E402
from tests.test_frenzy_willy import _hold_db  # noqa: E402

BAR, M15, HOUR, MIN = 300_000, 900_000, 3_600_000, 60_000


def _th(**kw):
    d = dict(vars(_exth()), nospot_short_enabled=True, nospot_vol_decay_min=0.9685, nospot_gla_chg1h_min=0.0, nospot_invest_mult=0.5, nospot_lev_mult=0.25,
             nospot_ddrsi_block_enabled=False)   # 📉 (761) off here: tests/test_nospot_ddrsi_761.py drives it
    d.update(kw)
    return NS(**d)


def _gl(T, v_now, v_1h, step=5 * MIN, t_end=None):
    """5m global L/S rows from T − 2 h to t_end (default T), linear from v_1h at T − 1 h to v_now at T."""
    t_end = T if t_end is None else t_end
    out = []
    t = T - 2 * HOUR
    while t <= t_end:
        v = v_1h if t <= T - HOUR else v_1h + (v_now - v_1h) * (t - (T - HOUR)) / HOUR
        out.append({"symbol": "X", "timestamp": t, "longShortRatio": f"{v:.6f}", "longAccount": "0.6", "shortAccount": "0.4"})
        t += step
    return out


# ── ① glA_chg1h (the study's `chg`) ───────────────────────────────────────────────────────────────────────────────────────────────────

def test_gla_read_matches_the_study_formula():
    T = 1_765_000_000_000 // BAR * BAR
    v, c = N.gla_read(_gl(T, 2.2, 2.0), T)
    assert v == pytest.approx(2.2) and c == pytest.approx((2.2 / 2.0 - 1) * 100)
    rows = _gl(T, 2.2, 2.0, t_end=T + HOUR)                                                    # rows after T are never read
    assert N.gla_read(rows, T) == pytest.approx((2.2, 10.0))
    v, c = N.gla_read(_gl(T, 1.8, 2.0), T)
    assert c == pytest.approx(-10.0)
    # i = the last row ≤ T (a row at T − 5 min when T's is not published yet)
    r = [x for x in _gl(T, 2.2, 2.0) if x["timestamp"] < T]
    assert N.gla_read(r, T)[0] == pytest.approx(float(r[-1]["longShortRatio"]))


def test_gla_read_edge_cases_fail_closed():
    T = 1_765_000_000_000 // BAR * BAR
    full = _gl(T, 2.2, 2.0)
    # the T − 1 h row more than 15 min older than T − 1 h → unreadable
    gap = [x for x in full if not (T - HOUR - 15 * MIN <= x["timestamp"] <= T - HOUR)]
    assert N.gla_read(gap, T)[1] is None
    ok = [x for x in full if not (T - HOUR - 15 * MIN < x["timestamp"] <= T - HOUR)]            # exactly 15 min old → still readable
    assert N.gla_read(ok, T)[1] is not None
    zero = [dict(x, longShortRatio="0") if x["timestamp"] <= T - HOUR else x for x in full]
    assert N.gla_read(zero, T)[1] is None                                                       # v[j] == 0
    assert N.gla_read([x for x in full if x["timestamp"] > T - HOUR], T)[1] is None             # j missing
    assert N.gla_read([x for x in full if x["timestamp"] > T], T) == (None, None)               # i missing
    assert N.gla_read([], T) == (None, None) and N.gla_read(None, T) == (None, None)
    assert N.gla_read([{"timestamp": "x"}, {"longShortRatio": "2"}, None], T) == (None, None)  # unreadable rows dropped, never raises
    assert N.gla_read(full, "bad") == (None, None)


# ── ② the rule: order, thresholds, fail-closed ────────────────────────────────────────────────────────────────────────────────────────

def _f(**kw):
    d = dict(ok=True, cross=True, vol24=50e6, vol_decay=0.99, rsi_prev=72.0, rsi=69.0, atr_pct=1.0, has_spot=False, spot_share_chg=None)
    d.update(kw)
    return d


def test_decide_order_and_thresholds():
    th = _th()
    assert N.decide(_f(ok=False, why="x", cross=False), 5.0, th, 20e6)[1] == N.B_NO_DATA        # data first
    assert N.decide(_f(cross=False, vol24=1.0), 5.0, th, 20e6)[1] == N.B_NO_SIGNAL               # then the cross
    assert N.decide(_f(vol24=19e6, vol_decay=0.1), 5.0, th, 20e6)[1] == N.B_VOL24                # then 24 h volume (the universe floor)
    assert N.decide(_f(vol24=6e6), 5.0, th, 5e6)[0] is True                                       # WIDE floor
    assert N.decide(_f(vol_decay=0.6), None, th, 20e6)[1] == N.B_VOL_DECAY                       # EXH's cut before the peak cut
    assert N.decide(_f(vol_decay=None), 5.0, th, 20e6)[1] == N.B_VOL_DECAY
    assert N.decide(_f(vol_decay=0.968), None, th, 20e6)[1] == N.B_VOL_PEAK                      # the peak cut before the crowd read
    assert N.decide(_f(vol_decay=0.9685), 0.0, th, 20e6)[0] is True                               # both bounds inclusive
    assert N.decide(_f(), None, th, 20e6)[1] == N.B_NO_DATA                                       # crowd unreadable → fail-closed
    assert N.decide(_f(), -0.001, th, 20e6)[1] == N.B_CROWD
    assert N.decide(_f(), float("nan"), th, 20e6)[1] == N.B_NO_DATA
    ok, code, why = N.decide(_f(), 0.4, th, 20e6)
    assert ok and code is None and "crowd" in why
    assert N.decide(_f(), 0.4, _th(nospot_gla_chg1h_min=0.5), 20e6)[1] == N.B_CROWD
    assert N.decide(_f(vol_decay=0.95), 0.4, _th(nospot_vol_decay_min=0.9), 20e6)[0] is True
    assert N.decide(None, 1.0, th, 20e6)[1] == N.B_NO_DATA and N.decide_klines({}, th, None)[1] == N.B_NO_DATA
    assert N.RULE_BLOCKS[0] == N.B_NO_DATA and len(set(N.RULE_BLOCKS)) == 6


def test_params_fallbacks_switch_and_config_errors():
    assert N.nospot_params(NS()) == dict(vol_decay_min=0.9685, gla_chg1h_min=0.0, invest=0.2, lev=0.25)
    bad = NS(nospot_vol_decay_min=1.5, nospot_gla_chg1h_min="x", nospot_invest_mult=0, nospot_lev_mult=float("nan"))
    assert N.nospot_params(bad) == dict(vol_decay_min=0.9685, gla_chg1h_min=0.0, invest=0.2, lev=0.25)   # a bad value never widens
    assert N.nospot_params(NS(nospot_vol_decay_min=0.9, nospot_gla_chg1h_min=-1, nospot_invest_mult=0.3, nospot_lev_mult=1.0)) == \
        dict(vol_decay_min=0.9, gla_chg1h_min=-1.0, invest=0.3, lev=1.0)
    assert N.nospot_enabled(NS(nospot_short_enabled=True)) and not N.nospot_enabled(NS(nospot_short_enabled="yes")) and not N.nospot_enabled(NS())
    assert N.nospot_config_errors(_th()) == []
    errs = N.nospot_config_errors(NS(nospot_short_enabled="on", nospot_vol_decay_min=2, nospot_gla_chg1h_min=0, nospot_invest_mult=0.2, nospot_lev_mult=0))
    assert len(errs) == 3 and any("nospot_short_enabled" in e for e in errs) and any("nospot_lev_mult" in e for e in errs)
    assert any("backstop" in e for e in N.nospot_config_errors(_th(nospot_lev_mult=1.0, exhaustion_sl_cap_pct=6.0)))   # 20× → liquidation ≈ 5 % < the 6 % stop


def test_revert_gate():
    assert N.revert_gate([1.0] * 19)[0] == "PENDING"
    assert N.revert_gate([2.0] * 10 + [-1.0] * 10)[0] == "KEEP"                                   # WR 50 % · avg +0.5
    assert N.revert_gate([2.0] * 9 + [-1.0] * 11)[0] == "REVERT"                                  # WR 45 % → alert
    assert N.revert_gate([0.5] * 12 + [-2.0] * 8)[0] == "REVERT"                                  # WR 60 % but avg −0.5
    assert N.revert_gate([2.0] * 10 + [-1.0] * 10 + [-50.0] * 5)[0] == "KEEP"                     # only the first 20 count
    assert N.revert_gate([None, "x"] + [1.0] * 20)[0] == "KEEP"


# ── ③ the REAL engine path ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def _nrun(monkeypatch, k=1, *, spot=False, enabled=True, gla=(2.2, 2.0), held_after=False, open_ok=True, th_kw=None, perp_ok=True, gla_rows=None,
          held_before=False, engine_hook=None, syms_hook=None, nospot=True, late_s=10 ** 12):
    """drives the REAL _exhaustion_eval → _exhaustion_judge_queued on fixture row k with the coin's spot market removed (spot=False);
    exchange reads + open_position stubbed. → (engine, opens, EXH journal rows, NOSPOT journal rows, read calls)."""
    import models
    import services.trading_engine as TE
    from sqlalchemy import select
    pair, T, on, sp, rows, spot_rows, m, _ = _row(k)
    _patch_th(monkeypatch, TE, **dict(vars(_th(nospot_short_enabled=enabled)), **(th_kw or {})))
    monkeypatch.setattr(TE, "EXH_ENTRY_MAX_LATE_S", late_s)   # the fixture bars are historic: the NOSPOT queue's lateness check would refuse them
    calls = []

    async def kl(pid, interval, limit, end_ms=None, spot=False):
        calls.append(("k", pid, interval, spot))
        if spot:
            return [[r[0], 0, 0, 0, 0, 0, r[0] + M15 - 1, r[1]] for r in spot_rows]
        return [r for r in rows if r[0] <= end_ms][-limit:] if perp_ok else None

    async def syms():
        if syms_hook:
            syms_hook(ENG[0])
        return {pair} if spot else {"BTCUSDT"}

    async def fr(sym, max_age_s=None):
        return 0.0001

    async def oi(pid, end_ms, limit=12):
        calls.append(("oi", pid))
        return None

    async def gl(pid, end_ms, limit=30):
        calls.append(("gla", pid, end_ms, limit))
        if held_after:   # a position opened on the coin while NOSPOT read its inputs
            async with SLref[0]() as s:
                s.add(models.Order(pair=pair, direction="LONG", status="OPEN", is_paper=True, entry_strategy="FRENZY_LONG", confidence="STRONG_BUY",
                                   entry_price=1.0, quantity=1.0, investment=1.0, leverage=5, notional_value=5.0))
                await s.commit()
        if gla_rows is not None:
            return gla_rows(end_ms, len([c for c in calls if c[0] == "gla"]))
        return None if gla is None else _gl(end_ms, *gla)
    for n_, f_ in (("fetch_exh_klines", kl), ("fetch_exh_spot_symbols", syms), ("fetch_funding_rate", fr), ("fetch_exh_open_interest", oi),
                   ("fetch_exh_global_ls_ratio", gl)):
        monkeypatch.setattr(TE.binance_service, n_, f_)
    monkeypatch.setattr(TE.binance_service, "exh_used_weight", 0, raising=False)
    opens = []
    SLref = [None]
    ENG = [None]

    async def go():
        eng, SL = await _hold_db(monkeypatch)()
        SLref[0] = SL
        if held_before:
            async with SL() as s:
                s.add(models.Order(pair=pair, direction="LONG", status="OPEN", is_paper=True, entry_strategy="FRENZY_LONG", confidence="STRONG_BUY",
                                   entry_price=1.0, quantity=1.0, investment=1.0, leverage=5, notional_value=5.0))
                await s.commit()
        e = _engine(TE)
        ENG[0] = e
        if engine_hook:
            engine_hook(e)

        async def fake_open(db=None, **kw):
            opens.append(kw)
            return NS(id=91) if open_ok else None
        e.open_position = fake_open
        closed = [r[:6] for r in rows if r[0] + BAR <= T]
        ep = dict(spike_ts=sp, verified=True, hours=(T - sp) / HOUR)
        async with SL() as db:
            await e._exhaustion_eval(db, pair, ep, closed[:-1], {"symbol": pair.replace("USDT", "/USDT:USDT")}, T - BAR)
            await e._exhaustion_eval(db, pair, None, closed, {"symbol": pair.replace("USDT", "/USDT:USDT")}, T)
            await e._exhaustion_judge_queued(db)
            if nospot:
                await e._nospot_judge_queued(db)
        async with SL() as s:
            xs = (await s.execute(select(models.ExhaustionSignal))).scalars().all()
            ns = (await s.execute(select(models.NospotSignal))).scalars().all()
        await eng.dispose()
        return e, xs, ns
    e, xs, ns = asyncio.run(go())
    return e, opens, xs, ns, calls, (pair, T, sp, m)


def test_engine_opens_nospot_with_the_exh_exit(monkeypatch):
    e, opens, xs, ns, calls, (pair, T, sp, m) = _nrun(monkeypatch, k=1)
    assert len(xs) == 1 and xs[0].status == "BLOCKED" and xs[0].block == "EXH_NO_SPOT"       # EXH's own row, unchanged
    assert "EXH_NO_SPOT" in e.blocks
    assert len(opens) == 1 and len(ns) == 1 and ns[0].status == "OPENED" and ns[0].order_id == 91 and ns[0].sleeve == "NOSPOT_SHORT"
    o = opens[0]
    assert o['nospot_short'] is True and o.get('exhaustion_short') is None and o['direction'] == "SHORT" and o['exhaustion_bar_close_ms'] == T
    tp, sl = X.exit_levels(o['entry_exh_atr_pct'], _th())
    assert (o['entry_exh_tp_pct'], o['entry_exh_sl_pct']) == (tp, sl) and (ns[0].tp_pct, ns[0].sl_pct) == (tp, sl)
    assert o['entry_exh_vol_decay'] == pytest.approx(m[4], abs=1e-5) and o['entry_exh_spot_share_chg'] is None and o['entry_exh_spot_symbol'] is None
    assert o['entry_nospot_gla'] == pytest.approx(2.2) and o['entry_nospot_gla_chg1h'] == pytest.approx(10.0)
    assert ns[0].gla == pytest.approx(2.2) and ns[0].gla_chg1h == pytest.approx(10.0) and ns[0].universe == "FRENZY"
    assert o['entry_exh_universe'] == "FRENZY" and o['entry_frenzy_spike_at'] == dt.datetime.utcfromtimestamp(sp / 1000)
    assert o['entry_exh_decision_price'] == o['current_price'] and o['entry_exh_q5_usd'] is not None and 'entry_exh_btc_funding' in o
    assert [c for c in calls if c[0] == "gla"] == [("gla", pair, T, N.GLA_LIMIT)]                # one crowd read, at T
    assert [c for c in calls if c[0] == "k" and c[3]] == []                                      # never a spot read
    assert not any(b.startswith("NOSPOT_") for b in e.blocks)


def test_engine_switch_off_or_spot_coin_never_reaches_nospot(monkeypatch):
    e, opens, xs, ns, calls, _ = _nrun(monkeypatch, k=1, enabled=False)
    assert opens == [] and ns == [] and [x.block for x in xs] == ["EXH_NO_SPOT"] and [c for c in calls if c[0] in ("k", "gla")] == []
    mp = pytest.MonkeyPatch()
    try:
        e, opens, xs, ns, calls, _ = _nrun(mp, k=1, spot=True)
    finally:
        mp.undo()
    assert ns == [] and len(opens) == 1 and opens[0].get('exhaustion_short') is True and not opens[0].get('nospot_short')
    assert [c for c in calls if c[0] == "gla"] == []


@pytest.mark.parametrize("kw, block, gla_read", [
    (dict(gla=(1.9, 2.0)), "NOSPOT_CROWD", True),                    # the crowd is cutting longs
    (dict(gla=None), "NOSPOT_NO_DATA", True),                        # crowd unreadable → fail-closed
    (dict(k=2), "NOSPOT_VOL_PEAK", False),                           # ROSE: vol_decay 0.80 < 0.9685 → no crowd read
    (dict(th_kw=dict(exhaustion_min_vol_usd=9e9)), "NOSPOT_VOL24_LOW", False),
    (dict(held_after=True), "NOSPOT_PAIR_HELD", True),
])
def test_engine_blocks_are_journaled_and_counted(monkeypatch, kw, block, gla_read):
    e, opens, xs, ns, calls, _ = _nrun(monkeypatch, **kw)
    assert opens == [] and len(ns) == 1 and ns[0].status == "BLOCKED" and ns[0].block == block and block in e.blocks
    assert [x.block for x in xs] == ["EXH_NO_SPOT"]
    assert bool([c for c in calls if c[0] == "gla"]) is gla_read


def test_engine_refused_open_is_journaled(monkeypatch):
    e, opens, xs, ns, calls, _ = _nrun(monkeypatch, open_ok=False)
    assert len(opens) == 1 and ns[0].status == "REFUSED" and ns[0].block == "NOSPOT_OPEN_REFUSED" and "NOSPOT_OPEN_REFUSED" in e.blocks


# ── ④ open_position: tag, own size, EXH exit stamps, resting TP, backstop ────────────────────────────────────────────────────────────

def _open(monkeypatch, **kw):
    from tests.test_flatbase_short import _e2e_open
    now_ms = int(__import__("time").time() * 1000)
    return _e2e_open(monkeypatch, n_open=0, th_kw=dict(vars(_th(exhaustion_invest_mult=0.5, nospot_invest_mult=0.2))), exhaustion_bar_close_ms=now_ms,
                     entry_exh_tp_pct=3.0, entry_exh_sl_pct=1.5, entry_exh_universe="WIDE", **kw)


def test_open_position_books_nospot_with_its_size_and_the_exh_exit(monkeypatch):
    r, blocks, *_ = _open(monkeypatch, nospot_short=True, entry_nospot_gla=2.2, entry_nospot_gla_chg1h=10.0)
    mp = pytest.MonkeyPatch()
    try:
        rx, *_ = _open(mp, exhaustion_short=True, entry_nospot_gla=2.2, entry_nospot_gla_chg1h=10.0)
    finally:
        mp.undo()
    assert r is not None and r.entry_strategy == "NOSPOT_SHORT" and r.direction == "SHORT" and r.cell_multiplier_source == "NOSPOT_SHORT"
    assert rx.entry_strategy == "EXHAUSTION_SHORT" and rx.entry_nospot_gla is None and rx.entry_nospot_gla_chg1h is None   # only NOSPOT stamps them
    assert r.entry_nospot_gla == 2.2 and r.entry_nospot_gla_chg1h == 10.0
    assert r.entry_exh_tp_pct == 3.0 and r.entry_exh_sl_pct == 1.5 and r.entry_exh_universe == "WIDE"   # the row levels EXH's exit reads
    assert r.investment == pytest.approx(rx.investment * 0.2 / 0.5, rel=1e-6) and r.leverage == rx.leverage   # its own 0.2 vs EXH's 0.5
    assert r.backstop_pct == rx.backstop_pct and r.resting_tp_price == pytest.approx(rx.resting_tp_price, rel=1e-9)
    assert r.resting_tp_price == pytest.approx(r.entry_price * 0.97, rel=2e-3)                     # the row's TP rests (EXH's switch)


def test_open_position_late_counts_its_own_counter(monkeypatch):
    from tests.test_flatbase_short import _e2e_open
    late = int(__import__("time").time() * 1000) - 10 * 60_000
    r, blocks, *_ = _e2e_open(monkeypatch, n_open=0, th_kw=dict(vars(_th())), nospot_short=True, exhaustion_bar_close_ms=late,
                              entry_exh_tp_pct=3.0, entry_exh_sl_pct=1.5)
    assert r is None and "NOSPOT_LATE" in blocks and "EXH_LATE" not in blocks


# ── ⑤ exit chains / protections treat it exactly like EXHAUSTION ─────────────────────────────────────────────────────────────────────

def test_exit_chains_treat_nospot_like_exh():
    import services.trading_engine as TE
    from services import resting_tp as R
    th = _th(exhaustion_tp_cap_pct=7.0, exhaustion_sl_cap_pct=6.0)
    assert "NOSPOT_SHORT" in X.EXHAUSTION_CLASS and X.EXHAUSTION_CLASS[0] == "EXHAUSTION_SHORT"
    assert TE.order_backstop_pct(th, "NOSPOT_SHORT", None, None, 5) == TE.order_backstop_pct(th, "EXHAUSTION_SHORT", None, None, 5)
    assert R.RTP_SLEEVES["NOSPOT_SHORT"] == R.RTP_SLEEVES["EXHAUSTION_SHORT"] == "resting_tp_exhaustion_enabled" and "NOSPOT_SHORT" in R.RTP_ROW_STRATEGIES
    row = lambda es: NS(entry_strategy=es, entry_price=1.0, quantity=100.0, entry_fee=0.05, entry_exh_tp_pct=4.0, manual_exit_mode=None,
                        pattern_fixed_tp_pct=None, exit_override_at=None, direction="SHORT")
    import config as _cfg
    old = getattr(_cfg.trading_config.thresholds, "resting_tp_exhaustion_enabled", None)
    assert R.rtp_row_target(th, row("NOSPOT_SHORT")) == R.rtp_row_target(th, row("EXHAUSTION_SHORT")) and R.rtp_row_target(th, row("NOSPOT_SHORT"))
    assert R.rtp_target(th, "NOSPOT_SHORT") == R.rtp_target(th, "EXHAUSTION_SHORT") == (7.0, "FRENZY_TP")
    assert old == getattr(_cfg.trading_config.thresholds, "resting_tp_exhaustion_enabled", None)
    eng = open(os.path.join(ROOT, "services", "trading_engine.py")).read()
    assert eng.count("in EXHAUSTION_CLASS") >= 9 and "== EXHAUSTION_SHORT:" not in eng                # every exit site keys on the class
    assert "_exh = bool(exhaustion_short or nospot_short or encore_short)" in eng and "_exh_es = NOSPOT_SHORT if _nsp else ENCORE_SHORT if _ens else EXHAUSTION_SHORT" in eng
    assert "EXHAUSTION_SHORT if _exh" not in eng                                                       # the tag always follows _exh_es
    rt = open(os.path.join(ROOT, "services", "resting_tp.py")).read()
    assert rt.count('in ("EXHAUSTION_SHORT", "NOSPOT_SHORT"') == 2
    main = open(os.path.join(ROOT, "main.py")).read()
    assert "_PRICE_LEVEL_STOP_CLASS = tuple(_FB_CLS) + tuple(_EXH_CLS)" in main and 'if es in ("EXHAUSTION_SHORT", "NOSPOT_SHORT"):' in main


def test_stamp_contract_and_sleeve_lists():
    import services.trading_engine as TE
    import models
    cols = {c.name for c in models.Order.__table__.columns}
    for c in ("entry_nospot_gla", "entry_nospot_gla_chg1h"):
        assert c in cols and TE.TradingEngine.stamp_class(c) == "sleeve"
    assert "NOSPOT_SHORT" in TE.TradingEngine.STAMP_BACKFILL_FRENZY and "NOSPOT_SHORT" in TE.TradingEngine.STAMP_BACKFILL_NO_RANK
    db = open(os.path.join(ROOT, "database.py")).read()
    assert "for _nsp_col in ('entry_nospot_gla', 'entry_nospot_gla_chg1h', 'entry_nospot_gla_ts_lag_s'):" in db
    assert {"sleeve", "gla", "gla_chg1h", "block", "order_id", "cap_action"} <= {c.name for c in models.NospotSignal.__table__.columns}
    from services import sleeve_status as SS, entry_depth as ED, route_b_publish as RB
    assert SS.SLEEVE_OF_STRATEGY["NOSPOT_SHORT"] == "NSP" and "NSP" in SS.ICON and SS.NSP_REASON["NOSPOT_VOL_PEAK"]
    assert "NOSPOT_SHORT" in ED.CAPACITY_FOCUS and any(r[0] == "NOSPOT_SHORT" for r in RB.SLEEVE_SWITCHES)
    assert TE._PAIR_REASON_EXCLUDED_PREFIXES[-1] == "NOSPOT_"


def test_sleeve_status_line():
    from services import sleeve_status as SS
    th = NS(exhaustion_short_enabled=True, nospot_short_enabled=True)
    now = 1_765_000_000_000
    last = dict(at_ms=now - 60_000, status="BLOCKED", block="NOSPOT_CROWD", reason="x", spike_ms=now - HOUR, universe="FRENZY")
    ln = [l for l in SS.build("AUSDT", now, th, exh_eps=[(now - HOUR, "FRENZY")], nsp_last=last) if l["sleeve"] == "NSP"]
    assert len(ln) == 1 and ln[0]["reason"] == "crowd not adding longs" and ln[0]["rank"] == 1
    assert [l for l in SS.build("AUSDT", now, NS(exhaustion_short_enabled=False, nospot_short_enabled=True), exh_eps=[(now - HOUR, "FRENZY")],
                                nsp_last=last) if l["sleeve"] == "NSP"] == []                     # EXH off → NOSPOT idle, no line
    assert [l for l in SS.build("AUSDT", now, th, exh_eps=[(now, "FRENZY")], nsp_last=last) if l["sleeve"] == "NSP"] == []   # an older episode's row


# ── ⑥ config / UI / exports (D11 · D12) ──────────────────────────────────────────────────────────────────────────────────────────────

IDS = {"nospot_short_enabled": "config-nsp-enabled", "nospot_vol_decay_min": "config-nsp-vol-decay-min", "nospot_gla_chg1h_min": "config-nsp-gla-chg-min",
       "nospot_invest_mult": "config-nsp-invest-mult", "nospot_lev_mult": "config-nsp-lev-mult"}


def test_config_defaults_json_ui_and_exports():
    import config
    mf = config.SignalThresholds.model_fields
    cfg = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    for k, d, j in (("nospot_short_enabled", False, False), ("nospot_invest_mult", 0.2, 0.2), ("nospot_lev_mult", 0.25, 0.25),
                    ("nospot_vol_decay_min", 0.9685, 0.9685), ("nospot_gla_chg1h_min", 0.0, 0.0)):
        assert mf[k].default == d and cfg[k] == j, k
    assert "DECISION_LOG 727" in open(os.path.join(ROOT, "config.py")).read()
    html = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8", errors="surrogateescape").read()
    for k, i in IDS.items():
        assert html.count(f'id="{i}"') == 1, i
    for k, i in list(IDS.items())[1:]:
        assert f"['{i}', '{k}', " in html, k                                                         # NOSPOT_NUM_FIELDS = load AND save
    assert "for (const [_id, _key, _def] of NOSPOT_NUM_FIELDS)" in html and "...Object.fromEntries(NOSPOT_NUM_FIELDS.map(" in html
    assert "config.thresholds.nospot_short_enabled" in html and "nospot_short_enabled: document.getElementById('config-nsp-enabled')" in html
    assert 'data-ss="nsp"' in html and "S.nsp = {" in html and 'data-src="config-nsp-invest-mult"' in html and 'data-src="config-nsp-lev-mult"' in html
    assert '<option value="NOSPOT_SHORT">' in html and html.count("_stratRaw === 'NOSPOT_SHORT' ? 'NOSPOT-S'") == 2
    assert html.count("EXHAUSTION_SHORT · DISTRIBUTION_SHORT · ENCORE_LONG · ENCORE_SHORT · NOSPOT_SHORT)") == 2         # the FRENZY Fills header: UI + the shared export
    assert html.count("..._buildConfigLines(cfg, changelog, hr, hr2, status)") == 2 and html.count("🚫🔭 NOSPOT_SHORT (DECISION_LOG 727") == 1
    assert html.count("lines.push(...frenzyReportLines(perf, hr2));") == 2 and "NSP: 'NOSPOT'" in html
    main = open(os.path.join(ROOT, "main.py")).read()
    assert '("NOSPOT_SHORT", "🚫🔭 NOSPOT_SHORT (' in main and "_fz_gate = _nrg(_ngp(" in main and "net of the modelled slippage" in main                  # its own FRENZY Fills row + gate
    assert 'e="NOSPOT"' in main and "+ _enc_cols + _ens_cols + _nsp_cols +" in main and '"nsp_gla", "nsp_gla_chg1h"' in main
    assert "'NOSPOT_SHORT': ('exhaustion_short_enabled', 'nospot_short_enabled')" in main and "return 'Nospot-Short'" in main
    assert "_cfg_errs.extend(_nsp_cfg_errors(new_config.thresholds, _sb_lev))" in main and "delete(NospotSignal)" in main


def test_decisions_export_carries_nospot_rows(monkeypatch):
    import models
    import main as M
    import services.trading_engine as TE

    async def go():
        eng, SL = await _hold_db(monkeypatch)()
        monkeypatch.setattr(M.trading_engine, "is_paper_mode", True, raising=False)
        async with SL() as s:
            s.add(models.NospotSignal(pair="AUSDT", signal_at=dt.datetime.utcnow() - dt.timedelta(hours=1), is_paper=True, status="BLOCKED",
                                      block="NOSPOT_CROWD", reason="r", gla=2.1, gla_chg1h=-0.5, universe="WIDE", created_at=dt.datetime.utcnow()))
            s.add(models.ExhaustionSignal(pair="AUSDT", signal_at=dt.datetime.utcnow() - dt.timedelta(hours=1), is_paper=True, status="BLOCKED",
                                          block="EXH_NO_SPOT", created_at=dt.datetime.utcnow()))
            await s.commit()
        async with SL() as db:
            resp = await M.export_decisions_csv(days=2, db=db)
        await eng.dispose()
        body = b"".join([c if isinstance(c, bytes) else c.encode() async for c in resp.body_iterator]) if hasattr(resp, "body_iterator") else resp.body
        return body.decode()
    txt = asyncio.run(go())
    d = pd.read_csv(__import__("io").StringIO(txt))
    n = d[d.e == "NOSPOT"]
    assert len(n) == 1 and n.iloc[0].nsp_block == "NOSPOT_CROWD" and n.iloc[0].nsp_gla_chg1h == -0.5 and n.iloc[0].strategy == "NOSPOT_SHORT"
    assert n.iloc[0].nsp_universe == "WIDE" and "nsp_cap_action" in d.columns
    x = d[d.e == "EXHAUSTION"]
    assert len(x) == 1 and x.iloc[0].exh_block == "EXH_NO_SPOT"


# ── ⑦ scouts ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_scout_630_ignores_nospot_rows():
    import scout_exh_nospot_630 as S
    j = pd.DataFrame([dict(e="EXHAUSTION", pair="AUSDT", exh_block="EXH_NO_SPOT", exh_signal_at="2026-12-12T10:00:00", exh_spike_at="2026-12-12T08:00:00"),
                      dict(e="NOSPOT", pair="AUSDT", nsp_block="NOSPOT_CROWD", nsp_signal_at="2026-12-12T10:00:00", nsp_spike_at="2026-12-12T08:00:00")])
    c = S.cohort(j, 0)
    assert len(c) == 1 and c[0]["e"] == "EXHAUSTION"
    src = open(os.path.join(ROOT, "scripts", "scout_exh_nospot_630.py")).read()
    assert '"NOSPOT"' not in src and "nsp_" not in src                                                # never reads e=NOSPOT rows / nsp_* columns


def _fills(rows):
    return pd.DataFrame([dict(opened_at=o, closed_at=o, pair=p, direction="SHORT", status="CLOSED", entry_strategy="NOSPOT_SHORT",
                              pnl_percentage=x, close_reason="FRENZY_TP", o=pd.Timestamp(o)) for o, p, x in rows])


def test_scout_727_gates_freeze_once(tmp_path):
    import scout_nospot_short_727 as S
    st = str(tmp_path / "s.json")
    days = [f"2026-12-{d:02d}" for d in range(12, 22)]
    good = [(f"{days[i % 10]} 10:{i:02d}:00", f"C{i % 10}USDT", (3.0 if i % 3 else -2.0)) for i in range(30)]
    L = S.report(since_ms=None, frame=_fills(good[:19]), dec=pd.DataFrame(), state_path=st)
    assert any("PENDING" in l for l in L) and any("NOT YET" in l for l in L) and not os.path.exists(st)
    L = S.report(since_ms=None, frame=_fills(good), dec=pd.DataFrame(columns=["nsp_status", "nsp_block"]), state_path=st)
    s = json.load(open(st))
    assert s["revert"]["verdict"] == "KEEP" and s["golive"]["verdict"] == "PASS" and any("bring to the operator" in l for l in L)
    bad = [(o, p, -1.0) for o, p, _x in good]
    L = S.report(since_ms=None, frame=_fills(bad), dec=pd.DataFrame(), state_path=st)                                 # frozen: a later read never rewrites
    assert json.load(open(st)) == s and any("KEEP" in l for l in L)
    st2 = str(tmp_path / "t.json")
    S.report(since_ms=None, frame=_fills(bad), dec=pd.DataFrame(), state_path=st2)
    assert json.load(open(st2))["revert"]["verdict"] == "REVERT" and json.load(open(st2))["golive"]["verdict"] == "FAIL"


def test_scout_727_rebased_on_the_dl793_exit(tmp_path, monkeypatch):
    """🔁 (DECISION_LOG 794) EXH TP cap 7 → 6 (DL 793; NOSPOT runs EXH's exit): only fills opened ≥ the cut count, on a fresh state file;
    the default cut is the DL 793 commit + 10 min (not in git → NOT EVALUABLE, nothing frozen)."""
    import scout_nospot_short_727 as S
    assert S.REBASE_DL == 793 and S.STATE.endswith("SCOUT_NOSPOT_SHORT_727_rb793.json")
    rows = [(f"2026-12-{12 + i // 3:02d} 10:{i:02d}:00", f"C{i}USDT", 1.0) for i in range(6)]
    cut = int(pd.Timestamp("2026-12-13 00:00").value // 1_000_000)
    L = "\n".join(S.report(since_ms=cut, frame=_fills(rows), dec=pd.DataFrame(), state_path=str(tmp_path / "s.json")))
    assert "N 3 " in L                                                                                 # the 3 fills of 12-12 are before the cut
    real = S._W._GK.dl_deploy_ms
    monkeypatch.setattr(S._W._GK, "dl_deploy_ms", lambda dl, **k: None if dl == 793 else real(dl, **k))
    L = "\n".join(S.report(frame=_fills(rows), dec=pd.DataFrame(), state_path=str(tmp_path / "t.json")))
    assert "NOT EVALUABLE — the DECISION_LOG 793 commit" in L and not os.path.exists(tmp_path / "t.json")


def test_scout_727_golive_rules():
    import scout_nospot_short_727 as S
    days = [f"d{i}" for i in range(8)]
    one_coin = [(days[i % 8], "AUSDT" if i % 2 else f"C{i}", 1.0) for i in range(30)]
    assert S.golive_gate(one_coin)[0] == "FAIL"                                                        # AUSDT holds 50 % of the profit
    few_days = [(days[i % 7], f"C{i}", 1.0) for i in range(40)]
    assert S.golive_gate(few_days)[0] == "NOT YET"                                                     # 7 days only
    best_only = [(days[i % 8], f"C{i}", 50.0 if i == 0 else -0.5) for i in range(30)]
    assert S.golive_gate(best_only)[0] == "FAIL"                                                       # without the best fill < 0
    spread = [(days[i % 8], f"C{i}", 1.0) for i in range(30)]
    assert S.golive_gate(spread)[0] == "PASS"
    assert S.coin_share([("A", 3.0), ("B", 1.0)]) == 0.75 and S.coin_share([("A", -1.0)]) is None
    assert S.lower_bound([("a", 1.0), ("b", 1.0)]) == 1.0
    assert S.one_size_dcr(["2026-12-12 10:00:00", "2026-12-14 10:00:00"], [10.0, -10.0], x=0.5) == pytest.approx(
        ((1.05 * 1.0 * 0.95) ** (1 / 3) - 1) * 100)


def test_scout_registered_and_hooked():
    import observe_registry as OR
    assert "scout_nospot_short_727.py" in OR.BOOKED and OR.BOOKED["scout_nospot_short_727.py"]["nospot_vol_decay_min"] == 0.9685
    assert "scout_nospot_short_727.py" in OR.classified()
    cfg = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert all(cfg[k] == v for k, v in OR.BOOKED["scout_nospot_short_727.py"].items())                # not STALE at ship
    src = open(os.path.join(ROOT, "scripts", "opportunity_scout.py")).read()
    assert "import scout_nospot_short_727 as _nsl" in src and "_nsl.report(now_ms=now_ms)" in src
    for f, s in (("build_master_pool.py", "why = 'NOSPOT_SLEEVE'"), ("screen_pool.py", "== 'NOSPOT_SHORT': return None"),
                 ("path_labels.py", '"NOSPOT_SHORT": "exhaustion_sl_cap_pct"'), ("book_capacity.py", '"NOSPOT_SHORT": ("nospot_invest_mult", 0.2)')):
        assert s in open(os.path.join(ROOT, "scripts", f)).read(), f


# ── ⑧ review fixes (727 review): queue order, budget, glA staleness / T-row re-read, failure row, shadow fields, gates net ────────────

def test_gla_stale_and_window_rules():
    T = 1_765_000_000_000 // BAR * BAR
    full = _gl(T, 2.2, 2.0)
    v, c, lag = N.gla_read_ex(full, T)
    assert lag == 0.0 and c == pytest.approx(10.0)
    old = [x for x in full if x["timestamp"] <= T - 10 * MIN]                                  # newest row 10 min old → stale → unreadable
    assert N.gla_read_ex(old, T)[1] is None and N.gla_read_ex(old, T)[2] == 600.0
    five = [x for x in full if x["timestamp"] <= T - 5 * MIN]                                  # 5 min old: the 60-min window ends at that row
    v, c, lag = N.gla_read_ex(five, T)
    i_v = float(five[-1]["longShortRatio"])
    j_v = float([x for x in five if x["timestamp"] <= T - 5 * MIN - HOUR][-1]["longShortRatio"])
    assert lag == 300.0 and c == pytest.approx((i_v / j_v - 1) * 100)
    assert N.gla_read_ex([{"timestamp": T, "longShortRatio": "2"}], T)[1] is None              # one row: j missing (i == j impossible)
    assert N.gla_has_t_row(full, T) and not N.gla_has_t_row(five, T)


def test_gate_prefix_rule():
    assert N.gate_prefix([("CLOSED", 1.0), ("CLOSED", -1.0), ("OPEN", None), ("CLOSED", 5.0)]) == [1.0, -1.0]
    assert N.gate_prefix([("CLOSED", 1.0), ("CLOSED", None), ("CLOSED", 2.0)]) == [1.0]
    assert N.gate_prefix([("CLOSED", float("nan"))]) == [] and N.gate_prefix(None) == []


def test_exh_signals_after_a_nospot_one_are_judged_first(monkeypatch):
    """a no-spot signal is only QUEUED by EXH's judge; a spot signal queued after it opens first; NOSPOT runs after the queue."""
    import models
    import services.trading_engine as TE
    from sqlalchemy import select
    pair, T, on, sp, rows, spot_rows, m, _ = _row(1)
    _patch_th(monkeypatch, TE, **vars(_th()))
    monkeypatch.setattr(TE, "EXH_ENTRY_MAX_LATE_S", 10 ** 12)
    ev = []

    async def kl(pid, interval, limit, end_ms=None, spot=False):
        if spot:
            return [[r[0], 0, 0, 0, 0, 0, r[0] + M15 - 1, r[1]] for r in spot_rows]
        return [r for r in rows if r[0] <= end_ms][-limit:]

    async def syms():
        return {"BUSDT"}

    async def fr(sym, max_age_s=None):
        return 0.0001

    async def oi(pid, end_ms, limit=12):
        return None

    async def gl(pid, end_ms, limit=30):
        ev.append(("gla", pid))
        return _gl(end_ms, 2.2, 2.0)
    for n_, f_ in (("fetch_exh_klines", kl), ("fetch_exh_spot_symbols", syms), ("fetch_funding_rate", fr), ("fetch_exh_open_interest", oi),
                   ("fetch_exh_global_ls_ratio", gl)):
        monkeypatch.setattr(TE.binance_service, n_, f_)
    monkeypatch.setattr(TE.binance_service, "exh_used_weight", 0, raising=False)

    async def go():
        eng, SL = await _hold_db(monkeypatch)()
        e = _engine(TE)

        async def fake_open(db=None, **kw):
            ev.append(("open", kw['pair'], "NOSPOT" if kw.get('nospot_short') else "EXH"))
            return NS(id=len(ev))
        e.open_position = fake_open
        closed = [r[:6] for r in rows if r[0] + BAR <= T]
        sig = X.rsi_cross(closed, T, _th())
        e._exh_cand_q = [(pair, sp, closed, {}, T, sig, "FRENZY"), ("BUSDT", sp, closed, {}, T, sig, "FRENZY")]
        async with SL() as db:
            await e._exhaustion_judge_queued(db)
            mid = (list(ev), len(e._nsp_q), len((await db.execute(select(models.NospotSignal))).scalars().all()))
            await e._nospot_judge_queued(db)
        await eng.dispose()
        return mid
    mid = asyncio.run(go())
    assert mid == ([("open", "BUSDT", "EXH")], 1, 0)                                            # EXH judged both; NOSPOT only queued
    assert ev == [("open", "BUSDT", "EXH"), ("gla", pair), ("open", pair, "NOSPOT")]
    eng = open(os.path.join(ROOT, "services", "trading_engine.py")).read()
    a = eng.index("await self._exhaustion_judge_queued(db)     # 🪫 (578)")
    b = eng.index("await self._distribution_judge_queued(db)   # 📉 (586) the rest")
    c = eng.index("await self._nospot_judge_queued(db)")
    assert a < b < c and "await self._exh_budget_wait" not in eng[eng.index("async def _nospot_judge("):eng.index("async def _exh_oi_read(")]


def test_engine_failure_writes_a_failed_row_and_leaves_exh_alone(monkeypatch):
    def hook(e):
        async def boom(*a, **k):
            raise RuntimeError("boom")
        e._nospot_judge = boom
    e, opens, xs, ns, calls, _ = _nrun(monkeypatch, engine_hook=hook)
    assert opens == [] and [x.block for x in xs] == ["EXH_NO_SPOT"] and xs[0].status == "BLOCKED"
    assert len(ns) == 1 and ns[0].status == "FAILED" and ns[0].block == "NOSPOT_FAILED" and "boom" in ns[0].reason
    assert "NOSPOT_FAILED" in e.blocks and [b for b in e.blocks if b.startswith("EXH_")] == ["EXH_NO_SPOT"]


def _feat_patch(monkeypatch, **over):
    import services.trading_engine as TE
    real = TE._exh_rules.features

    def fake(*a, **k):
        f = real(*a, **k)
        f.update(over)
        return f
    monkeypatch.setattr(TE._exh_rules, "features", fake)


@pytest.mark.parametrize("over, block", [(dict(cross=False), "NOSPOT_NO_SIGNAL"), (dict(vol_decay=0.6), "NOSPOT_VOL_DECAY")])
def test_engine_kline_gates(monkeypatch, over, block):
    _feat_patch(monkeypatch, **over)
    e, opens, xs, ns, calls, _ = _nrun(monkeypatch)
    assert opens == [] and ns[0].block == block and block in e.blocks and [c for c in calls if c[0] == "gla"] == []
    assert ns[0].shadow_notional_usd is None and ns[0].oi_vol is None                          # not past the kline gates → no pricing fields


def test_engine_klines_unreadable_and_budget_fail_closed(monkeypatch):
    e, opens, xs, ns, calls, _ = _nrun(monkeypatch, perp_ok=False)
    assert opens == [] and ns[0].block == "NOSPOT_NO_DATA" and "klines unreadable" in ns[0].reason
    import services.trading_engine as TE

    def hot(e):   # EXH's budget is stopped AFTER EXH read the spot list → NOSPOT never waits: fail-closed, no read
        TE.binance_service.exh_used_weight = TE.EXH_WEIGHT_STOP + 100
        e._exh_last_read_t = TE._leash_time.time()
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(TE.binance_service, "exh_used_weight", 0, raising=False)
        e, opens, xs, ns, calls, _ = _nrun(mp, syms_hook=hot)
    finally:
        mp.undo()
    assert opens == [] and ns[0].block == "NOSPOT_NO_DATA" and "budget" in ns[0].reason and [c for c in calls if c[0] in ("k", "gla")] == []
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(TE.binance_service, "exh_gla_limited_until", TE._leash_time.time() + 600, raising=False)
        e, opens, xs, ns, calls, _ = _nrun(mp)
    finally:
        mp.undo()
    assert opens == [] and ns[0].block == "NOSPOT_NO_DATA" and "crowd-ratio endpoint back-off" in ns[0].reason


def test_engine_gla_stale_and_t_row_reread(monkeypatch):
    import services.trading_engine as TE
    # stale newest row (10 min before T) → NOSPOT_NO_DATA, lag journaled; pricing fields filled (past the kline gates)
    def hook_bal(e):
        async def bal(db):
            return 5000.0
        e.get_available_balance = bal
    monkeypatch.setattr(TE._nsp_rules, "GLA_RETRY_S", 10 ** 13)                                   # out of budget: no re-read
    e, opens, xs, ns, calls, _ = _nrun(monkeypatch, gla_rows=lambda T, n: [x for x in _gl(T, 2.2, 2.0) if x["timestamp"] <= T - 10 * MIN],
                                       engine_hook=hook_bal)
    assert opens == [] and ns[0].block == "NOSPOT_NO_DATA" and ns[0].gla_ts_lag_s == 600.0
    assert ns[0].shadow_notional_usd and ns[0].shadow_notional_usd > 0 and ns[0].model_slip_pct is not None
    # no T row on the first answer → ONE re-read (budget allowing) → the study's T row is used (lag 0)
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(TE._nsp_rules, "GLA_RETRY_S", 0.01)
        e, opens, xs, ns, calls, _ = _nrun(mp, gla_rows=lambda T, n: _gl(T, 2.2, 2.0, t_end=T - BAR) if n == 1 else _gl(T, 2.2, 2.0))
    finally:
        mp.undo()
    assert len([c for c in calls if c[0] == "gla"]) == 2 and len(opens) == 1 and opens[0]['entry_nospot_gla_ts_lag_s'] == 0.0
    assert opens[0]['entry_nospot_gla_chg1h'] == pytest.approx(10.0) and ns[0].gla_ts_lag_s == 0.0
    # out of budget → no re-read: the newest row (T − 5 min) and a 60-min window ending there
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(TE._nsp_rules, "GLA_RETRY_S", 10 ** 13)
        e, opens, xs, ns, calls, _ = _nrun(mp, gla_rows=lambda T, n: _gl(T, 2.2, 2.0, t_end=T - BAR))
    finally:
        mp.undo()
    assert len([c for c in calls if c[0] == "gla"]) == 1 and len(opens) == 1 and opens[0]['entry_nospot_gla_ts_lag_s'] == 300.0


def test_engine_exh_pair_held_never_reaches_nospot(monkeypatch):
    e, opens, xs, ns, calls, _ = _nrun(monkeypatch, held_before=True)
    assert [x.block for x in xs] == ["EXH_PAIR_HELD"] and ns == [] and opens == []                # the journal blind spot (documented)


def test_open_position_book_full_counts_nospot(monkeypatch):
    from tests.test_flatbase_short import _e2e_open
    now_ms = int(__import__("time").time() * 1000)
    r, blocks, *_ = _e2e_open(monkeypatch, n_open=4, th_kw=dict(vars(_th())), nospot_short=True, exhaustion_bar_close_ms=now_ms,
                              entry_exh_tp_pct=3.0, entry_exh_sl_pct=1.5)
    assert r is None and "NOSPOT_BOOK_FULL" in blocks and "EXH_BOOK_FULL" not in blocks


def test_gla_418_uses_its_own_limiter(monkeypatch):
    from services import binance_service as BSm
    bs = BSm.binance_service

    class Ex:
        async def fapiDataGetGlobalLongShortAccountRatio(self, p):
            raise Exception("binance 418 I'm a teapot -1003")
    monkeypatch.setattr(bs, "exh_exchange", Ex(), raising=False)
    monkeypatch.setattr(bs, "exh_limited_until", 0.0, raising=False)
    monkeypatch.setattr(bs, "exh_gla_limited_until", 0.0, raising=False)
    fn = type(bs).fetch_exh_global_ls_ratio                                                     # the real method (conftest stubs the instance attribute)
    assert asyncio.run(fn(bs, "AUSDT", 1_765_000_000_000)) is None
    assert bs.exh_limited_until == 0.0 and bs.exh_gla_limited_until > __import__("time").time() + 300


def test_scout_counts_net_prefix_and_drops_operator_closed(tmp_path):
    import scout_nospot_short_727 as S
    rows = []
    for i in range(22):
        rows.append(dict(opened_at=f"2026-12-{12 + i // 3:02d} 10:{i:02d}:00", closed_at=f"2026-12-{12 + i // 3:02d} 11:{i:02d}:00", pair=f"C{i}USDT",
                         direction="SHORT", status="CLOSED", entry_strategy="NOSPOT_SHORT", pnl_percentage=1.0,
                         close_reason=("MANUAL" if i == 3 else "STOP_LOSS"), entry_exh_model_slip_pct=0.2, entry_depth_mode=None, entry_depth_walk_pct=None))
    rows[10].update(status="OPEN", pnl_percentage=None, closed_at=None, close_reason=None)
    f = tmp_path / "scalpars_orders_paper_x.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    fr = S.load(paths=[str(f)])
    assert len(fr) == 21 and "C3USDT" not in set(fr.pair)                                     # the operator-closed fill is out
    g, x, wait = S.counted(fr)
    assert len(g) == 9 and wait == 12 and list(x) == pytest.approx([0.6] * 9)                  # net = 1.0 − 0.2 entry − 0.2 taker exit · stops at the OPEN fill


# ── ⑨ re-review: queue lateness, open positions from the decisions export, unjudged signals, the lag split ────────────────────────

def test_queue_lateness_blocks_without_any_read(monkeypatch):
    e, opens, xs, ns, calls, _ = _nrun(monkeypatch, late_s=300)                                 # the historic fixture T is far past 300 s
    assert opens == [] and len(ns) == 1 and ns[0].block == "NOSPOT_LATE" and ns[0].reason.startswith("late: queued")
    assert "NOSPOT_LATE" in e.blocks and [c for c in calls if c[0] in ("k", "gla", "oi")] == [] and [x.block for x in xs] == ["EXH_NO_SPOT"]


def _dec(rows):
    return pd.DataFrame([dict({c: None for c in ("e", "t", "pair", "strategy", "closed", "exh_block", "exh_signal_at", "nsp_signal_at",
                                                 "nsp_status", "nsp_block", "_k")}, **r) for r in rows])


def test_scout_open_position_ends_the_prefix_and_blocks_freezing(tmp_path):
    import scout_nospot_short_727 as S
    st = str(tmp_path / "s.json")
    days = [f"2026-12-{d:02d}" for d in range(12, 22)]
    good = [(f"{days[i % 10]} 10:{i:02d}:00", f"C{i % 10}USDT", (3.0 if i % 3 else -2.0)) for i in range(30)]
    fr = _fills(good)
    # the 5th fill (by open time) is OPEN in the newest decisions export → only 4 counted, nothing frozen
    t_open = pd.Timestamp(sorted(o for o, _p, _x in good)[4]) + pd.Timedelta(seconds=30)
    dec = _dec([dict(e="POSITION", t=t_open.strftime("%Y-%m-%dT%H:%M:%S"), pair="ZZUSDT", strategy="NOSPOT_SHORT", closed=None, _k=1),
                dict(e="POSITION", t="2026-12-01T00:00:00", pair="OLDUSDT", strategy="NOSPOT_SHORT", closed=None, _k=0),     # open in an OLD export …
                dict(e="POSITION", t="2026-12-01T00:00:00", pair="OLDUSDT", strategy="NOSPOT_SHORT", closed="2026-12-01T05:00:00", _k=1),   # … closed in the newest
                dict(e="POSITION", t="2026-12-01T00:00:00", pair="EXUSDT", strategy="EXHAUSTION_SHORT", closed=None, _k=1)])
    assert S.open_positions(dec) == [("ZZUSDT", t_open)]
    L = S.report(since_ms=None, frame=fr, dec=dec, state_path=st)
    assert not os.path.exists(st) and any("wait behind the counted prefix" in l for l in L) and any("PENDING" in l for l in L)
    L = S.report(since_ms=None, frame=fr, dec=_dec([]), state_path=st)                                            # once it closed (gone from the export): decides
    assert json.load(open(st))["golive"]["verdict"] == "PASS"


def test_scout_lists_unjudged_no_spot_signals_and_the_lag_split():
    import scout_nospot_short_727 as S
    dec = _dec([dict(e="NOSPOT", pair="AUSDT", nsp_signal_at="2026-12-12T10:00:00", nsp_status="BLOCKED", nsp_block="NOSPOT_CROWD", _k=0),
                dict(e="EXHAUSTION", pair="AUSDT", exh_block="EXH_NO_SPOT", exh_signal_at="2026-12-12T10:00:00", _k=0),     # judged
                dict(e="EXHAUSTION", pair="BUSDT", exh_block="EXH_NO_SPOT", exh_signal_at="2026-12-12T11:00:00", _k=0),     # lost (restart)
                dict(e="EXHAUSTION", pair="CUSDT", exh_block="EXH_NO_SPOT", exh_signal_at="2026-12-11T11:00:00", _k=0),     # before NOSPOT's first row
                dict(e="EXHAUSTION", pair="DUSDT", exh_block="EXH_VOL_DECAY", exh_signal_at="2026-12-12T12:00:00", _k=0)])
    assert S.unjudged(dec) == [("BUSDT", pd.Timestamp("2026-12-12 11:00:00"))] and S.unjudged(_dec([])) == []
    fr = _fills([(f"2026-12-{12 + i:02d} 10:00:00", f"C{i}USDT", 1.0 if i < 2 else -1.0) for i in range(4)])
    fr["entry_nospot_gla_ts_lag_s"] = [0.0, 0.0, 300.0, None]
    L = S.report(since_ms=None, frame=fr, dec=dec, state_path="/nonexistent/x.json")
    assert any("unjudged (restart / pass failure): 1" in l and "BUSDT" in l for l in L)
    assert any("lag 0): N 2 · WR 100 %" in l for l in L) and any("lag > 0): N 1 · WR 0 %" in l for l in L) and any("not stamped: N 1" in l for l in L)
