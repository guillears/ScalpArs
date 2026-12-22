"""🔁 DECISION_LOG 794 — re-base of the observation lines on the DL 792 DIST trail and the DL 793 EXH TP-6 exit (DL 406 rule): the live-trail
walker for blocked DIST signals (scout_dist_trail_792.walk_trail_792 / atr5_pct / price_signal_trail; library only since DL 807) and the registry
(no in-scope line ⚠ STALE). The DIST lines run on Exit B again: tests/test_dist_rollback_807.py. No network."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import scout_dist_trail_792 as T          # noqa: E402
import scout_dist_tp_shadow as SH         # noqa: E402
import observe_registry as OR             # noqa: E402

MIN, HOUR = 60_000, 3_600_000
TE = int(pd.Timestamp("2026-12-20 12:00:30").value // 1_000_000)
COST = SH.FEE_IN + SH.FEE_TK + SH.EXIT_SLIP_MIN          # slip 0 → a taker exit pays the fees + the 0.10 floor slip


def bars(rows, start=None):
    start = (TE // MIN + 1) * MIN if start is None else start
    return [[start + i * MIN, *r] for i, r in enumerate(rows)]


def px(net):
    """the price whose short taker net (slip 0) is `net`."""
    return 100.0 * (1 - (net + COST) / 100)


FEEN = SH.FEE_IN + SH.FEE_TK                      # (review 794 F1) the engine's basis for arm / best / line / floor
SLIPX = COST - FEEN                                 # what a taker exit books below that basis (entry leg + exit slip floor)


def pxf(net):
    return 100.0 * (1 - (net + FEEN) / 100)


# ── ① the live-trail walker ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_walker_arms_on_earlier_bars_and_exits_at_the_line():
    # bar 0 low → best net +3.0 (armed from bar 1, k 1 × ATR 1 → line +2.0); bar 1 high crosses the line from below → books the line
    b = bars([(100, 100.1, pxf(3.0), 98), (98, pxf(2.0) + 0.3, 97.6, 98)])
    why, v, t = T.walk_trail_792(b, 100.0, TE, 6.0, 1.0)
    assert why == "TRAIL" and v == pytest.approx(2.0 - SLIPX) and t == b[1][0]


def test_walker_same_bar_low_never_arms_itself_and_not_armed_below_the_arm():
    b = bars([(100, pxf(-1.0), pxf(3.0), 99)] + [(99.5, 99.6, 99.4, 99.5)] * 1500)    # the arming low and a high in ONE bar → no exit there
    why, v, t = T.walk_trail_792(b, 100.0, TE, 6.0, 1.0)
    assert (why, t) == ("TRAIL", b[1][0]) and v == pytest.approx(2.0 - SLIPX)                   # the NEXT bar exits, at the line it raised
    b2 = bars([(100, 100, pxf(0.39), 99.9), (99.9, 102, 99.8, 101)] + [(101, 101, 101, 101)] * 1500)   # best +0.39 < arm 0.40
    assert T.walk_trail_792(b2, 100.0, TE, 6.0, 1.0)[0] == "TIME"


def test_walker_floor_holds_the_line():
    # best +0.5, k × ATR 3 → best − 3 = −2.5 → the floor +0.10 is the line
    b = bars([(100, 100, pxf(0.5), 99.7), (99.7, 100.2, 99.6, 100)])
    why, v, _ = T.walk_trail_792(b, 100.0, TE, 6.0, 3.0)
    assert why == "TRAIL" and v == pytest.approx(0.10 - SLIPX)


def test_walker_stop_first_and_gap():
    stop = 100.0 * 1.06
    b = bars([(100, 100, pxf(3.0), 98), (98, 107, 97.5, 106)])                       # armed, but the bar reaches the own stop → STOP first
    why, v, _ = T.walk_trail_792(b, 100.0, TE, 6.0, 1.0)
    assert why == "STOP" and v == pytest.approx(-(stop / 100 - 1) * 100 - COST)
    b2 = bars([(108, 109, 107, 108)])                                               # a gap through the stop books the open
    assert T.walk_trail_792(b2, 100.0, TE, 6.0, 1.0)[:2] == ("STOP", pytest.approx(-8.0 - COST))


def test_walker_genuine_gap_books_the_open_but_a_raised_line_books_the_line():
    lp = pxf(2.0)
    # line set by bar 0 (raised) → bar 1 opens above it: the raise happened in bar 0 → book the LINE
    b = bars([(100, 100, pxf(3.0), 98), (lp + 0.5, lp + 0.6, lp + 0.4, lp + 0.5)])
    assert T.walk_trail_792(b, 100.0, TE, 6.0, 1.0)[:2] == ("TRAIL", pytest.approx(2.0 - SLIPX))
    # line unchanged by bar 1 (no new low) → bar 2 gaps above it: a genuine gap → book the OPEN
    b2 = bars([(100, 100, pxf(3.0), 98), (97.5, 97.7, 97.4, 97.5), (lp + 0.5, lp + 0.6, lp + 0.4, lp + 0.5)])   # bar 1 stays under the line
    why, v, _ = T.walk_trail_792(b2, 100.0, TE, 6.0, 1.0)
    assert why == "TRAIL" and v == pytest.approx(-((lp + 0.5) / 100 - 1) * 100 - COST) and v < 2.0 - SLIPX


def test_walker_arms_on_the_engine_basis_small_move_reverses_to_the_floor():
    # (review 794 F1) best +0.45 fee-net (≥ arm 0.40, engine basis) then a reversal → TRAIL at the floor +0.10 (books 0.10 − slip)
    b = bars([(100, 100, pxf(0.45), 99.9), (99.9, pxf(0.10) + 0.05, 99.8, 100)])
    why, v, _ = T.walk_trail_792(b, 100.0, TE, 6.0, 1.0)
    assert why == "TRAIL" and v == pytest.approx(0.10 - SLIPX)


def test_walker_24h_slip_fill_minute_and_unpriced():
    flat = [(100, 100.1, 99.9, 100)] * (24 * 60 + 5)
    why, v, t = T.walk_trail_792(bars(flat), 100.0, TE, 6.0, 1.0)
    assert why == "TIME" and t >= TE + 24 * HOUR and v == pytest.approx(-COST)          # the open of the first bar ≥ te + 24 h
    w, v2, _ = T.walk_trail_792(bars(flat), 100.0, TE, 6.0, 1.0, slip=0.3, es=0.1)       # taker: entry leg 0.1 + exit max(0.3, 0.10)
    assert v2 == pytest.approx(-(SH.FEE_IN + SH.FEE_TK + 0.1 + 0.3))
    assert T.walk_trail_792([[TE // MIN * MIN, 100, 200, 1, 100]], 100.0, TE, 6.0, 1.0)[0] == "UNPRICED"   # the fill minute is never read
    assert T.walk_trail_792(bars(flat), 100.0, TE, 6.0, None)[0] == "UNPRICED"
    assert T.walk_trail_792(bars(flat[:10]), 100.0, TE, 6.0, 1.0)[0] == "PENDING"


def test_atr5_pct_wilder_closed_buckets_only():
    T0 = (TE // (5 * MIN)) * 5 * MIN
    rows = [[T0 - 8 * HOUR + i * MIN, 100.0, 101.0, 99.0, 100.0] for i in range(8 * 60)]   # every 5m bucket H 101 L 99 C 100 → TR 2
    assert T.atr5_pct(rows, T0) == pytest.approx(2.0)
    assert T.atr5_pct(rows[:50], T0) is None                                                # < 100 1m bars
    late = rows + [[T0 + i * MIN, 100.0, 150.0, 50.0, 100.0] for i in range(3)]             # the bucket still forming at T is ignored
    assert T.atr5_pct(late, T0) == pytest.approx(2.0)


def test_price_signal_trail_caches_and_waits(monkeypatch):
    calls = []
    T0 = (TE // MIN) * MIN
    pre = [[T0 - 8 * HOUR + i * MIN, 100.0, 101.0, 99.0, 100.0, 1.0] for i in range(8 * 60)]
    monkeypatch.setattr(T.LS, "fapi_klines", lambda *a, **k: calls.append("pre") or pre)
    monkeypatch.setattr(T.SH, "fetch_bars", lambda pair, te, now, bud: calls.append("path") or bars([(100, 100.1, 99.9, 100)] * 1500, start=T0 + MIN))
    cache = {}
    assert T.price_signal_trail("XUSDT", T0, 100.0, None, 5.0, 0.0, cache, now_ms=T0 + HOUR, bud=T.LS.Budget()) is None and calls == []
    v, why = T.price_signal_trail("XUSDT", T0, 100.0, None, 5.0, 0.0, cache, now_ms=T0 + 30 * HOUR, bud=T.LS.Budget())
    assert why == "TIME" and calls == ["pre", "path"]
    assert T.price_signal_trail("XUSDT", T0, 100.0, None, 5.0, 0.0, cache, now_ms=T0 + 30 * HOUR, bud=T.LS.Budget()) == (v, why)
    assert calls == ["pre", "path"]                                                        # cached
    monkeypatch.setattr(T.LS, "fapi_klines", lambda *a, **k: None)                          # budget stop → the caller halts its prefix
    with pytest.raises(RuntimeError):
        T.price_signal_trail("YUSDT", T0, 100.0, None, 5.0, 0.0, {}, now_ms=T0 + 30 * HOUR, bud=T.LS.Budget())
    monkeypatch.setattr(T.LS, "fapi_klines", lambda *a, **k: [])                            # no history for good → NO_DATA once stale
    c2 = {}
    assert T.price_signal_trail("ZUSDT", T0, 100.0, None, 5.0, 0.0, c2, now_ms=T0 + 30 * HOUR, bud=T.LS.Budget()) == "NO_DATA" and c2


# ── ⑤ registry: no in-scope line STALE; the EXH_TP7 gate retired ─────────────────────────────────────────────────────────────────────

IN_SCOPE = ("scout_dist_tp_shadow.py", "scout_dist_quick_tp_721.py", "scout_dist_thin_crash_724.py", "scout_dist_crash_funding_651.py",
            "scout_distribution_586.py", "scout_exh_tp_shadow_729.py", "scout_exh_ssc_oivol.py", "scout_exh_nospot_630.py",
            "scout_exh_regime_650.py", "scout_exh_crowded_694.py", "scout_exh_e2_747.py", "scout_exh_ddrsi_760.py", "scout_nospot_ddrsi_761.py",
            "scout_tp_runner_636.py", "scout_exh_after_drop.py", "scout_exh_bear80_644.py", "scout_exh_btc_dd30_759.py", "scout_exh_e2_741.py",
            "scout_exh_early_spike_648.py", "scout_exh_squeeze_674.py", "scout_exh_toppos_771.py", "scout_exh_wide_585.py",
            "scout_exhaustion_short.py", "scout_nospot_short_727.py")


def test_registry_in_scope_lines_follow_the_live_exits():
    cfg = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    rows = {r[0]: r for r in OR.status(cfg)}
    for f in IN_SCOPE:
        assert rows[f][4] == "OK", (f, rows[f])
    assert "scout_exh_tp7_609.py" in OR.NONE and "scout_exh_tp7_609.py" not in OR.EXIT
    for f, e in OR.EXIT.items():
        if f in IN_SCOPE:
            assert ("807" if "dist" in f else "794") in e["dl"], f


def test_rebased_modules_carry_rebase_dl_and_fresh_state():
    import importlib
    want = {"scout_exh_crowded_694": 793, "scout_exh_e2_747": 793, "scout_exh_ddrsi_760": 793, "scout_nospot_ddrsi_761": 793,
            "scout_exh_regime_650": 793, "scout_exh_nospot_630": 793, "scout_exh_ssc_oivol": 793, "scout_exh_after_drop": 793,
            "scout_exh_bear80_644": 793, "scout_exh_btc_dd30_759": 793, "scout_exh_e2_741": 793, "scout_exh_early_spike_648": 793,
            "scout_exh_squeeze_674": 793, "scout_exh_toppos_771": 793, "scout_exh_wide_585": 793, "scout_exh_tp_shadow_729": 793,
            "scout_nospot_short_727": 793}   # the DIST lines went back to Exit B: tests/test_dist_rollback_807.py
    for m, dl in want.items():
        mod = importlib.import_module(m)
        assert mod.REBASE_DL == dl, m
        assert f"_rb{dl}" in os.path.basename(mod.STATE), m
        assert "RE-BASED 2026-12-19 (DECISION_LOG 794)" in (mod.__doc__ or ""), m
