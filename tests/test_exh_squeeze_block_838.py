"""🧨 DECISION_LOG 838 — EXH_SQUEEZE declared-override entry block: the pure rule, config / UI / snapshot parity, the REAL engine judge (blocked →
journaled, never ordered; the funding read only when it decides), the settled-funding reader, the alert scout (funding priced). No network."""
import asyncio
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts", "route_b_signals"), os.path.join(ROOT, "scripts"), ROOT]
from services import exhaustion as X  # noqa: E402
from tests import test_exhaustion_short as TX  # noqa: E402

DAY, H = 86_400_000, 3_600_000


def _th(**kw):
    return TX._th(**dict(dict(exhaustion_squeeze_block_enabled=True), **kw))


def _src(p):
    return open(os.path.join(ROOT, p), encoding="utf-8").read()


def test_rule_table():
    th = _th()
    code, unread, why = X.squeeze_block(-0.02, 0.05, 3.0, "FRENZY", th)
    assert (code, unread) == (X.B_SQUEEZE, False) and "-2.00 %" in why and "0.050" in why and "+3.0 %" in why
    assert X.squeeze_block(-0.015, 0.075, 0.01, None, th)[0] == X.B_SQUEEZE              # both cuts inclusive
    for f, o, r in ((-0.0149, 0.05, 3.0), (0.01, 0.05, 3.0), (-0.02, 0.0751, 3.0), (-0.02, 0.05, 0.0), (-0.02, 0.05, -1.0)):
        assert X.squeeze_block(f, o, r, "FRENZY", th) == (None, False, ""), (f, o, r)
    for f, o, r in ((None, 0.05, 3.0), (-0.02, None, 3.0), (-0.02, 0.05, None), (float("nan"), 0.05, 3.0), ("x", 0.05, 3.0)):
        assert X.squeeze_block(f, o, r, "FRENZY", th)[:2] == (None, True), (f, o, r)       # fail-open, counted
    for f, o, r in ((None, 0.2, 3.0), (None, 0.05, -1.0), (0.0, None, None), (None, 0.2, None)):
        assert X.squeeze_block(f, o, r, "FRENZY", th) == (None, False, ""), (f, o, r)      # a leg that says no settles it
    assert X.squeeze_block(-0.02, 0.05, 3.0, "WIDE", th) == (None, False, "")
    for off in (False, "yes", 1, None):
        assert X.squeeze_block(-0.02, 0.05, 3.0, "FRENZY", _th(exhaustion_squeeze_block_enabled=off)) == (None, False, "")
    own = _th(exhaustion_squeeze_funding_max_pct=-0.5, exhaustion_squeeze_oivol_max=0.2)
    assert X.squeeze_block(-0.006, 0.15, 1.0, "FRENZY", own)[0] == X.B_SQUEEZE


def test_funding_is_needed_only_when_it_decides():
    th = _th()
    assert X.squeeze_needs_funding(0.05, 3.0, "FRENZY", th) and X.squeeze_needs_funding(None, None, None, th)
    assert not X.squeeze_needs_funding(0.2, 3.0, "FRENZY", th) and not X.squeeze_needs_funding(0.05, 0.0, "FRENZY", th)
    assert not X.squeeze_needs_funding(0.05, 3.0, "WIDE", th) and not X.squeeze_needs_funding(0.05, 3.0, "FRENZY", _th(exhaustion_squeeze_block_enabled=False))


def test_same_cuts_as_the_watch_line_674():
    import scout_exh_squeeze_674 as SQ
    p = X.exhaustion_params(_th())
    assert p["squeeze_fund_max"] == pytest.approx(SQ.FUND_MAX * 100) and p["squeeze_oivol_max"] == SQ.OIVOL_MAX
    assert "ARMED as the filter EXH_SQUEEZE" in _src("scripts/scout_exh_squeeze_674.py")


def test_config_ui_exports_and_snapshot():
    import config as C
    import today_stack as TS
    errs = " | ".join(X.exhaustion_config_errors(_th(exhaustion_squeeze_block_enabled="yes", exhaustion_squeeze_funding_max_pct=1.5, exhaustion_squeeze_oivol_max=0)))
    f = type(C.trading_config.thresholds).model_fields
    js = json.loads(_src("trading_config.json"))["thresholds"]
    html = _src("templates/index.html")
    for k, dflt, live, i in (("exhaustion_squeeze_block_enabled", False, True, "config-exh-squeeze-enabled"),
                             ("exhaustion_squeeze_funding_max_pct", -1.5, -1.5, "config-exh-squeeze-funding"),
                             ("exhaustion_squeeze_oivol_max", 0.075, 0.075, "config-exh-squeeze-oivol")):
        assert k in errs and f[k].default == dflt and js[k] == live and TS.ENTRY_SNAPSHOT[k] == live, k
        assert html.count(f'id="{i}"') == 1, i
    assert X.exhaustion_config_errors(C.trading_config.thresholds) == []
    assert "['config-exh-squeeze-funding', 'exhaustion_squeeze_funding_max_pct', -1.5], ['config-exh-squeeze-oivol', 'exhaustion_squeeze_oivol_max', 0.075]" in html
    assert "exhaustion_squeeze_block_enabled: document.getElementById('config-exh-squeeze-enabled')?.checked ?? false" in html
    assert "config.thresholds.exhaustion_squeeze_block_enabled === true" in html
    assert "EXH_SQUEEZE (DL 838, declared override): ${_bt.exhaustion_squeeze_block_enabled === true ? 'ON' : 'OFF'}" in html   # _buildConfigLines → both text exports
    from services import sleeve_status as SS
    assert SS.EXH_REASON["EXH_SQUEEZE"] and SS.EXH_REASON["EXH_SQUEEZE_UNREAD"]


def _go(fund, oi_vol=0.05, ret=4.0, on=True, univ=None):
    import services.trading_engine as TE
    mp, reads = pytest.MonkeyPatch(), []
    real = TE._exh_rules.features
    try:
        mp.setattr(TE._exh_rules, "features", lambda *a, **k: dict(real(*a, **k), ret_1h=ret))
        mp.setattr(TE._exh_rules, "ssc_oivol_block", lambda *a, **k: (False, False, oi_vol))

        def hook(e):
            async def sh(db):
                return 5000.0

            async def cf(pair):
                reads.append(pair)
                return fund
            e._exh_shadow_notional, e._coin_settled_funding = sh, cf
            if univ:
                e._exh_universe_of = lambda pair, sp: univ
        out = TX._run(mp, k=1, th_kw=dict(exhaustion_squeeze_block_enabled=on), oi_rows=[], engine_hook=hook)
        return out + (reads,)
    finally:
        mp.undo()


def test_engine_blocks_journals_and_never_orders():
    e, opens, sig, _, _, reads = _go(-0.02)
    assert opens == [] and e.blocks.count("EXH_SQUEEZE") == 1 and len(reads) == 1
    s = sig[0]
    assert s.status == "BLOCKED" and s.block == "EXH_SQUEEZE" and s.funding_rate == -0.02 and "squeeze still running" in s.reason
    assert s.decision_price and s.tp_pct and s.sl_pct and s.shadow_notional_usd == 5000.0 and s.model_slip_pct is not None


def test_engine_trades_when_a_leg_says_no_unread_or_off():
    for kw, n in ((dict(fund=-0.014), 1), (dict(fund=-0.02, oi_vol=0.2), 0), (dict(fund=-0.02, ret=-1.0), 0), (dict(fund=-0.02, on=False), 0)):
        e, opens, _, _, _, reads = _go(**kw)
        assert len(opens) == 1 and not [b for b in e.blocks if b.startswith("EXH_SQUEEZE")] and len(reads) == n, kw
    for kw in (dict(fund=None), dict(fund=-0.02, oi_vol=None)):
        e, opens, _, _, _, _ = _go(**kw)
        assert len(opens) == 1 and e.blocks.count("EXH_SQUEEZE_UNREAD") == 1 and "EXH_SQUEEZE" not in e.blocks, kw


def test_judged_last_and_only_by_exh():
    src = _src("services/trading_engine.py")
    ot, sq = src.index("_exh_rules.old_top_block(f.get('high_age_h'), universe, th)"), src.index("_exh_rules.squeeze_block(_sq_f")
    assert ot < sq < src.index('logger.warning(f"[EXHAUSTION_SHORT] {pair}: {why} · TP {tp:.2f} % / SL {sl:.2f} %')
    assert src.count("_exh_rules.squeeze_block(") == 1


def test_settled_reader(monkeypatch):
    import services.trading_engine as TE
    e = TE.TradingEngine.__new__(TE.TradingEngine)
    now = int(TE._leash_time.time() * 1000)
    seq, calls = [], []

    async def hist(pair, a, b):
        calls.append((pair, b - a))
        return seq.pop(0) if seq else None
    monkeypatch.setattr(TE.binance_service, "fetch_funding_history", hist)
    monkeypatch.setattr(TE, "_bs_ban_active", lambda: False)
    go = lambda: asyncio.run(e._coin_settled_funding("AUSDT"))  # noqa: E731
    seq[:] = [[(now - 9 * H, 0.001, None), (now - H, -0.02, 1.0)]]
    assert go() == -0.02 and calls == [("AUSDT", DAY)]                                    # the newest settlement, no cache
    calls.clear(); seq[:] = [None, [(now - H, -0.03, None)]]
    assert go() == -0.03 and len(calls) == 2                                              # one failed read does not switch the filter off
    calls.clear(); seq[:] = [[(now - 10 * H, -0.03, None)]]
    assert go() is None and len(calls) == 1                                               # stale
    calls.clear(); assert go() is None and len(calls) == 2
    monkeypatch.setattr(TE, "_bs_ban_active", lambda: True)
    calls.clear(); assert go() is None and len(calls) == 1                                # a ban is not retried


def _bars(t0, path):
    return [[t0 + i * 60_000, *q] for i, q in enumerate(path)]


def test_scout_prices_funding():
    import scout_exh_squeeze_838 as S
    t0 = 1_800_000_000_000 // 60_000 * 60_000
    flat, tp = (1.0, 1.001, 0.999, 1.0), (1.0, 1.0, 0.93, 0.94)
    bars = _bars(t0, [flat] * 10 + [tp])
    fr = [(t0 + 5 * 60_000, -0.02, 1.0), (t0 + 20 * 60_000, -0.02, 1.0)]
    a, why = S.price(1.0, t0, 6.0, 3.0, 0.0, bars, [(t, 0.0, m) for t, _, m in fr])
    b, _ = S.price(1.0, t0, 6.0, 3.0, 0.0, bars, fr)
    assert why == "TP" and b == pytest.approx(a - 2.0)                                     # one settlement held, the one after the exit never counted
    late = [(t0 + 3, -0.02, 1.0), (t0 + 20 * 60_000, 0.0, 1.0)]                             # the settlement at the signal, stamped 3 ms late: never paid
    assert S.price(1.0, t0, 6.0, 3.0, 0.0, bars, late)[0] == pytest.approx(a)
    day = _bars(t0, [flat] * 1442)
    hold = lambda d: S.price(1.0, t0, 6.0, 3.0, 0.0, day, [(t0 + DAY + d, -0.02, 1.0), (t0 + DAY + 8 * H, 0.0, 1.0)])  # noqa: E731
    assert hold(0) == hold(3) and hold(3)[1] == "TIME"                                      # the one at the 24 h limit is paid, late stamp or not
    assert S.price(1.0, t0, 6.0, 3.0, 0.0, bars, fr[:1]) == (None, "FUNDING NOT KNOWN") and S.price(1.0, t0, 6.0, 3.0, 0.0, bars[:5], fr)[0] is None


def test_scout_gate_report_freeze_and_hooks(tmp_path):
    import pandas as pd
    import observe_registry as R
    import scout_exh_squeeze_838 as S
    assert S.gate([1.0] * 4)[0] == "COLLECTING" and S.gate([1.0] * 5)[0] == "REVERT ALERT"
    assert S.gate([-1.0] * 5 + [99.0])[0] == "KEEP" and S.gate([0.0] * 5)[0] == "KEEP"       # only the first 5 decide
    t0 = S.SO._ms("2027-01-01T00:00:00")
    iso = lambda t: pd.Timestamp(t, unit="ms").strftime("%Y-%m-%dT%H:%M:%S")  # noqa: E731
    base = dict(exh_block="EXH_SQUEEZE", exh_decision_price=1.0, exh_tp_pct=6.0, exh_sl_pct=3.0, exh_atr_pct=2.0, exh_model_slip_pct=0.0)
    j = pd.DataFrame([dict(base, pair=f"P{i}USDT", exh_signal_at=iso(t0 + i * DAY)) for i in range(5)]
                     + [dict(base, pair="P0USDT", exh_signal_at=iso(t0 + H)), dict(base, pair="OUSDT", exh_signal_at=iso(t0 - DAY)),
                        dict(base, pair="XUSDT", exh_block="EXH_OLD_TOP", exh_signal_at=iso(t0))])
    n = []

    def fetch(pair, t, now):
        n.append(pair)
        return _bars(t, [(1.0, 1.001, 0.999, 1.0)] * 3 + [(1.0, 1.0, 0.93, 0.94)]), [(t + 9 * H, -0.02, 1.0)]
    kw = dict(floor_ms=t0, fetch_fn=fetch, state_path=str(tmp_path / "s.json"), cache_path=str(tmp_path / "c.json"), now_ms=t0 + 9 * DAY)
    txt = S.report(j, **kw)
    assert "skipped signals 6 (1 repeats" in txt and "priced 5 · 5 won" in txt and "missed so far" in txt and "FROZEN" in txt and "REVERT ALERT" in txt
    assert len(n) == 5 and S.report(j, **kw).count("REVERT ALERT") == 1 and len(n) == 5     # priced paths are cached
    stop = S.report(j, **dict(kw, fetch_fn=lambda *a: (None, None), state_path=None, cache_path=None))
    assert "pricing paused at P0USDT" in stop and "COLLECTING" in stop                       # never skips ahead of an unread one
    gone = S.report(j, **dict(kw, fetch_fn=lambda p, *a: ([], []) if p == "P0USDT" else fetch(p, *a), state_path=None, cache_path=None))
    assert "no data 1" in gone and "priced 4" in gone and "paused" not in gone                  # a delisted coin never stalls the rest
    assert "FROZEN" not in S.report(j, **dict(kw, state_path=str(tmp_path / "no_dir" / "s.json"))) and S.CUTS["squeeze_fund_max"] == -1.5
    assert "NOT EVALUABLE" in S.report(j, floor_ms=None) and "priced 0" in S.report(None, **dict(kw, state_path=None, cache_path=None))
    assert "import scout_exh_squeeze_838 as _sq8" in _src("scripts/opportunity_scout.py") and "scout_exh_squeeze_838.py" in R.EXIT
    gi = _src(".gitignore")
    assert "reports/SCOUT_EXH_SQUEEZE_838.json" in gi and "reports/.exh_squeeze_838_cache.json" in gi
