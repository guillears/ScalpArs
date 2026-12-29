"""🏔 DECISION_LOG 832 — EXH_OLD_TOP declared-override entry block + the switched-off fresh-top size: the pure rules, config / UI / snapshot parity,
the REAL engine judge (blocked → journaled, never ordered), the open path's size wiring, the revert scout."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "route_b_signals"))
from services import exhaustion as X  # noqa: E402
from tests import test_exhaustion_short as TX  # noqa: E402

DAY = 86_400_000


def _th(**kw):
    return TX._th(**dict(dict(exhaustion_old_top_block_enabled=True), **kw))


def _src(p):
    return open(os.path.join(ROOT, p), encoding="utf-8").read()


def test_block_is_strict_frenzy_only_and_fails_open():
    th = _th()
    assert X.old_top_block(0.75, "FRENZY", th) == (None, False, "")                    # exactly 45 min still trades
    assert X.old_top_block(9 / 12, None, th)[0] is None and X.old_top_block(0.0833, "FRENZY", th)[0] is None
    code, unread, why = X.old_top_block(10 / 12, "FRENZY", th)                         # the next 5m bar is blocked
    assert (code, unread) == (X.B_OLD_TOP, False) and "50 min old > 45 min" in why
    assert X.old_top_block(7.25, None, th)[0] == X.B_OLD_TOP
    assert X.old_top_block(7.25, "WIDE", th) == (None, False, "")
    for bad in (None, float("nan"), "x"):
        assert X.old_top_block(bad, "FRENZY", th)[:2] == (None, True)
    assert X.old_top_block(7.25, "FRENZY", _th(exhaustion_old_top_block_enabled=False)) == (None, False, "")
    assert X.old_top_block(7.25, "FRENZY", _th(exhaustion_old_top_block_enabled="yes")) == (None, False, "")
    assert X.old_top_block(1.5, "FRENZY", _th(exhaustion_old_top_max_age_h=2.0))[0] is None


def test_fresh_top_size_is_one_unless_switched_on():
    assert X.fresh_top_mult(0.2, "FRENZY", _th()) == 1.0
    on = _th(exhaustion_fresh_top_size_enabled=True)
    assert X.fresh_top_mult(0.2, "FRENZY", on) == 1.25 and X.fresh_top_mult(0.75, "FRENZY", on) == 1.25
    for age, u in ((0.8334, "FRENZY"), (None, "FRENZY"), (-1.0, "FRENZY"), (0.2, "WIDE")):
        assert X.fresh_top_mult(age, u, on) == 1.0
    assert X.fresh_top_mult(0.2, "FRENZY", _th(exhaustion_fresh_top_size_enabled=True, exhaustion_fresh_top_size_mult=5.0)) == 1.25   # bad → default


def test_config_params_errors_ui_and_snapshot():
    import config as C
    import today_stack as TS
    errs = X.exhaustion_config_errors(_th(exhaustion_old_top_max_age_h=0.0, exhaustion_fresh_top_size_mult=2.0, exhaustion_old_top_block_enabled="yes",
                                          exhaustion_fresh_top_size_enabled=1))
    for k in ("exhaustion_old_top_max_age_h", "exhaustion_fresh_top_size_mult", "exhaustion_old_top_block_enabled", "exhaustion_fresh_top_size_enabled"):
        assert any(k in e for e in errs), k
    f = type(C.trading_config.thresholds).model_fields
    js = json.loads(_src("trading_config.json"))["thresholds"]
    want = dict(exhaustion_old_top_block_enabled=(False, True), exhaustion_old_top_max_age_h=(0.75, 0.75),
                exhaustion_fresh_top_size_enabled=(False, False), exhaustion_fresh_top_size_mult=(1.25, 1.25))
    for k, (dflt, live) in want.items():
        assert f[k].default == dflt and js[k] == live, k
    html = _src("templates/index.html")
    for i in ("config-exh-old-top-enabled", "config-exh-old-top-max-age", "config-exh-fresh-size-enabled", "config-exh-fresh-size-mult"):
        assert html.count(f'id="{i}"') == 1, i
    assert "['config-exh-old-top-max-age', 'exhaustion_old_top_max_age_h', 0.75], ['config-exh-fresh-size-mult', 'exhaustion_fresh_top_size_mult', 1.25]" in html
    for k, i in (("exhaustion_old_top_block_enabled", "config-exh-old-top-enabled"), ("exhaustion_fresh_top_size_enabled", "config-exh-fresh-size-enabled")):
        assert f"{k}: document.getElementById('{i}')?.checked ?? false" in html and f"config.thresholds.{k} === true" in html
    assert "EXH_OLD_TOP (DL 832, declared override): ${_bt.exhaustion_old_top_block_enabled === true ? 'ON' : 'OFF'}" in html
    assert TS.ENTRY_SNAPSHOT["exhaustion_old_top_block_enabled"] is True and TS.ENTRY_SNAPSHOT["exhaustion_old_top_max_age_h"] == 0.75


def _go(age, on=True, univ=None):
    import services.trading_engine as TE
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(TE._exh_rules, "e2_features", lambda rows, T: (12.0, age))

        def hook(e):
            async def sh(db):
                return 5000.0
            e._exh_shadow_notional = sh
            if univ:
                e._exh_universe_of = lambda pair, sp: univ
        return TX._run(mp, k=1, th_kw=dict(exhaustion_old_top_block_enabled=on), oi_rows=[], engine_hook=hook)
    finally:
        mp.undo()


def test_engine_blocks_journals_and_never_orders():
    e, opens, sig, _, _ = _go(1.0)
    assert opens == [] and "EXH_OLD_TOP" in e.blocks
    s = sig[0]
    assert s.status == "BLOCKED" and s.block == "EXH_OLD_TOP" and s.high_age_h == 1.0 and "60 min old" in s.reason
    assert s.decision_price and s.tp_pct and s.sl_pct and s.shadow_notional_usd == 5000.0 and s.model_slip_pct is not None


def test_engine_trades_fresh_tops_unread_and_switch_off():
    for kw in (dict(age=0.75), dict(age=7.0, on=False)):
        e, opens, _, _, _ = _go(**kw)
        assert len(opens) == 1 and not [b for b in e.blocks if b.startswith("EXH_OLD_TOP")], kw
    assert opens[0]["entry_exh_high_age_h"] == 7.0                                     # stamped with the filter off too
    e, opens, _, _, _ = _go(None)
    assert len(opens) == 1 and "EXH_OLD_TOP_UNREAD" in e.blocks and "EXH_OLD_TOP" not in e.blocks


def test_wiring_order_and_size():
    src = _src("services/trading_engine.py")
    dr, ot = src.index("_exh_rules.ddrsi_block(_dr_dd, _dr_rsi, universe, th)"), src.index("_exh_rules.old_top_block(f.get('high_age_h'), universe, th)")
    assert dr < ot < src.index('logger.warning(f"[EXHAUSTION_SHORT] {pair}: {why} · TP {tp:.2f} % / SL {sl:.2f} %')
    assert src.count("_exh_rules.old_top_block(") == 1                                  # EXH's judge only — never NOSPOT's
    sz = src.index("_ft_mult = 1.0 if (_nsp or _ens) else _exh_rules.fresh_top_mult(entry_exh_high_age_h, entry_exh_universe, _th_sg)")
    assert src.rindex("_sg_inv, _sg_lev = _exp['invest'], _exp['lev']", 0, sz) < sz < src.index("cell_mult = max(0.1, min(1.0 if _sg_inv is None", sz)


def _rows(n, net, per_day=2):
    return [(1_800_000_000_000 + i * DAY // per_day, net) for i in range(n)]


def test_revert_gate():
    import scout_exh_old_top_832 as S
    ref = lambda a, b: (1.0, "test")  # noqa: E731
    assert S.verdict(_rows(19, 3.0), ref)[0] == "COLLECTING"
    assert S.verdict(_rows(30, 3.0, per_day=10), ref)[0] == "COLLECTING"                # 3 days only
    assert S.verdict(_rows(20, 1.0), ref)[0] == "REVERT ALERT"
    assert S.verdict(_rows(20, 0.9), ref)[0] == "KEEP"
    assert S.verdict(_rows(20, -0.5), lambda a, b: (-2.0, "test"))[0] == "KEEP"         # better than the kept ones, still a loss avoided
    assert S.kept_ref(None, 0, 1)[0] == S.REF_FALLBACK == 0.89


def test_scout_cohort_report_freeze_and_hooks(monkeypatch, tmp_path):
    import pandas as pd
    import observe_registry as R
    import scout_exh_old_top_832 as S
    t0 = S.SO._ms("2027-01-01T00:00:00")
    iso = lambda t: pd.Timestamp(t, unit="ms").strftime("%Y-%m-%dT%H:%M:%S")  # noqa: E731
    base = dict(exh_block="EXH_OLD_TOP", exh_decision_price=1.0, exh_tp_pct=6.0, exh_sl_pct=3.0, exh_atr_pct=2.0, exh_model_slip_pct=0.05)
    recs = [dict(base, pair=f"P{i}USDT", exh_signal_at=iso(t0 + i * DAY // 2), exh_high_age_h=(5.0 if i == 0 else 1.0)) for i in range(20)]
    j = pd.DataFrame(recs + [recs[0], dict(base, pair="OLDUSDT", exh_signal_at=iso(t0 - DAY)), dict(base, pair="EUSDT", exh_block="EXH_E2", exh_signal_at=iso(t0))])
    assert len(S.cohort(j, t0)) == 20 and S.cohort(j, None) == []
    monkeypatch.setattr(S.SO, "price_signal", lambda *a, **k: (2.0, "TP"))
    monkeypatch.setattr(S.SO, "_save", lambda *a, **k: None)
    fills = pd.DataFrame([dict(opened_at=iso(t0 + DAY), entry_exh_high_age_h=a, is_paper=p, pnl_percentage=x)
                          for a, p, x in ((0.2, False, 5.0), (0.75, False, -2.0), (3.0, False, 9.0), (0.2, True, 9.0))])
    monkeypatch.setattr(S, "kept_ref", lambda f, a, b: (0.5, "test"))
    st = str(tmp_path / "s.json")
    last = t0 + 19 * DAY // 2
    txt = S.report(j, fills, now_ms=last + DAY, state_path=st, floor_ms=t0, fills_ms=last + 9 * DAY)
    assert "settling" in txt and "missed so far" in txt and not os.path.exists(st)
    assert "under a top > 3 h old: 1 · mean +2.00 %" in txt
    assert "2/20 · WR 50 % · mean +1.50 % · Σ +3.00 %" in txt                          # old tops and paper fills never counted
    assert "FROZEN" in (txt := S.report(j, fills, now_ms=last + 3 * DAY, state_path=st, floor_ms=t0, fills_ms=last + 9 * DAY)) and "REVERT ALERT" in txt
    st2 = str(tmp_path / "s2.json")                                                   # an orders export older than the window never freezes
    assert "settling" in S.report(j, fills, now_ms=last + 9 * DAY, state_path=st2, floor_ms=t0, fills_ms=last + DAY) and not os.path.exists(st2)
    rep = [dict(pair="AUSDT", _t=t0), dict(pair="AUSDT", _t=t0 + DAY // 2), dict(pair="BUSDT", _t=t0 + DAY // 2), dict(pair="AUSDT", _t=t0 + DAY)]
    assert [r["_t"] for r in S.one_per_coin(rep)[0]] == [t0, t0 + DAY // 2, t0 + DAY] and S.one_per_coin(rep)[1] == 1
    assert S.orders_ms(["x/scalpars_orders_live_2026-12-23_14-20-17.csv"]) == S.SO._ms("2026-12-23T14:20:17") and S.orders_ms([]) is None
    monkeypatch.setattr(S.SO, "price_signal", lambda *a, **k: (-9.0, "SL"))
    assert "FROZEN" in (txt := S.report(j, fills, now_ms=last + 9 * DAY, state_path=st, floor_ms=t0, fills_ms=last + 9 * DAY)) and "REVERT ALERT" in txt   # read once
    assert "NOT EVALUABLE" in S.report(j, fills, floor_ms=None)
    many = pd.concat([fills.iloc[:1]] * 20)
    assert "READY" in S.fresh_line(many, t0) and "keep the 1.25× size off" in S.fresh_line(many.assign(pnl_percentage=-1.0), t0)
    assert "import scout_exh_old_top_832 as _sot" in _src("scripts/opportunity_scout.py")
    import scout_exhaustion_short as SC
    assert "exh_high_age_h" in SC.DEC_COLS
    assert "scout_exh_old_top_832.py" in R.EXIT and "reports/SCOUT_EXH_OLD_TOP_832.json" in _src(".gitignore")
