"""📉 DECISION_LOG 761 — NOSPOT_DD_BTCRSI declared-override entry block (EXH's DL 760 zone on NOSPOT_SHORT, the same cuts, both universes): the pure
judge, config / UI parity, the REAL engine path, and the revert scout."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
from services import nospot as N   # noqa: E402
import test_nospot_short_727 as TN  # noqa: E402

CALLS = []


def _th(**kw):
    return TN._th(**dict(dict(nospot_ddrsi_block_enabled=True), **kw))


def _src(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f:
        return f.read()


def test_judge_zone_shared_cuts_and_fail_open():
    th = _th()
    assert N.ddrsi_block(-20.0, 60.0, th)[0] == N.B_DDRSI                             # EXH's cuts, inclusive
    assert N.ddrsi_block(-19.9, 70.0, th)[0] is None and N.ddrsi_block(-30.0, 59.9, th)[0] is None
    assert N.ddrsi_block(None, 70.0, th)[:2] == (None, True) and N.ddrsi_block(-30.0, None, th)[:2] == (None, True)
    assert N.ddrsi_block(-30.0, 70.0, _th(nospot_ddrsi_block_enabled=False)) == (None, False, "")
    assert N.ddrsi_block(-30.0, 70.0, _th(nospot_ddrsi_block_enabled="yes")) == (None, False, "")
    assert N.ddrsi_block(-26.0, 66.0, _th(exhaustion_ddrsi_btc_dd_max_pct=-25.0, exhaustion_ddrsi_btc_rsi_min=65.0))[0] == N.B_DDRSI   # one place
    assert N.ddrsi_block(-24.0, 66.0, _th(exhaustion_ddrsi_btc_dd_max_pct=-25.0))[0] is None
    assert any("nospot_ddrsi_block_enabled" in e for e in N.nospot_config_errors(_th(nospot_ddrsi_block_enabled="yes")))


def test_config_json_ui_parity():
    import json
    import config as C
    assert type(C.trading_config.thresholds).model_fields["nospot_ddrsi_block_enabled"].default is False
    assert json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]["nospot_ddrsi_block_enabled"] is True
    html = _src("templates/index.html")
    assert html.count('id="config-nsp-ddrsi-enabled"') == 1
    assert "config.thresholds.nospot_ddrsi_block_enabled === true" in html
    assert "nospot_ddrsi_block_enabled: document.getElementById('config-nsp-ddrsi-enabled')?.checked ?? false" in html
    assert "NOSPOT_DD_BTCRSI (DL 761, declared override): ${_bt.nospot_ddrsi_block_enabled === true ? 'ON' : 'OFF'}" in html


def _go(monkeypatch, dd, rsi, enabled=True, rsi_fresh=True):
    import services.trading_engine as TE
    monkeypatch.setattr(TE, "_current_btc_rsi_closed", rsi, raising=False)
    monkeypatch.setattr(TE, "_rh_rsi_fresh", lambda ts, now: rsi_fresh)

    def hook(e):
        async def dd30():
            CALLS.append(1)
            return dd
        e._dist_btc_dd30 = dd30

        async def sh(db, *a):
            return 5000.0
        e._exh_shadow_notional = sh
    return TN._nrun(monkeypatch, k=1, th_kw=dict(nospot_ddrsi_block_enabled=enabled), engine_hook=hook)


def test_engine_blocks_journals_and_never_orders(monkeypatch):
    e, opens, xs, ns, calls, _ = _go(monkeypatch, -31.0, 66.0)
    assert opens == [] and "NOSPOT_DD_BTCRSI" in e.blocks
    assert len(ns) == 1 and ns[0].status == "BLOCKED" and ns[0].block == "NOSPOT_DD_BTCRSI" and "deep drawdown" in ns[0].reason
    assert ns[0].decision_price and ns[0].tp_pct and ns[0].sl_pct and ns[0].atr_pct and ns[0].model_slip_pct is not None      # what the scout prices with
    assert xs[0].block == "EXH_NO_SPOT"                                                                  # EXH's own row unchanged


def test_engine_passes_outside_and_fails_open(monkeypatch):
    e, opens, _, ns, _, _ = _go(monkeypatch, -31.0, 55.0)
    assert len(opens) == 1 and ns[0].status == "OPENED"
    e, opens, _, _, _, _ = _go(monkeypatch, None, 66.0)
    assert len(opens) == 1 and "NOSPOT_DD_BTCRSI_UNREAD" in e.blocks
    e, opens, _, _, _, _ = _go(monkeypatch, -31.0, 66.0, rsi_fresh=False)
    assert len(opens) == 1 and "NOSPOT_DD_BTCRSI_UNREAD" in e.blocks


def test_engine_switch_off_never_reads_nor_blocks(monkeypatch):
    CALLS.clear()
    e, opens, _, _, _, _ = _go(monkeypatch, -31.0, 66.0, enabled=False)
    assert len(opens) == 1 and CALLS == [] and not [b for b in e.blocks if b.startswith("NOSPOT_DD")]


def test_engine_order_after_crowd_before_held():
    src = _src("services/trading_engine.py")
    a = src.index("ok, code, why2 = B.decide_crowd(_gla_chg, th)")
    b = src.index("_dr_code, _dr_unread, _dr_why = B.ddrsi_block(_dr_dd, _dr_rsi, th)")
    c = src.index("try:   # one position per coin — re-read after the reads (EXH's check ran before them)")
    assert a < b < c


def test_revert_scout_loader_cohort_and_hooks(tmp_path):
    import pandas as pd
    import scout_nospot_ddrsi_761 as S
    assert (S.DL, S.LINE, S.KEY) == (761, "NOSPOT_DD_BTCRSI", "FIRST10@761")
    p = tmp_path / "scalpars_decisions_paper_2026-12-15_10-00-00.csv"
    pd.DataFrame([dict(e="NOSPOT", pair="AUSDT", nsp_signal_at="2026-12-15T01:00:00", nsp_block="NOSPOT_DD_BTCRSI", nsp_decision_price=1.0,
                       nsp_tp_pct=5.0, nsp_sl_pct=3.0, nsp_atr_pct=0.3, nsp_model_slip_pct=0.05),
                  dict(e="NOSPOT", pair="BUSDT", nsp_signal_at="2026-12-15T02:00:00", nsp_block="NOSPOT_CROWD"),
                  dict(e="EXHAUSTION", pair="CUSDT", exh_block="EXH_DD_BTCRSI", exh_signal_at="2026-12-15T03:00:00")]).to_csv(p, index=False)
    j = S.journal([str(p)])
    c = S.cohort(j, S.SO._ms("2026-12-14T00:00:00"))
    assert len(c) == 1 and c[0]["pair"] == "AUSDT" and c[0]["exh_tp_pct"] == 5.0 and c[0]["exh_decision_price"] == 1.0
    assert S.verdict([3, -1, -1, -1, -1, 2, 2, -1, -1, -0.5])[0] == "REVERT ALERT"
    assert "import scout_nospot_ddrsi_761 as _snd" in _src("scripts/opportunity_scout.py")
    import observe_registry as R
    assert "scout_nospot_ddrsi_761.py" in R.EXIT
    assert "reports/SCOUT_NOSPOT_DDRSI_761.json" in _src(".gitignore")
