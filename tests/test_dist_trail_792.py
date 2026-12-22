"""🪢 DECISION_LOG 792 — DIST trail (momentum-long runner mirrored for a short) + HT size: pure rules, resting TP, config, revert-gate maths."""
import json
import os
import re
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]

from services import distribution as D  # noqa: E402

TH_ON = SimpleNamespace(distribution_trail_enabled=True, distribution_trail_arm_pct=0.4, distribution_trail_atr_mult=1.0,
                        distribution_trail_floor_pct=0.1, distribution_sl_cap_pct=6.0, distribution_tp_cap_pct=10.0, distribution_max_hold_hours=24.0)
ROW = dict(distribution_trail_k=1.0, entry_atr_pct=1.0, entry_dist_tp_pct=8.0, entry_dist_sl_pct=5.0)


def test_k_for_needs_switch_and_atr():
    assert D.distribution_trail_k_for(TH_ON, 2.5) == 1.0
    assert D.distribution_trail_k_for(TH_ON, None) is None
    assert D.distribution_trail_k_for(TH_ON, 0) is None
    assert D.distribution_trail_k_for(SimpleNamespace(distribution_trail_enabled=False), 2.5) is None
    assert D.distribution_trail_k_for(SimpleNamespace(), 2.5) is None          # missing key = code default OFF


def test_line_arms_at_arm_and_floors():
    assert D.distribution_trail_line(0.39, 1.0, 1.0, 0.4, 0.1) is None
    assert D.distribution_trail_line(3.0, 1.0, 1.0, 0.4, 0.1) == 2.0
    assert D.distribution_trail_line(0.5, 1.0, 3.0, 0.4, 0.1) == 0.1         # best − k·ATR below the floor → the floor


def test_exit_trail_branch():
    e = 100.0
    # armed (best 3) and P&L falls to the line 2.0 → DIST_TRAIL at the line
    c, why, line = D.distribution_exit_for(e, 98.0, 60, TH_ON, row=ROW, pnl=1.9, peak=3.0)
    assert (c, why, line) == (True, "DIST_TRAIL", 2.0)
    # armed but above the line → hold, the line is reported
    c, why, line = D.distribution_exit_for(e, 97.5, 60, TH_ON, row=ROW, pnl=2.5, peak=3.0)
    assert (c, why, line) == (False, "DIST_TRAIL", 2.0)
    # never a TP on a trail row: price far below the row's 8 % TP, still armed → no FRENZY_TP
    c, why, _ = D.distribution_exit_for(e, 90.0, 60, TH_ON, row=ROW, pnl=9.8, peak=9.9)
    assert not c and why == "DIST_TRAIL"
    # not armed yet → no trail exit (only stop / time)
    c, why, _ = D.distribution_exit_for(e, 100.1, 60, TH_ON, row=ROW, pnl=-0.2, peak=0.3)
    assert not c
    # the price stop wins first (row's 5 %)
    c, why, _ = D.distribution_exit_for(e, 105.1, 60, TH_ON, row=ROW, pnl=-5.3, peak=3.0)
    assert (c, why) == (True, "STOP_LOSS")
    # time exit unchanged
    c, why, _ = D.distribution_exit_for(e, 99.0, 24 * 60, TH_ON, row=ROW, pnl=0.8, peak=1.0)
    assert (c, why) == (True, "MAX_HOLD_TIME")
    # P&L unknown → stop / time only, never a trail exit
    c, why, _ = D.distribution_exit_for(e, 99.0, 60, TH_ON, row=ROW)
    assert not c
    # a P&L of exactly 0 counts as known (no truthiness bug): best = max(peak, pnl)
    c, why, line = D.distribution_exit_for(e, 100.0, 60, TH_ON, row=ROW, pnl=0.0, peak=0.0)
    assert not c


def test_exit_b_row_unchanged():
    row = dict(ROW, distribution_trail_k=None)
    c, why, line = D.distribution_exit_for(100.0, 91.9, 60, TH_ON, row=row, pnl=8.0, peak=8.0)
    assert (c, why, line) == (True, "FRENZY_TP", 8.0)
    c, why, _ = D.distribution_exit_for(100.0, 91.9, 60, TH_ON, row=row, resting_tp=True, pnl=8.0, peak=8.0)
    assert not c                                                               # the resting maker limit books it


def test_trail_row_never_rests_a_tp():
    from services import resting_tp as RT
    th = SimpleNamespace(resting_tp_distribution_enabled=True, distribution_tp_cap_pct=10.0, distribution_sl_cap_pct=6.0)
    base = SimpleNamespace(entry_strategy="DISTRIBUTION_SHORT", entry_price=1.0, quantity=1000.0, entry_fee=0.5, entry_dist_tp_pct=8.0,
                           entry_dist_sl_pct=5.0, exit_override_at=None, manual_exit_mode=None, pattern_fixed_tp_pct=None)
    assert RT.rtp_row_target(th, base) is not None
    tr = SimpleNamespace(**vars(base), distribution_trail_k=1.0, entry_atr_pct=2.0)
    assert RT.rtp_row_target(th, tr) is None


def test_config_errors_and_live_json():
    bad = SimpleNamespace(**{**vars(TH_ON), "distribution_trail_floor_pct": 0.5})
    assert any("distribution_trail_floor_pct" in e for e in D.distribution_config_errors(bad))
    th = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert th["distribution_trail_enabled"] is False and th["distribution_invest_mult"] == 0.5 and th["distribution_lev_mult"] == 0.25   # ↩ (807) rolled back
    assert D.distribution_config_errors(SimpleNamespace(**th)) == []            # incl. the backstop / liquidation check


def test_config_py_defaults_and_ui_wiring():
    import config
    c = config.TradingThresholds() if hasattr(config, "TradingThresholds") else None
    src = open(os.path.join(ROOT, "config.py")).read()
    for k, v in (("distribution_trail_enabled", "False"), ("distribution_trail_arm_pct", "0.40"), ("distribution_trail_atr_mult", "1.0"),
                 ("distribution_trail_floor_pct", "0.10")):
        assert re.search(rf"^\s+{k}: \w+ = {re.escape(v)}", src, re.M), k
    html = open(os.path.join(ROOT, "templates", "index.html")).read()
    for i in ("config-dist-trail-enabled", "config-dist-trail-arm", "config-dist-trail-k", "config-dist-trail-floor"):
        assert html.count(f'id="{i}"') == 1, i
    assert "distribution_trail_enabled: document.getElementById('config-dist-trail-enabled')" in html
    assert "['config-dist-trail-arm', 'distribution_trail_arm_pct', 0.4]" in html
    main = open(os.path.join(ROOT, "main.py")).read()
    assert main.count('"distribution_trail_k": getattr(o, \'distribution_trail_k\', None)') == 2


def test_model_column_and_migration():
    import models
    assert "distribution_trail_k" in [c.name for c in models.Order.__table__.columns]
    assert "('distribution_trail_k', 'FLOAT')" in open(os.path.join(ROOT, "database.py")).read()


def test_scout_gate_maths():
    import scout_dist_trail_792 as S
    r = SimpleNamespace(pnl_percentage=2.0, funding_fee_usd=-10.0, notional_value=1000.0)
    assert abs(S.booked_price_only(r) - 3.0) < 1e-12                           # paid 1 % funding → price-only +3
    rows = [(d, 1.0) for d in range(8) for _ in range(3)]                      # 24 fills on 8 days, all +1
    st, txt, n = S.verdict(rows)
    assert st == "KEEP" and n == 22                                            # 20 fills span 7 days → waits for the 8th day (fill 22)
    rows = [(d, -1.0) for d in range(8) for _ in range(3)]
    assert S.verdict(rows)[0] == "REVERT"
    assert S.verdict([(0, -1.0)] * 25)[0] is None                              # 1 day only → still collecting


def test_scout_reprices_booked_with_slippage_and_floor_clamp():
    from services.exhaustion import gate_net_pct
    assert gate_net_pct(2.0, "DIST_TRAIL", 0.1, 0.05) < 2.0 - 0.1                 # entry leg + taker exit slip charged
    th = SimpleNamespace(**{**vars(TH_ON), "distribution_trail_floor_pct": 0.5})     # hand-edited floor ≥ arm
    k, a, arm, fl = D.distribution_trail_params(ROW, th)
    assert fl < arm
