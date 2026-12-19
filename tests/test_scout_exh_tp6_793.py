"""🎯🔒 DECISION_LOG 793 — EXH TP cap 7 → 6 (config) + its revert gate and the 👁 EXH_TP5_X075 watch (pure parts)."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import scout_exh_tp6_793 as S  # noqa: E402

DAY = 86_400_000


def test_config_cap_6_and_comment():
    th = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert th["exhaustion_tp_cap_pct"] == 6.0 and th["exhaustion_tp_atr_mult"] == 20.0
    assert th["exhaustion_invest_mult"] == 0.5 and th["exhaustion_lev_mult"] == 0.25          # size unchanged
    assert "DECISION_LOG 793" in open(os.path.join(ROOT, "config.py")).read()


def test_era_and_tp7_level():
    assert S.era_793(6.0) and S.era_793(3.2) and not S.era_793(7.0) and not S.era_793(None)
    assert S.tp_old(0.5) == 7.0 and S.tp_old(0.2) == 4.0 and S.tp_old(None) is None


def test_gate_waits_for_30_fills_on_10_days():
    rows = [(d, -1.0) for d in range(9) for _ in range(4)]                                   # 36 fills, 9 days
    assert S.gate_k(rows)[0] == "COLLECTING"
    rows = [(d, -1.0) for d in range(10) for _ in range(3)]                                  # 30 fills, 10 days, all worse
    st, txt, k = S.gate_k(rows)
    assert st == "REVERT" and k == 30 and "TP 6 − TP 7" in txt
    assert S.gate_k([(d, 0.5) for d in range(10) for _ in range(3)])[0] == "KEEP"


def test_watch_lines_one_size():
    t0 = 1_800_000_000_000
    watch = [(t0 + i * DAY, 6.0, t0 + i * DAY, 5.0) for i in range(5)]
    out = S.watch_lines(watch, t0, t0 + 4 * DAY)
    assert any("TODAY TP 6 @ 0.5 × 5×" in x for x in out) and any("WATCH TP 5 @ 0.75 × 5×" in x for x in out)
    a = S.one_size([(t, v) for t, v, _, _ in watch], t0 // DAY, (t0 + 4 * DAY) // DAY, S.X_TODAY)
    assert abs(a[0] - (1 + 6.0 * S.X_TODAY / 100 - 1) * 100) < 1e-9                         # one fill a day → that day's return
    assert S.watch_lines([], t0, t0)[-1].strip() == "no priced fills yet."
