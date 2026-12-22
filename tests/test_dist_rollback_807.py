"""↩ DECISION_LOG 807 — the DL 792 DIST trail rolled back to Exit B at 0.5 × 5×: live config, a new fill runs the TP again, a trail row still
finishes on its trail, and the DIST watch lines read Exit B rows only (pre-794 states). No network."""
import importlib
import json
import os
import sys
from types import SimpleNamespace as NS

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import scout_gatekit as GK                 # noqa: E402
import observe_registry as OR              # noqa: E402
from services import distribution as D     # noqa: E402

TH = NS(**json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"])


def test_new_fill_runs_exit_b_and_an_open_trail_row_keeps_its_trail():
    assert D.distribution_trail_k_for(TH, 3.8) is None
    row = dict(distribution_trail_k=None, entry_atr_pct=3.8, entry_dist_tp_pct=10.0, entry_dist_sl_pct=5.0)
    assert D.distribution_exit_for(100.0, 99.9, 5, TH, row, pnl=0.0, peak=4.05)[0] is False           # MIRA 12-22: held, not sold at +0.06
    assert D.distribution_exit_for(100.0, 90.0, 5, TH, row, pnl=9.9, peak=9.9)[:2] == (True, "FRENZY_TP")
    assert D.distribution_exit_for(100.0, 105.0, 5, TH, row, pnl=-5.1, peak=4.0)[:2] == (True, "STOP_LOSS")
    assert D.distribution_exit_for(100.0, 99.9, 5, TH, dict(row, distribution_trail_k=1.0), pnl=0.0, peak=4.05)[:2] == (True, "DIST_TRAIL")


def test_size_equals_exhaustion():
    p = D.distribution_params(TH)
    assert (p["invest"], p["lev"]) == (0.5, 0.25) == (TH.exhaustion_invest_mult, TH.exhaustion_lev_mult)


def test_exit_b_rows_drops_only_trail_rows():
    a = pd.DataFrame(dict(pair=list("ABC"), distribution_trail_k=[None, 1.0, 0.0]))
    assert GK.exit_b_rows(a).pair.tolist() == ["A", "C"]
    b = a.drop(columns=["distribution_trail_k"])
    assert GK.exit_b_rows(b) is b and GK.exit_b_rows(a.iloc[:0]).empty


def test_dist_lines_are_back_on_their_exit_b_state_and_not_stale():
    for m in ("scout_dist_tp_shadow", "scout_dist_thin_crash_724", "scout_dist_crash_funding_651", "scout_distribution_586"):
        mod = importlib.import_module(m)
        assert "rb792" not in mod.STATE and not hasattr(mod, "REBASE_DL"), m
        assert "exit_b_rows" in open(mod.__file__, encoding="utf-8").read(), m
    import quick_tp_ticks as Q
    import scout_dist_quick_tp_721 as DQ
    fr = pd.DataFrame(dict(pair=["AUSDT", "BUSDT"], opened_at=["2026-12-20 01:00:00"] * 2, te=[1, 2], E=[100.0] * 2, booked=[1.0] * 2,
                           tc=[9, 9], open=[False] * 2, distribution_trail_k=[1.0, None], entry_dist_tp_pct=[10.0] * 2))
    seen = []
    Q.price_rows(fr, DQ.CFG, 0, fetch_fn=lambda pair, te, win=None, now_ms=None: seen.append(pair) or ("OK", []))
    assert seen == ["BUSDT"]
    rows = {r[0]: r for r in OR.status(vars(TH))}
    assert all(r[4] == "OK" for f, r in rows.items() if "dist" in f)
    assert "scout_dist_trail_792.py" in OR.NONE and "scout_dist_trail_792.py" not in OR.EXIT
    assert "import scout_dist_trail_792" not in open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()
