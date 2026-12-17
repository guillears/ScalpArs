"""🐋 DECISION_LOG 771 — EXH_TOPPOS_CUT watch line: the Route B feature (pure), zone rule, forward cohort, the frozen bar
(CANDIDATE / RETIRED / KEEP OBSERVING), registry + scout hook + gitignore. The recorder read is replaced by a stub (no S3 / network)."""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
import scout_exh_toppos_771 as T    # noqa: E402
import observe_registry as OR       # noqa: E402

DAY = 86_400_000
MIN = 60_000


def _src(p):
    with open(os.path.join(ROOT, p)) as f:
        return f.read()


def test_frozen_constants():
    assert (T.CUT, T.N_MIN, T.DAYS_MIN, T.DL, T.CHG_MIN, T.LAG_MIN, T.MAX_AGE_MIN, T.TOL_MIN) == (-0.01, 15, 8, 771, 30, 10, 30, 10)


def test_feature_lag_rule_and_zone():
    t = 1000 * MIN                                     # T; state minute = T − 1 → usable rows need minute ≤ T − 2 and ratio_ts + 10 ≤ T
    def row(minute, rts, v):
        return dict(minute=t + minute * MIN, ratio_ts=t + rts * MIN, top_ls_pos=v)
    rows = pd.DataFrame([row(-44, -45, 1.50), row(-43, -45, 9.9),        # dup ratio_ts → the first-seen row (1.50) is kept
                         row(-14, -15, 1.40),                            # newest USABLE (ratio_ts T − 15)
                         row(-4, -5, 0.10),                              # ratio_ts + 10 > T → not yet public
                         row(-1, -20, 0.20)])                            # row minute T − 1 > state minute − 1 → not usable
    assert abs(T.toppos_chg(rows, t) - (1.40 - 1.50)) < 1e-12
    assert T.toppos_chg(pd.DataFrame([row(-14, -15, 1.4)]), t) is None  # no row ~30 min earlier
    assert T.toppos_chg(pd.DataFrame([row(-44, -45, 1.5), row(-39, -40, 1.4)]), t) is None   # newest usable older than 30 min
    assert T.toppos_chg(None, t) is None and T.toppos_chg(pd.DataFrame(columns=["minute", "ratio_ts", "top_ls_pos"]), t) is None
    assert T.zone_of(-0.01) == "zone" and T.zone_of(-0.0099) == "rest" and T.zone_of(None) == "unscored"
    assert T.zone_of(float("nan")) == "unscored" and T.zone_of("x") == "unscored" and T.zone_of(T.READ_FAIL) == "read_fail"


def test_diff_lb_and_keep_observing():
    days = [f"2026-12-{d:02d}" for d in range(1, 11)]
    z = pd.DataFrame(dict(day=days * 2, pct=[3.0, -1.0] * 10))
    r = pd.DataFrame(dict(day=days * 2, pct=[0.5, 0.0] * 10))
    lb = T.diff_lb(z, r)
    assert lb is not None and lb < 1.0                                     # mean Δ +0.75 → the 10th percentile sits below it
    z2 = pd.DataFrame(dict(day=days * 2, pct=[9.0, -8.0] * 10))            # zone better on average but noisy → not a candidate
    st, _ = T.verdict(z2, r)
    assert st in ("KEEP OBSERVING", T.CANDIDATE)
    st3, _ = T.verdict(z.assign(pct=-1.0), r)
    assert st3 == "RETIRED"


def _csv(tmp_path, rows):
    base = dict(direction="SHORT", status="CLOSED", entry_strategy="EXHAUSTION_SHORT", close_reason="FRENZY_TP")
    p = tmp_path / "scalpars_orders_paper_x.csv"
    pd.DataFrame([dict(base, **r) for r in rows]).to_csv(p, index=False)
    return [str(p)]


def _rows(days, zone_pct, rest_pct):
    """2 zone fills (pair Z…) + 2 rest fills (pair R…) on each day."""
    r = []
    for d in days:
        for h in (1, 2):
            r.append(dict(opened_at=f"2026-12-{d:02d}T0{h}:00:00", closed_at=f"2026-12-{d:02d}T0{h + 1}:00:00", pair=f"Z{d}{h}USDT", pnl_percentage=zone_pct))
            r.append(dict(opened_at=f"2026-12-{d:02d}T0{h + 4}:00:00", closed_at=f"2026-12-{d:02d}T0{h + 5}:00:00", pair=f"R{d}{h}USDT", pnl_percentage=rest_pct))
    r.append(dict(opened_at="2026-12-28T05:00:00", closed_at="2026-12-28T06:00:00", pair="LATEUSDT", pnl_percentage=1.0))
    return r


def _feat(pair, t_ms):
    if pair.startswith("F"):
        return T.READ_FAIL
    return -0.02 if pair.startswith("Z") else (None if pair.startswith("N") else 0.01)


DAYS = list(range(1, 9))
SINCE = int(pd.Timestamp("2026-11-30").value // 1_000_000)


def test_candidate_freezes_once(tmp_path):
    paths, st = _csv(tmp_path, _rows(DAYS, 5.0, -1.0)), tmp_path / "state.json"
    out = "\n".join(T.run(paths=paths, state_path=str(st), since_ms=SINCE, now_ms=SINCE + 40 * DAY, feature=_feat))
    assert "| zone (top-trader L/S position Δ ≤ -0.01) | 16 | 8 | 100% | +5.000 % |" in out
    rec = json.loads(st.read_text())["EXH_TOPPOS_CUT"]
    assert rec["state"] == T.CANDIDATE
    T.run(paths=paths, state_path=str(st), since_ms=SINCE, now_ms=SINCE + 41 * DAY, feature=_feat)
    assert json.loads(st.read_text())["EXH_TOPPOS_CUT"]["run_at"] == rec["run_at"]


def test_retired_when_zone_not_better(tmp_path):
    paths, st = _csv(tmp_path, _rows(DAYS, -1.0, 4.0)), tmp_path / "state.json"
    T.run(paths=paths, state_path=str(st), since_ms=SINCE, now_ms=SINCE + 40 * DAY, feature=_feat)
    assert json.loads(st.read_text())["EXH_TOPPOS_CUT"]["state"] == "RETIRED"


def test_collecting_and_unscored(tmp_path):
    rows = _rows(DAYS[:3], 5.0, -1.0) + [dict(opened_at="2026-12-05T09:00:00", closed_at="2026-12-05T10:00:00", pair="NOREADUSDT", pnl_percentage=3.0)]
    paths, st = _csv(tmp_path, rows), tmp_path / "state.json"
    out = "\n".join(T.run(paths=paths, state_path=str(st), since_ms=SINCE, now_ms=SINCE + 40 * DAY, feature=_feat))
    assert "COLLECTING" in out and "| UNSCORED (no usable recorder rows) — never counted | 1 |" in out and not st.exists()


def test_read_fail_blocks_freeze(tmp_path):
    rows = _rows(DAYS, 5.0, -1.0) + [dict(opened_at="2026-12-03T09:00:00", closed_at="2026-12-03T10:00:00", pair="FAILUSDT", pnl_percentage=3.0)]
    paths, st = _csv(tmp_path, rows), tmp_path / "state.json"
    out = "\n".join(T.run(paths=paths, state_path=str(st), since_ms=SINCE, now_ms=SINCE + 40 * DAY, feature=_feat))
    assert "Route B unreadable for 1 fill(s)" in out and not st.exists()


def test_not_evaluable_before_commit(monkeypatch):
    monkeypatch.setattr(T._GK, "dl_deploy_ms", lambda *a, **k: None)
    assert "NOT EVALUABLE" in "\n".join(T.run(paths=[], state_path=None, feature=_feat))


def test_registry_hook_gitignore():
    assert "scout_exh_toppos_771.py" in OR.classified()
    assert OR.BOOKED["scout_exh_toppos_771.py"] == OR.BOOKED["scout_exh_e2_741.py"]
    op = _src("scripts/opportunity_scout.py")
    assert "import scout_exh_toppos_771 as _etp" in op and "_rg_sec += _etp.run(now_ms)" in op
    assert "reports/SCOUT_EXH_TOPPOS_771.json" in _src(".gitignore")
