"""🕯 DECISION_LOG 741 — EXH_E2 watch line: features, zone rule, forward cohort, frozen two-step bar, risk read, registry + scout hook."""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
import scout_exh_e2_741 as B          # noqa: E402
import observe_registry as OR         # noqa: E402

DAY, H, M = 86_400_000, 3_600_000, 60_000


def _src(p):
    with open(os.path.join(ROOT, p)) as f:
        return f.read()


def _bars(te, run_pct, high_age_h):
    """24 h of flat 1m bars at 100 with the 24 h high (110) `high_age_h` before entry; the last 3 h rise by run_pct."""
    t0 = te // M * M; out = []
    for k in range(24 * 60):
        t = t0 - 24 * H + k * M
        o = c = 100.0
        if t >= t0 - 3 * H:
            o = 100.0 if t == t0 - 3 * H else 100.0 * (1 + run_pct / 100)
            c = 100.0 * (1 + run_pct / 100)
        h = 110.0 if t == t0 - int(high_age_h * H) // M * M else max(o, c)
        out.append([t, o, h, min(o, c), c])
    return out


def test_frozen_constants():
    assert (B.RUNUP_MAX, B.HIGH_AGE_MIN_H, B.BE_WR, B.READS, B.DL) == (5.0, 1.0, 0.481, ((15, 8), (30, 10)), 741)


def test_features_and_zone():
    te = int(pd.Timestamp("2026-12-05 12:00:30").value // 1_000_000)
    run, age = B.features(_bars(te, 3.0, 2.0), te)
    assert abs(run - 3.0) < 1e-9 and abs(age - 2.0) < 1e-9
    assert B.zone_of(run, age) == "zone"
    assert B.zone_of(8.0, 2.0) == "rest" and B.zone_of(3.0, 0.5) == "rest" and B.zone_of(5.0, 1.01) == "zone"
    assert B.zone_of(5.01, 2.0) == "rest" and B.zone_of(4.0, 1.0) == "rest"
    assert B.features(_bars(te, 3.0, 2.0)[:600], te) == (None, None) and B.zone_of(None, 1.0) == "unscored"


def _csv(tmp_path, rows):
    base = dict(direction="SHORT", status="CLOSED", entry_strategy="EXHAUSTION_SHORT", close_reason="FRENZY_TP")
    p = tmp_path / "scalpars_orders_paper_x.csv"
    pd.DataFrame([dict(base, **r) for r in rows]).to_csv(p, index=False)
    return [str(p)]


def _rows(n_days, zone_pct, rest_pct, per_day=2):
    r = []
    for d in range(n_days):
        for h in range(per_day):
            r.append(dict(opened_at=f"2026-12-{d + 1:02d}T0{h + 1}:00:00", closed_at=f"2026-12-{d + 1:02d}T0{h + 2}:00:00",
                          pair=f"Z{d}{h}USDT", pnl_percentage=zone_pct))
        r.append(dict(opened_at=f"2026-12-{d + 1:02d}T07:00:00", closed_at=f"2026-12-{d + 1:02d}T08:00:00", pair=f"R{d}USDT", pnl_percentage=rest_pct))
    return r


def _bars_fn(pair, te, now):
    return _bars(te, 3.0, 2.0) if pair.startswith("Z") else _bars(te, 12.0, 0.2)


def test_forward_cohort_freezes_once_with_risk_read(tmp_path):
    rows = _rows(9, -3.0, 4.0)
    rows.append(dict(opened_at="2026-12-20T05:00:00", closed_at="2026-12-20T06:00:00", pair="R99USDT", pnl_percentage=1.0))
    rows.append(dict(opened_at="2026-11-01T05:00:00", closed_at="2026-11-01T06:00:00", pair="ZOLDUSDT", pnl_percentage=-9.0))  # before the floor
    paths, st = _csv(tmp_path, rows), tmp_path / "state.json"
    since = int(pd.Timestamp("2026-11-30").value // 1_000_000)
    out = "\n".join(B.run(paths=paths, state_path=str(st), since_ms=since, now_ms=since + 40 * DAY, bars_fn=_bars_fn))
    assert "| zone (small run-up under an old 24 h high) | 18 | 9 | 0% | -3.000 % |" in out and "ZOLD" not in out
    rec = json.loads(st.read_text())["EXH_E2"]
    assert rec["state"] == B.CANDIDATE and "DCR" in rec["detail"] and "max DD" in rec["detail"]
    out2 = "\n".join(B.run(paths=paths, state_path=str(st), since_ms=since, now_ms=since + 41 * DAY, bars_fn=_bars_fn))
    assert json.loads(st.read_text())["EXH_E2"]["run_at"] == rec["run_at"] and "Frozen verdict @ 15" in out2


def test_retired_when_zone_not_worse_and_stopped_fetch_defers(tmp_path):
    rows = _rows(9, 5.0, 4.0) + [dict(opened_at="2026-12-20T05:00:00", closed_at="2026-12-20T06:00:00", pair="R99USDT", pnl_percentage=1.0)]
    paths, st = _csv(tmp_path, rows), tmp_path / "state.json"
    since = int(pd.Timestamp("2026-11-30").value // 1_000_000)
    out = "\n".join(B.run(paths=paths, state_path=str(st), since_ms=since, now_ms=since + 40 * DAY,
                          bars_fn=lambda p, t, n: None if p == "Z00USDT" else _bars_fn(p, t, n)))
    assert "freezing deferred" in out and not st.exists()
    B.run(paths=paths, state_path=str(st), since_ms=since, now_ms=since + 40 * DAY, bars_fn=_bars_fn)
    assert json.loads(st.read_text())["EXH_E2"]["state"] == "RETIRED"


def test_not_evaluable_before_commit(monkeypatch):
    monkeypatch.setattr(B._GK, "dl_deploy_ms", lambda *a, **k: None)
    assert "NOT EVALUABLE" in "\n".join(B.run(paths=[], state_path=None))


def test_registry_hook_gitignore():
    assert "scout_exh_e2_741.py" in OR.classified()
    assert OR.BOOKED["scout_exh_e2_741.py"] == OR.BOOKED["scout_exh_early_spike_648.py"]
    op = _src("scripts/opportunity_scout.py")
    assert "import scout_exh_e2_741 as _ee2" in op and "_rg_sec += _ee2.run(now_ms)" in op
    assert "reports/SCOUT_EXH_E2_741.json" in _src(".gitignore")


def test_second_read_after_keep_observing_and_no_data_is_unscored(tmp_path):
    # zone avg −1 vs rest +4 with ~50 % zone WR → KEEP OBSERVING at 15, then a second frozen read at 30 / 10
    rows = []
    for d in range(16):
        for h, pct in ((1, 2.0), (2, -4.0)):
            rows.append(dict(opened_at=f"2026-12-{d + 1:02d}T0{h}:00:00", closed_at=f"2026-12-{d + 1:02d}T0{h + 1}:00:00",
                             pair=f"Z{d}{h}USDT", pnl_percentage=pct))
        rows.append(dict(opened_at=f"2026-12-{d + 1:02d}T07:00:00", closed_at=f"2026-12-{d + 1:02d}T08:00:00", pair=f"R{d}USDT", pnl_percentage=4.0))
    rows.append(dict(opened_at="2026-12-20T05:00:00", closed_at="2026-12-20T06:00:00", pair="NODATAUSDT", pnl_percentage=1.0))
    rows.append(dict(opened_at="2026-12-28T05:00:00", closed_at="2026-12-28T06:00:00", pair="R99USDT", pnl_percentage=1.0))
    paths, st = _csv(tmp_path, rows), tmp_path / "state.json"
    since = int(pd.Timestamp("2026-11-30").value // 1_000_000)
    fn = lambda p, t, n: [] if p == "NODATAUSDT" else _bars_fn(p, t, n)
    out = "\n".join(B.run(paths=paths, state_path=str(st), since_ms=since, now_ms=since + 40 * DAY, bars_fn=fn))
    cur = json.loads(st.read_text())
    assert cur["EXH_E2"]["state"] == "KEEP OBSERVING" and cur["EXH_E2@30"]["state"] in ("KEEP OBSERVING", B.CANDIDATE, "RETIRED")
    assert "| UNSCORED (no 24 h of 1m) — never counted | 1 |" in out and "freezing deferred" not in out
