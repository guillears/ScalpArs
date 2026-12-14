"""📉 DECISION_LOG 759 — EXH_BTC_DD30 watch line: zone rule from the entry stamp, episodes, forward cohort, the frozen bar
(HALF-SIZE CANDIDATE / RETIRED / KEEP OBSERVING), registry + scout hook + gitignore."""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
import scout_exh_btc_dd30_759 as B    # noqa: E402
import observe_registry as OR         # noqa: E402

DAY = 86_400_000


def _src(p):
    with open(os.path.join(ROOT, p)) as f:
        return f.read()


def test_frozen_constants():
    assert (B.CUT, B.CUT_SENS, B.N_MIN, B.DAYS_MIN, B.EP_MIN, B.EP_GAP_D, B.DL) == (-30.0, -35.0, 15, 8, 2, 3, 759)


def test_zone_and_episodes():
    assert B.zone_of(-30.0) == "zone" and B.zone_of(-29.99) == "rest" and B.zone_of(-40) == "zone"
    assert B.zone_of(None) == "unscored" and B.zone_of("x") == "unscored" and B.zone_of(float("nan")) == "unscored"
    assert B.zone_of(-32, B.CUT_SENS) == "rest" and B.zone_of(-36, B.CUT_SENS) == "zone"
    assert B.episodes(["2026-12-01", "2026-12-03", "2026-12-05"]) == 1          # gaps ≤ 3 days merge
    assert B.episodes(["2026-12-01", "2026-12-05"]) == 2                        # a 4-day gap splits
    assert B.episodes([]) == 0


def _csv(tmp_path, rows):
    base = dict(direction="SHORT", status="CLOSED", entry_strategy="EXHAUSTION_SHORT", close_reason="FRENZY_TP")
    p = tmp_path / "scalpars_orders_paper_x.csv"
    pd.DataFrame([dict(base, **r) for r in rows]).to_csv(p, index=False)
    return [str(p)]


def _rows(zone_days, zone_pct, rest_pct):
    """2 zone fills + 1 rest fill on each given December day."""
    r = []
    for d in zone_days:
        for h in (1, 2):
            r.append(dict(opened_at=f"2026-12-{d:02d}T0{h}:00:00", closed_at=f"2026-12-{d:02d}T0{h + 1}:00:00", pair=f"Z{d}{h}USDT",
                          pnl_percentage=zone_pct, entry_btc_off30d_high_pct=-33.0))
        r.append(dict(opened_at=f"2026-12-{d:02d}T07:00:00", closed_at=f"2026-12-{d:02d}T08:00:00", pair=f"R{d}USDT",
                      pnl_percentage=rest_pct, entry_btc_off30d_high_pct=-25.0))
    return r


# two episodes: days 1–4 and 10–13 (a 6-day gap) → 8 zone days, 16 zone fills
DAYS = [1, 2, 3, 4, 10, 11, 12, 13]


def test_candidate_freezes_once(tmp_path):
    rows = _rows(DAYS, -3.0, 4.0)
    rows.append(dict(opened_at="2026-12-20T05:00:00", closed_at="2026-12-20T06:00:00", pair="LATEUSDT", pnl_percentage=1.0,
                     entry_btc_off30d_high_pct=-20.0))
    rows.append(dict(opened_at="2026-11-01T05:00:00", closed_at="2026-11-01T06:00:00", pair="ZOLDUSDT", pnl_percentage=-9.0,
                     entry_btc_off30d_high_pct=-40.0))                         # before the floor → never counted
    paths, st = _csv(tmp_path, rows), tmp_path / "state.json"
    since = int(pd.Timestamp("2026-11-30").value // 1_000_000)
    out = "\n".join(B.run(paths=paths, state_path=str(st), since_ms=since, now_ms=since + 40 * DAY))
    assert "| zone (BTC ≤ -30 % under its 30-day high) | 16 | 8 | 0% | -3.000 % |" in out and "ZOLD" not in out
    assert "Zone episodes (zone days merged over gaps ≤ 3 d): 2" in out
    rec = json.loads(st.read_text())["EXH_BTC_DD30"]
    assert rec["state"] == B.CANDIDATE
    out2 = "\n".join(B.run(paths=paths, state_path=str(st), since_ms=since, now_ms=since + 41 * DAY))
    assert json.loads(st.read_text())["EXH_BTC_DD30"]["run_at"] == rec["run_at"] and "Frozen verdict" in out2


def test_retired_when_zone_not_worse(tmp_path):
    rows = _rows(DAYS, 5.0, 4.0) + [dict(opened_at="2026-12-20T05:00:00", closed_at="2026-12-20T06:00:00", pair="LATEUSDT",
                                         pnl_percentage=1.0, entry_btc_off30d_high_pct=-20.0)]
    paths, st = _csv(tmp_path, rows), tmp_path / "state.json"
    since = int(pd.Timestamp("2026-11-30").value // 1_000_000)
    B.run(paths=paths, state_path=str(st), since_ms=since, now_ms=since + 40 * DAY)
    assert json.loads(st.read_text())["EXH_BTC_DD30"]["state"] == "RETIRED"


def test_one_episode_keeps_collecting_and_waits_for_closes(tmp_path):
    rows = _rows(list(range(1, 9)), -3.0, 4.0)                             # 8 consecutive zone days = ONE episode
    paths, st = _csv(tmp_path, rows), tmp_path / "state.json"
    since = int(pd.Timestamp("2026-11-30").value // 1_000_000)
    out = "\n".join(B.run(paths=paths, state_path=str(st), since_ms=since, now_ms=since + 40 * DAY))
    assert "COLLECTING" in out and "1/2 episodes" in out and not st.exists()
    # two episodes but no fill opened ≥ 24 h after the crossing → no freeze yet
    rows2 = _rows(DAYS, -3.0, 4.0)
    p2, st2 = _csv(tmp_path, rows2), tmp_path / "state2.json"
    B.run(paths=p2, state_path=str(st2), since_ms=since, now_ms=since + 40 * DAY)
    assert not st2.exists()


def test_unscored_never_counted(tmp_path):
    rows = _rows([1], -3.0, 4.0) + [dict(opened_at="2026-12-02T05:00:00", closed_at="2026-12-02T06:00:00", pair="NOSTAMPUSDT",
                                         pnl_percentage=1.0)]
    paths = _csv(tmp_path, rows)
    since = int(pd.Timestamp("2026-11-30").value // 1_000_000)
    out = "\n".join(B.run(paths=paths, state_path=None, since_ms=since, now_ms=since + 40 * DAY))
    assert "| UNSCORED (no stamp) — never counted | 1 |" in out


def test_not_evaluable_before_commit(monkeypatch):
    monkeypatch.setattr(B._GK, "dl_deploy_ms", lambda *a, **k: None)
    assert "NOT EVALUABLE" in "\n".join(B.run(paths=[], state_path=None))


def test_registry_hook_gitignore():
    assert "scout_exh_btc_dd30_759.py" in OR.classified()
    assert OR.BOOKED["scout_exh_btc_dd30_759.py"] == OR.BOOKED["scout_exh_e2_741.py"]
    op = _src("scripts/opportunity_scout.py")
    assert "import scout_exh_btc_dd30_759 as _edd" in op and "_rg_sec += _edd.run(now_ms)" in op
    assert "reports/SCOUT_EXH_BTC_DD30_759.json" in _src(".gitignore")
