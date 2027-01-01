"""💧 (DECISION_LOG 873) HT on a thin coin: frozen cuts, one read per line, observe only."""
import json
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import observe_registry as OR              # noqa: E402
import scout_ht_low_volume_873 as S        # noqa: E402

SINCE = int(pd.Timestamp("2027-01-01").value // 10**6)


def _rows(n_days, zone_pct=-2.0, slope=1.0):
    r = []
    for d in range(n_days):
        for h in (1, 3):
            r.append(dict(opened_at=f"2027-01-{d + 1:02d}T0{h}:00:00", pair=f"Z{d}{h}USDT", pnl_percentage=zone_pct, entry_pair_volume_24h_usd=90e6, entry_ema50_slope=slope))
        r.append(dict(opened_at=f"2027-01-{d + 1:02d}T05:00:00", pair=f"R{d}USDT", pnl_percentage=4.0, entry_pair_volume_24h_usd=400e6, entry_ema50_slope=1.0))
    return r


def _csv(tmp_path, rows, name="o.csv"):
    d = pd.DataFrame(rows)
    for c, v in (("direction", "LONG"), ("status", "CLOSED"), ("entry_strategy", S.HT), ("close_reason", "FRENZY_TP")):
        d[c] = d[c].fillna(v) if c in d else v
    p = tmp_path / name
    d.to_csv(p, index=False)
    return [str(p)]


LATE = dict(opened_at="2027-01-20T05:00:00", pair="LATEUSDT", pnl_percentage=1.0, entry_strategy="EXHAUSTION_SHORT")


def _run(paths, st):
    return "\n".join(S.run(now_ms=SINCE + 40 * 86_400_000, paths=paths, state_path=str(st), since_ms=SINCE))


def test_zones_and_frozen_cuts():
    assert (S.VOL_MAX, S.SLOPE_MAX, S.N_MIN, S.DAYS_MIN) == (130e6, 1.5, 15, 8)
    nan = float("nan")
    assert [S.zone_of("VOLUME", v, nan) for v in (129.9e6, 130e6, nan, None, 0)] == ["zone", "rest", "unread", "unread", "unread"]
    assert [S.zone_of("BOTH", v, s) for v, s in ((90e6, 1.49), (90e6, 1.5), (200e6, nan), (nan, 3.0), (90e6, nan), (nan, 1.0))] == ["zone", "rest", "rest", "rest", "unread", "unread"]


def test_losing_zone_is_a_candidate_and_is_frozen_once(tmp_path):
    st = tmp_path / "s.json"
    old = dict(opened_at="2026-12-20T05:00:00", pair="OLDUSDT", pnl_percentage=-50.0, entry_pair_volume_24h_usd=1e6, entry_ema50_slope=0.0)
    out = _run(_csv(tmp_path, [old] + _rows(9) + [LATE]), st)
    assert "18 · 0 % wins · avg -2.00 %" in out and "-50" not in out             # before the floor: never counted
    rec = json.load(open(st))
    assert set(rec) == set(S.LINES) and all(r["state"].startswith("FILTER CANDIDATE") for r in rec.values())
    assert "zone 15 ·" in rec["VOLUME"]["detail"]                                  # judged on the first 15, not on all 18
    _run(_csv(tmp_path, _rows(9, zone_pct=5.0) + [LATE]), st)
    assert json.load(open(st)) == rec                                              # one read


def test_waits_for_days_and_for_24h_more_data(tmp_path):
    st = tmp_path / "s.json"
    assert "⏳ 14/15 cases" in _run(_csv(tmp_path, _rows(7) + [LATE]), st)
    out = _run(_csv(tmp_path, _rows(8)), st)
    assert "⏸" in out and "FROZEN" not in out and not st.exists()


def test_winning_zone_retires_and_one_coin_never_makes_a_candidate(tmp_path):
    st = tmp_path / "s.json"
    assert _run(_csv(tmp_path, _rows(9, zone_pct=1.0) + [LATE]), st).count("RETIRED") == 2
    z = pd.DataFrame(dict(p=[-3.0] * 15, pair=["A"] * 15, day=[f"d{i}" for i in range(15)]))
    r = pd.DataFrame(dict(p=[1.0], pair=["B"], day=["d0"]))
    assert S.verdict(z, r)[0] == "RETIRED" and S.verdict(z.assign(pair=z.day), r)[0].startswith("FILTER")
    assert S.verdict(z.assign(pair=z.day), r.iloc[:0])[0] == "RETIRED"


def test_bad_state_never_freezes(tmp_path):
    st = tmp_path / "s.json"
    st.write_text('{"VOLUME": 1}')
    assert "malformed" in _run(_csv(tmp_path, _rows(9) + [LATE]), st) and json.load(open(st))["VOLUME"] == 1
    st2 = tmp_path / "t.json"
    st2.write_text("{broken")
    out = _run(_csv(tmp_path, _rows(9) + [LATE]), st2)
    assert "corrupt" in out and "NOT FROZEN" in out and not st2.exists()


def test_no_trades_and_no_commit(tmp_path, monkeypatch):
    assert "none yet" in _run(_csv(tmp_path, [LATE]), tmp_path / "s.json") and "none yet" in _run([], tmp_path / "s.json")
    monkeypatch.setattr(S._GK, "dl_deploy_ms", lambda *a, **k: None)
    assert any("NOT EVALUABLE" in x for x in S.run(state_path=None))


def test_registered_hooked_and_observe_only():
    pins = OR.BOOKED["scout_ht_low_volume_873.py"]
    th = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert all(th[k] == v for k, v in pins.items())
    rd = lambda p: open(os.path.join(ROOT, p), encoding="utf-8").read()          # noqa: E731
    assert "import scout_ht_low_volume_873 as _hlv" in rd("scripts/opportunity_scout.py") and "_rg_sec += _hlv.run(now_ms)" in rd("scripts/opportunity_scout.py")
    assert "reports/SCOUT_HT_LOW_VOLUME_873.json" in rd(".gitignore") and "scout_ht_low_volume_873.py" in rd("CLAUDE_CURRENT_STATE.md")
    assert "low_volume_873" not in rd("services/trading_engine.py")
