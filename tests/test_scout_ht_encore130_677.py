"""🔁💰 DECISION_LOG 677 — ENCORE130 observe line: the volume gate, both trails, ATR(1h), one position per coin, the frozen read per exit."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import scout_ht_encore130_677 as S     # noqa: E402
import observe_registry as OR          # noqa: E402

MIN, HR, DAYMS = 60_000, 3_600_000, 86_400_000
T0 = int(pd.Timestamp("2026-12-03 12:00").value // 1_000_000)          # the +6 touch
E0, BIG, SMALL = 100.0, 2000.0, 500.0                                  # 1m base volume: × 100 × 1440 = $288M / $72M


def bars(fn, n=8 * 24 * 60, start=T0 - 26 * HR, vol=BIG):
    return [[start + i * MIN, *fn((start + i * MIN - T0) // MIN), vol] for i in range(n)]


def px(p, r=0.3):
    return (p, p + r, p - r, p)


def normal(m):
    """100 → 107 at the touch → 111.5 after 60 min → 140 after 10 h → 100 after 20 h."""
    return px(100.0 if m < 0 else 107.0 if m < 60 else 111.5 if m < 600 else 140.0 if m < 1200 else 100.0)


def A(fn, **k):
    return S.arrays(bars(fn, **k))


def src(b):
    return lambda p, a, z: [q for q in b if a <= q[0] < z]


SET = dict(kind="REAL", pair="XUSDT", te=T0 - 28 * MIN, E=E0, touch_ms=T0)


def price(fn=normal, now=T0 + 10 * DAYMS, s=SET, **k):
    return S.price_case(s, now, None, src(bars(fn, **k)), lambda *a: 0.5)


def test_constants_are_frozen():
    assert (S.VOL_CUT, S.SL, S.HOLD_H, S.EXITS) == (130e6, 10.0, 120, {"T20": ("pct", 20.0), "A5": ("atr", 5.0)})


def test_vol24_is_the_last_1440_closed_minutes():
    a = A(lambda m: px(100.0))
    assert S.vol24(a, T0) == pytest.approx(BIG * 100 * 1440)
    assert S.vol24(a, T0 - 10 * HR) is None                              # not 24 h of history


def test_trail20_books_the_line_and_the_gap():
    q = T0 + 65 * MIN
    w = S.walk(A(normal), q, "pct", 20.0)
    E = 111.5 * 1.001
    assert w["why"] == "trail" and w["E"] == pytest.approx(E)
    assert w["net"] == pytest.approx((100.0 * 0.999 / E - 1) * 100 - 0.05 - 0.05 * 100.0 * 0.999 / E)   # opens at 100 under the 112.2 line → books the open
    slow = lambda m: px(111.5) if m < 600 else px(140.0) if m < 1200 else px(max(140.0 - (m - 1200) * 0.1, 90.0), 0.1)
    w = S.walk(A(slow), q, "pct", 20.0)
    assert w["why"] == "trail" and w["net"] == pytest.approx((140.3 * 0.8 * 0.999 / E - 1) * 100 - 0.05 - 0.05 * 140.3 * 0.8 * 0.999 / E)


def test_hard_stop_is_minus_10_net_and_decides_before_the_trail():
    w = S.walk(A(lambda m: px(111.5) if m < 200 else px(max(111.5 - (m - 200) * 0.05, 80), 0.02)), T0 + 65 * MIN, "pct", 20.0)
    assert w["why"] == "stop" and -10.3 < w["net"] < -9.9


def test_time_exit_after_5_days_and_pending_before():
    up = lambda m: px(111.5)
    w = S.walk(A(up), T0 + 65 * MIN, "pct", 20.0)
    assert w["why"] == "time" and w["t_out"] == T0 + 65 * MIN + 120 * HR - MIN
    assert S.walk(A(up, n=4 * 24 * 60), T0 + 65 * MIN, "pct", 20.0) is None


def test_atr_uses_14_closed_hours_known_before_the_minute():
    a = A(lambda m: px(100.0, 1.0))
    at = S.atr1h(a)
    i = int(np.searchsorted(a["t"], T0))
    assert at[i] == pytest.approx(2.0) and np.isnan(at[13 * 60]) and np.isnan(at[14 * 60])
    # a huge range inside the CURRENT hour must not move the line until that hour is closed
    j = i + 10
    a["h"][j] = 200.0
    at2 = S.atr1h(a)
    assert at2[j + 1] == at[j + 1] and at2[i + 60] > at[i + 60] and at2[i + 59] == at[i + 59]


def test_atr_trail_and_missing_atr():
    a = A(normal)
    w = S.walk(a, T0 + 65 * MIN, "atr", 5.0, S.atr1h(a))
    assert w is not None and w["why"] in ("trail", "stop")
    assert S.walk(a, T0 + 65 * MIN, "atr", 5.0, np.full(len(a["t"]), np.nan)) is None


def test_the_line_uses_earlier_highs_only():
    a = A(lambda m: (111.5, 200.0, 111.0, 111.5) if m == 300 else px(111.5))
    assert S.walk(a, T0 + 65 * MIN, "pct", 20.0)["t_out"] == T0 + 301 * MIN


def test_price_case_both_exits_volume_and_funding():
    r = price()
    assert r["hit"] and r["vol"] > S.VOL_CUT and set(S.EXITS) <= set(r) and r["T20"]["funding"] == -0.5
    assert r["T20"]["n"] == pytest.approx(r["T20"]["net"] - 0.5) and set(r["c"]) == set(S.EXITS)
    assert price(vol=SMALL)["vol"] < S.VOL_CUT


def test_price_case_pending_until_the_whole_path_and_no_trigger():
    assert price(now=T0 + 3 * DAYMS) == "PENDING"
    r = price(fn=lambda m: px(100.0 if m < 0 else 107.0))
    assert r["hit"] is False and S.memo_final(r, T0 + 2 * DAYMS)


def test_memo_needs_funding_and_path():
    r = price()
    assert S.memo_final(r, T0 + 10 * DAYMS) and not S.memo_final(r, T0 + 5 * DAYMS)
    r["A5"]["funding"] = None
    assert not S.memo_final(r, T0 + 10 * DAYMS) and S.memo_final("NO_TP", 0) and not S.memo_final("PENDING", 0)


def case(i, n=5.0, pair=None, q=None, hold=HR, vol=200e6, kind="REAL", c=0.0):
    q = T0 + i * DAYMS if q is None else q
    w = dict(n=n, net=n, why="trail", funding=0.0, t_out=q + hold)
    return dict(kind=kind, pair=pair or f"P{i}", te=q, q=q, day=q // DAYMS, touch=q, hit=True, vol=vol, T20=dict(w), A5=dict(w, n=n * 2, net=n * 2), c={"T20": c, "A5": c})


def test_one_position_per_coin_on_real_overlap():
    a, b, c = case(0, pair="X", hold=3 * DAYMS), case(1, pair="X"), case(4, pair="X")
    k, d = S.one_per_coin([c, b, a], "T20")
    assert [x["te"] for x in k] == [a["te"], c["te"]] and d == 1


def run(tmp_path, monkeypatch, cases, **kw):
    by = {x["te"]: x for x in cases}
    monkeypatch.setattr(S.E6, "setups", lambda *a: [dict(kind=x["kind"], pair=x["pair"], te=x["te"], E=1.0, touch_ms=x["te"]) for x in cases])
    monkeypatch.setattr(S, "price_case", lambda s, *a, **k: by[s["te"]])
    st = str(tmp_path / "s.json")
    base = dict(frame=pd.DataFrame(), blocked=pd.DataFrame(), since_ms=0, now_ms=T0 + 300 * DAYMS, bars_fn=lambda *a: [], newest=pd.Timestamp("2028-01-01"), newest_dec=pd.Timestamp("2028-01-01"), state_path=st)
    return "\n".join(S.report(**{**base, **kw})), st


def test_report_gate_groups_and_freeze_per_exit(tmp_path, monkeypatch):
    txt, st = run(tmp_path, monkeypatch, [case(i) for i in range(30)] + [case(40 + i, n=-9.0, vol=50e6) for i in range(30)])
    assert "≥ $130M 30" in txt and txt.count("FROZEN") == 2
    d = json.load(open(st))
    assert d["ENCORE130:T20"]["verdict"] == d["ENCORE130:A5"]["verdict"] == "PAPER_CANDIDATE"
    txt, _ = run(tmp_path, monkeypatch, [case(i, n=-9.0) for i in range(30)])
    assert txt.count("PAPER_CANDIDATE") == 2                               # frozen once


def test_small_volume_never_decides_and_giant_extends(tmp_path, monkeypatch):
    txt, st = run(tmp_path, monkeypatch, [case(i, vol=100e6) for i in range(40)])
    assert "COLLECTING" in txt and not os.path.exists(st)
    txt, st = run(tmp_path, monkeypatch, [case(i, n=-3.0) for i in range(29)] + [case(29, n=200.0)])
    assert json.load(open(st))["ENCORE130:T20:stage1"]["verdict"] == "EXTEND" and "ENCORE130:T20" not in json.load(open(st))


def test_freeze_is_deferred_on_stale_exports_and_corrupt_state(tmp_path, monkeypatch):
    txt, st = run(tmp_path, monkeypatch, [case(i) for i in range(30)], newest_dec=pd.Timestamp("2026-12-04"))
    assert "freezing deferred" in txt and not os.path.exists(st)
    p = tmp_path / "bad.json"
    p.write_text("{x")
    txt, _ = run(tmp_path, monkeypatch, [case(i) for i in range(30)], state_path=str(p))
    assert "corrupt" in txt and p.read_text() == "{x"


def test_cases_before_the_commit_never_decide(tmp_path, monkeypatch):
    txt, st = run(tmp_path, monkeypatch, [case(i) for i in range(30)], since_ms=T0 + 100 * DAYMS)
    assert "in-sample real fills ≥ $130M" in txt and "COLLECTING" in txt and not os.path.exists(st)


def test_not_evaluable_before_the_commit(monkeypatch):
    monkeypatch.setattr(S._GK, "dl_deploy_ms", lambda *a, **k: None)
    assert any("NOT EVALUABLE" in x for x in S.report(frame=pd.DataFrame(), blocked=pd.DataFrame()))


def test_registered_and_hooked():
    cfg = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert all(cfg[k] == v for k, v in OR.EXIT["scout_ht_encore130_677.py"]["walks"].items())
    assert "scout_ht_encore130_677" in open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()
    assert "SCOUT_HT_ENCORE130_677.json" in open(os.path.join(ROOT, ".gitignore"), encoding="utf-8").read()
