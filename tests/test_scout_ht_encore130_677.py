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
    """11-column 1m rows (🫗 690: the 5 × ATR walk needs the volume columns); taker buys = half the quote volume → net buying 0, the fade never fires."""
    out = []
    for i in range(n):
        t = start + i * MIN
        o, h, l, c = fn((t - T0) // MIN)
        out.append([t, o, h, l, c, vol, t + MIN - 1, vol * c, 1, vol / 2, vol * c / 2])
    return out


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


@pytest.fixture(autouse=True)
def _fade_era_open(monkeypatch):
    """🫗 (689) the A5 / LOCK / LOW reads count cases from the DL 689 deploy: the synthetic cases here sit before it → the era opens at 0 unless a test sets it."""
    _rep = S.report

    def rep(*a, **k):
        k.setdefault("fade_ms", 0)
        return _rep(*a, **k)
    monkeypatch.setattr(S, "report", rep)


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
    k, r["LK"] = r["LK"], None
    assert not S.memo_final(r, T0 + 10 * DAYMS) and S.memo_final(dict(r, vol=1e6), T0 + 10 * DAYMS)
    r["LK"], r["A5"]["funding"] = k, None
    assert not S.memo_final(r, T0 + 10 * DAYMS) and S.memo_final("NO_TP", 0) and not S.memo_final("PENDING", 0)


def case(i, n=5.0, pair=None, q=None, hold=HR, vol=200e6, kind="REAL", c=0.0):
    q = T0 + i * DAYMS if q is None else q
    w = dict(n=n, net=n, why="trail", funding=0.0, t_out=q + hold)
    return dict(kind=kind, pair=pair or f"P{i}", te=q, q=q, day=q // DAYMS, touch=q, hit=True, vol=vol, T20=dict(w), A5=dict(w, n=n * 2, net=n * 2), LK=dict(w, n=n * 2, net=n * 2), c={"T20": c, "A5": c})


def test_one_position_per_coin_on_real_overlap():
    a, b, c = case(0, pair="X", hold=3 * DAYMS), case(1, pair="X"), case(4, pair="X")
    k, d = S.one_per_coin([c, b, a], "T20")
    assert [x["te"] for x in k] == [a["te"], c["te"]] and d == 1


def run(tmp_path, monkeypatch, cases, **kw):
    by = {x["te"]: x for x in cases}
    monkeypatch.setattr(S.E6, "setups", lambda *a: [dict(kind=x["kind"], pair=x["pair"], te=x["te"], E=1.0, touch_ms=x["te"]) for x in cases])
    monkeypatch.setattr(S, "price_case", lambda s, *a, **k: by[s["te"]])
    st = str(tmp_path / "s.json")
    base = dict(frame=pd.DataFrame(), blocked=pd.DataFrame(), since_ms=0, low_ms=T0 + 10_000 * DAYMS, lock_ms=T0 + 10_000 * DAYMS, now_ms=T0 + 300 * DAYMS, bars_fn=lambda *a: [], newest=pd.Timestamp("2028-01-01"), newest_dec=pd.Timestamp("2028-01-01"), state_path=st)
    return "\n".join(S.report(**{**base, **kw})), st


def test_report_gate_groups_and_freeze_per_exit(tmp_path, monkeypatch):
    txt, st = run(tmp_path, monkeypatch, [case(i) for i in range(30)] + [case(40 + i, n=-9.0, vol=50e6) for i in range(30)])
    assert "≥ $130M 30" in txt and txt.count("FROZEN") == 2
    d = json.load(open(st))
    assert d["ENCORE130:T20"]["verdict"] == d["ENCORE130:A5@689"]["verdict"] == "PAPER_CANDIDATE"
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
    assert all(cfg[k] == v for k, v in OR.EXIT["scout_ht_encore130_677.py"]["walks"].items())   # 🫗 (689) re-based: the A5 walks run the fade exit
    assert S.FADE_GAIN == cfg["encore_fade_exit_min_gain_pct"]
    assert "scout_ht_encore130_677" in open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()
    assert "SCOUT_HT_ENCORE130_677.json" in open(os.path.join(ROOT, ".gitignore"), encoding="utf-8").read()


# ── DECISION_LOG 680 · ENCORE_LOW ($80–130M) ──
def low(st):
    return {k: v for k, v in json.load(open(st)).items() if k.startswith("ENCORE_LOW")} if os.path.exists(st) else {}


def test_low_constants_are_frozen():
    assert (S.DL_LOW, S.KEY_LOW, S.LOW_CUT, S.LOW_MID) == (680, "ENCORE_LOW", 80e6, 100e6)


def test_low_band_edges_and_candidate_name(tmp_path, monkeypatch):
    txt, st = run(tmp_path, monkeypatch, [case(i, vol=80e6 if i % 2 else 129.9e6) for i in range(30)], low_ms=0)
    d = low(st)
    assert d["ENCORE_LOW:A5@689"]["verdict"] == "LOWER_FLOOR_CANDIDATE" and set(d) == {"ENCORE_LOW:A5@689"}
    for i, v in enumerate((79.9e6, 130e6)):                                  # outside the band: never counted
        sub = tmp_path / str(i)
        sub.mkdir()
        _, st = run(sub, monkeypatch, [case(j, vol=v) for j in range(30)], low_ms=0)
        assert low(st) == {}


def test_low_losers_keep_130m_and_giant_extends(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, st = run(tmp_path / "a", monkeypatch, [case(i, n=-4.0, vol=90e6) for i in range(30)], low_ms=0)
    assert low(st)["ENCORE_LOW:A5@689"]["verdict"] == "KEEP_130M"
    _, st = run(tmp_path / "b", monkeypatch, [case(i, n=-3.0, vol=90e6) for i in range(29)] + [case(29, n=200.0, vol=90e6)], low_ms=0)
    assert set(low(st)) == {"ENCORE_LOW:A5@689:stage1"}


def test_low_counts_only_its_own_era_and_waits_for_its_commit(tmp_path, monkeypatch):
    txt, st = run(tmp_path, monkeypatch, [case(i, vol=90e6) for i in range(30)], low_ms=T0 + 5 * DAYMS)
    assert low(st) == {} and "25/30" in txt
    monkeypatch.setattr(S._GK, "dl_deploy_ms", lambda *a, **k: None)
    txt, st = run(tmp_path, monkeypatch, [case(i, vol=90e6) for i in range(30)], low_ms=None)
    assert "ENCORE_LOW ($80–130M): ⚠ NOT EVALUABLE" in txt and low(st) == {}


def split(i, t20, a5, vol=90e6, **k):
    x = case(i, vol=vol, **k)
    x["T20"].update(n=t20, net=t20)
    x["A5"].update(n=a5, net=a5)
    return x


def sub(tmp_path, name):
    (tmp_path / name).mkdir()
    return tmp_path / name


def test_low_is_decided_by_5xatr_not_by_the_20_trail(tmp_path, monkeypatch):
    _, st = run(sub(tmp_path, "a"), monkeypatch, [split(i, 5.0, -4.0) for i in range(30)], low_ms=0)
    assert low(st)["ENCORE_LOW:A5@689"]["verdict"] == "KEEP_130M" and "floor stays at $130M" in low(st)["ENCORE_LOW:A5@689"]["detail"]
    _, st = run(sub(tmp_path, "b"), monkeypatch, [split(i, -4.0, 5.0) for i in range(30)], low_ms=0)
    assert low(st)["ENCORE_LOW:A5@689"]["verdict"] == "LOWER_FLOOR_CANDIDATE" and "paper sleeve" not in low(st)["ENCORE_LOW:A5@689"]["detail"]


def test_low_never_changes_the_130m_read(tmp_path, monkeypatch):
    big = [case(i) for i in range(30)]
    _, s1 = run(sub(tmp_path, "a"), monkeypatch, big)
    _, s2 = run(sub(tmp_path, "b"), monkeypatch, big + [case(40 + i, n=-4.0, vol=90e6) for i in range(30)], low_ms=0)
    hi = lambda p: {k: v for k, v in json.load(open(p)).items() if k.startswith("ENCORE130")}
    assert hi(s1) == hi(s2) and set(hi(s1)) == {"ENCORE130:T20", "ENCORE130:A5@689"} and low(s2)["ENCORE_LOW:A5@689"]["verdict"] == "KEEP_130M"


def test_low_freezes_once_and_defers_on_stale_or_corrupt(tmp_path, monkeypatch):
    d = sub(tmp_path, "a")
    run(d, monkeypatch, [case(i, vol=90e6) for i in range(30)], low_ms=0)
    txt, st = run(d, monkeypatch, [case(i, n=-9.0, vol=90e6) for i in range(30)], low_ms=0)
    assert low(st)["ENCORE_LOW:A5@689"]["verdict"] == "LOWER_FLOOR_CANDIDATE"
    txt, st = run(sub(tmp_path, "b"), monkeypatch, [case(i, vol=90e6) for i in range(30)], low_ms=0, newest=pd.Timestamp("2026-12-04"))
    assert low(st) == {} and "freezing deferred" in txt
    p = tmp_path / "bad.json"
    p.write_text("{x")
    run(sub(tmp_path, "c"), monkeypatch, [case(i, vol=90e6) for i in range(30)], low_ms=0, state_path=str(p))
    assert p.read_text() == "{x"


def test_low_one_position_per_coin_refused_rows_halves_and_clamp(tmp_path, monkeypatch):
    xs = [case(i, vol=90e6 if i < 4 else 110e6, kind="REFUSED" if i % 2 else "REAL", pair="X" if i < 2 else None, hold=3 * DAYMS) for i in range(8)]
    txt, _ = run(tmp_path, monkeypatch, xs, low_ms=0, since_ms=0)
    b = txt[txt.index("ENCORE_LOW (DECISION_LOG"):]
    assert "1 overlap dropped" in b and "$80–100M (info): N 3 " in b and "$100–130M (info): N 4 " in b and "real HT sales: N 4 " in b and "refused by HT's filters: N 3 " in b
    txt, _ = run(tmp_path, monkeypatch, xs, low_ms=0, since_ms=T0 + 4 * DAYMS)            # the line never reaches before the scout's own floor
    assert "4/30" in txt[txt.index("ENCORE_LOW (DECISION_LOG"):]


def test_low_second_stage_at_60(tmp_path, monkeypatch):
    xs = [case(i, n=-3.0, vol=90e6) for i in range(29)] + [case(29, n=200.0, vol=90e6)]
    run(tmp_path, monkeypatch, xs, low_ms=0)
    _, st = run(tmp_path, monkeypatch, xs + [case(30 + i, n=8.0, vol=90e6) for i in range(30)], low_ms=0)
    assert low(st)["ENCORE_LOW:A5@689"]["verdict"] == "LOWER_FLOOR_CANDIDATE"


def test_low_unreadable_share_is_of_every_priced_setup(tmp_path, monkeypatch):
    def go(name, ne, other, low_ms=0):
        xs = [case(i, vol=90e6) for i in range(30)]
        oth = [dict(case(0, vol=0), te=T0 + i * HR + 30 * MIN, q=T0 + i * HR + 30 * MIN, pair=f"N{i}") for i in range(1, other + 1)]
        bad = [dict(case(0), te=T0 + 2 * DAYMS + (i + 1) * 60_000, pair=f"B{i}") for i in range(ne)]
        every = sorted(xs + oth + bad, key=lambda x: x["te"])
        by = {x["te"]: x for x in xs} | {x["te"]: "NO_TP" for x in oth} | {x["te"]: "NOT_EVALUABLE: x" for x in bad}
        d = sub(tmp_path, name)
        st = str(d / "s.json")
        monkeypatch.setattr(S.E6, "setups", lambda *a: [dict(kind="REAL", pair=x["pair"], te=x["te"], E=1.0, touch_ms=x["te"]) for x in every])
        monkeypatch.setattr(S, "price_case", lambda s, *a, **k: by[s["te"]])
        S.report(frame=pd.DataFrame(), blocked=pd.DataFrame(), since_ms=0, low_ms=low_ms, lock_ms=T0 + 10_000 * DAYMS, now_ms=T0 + 300 * DAYMS, bars_fn=lambda *a: [], newest=pd.Timestamp("2028-01-01"), newest_dec=pd.Timestamp("2028-01-01"), state_path=st)
        return low(st)
    assert go("a", 5, 60) != {} and go("b", 5, 0) == {}                       # 5 of 95 priced = fine · 5 of 35 = deferred
    assert go("c", 5, 0, low_ms=T0 + 2 * DAYMS + HR) == {}                    # fewer than 30 cases left — nothing to freeze, and no crash


# ── DECISION_LOG 681 · ENCORE_LOCK (+15 → +5) ──
def test_lock_constants_are_frozen():
    assert (S.DL_LOCK, S.KEY_LOCK, S.LOCK_ARM, S.LOCK_FLOOR, S.LOCK_N) == (681, "ENCORE_LOCK", 15.0, 5.0, 30)


def test_lock_walk_books_plus_5_net_and_only_after_an_earlier_high():
    q = T0 + 65 * MIN
    E = 111.5 * 1.001
    up_down = lambda m: px(111.5, .1) if m < 200 else px(E * 1.16, .1) if m < 260 else px(max(E * 1.16 - (m - 260) * .05, 90.0), .02)
    a = A(up_down)
    wide = np.full(len(a["t"]), 20.0)                                              # a trail far below
    w = S.walk(a, q, "atr", 5.0, wide, (15.0, 5.0))
    assert w["why"] == "lock" and w["net"] == pytest.approx(5.0, abs=0.06)
    assert S.walk(a, q, "atr", 5.0, wide)["net"] < -9.0                           # without the lock it runs to the −10 stop
    spike = A(lambda m: (111.5, E * 1.2, 110.9, 111.5) if m == 300 else px(111.5, .1))
    sp = S.walk(spike, q, "atr", 5.0, np.full(len(spike["t"]), 20.0), (15.0, 5.0))
    assert sp["t_out"] == T0 + 301 * MIN                                           # the arming minute itself never sells at the floor; a gap books the open
    assert S.walk(A(lambda m: px(111.5, .1) if m < 200 else px(E * 1.14, .1)), q, "atr", 5.0, wide, (15.0, 5.0))["why"] == "time"


def test_lock_walk_never_loosens_the_trail():
    a = A(normal)
    q = T0 + 65 * MIN
    assert S.walk(a, q, "atr", 5.0, S.atr1h(a), (15.0, 5.0))["net"] >= S.walk(a, q, "atr", 5.0, S.atr1h(a))["net"] - 1e-9


def lk(i, a, b, **k):
    x = case(i, **k)
    x["A5"].update(n=a, net=a)
    x["LK"].update(n=b, net=b)
    return x


def lkd(st):
    return {k: v for k, v in json.load(open(st)).items() if k.startswith("ENCORE_LOCK")} if os.path.exists(st) else {}


def test_price_case_carries_the_lock_walk_and_its_own_funding():
    assert price()["LK"]["funding"] == -0.5 and "n" in price()["LK"]


def test_streak_and_drawdown():
    assert S.streak([-1, 0, 3, -1]) == 2 and S.streak([]) == 0
    assert S.drawdown([5, -3, -4, 10]) == -7 and S.drawdown([]) == 0


def test_lock_verdict_rules(tmp_path, monkeypatch):
    up = [lk(i, -8.0 if i % 2 else 20.0, 5.0 if i % 2 else 20.0) for i in range(30)]
    _, st = run(sub(tmp_path, "a"), monkeypatch, up, lock_ms=0)
    assert lkd(st)["ENCORE_LOCK@689"]["verdict"] == "LOCK_CANDIDATE"
    giant = up[:29] + [lk(29, 900.0, 5.0)]                                          # smoother, but one giant cut away → average worse
    _, st = run(sub(tmp_path, "b"), monkeypatch, giant, lock_ms=0)
    assert lkd(st)["ENCORE_LOCK@689"]["verdict"] == "KEEP_5ATR"
    tie = [lk(i, [.2, -.3, -.7][i % 3], [.1, -.3, -.7][i % 3]) for i in range(30)]
    _, st = run(sub(tmp_path, "t"), monkeypatch, tie, lock_ms=0)
    assert lkd(st)["ENCORE_LOCK@689"]["verdict"] == "KEEP_5ATR"
    _, st = run(sub(tmp_path, "c"), monkeypatch, [lk(i, 3.0, 4.0) for i in range(30)], lock_ms=0)
    assert lkd(st)["ENCORE_LOCK@689"]["verdict"] == "KEEP_5ATR"                         # better average alone is not enough: no streak / drawdown gain
    worse = [lk(0, 60.0, 400.0)] + [lk(i, -1.0 if i % 2 else 2.0, -4.0 if i % 2 else 2.0) for i in range(1, 30)]
    _, st = run(sub(tmp_path, "d"), monkeypatch, worse, lock_ms=0)
    assert lkd(st)["ENCORE_LOCK@689"]["verdict"] == "KEEP_5ATR"                         # deeper drawdown


def test_lock_era_volume_freeze_once_and_not_evaluable(tmp_path, monkeypatch):
    up = [lk(i, -8.0 if i % 2 else 20.0, 5.0 if i % 2 else 20.0) for i in range(30)]
    _, st = run(sub(tmp_path, "a"), monkeypatch, up, lock_ms=T0 + 3 * DAYMS)
    assert lkd(st) == {}
    _, st = run(sub(tmp_path, "b"), monkeypatch, [lk(i, -8.0, 5.0, vol=90e6) for i in range(30)], lock_ms=0)
    assert lkd(st) == {}
    d = sub(tmp_path, "c")
    run(d, monkeypatch, up, lock_ms=0)
    _, st = run(d, monkeypatch, [lk(i, 5.0, -9.0) for i in range(30)], lock_ms=0)
    assert lkd(st)["ENCORE_LOCK@689"]["verdict"] == "LOCK_CANDIDATE"
    txt, st = run(sub(tmp_path, "e"), monkeypatch, up, lock_ms=0, newest=pd.Timestamp("2026-12-04"))
    assert lkd(st) == {} and "freezing deferred" in txt
    monkeypatch.setattr(S._GK, "dl_deploy_ms", lambda *a, **k: None)
    txt, st = run(sub(tmp_path, "f"), monkeypatch, up, lock_ms=None, low_ms=0)
    assert "ENCORE_LOCK: ⚠ NOT EVALUABLE" in txt and "ENCORE_LOW (DECISION_LOG" in txt and lkd(st) == {}


def test_lock_drawdown_ties_survive_float_noise():
    a = [lk(i, v, w) for i, (v, w) in enumerate(zip([.2, -.3, -.7] + [1.0] * 27, [.1, -.3, -.7] + [1.2] * 27))]
    assert S.drawdown([.2, -.3, -.7]) != S.drawdown([.1, -.3, -.7]) and S.lock_verdict(a)[0] == "KEEP_5ATR"     # same fall, same streak → nothing better


def test_lock_books_are_separate_and_the_freed_coin_is_bought_again():
    a = lk(0, 160.0, 5.0, pair="X")
    a["A5"]["t_out"], a["LK"]["t_out"] = a["q"] + 6 * DAYMS, a["q"] + HR
    b = lk(2, 158.0, 158.0, pair="X")                                               # the 5 × ATR book still holds X
    A_, B_ = S.lock_books([b, a])
    assert [x["te"] for x in A_] == [a["te"]] and [x["te"] for x in B_] == [a["te"], b["te"]]
    assert "Σ +160.0 → +163.0" in S.lock_text([a, b])
    assert len(S.lock_books([a, b], cut_te=a["te"])[1]) == 1                        # the window closes both books at the same HT open


def test_lock_pool_waits_then_leaves_out_and_small_coins_have_no_lock():
    xs = [lk(i, 1.0, 1.0) for i in range(3)]
    xs[1]["LK"] = None
    assert [len(q) if isinstance(q, list) else q for q in S.lock_pool(xs, xs[1]["touch"])] == [1, 0, True]
    assert [len(q) if isinstance(q, list) else q for q in S.lock_pool(xs, xs[1]["touch"] + 60 * DAYMS)] == [2, 1, False]
    assert "LK" not in price(vol=SMALL)


def test_unread_lock_funding_never_touches_the_other_reads(monkeypatch):
    monkeypatch.setattr(S, "atr1h", lambda A: np.full(len(A["t"]), 20.0))          # a trail far below: the lock sells first
    b = bars(lambda m: px(100.0 if m < 0 else 107.0 if m < 60 else 111.5 if m < 600 else 135.0 if m < 660 else max(135.0 - (m - 660) * .05, 95.0), .1))
    ok = S.price_case(SET, T0 + 10 * DAYMS, None, src(b), lambda *a: 0.5)
    assert ok["LK"]["t_out"] < ok["A5"]["t_out"]
    part = S.price_case(SET, T0 + 10 * DAYMS, None, src(b), lambda p, q, z: None if z == ok["LK"]["t_out"] else 0.5)
    assert part["LK"] is None and all(part[k] == ok[k] for k in ("T20", "A5", "c", "vol", "q"))


# ── DECISION_LOG 689 · the 5 × ATR walks carry the buyers-fade exit (re-based) ──
def _fade_rows(n=1600, top=145.0):
    """11-column 1m rows: flat 100 for 400 bars, then a climb to `top` into the last bar; buyers fade in the last 4 h."""
    t0 = (T0 // (15 * MIN)) * (15 * MIN) - n * MIN
    out = []
    for i in range(n):
        c = 100.0 if i < 400 else 100.0 + (top - 100.0) * (i - 400) / (n - 401)
        tb = 500.0 if i >= n - 240 else (600.0 if i >= n - 480 else 500.0)
        out.append([t0 + i * MIN, c, c, c * 0.999, c, 1.0, t0 + i * MIN + MIN - 1, 1000.0, 1, 0.0, tb])
    return out


def test_fade_first_matches_the_bot_rule():
    from services import encore as X

    class TH:
        encore_fade_exit_min_gain_pct = 30.0
    rows = _fade_rows()
    A = S.arrays(rows)
    i = 400
    x = S.fade_first(A, i, len(rows), A["o"][i] * 1.001)
    assert x is not None
    T = int(A["t"][i + x]) + MIN
    assert X.buyers_fade(rows[: i + x + 1], T, A["o"][i] * 1.001, int(A["t"][i]), TH())[0] is True            # the bot fires on that bar …
    T1 = T - 15 * MIN
    assert X.buyers_fade([r for r in rows if r[0] + MIN <= T1], T1, A["o"][i] * 1.001, int(A["t"][i]), TH())[0] is False   # … and not on the 15m close before


def test_walk_sells_on_the_fade_at_the_next_open_and_only_with_volume_columns():
    rows = _fade_rows(n=1700)
    rows += [[rows[-1][0] + k * MIN, 140.0, 140.0, 139.0, 140.0, 1.0, 0, 1000.0, 1, 0.0, 500.0] for k in range(1, 200)]
    A = S.arrays(rows)
    q = int(A["t"][400])
    atr = np.full(len(A["t"]), 50.0)                                                      # a wide trail: only the fade can sell
    w = S.walk(A, q, "atr", 5.0, atr, fade=S.FADE_GAIN)
    assert w is not None and w["why"] == "fade" and w["net"] > 30
    assert S.walk(A, q, "atr", 5.0, atr, fade=None) is None                                # no fade: the trail alone never sells here, the 5-day path is unfinished
    B = S.arrays([r[:6] for r in rows])                                                    # 6-column rows: no fade read, and today's exit is refused (never priced without it)
    assert "qv" not in B and S.fade_first(B, 400, len(rows), 100.1) is None and S.walk(B, q, "atr", 5.0, atr, fade=S.FADE_GAIN) is None


def test_fade_first_matches_the_bot_rule_on_random_paths():
    """(690 deep) seeded random walks: the first fire of fade_first = the first 15m close where services.encore.buyers_fade fires (new-high, 12 h-back, ≥ 29 and
    net-buying branches all exercised)."""
    from services import encore as X

    class TH:
        encore_fade_exit_min_gain_pct = 30.0
    rng = np.random.default_rng(689)
    fires = 0
    for _ in range(25):
        n, i = 1500, 760
        t0 = (T0 // (15 * MIN)) * (15 * MIN) - i * MIN + 7 * MIN                            # the entry minute off the 15m grid
        r = np.r_[rng.normal(0, 0.002, i), rng.normal(0.0009, 0.012, n - i)]
        c = 100 * np.exp(np.cumsum(r))
        qv = rng.uniform(500, 1500, n)
        tb = qv * np.clip(rng.normal(0.5, 0.08, n) + np.where(np.arange(n) > n - 300, -0.06, 0.03), 0.05, 0.95)
        rows = [[t0 + k * MIN, c[k - 1] if k else c[0], max(c[k], c[k - 1] if k else c[0]) * 1.001, min(c[k], c[k - 1] if k else c[0]) * 0.999, c[k], 1.0,
                 t0 + k * MIN + MIN - 1, qv[k], 1, 0.0, tb[k]] for k in range(n)]
        A = S.arrays(rows)
        E = A["o"][i] * 1.001
        x = S.fade_first(A, i, n, E)
        brute = None
        for j in range(i, n):
            T = int(A["t"][j]) + MIN
            if T % (15 * MIN) == 0 and X.buyers_fade(rows[: j + 1], T, E, int(A["t"][i]) + 3_000, TH())[0]:
                brute = j - i
                break
        assert x == brute
        fires += x is not None
    assert fires >= 3                                                                      # the comparison is not only on silent paths


def test_fade_era_missing_counts_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(S._GK, "dl_deploy_ms", lambda dl, **k: None if dl == S.DL_FADE else 0)
    txt, st = run(tmp_path, monkeypatch, [case(i) for i in range(30)], fade_ms=None, lock_ms=0, low_ms=0)
    assert "DECISION_LOG 689 commit is not in git yet" in txt and "33658" not in txt
    assert not any(k.endswith("@689") for k in json.load(open(st)))


def test_a5_lock_low_reads_count_from_the_fade_deploy_t20_does_not(tmp_path, monkeypatch):
    st = str(tmp_path / "s.json")
    base = dict(frame=pd.DataFrame(), blocked=pd.DataFrame(), since_ms=0, low_ms=0, lock_ms=0, now_ms=T0 + 300 * DAYMS, bars_fn=lambda *a: [],
                newest=pd.Timestamp("2028-01-01"), newest_dec=pd.Timestamp("2028-01-01"), state_path=st)
    txt = "\n".join(S.report(**base, fade_ms=T0 + 5 * DAYMS))
    assert "buyers-fade exit from +30 (DL 689" in txt and "before the DL 689 re-base (info, never deciding" in txt
    assert S.DL_FADE == 689 and S.MEMO_VER == "v3"
    # 30 cases before the re-base: the 20 % trail freezes, the 5 × ATR (+ fade) read keeps collecting under its fresh key; LOCK / LOW count nothing
    txt, st = run(tmp_path, monkeypatch, [case(i) for i in range(30)], fade_ms=T0 + 10_000 * DAYMS, lock_ms=0, low_ms=0)
    d = json.load(open(st))
    assert d["ENCORE130:T20"]["verdict"] == "PAPER_CANDIDATE" and not any(k.endswith("@689") for k in d)
