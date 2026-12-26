"""🔁🎤 DECISION_LOG 668 — HT_ENCORE observe line: triggers, the 4 × ATR walk, the random-minute control, the frozen read, the report, and Flatbase's size pin."""
import json
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import scout_ht_encore_668 as S        # noqa: E402
import observe_registry as OR          # noqa: E402

MIN, HR, DAYMS = 60_000, 3_600_000, 86_400_000
T0 = int(pd.Timestamp("2026-12-01 12:00").value // 1_000_000)          # HT entry / touch day
E0 = 100.0


def path(n, fn, start):
    return [[start + i * MIN, *fn(i)] for i in range(n)]


def flat(px, rng=0.6):
    return lambda i: (px, px + rng / 2, px - rng / 2, px, 1000.0)


def full(touch=T0, pre=300, post=2 * 24 * 60 + 5, after=lambda i: flat(107.0)(i)):
    """bars: `pre` flat at 100 before the touch, the touch minute, then after(i) (i = minutes since the touch + 1)."""
    b = path(pre, flat(100.0), touch - pre * MIN)
    b.append([touch, 100.0, 106.4, 99.9, 106.2, 5000.0])
    return b + path(post, after, touch + MIN)


def test_up10_fires_on_a_5m_close_not_on_a_wick():
    wick = lambda i: (107.0, 112.0, 106.8, 107.2, 1000.0) if 10 <= i <= 14 else flat(107.0)(i)
    assert "UP10" not in S.triggers(full(after=wick), E0, T0)
    close = lambda i: flat(107.0)(i) if i < 40 else flat(111.0)(i)
    t = S.triggers(full(after=close), E0, T0)["UP10"]
    assert (t // MIN) % 5 == 0 and t - T0 > 5 * MIN                     # the 1m bar that opens right after the finished 5m candle
    assert t >= T0 + 40 * MIN


def test_no_trigger_before_5_minutes_or_after_24h():
    early = lambda i: flat(111.0)(i) if i < 3 else flat(107.0)(i)
    assert "UP10" not in S.triggers(full(after=early), E0, T0)
    late = lambda i: flat(107.0)(i) if i < 24 * 60 + 5 else flat(115.0)(i)
    assert "UP10" not in S.triggers(full(after=late), E0, T0)


def test_reclaim_needs_the_dip_before_the_candle():
    dip = lambda i: flat(101.0)(i) if 10 <= i < 60 else flat(108.0)(i)
    assert "RECLAIM" in S.triggers(full(after=dip), E0, T0)
    assert "RECLAIM" not in S.triggers(full(after=lambda i: flat(108.0)(i)), E0, T0)


def test_walk_trail_stop_time_gap_and_pending():
    q = T0
    up = path(24 * 60, lambda i: (110 + min(i, 60) * 0.2, 110.5 + min(i, 60) * 0.2, 109.8 + min(i, 60) * 0.2, 110 + min(i, 60) * 0.2, 1.0), q)
    r = S.walk(up, q, 2.0, 10.0)
    assert r["why"] == "time" and r["net"] == pytest.approx((up[-1][4] * 0.999 / (110 * 1.001) - 1) * 100 - 0.10)
    crash = path(300, lambda i: (130.0, 131.0, 129.5, 130.0, 1.0) if i < 10 else (100.0, 101.0, 90.0, 95.0, 1.0), q)
    r = S.walk(crash, q, 2.0, 10.0)                                     # 8 % trail under 131 = 120.5; the gap bar opens 100 → books the open
    assert r["why"] == "trail" and r["net"] == pytest.approx((100.0 * 0.999 / (130 * 1.001) - 1) * 100 - 0.10)
    r = S.walk(path(50, lambda i: (100.0, 100.1, 95.0, 100.0, 1.0) if i < 5 else (100.0, 100.1, 80.0, 85.0, 1.0), q), q, 9.0, 10.0)
    assert r["why"] == "stop" and r["net"] < -9.9
    assert S.walk(path(30, flat(100.0), q), q, 2.0, 10.0) is None       # incomplete path = pending
    assert S.walk(up, q + 30_000, 2.0, 10.0) is None                    # the entry bar must open exactly at q


def test_trail_uses_the_previous_bars_best():
    # bar 1 makes the high AND the low below the line that high would set: not filled on its own high
    b = path(24 * 60, lambda i: (100.0, 100.2, 99.9, 100.0, 1.0) if i != 5 else (100.0, 120.0, 99.9, 119.0, 1.0), T0)
    r = S.walk(b, T0, 1.0, 10.0)
    assert r["t_out"] == T0 + 6 * MIN                                    # the next bar (low 99.9 < 120 × 0.96) exits, not bar 5


def test_control_is_deterministic_and_pending_safe():
    b = full()
    a = S.control(b, "XUSDT", T0, 10.0)
    assert a is not None and a == S.control(b, "XUSDT", T0, 10.0)
    assert S.control([], "XUSDT", T0, 10.0) is None


def test_ht_touch_walk_stop_first():
    both = [[T0, 100.0, 108.0, 95.0, 106.0, 1.0]]
    assert S.ht_touch(both, T0, E0)[0] == "STOP"
    tp = path(24 * 60, lambda i: (100, 101, 99, 100, 1) if i < 30 else (100, 107, 99.5, 106, 1), T0)
    assert S.ht_touch(tp, T0, E0) == ("TP", T0 + 30 * MIN)
    assert S.ht_touch(path(10, flat(100.0), T0), T0, E0)[0] == "PENDING"


def _case(**k):
    return {**dict(n=5.0, nx=5.0, c=0.0, day=1, pair="AUSDT", why="trail", te=T0, kind="REAL", fund=0.0, vol=1.0), **k}


def rows(nets, ctl=0.0, ndays=10, pairs=None):
    return [_case(n=x, nx=x, c=ctl, day=i % ndays, pair=(pairs or ["P%d" % i for i in range(len(nets))])[i]) for i, x in enumerate(nets)]


def test_verdict_collecting_pass_drop_extend():
    assert S.verdict(rows([1.0] * 29))[0] == "COLLECTING"
    assert S.verdict(rows([1.0] * 30, ndays=7))[0] == "COLLECTING"        # needs 8 days
    assert S.verdict(rows([1.0] * 30))[0] == "PAPER_CANDIDATE"
    assert S.verdict(rows([-1.0] * 30))[0] == "DROP"
    lot = [-3.0] * 29 + [200.0]                                          # one giant carries it → plain avg > 0, without it < 0 → extend
    v = S.verdict(rows(lot))
    assert v[0] == "EXTEND" and v[2] == 30
    assert S.verdict(rows(lot), stage1=True)[0] == "COLLECTING" and "EXTENDED" in S.verdict(rows(lot), stage1=True)[1]
    assert S.verdict(rows(lot + [-3.0] * 30), stage1=True)[0] == "DROP"
    assert S.verdict(rows(lot + [4.0] * 30), stage1=True)[0] == "PAPER_CANDIDATE"
    assert S.verdict(rows([1.0] * 30, ctl=2.0))[0] == "EXTEND"             # worse than buying at a random minute → extend (plain avg > 0)
    assert S.verdict(rows([1.0] * 60, ctl=2.0), stage1=True)[0] == "DROP"
    assert S.verdict(rows([-9.0] * 60), stage1=True)[0] == "DROP"           # stage 1 is never re-decided, only stage 2


def test_verdict_prefix_is_stable_when_more_cases_arrive():
    a, b = S.verdict(rows([1.0] * 30)), S.verdict(rows([1.0] * 30 + [-50.0] * 20))
    assert a[0] == b[0] == "PAPER_CANDIDATE" and a[2] == b[2] == 30


def test_vol_ratio_reads_closed_hours_only():
    now = T0
    r = [[T0 - (168 - i) * HR, 1, 1, 1, 1.0, 10.0] for i in range(168)]
    assert S.vol24_vs7d("X", now, now, None, rows=r) == pytest.approx(1.0)
    r2 = [list(x) for x in r]
    for x in r2[-24:]:
        x[5] = 100.0
    assert S.vol24_vs7d("X", now, now, None, rows=r2) == pytest.approx(2400 / ((144 * 10 + 2400) / 7))
    assert S.vol24_vs7d("X", now, now, None, rows=r[:100]) is None


def _frame(opened, pair="EVAAUSDT", cl=None, reason="FRENZY_TP", tgt=6.0):
    o = pd.Timestamp(opened)
    return pd.DataFrame([dict(opened_at=str(o).replace(" ", "T"), pair=pair, direction="LONG", status="CLOSED", entry_strategy=S.HT, pnl_percentage=6.0,
                              close_reason=reason, entry_price=E0, exit_price=106.2, closed_at=str(cl or o + pd.Timedelta("28min")),
                              frenzy_willy_tp_target_pct=tgt, o=o)])


def test_setups_take_only_the_plus6_tp_and_the_era():
    s = S.setups(pd.concat([_frame("2026-12-01 10:00"), _frame("2026-12-01 11:00", pair="B", tgt=8.0), _frame("2026-12-01 11:30", pair="C", reason="STOP_LOSS")]), None, T0, None)
    assert [x["pair"] for x in s] == ["EVAAUSDT"] and s[0]["touch_ms"] > s[0]["te"]
    assert S.setups(_frame("2026-12-01 10:00"), None, T0, int(pd.Timestamp("2026-12-02").value // 10**6)) == []


def test_report_end_to_end_freezes_once_and_shadows(tmp_path):
    entry = T0 - 28 * MIN
    up = lambda i: flat(107.0)(i) if i < 60 else flat(112.0)(i)
    bars = full(after=up)
    fn = lambda p, a, b: [q for q in bars if a <= q[0] < b]
    fr = _frame(pd.Timestamp(entry, unit="ms"), cl=pd.Timestamp(T0, unit="ms"))
    kw = dict(blocked=pd.DataFrame(), since_ms=entry - 1, now_ms=T0 + 10 * DAYMS, bars_fn=fn, funding_fn=lambda *a: 0.1, vol_fn=lambda p, q: 0.8, newest=pd.Timestamp("2027-01-01"), newest_dec=pd.Timestamp("2027-01-01"), state_path=str(tmp_path / "s.json"))
    txt = "\n".join(S.report(frame=fr, **kw))
    assert "HT_ENCORE" in txt and "① DECIDING: N 1" in txt and "COLLECTING" in txt and "≤ N 1" in txt
    two = pd.concat([fr, _frame(pd.Timestamp(entry + 5 * MIN, unit="ms"), cl=pd.Timestamp(T0, unit="ms"))])   # same coin, same move → one position
    txt = "\n".join(S.report(frame=two, **kw))
    assert "① DECIDING: N 1" in txt and "shadowed: 1" in txt
    S_ = S.report(frame=fr, **{**kw, "since_ms": T0 + DAYMS})
    assert any("IN-SAMPLE" in x and "N 1" in x for x in S_)               # opened before the commit → never deciding


def test_report_not_evaluable_before_the_commit(monkeypatch):
    monkeypatch.setattr(S._GK, "dl_deploy_ms", lambda *a, **k: None)
    assert any("NOT EVALUABLE" in x for x in S.report(frame=pd.DataFrame(), blocked=pd.DataFrame()))


def test_pending_stops_the_forward_prefix(tmp_path):
    fr = _frame(pd.Timestamp(T0, unit="ms"), cl=pd.Timestamp(T0 + 30 * MIN, unit="ms"))
    txt = "\n".join(S.report(frame=fr, blocked=pd.DataFrame(), since_ms=T0 - 1, now_ms=T0 + 2 * HR, bars_fn=lambda *a: None, funding_fn=lambda *a: 0.0,
                             vol_fn=lambda *a: None, newest=None, state_path=str(tmp_path / "x.json")))
    assert "pending" in txt


def test_memo_keeps_only_finished_cases():
    up = dict(funding=0.1, n=1.0)
    base = dict(touch=T0, up=up, up3=None, up5=None, re=None, c=0.5, vol=1.0)
    assert S.memo_final("NO_TP", T0) and not S.memo_final("PENDING", T0)
    assert S.memo_final(base, T0 + 49 * HR) and not S.memo_final(base, T0 + 47 * HR)
    assert not S.memo_final(dict(base, c=None), T0 + 49 * HR) and not S.memo_final(dict(base, up=dict(funding=None, n=1.0)), T0 + 49 * HR)
    assert not S.memo_final(dict(base, vol=None), T0 + 49 * HR)
    assert S.memo_final(dict(base, up=None, c=None, vol=None), T0 + 49 * HR)


def test_control_difference_ignores_funding():
    r = [dict(_case(n=30.0, nx=-1.0, c=0.0, day=i % 10), pair=f"P{i}") for i in range(30)]   # only funding makes it positive
    assert S.verdict(r)[0] != "PAPER_CANDIDATE"


def test_shadowing_is_by_re_entry_order_and_real_overlap(tmp_path, monkeypatch):
    def fake(s, *a, **k):
        A = dict(q=T0 + 20 * HR, t_out=T0 + 30 * HR, n=5.0, net=5.0, why="trail", funding=0.0)
        B = dict(q=T0 + 2 * HR, t_out=T0 + 3 * HR, n=-10.0, net=-10.0, why="stop", funding=0.0)
        return dict(kind="REAL", pair="X", te=s["te"], day=1, touch=s["te"], o=pd.Timestamp(s["te"], unit="ms"), up=A if s["te"] == T0 else B, re=None, up3=None, up5=None, c=0.0, vol=1.0)
    monkeypatch.setattr(S, "price_case", fake)
    monkeypatch.setattr(S, "setups", lambda *a: [dict(kind="REAL", pair="X", te=T0, E=1.0, touch_ms=T0), dict(kind="REAL", pair="X", te=T0 + HR, E=1.0, touch_ms=T0)])
    kw = dict(frame=pd.DataFrame(), blocked=pd.DataFrame(), since_ms=0, now_ms=T0 + 9 * DAYMS, bars_fn=lambda *a: [], newest=pd.Timestamp("2027-01-01"), newest_dec=pd.Timestamp("2027-01-01"), state_path=str(tmp_path / "s.json"))
    txt = "\n".join(S.report(**kw))
    assert "① DECIDING: N 2" in txt and "shadowed: 0" in txt              # A re-enters AFTER B closed → both live


def _run30(tmp_path, monkeypatch, nets, **kw):
    n = len(nets)
    monkeypatch.setattr(S, "setups", lambda *a: [dict(kind="REAL", pair=f"P{i}", te=T0 + i * DAYMS, E=1.0 + i, touch_ms=T0 + i * DAYMS) for i in range(n)])

    def fake(s, *a, **k):
        i = (s["te"] - T0) // DAYMS
        u = dict(q=s["te"], t_out=s["te"] + HR, n=nets[i], net=nets[i], why="trail", funding=0.0)
        return dict(kind="REAL", pair=s["pair"], te=s["te"], day=s["te"] // DAYMS, touch=s["te"], o=pd.Timestamp(s["te"], unit="ms"), up=u, re=None, up3=None, up5=None, c=-1.0, vol=1.0)
    monkeypatch.setattr(S, "price_case", fake)
    st = str(tmp_path / "s.json")
    base = dict(frame=pd.DataFrame(), blocked=pd.DataFrame(), since_ms=0, now_ms=T0 + 200 * DAYMS, bars_fn=lambda *a: [], newest=pd.Timestamp("2028-01-01"), newest_dec=pd.Timestamp("2028-01-01"), state_path=st)
    return "\n".join(S.report(**{**base, **kw})), st


def test_freeze_holds_and_freezes_once(tmp_path, monkeypatch):
    txt, st = _run30(tmp_path, monkeypatch, [2.0] * 30, newest_dec=pd.Timestamp("2026-12-02"))
    assert "freezing deferred" in txt and "decisions export" in txt and not os.path.exists(st)
    txt, st = _run30(tmp_path, monkeypatch, [2.0] * 30)
    assert "FROZEN" in txt and json.load(open(st))["HT_ENCORE"]["verdict"] == "PAPER_CANDIDATE"
    txt, _ = _run30(tmp_path, monkeypatch, [-9.0] * 30)                      # later data never re-decides it
    assert "PAPER_CANDIDATE" in txt and "FROZEN" in txt


def test_stage1_is_frozen_and_not_redecided(tmp_path, monkeypatch):
    lot = [-3.0] * 29 + [200.0]
    txt, st = _run30(tmp_path, monkeypatch, lot)
    assert json.load(open(st))["HT_ENCORE:stage1"]["verdict"] == "EXTEND" and "HT_ENCORE" not in json.load(open(st))
    txt, _ = _run30(tmp_path, monkeypatch, [5.0] * 30)                       # a changed prefix cannot flip the 30 read to PASS
    assert "COLLECTING" in txt and "stage frozen" in txt


def test_corrupt_state_is_flagged_not_overwritten(tmp_path, monkeypatch):
    st = tmp_path / "s.json"
    st.write_text("{not json")
    txt, _ = _run30(tmp_path, monkeypatch, [2.0] * 30, state_path=str(st))
    assert "corrupt" in txt and st.read_text() == "{not json"


def test_refused_cohort_is_ht_filters_only():
    b = pd.DataFrame([dict(pair=p, te=T0 + i, E=1.0, lines=l) for i, (p, l) in enumerate([("A", "WILLY_FAILED_SPIKE"), ("B", "FUNDING_GUARD"), ("C", "DEPTH_GUARD"), ("D", "WILLY_FAILED_SPIKE+WILLY_HT_NEAR_HIGH"), ("E", "WILLY_FAILED_SPIKE+DEPTH_GUARD")])])
    assert [x["pair"] for x in S.setups(None, b, T0, None)] == ["A", "D"]


def test_the_line_is_retired_and_unhooked():   # ⛔ (842)
    assert "scout_ht_encore_668.py" in OR.NONE and "scout_ht_encore_668.py" not in OR.EXIT
    src = open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()
    assert "scout_ht_encore_668" not in src and "import scout_ht_encore130_677" in src   # the live ENCORE lines stay
    cfg = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    walks = OR.EXIT["scout_ht_encore130_677.py"]["walks"]
    assert walks["frenzy_willy_ht_tp_pct"] == 6.0 and all(cfg[k] == v for k, v in walks.items())
    assert "SCOUT_HT_ENCORE_668.json" in open(os.path.join(ROOT, ".gitignore"), encoding="utf-8").read()


def test_flatbase_size_is_02_everywhere():
    import config as C
    cfg = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert cfg["flatbase_invest_mult"] == 0.2 == type(C.trading_config.thresholds).model_fields["flatbase_invest_mult"].default
    html = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
    assert "'flatbase_invest_mult', 0.2]" in html and 'flatbase_invest_mult ?? 0.5' not in html and html.count('flatbase_invest_mult ?? 0.2') >= 1
