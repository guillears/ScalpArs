"""🧱✂ DECISION_LOG 675 — HT NEAR_HIGH split: dip / group rules, sole-line cohort, frozen read, registry + scout hook."""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import scout_ht_near_high_split_675 as S            # noqa: E402
import observe_registry as OR                       # noqa: E402

DAY = 86_400_000
T0 = int(pd.Timestamp("2026-12-01").value // 10**6)


def test_frozen_constants():
    assert (S.CUT_LOW, S.CUT_NOW, S.N_MIN, S.DAYS_MIN, S.FRESH_MIN, S.DL, S.LINE, S.SLEEVE, S.KEY) == (0.7, 1.4, 10, 5, 5, 675, "WILLY_HT_NEAR_HIGH", "FRENZY_WILLY_HT", "SLICE@608")
    assert S.SINCE == int(pd.Timestamp("2026-11-19").value // 10**6)


def test_dip_is_the_unrounded_decision_value_then_the_stamp():
    assert abs(S.dip_of(0.99, {"entry_frenzy_willy_spike_high": 1.0, "entry_frenzy_willy_dip_pct": 5.0}) - 1.0) < 1e-9
    assert S.dip_of(None, {"entry_frenzy_willy_dip_pct": 0.5}) == 0.5 and S.dip_of(1.0, {}) is None and S.dip_of(1.0, {"entry_frenzy_willy_dip_pct": float("nan")}) is None
    h = 1.0
    raw = S.dip_of(h * (1 - 0.0139996), {"entry_frenzy_willy_spike_high": h, "entry_frenzy_willy_dip_pct": 1.4})
    assert S.group_of(raw) == "SLICE" and S.group_of(1.4) is None          # the engine refused it (1.39996 < 1.4) although the stamp rounds to 1.4


def test_group_edges():
    assert S.group_of(0.7) == "SLICE" and S.group_of(1.3999) == "SLICE" and S.group_of(0.6999) == "CORE" and S.group_of(-0.4) == "CORE"
    assert S.group_of(1.4) is None and S.group_of(None) is None and S.group_of(float("nan")) is None


def test_cohort_keeps_only_sole_near_high_ht_refusals():
    rows = [dict(pair="A", sleeve=S.SLEEVE, lines=S.LINE, price=0.99, snap={"entry_frenzy_willy_spike_high": 1.0}), dict(pair="B", sleeve=S.SLEEVE, lines="WILLY_FAILED_SPIKE+" + S.LINE, price=1, snap={}),
            dict(pair="C", sleeve="FRENZY_WILLY", lines=S.LINE, price=1, snap={}), dict(pair="D", sleeve=S.SLEEVE, lines="WILLY_FAILED_SPIKE", price=1, snap={}), dict(pair="E", sleeve=S.SLEEVE, lines=S.LINE, price=1, snap={})]
    c = S.cohort(pd.DataFrame(rows))
    assert list(c.pair) == ["A", "E"] and c.grp.iloc[0] == "SLICE" and c.grp.isna().iloc[1]


def _k(n=75, vol_recent=1.0, close=1.0, cl_lo=None):
    """75 one-minute bars [open, o, h, l, c, vol]: 60 base bars of volume 1, then 15 of vol_recent; the last 15 range 0.9–1.1 and close at `close`."""
    start = 0
    r = [[start + i * 60_000, 1.0, 1.1 if i >= 60 else 1.0, 0.9 if i >= 60 else 1.0, 1.0, 1.0 if i < 60 else vol_recent] for i in range(n)]
    r[-1][4] = close
    return r


def test_burst_check_uses_the_engine_functions():
    t = 75 * 60_000 + 30_000
    assert S.burst_of("X", t, None, 2**62, klines=lambda p, a: _k(vol_recent=2.0, close=0.92)) == "zone"           # pre-volume 2.0 > 1.6, close in the lower half
    assert S.burst_of("X", t, None, 2**62, klines=lambda p, a: _k(vol_recent=2.0, close=1.09)) == "rest"
    assert S.burst_of("X", t, None, 2**62, klines=lambda p, a: _k(vol_recent=1.0, close=0.92)) == "rest"
    assert S.burst_of("X", t, None, 2**62, klines=lambda p, a: _k(n=20)) == "unread"                                  # final, the engine would fail open
    assert S.burst_of("X", t, None, t + 60_000, klines=lambda p, a: _k(n=20)) is None                                 # young and incomplete → retried
    assert S.burst_of("X", t, None, 2**62, klines=lambda p, a: None) is None                                          # stopped → retried


def _sl(n, pct=3.0, per_day=2, fresh_from=0, status="PRICED", pend=None):
    r = []
    for i in range(n):
        t = T0 + (i // per_day) * DAY + (i % per_day) * 3_600_000
        r.append(dict(pair=f"P{i}", t_ms=t, te=t + 8000, day=pd.Timestamp(t, unit="ms").strftime("%Y-%m-%d"), status=status if pend != i else "PENDING", pct=pct, fresh=i >= fresh_from, grp="SLICE",
                      burst="rest", counted=True))
    return pd.DataFrame(r)


def test_read_needs_ten_priced_five_days_five_fresh():
    since = T0
    assert S.crossing(_sl(9), since) is None
    q = S.crossing(_sl(10), since)
    assert q is not None and len(q) == 10
    assert S.crossing(_sl(10, per_day=10), since) is None                              # one day only
    assert S.crossing(_sl(10), T0 + 3 * DAY) is None                                   # only 4 fresh fills → waits
    assert len(S.crossing(_sl(14), T0 + 3 * DAY)) == 11                                # the 11th row brings the 5th fresh
    assert S.crossing(_sl(12, pend=3), since) is None                                   # an earlier pending refusal holds the read
    assert S.crossing(_sl(11, pend=10), since) is not None and S.crossing(_sl(10, pend=9), since) is None      # a LATER pending one does not hold it
    assert S.crossing(_sl(10).assign(status=["SHADOWED"] + ["PRICED"] * 9), since) is None
    assert S.crossing(_sl(12).assign(burst=[None] + ["rest"] * 11), since) is None      # an unread BURST check holds the prefix
    assert S.crossing(_sl(11).assign(counted=[False] + [True] * 10), since) is not None  # a burst-zone row is simply not counted
    assert S.crossing(_sl(10).assign(counted=[False] + [True] * 9), since) is None
    early = _sl(11).assign(status=["NOT_EVALUABLE"] + ["PRICED"] * 10)
    assert S.crossing(early, since, now_ms=T0 + 2 * DAY) is None                        # young NOT_EVALUABLE may still be priced
    assert S.crossing(early, since, now_ms=T0 + 30 * DAY) is not None                   # old enough → out of the read for good
    tie = _sl(11, pend=9)
    tie.loc[9, "te"] = tie.loc[10, "te"]                                                # a pending row at exactly the prefix end holds it
    assert S.crossing(tie, since) is None


def test_verdict_needs_the_whole_and_the_fresh_average_positive():
    q = _sl(10, fresh_from=5)
    assert S.verdict(q)[0] == S.CANDIDATE
    assert S.verdict(q.assign(pct=-0.1))[0] == "KEEP 1.4" and S.verdict(q.assign(pct=0.0))[0] == "KEEP 1.4"
    mix = q.assign(pct=[6.0] * 5 + [-1.0] * 5)
    assert S.verdict(mix)[0] == "KEEP 1.4" and "fresh 5 avg -1.00" in S.verdict(mix)[1] and "in-sample 5 avg +6.00" in S.verdict(mix)[1]   # in-sample winners cannot carry it


def _run(tmp_path, monkeypatch, rows, since=T0, state="s.json", fetch=True, shadow=False, cfg=None, capture=None, klines=None, price_fetch=None):
    cap = capture if capture is not None else {}
    def load(p, since_ms=None, **k):
        cap["since"] = since_ms
        return rows.drop(columns=["pct", "status", "burst", "counted", "fresh"], errors="ignore")
    def price(b, now, fetch=True, store_path=None):
        cap["price_fetch"], cap["store"] = fetch, store_path
        return b.assign(pct=[rows.set_index("pair").pct[p] for p in b.pair], status=[rows.set_index("pair").status[p] for p in b.pair], why="TP", exit_ms=b.te.values)
    monkeypatch.setattr(S.SB, "load_blocked", load)
    monkeypatch.setattr(S.SB, "price_all", price)
    if not shadow:
        monkeypatch.setattr(S.SB, "shadow_episodes", lambda b, t=None: b)
    return "\n".join(S.run(now_ms=T0 + 40 * DAY, state_path=str(tmp_path / state), since_ms=since, store_path="x.csv", fetch=fetch, price_fetch=price_fetch, klines=klines or (lambda p, a: _k()), cfg=cfg or CFG))


CFG = {"frenzy_willy_ht_min_dip_pct": 1.4, "watch_block_willy_ht_failed_spike": True, "frenzy_willy_ht_burst_rejection_enabled": True, "era": "e"}


def _blocked(n, pct=3.0, dip=1.0, fresh_from=0, **k):
    q = _sl(n, pct=pct, **k)
    h = 1.0
    return q.assign(sleeve=S.SLEEVE, lines=S.LINE, price=h * (1 - dip / 100), snap=[{"entry_frenzy_willy_spike_high": h}] * n, key=[str(i) for i in range(n)], bar="", exit_ms=q.te)


def test_run_freezes_once_never_refits_and_passes_the_right_arguments(tmp_path, monkeypatch):
    cap = {}
    out = _run(tmp_path, monkeypatch, _blocked(10), capture=cap)
    assert "Frozen verdict" in out and S.CANDIDATE in out and cap == {"since": S.SINCE, "price_fetch": True, "store": "x.csv"}
    out2 = _run(tmp_path, monkeypatch, _blocked(30, pct=-5.0))
    assert S.CANDIDATE in out2.split("Frozen verdict")[1].split("\n")[0]                # later losers never move the read
    st = json.load(open(tmp_path / "s.json"))
    assert set(st) == {"SLICE@608"} and st["SLICE@608"]["cfg"]["frenzy_willy_ht_min_dip_pct"] == 1.4
    changed = dict(CFG, era="other")
    assert "changed since the frozen read" in _run(tmp_path, monkeypatch, _blocked(10), cfg=changed)


def test_no_fetch_never_freezes_and_a_changed_cut_stops_the_line(tmp_path, monkeypatch):
    assert "Frozen verdict" not in _run(tmp_path, monkeypatch, _blocked(12), state="n.json", fetch=False)
    cap = {}
    out = _run(tmp_path, monkeypatch, _blocked(12), state="m.json", price_fetch=False, capture=cap)
    assert cap["price_fetch"] is False and "Frozen verdict" in out                       # the scout hook: prices not re-fetched, the read still allowed
    c = _run(tmp_path, monkeypatch, _blocked(12), state="c.json", cfg=dict(CFG, frenzy_willy_ht_min_dip_pct=0.7))
    assert "CUT CHANGED" in c and "Frozen verdict" not in c


def test_core_never_counts_nor_shadows_the_slice(tmp_path, monkeypatch):
    real = S.SB.shadow_episodes
    out = _run(tmp_path, monkeypatch, _blocked(20, dip=0.3), state="t.json")
    assert "Frozen verdict" not in out and "SLICE 0/10" in out and "| CORE (dip < 0.7) — stays refused | 20 |" in out
    a = _blocked(11)                                              # the CORE row opens first on P0's coin and is never priced; with real shadowing it must not shadow the SLICE row one hour later
    core = _blocked(1, dip=0.3).assign(pair="Q", key="core", status="PENDING")
    core["te"] = a.te.iloc[0] - 3_600_000
    core["t_ms"] = core.te - 8000
    both = pd.concat([core, a.assign(pair=["Q"] + list(a.pair[1:]))], ignore_index=True)
    monkeypatch.setattr(S.SB, "load_blocked", lambda p, since_ms=None: both.drop(columns=["pct", "status", "burst", "counted", "fresh"]))
    monkeypatch.setattr(S.SB, "price_all", lambda b, now, fetch=True, store_path=None: b.assign(pct=3.0, status=["PENDING" if k == "core" else "PRICED" for k in b.key], why="TP", exit_ms=b.te))
    monkeypatch.setattr(S.SB, "shadow_episodes", real)                                     # _run above replaced it: here the REAL one decides
    out = "\n".join(S.run(now_ms=T0 + 40 * DAY, state_path=None, since_ms=T0, klines=lambda p, a: _k(), cfg=CFG))
    assert "shadowed 0" in out and "priced 11 · pending 1" in out


def test_burst_zone_rows_are_listed_and_never_counted(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, _blocked(12), state="b.json", klines=lambda p, a: _k(vol_recent=2.0, close=0.92))
    assert "SLICE 0/10" in out and "would meet BURST_REJECTION — never counted | 12 |" in out and "Frozen verdict" not in out
    wait = _run(tmp_path, monkeypatch, _blocked(12), state="w.json", klines=lambda p, a: None)
    assert "Frozen verdict" not in wait                                                   # 1m bars not read yet → nothing freezes


def test_fresh_split_and_deploy_lookup(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(S._GK, "dl_deploy_ms", lambda dl, lag_min=0, label="": calls.append((dl, lag_min)) or (T0 + 3 * DAY))
    out = _run(tmp_path, monkeypatch, _blocked(8), since=None, state="f.json")
    assert calls == [(675, 10)] and "fresh 2/5" in out
    monkeypatch.setattr(S._GK, "dl_deploy_ms", lambda *a, **k: None)
    n = _run(tmp_path, monkeypatch, _blocked(12), since=None, state="u.json")
    assert "Frozen verdict" not in n and "all in-sample" in n


def test_malformed_and_corrupt_state(tmp_path, monkeypatch):
    (tmp_path / "v.json").write_text("{bad")
    out = _run(tmp_path, monkeypatch, _blocked(12), state="v.json")
    assert "frozen state corrupt" in out and "Frozen verdict" not in out
    (tmp_path / "x.json").write_text(json.dumps({"SLICE@608": {"oops": 1}}))
    out = _run(tmp_path, monkeypatch, _blocked(12), state="x.json")
    assert "malformed" in out and "Frozen verdict" not in out and json.load(open(tmp_path / "x.json")) == {"SLICE@608": {"oops": 1}}


def test_registry_and_scout_hook():
    w = OR.EXIT["scout_ht_near_high_split_675.py"]["walks"]
    assert "scout_ht_near_high_split_675.py" in OR.classified() and w["frenzy_willy_ht_tp_pct"] == 6.0 and w["frenzy_willy_ht_min_dip_pct"] == 1.4 and w["watch_block_willy_ht_failed_spike"] is True
    op = open(os.path.join(ROOT, "scripts", "opportunity_scout.py")).read()
    assert "import scout_ht_near_high_split_675 as _hns" in op and "_rg_sec += _hns.run(now_ms, price_fetch=False)" in op and op.index("_sbf.run(now_ms)") < op.index("_hns.run(now_ms")
    assert "reports/SCOUT_HT_NEAR_HIGH_SPLIT_675.json" in open(os.path.join(ROOT, ".gitignore")).read()
    assert "HT NEAR_HIGH split" in open(os.path.join(ROOT, "CLAUDE_CURRENT_STATE.md")).read() and "scout_ht_near_high_split_675" in open(os.path.join(ROOT, "reports", "NEXT_BATCH_REVIEW_PLAN.md")).read()
