"""🧱✂ DECISION_LOG 678 — HT NEAR_HIGH cut 1.4 → 0.7: the config everywhere, the zone tracker, the pricer's today's-cut rule, the retired split line."""
import json
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import scout_ht_dip_zone_678 as S        # noqa: E402
import scout_blocked_filters as SB       # noqa: E402
import observe_registry as OR            # noqa: E402

T0 = pd.Timestamp("2026-12-05")


def fr(rows):
    return pd.DataFrame([dict(opened_at=str(T0), closed_at=str(T0 + pd.Timedelta(hours=i * 6 + 2)), pair=f"P{i}", pnl_percentage=p, pnl=p, peak_pnl=pk, entry_price=99.0,
                              entry_frenzy_willy_dip_pct=d, entry_frenzy_willy_spike_high=100.0, close_reason="x", o=T0 + pd.Timedelta(hours=i * 6)) for i, (d, p, pk) in enumerate(rows)])


def rep(rows, tmp_path=None, **k):
    return "\n".join(S.report(frame=fr(rows), since_ms=0, state_path=str(tmp_path / "s.json") if tmp_path else None, now_ms=int((T0 + pd.Timedelta(days=30)).value // 10**6), **k))


def test_groups_and_the_stamp_fallback():
    assert [S.group_of(d) for d in (0.69, 0.7, 1.39, 1.4, None, float("nan"))] == ["CORE", "ZONE", "ZONE", "REST", "UNREAD", "UNREAD"]
    r = fr([(None, 1.0, 1.0)]).iloc[0]
    assert S.dip_of(r) == pytest.approx(1.0) and S.group_of(S.dip_of(r)) == "ZONE"             # no stamp → spike high vs the fill


def test_gate_is_tight_and_read_once(tmp_path):
    assert S.gate([6.0] * 9)[0] == "COLLECTING" and S.gate([6.0] * 10)[0] == "KEEP 0.7"
    assert S.gate([-4.0] * 6 + [6.1] * 4)[0] == "REVERT CANDIDATE"                             # 40 % wins
    assert S.gate([-4.0] * 5 + [3.0] * 5)[0] == "REVERT CANDIDATE"                             # average ≤ 0
    t = rep([(1.0, -4.0, 0.2)] * 10, tmp_path)
    assert "FROZEN" in t and "REVERT CANDIDATE" in t
    assert "REVERT CANDIDATE" in rep([(1.0, 6.0, 6.0)] * 30, tmp_path)                         # never re-decided


def test_the_read_waits_for_an_earlier_zone_fill_still_open(tmp_path):
    op = lambda h, d: pd.DataFrame([dict(o=T0 + pd.Timedelta(hours=h), dip=d)])
    k = dict(tmp_path=tmp_path)
    t = rep([(1.0, -4.0, 0.2)] * 10, open_frame=op(10, 1.0), **k)
    assert "still OPEN — the read waits" in t and "FROZEN" not in t and not os.path.exists(tmp_path / "s.json")
    assert "still OPEN" in rep([(1.0, -4.0, 0.2)] * 10, open_frame=op(10, None), **k)               # unread dip could be a zone fill
    assert "FROZEN" in rep([(1.0, -4.0, 0.2)] * 10, open_frame=op(10, 3.0), **k)                    # ≥ 1.4 % never holds it
    assert "FROZEN" in rep([(1.0, -4.0, 0.2)] * 10, tmp_path=tmp_path / "..", open_frame=op(500, 1.0))   # opened after the 10th


def test_open_rows_of_the_exports(tmp_path):
    base = dict(pair="A", direction="LONG", entry_strategy=S.HT, entry_price=99.0, entry_frenzy_willy_dip_pct=1.0)
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    pd.DataFrame([dict(base, opened_at="2026-12-05T01:00:00", status="OPEN"), dict(base, opened_at="2026-12-05T02:00:00", status="OPEN", pair="B")]).to_csv(a)
    pd.DataFrame([dict(base, opened_at="2026-12-05T01:00:00", status="CLOSED")]).to_csv(b)
    o = S.open_fills([str(a), str(b)])
    assert list(o.pair) == ["B"] and list(o.dip) == [1.0]


def test_dcr_uses_one_calendar_for_both_sides():
    days = pd.date_range("2026-12-01", "2026-12-10")
    f = pd.DataFrame(dict(p=[6.0], c=[pd.Timestamp("2026-12-03 04:00")]))
    assert S.dcr(f, days).startswith(f"DCR {((1 + 0.06 * S.SIZE) ** 0.1 - 1) * 100:+.2f}") and "(10 days)" in S.dcr(f[:0], days)
    t = rep([(1.0, -4.0, 0.2), (3.0, 6.0, 6.0)] + [(1.0, 1.0, 1.0)] * 30)
    n = [x.split(" days)")[0].split("(")[-1] for x in t.split("HT without the zone:")[1].split("→")]
    assert n[0] == n[1]


def test_first_look_names_the_zone_share_of_the_losers():
    t = rep([(1.0, -4.1, 0.3), (1.2, -4.1, 2.0), (3.0, -4.1, 0.1), (1.0, 6.0, 6.0), (2.0, 6.0, 6.0)])
    assert "HT losers since the cut: 3 · in the zone **2** (67 %) · lost -8.2 of -12.3" in t and "never reached +1 %: 1" in t
    assert "zone 0.7–1.4 % (newly admitted): 3" in t and "rest ≥ 1.4 %: 2" in t and "HT without the zone: DCR" in t
    assert "no HT loser" in rep([(1.0, 6.0, 6.0)]) and "none yet" in rep([(2.0, 6.0, 6.0)])
    assert "dip unreadable: 1" in "\n".join(S.report(frame=fr([(None, 6.0, 6.0)]).assign(entry_frenzy_willy_spike_high=None), since_ms=0, state_path=None))


def test_only_fills_after_the_commit_and_not_evaluable_before(monkeypatch):
    assert "0/10" in "\n".join(S.report(frame=fr([(1.0, 6.0, 6.0)]), since_ms=int((T0 + pd.Timedelta(days=1)).value // 10**6), state_path=None))
    monkeypatch.setattr(S._GK, "dl_deploy_ms", lambda *a, **k: None)
    assert any("NOT EVALUABLE" in x for x in S.report(frame=fr([(1.0, 6.0, 6.0)]), state_path=None))


def test_a_malformed_frozen_record_is_flagged_not_overwritten(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({S.KEY: {"oops": 1}}))
    t = rep([(1.0, -4.0, 0.2)] * 10, tmp_path)
    assert "malformed" in t and json.load(open(p)) == {S.KEY: {"oops": 1}}


def test_the_pricer_judges_near_high_on_todays_cut():
    B = pd.DataFrame([dict(sleeve="FRENZY_WILLY_HT", lines=l, sole=("+" not in l), price=100.0 - d, snap={"entry_frenzy_willy_spike_high": 100.0}, pair=p)
                      for p, l, d in (("A", "WILLY_HT_NEAR_HIGH", 1.0), ("B", "WILLY_HT_NEAR_HIGH", 0.5), ("C", "WILLY_FAILED_SPIKE+WILLY_HT_NEAR_HIGH", 1.0),
                                      ("D", "WILLY_FAILED_SPIKE", 1.0))] + [dict(sleeve="FRENZY_WILLY", lines="WILLY_GAP", sole=True, price=99.0, snap={}, pair="E")])
    out = SB.near_high_today(B, 0.7).set_index("pair")
    assert list(out.index) == ["B", "C", "D", "E"] and out.lines["C"] == "WILLY_FAILED_SPIKE" and bool(out.sole["C"]) is True and out.lines["B"] == "WILLY_HT_NEAR_HIGH"
    assert len(SB.near_high_today(B, 1.4)) == 5 and len(SB.near_high_today(B, None)) == 5 and len(SB.near_high_today(B[:0], 0.7)) == 0
    u = B.assign(snap=[{}] * len(B))
    assert len(SB.near_high_today(u, 0.7)) == 5                                                # unreadable dip → the recorded refusal stands


def test_the_gate_key_names_the_cut_and_the_run_applies_it(monkeypatch):
    live = SB.th()
    assert SB._nh_tag("WILLY_HT_NEAR_HIGH") == "|cut0.7" and SB._nh_tag("WILLY_FAILED_SPIKE") == ""
    monkeypatch.setattr(SB, "th", lambda: dict(live, frenzy_willy_ht_min_dip_pct=1.4))
    assert SB._nh_tag("WILLY_HT_NEAR_HIGH") == ""
    src = open(os.path.join(ROOT, "scripts", "scout_blocked_filters.py"), encoding="utf-8").read()
    assert 'B0 = near_high_today(load_blocked(dec_paths, since_ms), th().get("frenzy_willy_ht_min_dip_pct"))' in src


def test_config_registry_hooks_and_plan():
    th = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert th["frenzy_willy_ht_min_dip_pct"] == 0.7
    assert OR.BOOKED["scout_ht_dip_zone_678.py"]["frenzy_willy_ht_min_dip_pct"] == 0.7
    assert all(th[k] == v for k, v in OR.BOOKED["scout_ht_dip_zone_678.py"].items())
    op = open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()
    assert "import scout_ht_dip_zone_678" in op and "import scout_ht_near_high_split_675" not in op and "scout_ht_near_high_split_675.py" in OR.NONE
    plan = open(os.path.join(ROOT, "reports", "NEXT_BATCH_REVIEW_PLAN.md"), encoding="utf-8").read()
    assert "scout_ht_dip_zone_678.py" in plan and "FIRST" in plan
    assert "scout_ht_dip_zone_678.py" in open(os.path.join(ROOT, "CLAUDE_CURRENT_STATE.md"), encoding="utf-8").read()
    assert "SCOUT_HT_DIP_ZONE_678.json" in open(os.path.join(ROOT, ".gitignore"), encoding="utf-8").read()


# 📉 (DECISION_LOG 799) zone × BTC 1 h observe line
def _m5(closes, t0_ms):
    return pd.DataFrame({"open_time": [t0_ms + i * S.M5 for i in range(len(closes))], "c": closes})


def test_btc_ret1h_uses_the_last_closed_bar_and_12_bars_earlier():
    t0 = int(T0.value // 10**6)
    m5 = _m5([100.0] * 12 + [99.0, 101.0], t0)          # bar 12 closes 99, bar 13 (still open at the fill) 101
    o = t0 + 13 * S.M5 + 60_000                          # fill 1 min into bar 13 → last closed = bar 12, vs bar 0
    assert S.btc_ret1h(o, m5) == pytest.approx(-1.0)
    assert S.btc_ret1h(t0 + 5 * S.M5, m5) is None and S.btc_ret1h(o, None) is None


def test_b1h_bar_frozen_rules():
    d = [f"2026-12-{10 + i:02d}" for i in range(8)]
    assert S.b1h_bar([-4.0] * 7, [6.0], d[:7])[0] == "COLLECTING"
    assert S.b1h_bar([-4.0] * 8, [6.0], ["2026-12-10"] * 8)[0] == "COLLECTING"          # < 6 days
    assert S.b1h_bar([-4.0] * 5 + [6.0] * 3, [6.0] * 4, d)[0] == "FILTER CANDIDATE"
    assert S.b1h_bar([6.0] * 5 + [-4.0] * 3, [6.0], d)[0] == "RETIRED"                  # DOWN avg ≥ 0
    assert S.b1h_bar([-4.0] * 5 + [6.0] * 3, [-4.0] * 4, d)[0] == "KEEP OBSERVING"     # not below UP
    assert S.b1h_bar([-4.0] * 5 + [6.0] * 3, [-4.0] * 4, d, final=True)[0] == "COLLECTING"   # second read waits for 15
    assert S.b1h_bar([-4.0] * 5 + [6.0] * 3, [], d)[0] == "KEEP OBSERVING"             # no UP fill → nothing to compare, never a candidate


def test_b1h_section_counts_only_after_the_commit_and_freezes(tmp_path):
    t0 = int(T0.value // 10**6)
    m5 = _m5([100.0 - 0.01 * i for i in range(400)], t0)                               # BTC always falling → DOWN
    z = pd.DataFrame({"o": [T0 + pd.Timedelta(hours=3 + 24 * i) for i in range(9)], "p": [-4.0] * 6 + [6.0] * 3})
    z["c"] = z.o + pd.Timedelta(hours=1)
    st = {}
    L = "\n".join(S.b1h_section(z, t0 + 20 * 86400000, st, True, str(tmp_path / "s.json"), m5=m5, since_ms=t0))
    assert "DOWN:" in L and "UNREAD" in L                                               # fills past the m5 cache end are UNREAD
    L2 = "\n".join(S.b1h_section(z, t0, {}, True, None, m5=m5, since_ms=t0 + 10**12))
    assert "DOWN: none yet" in L2
    assert "NOT EVALUABLE" not in L


def test_b1h_section_v3_row_counts_only_btc_falls_beyond_020():
    t0 = int(T0.value // 10**6)
    n = 2000
    # BTC drifts −0.001 %/bar (≈ −0.012 %/h, DOWN but not V3) except a −1 % step that makes fills in its hour V3.
    c = [100.0 * (1 - 0.00001 * i) for i in range(n)]
    step = 300
    c = [v * (0.99 if i >= step else 1.0) for i, v in enumerate(c)]
    m5 = _m5(c, t0)
    z = pd.DataFrame({"o": [T0 + pd.Timedelta(minutes=5 * (step + 3)), T0 + pd.Timedelta(minutes=5 * (step + 100))], "p": [-4.0, 6.0]})
    z["c"] = z.o + pd.Timedelta(hours=1)
    L = S.b1h_section(z, t0 + 30 * 86400000, {}, True, None, m5=m5, since_ms=t0)
    row = next(x for x in L if "of which BTC fell" in x)
    assert "1 · 0 % wins" in row and "post-hoc, display only" in row
    assert any("DOWN: 2 ·" in x for x in L)


def test_b1h_section_v3_boundary_is_strict_020():
    t0 = int(T0.value // 10**6)
    c = [100.0] * 300 + [99.85] * 100 + [99.85 * 0.9975] * 100      # step −0.15 % at bar 300 (DOWN only), then −0.25 % at bar 400 (V3)
    m5 = _m5(c, t0)
    z = pd.DataFrame({"o": [T0 + pd.Timedelta(minutes=5 * 303), T0 + pd.Timedelta(minutes=5 * 403)], "p": [6.0, -4.0]})
    z["c"] = z.o + pd.Timedelta(hours=1)
    L = S.b1h_section(z, t0 + 30 * 86400000, {}, True, None, m5=m5, since_ms=t0)
    row = next(x for x in L if "of which BTC fell" in x)
    assert "1 · 0 % wins" in row and any("DOWN: 2 ·" in x for x in L)
