"""🧨 DECISION_LOG 674 — EXH_SQUEEZE observe lines: zone rules, today's-filter cohort, market features, frozen bar, registry + scout hook."""
import os
import sys
from types import SimpleNamespace

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import scout_exh_squeeze_674 as S                  # noqa: E402
import observe_registry as OR                      # noqa: E402

DAY, M5, M15, H1 = 86_400_000, 300_000, 900_000, 3_600_000
TH = SimpleNamespace(exhaustion_bear80_block_enabled=True, exhaustion_bear_pct_max=80.0, exhaustion_early_spike_block_enabled=True,
                     exhaustion_min_hours_after_spike=0.5, exhaustion_ssc_oivol_block_enabled=True, exhaustion_ssc_oivol_ssc_min=-0.0366,
                     exhaustion_ssc_oivol_oivol_min=0.128, exhaustion_tp_atr_mult=20.0, exhaustion_tp_cap_pct=7.0, exhaustion_sl_atr_mult=1.5,
                     exhaustion_sl_cap_pct=6.0, exhaustion_max_hold_hours=24.0)


def _row(**k):
    d = dict(entry_exh_oi_vol=0.06, entry_exh_ret_1h_pct=2.0, entry_frenzy_hours=7.0, entry_bear_pct=20.0, entry_exh_spot_share_chg=-0.05)
    return dict(d, **k)


def _ft(**k):
    return dict(dict(fund=-0.02, oi=1.0, vmult=2.1, btc=0.1), **k)


def test_frozen_constants():
    assert (S.FUND_MAX, S.OIVOL_MAX, S.VMULT_MIN, S.HRS_MAX, S.SCORE_MIN, S.FRESH_MIN, S.DL) == (-0.015, 0.075, 2.0463586, 4.0, 4, 5, 674)
    assert str(S.BATCH0)[:10] == "2026-11-18" and S.READS == ((15, 8), (30, 10)) and S.BE_WR == 0.4328


def test_todays_filters_and_missing_stamps_never_block():
    assert S.kept(_row(), TH)
    assert not S.kept(_row(entry_bear_pct=81), TH) and S.kept(_row(entry_bear_pct=80), TH)
    assert not S.kept(_row(entry_frenzy_hours=0.3), TH) and S.kept(_row(entry_frenzy_hours=0.5), TH)
    assert not S.kept(_row(entry_exh_spot_share_chg=-0.01, entry_exh_oi_vol=0.2), TH) and S.kept(_row(entry_exh_spot_share_chg=-0.01, entry_exh_oi_vol=0.1), TH)
    assert S.kept(_row(entry_bear_pct=None, entry_frenzy_hours=None, entry_exh_spot_share_chg=None), TH)
    off = SimpleNamespace(**dict(TH.__dict__, exhaustion_bear80_block_enabled=False))
    assert S.kept(_row(entry_bear_pct=99), off)


def test_ssc_oivol_is_strict_and_matches_the_engine():
    from services.exhaustion import ssc_oivol_block
    assert S.kept(_row(entry_exh_spot_share_chg=-0.0366, entry_exh_oi_vol=0.2), TH) and S.kept(_row(entry_exh_spot_share_chg=-0.03, entry_exh_oi_vol=0.128), TH)
    for ssc, ov in ((-0.0366, 0.2), (-0.03, 0.128), (-0.03, 0.2), (-0.05, 0.2)):
        assert S.kept(_row(entry_exh_spot_share_chg=ssc, entry_exh_oi_vol=ov), TH) is not bool(ssc_oivol_block(ssc, ov * 1e6, 1e6, TH)[0])


def test_zone_cuts_are_inclusive_at_the_base_and_strict_above_zero():
    assert S.zones(_row(entry_exh_oi_vol=0.075), _ft(fund=-0.015))[0] == "zone"
    assert S.zones(_row(), _ft(fund=-0.0149))[0] == "rest" and S.zones(_row(entry_exh_oi_vol=0.0751), _ft())[0] == "rest"
    assert S.zones(_row(entry_exh_ret_1h_pct=0.0), _ft())[0] == "rest"
    assert S.zones(_row(), _ft(fund=None))[0] == "unscored" and S.zones(_row(entry_exh_ret_1h_pct=None), _ft())[0] == "unscored"
    assert S.zones(_row(entry_exh_oi_vol=None), _ft(fund=0.0)) == ("rest", "rest")               # one failed condition is enough to be rest
    assert S.zones(_row(entry_funding_rate=-0.02), _ft(fund=-0.005))[0] == "rest"                  # the bot's estimate is never used


def test_score_needs_four_known_true_and_unknown_never_counts_as_true():
    assert S.zones(_row(entry_frenzy_hours=2.0), _ft())[1] == "zone"
    assert S.zones(_row(entry_frenzy_hours=9.0), _ft())[1] == "zone"                                # 4 of 5
    assert S.zones(_row(entry_frenzy_hours=9.0), _ft(btc=-0.1))[1] == "rest"                        # 3 of 5
    assert S.zones(_row(entry_frenzy_hours=9.0), _ft(btc=None))[1] == "unscored"                    # 3 + 1 unknown could be 4
    assert S.zones(_row(entry_frenzy_hours=9.0, entry_exh_ret_1h_pct=-1.0), _ft(btc=None))[1] == "rest"
    assert S.signs(_row(), _ft(vmult=S.VMULT_MIN))[2] is False
    assert S.zones(_row(), None)[1] == "unscored"


def test_vmult_and_oi_change():
    assert abs(S.vmult_of([1.0] * 20 + [3.0]) - 3.0) < 1e-12 and S.vmult_of([1.0] * 19) is None and S.vmult_of([0.0] * 20 + [1.0]) is None
    T = 10 * H1
    rows = [(T - M5 - k * M5, 110.0 - k) for k in range(0, 14)][::-1]
    assert abs(S.oi_change(rows, T) - ((110.0 / 98.0) - 1) * 100) < 1e-9                                # newest ≤ T − 5 min vs ≤ that − 1 h
    assert S.oi_change(rows, T + 40 * 60_000) is None and S.oi_change([], T) is None                   # stale newest / nothing
    assert S.oi_change([(T - M5, 5.0)], T) is None and S.oi_change(rows + [(T, 999.0)], T) == S.oi_change(rows, T)   # a row after T − 5 min is unseen


def _getter(T, oi=True, m15=True, b5=True, fund=-0.02):
    def get(u):
        if "fundingRate" in u:
            return [dict(fundingTime=T - H1, fundingRate=str(fund))]
        if "openInterestHist" in u:
            return [dict(timestamp=str(T - M5 - k * M5), sumOpenInterestValue=str(100 - k)) for k in range(0, 14)] if oi else []
        if "interval=15m" in u:
            return [[T - M15 * (21 - i) - (0 if m15 else M15), 0, 0, 0, 0, 0, 0, 3.0 if i == 20 else 1.0] for i in range(21)]
        return [[T - M5 * (13 - i) - (0 if b5 else M5), 0, 0, 0, 100 + i] for i in range(13)]
    return get


def test_fetch_feats_reads_only_up_to_the_signal_bar_and_never_invents():
    T = 1_800_000_000_000 // M15 * M15
    seen = []
    g = _getter(T)
    r = S.fetch_feats("XUSDT", T, lambda u: (seen.append(u), g(u))[1])
    assert abs(r["vmult"] - 3.0) < 1e-12 and r["oi"] > 0 and abs(r["btc"] - 12.0) < 1e-9 and r["fund"] == -0.02
    assert any(f"endTime={T - 1}&limit=21" in u for u in seen) and any(f"endTime={T - 1}&limit=13" in u for u in seen)
    assert S.fetch_feats("XUSDT", T, _getter(T, m15=False))["vmult"] is None and S.fetch_feats("XUSDT", T, _getter(T, b5=False))["btc"] is None   # a stale last bar
    assert S.fetch_feats("XUSDT", T, _getter(T, oi=False))["oi"] is None and S.fetch_feats("XUSDT", T, lambda u: None) == {"oi": None, "vmult": None, "btc": None}
    assert S.fetch_feats("XUSDT", T, lambda u: [dict(fundingTime=T - 10 * H1, fundingRate="-0.05")] if "fundingRate" in u else None).get("fund") is None   # too old


def test_signal_close_is_the_15m_floor():
    o = pd.Timestamp("2026-11-30T05:15:27")
    assert S.signal_close(o) == int(pd.Timestamp("2026-11-30T05:15:00").value // 10**6)


def test_net_stops_on_429_and_arms_the_shared_cooldown(monkeypatch):
    import urllib.error
    armed, calls = [], []
    def boom(*a, **k):
        calls.append(1)
        raise urllib.error.HTTPError("u", 429, "x", {}, None)
    monkeypatch.setattr(S.urllib.request, "urlopen", boom)
    monkeypatch.setattr(S.NF, "_arm_cooldown", lambda *a: armed.append(a))
    monkeypatch.setattr(S.LS, "_cooling", lambda now: False)
    monkeypatch.setattr(S.LS, "PACE_S", 0)
    n = S.Net(S.LS.Budget())
    assert n.get("/x") is None and n.get("/y") is None and len(calls) == 1 and len(armed) == 1     # the second call never leaves
    monkeypatch.setattr(S.LS, "_cooling", lambda now: True)
    m = S.Net(S.LS.Budget())
    assert m.get("/x") is None and len(calls) == 1 and m.bud.stop                                  # a running shared cooldown stops everything


def _csv(tmp_path, rows):
    base = dict(direction="SHORT", status="CLOSED", entry_strategy="EXHAUSTION_SHORT", close_reason="FRENZY_TP", notional_value=1000.0, quantity=1.0, entry_price=1.0,
                entry_exh_model_slip_pct=0.0, entry_exh_q5_usd=1e6, entry_exh_tp_pct=7.0, entry_exh_sl_pct=5.0, entry_exh_atr_pct=4.0, entry_exh_universe="FRENZY",
                closed_at="2026-12-01T00:00:00", pnl=1.0, entry_bear_pct=20.0, entry_exh_spot_share_chg=-0.05, entry_frenzy_hours=7.0, funding_fee_usd=0.0)
    p = tmp_path / "scalpars_orders_paper_x.csv"
    pd.DataFrame([dict(base, **r) for r in rows]).to_csv(p, index=False)
    return [str(p)]


def _rows(zone_pct, rest_pct, n_days=9, per_day=2, start="2026-12-01"):
    r, d0 = [], pd.Timestamp(start)
    for d in range(n_days):
        day = f"{d0 + pd.Timedelta(days=d):%Y-%m-%d}"
        for h in range(per_day):
            r.append(dict(opened_at=f"{day}T0{h + 1}:00:20", pair=f"Z{d}{h}USDT", pnl_percentage=zone_pct, entry_exh_oi_vol=0.05, entry_exh_ret_1h_pct=3.0))
        r.append(dict(opened_at=f"{day}T07:00:20", pair=f"R{d}USDT", pnl_percentage=rest_pct, entry_exh_oi_vol=0.5, entry_exh_ret_1h_pct=3.0))
    return r


def _feat(p, T, want):
    return {k: v for k, v in dict(fund=-0.02, oi=1.0, vmult=3.0, btc=1.0).items() if k in want}


def _run(tmp_path, rows, since=None, feat=None, state="s.json", cache="c.json", th=TH, now="2026-12-29", **k):
    return "\n".join(S.run(paths=_csv(tmp_path, rows), state_path=str(tmp_path / state), cache_path=str(tmp_path / cache) if cache else None, th=th, fetch=False, since_ms=since,
                           feat_fn=feat or _feat, now_ms=int(pd.Timestamp(now).value // 10**6), **k))


LATE = dict(opened_at="2026-12-28T05:00:20", pair="LATEUSDT", pnl_percentage=1.0, entry_exh_oi_vol=0.5)
SINCE = int(pd.Timestamp("2026-11-30").value // 10**6)
FAR = int(pd.Timestamp("2027-06-01").value // 10**6)


def test_whole_batch_is_counted_and_a_read_waits_for_five_fresh_fills(tmp_path, monkeypatch):
    monkeypatch.setattr(S._GK, "dl_deploy_ms", lambda *a, **k: None)                                  # since_ms None must mean: the commit is not in git
    rows = _rows(-2.0, 4.0) + [LATE]
    a = _run(tmp_path, rows, since=SINCE)                                                               # every zone fill is fresh → candidate
    assert a.count("Frozen verdict @ 15 fills") == 2 and S.ES.CANDIDATE in a
    b = _run(tmp_path, rows, since=FAR, state="t.json")                                                 # same fills, all in-sample → no read at all
    assert "Frozen verdict" not in b and "| zone (whole batch, today's filters) | 18 |" in b
    c = _run(tmp_path, rows, since=None, state="u.json")                                                # no commit yet → no read
    assert "Frozen verdict" not in c


def test_fresh_losers_are_needed_for_a_candidate():
    z = pd.DataFrame(dict(pct=[-3.0] * 15, day=[f"d{i % 8}" for i in range(15)], pair=[f"P{i}" for i in range(15)]))
    r = z.iloc[:3].assign(pct=5.0)
    assert S.verdict(z, r, z.iloc[:5])[0] == S.ES.CANDIDATE
    assert S.verdict(z, r, z.iloc[:4])[0] == "KEEP OBSERVING" and S.verdict(z, r, z.iloc[:5].assign(pct=1.0))[0] == "KEEP OBSERVING"


def test_a_frozen_read_survives_earlier_rows_that_would_flip_it(tmp_path):
    rows = _rows(-2.0, 4.0) + [LATE]
    a = _run(tmp_path, rows, since=SINCE, now="2026-12-16")
    line = [x for x in a.splitlines() if x.startswith("Frozen verdict")][0]
    early = _rows(30.0, 0.0, n_days=9, start="2026-11-22")                                              # 18 earlier zone winners: a re-judged read would be RETIRED
    b = _run(tmp_path, early + rows, since=SINCE, now="2026-12-16")
    assert line in b and b.count("Frozen verdict") == 2
    assert "| zone (whole batch, today's filters) | 36 |" in b                                         # the earlier winners ARE in the live table (a re-judged read would flip)


def test_no_read_before_a_later_fill_closes_the_24h_window(tmp_path):
    out = _run(tmp_path, _rows(-2.0, 4.0, n_days=8), since=SINCE, now="2026-12-10")                     # crossing on the last day, nothing 24 h later
    assert "Frozen verdict" not in out and "Now:" in out


def test_second_read_only_after_keep_observing_and_never_after_a_config_change(tmp_path):
    import json
    good = dict(state="KEEP OBSERVING", detail="d", at="x", run_at="y", cfg=S.cfg_snapshot(TH))
    rows = _rows(-2.0, 4.0, n_days=16) + [LATE]
    for st, want in ((dict(good), 2), (dict(good, state="RETIRED"), 1)):
        p = tmp_path / "k.json"
        p.write_text(json.dumps({l: st for l in S.LINES}))
        assert _run(tmp_path, rows, since=SINCE, state="k.json", now="2026-12-29").count("Frozen verdict") == 2 * want
    (tmp_path / "k2.json").write_text(json.dumps({l: good for l in S.LINES}))
    off = SimpleNamespace(**dict(TH.__dict__, exhaustion_bear80_block_enabled=False))
    c = _run(tmp_path, rows, since=SINCE, state="k2.json", th=off)
    assert "@ 30" not in c and "config changed since the frozen read" in c


def test_retired_when_the_zone_wins_and_filtered_rows_stay_out(tmp_path):
    rows = _rows(2.0, -1.0) + [LATE, dict(opened_at="2026-12-02T09:00:20", pair="BEARUSDT", pnl_percentage=-50.0, entry_exh_oi_vol=0.05, entry_exh_ret_1h_pct=3.0, entry_bear_pct=95.0)]
    out = _run(tmp_path, rows, since=SINCE)
    assert out.count("RETIRED") >= 2 and "-50" not in out
    assert "| zone (whole batch, today's filters) | 18 | 9 | 100% | +2.000 % |" in out                  # the BEAR80 row is filtered


def test_rows_before_the_batch_are_out_and_an_unread_sign_holds_only_its_prefix(tmp_path):
    old = dict(opened_at="2026-11-10T09:00:20", pair="OLDUSDT", pnl_percentage=-9.0, entry_exh_oi_vol=0.05, entry_exh_ret_1h_pct=3.0)
    part = lambda p, T, want: {k: v for k, v in _feat(p, T, want).items() if k != "oi"}
    out = _run(tmp_path, _rows(-2.0, 4.0) + [LATE, old], since=SINCE, feat=part, now="2026-12-29")
    assert "Frozen verdict" not in out and "a read whose prefix holds one of them waits" in out and "| zone (whole batch, today's filters) | 18 |" in out   # RISING needs no market sign
    late = lambda p, T, want: {} if p == "LATEZUSDT" else _feat(p, T, want)
    z = dict(opened_at="2026-12-28T06:00:20", pair="LATEZUSDT", pnl_percentage=-1.0, entry_exh_oi_vol=0.05, entry_exh_ret_1h_pct=3.0)
    ok = _run(tmp_path, _rows(-2.0, 4.0) + [LATE, z], since=SINCE, feat=late, state="v.json", cache="d.json", now="2026-12-29")
    assert ok.count("Frozen verdict @ 15") == 2                                                         # the unread fill comes after the crossing prefix
    fin = _run(tmp_path, _rows(-2.0, 4.0) + [LATE], since=SINCE, feat=part, state="w.json", cache="e.json", now="2027-02-01")
    assert "a read whose prefix" not in fin                                                             # past 29 days a missing sign is UNKNOWN for good, nothing pends


def test_old_era_rows_are_repriced_and_unpriced_rows_hold(tmp_path):
    rows = [dict(opened_at="2026-11-19T00:30:20", pair="OLDERAUSDT", pnl_percentage=9.9, entry_exh_oi_vol=0.5, entry_exh_tp_pct=10.0, entry_exh_sl_pct=4.0, entry_exh_atr_pct=3.0)]
    te = int(pd.Timestamp(rows[0]["opened_at"]).value // 10**6)
    base = te // 60_000 * 60_000
    bars = lambda p, t, n: [[base + k * 60_000, 1.0, 1.0, 1.0, 1.0] for k in range(5)] + [[base + 5 * 60_000, 1.0, 1.0, 0.92, 0.93]]
    fr = lambda p, t: [dict(fundingTime=te + 60_000, fundingRate="-0.01", markPrice="1.0"), dict(fundingTime=te + 4 * H1, fundingRate="-0.01", markPrice="1.0")]
    o = _run(tmp_path, rows, since=SINCE, bars_fn=bars, fund_fn=fr, cache="p.json")
    assert "| rest | 1 | 1 | 100% | +5.930 % |" in o                                                    # 7 − 0.07 fees − 1.00 funding, not the booked 9.9
    u = _run(tmp_path, rows, since=SINCE, bars_fn=lambda *a: None, fund_fn=fr, cache="q.json", now="2026-11-19T06:00:00")
    assert "could be priced" in u and "pending OLDERAUSDT" in u
    stale = _run(tmp_path, rows, since=SINCE, bars_fn=lambda p, t, n: [[base, 1.0, 1.0, 1.0, 1.0]], fund_fn=fr, cache="r.json")
    assert "NOT_EVALUABLE OLDERAUSDT" in stale and "pending" not in stale                               # 48 h after the open
    assert S.price_row(dict(entry_price=1.0, entry_exh_tp_pct=10.0, entry_exh_sl_pct=4.0, entry_exh_atr_pct=3.0, o=pd.Timestamp(rows[0]["opened_at"])), TH, bars(0, 0, 0), [])[0] is None   # an empty funding list is never zero funding


def test_cache_round_trip_and_a_corrupt_cache_holds_the_freeze(tmp_path):
    rows = _rows(-2.0, 4.0) + [LATE]
    calls = []
    cnt = lambda p, T, want: (calls.append(p), _feat(p, T, want))[1]
    _run(tmp_path, rows, since=SINCE, feat=cnt)
    n = len(calls)
    _run(tmp_path, rows, since=SINCE, feat=cnt, state="z.json")
    assert n > 0 and len(calls) == n                                                                    # everything came from the cache
    (tmp_path / "x.json").write_text("{broken")
    out = _run(tmp_path, rows, since=SINCE, cache="x.json", state="y.json")
    assert "Frozen verdict" not in out and "feature cache damaged" in out and (tmp_path / "x.json.bad").exists()


def test_price_row_walks_at_today_tp_and_adds_settled_funding_inside_the_hold():
    o = pd.Timestamp("2026-11-19T00:30:20")
    te = int(o.value // 10**6)
    b0 = te // 60_000 * 60_000
    bars = [[b0 + k * 60_000, 1.0, 1.0, 1.0, 1.0] for k in range(0, 5)] + [[b0 + 5 * 60_000, 1.0, 1.0, 0.92, 0.93]]
    r = dict(entry_price=1.0, entry_exh_tp_pct=10.0, entry_exh_sl_pct=4.0, entry_exh_atr_pct=3.0, entry_exh_model_slip_pct=0.0, o=o, entry_depth_mode=None, entry_depth_walk_pct=None)
    ex = b0 + 5 * 60_000
    f = [(te - 1000, -0.05), (te + 60_000, -0.01), (ex, -0.02), (ex + 60_000, -0.5), (ex + 8 * H1, -0.5)]
    pct, why = S.price_row(r, TH, bars, f)
    assert why == "TP" and abs(pct - (7.0 - 0.05 - 0.02 - 3.0)) < 1e-6                                  # −0.01 and the settlement at the exit minute's open are paid; before entry / after exit never
    assert S.price_row(r, TH, None, f) == (None, "UNPRICED") and S.price_row(r, TH, bars, f[:3])[1] == "FUNDING NOT KNOWN"


def test_dcr_dd_counts_every_calendar_day_and_first_day_losses():
    a = pd.DataFrame(dict(day=["2026-12-01", "2026-12-04"], pct=[-10.0, 2.0]))
    d, dd = S.dcr_dd(a)
    assert abs(dd + 6.09375) < 1e-6 and abs(d - ((((1 - .0609375) * (1 + 0.0121875)) ** 0.25 - 1) * 100)) < 1e-9
    assert S.dcr_dd(a.iloc[:0]) == (0.0, 0.0)
    b = pd.DataFrame(dict(day=["2026-11-18", "2026-11-19", "2026-11-20", "2026-11-30"], pct=[1.0, 1.0, 1.0, -5.0], z0=["rest", "rest", "rest", "zone"]))
    left = S.dcr_dd(b[b.z0 != "zone"], n_days=13)[0]
    assert f"→ {left:+.2f} %/day" in S.block_line(b, "z0")                                             # the same 13 days before and after


def test_registry_scout_hook_and_state_files():
    assert "scout_exh_squeeze_674.py" in OR.classified() and OR.BOOKED["scout_exh_squeeze_674.py"]["exhaustion_tp_cap_pct"] == 6.0   # 🔁 (794) TP-6 exit
    assert S.REBASE_DL == 793 and S.STATE.endswith("SCOUT_EXH_SQUEEZE_674_rb793.json") and S.CACHE.endswith("SCOUT_EXH_SQUEEZE_674_CACHE.json")
    op = open(os.path.join(ROOT, "scripts", "opportunity_scout.py")).read()
    assert "import scout_exh_squeeze_674 as _esq" in op and "_rg_sec += _esq.run(now_ms)" in op
    gi = open(os.path.join(ROOT, ".gitignore")).read()
    assert "reports/SCOUT_EXH_SQUEEZE_674.json" in gi and "reports/SCOUT_EXH_SQUEEZE_674_CACHE.json" in gi
    assert "EXH_SQUEEZE_RISING" in open(os.path.join(ROOT, "CLAUDE_CURRENT_STATE.md")).read() and "scout_exh_squeeze_674" in open(os.path.join(ROOT, "reports", "NEXT_BATCH_REVIEW_PLAN.md")).read()


def test_booked_today_rebased_794():
    """🔁 (DECISION_LOG 794) a row's booked % is today's exit only when its TP-7-era stamp is ≤ today's cap (6 since DL 793); a stamp above
    the cap (a TP-7 hit range / a row open at the deploy) is re-walked at today's levels."""
    th6 = SimpleNamespace(**dict(vars(TH), exhaustion_tp_cap_pct=6.0))
    o = pd.Timestamp("2026-12-10 10:00")
    assert S.booked_today(dict(entry_exh_tp_pct=6.0, entry_exh_atr_pct=0.5, o=o), th6) is True          # TP 6 era
    assert S.booked_today(dict(entry_exh_tp_pct=5.5, entry_exh_atr_pct=0.275, o=o), th6) is True        # 20 × ATR under both caps — same exit
    assert S.booked_today(dict(entry_exh_tp_pct=7.0, entry_exh_atr_pct=2.0, o=o), th6) is False         # TP 7 stamp → re-walked at 6
    assert S.booked_today(dict(entry_exh_tp_pct=7.0, entry_exh_atr_pct=2.0, o=o), TH) is True           # under a TP-7 config it is booked
    assert S.booked_today(dict(entry_exh_tp_pct=10.0, entry_exh_atr_pct=2.0, o=o), th6) is False        # TP-10 era
    assert S.booked_today(dict(entry_exh_tp_pct=None, entry_exh_atr_pct=2.0, o=o), th6) is False
