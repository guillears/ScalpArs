"""10-08a (DECISION_LOG 250): FRENZY sleeve fills priced at the FIXED +3 (lock retired), WIDE hold-green ATR cap 3.0, bearish-day block.
History — DECISION_LOG 234 (2026-10-06, STACK 2026-10-06d): the master prices FRENZY sleeve fills with the LIVE lock exit (peak ≥ +3 → max(+2,
peak − 2)) instead of the retired fixed +3 TP, and replays the WIDE hold-green rule (DECISION_LOG 231) with the engine's own function.
Data-integrity test on the committed reports/MASTER_POOL_stacked.csv (regenerate it after any builder change)."""
import os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _m():
    return pd.read_csv(os.path.join(ROOT, "reports", "MASTER_POOL_stacked.csv"), low_memory=False)


def _th():
    import json
    return json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]


def test_frenzy_fixed_tp_pricing():
    """10-08a (DECISION_LOG 250): the live exit is the fixed +3 again (lock off) — every kept FRENZY fill whose recorded peak reached +3
    books +3 (every era); below +3 the as-traded pct."""
    th = _th()
    tp = float(th["frenzy_tp_pct"])
    assert float(th["frenzy_lock_arm_pct"]) == 0 and tp == 1.5   # DECISION_LOG 283 (3.0 at 250)
    M = _m()
    f = M[(M.stack_keep == True) & M.entry_strategy.astype(str).isin(["FRENZY_LONG", "FRENZY_WIDE", "FRENZY_LITE"])]   # WILLY: own exit (282)
    assert f.peak_pnl.notna().all()
    lt = float(th["frenzy_lite_tp_pct"])
    assert lt == 3.0                                                             # DECISION_LOG 284: LITE's own TP, LONG / WIDE +1.5
    # 10-16a (DECISION_LOG 301) LITE C: a LITE fill runs +3 inside the zone (vol mult ≥ 20 ∧ BTC 1h slope > 0), else +2 (missing stamp → +2)
    assert th["frenzy_lite_c_enabled"] is False                                   # DECISION_LOG 420: LITE C off, every LITE fill +3
    lite = f.entry_strategy.astype(str) == "FRENZY_LITE"
    tps = np.where(lite, lt, tp)
    _c = pd.read_csv(os.path.join(ROOT, "reports", "LITE_C_REVERT_CF.csv"))
    _c = set(zip(_c.opened_at.astype(str).str[:19], _c.pair))
    cf = np.array([(str(a)[:19], p) in _c for a, p in zip(f.opened_at, f.pair)])   # really closed at +2: re-walked
    reached = f.peak_pnl.astype(float).values >= tps
    hit = f[reached & ~cf]
    assert len(hit) >= 4 and np.allclose(hit.stack_pct, tps[reached & ~cf])
    three = f[lite & np.isclose(f.stack_pct, 3.0)]
    _wb = set(M[M.stack_block_reason.astype(str).str.startswith("FRENZY_LITE_BLOCK_")].pair)   # (DL 527) refused by the armed LITE filter
    assert {"METUSDT", "HEMIUSDT", "DEEPUSDT"} <= set(three.pair) | _wb             # 420: the capped ones back at +3 (or watch-blocked since 527)
    assert "DEEPUSDT" in set(three.pair) and "METUSDT" in _wb                    # MET 10-07: BTC EMA20 −0.0063 → LITE_BTC_EMA20_DOWN
    assert "HEMIUSDT" in _wb                                                      # (568) HEMI 10-07: LITE_WEAK_HOLD (DL 556) since STACK 11-16a
    _saved = f[f.pair.isin(["BTWUSDT", "EPICUSDT"]) & lite]
    assert (_saved.stack_pct < 0).any() or {"BTWUSDT", "EPICUSDT"} & _wb           # 420: the saved ones back to the stop (or watch-blocked since 568)
    _l4 = (f.entry_strategy.astype(str) == "FRENZY_LONG") & (pd.to_numeric(f.entry_frenzy_stop_pct, errors="coerce") >= 3.5)   # (527) −4 era → −3
    assert np.allclose(f[_l4 & ~reached].stack_pct, -3.0, atol=0.05)              # B25's −4 LONG losers on today's −3 (own slip kept)
    rest = f[~reached & ~cf & ~_l4]
    assert len(rest) > 0 and np.allclose(rest.stack_pct, rest.pnl_percentage)    # stops before +3 stay as traded
    assert (np.sign(f.stack_pnl) == np.sign(f.stack_pct)).all()


def test_frenzy_fixed_pct_rule():
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from build_master_pool import frenzy_fixed_pct as fp
    assert fp("FRENZY_LONG", 3.0, -3.0, 3.0) == 3.0 and fp("FRENZY_WIDE", 5.1, 3.47, 3.0) == 3.0 and fp("FRENZY_LITE", 3.26, -3.0, 3.0) == 3.0   # (250) peak ≥ 3 books +3
    assert fp("FRENZY_LONG", 2.99, -3.0, 3.0) == -3.0
    # 10-12d (DECISION_LOG 283): the frozen default TP is +1.5 — a peak ≥ +1.5 books +1.5 (a +3 TP fill too); below it the as-traded pct
    assert fp("FRENZY_LONG", 1.5, -3.0) == 1.5 and fp("FRENZY_WIDE", 3.0, 3.0) == 1.5 and fp("FRENZY_LITE", 1.49, -3.0) == -3.0
    # 10-12e (DECISION_LOG 284): FRENZY_LITE's own frozen TP is +3 — a peak in [1.5, 3) keeps its as-traded pct, a peak ≥ 3 books +3
    assert fp("FRENZY_LITE", 2.2, -3.0) == -3.0 and fp("FRENZY_LITE", 3.1, 3.05) == 3.0 and fp("FRENZY_LONG", 2.2, -3.0) == 1.5
    assert fp("FRENZY_LONG", None, -1.2) == -1.2 and fp("FRENZY_LONG", float("nan"), 0.4) == 0.4
    assert fp("MOMENTUM", 5.0, 1.0) == 1.0                                        # other sleeves never


def test_bearish_day_stack_block():
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from build_master_pool import frenzy_bearish_stack_block as bb
    assert bb("FRENZY_LONG", -0.4, -0.02) and bb("FRENZY_WIDE", -0.9, -0.1) and bb("FRENZY_LITE", -0.1, -0.1)   # bearish → refused
    assert not bb("FRENZY_LONG", -0.4, 0.02) and not bb("FRENZY_LONG", 0.3, -0.2)                              # one leg ≥ 0 → kept
    assert not bb("FRENZY_LONG", None, -0.2) and not bb("FRENZY_LONG", float("nan"), float("nan"))             # unreadable → kept (fail-open)
    assert not bb("MOMENTUM", -0.4, -0.2)
    M = _m()
    f = M[M.entry_strategy.astype(str).isin(["FRENZY_LONG", "FRENZY_WIDE", "FRENZY_LITE"])]   # WILLY is exempt from the bearish block (251)
    r1, g = pd.to_numeric(f.entry_btc_1d_ret_pct, errors="coerce"), pd.to_numeric(f.entry_btc_trend_gap_pct, errors="coerce")
    bear = f[(r1 < 0) & (g < 0)]
    assert len(bear) >= 2 and not (bear.stack_keep == True).any()               # FLUID 10-06 / AIN 10-03: refused (hold-green judged first → its label)
    kept = f[f.stack_keep == True]
    assert len(kept) >= 8 and not ((pd.to_numeric(kept.entry_btc_1d_ret_pct, errors="coerce") < 0)
                                   & (pd.to_numeric(kept.entry_btc_trend_gap_pct, errors="coerce") < 0)).any()   # every kept fill is non-bearish
    enj = f[(f.pair == "ENJUSDT") & (pd.to_numeric(f.entry_btc_1d_ret_pct, errors="coerce") < 0)]
    # ENJ 10-03: day < 0 but gap > 0 → never refused as a bearish day (kept, or since DL 527 refused by the armed LONG_WEAK_FRENZY filter — 100.7×)
    assert len(enj) and not (enj.stack_block_reason.astype(str) == "FRENZY_BEARISH_DAY").any()
    assert ((enj.stack_keep == True) | enj.stack_block_reason.astype(str).str.startswith("FRENZY_LONG_BLOCK_")).all()


def test_wide_off_refused_in_master():
    """10-14b (DECISION_LOG 291): frenzy_wide_enabled false → EVERY FRENZY_WIDE fill refused FRENZY_WIDE_OFF in the first pass (a blacklisted
    pair would keep its blacklist reason), never re-priced, never a chop-burst neighbour. Supersedes the 10-06d master hold-green replay test
    (that pass now sees no kept WIDE row; the rule itself stays pinned by tests/test_frenzy_wide_hold_green.py)."""
    assert _th()["frenzy_wide_enabled"] is False
    M = _m()
    w = M[M.entry_strategy.astype(str) == "FRENZY_WIDE"]
    assert len(w) >= 12 and not (w.stack_keep == True).any() and (w.stack_pnl == 0).all() and w.stack_pct.isna().all()
    assert set(w.stack_block_reason) <= {"FRENZY_WIDE_OFF", "PAIR_BLACKLIST", "SLEEVE_PAIR_BLACKLIST"} and (w.stack_block_reason == "FRENZY_WIDE_OFF").sum() >= 12
    bld = open(os.path.join(ROOT, "scripts", "build_master_pool.py"), encoding="utf-8").read()
    assert "k, why = False, 'FRENZY_WIDE_OFF'" in bld and (M.stack_version == "2026-12-31a").all()
    assert os.path.exists(os.path.join(ROOT, "reports", "WIDE_STREAK_REBUILD.csv"))   # the hold-green replay input stays (re-enable path)


def test_b17_archived():
    M = _m()
    assert (M.era == "B17").sum() == 25 and os.path.exists(os.path.join(ROOT, "reports", "BASELINE17_batch1003-1006_orders.csv"))
    bld = open(os.path.join(ROOT, "scripts", "build_master_pool.py")).read()
    assert 'STACK_VERSION = "2026-12-31a"' in bld and "frenzy_fixed_pct(strat," in bld and 'reason[n] = "FRENZY_BEARISH_DAY"' in bld
    assert "WIDE_HG_MAX_ATR_FROZEN = 12.0, 3.0" in bld and "Prior 10-06d — 10-06d:" in bld   # the STACK history keeps every step


def test_wide_hold_green_cap_is_era_aware():
    """10-08a deep review: a PRE-raise WIDE fill with ATR in (2.5, 3.0] on a red candle must not be re-coded GREEN_BAR and kept as WIDE —
    the cap in force when it opened (2.5) codes it ATR_HIGH → refused (FRENZY_WIDE_ATR_HIGH); from the raise the 3.0 cap applies."""
    import sys
    from types import SimpleNamespace
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import build_master_pool as B
    from services.frenzy import frenzy_wide_hold_green_block
    th = SimpleNamespace(frenzy_wide_hold_green_streak=B.WIDE_HG_STREAK_FROZEN)
    pre, post = "2026-10-05T12:00:00", "2026-10-10 12:00:00"
    assert B.wide_hg_cap_at(pre) == 2.5 and B.wide_hg_cap_at(post) == 3.0 and B.wide_hg_cap_at(B.FRENZY_ATR30_FROM) == 3.0
    assert B.wide_hg_code(pre, 2.7) == "FRENZY_ATR_HIGH" and B.wide_hg_code(post, 2.7) == "FRENZY_GREEN_BAR"
    assert B.wide_hg_code(pre, 2.5) == "FRENZY_GREEN_BAR" and B.wide_hg_code(post, 3.01) == "FRENZY_ATR_HIGH" and B.wide_hg_code(post, None) == "FRENZY_ATR_HIGH"
    red_pre = frenzy_wide_hold_green_block({"above_streak": 20, "bar_ret_pct": -0.3}, B.wide_hg_code(pre, 2.7), th)
    assert red_pre == "FRENZY_WIDE_ATR_HIGH"                                     # the synthetic pre-raise red ATR-2.7 WIDE row is refused
    green_post = frenzy_wide_hold_green_block({"above_streak": 20, "bar_ret_pct": 0.3}, B.wide_hg_code(post, 2.7), th)
    assert green_post is None                                                    # a post-raise hold-green ATR-2.7 WIDE fill is kept


def test_willy_priced_at_todays_exit():
    """10-12c (DECISION_LOG 282): every kept FRENZY_WILLY fill is priced at TODAY's WILLY exit re-walked on its own path
    (reports/WILLY_EXIT_CF.csv); size at today's frenzy_willy_lev_mult. 10-26a (DECISION_LOG 377): today's exit = V2b (356 → 358) —
    per-fill target T from the spike high, resting maker TP at T, −4, late +0.25 @30 for every trade, 90 cap, no floor."""
    M = _m()
    w = M[(M.stack_keep == True) & (M.entry_strategy.astype(str) == "FRENZY_WILLY") & ~M.era.isin(("B28", "B29"))]     # B28 / B29: their own files (DL 811 / 873)
    cf = pd.read_csv(os.path.join(ROOT, "reports", "WILLY_EXIT_CF.csv"))
    th = _th()
    assert th["resting_tp_willy_enabled"] is True and 0 < float(th["frenzy_willy_late_tp_pct"]) < float(th["frenzy_willy_tp_pct"])
    assert th["frenzy_willy_high_target_enabled"] is True
    assert cf.exit_rule.eq(f"V2b:T=max({float(th['frenzy_willy_tp_pct']):g},min({float(th['frenzy_willy_high_tp_max_pct']):g},"
                           f"net@H*{1 - float(th['frenzy_willy_high_k_pct']) / 100:g}))/-{abs(float(th['frenzy_willy_stop_pct'])):g}"
                           f"/{int(th['frenzy_willy_max_hold_minutes'])}/late{float(th['frenzy_willy_late_tp_minutes']):g}"
                           f"@+{float(th['frenzy_willy_late_tp_pct']):g}/rtp/nofloor").all()
    tpw = float(th["frenzy_willy_tp_pct"])
    tp = cf[cf.cf_why == "TP"]
    assert len(tp) >= 10 and np.allclose(tp.cf_pct, tp.target_pct)               # 296 / 356: the resting TP books exactly the fill's own target
    assert (cf.target_pct.dropna() >= tpw - 1e-9).all() and (cf.target_pct.dropna() <= float(th["frenzy_willy_high_tp_max_pct"]) + 1e-9).all()
    assert (cf.target_pct > tpw + 1e-9).sum() >= 10                              # runner targets exist (the re-price is not a no-op)
    late = cf[cf.cf_why == "LATE_TP"]
    assert len(late) >= 3 and (late.cf_min >= float(th["frenzy_willy_late_tp_minutes"])).all() and (late.cf_pct >= float(th["frenzy_willy_late_tp_pct"]) - 1e-9).all()
    assert (cf.cf_why != "FLOOR").all()                                          # 358: no floor
    # INIT 10-23 (the DL 357 / 358 case): V2-floor booked +1.06, the V2b re-walk books its stamped +7.42 target
    init = cf[(cf.pair == "INITUSDT") & (cf.opened_at == "2026-10-23T16:30:09")].iloc[0]
    assert init.t_src == "stamp" and abs(init.cf_pct - 7.4243) < 1e-6 and init.cf_why == "TP" and abs(init.live_pct - 1.0597) < 1e-3
    # an UNRES row (no path cache yet) keeps its as-traded pct — allowed ONLY for fills opened after the DL 281 deploy (B20+), which already
    # traded today's +1.25 / −4 / 90 live; an older fill must carry a re-walked cf_pct
    m = {(str(a)[:19], p): (c if pd.notna(c) else (lp if str(a)[:19] >= "2026-10-12T04:00" else float("nan")))
         for a, p, c, lp in zip(cf.opened_at, cf.pair, cf.cf_pct, cf.live_pct)}
    assert len(w) >= 14 and all(abs(r.stack_pct - m[(str(r.opened_at)[:19], r.pair)]) < 1e-9 for r in w.itertuples())
    lev = 5                                                                      # the master's FROZEN WILLY size: 5× (DL 425); live 8× since DL 533, not re-priced
    inv_m = 0.5                                                                  # DL 487: half margin at 5× — the master's FROZEN size (live 1.0 since DL 528, not re-priced)
    fz = w[~w.size_note.astype(str).str.contains("AS_TRADED_C5")]                          # (DL 549) post-C5 fills keep their as-traded $ (own notional)
    assert all(abs(r.stack_pnl - round(r.stack_pct / 100 * r.investment / (float(r.cell_multiplier or 1) or 1) * inv_m * lev, 2)) < 0.02 for r in fz.itertuples())
    c5 = w[w.size_note.astype(str).str.contains("AS_TRADED_C5") & (w.era.astype(str) != "B27")]   # (DL 576) the pin = B26 rows; B27 live rows add 3
    assert len(c5) == 4 and all(abs(r.stack_pnl - round(r.stack_pct / 100 * r.notional_value, 2)) < 0.02 for r in c5.itertuples())
