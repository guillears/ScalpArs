"""stack_pct (the P&L % under today's rules) must not move on size-only re-prices — ticket CAP05, sprint de-mux, UNMATCHED 1.5×,
flip cells → 1×, sleeve sizing. Only path CFs (ARM040 / LATE_ARM / FADE_SL) and the FRENZY +TP re-price change it. The old
replay_fidelity_audit ratio (pnl% × stack_pnl / pnl) halved the pct on 79 re-sized master rows. Data-integrity test on the
committed reports/MASTER_POOL_stacked.csv (regenerate it after any builder change)."""
import json, os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _master():
    return pd.read_csv(os.path.join(ROOT, "reports", "MASTER_POOL_stacked.csv"), low_memory=False)


def test_stack_pct_ignores_size_reprices():
    M = _master()
    M = M[~M.era.isin(("B28", "B29"))]     # 📦 DL 811 / 873: both are priced from their own per-fill files — tests/test_b28_master_811.py
    k = M[M.stack_keep == True]
    assert "stack_pct" in M and k.stack_pct.notna().all() and M[M.stack_keep != True].stack_pct.isna().all()
    path = k.stack_block_reason.fillna("").astype(str).str.contains("ARM040|LATE_ARM|FADE_SL|FAN_TP05")
    th = json.load(open(os.path.join(ROOT, "trading_config.json")))
    t_ = th.get("thresholds", th); tp = float(t_.get("frenzy_tp_pct", 0) or 0)
    assert float(t_.get("frenzy_lock_arm_pct", 0) or 0) == 0                     # 10-08a (250): the lock is off — the fixed TP prices FRENZY
    lt = float(t_.get("frenzy_lite_tp_pct", 0) or 0)                       # DECISION_LOG 284: FRENZY_LITE's own TP when > 0
    # 10-16a (DECISION_LOG 301) LITE C: +lt inside the zone (vol mult ≥ 20 ∧ BTC 1h slope > 0), else the C TP (+2)
    zone = ((pd.to_numeric(k.entry_frenzy_vol_mult, errors="coerce") >= float(t_["frenzy_lite_c_vol_mult"]))
            & (pd.to_numeric(k.entry_btc_1h_slope, errors="coerce") > float(t_["frenzy_lite_c_btc_slope_min"])))
    lt_row = np.where(zone, lt, min(float(t_["frenzy_lite_c_tp_pct"]), lt)) if t_.get("frenzy_lite_c_enabled") else lt
    # 10-21b: the LITE family (FRENZY_LITE + FRENZY_LITE_RETRY, DECISION_LOG 316 — the retry runs LITE's exit) prices at the LITE TP
    tps = pd.Series(np.where(k.entry_strategy.astype(str).isin(["FRENZY_LITE", "FRENZY_LITE_RETRY"]) & (lt > 0), lt_row, tp), index=k.index)
    frenzy_tp = k.entry_strategy.astype(str).str.startswith("FRENZY") & (tps > 0) & (pd.to_numeric(k.peak_pnl, errors="coerce") >= tps)
    _wx = ~k.entry_strategy.astype(str).isin(["FRENZY_WILLY", "FRENZY_WILLY_HT"])   # WILLY + HT: their own V2b exit (B25 brought the first HT rows)
    assert frenzy_tp.sum() > 0 and np.allclose(k.stack_pct[frenzy_tp & _wx], tps[frenzy_tp & _wx])       # 10-08a: peak ≥ +3 books +3 (every era)
    willy = k.entry_strategy.astype(str).isin(["FRENZY_WILLY", "FRENZY_WILLY_HT"])   # 10-12c (282): today's WILLY exit re-walked (WILLY_EXIT_CF.csv) — HT too (DL 341; first HT rows: B25)
    frenzy_tp = frenzy_tp & ~willy
    _lcf = pd.read_csv(os.path.join(ROOT, "reports", "LITE_C_REVERT_CF.csv"))   # 10-30a (420): fills that really closed at +2, re-walked at +3 / −3
    _lcf = set(zip(_lcf.opened_at.astype(str).str[:19], _lcf.pair))
    cf_row = pd.Series([(str(a)[:19], p) in _lcf for a, p in zip(k.opened_at, k.pair)], index=k.index)
    _l4 = (k.entry_strategy.astype(str) == "FRENZY_LONG") & (pd.to_numeric(k.entry_frenzy_stop_pct, errors="coerce") >= 3.5)   # (527) −4 era → today's −3
    _fb = k.entry_strategy.astype(str) == "FLATBASE_SHORT"                                                                   # (527) FB_CONFIRM + +5 / −10
    plain = k[~path & ~frenzy_tp & ~willy & ~cf_row & ~_l4 & ~_fb]
    assert np.allclose(plain.stack_pct, plain.pnl_percentage)          # size-only rows keep the live pct
    resized = plain[(plain.stack_pnl - plain.pnl).abs() > 0.05]        # e.g. 2× rows re-priced to 1× / 1.5×
    assert len(resized) > 0 and np.allclose(resized.stack_pct, resized.pnl_percentage)
    exp = k.stack_pnl[path] / k.stack_ticket_scale[path].fillna(1) / k.notional_value[path] * 100
    assert len(exp) > 0 and np.allclose(k.stack_pct[path], exp, atol=1e-3)


def test_audit_reads_stack_pct():
    src = open(os.path.join(ROOT, "scripts", "replay_fidelity_audit.py")).read()
    assert "LC.stack_pct" in src and "LC.stack_pnl / LC.stack_ticket_scale" not in src
