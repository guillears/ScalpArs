#!/usr/bin/env python3
"""NOSPOT_CELL (2026-12-11, research only) — four checks on the no-spot cell "vd ≥ 0.9685 ∧ glA_chg1h ≥ 0" (the best REAL 2D cell of
NOSPOT_SLEEVE2_2026-12-11_real.py, 12 · 75 % · +3.71, then read once on the backtest bt_trades.pkl).
 1 LUCK: the select-on-REAL / validate-on-BACKTEST process under a day-block null on the REAL outcomes (circular day shifts = 14, and 2,000
   day-block permutations): pick the best REAL 2D cell (same 2,616-cell family: median / sign splits, N ≥ 8), read its BACKTEST HOLDOUT avg and
   window-clustered t; p = share of picks validating at least as well (avg ≥ observed ∧ t ≥ observed). + the BACKTEST-only family view (rank of
   the cell among the same vars × splits on HOLDOUT; family-wise circular-shift null on the max plain t, N ≥ 60).
 2 JOINT: scripts/joint_short_sim.py book (EXH + FB + L4 + DIST, WILLY out, no depth cap, one size 0.609 × equity) vs + the cell's trades
   (lowest priority), haircut 0 / 30 / 50 % on the cell's mean; same-window / same-day clustering and per-stop cost × that count.
 3 DEPTH: services.entry_depth.depth_guard_size (impact mode 0.15 %, min_frac 0.25, $ floor 200, thinner of entry / exit side — live config)
   at a $5,000 plan (EXH's recent planned notional) + $10k / $25k. REAL: Route B full-book cost curves at the signal minute. BACKTEST:
   fillable = joint_short_sim.depth_of(q5) (live-stamp fit) and a no-spot re-fit from the REAL Route B reads; slip re-priced at the filled $.
 4 CRASH: cell vs rest inside / outside the BTC bear crash (per episode) and by the 1d EMA50 vs EMA200 sign (regime runs as episodes).
Run: venv/bin/python -I scripts/NOSPOT_CELL_2026-12-11.py → reports/NOSPOT_CELL_2026-12-11_*.csv"""
import importlib.util
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(R, "scripts"))
sys.path.insert(0, R)


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


NL = _mod("NL", "NOSPOT_SLEEVE2_2026-12-11_lib.py")
RE = _mod("RE", "NOSPOT_SLEEVE2_2026-12-11_real.py")
OUTP = os.path.join(R, "reports", "NOSPOT_CELL_2026-12-11")
VD_CUT, G_CUT = 0.9685, 0.0
DAY, WIN, M1 = 86_400_000, 900_000, 60_000
BTMAP = {v: v for v in RE.VARS}
BTMAP.update(rsi="rsi15", rsi_prev=None, rsi_drop=None, fill_drift=None)
pd.set_option("display.width", 250)


def load():
    A = pd.read_pickle(os.path.join(NL.D, "real_cohort.pkl"))
    P = A[A.scout_status == "PRICED"].sort_values("T").reset_index(drop=True)
    Y = pd.read_pickle(os.path.join(NL.D, "bt_trades.pkl"))
    return A, P, Y


def real_family(P):
    """the REAL 2D family exactly as NOSPOT_SLEEVE2_2026-12-11_real.py: per variable one split (natural / sign cut, else the median when a side
    has < 6), every pair × 4 quadrants, N ≥ 8. → list of (label, real mask, [(var, side, cut), (var, side, cut)])."""
    half = {}
    for v in RE.VARS:
        x = P[v].astype(float).values
        ok = np.isfinite(x)
        if ok.sum() < 12:
            continue
        c0 = RE.SIGN_AT.get(v, 0.0) if v not in RE.NOSIGN else np.nanmedian(x[ok])
        if (ok & (x < c0)).sum() < 6 or (ok & (x >= c0)).sum() < 6:
            c0 = np.nanmedian(x[ok])
        half[v] = (ok & (x < c0), ok & (x >= c0), c0)
    fam = []
    for a, b in itertools.combinations(half, 2):
        for ia, ib in itertools.product(range(2), range(2)):
            m = half[a][ia] & half[b][ib]
            if m.sum() < 8:
                continue
            fam.append((f"{a}{'<' if ia == 0 else '≥'}{half[a][2]:.4g} ∧ {b}{'<' if ib == 0 else '≥'}{half[b][2]:.4g}", m,
                        [(a, ia, half[a][2]), (b, ib, half[b][2])]))
    return fam


def bt_mask(Y, spec):
    m = np.ones(len(Y), bool)
    for v, side, cut in spec:
        c = BTMAP.get(v)
        if c is None or c not in Y:
            return None
        x = Y[c].astype(float).values
        m &= np.isfinite(x) & ((x < cut) if side == 0 else (x >= cut))
    return m


def clustered(C, y, win):
    """per-row-mask mean, N and window-clustered t (sandwich SE)."""
    uw, wi = np.unique(win, return_inverse=True)
    W = np.zeros((len(y), len(uw)))
    W[np.arange(len(y)), wi] = 1.0
    n = C.sum(1)
    mu = (C @ y) / np.maximum(n, 1)
    S = (C * y) @ W
    Nw = C @ W
    se = np.sqrt(((S - mu[:, None] * Nw) ** 2).sum(1)) / np.maximum(n, 1)
    return mu, n, np.where(se > 0, mu / se, np.nan)


def check1(P, Y):
    fam = real_family(P)
    y = P.pct.values.astype(float)
    M = np.array([m for _, m, _ in fam], float)
    nn = M.sum(1)
    obs_i = int(np.argmax(M @ y / nn))
    lab = [l for l, _, _ in fam]
    h = Y.blk.values == "HOLDOUT"
    yb, wb = Y.net.values[h], (Y.entry_ms.values[h] // WIN)
    BM = []
    for _, _, sp in fam:
        bm = bt_mask(Y, sp)
        BM.append(bm[h] if bm is not None else np.zeros(h.sum(), bool))
    BM = np.array(BM, float)
    mu, nb, tcl = clustered(BM, yb, wb)
    valid = np.array([bt_mask(Y, sp) is not None for _, _, sp in fam])
    ci = [i for i, l in enumerate(lab) if l.startswith("vd≥0.9685") and "glA_chg1h≥0" in l]
    cell_i = ci[0]
    o = dict(family=len(fam), picked_on_real=lab[obs_i], cell=lab[cell_i], real_N=int(nn[cell_i]), real_avg=float(M[cell_i] @ y / nn[cell_i]),
             bt_holdout_N=int(nb[cell_i]), bt_holdout_avg=float(mu[cell_i]), bt_holdout_t_cl=float(tcl[cell_i]),
             bt_mappable_cells=int(valid.sum()))
    days = (P["T"].values // DAY)
    ud = np.unique(days)
    blocks = [y[days == d] for d in ud]

    def pick(ys):
        return int(np.argmax(M @ ys / nn))
    res = []
    for k in range(1, len(blocks)):
        ys = np.concatenate(blocks[k:] + blocks[:k])
        i = pick(ys)
        res.append(("shift", k, lab[i], mu[i] if valid[i] else np.nan, tcl[i] if valid[i] else np.nan, int(nb[i])))
    rng = np.random.default_rng(1211)
    for b in range(2000):
        ys = np.concatenate([blocks[j] for j in rng.permutation(len(blocks))])
        i = pick(ys)
        res.append(("perm", b, lab[i], mu[i] if valid[i] else np.nan, tcl[i] if valid[i] else np.nan, int(nb[i])))
    Rz = pd.DataFrame(res, columns=["kind", "k", "cell", "bt_avg", "bt_t", "bt_N"])
    Rz.to_csv(OUTP + "_luck_picks.csv", index=False)
    for kd in ("shift", "perm"):
        s = Rz[Rz.kind == kd]
        hit = (s.bt_avg >= o["bt_holdout_avg"]) & (s.bt_t >= o["bt_holdout_t_cl"])
        o[f"p_{kd}"] = float(hit.mean())
        o[f"n_{kd}"] = len(s)
        o[f"{kd}_unvalidatable"] = float(s.bt_avg.isna().mean())
        o[f"{kd}_picks_bt_avg_pos"] = float((s.bt_avg > 0).mean())
        o[f"{kd}_picks_bt_t_ge2"] = float((s.bt_t >= 2).mean())
    # BACKTEST-only family view (HOLDOUT, same vars × splits)
    pt_mu, pt_n = mu, nb
    sd = np.sqrt(np.maximum((BM @ yb ** 2) / np.maximum(pt_n, 1) - pt_mu ** 2, 1e-9))
    tpl = np.where(valid & (pt_n >= 60), pt_mu / (sd / np.sqrt(np.maximum(pt_n, 1))), -np.inf)
    o["bt_family_eligible"] = int(np.isfinite(tpl).sum())
    o["bt_rank_plain_t"] = int((tpl > tpl[cell_i]).sum()) + 1
    o["bt_rank_clustered_t"] = int((np.where(valid & (pt_n >= 60), tcl, -np.inf) > tcl[cell_i]).sum()) + 1
    o["bt_plain_t"] = float(tpl[cell_i])
    o["bt_best_cell"] = lab[int(np.argmax(tpl))]
    nul = []
    for _ in range(500):
        ys = np.roll(yb, rng.integers(len(yb) // 40, len(yb) - len(yb) // 40))
        a_ = (BM @ ys) / np.maximum(pt_n, 1)
        s_ = np.sqrt(np.maximum((BM @ ys ** 2) / np.maximum(pt_n, 1) - a_ ** 2, 1e-9))
        nul.append(np.where(valid & (pt_n >= 60), a_ / (s_ / np.sqrt(np.maximum(pt_n, 1))), -np.inf).max())
    nul = np.array(nul)
    o["bt_family_null95"] = float(np.percentile(nul, 95))
    o["bt_family_p_fw"] = float((nul >= tpl[cell_i]).mean())
    return o


def cell_mask(F, vd="vd", g="glA_chg1h"):
    return (F[vd].astype(float).values >= VD_CUT) & (F[g].astype(float).values >= G_CUT)


def check2(Y):
    import joint_short_sim as J
    import nospot_sleeve_lib as L
    m = cell_mask(Y)
    C = Y[m]
    tk = C.exit_kind.values != 0
    gross = C.net.values + C.slip.values.astype(float) + 0.05 + np.where(tk, C.slip.values.astype(float) + 0.05, 0.02)
    net0 = gross - 0.10 - 0.05 - np.where(tk, 0.10 + 0.05, 0.02)
    T0, _ = J.load()
    T0 = T0[T0.sleeve != "WILLY"].reset_index(drop=True)
    J.PRIO["NSC"] = 5
    hd = np.arange(len(J.DAYS))[J.DAYS >= L.TS("2025-07-01") // L.DAY]
    out = []
    for nm, h in (("base: EXH + FB + L4 + DIST", None), ("+ cell, no haircut", 0.0), ("+ cell, 30 % haircut", 0.3), ("+ cell, 50 % haircut", 0.5)):
        if h is None:
            T = T0.copy()
        else:
            add = pd.DataFrame(dict(sleeve="NSC", pair=C.pair.values, entry_ms=C.entry_ms.values.astype("int64"),
                                    exit_ms=C.exit_ms.values.astype("int64"), net=net0 - h * net0.mean(), nt=1 + tk,
                                    stop=C.exit_kind.values == 1, depth=J.depth_of(C.q5.values.astype(float)), name="NSC"))
            T = pd.concat([T0, add], ignore_index=True)
        T = T[(T.entry_ms >= J.D0ms) & (T.entry_ms < J.D1ms)].copy()
        T["prio"] = T.sleeve.map(J.PRIO)
        T = T.sort_values(["entry_ms", "prio"]).reset_index(drop=True)
        s = J.sim(T, cap=False)
        r = J.row(nm, T, s)
        hs = J.stats(s["r_day"][hd])
        k = s["taken"] & (T.sleeve.values == "NSC")
        out.append(dict(config=nm, dcr=r["dcr"], dcr_1size=r["dcr_1size"], maxdd=r["maxdd"], worst_day=r["worst_day"], worst7=r["worst7"],
                        trades_per_day=r["tpd"], hold_dcr=hs["dcr"], hold_maxdd=hs["maxdd"], cell_taken=int(k.sum()),
                        cell_offered=int((T.sleeve.values == "NSC").sum()), cell_avg_taken=T.net.values[k].mean() if k.any() else np.nan))
    JT = pd.DataFrame(out)
    JT.to_csv(OUTP + "_joint.csv", index=False)
    # clustering
    w = C.entry_ms.values // WIN
    d = C.entry_ms.values // DAY
    sw = pd.Series(w).value_counts()
    sd_ = pd.Series(d).value_counts()
    st = C[C.exit_kind.values == 1]
    stw = pd.Series(st.entry_ms.values // WIN).value_counts()
    std_ = pd.Series(st.exit_ms.values // DAY).value_counts()
    sl = np.minimum(1.5 * C.atrp.values.astype(float), 6.0)
    per_stop = J.X * (sl.mean() + 0.25)           # % of equity: notional 0.609 × equity × (stop + fees / slip ≈ 0.25)
    cl = dict(cell_trades=int(m.sum()), days_with_trade=int(sd_.size), per_day_mean=float(sd_.mean()), per_day_p95=float(sd_.quantile(.95)),
              per_day_max=int(sd_.max()), same_window_share=float((sw[sw > 1].sum()) / m.sum()), per_window_max=int(sw.max()),
              stops_same_window_max=int(stw.max()) if len(stw) else 0, stops_same_day_p95=float(std_.quantile(.95)) if len(std_) else 0,
              stops_same_day_max=int(std_.max()) if len(std_) else 0, avg_stop_pct=float(sl.mean()), one_size_X=float(J.X),
              per_stop_cost_equity_pct=float(per_stop))
    cl["cost_at_stops_same_day_p95"] = cl["stops_same_day_p95"] * per_stop
    cl["cost_at_stops_same_day_max"] = cl["stops_same_day_max"] * per_stop
    cl["cost_at_stops_same_window_max"] = cl["stops_same_window_max"] * per_stop
    return JT, cl


def _curve(row, side):
    """(sizes, cost vs BEST in bps) from the Route B full-book curve (cost vs mid − half spread), else the top-book 2.5k / 10k points."""
    hs = (row.get("fb_spread_bps") if np.isfinite(row.get("fb_spread_bps", np.nan)) else row.get("spread_bps", 0.0)) / 2.0
    hs = 0.0 if not np.isfinite(hs) else hs
    zs = [1000, 3000, 6000, 10000, 25000]
    c = [row.get(f"fb_cost_{side}_{z}", np.nan) for z in zs]
    if np.isfinite(c).sum() >= 3:
        return np.array(zs, float), np.array(c, float) - hs, "full book"
    c = [row.get(f"cost_{side}_2500", np.nan), row.get(f"cost_{side}_10000", np.nan)]
    if np.isfinite(c).sum() >= 1:
        return np.array([2500, 10000], float), np.array(c, float) - hs, "top book"
    return None, None, "none"


def fillable(z, c, cap_bps=15.0):
    ok = np.isfinite(c)
    z, c = z[ok], np.maximum(c[ok], 0.0)
    if not len(z):
        return np.nan
    if c[0] > cap_bps:
        return z[0] * cap_bps / c[0]                 # below the first point: linear-in-$ impact
    for i in range(1, len(z)):
        if c[i] > cap_bps:
            return z[i - 1] + (z[i] - z[i - 1]) * (cap_bps - c[i - 1]) / (c[i] - c[i - 1])
    return z[-1] * cap_bps / max(c[-1], 1e-6)        # beyond the last point: extrapolated (lower-impact book)


def walk_at(z, c, n):
    ok = np.isfinite(c)
    z, c = z[ok], np.maximum(c[ok], 0.0)
    if not len(z) or not np.isfinite(n) or n <= 0:
        return np.nan
    return float(np.interp(n, np.r_[0, z], np.r_[0, c], right=c[-1] * n / z[-1]))


def check3(P, Y):
    from services import entry_depth as ED
    cache_h = {}
    rows = []
    for r in P.itertuples():
        T = int(r.T)
        t = T - M1
        fn = os.path.join(R, "reports", "ROUTE_B_SIGNALS_data", "s3", "features", pd.Timestamp(t, unit="ms").strftime("%Y-%m-%d"),
                          pd.Timestamp(t, unit="ms").strftime("%H") + ".csv.gz")
        if fn not in cache_h:
            cache_h[fn] = pd.read_csv(fn) if os.path.exists(fn) else None
        x = cache_h[fn]
        row = {}
        if x is not None:
            s = x[(x.sym == r.pair) & (x.minute == t)]
            if len(s):
                row = s.iloc[0].to_dict()
        ze, ce, src = _curve(row, "sell") if row else (None, None, "none")
        zx, cx, _ = _curve(row, "buy") if row else (None, None, "none")
        fe = fillable(ze, ce) if ze is not None else np.nan
        fx = fillable(zx, cx) if zx is not None else np.nan
        rows.append(dict(pair=r.pair, T=T, pct=r.pct, exit=r.exit, q5=r.q5, cell=bool((r.vd >= VD_CUT) and (r.glA_chg1h >= G_CUT)), src=src,
                         fill_entry=fe, fill_exit=fx, fill=np.nanmin([fe, fx]) if np.isfinite([fe, fx]).any() else np.nan,
                         ze=ze, ce=ce, zx=zx, cx=cx))
    Rb = pd.DataFrame(rows)
    out = []
    for plan in (5000.0, 10000.0, 25000.0):
        for nm, sub in (("REAL cell (12)", Rb[Rb.cell]), ("REAL all (63)", Rb)):
            acts, fills, adj = [], [], []
            for r in sub.itertuples():
                a, n = ED.depth_guard_size(plan, r.fill if np.isfinite(r.fill) else None, 0.25, 200.0)
                acts.append(a)
                fills.append(n if a != "SKIP" else 0.0)
                if a == "SKIP" or r.ze is None:
                    adj.append(np.nan if a == "SKIP" else r.pct)
                    continue
                we = walk_at(r.ze, r.ce, n) / 100.0
                wx = walk_at(r.zx, r.cx, n) / 100.0 if r.exit == "SL" else 0.0
                adj.append(r.pct + 0.10 - we + ((0.10 - wx) if r.exit == "SL" else 0.0))
            acts, fills, adj = np.array(acts), np.array(fills), np.array(adj, float)
            k = acts != "SKIP"
            out.append(dict(block=nm, plan_usd=plan, N=len(sub), full_pct=(acts == "FULL").mean() * 100, shrink_pct=(acts == "SHRINK").mean() * 100,
                            skip_pct=(acts == "SKIP").mean() * 100, filled_share_pct=fills.sum() / (plan * len(sub)) * 100,
                            avg_pct_before=sub.pct.mean(), avg_pct_depth=np.nanmean(adj[k]) if k.any() else np.nan,
                            avg_usd_depth=np.nansum(adj[k] * fills[k] / 100) / max(k.sum(), 1),
                            total_usd_depth=np.nansum(adj[k] * fills[k] / 100), total_usd_plan_before=(sub.pct * plan / 100).sum(),
                            median_fillable=np.nanmedian(sub.fill)))
    # BACKTEST proxies
    import joint_short_sim as J
    import nospot_sleeve_lib as L
    ok = np.isfinite(Rb.fill) & np.isfinite(Rb.q5) & (Rb.fill > 0)
    b, a = np.polyfit(np.log(Rb.q5[ok].astype(float)), np.log(Rb.fill[ok].astype(float)), 1)
    refit = dict(n=int(ok.sum()), beta=float(b), c=float(np.exp(a)), corr=float(np.corrcoef(np.log(Rb.q5[ok].astype(float)), np.log(Rb.fill[ok].astype(float)))[0, 1]),
                 live_fit_median_on_real=float(np.median(J.depth_of(Rb.q5[ok].astype(float)))), real_median=float(np.median(Rb.fill[ok])))
    m = cell_mask(Y)
    C = Y[m]
    q5 = C.q5.values.astype(float)
    tk = C.exit_kind.values != 0
    for proxy, fl in (("live-stamp fit depth_of(q5)", J.depth_of(q5)), ("no-spot Route B re-fit", np.exp(a) * q5 ** b)):
        for plan in (5000.0, 10000.0, 25000.0):
            acts = np.array([ED.depth_guard_size(plan, f, 0.25, 200.0)[0] for f in fl])
            n = np.where(acts == "SKIP", 0.0, np.minimum(fl, plan))
            snew = np.maximum(0.10, L.SM["a"] + L.SM["b"] * np.sqrt(np.maximum(n, 1) / np.maximum(q5, 1.0)))
            sold = C.slip.values.astype(float)
            adj = C.net.values + (sold - snew) * (1 + tk)
            for blk in ("ALL", "HOLDOUT"):
                kb = (acts != "SKIP") & ((C.blk.values == "HOLDOUT") if blk == "HOLDOUT" else True)
                bb = (C.blk.values == "HOLDOUT") if blk == "HOLDOUT" else np.ones(len(C), bool)
                out.append(dict(block=f"BT cell {blk} · {proxy}", plan_usd=plan, N=int(bb.sum()), full_pct=(acts[bb] == "FULL").mean() * 100,
                                shrink_pct=(acts[bb] == "SHRINK").mean() * 100, skip_pct=(acts[bb] == "SKIP").mean() * 100,
                                filled_share_pct=n[bb].sum() / (plan * bb.sum()) * 100, avg_pct_before=C.net.values[bb].mean(),
                                avg_pct_depth=adj[kb].mean(), avg_usd_depth=(adj[kb] * n[kb] / 100).mean(), total_usd_depth=(adj[kb] * n[kb] / 100).sum(),
                                total_usd_plan_before=(C.net.values[bb] * plan / 100).sum(), median_fillable=float(np.median(fl[bb]))))
    D = pd.DataFrame(out)
    D.to_csv(OUTP + "_depth.csv", index=False)
    Rb.drop(columns=["ze", "ce", "zx", "cx"]).to_csv(os.path.join(NL.D, "cell_depth_real_rows.csv"), index=False)
    return D, refit, Rb


def episodes(days_flag):
    """{day: episode id} for runs of flagged days merged over gaps ≤ 3 days."""
    ds = sorted(days_flag)
    ep, last, e = {}, None, -1
    for d in ds:
        if last is None or d - last > 4:
            e += 1
        ep[d] = e
        last = d
    return ep


def check4(Y, P):
    m = cell_mask(Y)
    y = Y.net.values
    day = Y.entry_ms.values // DAY
    st = NL.btc_state_by_day()
    rows = []
    bear = Y.btc_ema_gap.values < 0
    regs = {"crash": Y.crash.values, "not crash": ~Y.crash.values, "daily bear (EMA50<EMA200)": bear, "daily bull (EMA50≥EMA200)": ~bear}
    bear_days = {d for d, v in st.items() if np.isfinite(v[0]) and v[0] < 0}
    bull_days = {d for d, v in st.items() if np.isfinite(v[0]) and v[0] >= 0}
    epmap = {"crash": dict(zip(day[Y.crash.values], Y.crash_ep.values[Y.crash.values])), "daily bear (EMA50<EMA200)": episodes(bear_days),
             "daily bull (EMA50≥EMA200)": episodes(bull_days)}
    for rn, rm in regs.items():
        for cn, cm in (("cell", m), ("rest", ~m)):
            for blk in ("ALL", "DESIGN", "HOLDOUT"):
                k = rm & cm & ((Y.blk.values == blk) if blk != "ALL" else True)
                if not k.any():
                    rows.append(dict(regime=rn, cohort=cn, blk=blk, N=0))
                    continue
                s = NL.stats(y[k], Y.pair.values[k], Y.entry_ms.values[k], Y.half.values[k])
                d = dict(regime=rn, cohort=cn, blk=blk, N=s["N"], WR=s["WR"], avg=s["avg"], ci_lo=s["ci_lo"], ci_hi=s["ci_hi"], days=s["days"],
                         kelly_floor=s["kelly_floor"], halves_pos=s["halves_pos"], halves_n=s["halves_n"], top_pair_share=s["top_pair_share"])
                if rn in epmap:
                    em = epmap[rn]
                    e = np.array([em.get(int(x), -1) for x in day[k]])
                    g = pd.Series(y[k]).groupby(e).mean()
                    d.update(episodes=int(len(g)), episodes_pos=int((g > 0).sum()), episode_mean_of_means=float(g.mean()))
                rows.append(d)
    T = pd.DataFrame(rows)
    T.to_csv(OUTP + "_crash.csv", index=False)
    # per crash episode (cell vs rest)
    ce = []
    for e in sorted(set(Y.crash_ep.values[Y.crash.values])):
        k = Y.crash.values & (Y.crash_ep.values == e)
        dd = day[k]
        ce.append(dict(episode=int(e), first=str(pd.Timestamp(int(dd.min()) * DAY, unit="ms").date()),
                       last=str(pd.Timestamp(int(dd.max()) * DAY, unit="ms").date()), cell_N=int((k & m).sum()),
                       cell_avg=y[k & m].mean() if (k & m).any() else np.nan, cell_WR=(y[k & m] > 0).mean() * 100 if (k & m).any() else np.nan,
                       rest_N=int((k & ~m).sum()), rest_avg=y[k & ~m].mean() if (k & ~m).any() else np.nan))
    CE = pd.DataFrame(ce)
    CE.to_csv(OUTP + "_crash_episodes.csv", index=False)
    rm = cell_mask(P)
    real = dict(cell_N=int(rm.sum()), cell_avg=float(P.pct[rm].mean()), cell_WR=float((P.pct[rm] > 0).mean() * 100),
                rest_N=int((~rm).sum()), rest_avg=float(P.pct[~rm].mean()), crash_share=float(P.crash.mean() * 100),
                ema_gap_range=[float(P.btc_ema_gap.min()), float(P.btc_ema_gap.max())], cell_days=int(P["T"][rm].floordiv(DAY).nunique()),
                cell_coins=int(P.pair[rm].nunique()))
    return T, CE, real


def main():
    A, P, Y = load()
    o1 = check1(P, Y)
    print("CHECK 1", json.dumps(o1, indent=1, default=float), flush=True)
    JT, cl = check2(Y)
    print("CHECK 2\n", JT.round(3).to_string(), "\n", json.dumps(cl, indent=1, default=float), flush=True)
    D, refit, Rb = check3(P, Y)
    print("CHECK 3\n", D.round(3).to_string(), "\n refit", refit, "\n real cell sources", Rb[Rb.cell].src.value_counts().to_dict(), flush=True)
    T4, CE, real = check4(Y, P)
    print("CHECK 4\n", T4.round(3).to_string(), "\n", CE.round(3).to_string(), "\n real", real, flush=True)
    with open(os.path.join(NL.D, "cell_summary.json"), "w") as f:
        json.dump(dict(check1=o1, clustering=cl, refit=refit, real=real), f, indent=1, default=float)


if __name__ == "__main__":
    main()
