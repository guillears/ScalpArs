#!/usr/bin/env python3
"""B29_DIST_3D_2026-12-11 — DISTRIBUTION_SHORT: 8 pre-registered theory 2D/3D hypotheses + an EXHAUSTIVE 3D screen with a day-block null
(research only, no bot change). Pre-registration: reports/B29_DIST_3D_2026-12-11_PREREG.md (written before any outcome below).

Backtest = reports/DIST_WL_2026-11-18_trades.csv.gz ∩ reports/B29_DIST_WL_2026-12-11_data/backtest_kept_ids.csv (1,493 kept fills on
today's stack: RSI1h ≥ 74.07 minus the DL 651 crash-funding blocks), outcome net_LIVE (Exit B at today's costs), one size X = 0.609.
DESIGN < 2025-07-01 ≤ HOLDOUT; every cut from DESIGN quantiles (or a frozen earlier cut); nothing fitted on HOLDOUT.
Real check = the 17 B29 kept fills (reports/B29_DIST_WL_2026-12-11_data/kept_fills_summary.csv) with their entry_* stamps; variables the
bot does not stamp are rebuilt from public Binance klines / futures-data endpoints (≤ ~100 light requests, used-weight header read,
stop on 418 / 429).
Usage: venv/bin/python -I scripts/B29_DIST_3D_2026-12-11.py [--no-net] [--shifts 200]
Outputs: reports/B29_DIST_3D_2026-12-11_data/*.csv + console (the .md report quotes these numbers).
"""
import itertools
import warnings
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
BT = os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz")
KEPT = os.path.join(R, "reports", "B29_DIST_WL_2026-12-11_data", "backtest_kept_ids.csv")
REAL = os.path.join(R, "reports", "B29_DIST_WL_2026-12-11_data", "kept_fills_summary.csv")
EXPORT = os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-11_13-20-11.csv")
BTC1D = os.path.join(R, "reports", "OOS_REAL_FADE_2026-11-17_data", "BTCUSDT_1d.csv")
OUT = os.path.join(R, "reports", "B29_DIST_3D_2026-12-11_data")
X = 0.5 * 0.24375 * 5
BE_WR_BT, BE_WR_REAL = 35.6, 35.4
HOL = int(pd.Timestamp("2025-07-01").value // 10**6)
DAY = 86_400_000
NSHIFT = int(sys.argv[sys.argv.index("--shifts") + 1]) if "--shifts" in sys.argv else 200
NONET = "--no-net" in sys.argv
rng = np.random.default_rng(20261211)
P = print
warnings.simplefilter("ignore")

# ───────────── pre-registered hypotheses (PREREG §2; cuts frozen) ─────────────
HYP = {
    "H1 squeeze fuel": ("worse", lambda d: (d.fund_last < 0) & (d.oi_chg1h > 32.87) & (d.rsi1h > 81.86),
                        ["fund_last", "oi_chg1h", "rsi1h"]),
    "H2 re-accumulation": ("worse", lambda d: (d.gap1h > 4.29) & (d.vmult15 <= 7.02) & (d.bar_ret_pct > -3.0),
                           ["gap1h", "vmult15", "bar_ret_pct"]),
    "H3 market lift": ("worse", lambda d: (d.btc_ret1h > 0) & (d.btc_ret4h > 0) & (d.breadth > 0.687),
                       ["btc_ret1h", "btc_ret4h", "breadth"]),
    "H4 thin coin": ("worse", lambda d: (d.vol24 <= 41.8e6) & (d.atr15_pct > 2.841) & (d.bar_ret_pct > -3.0),
                     ["vol24", "atr15_pct", "bar_ret_pct"]),
    "H5 downside used up": ("worse", lambda d: (d.dd_peak_pct <= -6.80) & (d.dist_base_pct <= 17.75),
                            ["dd_peak_pct", "dist_base_pct"]),
    "H6 still in the pump": ("worse", lambda d: (d.hrs_since_spike <= 0.401) & (d.ret1h_pct > 10.39) & (d.rsi1h > 81.86),
                             ["hrs_since_spike", "ret1h_pct", "rsi1h"]),
    "H7 young coin, shorts crowded": ("worse", lambda d: (d.list_age_d <= 177.9) & (d.top_acct_ls <= 1.237) & (d.fund_last < 0),
                                      ["list_age_d", "top_acct_ls", "fund_last"]),
    "H8 genuine distribution": ("better", lambda d: (d.bar_ret_pct <= -7.1) & (d.close_pos15 <= 0.136) & (d.top_pos_chg4h < 0),
                                ["bar_ret_pct", "close_pos15", "top_pos_chg4h"]),
}

# ───────────── exhaustive-screen variables (entry-time only) ─────────────
EXCL_PREFIX = ("g_", "T3", "T5", "T10", "LIVE_", "net", "in_")
EXCL = {"pair", "entry_ms", "is15", "ep_on_ms", "spike_ms", "p_fav", "p_adv", "reach", "best_close", "rec", "label", "group",
        "entry_label", "usd_per_10k", "keep_strength", "block_name", "entry_utc", "block", "half", "day", "ep", "EXH", "orig_idx",
        "era", "mcap_le50", "spot_tried", "lvol24", "breadth_n", "fund_hourly", "vshare_rel", "hrs_since_peak", "vd", "vd24",
        "n_prior_vsw_red", "rk_best", "rk_drop", "n_newer_above", "crash_blk"}
MKT = ("btc_", "breadth", "frz_", "n_flagged", "dd30", "weekday", "hour")


def load_bt():
    t = pd.read_csv(BT, low_memory=False)
    k = pd.read_csv(KEPT)
    d = t.merge(k[["pair", "entry_ms", "era"]], on=["pair", "entry_ms"], how="inner").copy()
    assert len(d) == len(k) == 1493, len(d)
    d["net"] = d.net_LIVE.astype(float)
    b = pd.read_csv(BTC1D).sort_values("open_time")
    dd = (b.c / b.h.rolling(30).max() - 1) * 100            # close vs max high of the 30 closed days ending with it
    kd = np.searchsorted(b.open_time.values + DAY, d.entry_ms.values, side="right") - 1   # last CLOSED day
    d["dd30"] = np.where(kd >= 0, dd.values[np.maximum(kd, 0)], np.nan)
    ts = pd.to_datetime(d.entry_ms, unit="ms")
    d["weekday"] = ts.dt.weekday.astype(float); d["hour"] = ts.dt.hour.astype(float)
    d["dkey"] = d.entry_ms // DAY
    return d.sort_values("entry_ms").reset_index(drop=True)


def line(v):
    v = np.asarray(v, float)
    if not len(v):
        return "0"
    return f"{len(v)} · WR {(v > 0).mean() * 100:.0f} % · avg {v.mean():+.2f} · Σ {v.sum():+.0f}"


def boot_day(v, days, B=4000):
    v = np.asarray(v, float); days = np.asarray(days)
    if len(v) < 2:
        return np.nan, np.nan, np.nan
    u, inv = np.unique(days, return_inverse=True)
    s = np.bincount(inv, v, len(u)); c = np.bincount(inv, None, len(u))
    pick = rng.integers(0, len(u), (B, len(u)))
    m = s[pick].sum(1) / c[pick].sum(1)
    return np.quantile(m, .025), np.quantile(m, .975), (m < 0).mean()


def boot_delta(vc, dc, vr, dr, B=4000):
    """day-block bootstrap of mean(cell) − mean(rest): whole days resampled jointly."""
    days = np.unique(np.r_[dc, dr]); ix = {d: i for i, d in enumerate(days)}
    ic = np.array([ix[d] for d in dc]); ir = np.array([ix[d] for d in dr]); n = len(days)
    sc = np.bincount(ic, vc, n); cc = np.bincount(ic, None, n); sr = np.bincount(ir, vr, n); cr = np.bincount(ir, None, n)
    pick = rng.integers(0, n, (B, n))
    a = sc[pick].sum(1) / np.maximum(cc[pick].sum(1), 1); b = sr[pick].sum(1) / np.maximum(cr[pick].sum(1), 1)
    ok = cc[pick].sum(1) > 0
    dlt = (a - b)[ok]
    return np.quantile(dlt, .025), np.quantile(dlt, .975)


def dcr(net, day_ms, d0, d1):
    """daily compound at one size X over EVERY calendar day d0 … d1 (inclusive, UTC day keys)."""
    days = np.arange(d0, d1 + 1)
    r = pd.Series(np.asarray(net, float) * X / 100).groupby(np.asarray(day_ms)).sum().reindex(days).fillna(0).values
    eq = np.cumprod(1 + r)
    dd = (eq / np.maximum.accumulate(eq) - 1).min() * 100
    return (eq[-1] ** (1 / len(days)) - 1) * 100, dd


def loss_conc(v, keys):
    v = pd.Series(np.asarray(v, float)); s = v.groupby(np.asarray(keys)).sum()
    tot = v.sum()
    if tot >= 0:
        return np.nan
    return (-s[s < 0]).max() / -tot * 100 if (s < 0).any() else 0.0


def bar(v, days, pairs, be):
    """locked EXPECTANCY bar on a blocked cohort → (pass, text)."""
    v = np.asarray(v, float)
    if len(v) < 2:
        return False, "N < 2"
    lo, hi, p = boot_day(v, days)
    wr = (v > 0).mean() * 100; nd = len(np.unique(days))
    cd, cp = loss_conc(v, days), loss_conc(v, pairs)
    ok = [wr < be, hi < 0, nd >= 8 and (np.isnan(cd) or cd < 50) and (np.isnan(cp) or cp < 50), len(v) >= 15]
    txt = (f"WR {wr:.0f}% {'✓' if ok[0] else '✗'} · 95% CI [{lo:+.2f}, {hi:+.2f}] {'✓' if ok[1] else '✗'} · "
           f"{nd} days, top day {'n/a (Σ ≥ 0)' if np.isnan(cd) else f'{cd:.0f}%'} / pair {'n/a' if np.isnan(cp) else f'{cp:.0f}%'} {'✓' if ok[2] else '✗'} · "
           f"N {len(v)} {'✓' if ok[3] else '✗'}")
    return all(ok), txt


def welch(m1, v1, n1, m0, v0, n0):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (m1 - m0) / np.sqrt(v1 / n1 + v0 / n0)


def tstat_cells(cnt, s, q, cntS, sS, qS):
    """cell vs scored rest: arrays of counts / sums / sums of squares → Welch t."""
    n0 = cntS - cnt; s0 = sS - s; q0 = qS - q
    with np.errstate(divide="ignore", invalid="ignore"):
        m1 = s / cnt; v1 = q / cnt - m1 ** 2; v1 = v1 * cnt / np.maximum(cnt - 1, 1)
        m0 = s0 / n0; v0 = q0 / n0 - m0 ** 2; v0 = v0 * n0 / np.maximum(n0 - 1, 1)
        return welch(m1, v1, cnt, m0, v0, n0), m1


# ───────────── part A: the 8 theory hypotheses ─────────────
def era_days(d):
    return {"DESIGN": (int(d.dkey[d.era == "DESIGN"].min()), HOL // DAY - 1),
            "HOLDOUT": (HOL // DAY, int(d.dkey.max()))}


def shifted(d, y=None):
    """day-block circular shift of the outcome within each era (time-sorted), offset ≥ 10 % of the era."""
    y = d.net.values.copy() if y is None else y.copy()
    for e in ("DESIGN", "HOLDOUT"):
        ix = np.where(d.era.values == e)[0]
        n = len(ix); off = int(rng.integers(n // 10, n - n // 10))
        y[ix] = np.roll(y[ix], off)
    return y


def hyp_t(d, y, cell, scored, era):
    m = (d.era.values == era) & scored
    a = y[m & cell]; b = y[m & ~cell]
    if len(a) < 3 or len(b) < 3:
        return np.nan
    return welch(a.mean(), a.var(ddof=1), len(a), b.mean(), b.var(ddof=1), len(b))


def part_a(d, rows_real):
    P("\n## A · Pre-registered theory hypotheses (cell vs scored rest; DESIGN / HOLDOUT / ALL / half-years)")
    ed = era_days(d); out = []
    cells = {}
    for name, (direc, f, vars_) in HYP.items():
        scored = d[vars_].notna().all(1).values
        cell = f(d).fillna(False).values & scored
        cells[name] = (cell, scored, direc)
    # family null (one-sided, predicted direction), day-block circular shifts
    nullmax = {"DESIGN": [], "HOLDOUT": []}
    for _ in range(2000):
        y = shifted(d)
        for e in nullmax:
            ts = []
            for name, (cell, scored, direc) in cells.items():
                t = hyp_t(d, y, cell, scored, e)
                ts.append(-t if direc == "worse" else t)
            nullmax[e].append(np.nanmax(ts))
    thr = {e: np.quantile(v, .95) for e, v in nullmax.items()}
    P(f"  family 95 % one-sided threshold (8 hypotheses, 2,000 day-block shifts): DESIGN t {thr['DESIGN']:.2f} · HOLDOUT t {thr['HOLDOUT']:.2f}")
    for name, (cell, scored, direc) in cells.items():
        P(f"\n  {name}  (predicted {direc}; scored {scored.mean() * 100:.0f} %)")
        rec = dict(hyp=name, pred=direc, scored_pct=round(scored.mean() * 100, 1))
        for e in ("DESIGN", "HOLDOUT", "ALL"):
            m = scored if e == "ALL" else scored & (d.era.values == e)
            c = d[m & cell]; r = d[m & ~cell]
            t = hyp_t(d, d.net.values, cell, scored, e) if e != "ALL" else welch(
                c.net.mean(), c.net.var(ddof=1), len(c), r.net.mean(), r.net.var(ddof=1), len(r)) if len(c) > 2 else np.nan
            lo, hi = boot_delta(c.net.values, c.dkey.values, r.net.values, r.dkey.values) if len(c) > 2 else (np.nan, np.nan)
            clo, chi, _ = boot_day(c.net.values, c.dkey.values) if len(c) > 2 else (np.nan, np.nan, np.nan)
            P(f"    {e:8s} cell {line(c.net)} ({c.dkey.nunique()} d) | rest {line(r.net)} | Δ {c.net.mean() - r.net.mean():+.2f} "
              f"day-CI [{lo:+.2f}, {hi:+.2f}] · t {t:+.2f} · cell mean CI [{clo:+.2f}, {chi:+.2f}]")
            rec.update({f"{e}_n": len(c), f"{e}_wr": round((c.net > 0).mean() * 100, 1) if len(c) else np.nan,
                        f"{e}_avg": round(c.net.mean(), 3) if len(c) else np.nan, f"{e}_sum": round(c.net.sum(), 1),
                        f"{e}_rest_avg": round(r.net.mean(), 3), f"{e}_d": round(c.net.mean() - r.net.mean(), 3) if len(c) else np.nan,
                        f"{e}_dCI": f"[{lo:+.2f}, {hi:+.2f}]", f"{e}_t": round(t, 2) if t == t else np.nan, f"{e}_days": c.dkey.nunique()})
            if e != "ALL":
                d0, d1 = ed[e]
                mm = d.era.values == e
                b0, dd0 = dcr(d.net[mm], d.dkey[mm], d0, d1)
                b1, dd1 = dcr(d.net[mm & ~cell], d.dkey[mm & ~cell], d0, d1)
                rec[f"{e}_dcr"] = f"{b0:+.3f} → {b1:+.3f} (maxDD {dd0:.0f} → {dd1:.0f})"
                P(f"             DCR blocked {b0:+.3f} → {b1:+.3f} %/day · max DD {dd0:.1f} → {dd1:.1f} %")
        hy = d[cell].groupby("half").net.agg(["size", "mean"]); hr = d[scored & ~cell].groupby("half").net.mean()
        hs = " · ".join(f"{h} {int(hy.loc[h, 'size'])}·{hy.loc[h, 'mean']:+.2f}(rest {hr.get(h, np.nan):+.2f})" for h in hy.index)
        P(f"    half-years: {hs}")
        sgn = [(np.sign(hy.loc[h, "mean"] - hr.get(h, np.nan))) for h in hy.index if hy.loc[h, "size"] >= 5]
        rec["halves_pred_dir"] = f"{sum(1 for s in sgn if s == (-1 if direc == 'worse' else 1))}/{len(sgn)} (n≥5)"
        hb = scored & cell & (d.era.values == "HOLDOUT")
        okH, txtH = bar(d.net[hb], d.dkey[hb], d.pair[hb], BE_WR_BT)
        okA, txtA = bar(d.net[scored & cell], d.dkey[scored & cell], d.pair[scored & cell], BE_WR_BT)
        rec["bar_HOLDOUT"] = ("PASS " if okH else "fail ") + txtH; rec["bar_ALL"] = ("PASS " if okA else "fail ") + txtA
        P(f"    expectancy bar HOLDOUT: {'PASS' if okH else 'fail'} — {txtH}")
        P(f"    expectancy bar ALL    : {'PASS' if okA else 'fail'} — {txtA}")
        rec["fam_thr_D"], rec["fam_thr_H"] = round(thr["DESIGN"], 2), round(thr["HOLDOUT"], 2)
        # real fills
        if rows_real is not None:
            rr = rows_real; f, vars_ = HYP[name][1], HYP[name][2]
            sc = rr[vars_].notna().all(1)
            ce = f(rr).fillna(False) & sc
            rec["real_scored"] = int(sc.sum()); rec["real_in"] = f"{line(rr.net[ce])}"; rec["real_out"] = f"{line(rr.net[sc & ~ce])}"
            P(f"    real 17: scored {int(sc.sum())} · in cell {line(rr.net[ce])} · rest {line(rr.net[sc & ~ce])}")
        out.append(rec)
    pd.DataFrame(out).to_csv(os.path.join(OUT, "hypotheses.csv"), index=False)
    return cells


# ───────────── part B: exhaustive 3D (median octants) with a day-block null ─────────────
def screen_vars(d):
    V = []
    for c in d.columns:
        if c in EXCL or c.startswith(EXCL_PREFIX) or c in ("net", "dkey"):
            continue
        s = pd.to_numeric(d[c], errors="coerce") if d[c].dtype != bool else d[c].astype(float)
        if s.notna().mean() < 0.6 or s.nunique() < 2:
            continue
        V.append(c)
    return V


def binarize(d, V):
    """DESIGN-median split (hi = > median); a binary column splits at its two values; a split leaving < 10 % on a side
    (on DESIGN) is replaced by sign (> 0) if that balances, else dropped."""
    D = d[d.era == "DESIGN"]
    cols, keep, cuts = [], [], {}
    for c in V:
        s = pd.to_numeric(d[c], errors="coerce").astype(float); sd = s[D.index]
        u = np.unique(sd.dropna())
        cut = float(u[0]) if len(u) == 2 else float(sd.median())
        hi = (s > cut)
        share = hi[sd.dropna().index].mean()
        if not (0.1 <= share <= 0.9):
            cut = 0.0; hi = s > 0; share = hi[sd.dropna().index].mean()
            if not (0.1 <= share <= 0.9):
                continue
        sc = s.notna().values
        cols.append(np.c_[(sc & ~hi.values), (sc & hi.values)])
        keep.append(c); cuts[c] = cut
    M = np.concatenate(cols, 1).astype(np.float64)
    S = np.stack([M[:, 2 * i] + M[:, 2 * i + 1] for i in range(len(keep))], 1)
    return keep, cuts, M, S


def tensors(M, S, y, rows):
    """per era: for every (i, j, k) indicator column triple → count / Σy / Σy² (cell) and the same on the scored triple."""
    Mr = M[rows]; Sr = S[rows]; yr = y[rows]
    n2 = M.shape[1]; nv = S.shape[1]
    C = np.empty((n2, n2, n2)); Sy = np.empty_like(C); Qy = np.empty_like(C)
    for i in range(n2):
        A = Mr * Mr[:, i:i + 1]
        C[i] = A.T @ Mr; Sy[i] = (A * yr[:, None]).T @ Mr; Qy[i] = (A * (yr ** 2)[:, None]).T @ Mr
    CS = np.empty((nv, nv, nv)); SS = np.empty_like(CS); QS = np.empty_like(CS)
    for i in range(nv):
        A = Sr * Sr[:, i:i + 1]
        CS[i] = A.T @ Sr; SS[i] = (A * yr[:, None]).T @ Sr; QS[i] = (A * (yr ** 2)[:, None]).T @ Sr
    return C, Sy, Qy, CS, SS, QS


def tensors_y(M, S, y, rows, C, CS):
    """shift-null fast path: counts do not change under an outcome shift."""
    Mr = M[rows]; Sr = S[rows]; yr = y[rows]; y2 = yr ** 2
    n2 = M.shape[1]; nv = S.shape[1]
    Sy = np.empty((n2, n2, n2)); Qy = np.empty_like(Sy); SS = np.empty((nv, nv, nv)); QS = np.empty_like(SS)
    My = Mr * yr[:, None]; Mq = Mr * y2[:, None]; Sy_ = Sr * yr[:, None]; Sq_ = Sr * y2[:, None]
    for i in range(n2):
        w = Mr[:, i:i + 1]
        Sy[i] = (My * w).T @ Mr; Qy[i] = (Mq * w).T @ Mr
    for i in range(nv):
        w = Sr[:, i:i + 1]
        SS[i] = (Sy_ * w).T @ Sr; QS[i] = (Sq_ * w).T @ Sr
    return C, Sy, Qy, CS, SS, QS


def triple_index(nv):
    tri = np.array(list(itertools.combinations(range(nv), 3)))
    oct_ = np.array(list(itertools.product((0, 1), repeat=3)))
    a = (2 * tri[:, None, :] + oct_[None, :, :]).reshape(-1, 3)   # indicator columns
    v = np.repeat(tri, 8, axis=0)                                 # variable indices
    return a, v


def cell_t(T, a, v):
    C, Sy, Qy, CS, SS, QS = T
    i, j, k = a[:, 0], a[:, 1], a[:, 2]; p, q, r = v[:, 0], v[:, 1], v[:, 2]
    return tstat_cells(C[i, j, k], Sy[i, j, k], Qy[i, j, k], CS[p, q, r], SS[p, q, r], QS[p, q, r]) + (C[i, j, k],)


def sib_t(T, a):
    """interaction: the cell vs each of its 3 siblings (one variable flipped, same scored triple) → 3 Welch t (cell − sibling)."""
    C, Sy, Qy = T[0], T[1], T[2]
    i, j, k = a[:, 0], a[:, 1], a[:, 2]
    n1, s1, q1 = C[i, j, k], Sy[i, j, k], Qy[i, j, k]
    out = []
    for fl in ((i ^ 1, j, k), (i, j ^ 1, k), (i, j, k ^ 1)):
        n0, s0, q0 = C[fl], Sy[fl], Qy[fl]
        with np.errstate(divide="ignore", invalid="ignore"):
            m1 = s1 / n1; v1 = (q1 / n1 - m1 ** 2) * n1 / np.maximum(n1 - 1, 1)
            m0 = s0 / n0; v0 = (q0 / n0 - m0 ** 2) * n0 / np.maximum(n0 - 1, 1)
            t = welch(m1, v1, n1, m0, v0, n0)
        out.append(np.where(n0 >= 10, t, np.nan))
    return np.stack(out, 1)


def interact(L, W, sD, sH, t1=1.5):
    """survivor whose 3 sibling contrasts all point the cell's way with |t| ≥ t1 in BOTH eras (each variable needed)."""
    sg = np.where(L, -1, np.where(W, 1, 0))[:, None]
    okD = np.nan_to_num(sD * sg, nan=-9) >= t1; okH = np.nan_to_num(sH * sg, nan=-9) >= t1
    return (L | W) & okD.all(1) & okH.all(1)


def confirm(tD, nD, tH, nH, tsel=3.0, tconf=2.0):
    """DESIGN-only selection (|t_D| ≥ 3, n_D ≥ 15, n_H ≥ 30) → share confirmed on HOLDOUT (same sign, |t_H| ≥ 2)."""
    sel = (nD >= 15) & (nH >= 30) & np.isfinite(tD) & np.isfinite(tH) & (np.abs(tD) >= tsel)
    conf = sel & (np.sign(tH) == np.sign(tD)) & (np.abs(tH) >= tconf)
    return int(sel.sum()), int(conf.sum())


def pair_t(T, b, w):
    C, Sy, Qy, CS, SS, QS = T
    i, j = b[:, 0], b[:, 1]; p, q = w[:, 0], w[:, 1]
    # 2D = diagonal of the 3D tensor (i == k)
    return tstat_cells(C[i, j, i], Sy[i, j, i], Qy[i, j, i], CS[p, q, p], SS[p, q, p], QS[p, q, p]) + (C[i, j, i],)


def survivors(tD, nD, tH, nH, mH, nmin=(15, 30), t0=2.0):
    ok = (nD >= nmin[0]) & (nH >= nmin[1]) & np.isfinite(tD) & np.isfinite(tH)
    los = ok & (tD <= -t0) & (tH <= -t0)
    win = ok & (tD >= t0) & (tH >= t0)
    return los, win, los & (mH < 0)


def part_b(d, cells_real):
    P("\n## B · Exhaustive screen — every triple of variables × 8 median octants (and every pair × 4 quadrants), DESIGN vs HOLDOUT")
    V = screen_vars(d)
    keep, cuts, M, S = binarize(d, V)
    nv = len(keep)
    P(f"  variables: {nv} (DESIGN-median cuts) → triples {nv * (nv - 1) * (nv - 2) // 6:,} × 8 = {nv * (nv - 1) * (nv - 2) // 6 * 8:,} 3D cells "
      f"per era · pairs {nv * (nv - 1) // 2:,} × 4 = {nv * (nv - 1) // 2 * 4:,} 2D cells")
    pd.DataFrame({"var": keep, "design_cut": [cuts[c] for c in keep],
                  "market_wide": [c.startswith(MKT) for c in keep]}).to_csv(os.path.join(OUT, "screen_vars.csv"), index=False)
    a, v = triple_index(nv)
    pr = np.array(list(itertools.combinations(range(nv), 2))); qd = np.array(list(itertools.product((0, 1), repeat=2)))
    b = (2 * pr[:, None, :] + qd[None, :, :]).reshape(-1, 2); w = np.repeat(pr, 4, axis=0)
    rD = np.where(d.era.values == "DESIGN")[0]; rH = np.where(d.era.values == "HOLDOUT")[0]
    y = d.net.values.astype(float)
    t0 = time.time()
    TD = tensors(M, S, y, rD); TH = tensors(M, S, y, rH)
    tD, mD, nD = cell_t(TD, a, v); tH, mH, nH = cell_t(TH, a, v)
    los, win, losf = survivors(tD, nD, tH, nH, mH)
    SD = sib_t(TD, a); SH = sib_t(TH, a)
    inter = interact(los, win, SD, SH)
    selD, confD = confirm(tD, nD, tH, nH)
    t2D, m2D, n2D = pair_t(TD, b, w); t2H, m2H, n2H = pair_t(TH, b, w)
    l2, w2, l2f = survivors(t2D, n2D, t2H, n2H, m2H)
    stat = np.where(los | win, np.minimum(np.abs(tD), np.abs(tH)), 0)
    P(f"  observed (|t| ≥ 2 both eras, same sign, n_D ≥ 15, n_H ≥ 30): 3D loser {los.sum()} (HOLDOUT avg < 0: {losf.sum()}) · "
      f"winner {win.sum()} | 2D loser {l2.sum()} ({l2f.sum()}) · winner {w2.sum()}   [{time.time() - t0:.0f} s]")
    tested = ((nD >= 15) & (nH >= 30)).sum(); tested2 = ((n2D >= 15) & (n2H >= 30)).sum()
    P(f"  testable cells (size floors met): 3D {tested:,} · 2D {tested2:,}")
    # null
    NL = {"l3": [], "w3": [], "lf3": [], "l2": [], "w2": [], "lf2": [], "max3": [], "max2": []}
    CD, CSD = TD[0], TD[3]; CH, CSH = TH[0], TH[3]
    for s in range(NSHIFT):
        ys = shifted(d)
        A = tensors_y(M, S, ys, rD, CD, CSD); B = tensors_y(M, S, ys, rH, CH, CSH)
        u, mu, nu = cell_t(A, a, v); x, mx, nx = cell_t(B, a, v)
        L, W_, LF = survivors(u, nu, x, nx, mx)
        NL.setdefault("int3", []).append(interact(L, W_, sib_t(A, a), sib_t(B, a)).sum())
        NL.setdefault("conf3", []).append(confirm(u, nu, x, nx)[1]); NL.setdefault("sel3", []).append(confirm(u, nu, x, nx)[0])
        NL["l3"].append(L.sum()); NL["w3"].append(W_.sum()); NL["lf3"].append(LF.sum())
        NL["max3"].append(np.where(L | W_, np.minimum(np.abs(u), np.abs(x)), 0).max())
        u2, _, nu2 = pair_t(A, b, w); x2, mx2, nx2 = pair_t(B, b, w)
        L2, W2, LF2 = survivors(u2, nu2, x2, nx2, mx2)
        NL["l2"].append(L2.sum()); NL["w2"].append(W2.sum()); NL["lf2"].append(LF2.sum())
        NL["max2"].append(np.where(L2 | W2, np.minimum(np.abs(u2), np.abs(x2)), 0).max())
        if s % 25 == 24:
            P(f"    null {s + 1}/{NSHIFT}  [{time.time() - t0:.0f} s]")
    NL = {k_: np.array(v_) for k_, v_ in NL.items()}
    pd.DataFrame({k_: v_ for k_, v_ in NL.items()}).to_csv(os.path.join(OUT, "null_counts.csv"), index=False)

    def cmp(obs, arr):
        return f"obs {obs} vs null mean {arr.mean():.1f} · 95th {np.quantile(arr, .95):.0f} · p {(arr >= obs).mean():.3f}"
    P("  survivor COUNT vs day-block-shift null:")
    P(f"    3D loser            {cmp(los.sum(), NL['l3'])}")
    P(f"    3D loser HOLDOUT<0  {cmp(losf.sum(), NL['lf3'])}")
    P(f"    3D winner           {cmp(win.sum(), NL['w3'])}")
    P(f"    3D interaction (all 3 sibling contrasts |t| ≥ 1.5 both eras) {cmp(int(inter.sum()), NL['int3'])}")
    P(f"    3D DESIGN-select |t_D| ≥ 3 → HOLDOUT-confirm (same sign, |t_H| ≥ 2): selected {selD} (null mean {NL['sel3'].mean():.0f}) · "
      f"confirmed {cmp(confD, NL['conf3'])} · rate {confD / max(selD, 1) * 100:.1f} % vs null {NL['conf3'].sum() / max(NL['sel3'].sum(), 1) * 100:.1f} %")
    P(f"    2D loser            {cmp(l2.sum(), NL['l2'])}")
    P(f"    2D loser HOLDOUT<0  {cmp(l2f.sum(), NL['lf2'])}")
    P(f"    2D winner           {cmp(w2.sum(), NL['w2'])}")
    m3 = stat.max(); m2 = np.where(l2 | w2, np.minimum(np.abs(t2D), np.abs(t2H)), 0).max()
    P(f"  family-wise strength min(|t_D|,|t_H|): 3D best {m3:.2f} vs null 95th {np.quantile(NL['max3'], .95):.2f} (p {(NL['max3'] >= m3).mean():.3f})"
      f" · 2D best {m2:.2f} vs null 95th {np.quantile(NL['max2'], .95):.2f} (p {(NL['max2'] >= m2).mean():.3f})")
    fw3 = np.quantile(NL["max3"], .95)
    # survivor table (3D), with the best 2D parent and the day / bar reads
    S_idx = np.where(los | win)[0]
    rows = []
    D2 = {}
    for kk in range(len(b)):
        D2[(b[kk, 0], b[kk, 1])] = (t2D[kk], t2H[kk])
    for ix in S_idx:
        cols = a[ix]; vv = v[ix]
        names = [f"{keep[vi]} {'>' if c % 2 else '≤'} {cuts[keep[vi]]:.4g}" for c, vi in zip(cols, vv)]
        cellmask = (M[:, cols[0]] * M[:, cols[1]] * M[:, cols[2]]) > 0
        scmask = (S[:, vv[0]] * S[:, vv[1]] * S[:, vv[2]]) > 0
        par = []
        for x_, y_ in itertools.combinations(sorted(cols), 2):
            tt = D2.get((x_, y_))
            if tt is not None:
                par.append(min(abs(tt[0]), abs(tt[1])) * (1 if np.sign(tt[0]) == np.sign(tt[1]) == np.sign(tD[ix]) else 0))
        h = cellmask & (d.era.values == "HOLDOUT")
        clo, chi, _ = boot_day(d.net[h], d.dkey[h])
        mk = any(keep[vi].startswith(MKT) for vi in vv)
        okb, txt = bar(d.net[h], d.dkey[h], d.pair[h], BE_WR_BT) if los[ix] else (False, "")
        hy = d[cellmask].groupby("half").net.mean(); hr = d[scmask & ~cellmask].groupby("half").net.mean()
        hc = d[cellmask].groupby("half").size()
        sg = [np.sign(hy[hh] - hr.get(hh, np.nan)) == np.sign(tD[ix]) for hh in hy.index if hc[hh] >= 5]
        rows.append(dict(kind="loser" if los[ix] else "winner", cell=" ∧ ".join(names), market_wide=mk,
                         n_D=int(nD[ix]), avg_D=round(mD[ix], 2), t_D=round(tD[ix], 2), n_H=int(nH[ix]), avg_H=round(mH[ix], 2),
                         t_H=round(tH[ix], 2), strength=round(min(abs(tD[ix]), abs(tH[ix])), 2), beats_fw3=min(abs(tD[ix]), abs(tH[ix])) > fw3,
                         best_2D_parent=round(max(par) if par else 0, 2), interaction=bool(inter[ix]),
                         sib_min=round(float(np.nanmin(np.r_[SD[ix], SH[ix]] * (-1 if los[ix] else 1))), 2), days_H=int(d.dkey[h].nunique()),
                         H_cell_CI=f"[{clo:+.2f}, {chi:+.2f}]", halves_dir=f"{sum(sg)}/{len(sg)}",
                         rest_H=round(d.net[scmask & ~cellmask & (d.era.values == 'HOLDOUT')].mean(), 2),
                         bar_H=("PASS " if okb else "fail ") + txt if los[ix] else "",
                         cols=",".join(map(str, cols)), vars=",".join(keep[vi] for vi in vv)))
    SV = pd.DataFrame(rows)
    if len(SV):
        SV = SV.sort_values("strength", ascending=False)
    SV.to_csv(os.path.join(OUT, "survivors_3D.csv"), index=False)
    # 2D survivors too (for the parent read)
    r2 = []
    for ix in np.where(l2 | w2)[0]:
        cols = b[ix]; vv = w[ix]
        r2.append(dict(kind="loser" if l2[ix] else "winner",
                       cell=" ∧ ".join(f"{keep[vi]} {'>' if c % 2 else '≤'} {cuts[keep[vi]]:.4g}" for c, vi in zip(cols, vv)),
                       n_D=int(n2D[ix]), avg_D=round(m2D[ix], 2), t_D=round(t2D[ix], 2), n_H=int(n2H[ix]), avg_H=round(m2H[ix], 2),
                       t_H=round(t2H[ix], 2)))
    pd.DataFrame(r2).to_csv(os.path.join(OUT, "survivors_2D.csv"), index=False)
    P(f"\n  3D survivors written: {len(SV)} (loser {int(los.sum())}, winner {int(win.sum())}); beating the family-wise 95th "
      f"({fw3:.2f}): {int(SV.beats_fw3.sum()) if len(SV) else 0}")
    if len(SV):
        P(SV.head(25).drop(columns=["cols", "vars"]).to_string(index=False))
        IS = SV[SV.interaction]
        P(f"\n  3D INTERACTION survivors (each of the 3 variables needed, both eras): {len(IS)}")
        if len(IS):
            P(IS.drop(columns=["cols", "vars"]).to_string(index=False))
        FG = SV[(SV.kind == "loser") & SV.bar_H.str.startswith("PASS")]
        P(f"\n  3D loser survivors that pass the expectancy bar on HOLDOUT (selection used HOLDOUT t → NOT out-of-sample): {len(FG)}")
    return SV, keep, cuts


# ───────────── real fills (17) ─────────────
_used = {"w": 0}


def get(url, params):
    q = url + "?" + urllib.parse.urlencode(params)
    for _ in range(3):
        req = urllib.request.Request(q, headers={"User-Agent": "research-client/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                w = r.headers.get("X-MBX-USED-WEIGHT-1M")
                if w and int(w) > 900:
                    time.sleep(30)
                time.sleep(0.15)
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):
                raise SystemExit(f"Binance {e.code} — stopping (budget rule)")
            if e.code == 400:
                return None
            time.sleep(2)
        except Exception:
            time.sleep(2)
    return None


def real_fills():
    sys.path.insert(0, HERE)
    global TB, FW
    import exh_expand_build as _B        # the backtest builder's own TA (rsi / atr) → same definitions
    import ta_wl_features as FW          # noqa: F811  (ema_gap 13 / 50)
    TB = _B.TB
    k = pd.read_csv(REAL)
    o = pd.read_csv(EXPORT, low_memory=False)
    o = o.copy(); o["k"] = o.opened_at.astype(str).str.replace(" ", "T").str[:19]
    r = o.merge(k[["pair", "opened_at", "net", "group"]].rename(columns={"opened_at": "k"}), on=["pair", "k"]).copy()
    assert len(r) == 17, len(r)
    num = lambda c: pd.to_numeric(r[c], errors="coerce")
    F = pd.DataFrame({"pair": r.pair, "opened_at": r.k, "closed_at": r.closed_at.astype(str), "net": r.net, "group": r.group})
    F["rsi1h"] = num("entry_dist_rsi1h"); F["bar_ret_pct"] = num("entry_dist_bar_ret_pct"); F["vmult15"] = num("entry_dist_vsw_mult")
    F["atr15_pct"] = num("entry_dist_atr_pct"); F["di_diff1h"] = num("entry_dist_di_diff1h"); F["gap15"] = num("entry_dist_gap15")
    F["hrs_since_spike"] = num("entry_frenzy_hours"); F["vol24"] = num("entry_pair_volume_24h_usd"); F["q5"] = num("entry_dist_q5_usd")
    F["mcap"] = num("entry_mcap_usd"); F["fund_last"] = num("entry_funding_rate") * 100; F["btc_rsi1h"] = num("entry_btc_rsi_1h")
    F["btc_ret1d"] = num("entry_btc_1d_ret_pct"); F["dd30"] = num("entry_btc_off30d_high_pct")
    F["top_pos_ls"] = num("entry_dist_pos_ratio"); F["top_pos_chg4h"] = num("entry_dist_pos_chg_4h")
    # backtest list_age_d is capped by the local kline cache (max 791 d) → real age capped the same way (days since 2023-05-01 at entry)
    ent = pd.to_datetime(F.opened_at)
    F["list_age_d"] = np.minimum(num("entry_pair_age_days"), (ent - pd.Timestamp("2023-05-01")).dt.days)
    ts = pd.to_datetime(F.opened_at); F["weekday"] = ts.dt.weekday.astype(float); F["hour"] = ts.dt.hour.astype(float)
    F["dkey"] = pd.to_datetime(F.closed_at.str[:19]).values.astype("datetime64[ms]").astype("int64") // DAY
    for c in ("btc_ret1h", "btc_ret4h", "gap1h", "close_pos15", "ret1h_pct", "oi_chg1h", "top_acct_ls", "atr1h_pct", "range15_pct",
              "rsi15", "rsi5", "ret4h_pct", "oi_chg15m", "oi_chg4h", "glob_ls",
              "breadth", "dd_peak_pct", "dist_base_pct"):          # the last 3: not stamped live, not rebuilt (spike-universe / base defs)
        F[c] = np.nan
    if NONET:
        return F
    em = (ent.values.astype("datetime64[ms]").astype("int64"))
    H1, M15, M5 = 3_600_000, 900_000, 300_000
    FA = "https://fapi.binance.com"
    bt = get(FA + "/fapi/v1/klines", dict(symbol="BTCUSDT", interval="1h", startTime=int(em.min() - 6 * H1), endTime=int(em.max()), limit=1000))
    bt = pd.DataFrame(bt).iloc[:, :5].astype(float); bt.columns = ["t", "o", "h", "l", "c"]
    for i, (p, e) in enumerate(zip(F.pair, em)):
        lc = e // H1 * H1                          # current 1h bar open; last closed = the bar before
        kb = bt[bt.t < lc]
        if len(kb) >= 5:
            c = kb.c.values
            F.loc[i, "btc_ret1h"] = (c[-1] / c[-2] - 1) * 100; F.loc[i, "btc_ret4h"] = (c[-1] / c[-5] - 1) * 100
        k1 = get(FA + "/fapi/v1/klines", dict(symbol=p, interval="1h", endTime=int(lc - 1), limit=200))
        if k1 and len(k1) >= 60:
            h1, l1, c1 = (np.array([float(x[q]) for x in k1]) for q in (2, 3, 4))
            F.loc[i, "gap1h"] = FW.ema_gap(c1)[-1]
            F.loc[i, "atr1h_pct"] = TB.atr(h1, l1, c1, 14)[-1] / c1[-1] * 100
        k15 = get(FA + "/fapi/v1/klines", dict(symbol=p, interval="15m", endTime=int(e // M15 * M15 - 1), limit=150))
        if k15 and len(k15) >= 30:
            h15, l15, c15 = (np.array([float(x[q]) for x in k15]) for q in (2, 3, 4))
            F.loc[i, "close_pos15"] = (c15[-1] - l15[-1]) / (h15[-1] - l15[-1]) if h15[-1] > l15[-1] else np.nan
            F.loc[i, "range15_pct"] = (h15[-1] / l15[-1] - 1) * 100
            F.loc[i, "rsi15"] = TB.rsi(c15, 14)[-1]
        k5 = get(FA + "/fapi/v1/klines", dict(symbol=p, interval="5m", endTime=int(e // M5 * M5 - 1), limit=150))
        if k5 and len(k5) >= 49:
            c5 = np.array([float(x[4]) for x in k5])
            F.loc[i, "ret1h_pct"] = (c5[-1] / c5[-13] - 1) * 100; F.loc[i, "ret4h_pct"] = (c5[-1] / c5[-49] - 1) * 100
            F.loc[i, "rsi5"] = TB.rsi(c5, 14)[-1]
        oi = get(FA + "/futures/data/openInterestHist", dict(symbol=p, period="5m", endTime=int(e), limit=49))
        if oi and len(oi) >= 49:
            v_ = np.array([float(x["sumOpenInterest"]) for x in oi])
            F.loc[i, "oi_chg15m"] = (v_[-1] / v_[-4] - 1) * 100; F.loc[i, "oi_chg1h"] = (v_[-1] / v_[-13] - 1) * 100
            F.loc[i, "oi_chg4h"] = (v_[-1] / v_[-49] - 1) * 100
        ac = get(FA + "/futures/data/topLongShortAccountRatio", dict(symbol=p, period="5m", endTime=int(e), limit=1))
        if ac:
            F.loc[i, "top_acct_ls"] = float(ac[-1]["longShortRatio"])
        gl = get(FA + "/futures/data/globalLongShortAccountRatio", dict(symbol=p, period="5m", endTime=int(e), limit=1))
        if gl:
            F.loc[i, "glob_ls"] = float(gl[-1]["longShortRatio"])
    return F


def part_d(d, keep, cuts, SV):
    """the variables that recur in the survivors, read ALONE (1D, DESIGN median) per era — is the 3D crowd a 1D effect?"""
    P("\n## D · Recurring survivor variables read alone (1D, DESIGN-median cut) — the lower-order effect the 3D cells inherit")
    from collections import Counter
    cnt = Counter(",".join(SV.vars).split(",")) if len(SV) else Counter()
    rows = []
    for v_, n in cnt.most_common(8):
        s = pd.to_numeric(d[v_], errors="coerce"); c = cuts[v_]
        r = dict(var=v_, in_survivors=n, cut=round(c, 4))
        for e in ("DESIGN", "HOLDOUT"):
            m = (d.era == e) & s.notna()
            lo = d.net[m & (s <= c)]; hi = d.net[m & (s > c)]
            r[f"{e}_le"] = line(lo); r[f"{e}_gt"] = line(hi)
        rows.append(r)
        P(f"  {v_} (in {n} survivors) ≤ {c:.4g}: DESIGN {r['DESIGN_le']} | > {r['DESIGN_gt']} || HOLDOUT {r['HOLDOUT_le']} | > {r['HOLDOUT_gt']}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "recurring_1D.csv"), index=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load_bt()
    P(f"backtest kept (today's stack): {line(d.net)} · DESIGN {line(d.net[d.era == 'DESIGN'])} · HOLDOUT {line(d.net[d.era == 'HOLDOUT'])}")
    ed = era_days(d)
    for e in ("DESIGN", "HOLDOUT"):
        m = d.era == e
        b0, dd0 = dcr(d.net[m], d.dkey[m], *ed[e])
        P(f"  {e} DCR one size {b0:+.3f} %/day · max DD {dd0:.1f} % · {ed[e][1] - ed[e][0] + 1} calendar days")
    RF = real_fills()
    RF.to_csv(os.path.join(OUT, "real_fills_features.csv"), index=False)
    d0r = int(pd.Timestamp("2026-11-18").value // 10**6 // DAY); d1r = int(pd.Timestamp("2026-12-11").value // 10**6 // DAY)
    r0, rdd = dcr(RF.net, RF.dkey, d0r, d1r)
    P(f"real kept {line(RF.net)} · DCR {r0:+.3f} %/day · max DD {rdd:.1f} %")
    cells = part_a(d, RF)
    # real DCR before → after per hypothesis
    P("\n  real 17 DCR before → after (cell blocked; n/a where a variable is not stamped / rebuilt):")
    for name, (direc, f, vars_) in HYP.items():
        sc = RF[vars_].notna().all(1); ce = f(RF).fillna(False) & sc
        if direc == "worse":
            a1, add1 = dcr(RF.net[~ce], RF.dkey[~ce], d0r, d1r)
            P(f"    {name}: in cell {int(ce.sum())} of {int(sc.sum())} scored → DCR {r0:+.3f} → {a1:+.3f} · max DD {rdd:.1f} → {add1:.1f}")
        else:
            P(f"    {name}: in cell {int(ce.sum())} of {int(sc.sum())} scored ({line(RF.net[ce])})")
    SV, keep, cuts = part_b(d, RF)
    part_d(d, keep, cuts, SV)
    # survivors on the 17 real fills
    if len(SV):
        P("\n## C · 3D survivors on the 17 real fills (where all 3 variables exist live)")
        out = []
        SVr = SV[SV.interaction | ((SV.kind == "loser") & SV.bar_H.fillna("").str.startswith("PASS"))]
        P(f"  ({len(SVr)} cells: the interaction survivors + the losers passing the bar on HOLDOUT)")
        for _, s in SVr.iterrows():
            vv = s["vars"].split(","); cl = [int(c) for c in s["cols"].split(",")]
            if not all(v_ in RF.columns for v_ in vv):
                out.append(dict(cell=s.cell, kind=s.kind, real="n/a (not stamped)")); continue
            m = pd.Series(True, index=RF.index); sc = RF[vv].notna().all(1)
            for v_, c in zip(vv, cl):
                m &= (RF[v_] > cuts[v_]) if c % 2 else (RF[v_] <= cuts[v_])
            m &= sc
            out.append(dict(cell=s.cell, kind=s.kind, real=f"in {line(RF.net[m])} | rest {line(RF.net[sc & ~m])}"))
        RC = pd.DataFrame(out); RC.to_csv(os.path.join(OUT, "survivors_real.csv"), index=False)
        P(RC.to_string(index=False))


if __name__ == "__main__":
    main()
