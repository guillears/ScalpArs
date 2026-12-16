#!/usr/bin/env python3
"""DIST — Test ① walk-forward model vs candle size · Test ② chart-pattern features P1–P8 (pre-registered:
reports/DIST_MODEL_PATTERN_2026-12-16_PREREG.md). Needs DIST_PATTERN_FEATURES_2026-12-16.py first. Research only.
Usage: venv/bin/python -I scripts/DIST_MODEL_PATTERN_2026-12-16.py [--null 100]"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "scripts"))
import unified_short_model as UM  # noqa: E402

OUT = os.path.join(R, "reports", "DIST_MODEL_PATTERN_2026-12-16_data")
HOLD = pd.Timestamp("2025-07-01")
X = 0.5 * 0.24375 * 5
NB = 16
PAT = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
GOOD = dict(P1="HIGH", P2="HIGH", P3="HIGH", P4="LOW", P5="LOW", P6="ONE", P7="ONE", P8="HIGH")
EXCL_PREFIX = ("T3A_", "T5A_", "T10A_", "T3F_", "T5F_", "T10F_", "LIVE_", "net", "in_", "block", "rk")
EXCL = {"p_fav", "p_adv", "reach", "best_close", "rec", "label", "group", "entry_label", "usd_per_10k", "keep_strength", "orig_idx",
        "half", "day", "ep", "entry_utc", "pair", "entry_ms", "is15", "ep_on_ms", "spike_ms", "EXH", "n_newer_above",
        "mcap", "mcap_le50", "spot_tried", "has_spot"}   # deep review: mcap = TODAY's supply (NaN = delisted → survivorship); spot flags = download / month granularity


def load():
    T = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False)
    k = pd.read_csv(os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data", "dist_backtest.csv"))[["pair", "entry_ms"]]
    B = k.merge(T, on=["pair", "entry_ms"])
    P = pd.read_csv(os.path.join(OUT, "patterns.csv"))
    B = B.merge(P, on=["pair", "entry_ms"], how="left")
    assert len(B) == 1493
    B["net"] = B.net_LIVE; B["d"] = pd.to_datetime(B.entry_ms, unit="ms"); B["dayk"] = pd.to_datetime(B.LIVE_x, unit="ms").dt.normalize()   # close day
    B["era"] = np.where(B.d < HOLD, "DESIGN", "HOLDOUT")
    B["hl"] = B.d.dt.year.astype(str) + "-H" + np.where(B.d.dt.month <= 6, "1", "2")
    B["pb"] = np.where(B.bar_ret_pct <= -7.1, "VERY BIG", np.where(B.bar_ret_pct <= -3.0, "BIG", "SMALL"))
    B["q_"] = B.d.dt.to_period("Q").astype(str)
    return B


def feature_cols(B, with_pat):
    cols = []
    for c in B.columns:
        if c in EXCL or c.startswith(EXCL_PREFIX) or c in PAT or c in ("net", "d", "dayk", "era", "hl", "pb", "q_"):
            continue
        if B[c].dtype == bool or np.issubdtype(B[c].dtype, np.number):
            cols.append(c)
    return cols + (PAT if with_pat else [])


def walk(B, cols, model, shuffle_seed=None):
    """quarterly expanding walk-forward from 2025-Q1; train = fills CLOSED before the quarter starts. Returns OOS score Series."""
    pred = pd.Series(np.nan, index=B.index)
    V = B[cols].astype(float).to_numpy()
    y = B.net.to_numpy()
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    for q in sorted(B.q_.unique()):
        start = pd.Period(q).start_time
        if start < pd.Timestamp("2025-01-01"):
            continue
        te = (B.q_ == q).to_numpy()
        tr = (B.LIVE_x < start.value // 10**6).to_numpy()
        if tr.sum() < 200 or not te.any():
            continue
        ytr = y[tr].copy()
        if rng is not None:
            ytr = rng.permutation(ytr)
        E = UM.bins_fit(V[tr], NB) if tr.sum() > 100 else None
        E = [e if len(e) else np.quantile(V[tr][np.isfinite(V[tr][:, j]), j], np.linspace(0, 1, NB + 1)[1:-1])
             if np.isfinite(V[tr][:, j]).sum() > 30 else np.array([]) for j, e in enumerate(E)]
        Btr, Bte = UM.bins_apply(V[tr], E, NB), UM.bins_apply(V[te], E, NB)
        if model == "GBM":
            m = UM.gbm_fit(Btr, ytr, nb=NB, ntree=150, lr=0.05, minleaf=30)
            pred[te] = UM.gbm_pred(Bte, m)
        else:
            mu, w = UM.gam_fit(Btr, ytr, NB, lam=50.0)
            pred[te] = UM.gam_pred(Bte, mu, w, NB)
    return pred


def quint(B, score):
    s = B.assign(s=score).dropna(subset=["s"])
    s["qn"] = s.groupby("q_").s.transform(lambda v: pd.qcut(v.rank(method="first"), 5, labels=False))
    return s


def ic(s):
    return np.nanmean([g.s.rank().corr(g.net.rank()) for _, g in s.groupby("q_") if len(g) >= 10])


def day_boot_diff(a, b, n=2000, seed=5):
    """P(mean(a) − mean(b) > 0) by day-block bootstrap; a, b = DataFrames with net, dayk."""
    rng = np.random.default_rng(seed)
    A = pd.concat([a.assign(g=0), b.assign(g=1)])
    days = A.dayk.unique(); grp = {d: g for d, g in A.groupby("dayk")}
    out = []
    for _ in range(n):
        S = pd.concat([grp[d] for d in rng.choice(days, len(days))])
        x, y = S[S.g == 0].net, S[S.g == 1].net
        if len(x) and len(y):
            out.append(x.mean() - y.mean())
    out = np.array(out)
    return (out > 0).mean(), np.percentile(out, 2.5), np.percentile(out, 97.5)


def tstat(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or len(b) < 5:
        return np.nan
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


def path(day, pct, size):
    r = pd.Series(np.asarray(pct, float) * np.asarray(size, float) / 100).groupby(pd.to_datetime(pd.Series(day).values).normalize()).sum()
    days = pd.date_range(r.index.min(), r.index.max()); v = r.reindex(days).fillna(0.0).values
    e = np.r_[1.0, np.cumprod(1 + v)]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, min(v.min(), 0) * 100


def main(nnull):
    B = load()
    L = ["# DIST — walk-forward model + chart-pattern features (2026-12-16)", "",
         "Pre-registered: reports/DIST_MODEL_PATTERN_2026-12-16_PREREG.md. Backtest 1,493 today's-stack DIST fills, net = Exit B with live costs.", ""]
    # ───────── Test ①
    cols = feature_cols(B, False)
    L += ["## Test ① — walk-forward model vs candle size", "", f"Features ({len(cols)}): " + ", ".join(cols), ""]
    cand = quint(B, -B.bar_ret_pct)
    pred = {m: walk(B, cols, m) for m in ("GBM", "GAM")}
    pred["GBM + patterns"] = walk(B, feature_cols(B, True), "GBM")
    L += ["| ranking (OOS 2025-Q1 → 2026-Q4) | N | Q1 avg | Q2 | Q3 | Q4 | Q5 avg | Q5 − Q1 | mean IC | Q5 − Q1 per half-year |", "|---|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for nm, sc in [("candle size (benchmark)", -B.bar_ret_pct)] + list(pred.items()):
        s = quint(B, sc) if nm.startswith("candle") is False else cand
        s = s[s.d >= pd.Timestamp("2025-01-01")] if nm.startswith("candle") else s
        qa = s.groupby("qn").net.mean()
        hl = " · ".join(f"{h} {g[g.qn == 4].net.mean() - g[g.qn == 0].net.mean():+.2f}" for h, g in s.groupby("hl"))
        res[nm] = s
        L.append(f"| {nm} | {len(s)} | " + " | ".join(f"{qa.get(i, np.nan):+.2f}" for i in range(5)) +
                 f" | {qa.get(4) - qa.get(0):+.2f} | {ic(s):+.3f} | {hl} |")
    # null for GBM / GAM
    L += ["", f"Shuffled-target null ({nnull} refits each, target permuted inside every training set):", ""]
    verdict = {}
    for m in ("GBM", "GAM"):
        nul = []
        for i in range(nnull):
            p = walk(B, cols, m, shuffle_seed=1000 + i)
            s = quint(B, p); qa = s.groupby("qn").net.mean(); nul.append(qa.get(4) - qa.get(0))
        s = res[m]; qa = s.groupby("qn").net.mean(); obs = qa.get(4) - qa.get(0)
        p95 = np.percentile(nul, 95); pval = ((np.array(nul) >= obs).sum() + 1) / (len(nul) + 1)
        top_m = s[s.qn == 4]; top_c = res["candle size (benchmark)"]; top_c = top_c[top_c.qn == 4]
        pb, lo, hi = day_boot_diff(top_m[["net", "dayk"]], top_c[["net", "dayk"]])
        halves = [g[g.qn == 4].net.mean() - g[g.qn == 0].net.mean() for _, g in s.groupby("hl")]
        a_, b_, c_ = obs > p95, pb >= 0.95, sum(h > 0 for h in halves) >= 3
        verdict[m] = a_ and b_ and c_
        L.append(f"- **{m}:** Q5 − Q1 {obs:+.2f} vs null 95th pct {p95:+.2f} (p {pval:.2f}) → (a) {'✓' if a_ else '✗'} · top quintile "
                 f"{top_m.net.mean():+.2f} vs candle top {top_c.net.mean():+.2f}: Δ day-block CI {lo:+.2f} … {hi:+.2f}, P(Δ > 0) {pb:.2f} → (b) "
                 f"{'✓' if b_ else '✗'} · half-years positive {sum(h > 0 for h in halves)} / {len(halves)} → (c) {'✓' if c_ else '✗'} → "
                 f"**{'PASS' if verdict[m] else 'FAIL'}**")
    # ───────── Test ②
    L += ["", "## Test ② — chart-pattern features of the top", "", "| feature | coverage | DESIGN cuts | tested |", "|---|---|---|---|"]
    D, H = B[B.era == "DESIGN"], B[B.era == "HOLDOUT"]
    side = {}
    for f in PAT:
        cov = B[f].notna().mean()
        if cov < 0.80:
            L.append(f"| {f} | {cov * 100:.0f} % | — | no (coverage < 80 %) |"); continue
        if GOOD[f] == "ONE":
            side[f] = (lambda v: v == 1, lambda v: v == 0, "1 vs 0"); L.append(f"| {f} | {cov * 100:.0f} % | 1 vs 0 | yes |"); continue
        t1, t2 = D[f].quantile([1 / 3, 2 / 3]).values
        if t1 == t2:                                         # discrete (P4): ties collapse the terciles → 0 vs > 0 (disclosed)
            lo_ = lambda v, t=t1: v <= t; hi_ = lambda v, t=t1: v > t; desc = f"≤ {t1:g} vs > {t1:g} (ties)"
        else:
            lo_ = lambda v, t=t1: v <= t; hi_ = lambda v, t=t2: v > t; desc = f"≤ {t1:.3g} · > {t2:.3g}"
        side[f] = (hi_, lo_, desc) if GOOD[f] == "HIGH" else (lo_, hi_, desc)
        L.append(f"| {f} | {cov * 100:.0f} % | {desc} | yes |")
    tests = []
    for f, (g_, b_, _) in side.items():
        tests.append((f, "all", None))
        for p in ("VERY BIG", "BIG", "SMALL"):
            tests.append((f, p, p))

    def cells(df, f, pb_):
        x = df if pb_ is None else df[df.pb == pb_]
        g_, b_, _ = side[f]
        return x[g_(x[f])], x[b_(x[f])]
    obs = []
    L += ["", "| feature | bucket | HOLDOUT good (N · avg) | HOLDOUT bad (N · avg) | Δ HOLDOUT | Δ DESIGN | t |", "|---|---|---|---|---|---|---|"]
    for f, lab, pb_ in tests:
        gH, bH = cells(H, f, pb_); gD, bD = cells(D, f, pb_)
        t = tstat(gH.net, bH.net); obs.append(t)
        L.append(f"| {f} | {lab} | {len(gH)} · {gH.net.mean():+.2f} | {len(bH)} · {bH.net.mean():+.2f} | {gH.net.mean() - bH.net.mean():+.2f} | "
                 f"{gD.net.mean() - bD.net.mean():+.2f} | {t:+.2f} |")
    rng = np.random.default_rng(21); mx = []; Hn = H.copy()
    for _ in range(2000):
        Hn["net"] = rng.permutation(H.net.values)
        mx.append(np.nanmax([tstat(*[c.net for c in cells(Hn, f, pb_)]) for f, _, pb_ in tests]))
    bar = np.percentile(mx, 95)
    passing = []
    for (f, lab, pb_), t in zip(tests, obs):
        gD, bD = cells(D, f, pb_)
        if np.isfinite(t) and t > bar and gD.net.mean() - bD.net.mean() > 0:
            passing.append((f, lab, t))
    nfin = int(np.isfinite(obs).sum())
    L += ["", f"Luck test ({nfin} finite tests of {len(tests)}; P2 dropped on coverage, P3 × VERY BIG has no bad side by construction — a −7.1 % candle "
          f"always closes near the bottom of the 2 h range; one-sided): max observed t {np.nanmax(obs):+.2f} vs shuffled 95th percentile {bar:+.2f} → "
          + (", ".join(f"{f} {lab} (t {t:+.2f})" for f, lab, t in passing) + " PASS" if passing else "nothing passes"), ""]
    # descriptive: P2 (low coverage) and where DIST signals sit vs the peak
    L += ["Descriptive (not tested): " + f"P2 defined on {B.P2.notna().sum()} fills — on {B.P2.isna().mean() * 100:.0f} % the 72 h peak is within the 2 bars "
          f"before the signal (DIST fires right at the top). P2 present {B[B.P2.notna()].net.mean():+.2f} vs absent {B[B.P2.isna()].net.mean():+.2f}.", ""]
    for k1, k2 in (("GBM", "GBM + patterns"),):
        a, b = res[k1].groupby("qn").net.mean(), res[k2].groupby("qn").net.mean()
        L.append(f"Model add-on: GBM Q5 − Q1 {a.get(4) - a.get(0):+.2f} → with P1–P8 {b.get(4) - b.get(0):+.2f} · mean IC {ic(res[k1]):+.3f} → {ic(res[k2]):+.3f}")
    L += ["", "Notes: the walk-forward's first quarter (2025-Q1) trained on 378 fills (the PREREG said ≈ 550); the candle benchmark is in-sample "
          "(DL 748 found it on this data) so test (b) is deliberately harsh; the Spearman IC is a poor yardstick here (bigger candles carry wider ATR "
          "stops) — read the quintiles. DCR days = close day.", ""]
    # ───────── before → after for anything passing (filter / tilt shapes)
    if passing or any(verdict.values()):
        L += ["## Before → after (one size X 0.609)", ""]
        for f, lab, _ in passing:
            g_, b_, _ = side[f]
            x = B if lab == "all" else B[B.pb == lab]
            bad = x[b_(x[f])]; keep = B.drop(bad.index)
            c0, c1 = path(B.dayk, B.net, np.full(len(B), X)), path(keep.dayk, keep.net, np.full(len(keep), X))
            L.append(f"- block {f} bad side ({lab}): {len(bad)} · WR {(bad.net > 0).mean() * 100:.0f} % · {bad.net.mean():+.2f} → DCR {c0[0]:+.3f} → {c1[0]:+.3f}, "
                     f"max DD {c0[1]:.1f} → {c1[1]:.1f}, worst day {c0[2]:.1f} → {c1[2]:.1f}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, "reports", "DIST_MODEL_PATTERN_2026-12-16.md"), "w").write(txt + "\n")
    B.assign(**{f"score_{k.replace(' ', '_').replace('+', 'p')}": v for k, v in pred.items()}).to_pickle(os.path.join(OUT, "scored.pkl"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--null", type=int, default=100)
    main(ap.parse_args().null)
