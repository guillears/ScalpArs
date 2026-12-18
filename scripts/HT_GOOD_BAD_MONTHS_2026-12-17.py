#!/usr/bin/env python3
"""HT — what differs between its winning and losing MONTHS (pre-registered: reports/HT_GOOD_BAD_MONTHS_2026-12-17_PREREG.md). Research only.
Fills: reports/HT_REGIME_2026-12-14_data/ht_signals_g363.csv · coin traits: reports/HT_FILTER_THEORY_AUDIT_2026-11-28.csv (BACKTEST rows) ·
market per month: reports/HT_REGIME_2026-12-14_data/monthly.csv. Real HT fills: reports/HT_REGIME_2026-12-14_data/real_fills_regime.csv (info).
Usage: venv/bin/python -I scripts/HT_GOOD_BAD_MONTHS_2026-12-17.py"""
import os

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(R, "reports", "HT_REGIME_2026-12-14_data")
OUT = os.path.join(R, "reports", "HT_GOOD_BAD_MONTHS_2026-12-17.md")
HR = 3_600_000
MIN_FILLS = 5
NPERM = 5000
rng = np.random.default_rng(1217)
VARS = [("btc30", +1, "mkt"), ("btc_vs_30dh", +1, "mkt"), ("breadth", +1, "mkt"), ("R2", +1, "mkt"), ("n_fills", -1, "pump"),
        ("R3", -1, "mkt"), ("R1", +1, "mkt"), ("dip", +1, "coin"), ("vs_vwap", -1, "coin"), ("pre_vol", +1, "coin"), ("cloc", +1, "coin"),
        ("f_rate", -1, "coin")]
L = []


def say(s=""):
    print(s)
    L.append(s)


def spearman(a, b):
    a, b = pd.Series(a).rank().values, pd.Series(b).rank().values
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else np.nan


def main():
    g = pd.read_csv(os.path.join(D, "ht_signals_g363.csv"))
    A = pd.read_csv(os.path.join(R, "reports", "HT_FILTER_THEORY_AUDIT_2026-11-28.csv"), low_memory=False)
    A = A[A.cohort == "BACKTEST"][["pair", "te", "dip", "vs_vwap", "pre_vol", "cloc", "f_rate", "why", "mfe_trade"]].drop_duplicates(["pair", "te"])
    for c in ("dip", "vs_vwap", "pre_vol", "cloc", "f_rate", "mfe_trade"):
        A[c] = pd.to_numeric(A[c], errors="coerce")
    F = g.merge(A, on=["pair", "te"], how="left")
    F["month"] = pd.to_datetime(F.te, unit="ms").dt.to_period("M").astype(str)
    F["hold_h"] = (F.xt - F.te) / HR
    F["win"] = F.net > 0
    un = F[F.dip.isna()].month.value_counts().sort_index()
    say(f"fills {len(F)} · coin traits matched {int(F.dip.notna().sum())} · UNSCORED for family 3 (G-generator rows, no audit row): "
        + ", ".join(f"{m} {int(n)} of {int((F.month == m).sum())}" for m, n in un.items()))
    # ── month table
    M = F.groupby("month").agg(n_fills=("net", "size"), avg=("net", "mean"), WR=("win", "mean"), dip=("dip", "mean"), vs_vwap=("vs_vwap", "mean"),
                               pre_vol=("pre_vol", "mean"), cloc=("cloc", "mean"), f_rate=("f_rate", "mean"))
    mk = pd.read_csv(os.path.join(D, "monthly.csv"))[["month", "R1", "R2", "R3", "btc30", "btc_vs_30dh", "breadth"]].set_index("month")
    M = M.join(mk, how="left")
    excl = M[M.n_fills < MIN_FILLS]
    M = M[M.n_fills >= MIN_FILLS].copy()
    say(f"months with ≥ {MIN_FILLS} fills: {len(M)} ({M.index.min()} → {M.index.max()}) · excluded: {', '.join(f'{m} ({int(n)})' for m, n in excl.n_fills.items()) or 'none'}")
    M["good"] = M.avg > 0
    say(f"good months {int(M.good.sum())} · bad months {int((~M.good).sum())}")
    # ── Part A mechanics
    say("\n## Part A — mechanics, fills in good vs bad months (descriptive)")
    F["mgood"] = F.month.map(M.good)
    say("| months | months N | fills | fills / month | WR | avg win | avg loss | losers closed < 1 h (losers = stops) | reached +3 % before exit (scored fills) | avg % |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for lab, gg in (("good", True), ("bad", False)):
        x = F[F.mgood == gg]
        st = x[x.net <= 0]
        say(f"| {lab} | {int((M.good == gg).sum())} | {len(x)} | {len(x) / max(int((M.good == gg).sum()), 1):.1f} | {x.win.mean():.0%} | "
            f"{x.net[x.win].mean():+.2f} | {x.net[~x.win].mean():+.2f} | {(st.hold_h < 1).mean():.0%} | "
            f"{(x.mfe_trade.dropna() >= 3).mean():.0%} ({int(x.mfe_trade.notna().sum())}) | {x.net.mean():+.2f} |")
    lw = F[F.net <= 0]
    say(f"losers {len(lw)} · tagged STOP {int((lw.why == 'STOP').sum())} · untagged (G rows) {int(lw.why.isna().sum())} · held ≥ 23 h {int((lw.hold_h >= 23).sum())}")
    # ── Part B month-level screen
    say("\n## Part B — month-level screen (Spearman ρ of the month's variable vs the month's avg net, sign-adjusted to the stated direction)")
    y = M.avg.values
    obs = {}
    for v, sgn, fam in VARS:
        x = M[v].values.astype(float)
        ok = np.isfinite(x)
        obs[v] = (sgn * spearman(x[ok], y[ok]), int(ok.sum()))
    mx = []
    for _ in range(NPERM):
        yp = rng.permutation(y)
        best = -np.inf
        for v, sgn, fam in VARS:
            x = M[v].values.astype(float)
            ok = np.isfinite(x)
            if ok.sum() >= 6:
                r = sgn * spearman(x[ok], yp[ok])
                if np.isfinite(r):
                    best = max(best, r)
        mx.append(best)
    thr = float(np.quantile(mx, 0.95))
    say(f"family null ({NPERM} month permutations): 95th pct of the max sign-adjusted ρ = {thr:.2f}")
    say("| family | variable | months | ρ (sign-adjusted) | family p | 2025 months ρ | 2026 months ρ |")
    say("|---|---|---|---|---|---|---|")
    yr = M.index.str[:4]
    passed = []
    for v, sgn, fam in sorted(VARS, key=lambda t: -(obs[t[0]][0] if np.isfinite(obs[t[0]][0]) else -9)):
        r, n = obs[v]
        p = float((np.array(mx) >= r).mean()) if np.isfinite(r) else np.nan
        sub = []
        for yy in ("2025", "2026"):
            mm = M[yr == yy]
            x = mm[v].values.astype(float)
            ok = np.isfinite(x)
            sub.append(sgn * spearman(x[ok], mm.avg.values[ok]) if ok.sum() >= 4 else np.nan)
        say(f"| {fam} | {v} | {n} | {r:+.2f} | {p:.3f} | {sub[0]:+.2f} | {sub[1]:+.2f} |")
        if np.isfinite(r) and r >= thr and all(np.isfinite(s) and s > 0 for s in sub):
            passed.append(v)
    # ── leg ③ for any survivor
    for v in passed:
        sgn = dict((a, b) for a, b, _ in VARS)[v]
        q = M[v].rank(pct=True) * sgn
        worst, best = M.index[q <= q.quantile(1 / 3)], M.index[q >= q.quantile(2 / 3)]
        fw, fb = F[F.month.isin(worst)], F[F.month.isin(best)]
        gap = fw.net.mean() - fb.net.mean()
        bs = []
        mw, mb = list(worst), list(best)
        for _ in range(4000):
            a = rng.choice(mw, len(mw)); b = rng.choice(mb, len(mb))
            bs.append(pd.concat([F[F.month == m] for m in a]).net.mean() - pd.concat([F[F.month == m] for m in b]).net.mean())
        lo, hi = np.percentile(bs, [5, 95])
        say(f"  leg ③ {v}: worst-tercile months {len(fw)} fills {fw.net.mean():+.2f} vs best {len(fb)} fills {fb.net.mean():+.2f} · gap {gap:+.2f} "
            f"· 90 % CI {lo:+.2f} … {hi:+.2f} → {'PASS' if hi < 0 else 'fail'}")
        if not hi < 0:
            passed = [p for p in passed if p != v]
    say("note: the null is one-sided (theory direction). The largest |ρ| run OPPOSITE to theory (R1, R3, btc30) — untested by design, "
        "and still below the threshold in size.")
    say(f"\nVERDICT: {'OBSERVE candidate(s): ' + ', '.join(passed) if passed else 'NOTHING — no market, pump or coin variable marks HT’s bad months beyond chance (legs ③ / ④ not reached: no variable passed ① + ②)'}")
    # ── seasonality (information)
    say("\n## Seasonality (information only — 2 observations per calendar month)")
    F["moy"] = pd.to_datetime(F.te, unit="ms").dt.month
    F["half"] = np.where(F.moy <= 6, "H1 (Jan–Jun)", "H2 (Jul–Dec)")
    F["year"] = pd.to_datetime(F.te, unit="ms").dt.year
    t = F.groupby(["year", "half"]).net.agg(N="size", WR=lambda s: (s > 0).mean(), avg="mean").round(2)
    say(t.to_string())
    say("\nmonth of year (the pre-registered table; 2 observations at most per calendar month):")
    say(F.groupby("moy").net.agg(N="size", WR=lambda s: (s > 0).mean(), avg="mean").round(2).to_string())
    say("\n## Month table (2026-12 is partial — data to the build date; btc30 read on the last available day)")
    say(M[["n_fills", "WR", "avg", "btc30", "btc_vs_30dh", "breadth", "R2", "R3", "R1", "dip", "vs_vwap", "pre_vol", "cloc", "f_rate"]].round(2).to_string())
    with open(OUT, "w") as f:
        f.write("# HT — winning vs losing months (pre-registered: HT_GOOD_BAD_MONTHS_2026-12-17_PREREG.md)\n\n```\n" + "\n".join(L) + "\n```\n")


if __name__ == "__main__":
    main()
