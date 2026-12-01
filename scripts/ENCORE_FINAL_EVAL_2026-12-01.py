#!/usr/bin/env python3
"""ENCORE_FINAL_EVAL 2026-12-01 — the levels quoted for ENCORE_LONG (after the CHURN skip, one position per coin; 5 × ATR(1h) = what runs, + the 20 % trail and the switched-off
open-interest exit), and the random-minute control WITHOUT the look-ahead (only draws at or after the trigger minute). argv: scratch folder (enc_*.pkl); writes reports/ENCORE_FINAL_2026-12-01.csv"""
import os, sys, numpy as np, pandas as pd
W = sys.argv[1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DAY = 86_400_000; rng = np.random.default_rng(3); out = []; HOLD = {"T20": "trail20%", "A5": "5xATR1h", "OI": "5xATR1h"}


def load(tag, nm):
    f = pd.read_pickle(f"{W}/enc_feat{tag}.pkl"); f = f[f.nm == nm]; x = pd.read_pickle(f"{W}/enc_exit{tag}.pkl")[nm].rename(columns={"oi4h_drop@100": "OI"}); return f.merge(x[["pair", "te", "OI", "T20", "A5", "peak"]], on=["pair", "te"]).assign(zone=lambda d: (d.taker24h <= .503) & (d.vol24_7d > 1.613))


def one(d, c):
    end, k = {}, []
    for i, r in d.sort_values("ent_t").iterrows():
        if r.ent_t >= end.get(r.pair, 0): k.append(i); end[r.pair] = r.ent_t + r[HOLD[c]][3] * 3.6e6
    return d.loc[k]


def row(tag, d, c):
    d = one(d.reset_index(drop=True), c); x = np.sort(d[c])[::-1]; g = d[c].groupby(d.te // DAY).agg(["sum", "count"]).values; i = rng.integers(0, len(g), (4000, len(g))); q = dict(cohort=tag, exit=c, n=len(x), wr=(x > 0).mean(), avg=x.mean(), wo1=x[1:].mean(), wo3=x[3:].mean(), P=(g[i, 0].sum(1) > 0).mean()); out.append(q); print("%-34s %-3s %3d · %2.0f %% · %+.2f (w/o 1 %+.2f, w/o 3 %+.2f) P %.2f" % tuple(q.values().__iter__()) if False else f"{tag:34s} {c:3s} {len(x):3d} · {q['wr']:.0%} · {q['avg']:+.2f} (w/o 1 {q['wo1']:+.2f}, w/o 3 {q['wo3']:+.2f}) P {q['P']:.2f}")


S = {"2025-26": load("", "DEV"), "2021-24": load("", "OOS")}; S["2025-26"] = pd.concat([S["2025-26"], load("_DEVW", "DEVW")], ignore_index=True)
for y, d in S.items():
    for cl, m in (("turnover >= 1", d.R >= 1), (">= 1 or unknown", ~(d.R < 1)), ("< 1 (WILLY)", d.R < 1)):
        for c in HOLD: row(f"{y} {cl} before skip", d[m], c); row(f"{y} {cl} after skip", d[m & ~d.zone], c)
    for k in (True, False): row(f"{y} >= 1 after skip HT {'kept' if k else 'refused'}", d[(d.R >= 1) & ~d.zone & (d.kept == k)], "A5")
print("\nrandom minute (same ≥ $130M episodes, R ≥ 1 or unknown) — draws at / after the trigger minute only")
for nm, tag in (("DEV", "2025-26"), ("OOS", "2021-24")):
    B = pd.read_pickle(f"{W}/enc_{nm}_B.pkl"); B = B[~(B.R < 1)]; U = B[(B.trg == "UP10") & (B.usd24 >= 130e6)].set_index(["pair", "te"]).ent_t; N = B[B.trg == "RANDOM"]; N = N[[k in U.index for k in zip(N.pair, N.te)]]; t = np.array([U.loc[k] if np.isscalar(U.loc[k]) else U.loc[k].iloc[0] for k in zip(N.pair, N.te)])
    for c in ("trail20%", "5xATR1h"):
        v = N[c].str[0].astype(float); a = v[(N.ent_t >= t).values]; b = v[(N.ent_t < t).values]; u = B[(B.trg == "UP10") & (B.usd24 >= 130e6)][c].str[0].astype(float); print(f"{tag} {c}: trigger {u.mean():+.2f} ({len(u)}) | random after the trigger {a.mean():+.2f} ({len(a)}) | before it (look-ahead, invalid) {b.mean():+.2f} ({len(b)})"); out.append(dict(cohort=f"{tag} control", exit=c, n=len(a), avg=a.mean(), wo1=u.mean()))
pd.DataFrame(out).to_csv(os.path.join(R, "reports", "ENCORE_FINAL_2026-12-01.csv"), index=False)
