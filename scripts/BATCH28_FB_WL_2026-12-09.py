#!/usr/bin/env python3
"""B28 review — FLATBASE winners vs losers on TODAY's stack (research only). Cohort = master kept on today's filters
(reports/KEPT_LIST_FLATBASE_2026-11-21.csv, MASTER block, all at today's exit) + B28 fills kept by BATCH28_TODAY_STACK (today's exit).
Every numeric entry_* column with ≥ 80 % coverage: median split and sign split → WR / avg each side; within-B28 (the only cohort with losers)
and pooled; a shuffle null (1,000 label permutations inside B28) for the best |WR gap| over every test. Coverage + blind spots printed first."""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False)
kl = pd.read_csv(os.path.join(R, "reports", "KEPT_LIST_FLATBASE_2026-11-21.csv")); kl = kl[kl.block == "MASTER"]
m["k"] = m.opened_at.astype(str).str[:19]
M = m[(m.entry_strategy == "FLATBASE_SHORT")].merge(kl[["pair", "k"]], on=["pair", "k"]).drop_duplicates(["pair", "k"])
M["net"] = pd.to_numeric(M.stack_pct, errors="coerce"); M["src"] = "master"
o = pd.read_csv(os.path.join(R, "reports", "BASELINE28_batch1117-1209_orders.csv"), low_memory=False); o["k"] = o.opened_at.str[:19]
T = pd.read_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "today_stack.csv")); T = T[(T.s == "FLATBASE_SHORT") & T.blk.isna()]
T["k"] = pd.to_datetime(T.op, format="mixed").dt.strftime("%Y-%m-%dT%H:%M:%S")
B = o.merge(T[["pair", "k", "net"]], on=["pair", "k"]); B["src"] = "B28"
A = pd.concat([M, B], ignore_index=True); A["W"] = A.net > 0
print(f"cohort: master {len(M)} ({int(M.W.sum()) if 'W' in M else (M.net>0).sum()} W) · B28 {len(B)} ({int((B.net>0).sum())} W)")
cols = [c for c in A.columns if c.startswith("entry_") and pd.to_numeric(A[c], errors="coerce").notna().mean() >= 0.8 and pd.to_numeric(A[c], errors="coerce").nunique() > 2]
blind = [c for c in A.columns if c.startswith("entry_") and 0 < pd.to_numeric(A[c], errors="coerce").notna().mean() < 0.8]
print(f"tested columns {len(cols)} · blind spots (< 80 % coverage) {len(blind)}: {', '.join(c[6:] for c in blind[:40])}{' …' if len(blind) > 40 else ''}")
def tests(D):
    out = []
    for c in cols:
        x = pd.to_numeric(D[c], errors="coerce"); ok = x.notna()
        if ok.sum() < 8: continue
        for kind, cut in (("median", x[ok].median()), ("sign", 0.0)):
            hi = ok & (x > cut); lo = ok & (x <= cut)
            if hi.sum() < 3 or lo.sum() < 3: continue
            out.append(dict(col=c[6:], kind=kind, cut=round(float(cut), 4), n_hi=int(hi.sum()), wr_hi=D.W[hi].mean(), avg_hi=D.net[hi].mean(),
                            n_lo=int(lo.sum()), wr_lo=D.W[lo].mean(), avg_lo=D.net[lo].mean(), gap=D.W[hi].mean() - D.W[lo].mean()))
    return pd.DataFrame(out)
Bt = tests(B.assign(W=B.net > 0)); At = tests(A)
rng = np.random.default_rng(1209); null = []
for _ in range(1000):
    s = B.assign(W=rng.permutation((B.net > 0).values)); t = tests(s); null.append(t.gap.abs().max() if len(t) else 0)
best = Bt.gap.abs().max(); p = (np.array(null) >= best - 1e-12).mean()
print(f"within-B28: {len(Bt)} tests · best |WR gap| {best:.2f} · shuffle p (max over all tests) {p:.2f}")
Bt["abs"] = Bt.gap.abs(); top = Bt.sort_values("abs", ascending=False).head(12)
pd.set_option("display.width", 250); print(top.round(2).to_string(index=False))
print("\npooled (master all winners → mostly a master-vs-batch read):"); At["abs"] = At.gap.abs(); print(At.sort_values("abs", ascending=False).head(8).round(2).to_string(index=False))
A.to_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "fb_cohort.csv"), index=False)
