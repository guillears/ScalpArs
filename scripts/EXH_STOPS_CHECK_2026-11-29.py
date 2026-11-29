#!/usr/bin/env python3
"""EXH_STOPS_CHECK_2026-11-29 — audit of 'stops per day by EXH size': filters re-verified on the pool, then PAIR_HELD by an open DIST and the book's slot limit applied (research only)."""
import os, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DAY = 86_400_000; nt = lambda i: .24375 * i * 5
B = pd.read_pickle(os.path.join(R, "reports/BATCH28_REVIEW_2026-11-27_data/runner_bt_exh_1129.pkl")); W = pd.read_csv(os.path.join(R, "reports/EXH_AFTER_DIST_2026-11-29_rows.csv"))[["pair", "entry_ms", "st"]]
B = B.merge(W, on=["pair", "entry_ms"], how="left", validate="1:1").sort_values("entry_ms").reset_index(drop=True)
print("bear>80:", (B.bear > 80).sum(), "bear missing:", B.bear.isna().sum(), "hrs<0.5:", (B.hrs < .5).sum(), "PAIR_HELD by DIST:", (B.st == "OPEN").sum(), "span", pd.to_datetime(B.entry_ms.min(), unit="ms"), pd.to_datetime(B.entry_ms.max(), unit="ms"))
def slots(D, n):
    op, keep = [], []
    for e, x in zip(D.entry_ms, D.xm):
        op = [q for q in op if q > e]; ok = len(op) < n; keep.append(ok)
        if ok: op.append(x)
    return D[np.array(keep)]
def rep(D, lbl):
    D = D.assign(day=D.xm // DAY); st = D[D.net < -2].groupby("day").size(); r = D.groupby("day").net.sum(); ev = sorted([(e, 1) for e in D.entry_ms] + [(x, -1) for x in D.xm], key=lambda q: (q[0], q[1])); c = m = 0
    for _, s in ev: c += s; m = max(m, c)
    cal = pd.Series(0., index=np.arange(D.day.min(), D.day.max() + 1)).add(r, fill_value=0)
    print(f"\n{lbl}: {len(D)} · {(D.net>0).mean():.0%} · {D.net.mean():+.2f} · max concurrent {m} · days {len(cal)} (traded {len(r)}) · stops/day max {st.max()} · days with ≥5 stops {(st>=5).sum()} ≥4 {(st>=4).sum()} ≥3 {(st>=3).sum()}")
    for s in (.35, .5, .75):
        q = cal * nt(s); e = np.r_[1, np.cumprod(1 + q / 100)]; print(f"   EXH {s}: DCR {(e[-1]**(1/len(q))-1)*100:+.2f} · DD {(e/np.maximum.accumulate(e)-1).min()*100:.1f} · worst day {q.min():.1f} · days < −10 %: {(q < -10).sum()} · < −20 %: {(q < -20).sum()}")
rep(B, "A shown before (filters on, no book limits)"); H = B[B.st != "OPEN"]; rep(H, "B + coin held by an open DIST refused")
for n in (10, 6, 4, 3): rep(slots(H, n), f"C{n}: B + at most {n} EXH open")
for lab, q in (("2024-H2", ("2024-07", "2025-01")), ("2025-H1", ("2025-01", "2025-07")), ("2025-H2", ("2025-07", "2026-01")), ("2026-H1", ("2026-01", "2026-07")), ("2026-H2", ("2026-07", "2026-12"))):
    z = H[(H.entry_ms >= pd.Timestamp(q[0] + "-01").value // 10**6) & (H.entry_ms < pd.Timestamp(q[1] + "-01").value // 10**6)].assign(day=lambda x: x.xm // DAY); st = z[z.net < -2].groupby("day").size(); print(lab, len(z), "stops/day max", st.max(), "days ≥5", (st >= 5).sum())
