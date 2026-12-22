#!/usr/bin/env python3
"""HT_GAP_ENTRY (2026-12-21, research only) — block WILLY_HT entries by the futures-vs-spot premium at entry (bands frozen in
reports/HT_GAP_ENTRY_2026-12-21_PREREG.md). Fills: HT_PREMIUM real fills.csv (45) + bt_fills.csv (336, net-exact today's exit); premium cache re-used.
Run: venv/bin/python -I scripts/HT_GAP_ENTRY_2026-12-21.py → reports/HT_GAP_ENTRY_2026-12-21_raw.md"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts")]
D = importlib.import_module("HT_DELAY_2026-12-21")
P = importlib.import_module("HT_PREMIUM_2026-12-21")
MIN, M5 = 60_000, 300_000
RNG = np.random.default_rng(20261221)
BANDS = {"B1 −1.0 < P0 ≤ −0.5 (primary)": (-1.0, -0.5), "B2 P0 ≤ −0.2": (-99, -0.2), "B3 P0 ≤ −1.0": (-99, -1.0)}


def load():
    r = pd.read_csv(os.path.join(R, "reports", "HT_PREMIUM_2026-12-21_data", "fills.csv"))[["block", "pair", "t", "today", "P0"]]
    b = pd.read_csv(os.path.join(R, "reports", "HT_PREMIUM_2026-12-21_data", "bt_fills.csv")).rename(columns={"set": "block"})
    p0 = []
    for x in b.itertuples():
        p = P.prem(x.pair, int(x.t))
        pre = p[p[:, 0] + M5 <= (int(x.t) // MIN) * MIN] if p is not None else np.empty((0, 2))
        p0.append(pre[-1, 1] if len(pre) else np.nan)
    b["P0"] = p0
    d = pd.concat([r, b[["block", "pair", "t", "today", "P0"]]], ignore_index=True)
    d["day"] = pd.to_datetime(d.t, unit="ms").dt.strftime("%Y-%m-%d")
    d["set"] = d.block.map({"master": "REAL master", "batch": "REAL batch", "BT 2025": "BT 2025", "BT 2026": "BT 2026"})
    return d


def inband(d, lo, hi):
    return (d.P0 > lo) & (d.P0 <= hi) if lo > -99 else (d.P0 <= hi)


def g(x):
    return f"{len(x)} · {np.mean(x.today > 0):.0%} · {x.today.mean():+.2f}" if len(x) else "0"


def main():
    d = load()
    W, Lz = d[d.today > 0].today.mean(), abs(d[d.today <= 0].today.mean())
    be = Lz / (W + Lz) * 100
    L = ["# HT_GAP_ENTRY 2026-12-21 — raw (pre-registration: reports/HT_GAP_ENTRY_2026-12-21_PREREG.md)", "",
         f"**N reconcile:** {len(d)} fills · P0 scored {int(d.P0.notna().sum())} · " + " · ".join(f"{s} {int((d.set == s).sum())}" for s in ["REAL master", "REAL batch", "BT 2025", "BT 2026"]),
         f"**HT breakeven WR (all 381, today's exit):** avg win {W:+.2f} · avg loss −{Lz:.2f} → **{be:.1f} %**", ""]
    for name, (lo, hi) in BANDS.items():
        c = d[inband(d, lo, hi)]
        L += [f"## {name}", "", "| set | blocked N · WR · %/fill | kept before → after: N · WR · %/fill | DCR %/day before → after | max DD | worst day | LOO Δ %/fill (kept) |",
              "|---|---|---|---|---|---|---|"]
        for s in ["REAL master", "REAL batch", "BT 2025", "BT 2026"]:
            a = d[d.set == s]
            k = a[~inband(a, lo, hi)]
            z0 = D.dcr(a.t, a.today)
            z1 = D.dcr(a.t, np.where(inband(a, lo, hi), 0.0, a.today))       # blocked = no trade that day (0)
            bl = a[inband(a, lo, hi)]
            loo = [(np.where(inband(a, lo, hi), 0, a.today).sum() - (0 if inband(a.loc[[i]], lo, hi).iloc[0] else a.today[i])) / (len(a) - 1) - a.drop(i).today.mean()
                   for i in a.index] if len(a) > 1 else [0]
            L.append(f"| {s} | {g(bl)} | {g(a)} → {g(k)} | {z0[0]:+.2f} → {z1[0]:+.2f} | {z0[1]:.1f} → {z1[1]:.1f} | {z0[2]:.1f} → {z1[2]:.1f} | "
                     f"{min(loo):+.3f} … {max(loo):+.3f} |")
        # locked bar on the pooled cohort
        days = c.groupby("day").today.agg(["sum", "size"])
        i = RNG.integers(0, len(days), (4000, len(days))) if len(days) else None
        bm = (days["sum"].values[i].sum(1) / days["size"].values[i].sum(1)) if len(days) else np.array([0.0])
        p_neg = np.mean(bm < 0)
        loss = c[c.today < 0]
        tot = -loss.today.sum()
        top_day = (-loss.groupby("day").today.sum()).max() / tot * 100 if tot > 0 else 0
        top_pair = (-loss.groupby("pair").today.sum()).max() / tot * 100 if tot > 0 else 0
        wr = np.mean(c.today > 0) * 100
        per = {s: c[c.set == s].today.mean() if (c.set == s).any() else np.nan for s in ["BT 2025", "BT 2026"]}
        real = c[c.set.str.startswith("REAL")]
        real_ok = (len(real) == 0) or (real.today.mean() <= 0)
        checks = [("① WR < breakeven", wr < be, f"{wr:.0f} % vs {be:.1f} %"), ("② P(avg < 0) ≥ 0.95 (day-clustered)", p_neg >= 0.95, f"{p_neg:.3f} (avg {c.today.mean():+.2f})"),
                  ("③ ≥ 8 windows", days.shape[0] >= 8, f"{days.shape[0]} days"), ("③ no day / pair ≥ 50 % of the loss", max(top_day, top_pair) < 50,
                                                                                     f"top day {top_day:.0f} % · top pair {top_pair:.0f} %"),
                  ("④ N ≥ 15", len(c) >= 15, f"{len(c)}"), ("consistency: BT 2025 avg < 0", per["BT 2025"] < 0, f"{per['BT 2025']:+.2f}"),
                  ("consistency: BT 2026 avg < 0", per["BT 2026"] < 0, f"{per['BT 2026']:+.2f}"),
                  ("consistency: REAL avg ≤ 0", real_ok, f"{len(real)} · {real.today.mean() if len(real) else float('nan'):+.2f}")]
        L += ["", f"**Locked bar, pooled cohort {g(c)}:**", ""] + [f"- {n}: {v} → {'pass' if ok else 'FAIL'}" for n, ok, v in checks]
        L += ["", f"**{name}: {'PASS → observe-only line (bands were seen; operator decides)' if all(ok for _, ok, _ in checks) else 'FAIL → NO CHANGE'}** "
              f"({sum(ok for _, ok, _ in checks)} / {len(checks)})", ""]
        L += ["Blocked real fills: " + ("; ".join(f"{r.set} {r.pair} {r.day} P0 {r.P0:+.2f} → {r.today:+.2f}" for r in real.itertuples()) or "none"), ""]
    out = os.path.join(R, "reports", "HT_GAP_ENTRY_2026-12-21_data")
    os.makedirs(out, exist_ok=True)
    d.to_csv(os.path.join(out, "fills.csv"), index=False)
    open(os.path.join(R, "reports", "HT_GAP_ENTRY_2026-12-21_raw.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
