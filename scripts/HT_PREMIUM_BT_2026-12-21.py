#!/usr/bin/env python3
"""HT_PREMIUM backtest step (2026-12-21, research only) — the post-hoc lead frozen as is: sell at the first 5m premium close ≤ (entry premium − 0.30 pts)
while the trade is ≥ +1 % net up; today's exit otherwise (TP +6 / −4 / 24 h). 336 crash-kept HT backtest fills (HT_DELAY set) never used to pick it.
Bar frozen in reports/HT_PREMIUM_2026-12-21_PREREG.md: Δ > 0 in BT 2025 AND BT 2026, pooled Δ > 0 without the best 3, day-block 95 % lower bound > 0.
Run: venv/bin/python -I scripts/HT_PREMIUM_BT_2026-12-21.py → reports/HT_PREMIUM_BT_2026-12-21_raw.md"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts")]
D = importlib.import_module("HT_DELAY_2026-12-21")
W = importlib.import_module("HT_WILLY_EXIT_2026-12-21")
P = importlib.import_module("HT_PREMIUM_2026-12-21")
MIN = D.MIN


def main():
    f = pd.read_csv(os.path.join(R, "reports", "HT_DELAY_2026-12-21_data", "fills.csv"))
    f = f[f.set.str.startswith("BT")]
    rows, miss = [], []
    for r in f.itertuples():
        m0 = (int(r.t) // MIN) * MIN
        k = D.fetch(r.pair, m0)
        p = P.prem(r.pair, int(r.t))
        if k is None or len(k) < 100 or int(k[0, 0]) != m0 or p is None or len(p) < 30:
            miss.append(r.pair)
            continue
        e = float(k[0, 1])
        today = W.walk(k, e, W.HT_TP, W.HT_HOLD)
        rule = P.walk_prem(k, e, p, int(r.t), None, -0.30, True)
        rows.append(dict(set=r.set, pair=r.pair, t=int(r.t), today=today[0], today_k=today[1], rule=rule[0], rule_k=rule[1], fire_min=rule[2],
                         d0_ref=r.D0))
    d = pd.DataFrame(rows).dropna(subset=["today", "rule"])
    d["dl"] = d.rule - d.today
    L = ["# HT_PREMIUM backtest step 2026-12-21 — raw (frozen rule + bar: reports/HT_PREMIUM_2026-12-21_PREREG.md, report HT_PREMIUM_2026-12-21.md)", "",
         f"**N reconcile:** BT fills {len(f)} → priced {len(d)} (2025 {int((d.set == 'BT 2025').sum())} · 2026 {int((d.set == 'BT 2026').sum())}); "
         f"no premium / price data {len(miss)}: {sorted(set(miss))[:20]}",
         f"**Parity (net-exact today walk vs the HT_DELAY D0 walk):** same sign {(np.sign(d.today) == np.sign(d.d0_ref)).mean():.0%} · mean gap {np.mean(d.today - d.d0_ref):+.2f}", "",
         "| set | N | today %/fill | rule %/fill | Δ /fill | fires | stops saved (Σ Δ) | TPs cut (Σ Δ) | other fires (Σ Δ) | DCR today → rule | max DD | worst day |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    legs = {}
    for s in ["BT 2025", "BT 2026", "BT all"]:
        g = d if s == "BT all" else d[d.set == s]
        fz = g[g.rule_k == "PREM"]
        sv, ct = fz[fz.today_k == "STOP"], fz[fz.today_k == "TP"]
        ot = fz[~fz.today_k.isin(["STOP", "TP"])]
        z0, z1 = D.dcr(g.t, g.today), D.dcr(g.t, g.rule)
        legs[s] = g.dl.mean()
        L.append(f"| {s} | {len(g)} | {g.today.mean():+.2f} | {g.rule.mean():+.2f} | {g.dl.mean():+.3f} | {len(fz)} | {len(sv)} ({sv.dl.sum():+.1f}) | "
                 f"{len(ct)} ({ct.dl.sum():+.1f}) | {len(ot)} ({ot.dl.sum():+.1f}) | {z0[0]:+.3f} → {z1[0]:+.3f} | {z0[1]:.1f} → {z1[1]:.1f} | {z0[2]:.1f} → {z1[2]:.1f} |")
    wo3 = np.sort(d.dl.values)[:-3].mean()
    lo = D.boot_lo(d.t, d.dl)
    checks = [("Δ BT 2025 > 0", legs["BT 2025"] > 0, legs["BT 2025"]), ("Δ BT 2026 > 0", legs["BT 2026"] > 0, legs["BT 2026"]),
              ("pooled w/o best 3 > 0", wo3 > 0, wo3), ("day-block 95 % lower > 0", lo > 0, lo)]
    L += ["", "**Frozen bar:**", ""] + [f"- {n}: {v:+.3f} → {'pass' if ok else 'FAIL'}" for n, ok, v in checks]
    L += ["", f"**Verdict: {'CANDIDATE (operator decides; observe-first per the locked rules)' if all(ok for _, ok, _ in checks) else 'NO CHANGE'}** "
          f"({sum(ok for _, ok, _ in checks)} / {len(checks)})", ""]
    fz = d[d.rule_k == "PREM"]
    L += [f"Fires: {len(fz)} on {fz.t.map(lambda x: pd.Timestamp(x, unit='ms').date()).nunique()} days · median fire minute {fz.fire_min.median():.0f} · "
          f"fired trades: today {fz.today.mean():+.2f} → rule {fz.rule.mean():+.2f} %/fill; today's outcome of fired trades {fz.today_k.value_counts().to_dict()}", ""]
    out = os.path.join(R, "reports", "HT_PREMIUM_2026-12-21_data")
    os.makedirs(out, exist_ok=True)
    d.to_csv(os.path.join(out, "bt_fills.csv"), index=False)
    open(os.path.join(R, "reports", "HT_PREMIUM_BT_2026-12-21_raw.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
