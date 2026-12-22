#!/usr/bin/env python3
"""DIST_EXIT_REVIEW (2026-12-22, research only) — the DL 792 DIST trail vs the old Exit B vs WILLY's exit on every kept DIST fill of the current
batch (11-19 → 12-21), the KAT 12-21 pair walked on Exit B, and the KAT1 vs KAT2 entry differences read across every DIST fill (Exit B outcome).
Operator 12-22: "Explain me what is this joke, in this new exit of DIST, +0.06% and +0.08%?" · "how would KATUSDT ended on the first trade with
previous exit?" · "evaluate entry conditions of first trade and second trade … then with those difference evaluate all winners vs loosers".
Machinery re-used unchanged: scripts/SHORT_WILLY_EXIT_2026-12-19.py batch() (today's-filter set, 1m paths, net-exact walks: base = Exit B,
M_TRAIL = the live trail arm +0.40 / 1 × ATR / +0.10 floor, W_EXACT = WILLY's exit). Backtest side of the entry read:
scripts/DIST_EMA_REBUILD_2026-12-22.py.
Run: venv/bin/python -I scripts/DIST_EXIT_REVIEW_2026-12-22.py <orders export> → reports/DIST_EXIT_REVIEW_2026-12-22_raw.md + _data/dist_batch.pkl"""
import importlib.util
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(HERE)
for p in (HERE, R):
    p in sys.path or sys.path.insert(0, p)
OUT = os.path.join(R, "reports", "DIST_EXIT_REVIEW_2026-12-22_data")
B = .24375
D0, D1 = pd.Timestamp("2026-11-19"), pd.Timestamp("2026-12-21")


def risk(g, col, X):
    """(review) every calendar day, each fill on its CLOSE day (the walk's exit ms: x_base for Exit B, <col>|x for the others)."""
    days = pd.date_range(D0, D1, freq="D")
    xc = "x_base" if col == "base" else col + "|x"
    r = pd.Series(g[col].values * X / 100, index=pd.to_datetime(g[xc].astype("int64"), unit="ms").dt.floor("D")).groupby(level=0).sum().reindex(days, fill_value=0.0)
    e = np.r_[1.0, (1 + r.values).cumprod()]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100


def main(exp):
    sp = importlib.util.spec_from_file_location("swe", os.path.join(HERE, "SHORT_WILLY_EXIT_2026-12-19.py"))
    M = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(M)
    d, _ = M.batch(exp)
    d = d[d.s == "DISTRIBUTION_SHORT"].copy()
    os.makedirs(OUT, exist_ok=True)
    d.to_pickle(os.path.join(OUT, "dist_batch.pkl"))
    L = ["# DIST_EXIT_REVIEW 2026-12-22 — raw", "",
         f"N {len(d)} kept DIST fills · parity Exit B walk vs booked (pre-trail fills) {(d.base - d.booked)[d.o < '2026-12-19 18:00'].mean():+.2f} %/fill", "",
         "## Exits on the same fills", "", "| exit | size | %/fill | WR | %/day | max DD | worst day | exit kinds |", "|---|---|---|---|---|---|---|---|"]
    for lab, g in (("all", d), ("pre-trail 27", d[d.o < "2026-12-19 18:00"])):
        for col, X, n in (("base", .5 * B * 5, "Exit B @ 0.5 × 5×"), ("base", .75 * B * 8, "Exit B @ 0.75 × 8×"),
                          ("M_TRAIL", .75 * B * 8, "trail (1m replica) @ 0.75 × 8× (today)"), ("W_EXACT", .75 * B * 8, "WILLY @ 0.75 × 8×")):
            z = risk(g, col, X)
            k = g.k if col == "base" else g[col + "|k"]
            L.append(f"| {lab}: {n.split(' @')[0]} | {n.split('@ ')[1]} | {g[col].mean():+.2f} | {np.mean(g[col] > 0):.0%} | {z[0]:+.3f} | {z[1]:.1f} | {z[2]:.1f} | {k.value_counts().to_dict()} |")
    fl = int(((d["M_TRAIL|k"] == "TRAIL") & (d.M_TRAIL <= 0.15)).sum())
    L += ["", f"Trail exits at the +0.10 floor (≤ +0.15): {fl} of {len(d)} · entry ATR % median {d.atr.median():.2f} (quartiles "
          f"{d.atr.quantile(.25):.2f} … {d.atr.quantile(.75):.2f}) — with ATR ≫ the best gain the line max(best − 1 × ATR, +0.10) is the floor", ""]
    # KAT 12-21 on Exit B
    o = pd.read_csv(exp, low_memory=False)
    k = o[(o.pair == "KATUSDT") & (o.entry_strategy == "DISTRIBUTION_SHORT")].sort_values("opened_at")
    L += ["## KATUSDT 12-21 on Exit B (1m futures path)", ""]
    for q in k.itertuples():
        E, tp, sl = float(q.entry_price), float(q.entry_dist_tp_pct), float(q.entry_dist_sl_pct)
        te = int(pd.Timestamp(str(q.opened_at)[:19], tz="UTC").value // 10**6)
        u = f"https://fapi.binance.com/fapi/v1/klines?symbol=KATUSDT&interval=1m&startTime={te // 60000 * 60000}&limit=1440"
        b = np.array(json.loads(urllib.request.urlopen(u, timeout=20).read()), dtype=float)
        tpp, slp = E * (1 - tp / 100), E * (1 + sl / 100)
        ht = int(np.argmax(b[:, 3] <= tpp)) if (b[:, 3] <= tpp).any() else None
        hs = int(np.argmax(b[:, 2] >= slp)) if (b[:, 2] >= slp).any() else None
        j = ht if ht is not None else len(b) - 1
        L.append(f"- {q.opened_at}: entry {E:.7g} · TP −{tp:g} % → {tpp:.6g} · stop +{sl:.2f} % → {slp:.6g} · trail booked {q.pnl_percentage:+.2f} % "
                 f"({q.close_reason}) · Exit B: TP at {pd.Timestamp(int(b[ht, 0]), unit='ms'):%H:%M} UTC" if ht is not None else "")
        L.append(f"  first stop touch {'never' if hs is None or (ht is not None and hs > ht) else pd.Timestamp(int(b[hs, 0]), unit='ms')} · "
                 f"worst move against before the TP {(b[:j + 1, 2].max() / E - 1) * 100:+.2f} %")
    # KAT1 vs KAT2 differences read across every fill (Exit B outcome)
    m = d.merge(o.assign(o=pd.to_datetime(o.opened_at))[o.entry_strategy == "DISTRIBUTION_SHORT"], on=["pair", "o"], how="left")
    m["W"] = m.base > 0
    num = lambda c: pd.to_numeric(m[c], errors="coerce")
    m["di_spread"] = num("entry_pos_di") - num("entry_neg_di")
    L += ["", "## KAT1 vs KAT2 entry differences, read across every DIST fill (Exit B outcome)", "",
          "| variable | KAT1 | KAT2 | winners median | losers median | AUC (higher = winner) |", "|---|---|---|---|---|---|"]
    kk = m[m.pair == "KATUSDT"].sort_values("o")
    for v in ["entry_dist_from_ema13_pct", "entry_price_vs_ema5_pct", "entry_adx_delta", "entry_rsi", "di_spread", "entry_neg_di", "entry_range_position"]:
        x = num(v) if v != "di_spread" else m[v]
        ok = x.notna()
        rk = x[ok].rank()
        y = m.W[ok]
        n1, n0 = y.sum(), (~y).sum()
        auc = (rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        kv = (kk[v] if v == "di_spread" else pd.to_numeric(kk[v], errors="coerce")).tolist()
        L.append(f"| {v} | {kv[0]:+.2f} | {kv[1]:+.2f} | {x[m.W].median():+.2f} | {x[~m.W].median():+.2f} | {auc:.2f} |")
    f = lambda g: f"{len(g)} · {np.mean(g.base > 0):.0%} · {g.base.mean():+.2f}"
    L += ["", "| split (sign / natural line) | yes | no |", "|---|---|---|"]
    for name, mask in (("price above EMA13", num("entry_dist_from_ema13_pct") > 0), ("price above EMA5 ∧ ADX rising",
                       (num("entry_price_vs_ema5_pct") > 0) & (num("entry_adx_delta") > 0)), ("RSI 5m ≥ 70", num("entry_rsi") >= 70)):
        L.append(f"| {name} | {f(m[mask])} | {f(m[~mask])} |")
    open(os.path.join(R, "reports", "DIST_EXIT_REVIEW_2026-12-22_raw.md"), "w").write("\n".join(x for x in L if x is not None) + "\n")
    print("\n".join(x for x in L if x is not None))


if __name__ == "__main__":
    main(sys.argv[1])
