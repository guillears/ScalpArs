#!/usr/bin/env python3
"""HT_OIFALL_DEEP (2026-12-21, research only) — stress test of the HT_GAP_PATH screen pick #1, frozen as found (never re-fit):
  sell at the first 5m close with the trade ≥ +1 % net AND open interest down ≥ 0.10 % over 30 min AND the top-trader long/short position ratio not up over 30 min.
Reads reports/HT_GAP_PATH_2026-12-21_data/points.csv (no fetch). Exploratory: a screen pick (1 of 801, below the family null) — any line = observe-only.
Run: venv/bin/python -I scripts/HT_OIFALL_DEEP_2026-12-21.py → reports/HT_OIFALL_DEEP_2026-12-21_raw.md"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts")]
D = importlib.import_module("HT_DELAY_2026-12-21")
RNG = np.random.default_rng(20261221)
OI_CUT, TOP_CUT = -0.10, -0.00          # frozen: the screen's DESIGN thresholds as printed (dOI30 ≤ −0.10 ∧ dtop30 ≤ −0.00)
MOTIV = {("EDENUSDT", "2026-12-21"), ("OUSDT", "2026-12-16")}


def load():
    p = pd.read_csv(os.path.join(R, "reports", "HT_GAP_PATH_2026-12-21_data", "points.csv"))
    p["day"] = pd.to_datetime(p.t, unit="ms").dt.strftime("%Y-%m-%d")
    p["motiv"] = [(a, b) in MOTIV for a, b in zip(p.pair, p.day)]
    p["grp"] = np.where(p.motiv, "motivating", p.block.map({"BT 2025": "BT 2025", "BT 2026": "BT 2026", "master": "REAL master", "batch": "REAL batch"}))
    # every fill (a fill that closed before its first 5m close has no decision point → Δ 0, but it counts in N / %/day)
    r = pd.read_csv(os.path.join(R, "reports", "HT_PREMIUM_2026-12-21_data", "fills.csv"))[["block", "pair", "t", "today", "today_k"]]
    b = pd.read_csv(os.path.join(R, "reports", "HT_PREMIUM_2026-12-21_data", "bt_fills.csv")).rename(columns={"set": "block"})[["block", "pair", "t", "today", "today_k"]]
    fills = pd.concat([r, b], ignore_index=True)
    fills["day"] = pd.to_datetime(fills.t, unit="ms").dt.strftime("%Y-%m-%d")
    mo = [(a, d) in MOTIV for a, d in zip(fills.pair, fills.day)]
    fills["grp"] = np.where(mo, "motivating", fills.block.map({"BT 2025": "BT 2025", "BT 2026": "BT 2026", "master": "REAL master", "batch": "REAL batch"}))
    fills = fills[["grp", "pair", "t", "today", "today_k", "day"]]
    return p, fills


def apply(p, fills, cond):
    """per fill: Δ (sell at the first eligible point meeting cond, else 0), fired, fire minute, net at fire."""
    e = p[(p.netnow >= 1.0) & cond(p)].sort_values("j").groupby(["grp", "pair", "t"], as_index=False).first()
    f = fills.merge(e[["grp", "pair", "t", "sell", "j", "netnow"]], on=["grp", "pair", "t"], how="left")
    f["fired"] = f.sell.notna()
    f["rule"] = np.where(f.fired, f.sell, f.today)
    f["dl"] = f.rule - f.today
    return f


def boot_lo(g, q=5):
    s = g.groupby("day").dl.sum().values
    n = g.groupby("day").size().values
    i = RNG.integers(0, len(s), (4000, len(s)))
    return np.percentile(s[i].sum(1) / n[i].sum(1), q)


def row(name, g, k=3):
    if not len(g):
        return f"| {name} | 0 |" + " |" * 11
    z0, z1 = D.dcr(g.t, g.today), D.dcr(g.t, g.rule)
    fz = g[g.fired]
    sv, ct = fz[fz.today_k == "STOP"], fz[fz.today_k == "TP"]
    loo = [g.dl.drop(i).mean() for i in g.index] if len(g) > 1 else [0]
    return (f"| {name} | {len(g)} | {g.today.mean():+.2f} → {g.rule.mean():+.2f} | {g.dl.mean():+.3f} | {np.sort(g.dl.values)[:-k].mean():+.3f} | "
            f"{min(loo):+.3f} … {max(loo):+.3f} | {boot_lo(g):+.3f} | {len(fz)} ({fz.day.nunique()} d) | {len(sv)} ({sv.dl.sum():+.1f}) | {len(ct)} ({ct.dl.sum():+.1f}) | "
            f"{z0[0]:+.2f} → {z1[0]:+.2f} | {z0[1]:.1f} → {z1[1]:.1f} |")


HDR = ["| set | N | %/fill today → rule | Δ /fill | Δ w/o best 3 | LOO Δ | day-boot 5th pct | fires | stops saved (Σ) | TPs cut (Σ) | %/day | max DD |",
       "|---|---|---|---|---|---|---|---|---|---|---|---|"]


def main():
    p, fills = load()
    cond = lambda d: (d.dOI30 <= OI_CUT) & (d.dtop30 <= TOP_CUT)
    f = apply(p, fills, cond)
    L = ["# HT_OIFALL_DEEP 2026-12-21 — raw (frozen screen pick #1; exploratory)", "",
         f"Rule: net ≥ +1 % ∧ OI 30 min ≤ {OI_CUT} % ∧ top-trader ratio 30 min ≤ {TOP_CUT} → sell (taker + 0.10 slip). Fills {len(fills)} (with ≥ 1 decision point {p.groupby(["grp","pair","t"]).ngroups}) · decision points {len(p)}.", "",
         "## 1 · Per set", ""] + HDR
    for gname in ["BT 2025", "BT 2026", "REAL master", "REAL batch", "motivating"]:
        L.append(row(gname, f[f.grp == gname]))
    L.append(row("BT all", f[f.grp.str.startswith("BT")]))
    L.append(row("REAL all (ex motivating)", f[f.grp.str.startswith("REAL")], k=1))
    L.append(row("everything", f))
    # half-years
    bt = f[f.grp.str.startswith("BT")].copy()
    bt["half"] = pd.to_datetime(bt.t, unit="ms").dt.year.astype(str) + np.where(pd.to_datetime(bt.t, unit="ms").dt.month <= 6, "-H1", "-H2")
    L += ["", "## 2 · Backtest by half-year", ""] + HDR + [row(h, g) for h, g in bt.groupby("half")]
    # dose-response, each dimension alone and together (frozen family, shown)
    L += ["", "## 3 · Dose-response (Δ %/fill: BT 2025 · BT 2026 · REAL all, fires BT / real)", "",
          "| OI 30 min ≤ | top-trader 30 min ≤ | BT 2025 | BT 2026 | REAL | fires BT | fires REAL |", "|---|---|---|---|---|---|---|"]
    for oc in (0.0, -0.10, -0.5, -1.0, -2.0, None):
        for tc in (None, 0.0, -0.02, -0.05):
            if oc is None and tc is None:
                continue
            cnd = (lambda d, oc=oc, tc=tc: (d.dOI30 <= oc if oc is not None else True) & (d.dtop30 <= tc if tc is not None else True))
            g = apply(p, fills, cnd)
            a = [g[g.grp == s].dl.mean() for s in ("BT 2025", "BT 2026")] + [g[g.grp.str.startswith("REAL")].dl.mean()]
            L.append(f"| {oc if oc is not None else 'any'} | {tc if tc is not None else 'any'} | {a[0]:+.3f} | {a[1]:+.3f} | {a[2]:+.3f} | "
                     f"{int(g[g.grp.str.startswith('BT')].fired.sum())} | {int(g[g.grp.str.startswith('REAL')].fired.sum())} |")
    # what the fires look like
    fz = f[f.fired]
    L += ["", "## 4 · The fires", "",
          f"All sets: {len(fz)} fires · median minute {fz.j.median():.0f} · median net at the sell {fz.netnow.median():+.2f} % · "
          f"today's outcome {fz.today_k.value_counts().to_dict()}", "",
          "| today's outcome of the fired trade | N | today %/fill | rule %/fill | Δ |", "|---|---|---|---|---|"]
    for k_, g in fz.groupby("today_k"):
        L.append(f"| {k_} | {len(g)} | {g.today.mean():+.2f} | {g.rule.mean():+.2f} | {g.dl.mean():+.2f} |")
    L += ["", "By net at the sell (all sets): " + " · ".join(
        f"{b}: {len(g)} · Δ {g.dl.mean():+.2f}" for b, g in fz.groupby(pd.cut(fz.netnow, [1, 2, 3, 4, 6.1], labels=["+1…2", "+2…3", "+3…4", "+4…6"]), observed=False)), ""]
    L += ["Real fires: " + "; ".join(f"{r.grp} {r.pair} {r.day} min {int(r.j)} at {r.netnow:+.2f} · today {r.today_k} {r.today:+.2f} → {r.rule:+.2f}"
                                    for r in fz[~fz.grp.str.startswith("BT")].itertuples()), ""]
    # matched placebo: sell at a RANDOM eligible point (net ≥ +1) in the same fired fills — is it the signal or just 'sell early when up'?
    el = p[p.netnow >= 1.0]
    keys = set(zip(fz.grp, fz.pair, fz.t))
    sub = el[[k in keys for k in zip(el.grp, el.pair, el.t)]]
    plc = []
    for _ in range(500):
        s = sub.groupby(["grp", "pair", "t"]).sample(1, random_state=int(RNG.integers(1e9)))
        m = fz.merge(s[["grp", "pair", "t", "sell"]], on=["grp", "pair", "t"], suffixes=("", "_r"))
        plc.append((m.sell_r - m.today).mean())
    real_fire_dl = fz.dl.mean()
    L += ["## 5 · Placebo — same fired trades, sell at a random moment while ≥ +1 % up (500 draws)", "",
          f"signal Δ on fired trades {real_fire_dl:+.2f} vs random-moment Δ median {np.median(plc):+.2f} (5–95 % {np.percentile(plc, 5):+.2f} … {np.percentile(plc, 95):+.2f}) · "
          f"share of random draws ≥ the signal {np.mean(np.array(plc) >= real_fire_dl):.2f}", ""]
    # any-trade placebo: sell at the first eligible point ≥ +1 % (no condition) — 'just take profit at +1'
    g1 = apply(p, fills, lambda d: d.netnow >= 1.0)
    L += ["'Sell as soon as ≥ +1 % at a 5m close' (no OI / top condition): " + " · ".join(
        f"{s} {g1[g1.grp == s].dl.mean():+.3f}" for s in ("BT 2025", "BT 2026", "REAL master", "REAL batch")), ""]
    out = os.path.join(R, "reports", "HT_OIFALL_DEEP_2026-12-21_data")
    os.makedirs(out, exist_ok=True)
    f.to_csv(os.path.join(out, "fills.csv"), index=False)
    open(os.path.join(R, "reports", "HT_OIFALL_DEEP_2026-12-21_raw.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
