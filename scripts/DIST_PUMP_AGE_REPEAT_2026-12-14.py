#!/usr/bin/env python3
"""DIST — pump age at entry (H1) + first vs repeat signal on the same pump (H2). Pre-registration: reports/DIST_PUMP_AGE_REPEAT_2026-12-14_PREREG.md.
Research only. Usage: venv/bin/python -I scripts/DIST_PUMP_AGE_REPEAT_2026-12-14.py [orders export] → reports/DIST_PUMP_AGE_REPEAT_2026-12-14.md"""
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DAY = 86_400_000
X = 0.5 * 0.24375 * 5
HOLD0 = pd.Timestamp("2025-07-01")
MD = []


def say(s=""):
    print(s); MD.append(s)


def nwa(x):
    x = np.asarray(x, float)
    return f"{len(x)} · {(x > 0).mean():.0%} · {x.mean():+.2f}" if len(x) else "0"


def dcr(net, day, d0, d1):
    days = pd.date_range(d0, d1)
    r = pd.Series(np.asarray(net, float) * X / 100).groupby(pd.to_datetime(pd.Series(list(day))).dt.normalize().values).sum()
    r = r.reindex(days).fillna(0.0)
    e = np.r_[1.0, (1 + r).cumprod().values]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100


def boot(z, net, day, B=4000, seed=14):
    """day-block bootstrap of the zone mean and of zone − rest."""
    df = pd.DataFrame(dict(z=z, x=net, d=day))
    g = df.groupby(["d", "z"]).x.agg(["sum", "size"]).unstack(fill_value=0)
    S, N = g["sum"].reindex(columns=[False, True], fill_value=0).values, g["size"].reindex(columns=[False, True], fill_value=0).values
    rng = np.random.default_rng(seed); zm, dd = [], []
    for _ in range(B):
        i = rng.integers(0, len(S), len(S)); s, n = S[i].sum(0), N[i].sum(0)
        if n[1] and n[0]:
            zm.append(s[1] / n[1]); dd.append(s[1] / n[1] - s[0] / n[0])
    return np.percentile(zm, [1.25, 98.75]), np.percentile(dd, [1.25, 98.75])


def main(exp):
    b = pd.read_csv(os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data", "dist_backtest.csv"))
    t = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False)
    t = t.sort_values("entry_ms")
    t["attempt"] = t.groupby(["pair", "spike_ms"]).cumcount() + 1
    t = t.drop_duplicates(["pair", "entry_ms"])[["pair", "entry_ms", "hrs_since_spike", "spike_ms", "attempt"]]
    b = b.merge(t, on=["pair", "entry_ms"], how="left")
    b["d"] = pd.to_datetime(b.entry_ms, unit="ms"); b["day"] = b.d.dt.normalize()
    b["hy"] = b.d.dt.year.astype(str) + "-H" + np.where(b.d.dt.month <= 6, "1", "2")
    w, l_ = b.net[b.net > 0].mean(), -b.net[b.net <= 0].mean(); BE = l_ / (w + l_)
    say("# DIST — pump age at entry + first vs repeat on the same pump (2026-12-14)\n")
    say("Research only, no bot change. Pre-registration: `reports/DIST_PUMP_AGE_REPEAT_2026-12-14_PREREG.md`. Script: `scripts/DIST_PUMP_AGE_REPEAT_2026-12-14.py`.\n")
    say(f"Backtest kept on today's stack: {nwa(b.net)} · breakeven WR {BE:.1%} · coverage: age {b.hrs_since_spike.notna().mean():.1%}, attempt {b.attempt.notna().mean():.1%}\n")

    # ── real batch
    o = pd.read_csv(exp, low_memory=False)
    r = o[(o.entry_strategy == "DISTRIBUTION_SHORT") & (o.status == "CLOSED")].copy()
    P = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"))
    bl = P[(P.s == "DISTRIBUTION_SHORT") & (P.blk.fillna("") != "")]
    bk = set(zip(bl.pair, bl.o.astype(str).str[:16]))
    r = r[[(p, x.replace("T", " ")[:16]) not in bk for p, x in zip(r.pair, r.opened_at)]].copy()
    r["net"] = pd.to_numeric(r.pnl_percentage, errors="coerce")
    r["age"] = pd.to_numeric(r.entry_frenzy_hours, errors="coerce")
    r = r.sort_values("opened_at")
    r["attempt"] = r.groupby(["pair", r.entry_frenzy_spike_at.astype(str)]).cumcount() + 1
    r["cl"] = pd.to_datetime(r.closed_at.str[:19])
    say(f"Real batch kept: {nwa(r.net)} · age coverage {r.age.notna().mean():.0%} · spike stamp coverage {r.entry_frenzy_spike_at.notna().mean():.0%}\n")

    tests = [("H1 pump age", "hrs_since_spike", "age", lambda v: v > 24, "> 24 h", [("< 6 h", lambda v: v < 6), ("6–24 h", lambda v: (v >= 6) & (v <= 24)), ("> 24 h", lambda v: v > 24)]),
             ("H2 first vs repeat", "attempt", "attempt", lambda v: v >= 2, "attempt ≥ 2", [("first", lambda v: v == 1), ("repeat ≥ 2", lambda v: v >= 2)])]
    for name, cb, cr, zf, zl, buckets in tests:
        say(f"## {name} — predicted worse side: {zl}\n")
        rows = []
        for lab, f in buckets:
            m = f(b[cb]).fillna(False).values; mr = f(r[cr]).fillna(False).values
            rows.append({"bucket": lab, "backtest ALL": nwa(b.net[m]), "DESIGN < 2025-07": nwa(b.net[m & (b.d < HOLD0).values]),
                         "HOLDOUT": nwa(b.net[m & (b.d >= HOLD0).values]), "batch (real)": nwa(r.net[mr])})
        T = pd.DataFrame(rows)
        say("| " + " | ".join(T.columns) + " |\n|" + "---|" * len(T.columns) + "\n" + "\n".join("| " + " | ".join(map(str, v)) + " |" for v in T.values))
        z = zf(b[cb]).fillna(False).values
        sc = b[cb].notna().values
        zb = b[z]
        ci_z, ci_d = boot(z[sc], b.net.values[sc], b.day.values[sc])
        hys = [(h, g) for h, g in b[sc].groupby("hy") if zf(g[cb]).sum() >= 10]
        worse = sum(1 for h, g in hys if g.net[zf(g[cb]).values].mean() < g.net[~zf(g[cb]).values].mean())
        des = b[(b.d < HOLD0) & sc]; hol = b[(b.d >= HOLD0) & sc]
        sgn = [(g.net[zf(g[cb]).values].mean() - g.net[~zf(g[cb]).values].mean()) for g in (des, hol)]
        loss = zb[zb.net < 0].groupby("day").net.sum()
        top_day = (loss.min() / loss.sum()) if len(loss) else np.nan
        lossp = zb[zb.net < 0].groupby("pair").net.sum()
        top_pair = (lossp.min() / lossp.sum()) if len(lossp) else np.nan
        legs = {"① WR < breakeven": (zb.net > 0).mean() < BE, "② zone avg < 0 (97.5 % day CI)": ci_z[1] < 0,
                "③ ≥ 8 days, no day / pair ≥ 50 % of loss": (zb.day.nunique() >= 8) and (top_day < .5) and (top_pair < .5),
                "④ N ≥ 15": len(zb) >= 15, "same sign DESIGN / HOLDOUT (zone worse)": all(s < 0 for s in sgn),
                f"worse in ≥ 2/3 of half-years ({worse} / {len(hys)})": len(hys) > 0 and worse / len(hys) >= 2 / 3}
        say(f"\nZone {zl}: {nwa(zb.net)} vs rest {nwa(b.net[~z & sc])} · zone mean 97.5 % CI {ci_z[0]:+.2f} … {ci_z[1]:+.2f} · "
            f"zone − rest {ci_d[0]:+.2f} … {ci_d[1]:+.2f} · Δ DESIGN {sgn[0]:+.2f} / HOLDOUT {sgn[1]:+.2f} · days {zb.day.nunique()} · "
            f"largest day {top_day:.0%} / pair {top_pair:.0%} of the zone loss")
        say("\nHalf-years (zone vs rest): " + " · ".join(f"{h} {nwa(g.net[zf(g[cb]).values])} vs {g.net[~zf(g[cb]).values].mean():+.2f}" for h, g in b[sc].groupby("hy")))
        say("\nPass legs: " + " · ".join(f"{k} {'✓' if v else '✗'}" for k, v in legs.items()))
        say(f"\n**{'PASS' if all(legs.values()) else 'FAIL'}**\n")
        # before → after
        d0, d1 = b.day.min(), pd.Timestamp("2026-12-11")
        bb, bdd = dcr(b.net, b.day, d0, d1); ab, add = dcr(b.net[~z], b.day[~z], d0, d1)
        zr = zf(r[cr]).fillna(False).values
        rb, rdd = dcr(r.net, r.cl, "2026-11-18", "2026-12-14"); ra, radd = dcr(r.net[~zr], r.cl[~zr], "2026-11-18", "2026-12-14")
        say("| set | before N · WR · avg | total % | DCR %/day | max DD | after (zone blocked) N · WR · avg | total % | DCR | max DD |\n|---|---|---|---|---|---|---|---|---|")
        say(f"| backtest | {nwa(b.net)} | {b.net.sum():+.0f} | {bb:+.3f} | {bdd:.1f} | {nwa(b.net[~z])} | {b.net[~z].sum():+.0f} | {ab:+.3f} | {add:.1f} |")
        say(f"| batch (real) | {nwa(r.net)} | {r.net.sum():+.1f} | {rb:+.3f} | {rdd:.1f} | {nwa(r.net[~zr])} | {r.net[~zr].sum():+.1f} | {ra:+.3f} | {radd:.1f} |")
        for lab, f in ((" > 12 h", lambda v: v > 12), (" > 48 h", lambda v: v > 48)) if cb == "hrs_since_spike" else ():
            m = f(b[cb]).fillna(False).values
            say(f"\nSensitivity{lab}: zone {nwa(b.net[m])} vs rest {nwa(b.net[~m & sc])}")
        say("")
    with open(os.path.join(R, "reports", "DIST_PUMP_AGE_REPEAT_2026-12-14.md"), "w") as f:
        f.write("\n".join(MD) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-14_11-43-16.csv"))
