#!/usr/bin/env python3
"""ENCORE_TRAIL_EVAL 2026-12-03 — scores enc_trail.pkl against reports/ENCORE_TRAIL_2026-12-03_PREREG.md. argv: scratch folder. Research only."""
import os, sys
import numpy as np, pandas as pd
W = sys.argv[1]; DAY = 86_400_000; X = 1.5; rng = np.random.default_rng(7); EXITS = ("A5", "RATCHET", "FROZEN")
F = pd.read_pickle(os.path.join(W, "enc_trail.pkl"))
f = pd.concat([pd.read_pickle(os.path.join(W, "enc_feat.pkl")), pd.read_pickle(os.path.join(W, "enc_feat_DEVW.pkl"))]); f = f[["nm", "pair", "te", "taker24h", "vol24_7d"]].drop_duplicates(["nm", "pair", "te"])
F = F.merge(f, on=["nm", "pair", "te"], how="left"); F["zone"] = (F.taker24h <= .503) & (F.vol24_7d > 1.613); F["era"] = np.where(F.nm == "OOS", "2021-24", "2025-26")
F = F[(F.R >= 1) & ~F.zone].reset_index(drop=True)


def one(d, c):
    end, k = {}, []
    for i, r in d.sort_values("ent_t").iterrows():
        if r.ent_t >= end.get(r.pair, 0): k.append(i); end[r.pair] = r.ent_t + r[c + "_h"] * 3.6e6
    return d.loc[k]


def dcr(d, c, t0, t1):
    day = ((d.ent_t + d[c + "_h"] * 3.6e6) // DAY).astype(int); r = (d[c] * X / 100).groupby(day).sum(); days = np.arange(t0 // DAY, t1 // DAY + 1)
    r = r.reindex(days, fill_value=0.0).clip(lower=-0.99); eq = np.cumprod(1 + r.values); dd = (eq / np.maximum.accumulate(eq) - 1).min() * 100
    return (eq[-1] ** (1 / len(days)) - 1) * 100, dd


out = []
for era, d in F.groupby("era"):
    t0, t1 = int(d.ent_t.min()), int(d.ent_t.max() + 5 * DAY); base = one(d, "A5"); top = base.nlargest(3, "A5")
    print(f"\n=== {era} — {len(d)} re-buys before one-per-coin ===")
    for c in EXITS:
        k = one(d, c); x = np.sort(k[c].values)[::-1]; g, dd = dcr(k, c, t0, t1)
        pr = d[c] - d.A5; s = np.sort(pr.values)[::-1]; gd = pr.groupby(d.ent_t // DAY); S_, N_ = gd.sum().values, gd.size().values; ix = rng.integers(0, len(N_), (4000, len(N_))); P = (S_[ix].sum(1) > 0).mean()
        giant = d.set_index(["pair", "te"]).loc[top.set_index(["pair", "te"]).index, c].sum()
        q = dict(era=era, exit=c, n=len(k), wr=(x > 0).mean() * 100, avg=x.mean(), wo1=x[1:].mean(), wo3=x[3:].mean(), dlt=pr.mean(), dlt_wo3=s[3:].mean(), P=P, dcr=g, maxdd=dd, giants=giant, giants_a5=top.A5.sum(), hold=k[c + "_h"].median(), pk=k.peak.median())
        out.append(q); print(f"{c:8s} {q['n']:3d} · WR {q['wr']:3.0f} % · avg {q['avg']:+6.2f} (w/o 1 {q['wo1']:+.2f}, w/o 3 {q['wo3']:+.2f}) | Δ vs today {q['dlt']:+.2f} (w/o best 3 {q['dlt_wo3']:+.2f}) P {P:.2f} | DCR {g:+.3f} %/day · max DD {dd:.1f} % | top-3 giants {giant:+.1f} of {top.A5.sum():+.1f} | hold {q['hold']:.1f} h")
    print("giants:", ", ".join(f"{r.pair} {pd.to_datetime(r.te, unit='ms'):%y-%m-%d} A5 {r.A5:+.0f} / R {r.RATCHET:+.0f} / F {r.FROZEN:+.0f}" for r in top.itertuples()))
    # giveback rows: the RIVER shape — peak ≥ +30, today booked < half of it
    gb = d[(d.peak >= 30) & (d.A5 < d.peak / 2)]
    print(f"RIVER-shape rows (best ≥ +30, today keeps < half): {len(gb)} · today {gb.A5.mean():+.1f} · ratchet {gb.RATCHET.mean():+.1f} · frozen {gb.FROZEN.mean():+.1f}")
    for h, lo_, hi_ in (("H1", 1, 6), ("H2", 7, 12)):
        for y in sorted(pd.to_datetime(d.te, unit="ms").dt.year.unique()):
            m = (pd.to_datetime(d.te, unit="ms").dt.year == y) & pd.to_datetime(d.te, unit="ms").dt.month.between(lo_, hi_)
            if m.sum(): print(f"   {y}{h} n {m.sum():3d}  Δ ratchet {(d.RATCHET - d.A5)[m].mean():+.2f}  Δ frozen {(d.FROZEN - d.A5)[m].mean():+.2f}")
o = pd.DataFrame(out); o.to_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "ENCORE_TRAIL_2026-12-03.csv"), index=False)
print("\nPASS RULE")
for c in ("RATCHET", "FROZEN"):
    z = o[o.exit == c].set_index("era"); b = o[o.exit == "A5"].set_index("era")
    legs = dict(d_both=(z.dlt > 0).all(), wo3_both=(z.dlt_wo3 > 0).all(), P25=z.loc["2025-26", "P"] >= .9, dcr=(z.dcr >= b.dcr).all(), giants=(z.giants >= .8 * b.giants_a5).all())
    print(c, legs, "→", "CANDIDATE" if all(legs.values()) else "NO")
