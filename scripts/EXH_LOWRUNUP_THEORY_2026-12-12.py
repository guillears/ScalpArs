#!/usr/bin/env python3
"""EXH small-run-up THEORY 2D (operator 12-12: "Same for the EXH filter analisis please, theory first"). Research only, DECISION_LOG 739.
THE TRADE: EXH shorts a FRENZY-spiked coin (≤ 72 h after the volume spike) when its 15m RSI falls back below 70 with the volume fading
(vol_decay ≥ 0.6366) and the spot share of volume falling (a futures-led pump), spot market and $20M 24 h volume required: the leveraged
pump is exhausted, momentum rolls over, longs unwind 7 % before a 1.5 × ATR stop. A SMALL 3 h run-up (≤ 7.09 %) means the RSI rolled over
WITHOUT a fresh push — the coin was drifting / consolidating, not blowing off. Two endings: ROUNDING TOP (the drift is the top rolling over;
history: these are EXH's better trades, +1.81 vs +1.21) or BULL FLAG (a pause near the highs that re-breaks up through the stop — the
batch: 18 · 28 % · −2.40). Mechanisms that should tell them apart, cuts FIXED before any outcome from the DESIGN (< 2025-07) small-run-up quantiles:
 E1 holding near the top — entry within the closest tercile of its 24 h high (off24h_high upper tercile)              → WORSE
 E2 stale top — the 24 h high is old (hours since it in the upper tercile)                                              → WORSE
 E3 volume still hot — vol_decay upper tercile (last hour still near the peak hour)                                     → WORSE
 E4 crowded shorts on the coin — funding at entry in the lowest tercile (shorts paying most)                            → WORSE
 E5 leverage heavy — OI ÷ 24 h volume upper tercile                                                                     → WORSE
Read inside the small-run-up cohort: cell vs rest, DESIGN / HOLDOUT / half-years, 90 % day-block CI of Δ; PASS = DESIGN Δ < 0 ∧ HOLDOUT Δ < 0
with its CI below 0. Backtest = 1,830 EXH fills (bt_tp_state w7 = today's exit; features from BASELINE_TRADES_EXHAUSTION_2026-11-18: vd,
fund (%), oi_vol); pre3h / off24h_high / hours-since-high from the local futures 1m cache. Batch = 52 today's-filter fills (stamps
entry_exh_vol_decay, entry_funding_rate × 100, entry_exh_oi_vol; 1m from Binance futures).
Usage: venv/bin/python -I scripts/EXH_LOWRUNUP_THEORY_2026-12-12.py"""
import importlib, os, sys
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(R, "scripts"), R):
    p in sys.path or sys.path.insert(0, p)
import scout_dist_tp_shadow as DT, scout_long_stop4 as LS   # noqa: E402
C = importlib.import_module("STATE_EXIT_2026-11-21_common")
H1 = 3_600_000; CUT = 7.09
rng = np.random.default_rng(7391)


def feats_from(t, o, h, c, te):
    """pre3h, off24h_high (%), hours since the 24 h high — bars open in [te − 24 h, te)."""
    t = np.asarray(t); m3 = t >= te - 3 * H1
    if len(t) < 1200 or m3.sum() < 150:
        return np.nan, np.nan, np.nan
    pre3h = (c[-1] / o[m3][0] - 1) * 100
    i = int(np.argmax(h)); off = (c[-1] / h[i] - 1) * 100
    return pre3h, off, (te - t[i]) / H1


def ci(dc, dr, uc, ur, B=3000):
    ic = {x: dc[uc == x] for x in np.unique(uc)}; ir = {x: dr[ur == x] for x in np.unique(ur)}
    kc, kr = list(ic), list(ir); out = []
    for _ in range(B):
        a = np.concatenate([ic[x] for x in rng.choice(kc, len(kc))]); b = np.concatenate([ir[x] for x in rng.choice(kr, len(kr))])
        out.append(a.mean() - b.mean())
    return np.percentile(out, [5, 95])


def main():
    b = pd.read_csv(os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data", "bt_tp_state.csv"))
    P = pd.read_csv(os.path.join(R, "reports", "BASELINE_TRADES_EXHAUSTION_2026-11-18.csv"), low_memory=False)[["pair", "entry_ms", "vd", "fund", "oi_vol"]]
    b = b.merge(P.drop_duplicates(["pair", "entry_ms"]), on=["pair", "entry_ms"], how="left")
    F = []
    for r in b.itertuples():
        a = C.k1m(r.pair, int(r.entry_ms) - 24 * H1, int(r.entry_ms))
        F.append(feats_from(a["t"], a["o"], a["h"], a["c"], int(r.entry_ms)) if a is not None and len(a["t"]) else (np.nan,) * 3)
    b[["pre3h", "off24", "h_hi"]] = pd.DataFrame(F, index=b.index)
    b = b[b.pre3h.notna()].copy(); b["d"] = pd.to_datetime(b.entry_ms, unit="ms"); b["day"] = b.d.dt.normalize()
    Lb = b[b.pre3h <= CUT].copy()
    Dz = Lb[Lb.d < "2025-07-01"]
    q = {v: Dz[v].quantile([1 / 3, 2 / 3]).tolist() for v in ("off24", "h_hi", "vd", "fund", "oi_vol")}
    HYP = [("E1 holding near the top", lambda d: d.off24 > q["off24"][1]), ("E2 stale top (old 24 h high)", lambda d: d.h_hi > q["h_hi"][1]),
           ("E3 volume still hot", lambda d: d.vd > q["vd"][1]), ("E4 crowded shorts (coin funding low)", lambda d: d.fund <= q["fund"][0]),
           ("E5 leverage heavy (OI/vol)", lambda d: d.oi_vol > q["oi_vol"][1])]
    c = pd.read_csv(os.path.join(R, "reports", "EXH_DIST_WL_1212_2026-12-12_data", "cohort.csv")); e = c[c.sleeve == "EXH"].copy()
    now = int(pd.Timestamp.now("UTC").value // 10**6); bud = LS.Budget(); G = []
    for r in e.itertuples():
        te = int((pd.Timestamp(r.opened_at) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)) // 60000 * 60000
        k = [x for x in (DT.fetch_bars(r.pair, te - 24 * H1, now, bud) or []) if te - 24 * H1 <= x[0] < te]
        G.append(feats_from([x[0] for x in k], np.array([x[1] for x in k]), np.array([x[2] for x in k]), np.array([x[4] for x in k]), te) if k else (np.nan,) * 3)
    e[["pre3h_r", "off24", "h_hi"]] = pd.DataFrame(G, index=e.index)
    e["vd"], e["fund"], e["oi_vol"] = e.entry_exh_vol_decay, e.entry_funding_rate * 100, e.entry_exh_oi_vol
    Le = e[e.pre3h <= CUT]
    print(f"cuts (DESIGN small-run-up quantiles): " + " · ".join(f"{v} {x[0]:.3g}/{x[1]:.3g}" for v, x in q.items()))
    print(f"backtest small-run-up {len(Lb)} · {(Lb.w7 > 0).mean() * 100:.0f} % · {Lb.w7.mean():+.2f} | batch {len(Le)} · {(Le.pnl_percentage > 0).mean() * 100:.0f} % · {Le.pnl_percentage.mean():+.2f} "
          f"(pre3h parity futures-fetch vs earlier {np.nanmax(np.abs(Le.pre3h_r - Le.pre3h)):.2f})")
    rows = []
    for name, f in HYP:
        z = f(Lb).fillna(False).values; r = dict(hypothesis=name)
        for era, m in (("DESIGN", (Lb.d < "2025-07-01").values), ("HOLDOUT", (Lb.d >= "2025-07-01").values)):
            cz, rz = Lb[m & z], Lb[m & ~z]; lo, hi = ci(cz.w7.values, rz.w7.values, cz.day.values, rz.day.values)
            r[era] = f"{len(cz)} · {(cz.w7 > 0).mean() * 100:.0f}% · {cz.w7.mean():+.2f} vs {rz.w7.mean():+.2f} · Δ CI {lo:+.2f} … {hi:+.2f}"
        hy = Lb.assign(z=z).groupby(["hl", "z"]).w7.agg(["size", "mean"]).unstack(); ok = hy[(hy["size"][True] >= 5) & (hy["size"][False] >= 5)]
        r["halves_worse"] = f"{int((ok['mean'][True] < ok['mean'][False]).sum())} / {len(ok)}"
        zb = f(Le).fillna(False).values
        r["batch_in / out"] = (f"{int(zb.sum())} · {Le[zb].pnl_percentage.mean():+.2f}" if zb.any() else "0") + f" / {int((~zb).sum())} · {Le[~zb].pnl_percentage.mean():+.2f}"
        rows.append(r)
    O = pd.DataFrame(rows); O.to_csv(os.path.join(R, "reports", "EXH_LOWRUNUP_THEORY_2026-12-12.csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 80); print(O.to_string(index=False))


if __name__ == "__main__":
    main()
