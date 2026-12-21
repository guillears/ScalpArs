#!/usr/bin/env python3
"""HT_SHALLOW_VARIANTS (2026-12-20, research only) — the shallow-dip filter, theory-driven variants V1–V5 with three cuts each, fixed in
Addendum 3 of reports/HT_CROWD2D_2026-12-20_PREREG.md before any number. Judged on HT's daily compound return (one size 1.46, every calendar
day), max DD and worst day: backtest 2025 / 2026 / both (12-10, today's stack + exit, crash-kept), master, current batch, unseen 12-14 rebuild.
Luck test: net shuffled inside each year, max over the 15 rules of min(ΔDCR 2025, ΔDCR 2026), 1,000×.
Run: venv/bin/python -I scripts/HT_SHALLOW_VARIANTS_2026-12-20.py"""
import importlib
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts")]
import scout_b1h_negflank as NF  # noqa: E402
import scout_ht_dip_zone_678 as HZ  # noqa: E402
import sweep_separators as S  # noqa: E402
Z = importlib.import_module("HT_ZONE2D_2026-12-20")
T = importlib.import_module("HT_ZONE_TAILWIND_2026-12-20")
X = 0.75 * 8 * 0.9140625 / (0.75 * 5)
SPANS = {2025: ("2025-01-01", "2025-12-31"), 2026: ("2026-01-01", "2026-11-17")}
rng = np.random.default_rng(1220)


def dcr_fast(net, cday, keep, ndays):
    """net % per fill, cday = close-day index 0..ndays-1 → (DCR %/day, max DD %, worst day %)."""
    r = np.bincount(cday[keep], weights=net[keep] * X / 100, minlength=ndays)[:ndays]
    e = np.cumprod(1 + r)
    return (max(e[-1], 1e-12) ** (1 / ndays) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100


def cday_of(c, start, end):
    d0 = pd.Timestamp(start); n = (pd.Timestamp(end) - d0).days + 1
    i = ((pd.to_datetime(c).dt.floor("D") - d0).dt.days).values
    return np.clip(i, 0, n - 1).astype(int), n, (i >= 0) & (i < n)


def rules(x, rs_cuts):
    z = ((x.dip > Z.ZLO) & (x.dip <= Z.ZHI)).values
    dip, atr, run = x.dip.values, x.atr.values, x.run.values
    out = {}
    for k in (0.5, 0.75, 1.0):
        out[f"V1 dip < {k} × ATR"] = np.nan_to_num(dip / atr, nan=99) < k
    for k in (3, 5, 8):
        out[f"V2 dip < {k} % of the run"] = np.nan_to_num(dip / run * 100, nan=99) < k
    for k in (0.10, 0.20, 0.30):
        out[f"V3 zone ∧ BTC 1 h < −{k:.2f} % (post-hoc)"] = z & (np.nan_to_num(x.b1.values, nan=0) < -k)
    for nm, c in rs_cuts.items():
        out[f"V4 zone ∧ coin vs BTC < {nm}"] = z & (np.nan_to_num(x.rs.values, nan=9e9) < c)
    for k in (60, 70, 80):
        out[f"V5 zone ∧ breadth bear > {k} %"] = z & (np.nan_to_num(x.bear.values, nan=-1) > k)
    return out


def main():
    B, Rl = Z.load()
    B = B.assign(dip=B.w_dip, atr=B.k_atr, run=B.k_run24, b1=B.b_ret1h, c=pd.to_datetime(B.tc, unit="ms"))
    z25 = B[(B.yr == 2025) & (B.dip > Z.ZLO) & (B.dip <= Z.ZHI)]
    rs_cuts = {"median": float(z25.rs.median()), "bottom third": float(z25.rs.quantile(1 / 3)), "bottom quarter": float(z25.rs.quantile(0.25))}
    print("cuts from the 2025 zone — rs: " + " · ".join(f"{k} {v:.3g}" for k, v in rs_cuts.items()))
    yrs = {}
    for y, (a, e) in SPANS.items():
        b = B[B.yr == y].reset_index(drop=True)
        cd, n, ok = cday_of(b.c, a, e)
        yrs[y] = (b, cd, n, ok)
    base = {y: dcr_fast(b.net.values, cd, ok, n) for y, (b, cd, n, ok) in yrs.items()}
    Ball = B.reset_index(drop=True); cdA, nA, okA = cday_of(Ball.c, "2025-01-01", "2026-11-17")
    baseA = dcr_fast(Ball.net.values, cdA, okA, nA)
    R25, R26, RA = rules(yrs[2025][0], rs_cuts), rules(yrs[2026][0], rs_cuts), rules(Ball, rs_cuts)
    print(f"\nBACKTEST today: 2025 DCR {base[2025][0]:+.3f} · DD {base[2025][1]:.1f} % | 2026 {base[2026][0]:+.3f} · DD {base[2026][1]:.1f} % | both {baseA[0]:+.3f} · DD {baseA[1]:.1f} % · worst day {baseA[2]:.1f} %")
    print(f"{'rule (REFUSE …)':44s} {'refused 25/26':>13s}  {'ΔDCR 2025':>9s} {'ΔDCR 2026':>9s}  {'both: DCR · DD · worst':>28s}  refused avg net")
    obs = {}
    for nm in R25:
        d = []
        for y, Rr in ((2025, R25), (2026, R26)):
            b, cd, n, ok = yrs[y]
            d.append(dcr_fast(b.net.values, cd, ok & ~Rr[nm], n)[0] - base[y][0])
        a = dcr_fast(Ball.net.values, cdA, okA & ~RA[nm], nA)
        refd = Ball[RA[nm]]
        obs[nm] = min(d)
        print(f"{nm:44s} {R25[nm].sum():5d} / {R26[nm].sum():<5d}  {d[0]:+9.3f} {d[1]:+9.3f}  {a[0]:+8.3f} · {a[1]:6.1f} % · {a[2]:5.1f} %  "
              f"{len(refd):3d} · {refd.W.mean() if len(refd) else 0:3.0%} · {refd.net.mean() if len(refd) else 0:+.2f}")
    # luck test: shuffle net inside each year, max over rules of min-year ΔDCR
    def stat(nets):
        best = -9e9
        for nm in R25:
            dd = []
            for y, Rr in ((2025, R25), (2026, R26)):
                b, cd, n, ok = yrs[y]
                dd.append(dcr_fast(nets[y], cd, ok & ~Rr[nm], n)[0] - dcr_fast(nets[y], cd, ok, n)[0])
            best = max(best, min(dd))
        return best
    null = np.array([stat({y: rng.permutation(yrs[y][0].net.values) for y in yrs}) for _ in range(1000)])
    print("\nLUCK TEST (net shuffled within each year; statistic = the best rule's worse-year ΔDCR):")
    for nm, v in sorted(obs.items(), key=lambda t: -t[1])[:6]:
        print(f"  {nm:44s} worse-year ΔDCR {v:+.3f} · family-wise p {np.mean(null >= v):.3f}")
    # robustness per variant: all three cuts improve both years
    print("\nROBUST (all 3 cuts improve the DCR in BOTH years):")
    for v in ("V1", "V2", "V3", "V4", "V5"):
        ks = [k for k in obs if k.startswith(v)]
        print(f"  {v}: {'YES' if all(obs[k] > 0 for k in ks) else 'no'} ({' · '.join(f'{obs[k]:+.3f}' for k in ks)})")
    # real
    now = int(time.time() * 1000)
    m5, _d1, _n = NF.load_btc(now - 3600_000, now, fetch=True)
    ser = pd.Series(m5.c.values.astype(float), index=m5.open_time.values.astype("int64"))
    Rl = Rl.assign(dip=Rl.w_dip, atr=Rl.k_atr, run=Rl.k_run24, b1=Rl.b_ret1h, c=pd.to_datetime(Rl.tc, unit="ms"),
                   grp=np.where(Rl.src == "master", "master", "batch"))
    d = S.load_real("FRENZY_WILLY_HT"); d = d[d.opened_at > T.Q.NEW_AFTER].copy()
    o_ms = (pd.to_datetime(d.opened_at) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    num = lambda c: pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(np.nan, index=d.index)
    d = d.assign(net=d.pnl_percentage, W=d.pnl_percentage > 0, dip=[HZ.dip_of(r) for r in d.itertuples()], atr=num("entry_atr_pct"),
                 run=num("entry_frenzy_run_pct"), b1=[T.btc_ret(m, ser, 12) for m in o_ms], rs=np.nan, bear=num("entry_bear_pct"),
                 c=pd.to_datetime(d.closed_at.astype(str).str[:19]), grp="batch")
    A = pd.concat([Rl[["pair", "net", "W", "dip", "atr", "run", "b1", "rs", "bear", "c", "grp"]],
                   d[["pair", "net", "W", "dip", "atr", "run", "b1", "rs", "bear", "c", "grp"]]], ignore_index=True)
    print(f"\nREAL (crash-kept, today's exit) — unscored: atr {A.atr.isna().sum()} · run {A.run.isna().sum()} · rs {A.rs.isna().sum()} (new fills: no rs stamp) · bear {A.bear.isna().sum()}")
    for nm, x, a, e in (("master B25–B27", A[A.grp == "master"].reset_index(drop=True), "2026-10-30", "2026-11-15"),
                        ("current batch", A[A.grp == "batch"].reset_index(drop=True), "2026-11-18", "2026-12-20")):
        cd, n, ok = cday_of(x.c, a, e)
        b0 = dcr_fast(x.net.values, cd, ok, n)
        print(f"  {nm}: today {len(x)} · DCR {b0[0]:+.3f} · DD {b0[1]:.1f} % · worst day {b0[2]:.1f} %")
        for rn, ref in rules(x, rs_cuts).items():
            if ref.sum():
                a2 = dcr_fast(x.net.values, cd, ok & ~ref, n); rr = x[ref]
                print(f"    {rn:44s} refuses {ref.sum():2d} ({(rr.net > 0).sum()} W / {(rr.net <= 0).sum()} L, Σ {rr.net.sum():+.1f}) → DCR {a2[0]:+.3f} · DD {a2[1]:.1f} % · worst {a2[2]:.1f} %")
    # unseen (12-14 rebuild after 11-17): dip + BTC only → V3 (and the plain zone) readable
    G = pd.read_pickle(os.path.join(R, "reports", "HT_BACKTEST_REAUDIT_2026-12-14_data", "g_priced.pkl"))
    G = G[(G.filt_keep == True) & (G.crash != True) & G.net.notna()].copy()  # noqa: E712
    G = G[pd.to_datetime(G.te, unit="ms") > pd.Timestamp("2026-11-17 23:59")]
    G = G.assign(b1=[T.btc_ret(t, ser, 12) for t in G.te])
    gz = G[(G.dip > Z.ZLO) & (G.dip <= Z.ZHI)]
    print(f"\nUNSEEN 12-14 rebuild after 11-17: {len(G)} fills · zone {len(gz)} (avg {gz.net.mean():+.2f}) — V1 / V2 / V4 / V5 not readable (no ATR / run / rs / breadth columns)")
    for k in (0.10, 0.20, 0.30):
        r = gz[gz.b1 < -k]
        print(f"  V3 −{k:.2f}: refuses {len(r)} · {(r.net > 0).sum()} W / {(r.net <= 0).sum()} L · Σ {r.net.sum():+.1f}")


if __name__ == "__main__":
    main()
