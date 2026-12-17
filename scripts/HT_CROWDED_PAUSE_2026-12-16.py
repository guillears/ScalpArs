#!/usr/bin/env python3
"""HT — sell on a buyer pause near the TP, only in coins whose longs are crowded (pre-registered: reports/HT_CROWDED_PAUSE_2026-12-16_PREREG.md).
Research only. Re-uses the DL 768 path / walker (scripts/HT_SHOCK_EXIT_2026-12-16.py).
Usage: venv/bin/python -I scripts/HT_CROWDED_PAUSE_2026-12-16.py [orders export]"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
SH = importlib.import_module("HT_SHOCK_EXIT_2026-12-16")
C, RA = SH.C, SH.RA
X = SH.X
ARM, BURST, PAUSE, FUND_H = 3.0, 0.60, 0.50, 0.005 / 100      # FUND_H as a fraction per hour (0.005 %/h)
EXPORT = SH.EXPORT
OUT = os.path.join(R, "reports", "HT_CROWDED_PAUSE_2026-12-16.md")


def crowded_at(p, t):
    """last SETTLED funding before t: per-hour rate ≥ 0.005 %/h ∧ > the previous settlement."""
    ft, fr = C.funding(p)
    j = int(np.searchsorted(ft, t, side="right")) - 1
    if j < 1:
        return False
    hrs = (ft[j] - ft[j - 1]) / 3_600_000
    if hrs <= 0:
        return False
    return bool(fr[j] / hrs >= FUND_H and fr[j] > fr[j - 1])


def pause_rule(P, w0, p, mode):
    """mode: 'crowded' (primary) · 'any' (no crowding condition) · 'calm' (pause only when NOT crowded)."""
    g, i0, E = P["g"], P["i0"], P["E"]
    j_end = w0["j"]
    h, c, qv, tb = g["h"], g["c"], g["qv"], g["tbq"]
    armed = False
    prev = None
    for j in range(i0, j_end):
        share = tb[j] / qv[j] if qv[j] > 0 else None
        if not armed:
            if h[j] >= E * (1 + ARM / 100):
                armed = True
            prev = share
            continue
        if share is not None and prev is not None and prev >= BURST and share <= PAUSE:
            cr = crowded_at(p, int(g["t"][j]))
            if mode == "any" or (mode == "crowded" and cr) or (mode == "calm" and not cr):
                Xp = c[j] * (1 - 0.10 / 100)
                net = (Xp / E - 1) * 100 - C.TAKER - C.TAKER * Xp / E + float(P["F"][j])
                return dict(net=net, j=j, fired=True, crowded=cr)
        if share is not None:
            prev = share
    return dict(net=w0["net"], j=w0["j"], fired=False, crowded=None)


def main(export):
    g363 = pd.read_csv(os.path.join(R, "reports", "HT_REGIME_2026-12-14_data", "ht_signals_g363.csv"))
    rows = []
    for r in g363.itertuples():
        P = SH.path_for(r.pair, r.te)
        if P is None:
            continue
        w0 = SH.base(P)
        d = dict(pair=r.pair, te=int(r.te), ref=r.net, today=w0["net"], why=w0["why"], xt=int(P["g"]["t"][w0["j"]]))
        for m in ("crowded", "any", "calm"):
            s = pause_rule(P, w0, r.pair, m)
            d[f"n_{m}"], d[f"f_{m}"], d[f"x_{m}"], d[f"c_{m}"] = s["net"], s["fired"], int(P["g"]["t"][s["j"]]), s["crowded"]
        rows.append(d)
    B = pd.DataFrame(rows)
    par = (B.today - B.ref).abs()
    B["d"] = pd.to_datetime(B.te, unit="ms"); B["era"] = np.where(B.d < pd.Timestamp("2026-01-01"), "DESIGN", "HOLDOUT")
    B["hl"] = B.d.dt.year.astype(str) + "-H" + np.where(B.d.dt.month <= 6, "1", "2")
    B["day"] = pd.to_datetime(B.xt, unit="ms").dt.normalize()
    L = ["# HT — buyer pause near the TP in crowded coins (2026-12-16)", "", "Pre-registered: reports/HT_CROWDED_PAUSE_2026-12-16_PREREG.md. Research only.", "",
         f"Parity: {len(B)} of {len(g363)} fills walked; today's exit within 0.01 of the DL 755 net on {(par <= 0.01).mean() * 100:.1f} % "
         f"(outliers: {', '.join(B.pair[par > 0.01])} — funding data, as DL 768).",
         f"Today's exit: {len(B)} · WR {(B.today > 0).mean() * 100:.0f} % · avg {B.today.mean():+.2f} · TP {int((B.why == 'TP').sum())} · STOP {int((B.why == 'STOP').sum())}", "",
         "## ① The pause, split by crowding (fills where it fires)", "",
         "| rule | fires | saved (today STOP) | cut (today TP) | TIME | Δ on fires | mean Δ all fills | DESIGN Δ (fires) | HOLDOUT Δ (fires) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m, lab in (("crowded", "**crowded pause (primary)**"), ("calm", "pause in calm coins"), ("any", "pause, no crowding condition (taker-fade family)")):
        f = B[f"f_{m}"]; dl = B[f"n_{m}"] - B.today
        assert (dl[~f].abs() < 1e-9).all()
        L.append(f"| {lab} | {int(f.sum())} | {int((f & (B.why == 'STOP')).sum())} | {int((f & (B.why == 'TP')).sum())} | {int((f & (B.why == 'TIME')).sum())} | "
                 f"{dl[f].mean() if f.any() else 0:+.2f} | {dl.mean():+.3f} | {dl[B.era == 'DESIGN'].mean():+.3f} ({int(f[B.era == 'DESIGN'].sum())}) | "
                 f"{dl[B.era == 'HOLDOUT'].mean():+.3f} ({int(f[B.era == 'HOLDOUT'].sum())}) |")
    # primary stats
    dl = (B.n_crowded - B.today).values; f = B.f_crowded.values
    rng = np.random.default_rng(23)
    days = B.day.unique(); grp = {d: np.where(B.day.values == d)[0] for d in days}
    bs = np.array([dl[np.concatenate([grp[d] for d in rng.choice(days, len(days))])].mean() for _ in range(2000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    dp = pd.Series(dl).groupby(B.day.values).sum()
    loo = (dl.sum() - dp.max()) / (len(B) - int((B.day == dp.idxmax()).sum()))
    # luck test: permute the crowded flag across the fills where the 'any' pause fires (keeps the count)
    fa = B.f_any.values; cr = B.c_any.fillna(False).astype(bool).values
    dany = (B.n_any - B.today).values
    k = int((fa & cr).sum()); idx = np.where(fa)[0]
    obs = dany[fa & cr].sum() / len(B)
    null = []
    for _ in range(2000):
        pick = rng.choice(idx, k, replace=False) if k else np.array([], int)
        null.append(dany[pick].sum() / len(B))
    p95 = np.percentile(null, 95); pv = (np.sum(np.array(null) >= obs) + 1) / (len(null) + 1)
    d0, d1 = B.day.min(), B.day.max()
    b0 = SH.dcr(B.day, B.today, X, d0, d1)
    b1 = SH.dcr(pd.to_datetime(B.x_crowded, unit="ms").dt.normalize(), B.n_crowded, X, d0, d1)
    nD, nH = int(f[B.era.values == "DESIGN"].sum()), int(f[B.era.values == "HOLDOUT"].sum())
    legs = [lo > 0, dl[B.era.values == "DESIGN"].mean() > 0 and dl[B.era.values == "HOLDOUT"].mean() > 0 and nD >= 5 and nH >= 5,
            obs > p95, loo > 0, b1[0] > b0[0] and b1[1] >= b0[1]]
    L += ["", "## ② Primary — crowded pause", "",
          f"- mean Δ {dl.mean():+.3f} %/fill · day-block 95 % CI {lo:+.3f} … {hi:+.3f} · without the best day {loo:+.3f}",
          f"- per half-year (Δ · fires): " + " · ".join(f"{h} {dl[B.hl.values == h].mean():+.3f} · {int(f[B.hl.values == h].sum())}" for h in sorted(B.hl.unique())),
          f"- luck test (crowded flag permuted across the {len(idx)} fills where the pause fires, {k} crowded): Δ {obs:+.3f} vs 95th pct {p95:+.3f} (p {pv:.2f})",
          f"- one size X {X:.4f}: %/day {b0[0]:+.3f} → {b1[0]:+.3f} · max DD {b0[1]:.1f} → {b1[1]:.1f} · worst day {b0[2]:.1f} → {b1[2]:.1f}",
          f"- legs: CI > 0 {'✓' if legs[0] else '✗'} · both eras with ≥ 5 fires {'✓' if legs[1] else '✗'} · luck {'✓' if legs[2] else '✗'} · without best day "
          f"{'✓' if legs[3] else '✗'} · DCR up, DD not worse {'✓' if legs[4] else '✗'} → **{'PASS' if all(legs) else 'FAIL'}**",
          "", f"How often HT trades are in a crowded coin when the pause fires: {k} of {len(idx)} pauses; crowded pauses: saved "
          f"{int((fa & cr & (B.why.values == 'STOP')).sum())} · cut {int((fa & cr & (B.why.values == 'TP')).sum())}; calm pauses: saved "
          f"{int((fa & ~cr & (B.why.values == 'STOP')).sum())} · cut {int((fa & ~cr & (B.why.values == 'TP')).sum())}."]
    # real fills
    rr = pd.read_csv(os.path.join(R, "reports", "HT_REGIME_2026-12-14_data", "real_fills_regime.csv"))
    rf = pd.read_csv(os.path.join(R, "reports", "HT_BACKTEST_REAUDIT_2026-12-14_data", "real_fills.csv"), low_memory=False, usecols=["k", "pair", "te", "entry_price"])
    rr = rr.merge(rf, on=["pair", "k"], how="left")
    o = pd.read_csv(export, low_memory=False)
    o = o[(o.entry_strategy == "FRENZY_WILLY_HT") & (o.status == "CLOSED")].copy()
    o["k"] = o.opened_at.astype(str).str[:19]
    new = o[(o.k > rr.k.max()) & ~o.close_reason.astype(str).str.contains("MANUAL|OPERATOR", case=False)].copy()
    new["te"] = [int(pd.Timestamp(x).value // 10**6) for x in new.k]
    allr = pd.concat([rr[["pair", "k", "te", "entry_price"]], new[["pair", "k", "te", "entry_price"]]], ignore_index=True)
    RA.fetch_needed(list(zip(allr.pair, allr.te.astype(np.int64))))
    out = []
    for r in allr.itertuples():
        P = SH.path_for(r.pair, int(r.te), float(r.entry_price))
        if P is None:
            continue
        w0 = SH.base(P)
        s = pause_rule(P, w0, r.pair, "crowded"); a = pause_rule(P, w0, r.pair, "any")
        out.append(dict(pair=r.pair, k=r.k, today=w0["net"], why=w0["why"], rule=s["net"], fired=s["fired"], any_f=a["fired"], any_n=a["net"],
                        t=pd.Timestamp(int(P["g"]["t"][s["j"]]), unit="ms")))
    Rl = pd.DataFrame(out)
    L += ["", f"## ③ Real HT fills (in-sample; OUSDT motivated the rule) — {len(Rl)}", "",
          f"- crowded pause: today {Rl.today.mean():+.2f}/fill → {Rl.rule.mean():+.2f} · fires {int(Rl.fired.sum())} (saved {int((Rl.fired & (Rl.why == 'STOP')).sum())} · "
          f"cut {int((Rl.fired & (Rl.why == 'TP')).sum())})",
          f"- pause without crowding: → {Rl.any_n.mean():+.2f} · fires {int(Rl.any_f.sum())} (saved {int((Rl.any_f & (Rl.why == 'STOP')).sum())} · cut {int((Rl.any_f & (Rl.why == 'TP')).sum())})"]
    ou = Rl[Rl.pair == "OUSDT"].tail(1)
    if len(ou):
        L.append(f"- OUSDT 12-16: today {ou.today.iloc[0]:+.2f} → crowded pause {ou.rule.iloc[0]:+.2f} ({'fires at ' + ou.t.iloc[0].strftime('%H:%M') + ' UTC' if ou.fired.iloc[0] else 'no fire'})")
    txt = "\n".join(L)
    print(txt)
    open(OUT, "w").write(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else EXPORT)
