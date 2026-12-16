#!/usr/bin/env python3
"""HT — sell on a one-minute shock after the trade has been well up (pre-registered: reports/HT_SHOCK_EXIT_2026-12-16_PREREG.md).
Research only. Backtest = the 363 G-generator HT fills (DL 755) on the local 1m cache, the DL 755 walker; real = the 35 kept HT fills + every
HT fill closed 12-14 → 12-16 (in-sample). Rule: armed once a 1m high ≥ +A % over the entry price; fires on the first later 1m bar with
close ÷ open − 1 ≤ −S %; exit at that close (taker, 0.10 % slip, funding to that bar); stop-first / TP-first inside a bar as today.
Usage: venv/bin/python -I scripts/HT_SHOCK_EXIT_2026-12-16.py [orders export]"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
C = importlib.import_module("STATE_EXIT_2026-11-21_common")
AU = importlib.import_module("HT_BLOCKERS_AUDIT_2026-11-27")
RA = importlib.import_module("HT_BACKTEST_REAUDIT_2026-12-14")
MIN, HR, DAY = C.MIN, C.HR, C.DAY
X = 0.75 * 0.24375 * 8
CELLS = [(a, s) for a in (3, 4, 5) for s in (2, 3, 4)]
PRIMARY = (4, 3)
EXPORT = os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-16_13-57-49.csv")
OUT = os.path.join(R, "reports", "HT_SHOCK_EXIT_2026-12-16.md")


def path_for(p, te, E=None):
    """1m grid + funding from the entry minute; E = 1m open × 1.001 (backtest) or the booked entry (real)."""
    te = int(te) // MIN * MIN
    a = C.k1m(p, te - 6 * HR, te + DAY + MIN)
    if a is None or not len(a["t"]):
        return None
    g = C.grid(a, te - 6 * HR, te + DAY + MIN)
    i0 = int(np.searchsorted(g["t"], te))
    if i0 >= len(g["t"]) or not g["present"][i0]:
        return None
    if E is None:
        E = float(g["o"][i0]) * 1.001
    end = min(i0 + 1440, len(g["t"]))
    ft, fr = C.funding(p)
    F = C.fund_cum(g["t"], g["o"], E, 1, ft, fr, te)
    tp, sl = AU.ht_px(E, 6.0, 4.0)
    return dict(g=g, i0=i0, end=end, E=E, F=F, tp=tp, sl=sl)


def base(P):
    w = C.walk(P["g"], P["i0"], P["end"], P["E"], 1, P["tp"], P["sl"], P["F"], 0.10, C.TAKER, "price", 4.0)
    return w


def shock(P, A, S, w0):
    """the rule's outcome; None-fire → today's outcome (Δ = 0)."""
    g, i0, E = P["g"], P["i0"], P["E"]
    j_end = w0["j"]                                   # today's exit bar (TP / stop / time) — the rule only acts strictly before it
    h, o, c = g["h"], g["o"], g["c"]
    armed = False
    for j in range(i0, j_end + 1):
        if not armed:
            if h[j] >= E * (1 + A / 100):
                armed = True                          # the bar that arms cannot also fire (its high came first)
            continue
        if j == j_end:
            break                                     # today's exit fires on this bar first (stop-first / TP-first)
        if o[j] > 0 and c[j] / o[j] - 1 <= -S / 100:
            Xp = c[j] * (1 - 0.10 / 100)
            gross = (Xp / E - 1) * 100
            net = gross - C.TAKER - C.TAKER * Xp / E + float(P["F"][j])
            return dict(net=net, why="SHOCK", j=j, fired=True)
    return dict(net=w0["net"], why=w0["why"], j=w0["j"], fired=False)


def dcr(day, net, size, d0, d1):
    r = pd.Series(np.asarray(net, float) * size / 100).groupby(pd.to_datetime(pd.Series(day).values).normalize()).sum()
    days = pd.date_range(d0, d1); v = r.reindex(days).fillna(0.0).values
    e = np.r_[1.0, np.cumprod(1 + v)]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, min(v.min(), 0) * 100


def main(export):
    g363 = pd.read_csv(os.path.join(R, "reports", "HT_REGIME_2026-12-14_data", "ht_signals_g363.csv"))
    rows = []
    for r in g363.itertuples():
        P = path_for(r.pair, r.te)
        if P is None:
            rows.append(dict(pair=r.pair, te=r.te, ok=False)); continue
        w0 = base(P)
        d = dict(pair=r.pair, te=int(r.te), ok=True, ref=r.net, today=w0["net"], why=w0["why"], xt=int(P["g"]["t"][w0["j"]]))
        for A, S in CELLS:
            s = shock(P, A, S, w0)
            d[f"n_{A}_{S}"] = s["net"]; d[f"f_{A}_{S}"] = s["fired"]
            d[f"x_{A}_{S}"] = int(P["g"]["t"][s["j"]])
        rows.append(d)
    B = pd.DataFrame(rows)
    B = B[B.ok].copy()
    par = (B.today - B.ref).abs()
    L = ["# HT — sell on a one-minute shock after the trade has been well up (2026-12-16)", "",
         "Pre-registered: reports/HT_SHOCK_EXIT_2026-12-16_PREREG.md. Research only.", "",
         f"**Parity:** {len(B)} of {len(g363)} G-363 fills walked; today's exit reproduces the DL 755 net within 0.01 on "
         f"{(par <= 0.01).mean() * 100:.1f} % (max |gap| {par.max():.3f}: " + ", ".join(f"{a} {pd.Timestamp(t, unit='ms'):%Y-%m-%d %H:%M}" for a, t in zip(B.pair[par > 0.01], B.te[par > 0.01]))
         + " — funding: the local funding file now holds an hourly negative-funding squeeze the g363 ref was built without; the rule does not fire there, Δ = 0). "
         "The 98 % parity tolerance is set in code, not in the PREREG (disclosed).", ""]
    if (par <= 0.01).mean() < 0.98:
        L.append("**PARITY FAILED — stop.**"); print("\n".join(L)); open(OUT, "w").write("\n".join(L) + "\n"); return
    B["d"] = pd.to_datetime(B.te, unit="ms"); B["era"] = np.where(B.d < pd.Timestamp("2026-01-01"), "DESIGN", "HOLDOUT")
    B["hl"] = B.d.dt.year.astype(str) + "-H" + np.where(B.d.dt.month <= 6, "1", "2")
    B["day"] = pd.to_datetime(B.xt, unit="ms").dt.normalize()
    L += [f"Today's exit: {len(B)} · WR {(B.today > 0).mean() * 100:.0f} % · avg {B.today.mean():+.2f} · TP {int((B.why == 'TP').sum())} · "
          f"STOP {int((B.why == 'STOP').sum())} · TIME {int((B.why == 'TIME').sum())}", "",
          "## ① Every cell (A = armed at +A % price, S = one-minute drop ≥ S %)", "",
          "| cell | fires | today STOP → saved | today TP → cut | today TIME | Δ on fires (avg) | mean Δ all fills | DESIGN Δ | HOLDOUT Δ | rule avg/fill |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(17)
    days = B.day.unique(); grp = {d: np.where(B.day.values == d)[0] for d in days}
    boots = [np.concatenate([grp[d] for d in rng.choice(days, len(days))]) for _ in range(2000)]
    T, Dl = {}, {}
    for A, S in CELLS:
        k = f"{A}_{S}"
        dlt = B[f"n_{k}"] - B.today; f = B[f"f_{k}"]
        assert (dlt[~f].abs() < 1e-9).all(), "Δ must be 0 where the rule does not fire"
        Dl[k] = dlt.values
        L.append(f"| A {A} · S {S}{' **(primary)**' if (A, S) == PRIMARY else ''} | {int(f.sum())} | {int((f & (B.why == 'STOP')).sum())} | "
                 f"{int((f & (B.why == 'TP')).sum())} | {int((f & (B.why == 'TIME')).sum())} | {dlt[f].mean() if f.any() else 0:+.2f} | {dlt.mean():+.3f} | "
                 f"{dlt[B.era == 'DESIGN'].mean():+.3f} | {dlt[B.era == 'HOLDOUT'].mean():+.3f} | {B[f'n_{k}'].mean():+.2f} |")
    # day-block bootstrap + family max-t (recentred)
    obs_t, mx = {}, []
    bs = {k: np.array([v[ix].mean() for ix in boots]) for k, v in Dl.items()}
    for k, v in Dl.items():
        se = bs[k].std(ddof=1); obs_t[k] = v.mean() / se if se > 0 else 0.0
    for i in range(2000):
        mx.append(max(((bs[k][i] - Dl[k].mean()) / bs[k].std(ddof=1)) if bs[k].std(ddof=1) > 0 else 0.0 for k in Dl))
    bar = np.percentile(mx, 95)
    pk = f"{PRIMARY[0]}_{PRIMARY[1]}"
    lo, hi = np.percentile(bs[pk], [2.5, 97.5])
    dp = pd.Series(Dl[pk]).groupby(B.day.values).sum()
    loo = (Dl[pk].sum() - dp.max()) / (len(B) - int((B.day == dp.idxmax()).sum()))
    L += ["", "## ② Primary cell A 4 · S 3", "",
          f"- mean Δ {Dl[pk].mean():+.3f} %/fill · day-block 95 % CI {lo:+.3f} … {hi:+.3f}",
          f"- DESIGN (2025) {Dl[pk][B.era.values == 'DESIGN'].mean():+.3f} ({int(B[f'f_{pk}'][B.era == 'DESIGN'].sum())} fire) · HOLDOUT (2026) "
          f"{Dl[pk][B.era.values == 'HOLDOUT'].mean():+.3f} ({int(B[f'f_{pk}'][B.era == 'HOLDOUT'].sum())} fires) · per half-year (Δ · fires): "
          + " · ".join(f"{h} {Dl[pk][B.hl.values == h].mean():+.3f} · {int(B[f'f_{pk}'][B.hl == h].sum())}" for h in sorted(B.hl.unique())),
          "- the 'both eras' leg rests on ONE 2025 fire — read it as untested in 2025, not as a pass.",
          f"- luck test: t {obs_t[pk]:+.2f} vs family max-t 95th {bar:+.2f} (best cell t {max(obs_t.values()):+.2f})",
          f"- without the best day: {loo:+.3f} %/fill"]
    d0, d1 = B.day.min(), B.day.max()
    b0 = dcr(B.day, B.today, X, d0, d1)
    xr = pd.to_datetime(B[f"x_{pk}"], unit="ms").dt.normalize()
    b1 = dcr(xr, B[f"n_{pk}"], X, d0, d1)
    L.append(f"- one size X {X:.4f}: %/day {b0[0]:+.3f} → {b1[0]:+.3f} · max DD {b0[1]:.1f} → {b1[1]:.1f} · worst day {b0[2]:.1f} → {b1[2]:.1f}")
    legs = [Dl[pk].mean() > 0 and lo > 0,
            Dl[pk][B.era.values == "DESIGN"].mean() > 0 and Dl[pk][B.era.values == "HOLDOUT"].mean() > 0,
            obs_t[pk] > bar, loo > 0, b1[0] > b0[0] and b1[1] >= b0[1]]
    L.append(f"- legs: CI > 0 {'✓' if legs[0] else '✗'} · both eras {'✓' if legs[1] else '✗'} · luck {'✓' if legs[2] else '✗'} · without best day "
             f"{'✓' if legs[3] else '✗'} · DCR up, DD not worse {'✓' if legs[4] else '✗'} → **{'PASS' if all(legs) else 'FAIL'}**")
    # descriptive: winners that crossed +4 and had a −3 % minute before TP
    f = B[f"f_{pk}"]
    L += ["", "## ③ What the rule trades away (primary)", "",
          f"- fires on {int(f.sum())} of {len(B)} fills ({f.mean() * 100:.1f} %)",
          f"- saved (today STOP): {int((f & (B.why == 'STOP')).sum())} · Δ {(B[f'n_{pk}'] - B.today)[f & (B.why == 'STOP')].sum():+.1f} pts in all",
          f"- cut (today TP +6): {int((f & (B.why == 'TP')).sum())} · Δ {(B[f'n_{pk}'] - B.today)[f & (B.why == 'TP')].sum():+.1f} pts in all",
          f"- time exits: {int((f & (B.why == 'TIME')).sum())} · Δ {(B[f'n_{pk}'] - B.today)[f & (B.why == 'TIME')].sum():+.1f} pts in all",
          "- fill realism (caveat): 5 of the saved fires exit on the minute right before the stop minute, at that close × 0.999 in a crashing market; "
          "OUSDT's real stop filled 0.23 % below the modelled line, so the saved total is optimistic by about that per fire."]

    # ── real fills (in-sample)
    rr = pd.read_csv(os.path.join(R, "reports", "HT_REGIME_2026-12-14_data", "real_fills_regime.csv"))
    rf = pd.read_csv(os.path.join(R, "reports", "HT_BACKTEST_REAUDIT_2026-12-14_data", "real_fills.csv"), low_memory=False, usecols=["k", "pair", "te", "entry_price"])
    rr = rr.merge(rf, on=["pair", "k"], how="left")
    o = pd.read_csv(export, low_memory=False)
    o = o[(o.entry_strategy == "FRENZY_WILLY_HT") & (o.status == "CLOSED")].copy()
    o["k"] = o.opened_at.astype(str).str[:19]
    new = o[o.k > rr.k.max()].copy()
    new = new[~new.close_reason.astype(str).str.contains("MANUAL|OPERATOR", case=False)]
    new["te"] = [int(pd.Timestamp(x).value // 10**6) for x in new.k]
    allr = pd.concat([rr[["pair", "k", "te", "entry_price"]], new[["pair", "k", "te", "entry_price"]]], ignore_index=True)
    RA.fetch_needed(list(zip(allr.pair, allr.te.astype(np.int64))))
    out = []
    for r in allr.itertuples():
        P = path_for(r.pair, int(r.te), float(r.entry_price))
        if P is None:
            continue
        w0 = base(P); s = shock(P, *PRIMARY, w0)
        out.append(dict(pair=r.pair, k=r.k, today=w0["net"], why=w0["why"], rule=s["net"], fired=s["fired"]))
    Rl = pd.DataFrame(out)
    L += ["", f"## ④ Real HT fills (in-sample: OUSDT motivated the rule) — {len(Rl)} re-priced from the booked entry", "",
          f"- today's exit {Rl.today.mean():+.2f}/fill → rule {Rl.rule.mean():+.2f} · fires {int(Rl.fired.sum())} "
          f"(today STOP {int((Rl.fired & (Rl.why == 'STOP')).sum())} · TP {int((Rl.fired & (Rl.why == 'TP')).sum())} · TIME {int((Rl.fired & (Rl.why == 'TIME')).sum())})"]
    ou = Rl[Rl.pair == "OUSDT"].tail(1)
    if len(ou):
        L.append(f"- OUSDT 12-16: today {ou.today.iloc[0]:+.2f} ({ou.why.iloc[0]}) → rule {ou.rule.iloc[0]:+.2f} ({'fires' if ou.fired.iloc[0] else 'no fire'}). "
                 "The 13:50 minute was −2.29 % open → close (−3.46 % open → low: the PREREG's '−3.5 % candle' was the wick); 13:53 −2.22 %; 13:55 the stop. "
                 "So the frozen S 3 cannot fire on the case that motivated it; S 2 would have sold at the 13:50 close 1.0210 (S is not re-fit). "
                 f"Re-priced −4.15 vs booked −4.37: the model fills at the stop line × 0.999, paper filled 0.23 % lower near the minute's low.")
    txt = "\n".join(L)
    print(txt)
    open(OUT, "w").write(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else EXPORT)
