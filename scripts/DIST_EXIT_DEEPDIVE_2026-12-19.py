#!/usr/bin/env python3
"""DIST shadow-exit deep dive on the CURRENT batch, on TODAY's filters (operator 12-19: "DIST is getting bad, show me DIST trades with the
other exit alternatives, in current batch is there a better one? make deep dive of the shadow exits"). Research only.

Cohort: DISTRIBUTION_SHORT fills 11-18 → now kept on today's filters (B30 today_stack ≤ 12-14 kept + later fills, all booked under today's
filters). Every exit is walked on the same 1m futures path from the real fill price with the shadow scout's conventions
(scripts/scout_dist_tp_shadow.py walk_x: from the minute after the fill, stop first on a bar touching both, maker TP ≥ 0.05 % through,
taker exits ≥ 0.10 % slip, 24 h, modelled entry-leg slip; NO funding — the booked column carries it, so parity is read without it).
Usage: venv/bin/python -I scripts/DIST_EXIT_DEEPDIVE_2026-12-19.py <orders export>"""
import os
import sys
import time

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
import scout_dist_tp_shadow as SH                     # noqa: E402
import scout_long_stop4 as LS                         # noqa: E402
from services.distribution import row_levels          # noqa: E402
from services.exhaustion import entry_leg_slip        # noqa: E402

OUT = os.path.join(R, "reports", "DIST_EXIT_DEEPDIVE_2026-12-19.md")
MIN1, HOUR, DAY = 60_000, 3_600_000, 86_400_000
X = 0.609375                                           # DIST today: 0.5 × 0.24375 × 5×
rng = np.random.default_rng(19)


def write_keep(path, text, marker):
    """write the generated part; keep the hand-written tail from `marker` on (if the file already has it)."""
    tail = ""
    if os.path.exists(path):
        old = open(path).read()
        i = old.find(marker)
        if i >= 0:
            tail = "\n" + old[i:]
    open(path, "w").write(text + tail)


def walk_g(bars, E, te, tp, sl, slip, es, be_at=None, cut=None, tstop_h=None, trail=None, quick=None):
    """generic short walk = SH.walk_x + one optional rule. be_at: once the best low is ≥ be_at % in profit, the stop moves to the entry ·
    cut=(minutes, pct): at the first bar opening ≥ te + minutes, if its open is ≥ pct % against us, exit there (taker) · tstop_h: exit at the
    open of the first bar ≥ te + tstop_h h · trail=(arm, k, atr): SH.walk_trail · quick=(x, minutes): TP at x % if a low trades x + 0.05 %
    through within the first `minutes` (maker, books x). → (why, net %, exit bar open ms)."""
    if trail:
        return SH.walk_trail(bars, E, te, tp, sl, trail[2], slip, es, arm=trail[0], k=trail[1])
    b = [q for q in (bars or []) if int(q[0]) >= int(te) // MIN1 * MIN1 + MIN1]
    if not b or not (E and tp and sl):
        return "UNPRICED", np.nan, None
    s = max(float(slip or 0.0), 0.0)
    se = s if es is None else max(float(es), 0.0)
    sx = max(s, SH.EXIT_SLIP_MIN)
    own, tpl = E * (1 + sl / 100), E * (1 - (tp + SH.THRU) / 100)
    taker = lambda px: float(-(px / E - 1) * 100 - SH.FEE_IN - SH.FEE_TK - se - sx)
    best, cut_done = E, False
    hold = (tstop_h or SH.HOLD_H) * HOUR
    for q in b:
        t, o, h, lo = int(q[0]), float(q[1]), float(q[2]), float(q[3])
        if t >= te + hold:
            return ("TSTOP" if tstop_h else "TIME"), taker(o), t
        if cut and not cut_done and t >= te + cut[0] * MIN1:
            cut_done = True
            if o >= E * (1 + cut[1] / 100):
                return "CUT", taker(o), t
        stop = own
        if be_at is not None and (1 - best / E) * 100 >= be_at:
            stop = min(own, E)
        if h >= stop:
            return ("BE" if stop < own - 1e-12 else "STOP"), taker(max(o, stop)), t
        if quick and t < te + quick[1] * MIN1 and lo <= E * (1 - (quick[0] + SH.THRU) / 100):
            return "QTP", float(quick[0] - SH.FEE_IN - SH.FEE_MK - se), t
        if lo <= tpl:
            return "TP", float(tp - SH.FEE_IN - SH.FEE_MK - se), t
        best = min(best, lo)
    return "PENDING", np.nan, None


VARIANTS = [  # (name, kwargs builder(tp0, atr), source of the backtest verdict)
    ("Exit B (today: TP 10 · SL 6 · 24 h)", lambda tp0, atr: dict(tp=tp0), "—"),
    ("TP 8", lambda tp0, atr: dict(tp=min(8.0, tp0)), "DL 603: +0.81 vs +0.93 /fill"),
    ("TP 5", lambda tp0, atr: dict(tp=min(5.0, tp0)), "DL 603: +0.60 vs +0.93"),
    ("TP 4", lambda tp0, atr: dict(tp=min(4.0, tp0)), "DL 728/732: Δ −0.46, 0/7 half-years"),
    ("Quick TP +4 % ≤ 5 min (1m approx.)", lambda tp0, atr: dict(tp=tp0, quick=(4.0, 5)), "DL 721: −0.15 /fill"),
    ("Trail +2 % · 0.5×ATR (DL 647)", lambda tp0, atr: dict(tp=tp0, trail=(2.0, 0.5, atr)), "DL 645: HOLDOUT Δ −0.19 … −0.67"),
    ("Trail +3 % · 1×ATR", lambda tp0, atr: dict(tp=tp0, trail=(3.0, 1.0, atr)), "DIST_EXIT 11-18: below Exit B"),
    ("Breakeven stop after +3 %", lambda tp0, atr: dict(tp=tp0, be_at=3.0), "11-18 short exits: refuted"),
    ("Breakeven stop after +5 %", lambda tp0, atr: dict(tp=tp0, be_at=5.0), "11-18 short exits: refuted"),
    ("Early cut 1 h if ≥ 3 % against", lambda tp0, atr: dict(tp=tp0, cut=(60, 3.0)), "DL 753 ⑪: +0.007 %/day, chance-sized"),
    ("Time stop 6 h", lambda tp0, atr: dict(tp=tp0, tstop_h=6), "DL 616/773: fail"),
    ("Time stop 12 h", lambda tp0, atr: dict(tp=tp0, tstop_h=12), "DL 616/773: fail"),
]


def cohort(exp):
    P = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"), parse_dates=["o", "cl"])
    P = P[(P.s == "DISTRIBUTION_SHORT")]
    o = pd.read_csv(exp, low_memory=False)
    o = o[(o.entry_strategy == "DISTRIBUTION_SHORT") & (o.status == "CLOSED")].copy()
    o["o"] = pd.to_datetime(o.opened_at)
    o["k"] = o.pair + o.o.dt.strftime("%m-%d %H:%M")
    P["k"] = P.pair + P.o.dt.strftime("%m-%d %H:%M")
    blocked = set(P.k[P.blk.fillna("") != ""])
    o["kept"] = ~o.k.isin(blocked)
    o["era"] = np.where(o.o <= P.o.max(), "≤ 12-14", "12-15 →")
    return o.sort_values("o").reset_index(drop=True)


def boot_p(d, day, B=4000):
    g = pd.Series(d).groupby(day).apply(list).tolist()
    m = np.array([np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(B)])
    return float((m > 0).mean())


def risk(nets, days_close, d0, d1):
    days = np.arange(d0, d1 + 1)
    r = pd.Series(nets).groupby(days_close).sum().reindex(days, fill_value=0.0).values * X / 100
    eq = np.cumprod(1 + r)
    return (eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100, r.min() * 100


def main(exp):
    o = cohort(exp)
    now = int(time.time() * 1000)
    bud = LS.Budget()
    TH = SH._TH_NS
    recs = []
    for r in o.itertuples():
        E = SH._f(r.entry_price)
        slip = SH._f(getattr(r, "entry_dist_model_slip_pct", None)) or 0.0
        tp0, sl = row_levels(r, TH)
        es = entry_leg_slip(slip, getattr(r, "entry_depth_mode", None), SH._f(getattr(r, "entry_depth_walk_pct", None)))
        atr = SH._f(getattr(r, "entry_dist_atr_pct", None))
        te = int(r.o.value // 1_000_000)
        bars = SH.fetch_bars(r.pair, te, now, bud)
        row = dict(pair=r.pair.replace("USDT", ""), o=r.o, kept=r.kept, era=r.era, booked=r.pnl_percentage,
                   fund=(SH._f(getattr(r, "funding_fee_usd", None)) or 0.0) / (SH._f(r.notional_value) or np.nan) * 100,
                   peak=SH._f(getattr(r, "peak_pnl", None)), tp0=tp0, sl=sl, te=te)
        for name, kw, _ in VARIANTS:
            k = kw(tp0, atr)
            if "trail" in k and not (atr and atr > 0):
                w, v, x = "UNPRICED", np.nan, None
            else:
                w, v, x = walk_g(bars, E, te, k.pop("tp"), sl, slip, es, **k) if bars else ("UNPRICED", np.nan, None)
            row[name] = v
            row[name + "|why"] = w
            row[name + "|day"] = (x // DAY) if x else np.nan
        recs.append(row)
    D = pd.DataFrame(recs)
    D.to_pickle(os.path.join(R, "reports", "DIST_EXIT_DEEPDIVE_2026-12-19_rows.pkl"))
    base = VARIANTS[0][0]
    L = ["# DIST shadow-exit deep dive — current batch on today's filters (2026-12-19)\n",
         "Code: `scripts/DIST_EXIT_DEEPDIVE_2026-12-19.py`. Same 1m walk for every exit, from the real fill price (scout DIST_TP_SHADOW "
         "conventions; no funding in the walks). %/day = daily compound at today's DIST size (0.61), every calendar day 11-18 → today.\n"]
    out = []
    for scope, M in (("kept on today's filters", D[D.kept]), ("all as traded", D)):
        M = M[M[base].notna()]
        d0 = int(M.te.min() // DAY)
        d1 = int(max(np.nanmax(M[[n + "|day" for n, _, _ in VARIANTS]].values), M.te.max() // DAY))
        par = (M[base] - (M.booked - M.fund)).abs().median()
        L.append(f"## {scope}: {len(M)} fills on {M.o.dt.normalize().nunique()} days · parity Exit B walk vs booked (funding removed): "
                 f"median |gap| {par:.2f} pts\n")
        L.append("| exit | WR | avg % | Σ % | Δ vs Exit B (Σ) | better / worse fills | P(Δ > 0) | Σ Δ without best fill | %/day | max DD | worst day | backtest verdict (prior DL) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for name, _, bt in VARIANTS:
            v = M[name].values
            d = v - M[base].values
            dc, dd, wd = risk(v, M[name + "|day"].fillna(M.te // DAY).astype(int).values, d0, d1)
            changed = np.nansum(np.abs(d)) > 1e-9
            p = boot_p(np.nan_to_num(d), (M.te // DAY).values) if (name != base and changed) else np.nan
            loo = np.sort(d[~np.isnan(d)])[:-1].sum() if name != base else np.nan
            L.append(f"| {name} | {np.nanmean(v > 0) * 100:.0f} % | {np.nanmean(v):+.2f} | {np.nansum(v):+.1f} | "
                     f"{np.nansum(d):+.1f} | {(d > 0.01).sum()} / {(d < -0.01).sum()} | {('=' if name != base else '') if p != p else f'{p:.2f}'} | "
                     f"{'' if loo != loo else f'{loo:+.1f}'} | {dc:+.3f} | {dd:.1f} % | {wd:.1f} % | {bt} |")
            if scope.startswith("kept"):
                out.append((name, np.nansum(d), p))
        L.append("")
        if scope.startswith("kept"):
            L.append("Exit mix (kept): " + " · ".join(f"{n.split(' (')[0]}: " + ", ".join(f"{k} {c}" for k, c in M[n + '|why'].value_counts().items())
                                                    for n, _, _ in VARIANTS[:1]) + "\n")
            for era, g in M.groupby("era"):
                L.append(f"- era {era}: {len(g)} fills · Exit B {g[base].mean():+.2f} · best alternative by Σ: "
                         + max(((n, (g[n] - g[base]).sum()) for n, _, _ in VARIANTS[1:]), key=lambda t: t[1])[0]
                         + f" ({max((g[n] - g[base]).sum() for n, _, _ in VARIANTS[1:]):+.1f})")
            w, l_ = M[base][M[base] > 0], M[base][M[base] <= 0]
            L.append(f"\nPath anatomy (kept, Exit B walk): winners {len(w)} avg {w.mean():+.2f} · losers {len(l_)} avg {l_.mean():+.2f} · "
                     f"breakeven WR {(-l_.mean()) / (w.mean() - l_.mean()) * 100:.0f} % vs observed {(M[base] > 0).mean() * 100:.0f} % · "
                     f"losers that were ≥ +3 % first: {int(((M[base] <= 0) & (M.peak >= 3)).sum())} of {len(l_)} · "
                     f"funding Σ {M.fund.sum():+.2f} pts (negative = paid)\n")
    L.append("## Every fill (kept on today's filters) — net % per exit\n")
    names = [n for n, _, _ in VARIANTS]
    short = ["ExitB", "TP8", "TP5", "TP4", "QTP", "Tr2", "Tr3", "BE3", "BE5", "Cut1h", "T6h", "T12h"]
    L.append("| fill | booked | peak | " + " | ".join(short) + " |")
    L.append("|---" * (len(short) + 3) + "|")
    for r in D[D.kept].itertuples(index=False):
        rr = dict(zip(D.columns, r))
        L.append(f"| {rr['pair']} {rr['o']:%m-%d %H:%M} | {rr['booked']:+.2f} | {rr['peak'] if rr['peak'] is not None else float('nan'):+.1f} | "
                 + " | ".join(f"{rr[n]:+.2f}" for n in names) + " |")
    write_keep(OUT, "\n".join(L) + "\n", "## What it means")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
