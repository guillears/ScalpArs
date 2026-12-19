#!/usr/bin/env python3
"""EXH / DIST "lower the TP after X hours" (pre-registered: reports/SHORT_TP_DECAY_2026-12-19_PREREG.md). Research only.

Backtest (today's stack, 1m): DIST = DL 752 V0 fills re-walked with the DIST_EXIT_PARITY walker semantics (stop first at max(open, stop),
TP on low ≤ line − tick books the line, time exit = close of the last bar < te + 24 h; costs DEPM.cost without funding). EXH = the DL 769
today's-stack keys re-walked with the THEORY6 walk_exh semantics (bar close times, stop −sl − 0.19, TP tp − 0.065, 24 h mid − 0.19).
Each walker's no-decay run is checked against the study's net0 (kind equal ∧ |gap| ≤ 0.5, funding aside) before any decay number.
Batch: current-batch fills kept on today's filters, real 1m futures path, scout DIST_TP_SHADOW walker conventions.
Usage: venv/bin/python -I scripts/SHORT_TP_DECAY_2026-12-19.py <orders export>"""
import importlib
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
OUT = os.path.join(R, "reports", "SHORT_TP_DECAY_2026-12-19.md")
DATA = os.path.join(R, "reports", "SHORT_TP_DECAY_2026-12-19_data")
os.makedirs(DATA, exist_ok=True)
MIN, H1, DAY = 60_000, 3_600_000, 86_400_000
XS, LS_ = (2, 4, 8, 12), (5.0, 3.0, 1.0)
CELLS = [(x, l) for x in XS for l in LS_]
SIZE = 0.609375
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


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


# ───────────── walkers ─────────────
def walk_dist(t, o, h, l, c, E, te, tp, sl, tick, dx=None, dl=None):
    """DEPM.walk (V0) + decay: on bars opening ≥ te + dx h the TP line is dl % (if below tp); a bar opening ≥ that time with its open
    already ≥ dl % in profit exits at the open (taker). → (kind, gross %, exit ms)."""
    end = te + 24 * H1
    own = E * (1 + sl / 100)
    last = None
    armed_t = te + dx * H1 if (dx is not None and dl < tp) else None
    first_decay = True
    for i in range(len(t)):
        if t[i] >= end:
            break
        line_pct = tp
        if armed_t is not None and t[i] >= armed_t:
            line_pct = dl
            if first_decay:
                first_decay = False
                if o[i] <= E * (1 - dl / 100):
                    return "DECAY_MKT", -(o[i] / E - 1) * 100, int(t[i])
        if h[i] >= own:
            return "STOP", -(max(o[i], own) / E - 1) * 100, int(t[i])
        if l[i] <= E * (1 - line_pct / 100) - tick:
            return ("TP" if line_pct == tp else "DECAY_TP"), line_pct, int(t[i])
        last = i
    if last is None:
        return "PENDING", np.nan, None
    return "TIME", -(c[last] / E - 1) * 100, int(min(end, t[last] + MIN))


def cost_dist(kind, gross):
    if kind in ("TP", "DECAY_TP"):
        return gross - 0.05 - 0.02 - 0.10
    return gross - 0.05 - 0.05 - 0.10 - 0.10


QFEE, SFEE = 0.065, 0.19


def walk_exh(tc, o, lo, hi, cl, E, sl, tp, te, dx=None, dl=None):
    """THEORY6 walk_exh (bar CLOSE times tc) as a loop + decay: bars whose OPEN (tc − 1 min) ≥ te + dx h use the line dl; the first such bar
    with its open already ≥ dl in profit exits at the open (− SFEE). Stop first on a shared bar. → (kind, net %, exit ms)."""
    armed_t = te + dx * H1 if (dx is not None and dl < tp) else None
    first = True
    for i in range(len(tc)):
        line = tp
        if armed_t is not None and tc[i] - MIN >= armed_t:
            line = dl
            if first:
                first = False
                if (E - o[i]) / E * 100 >= dl:
                    return "DECAY_MKT", (E - o[i]) / E * 100 - SFEE, int(tc[i])
        if (hi[i] - E) / E * 100 >= sl:
            return "STOP", -sl - SFEE, int(tc[i])
        if (E - lo[i]) / E * 100 > line:
            return ("TP" if line == tp else "DECAY_TP"), line - QFEE, int(tc[i])
    return "TIME", (E - (lo[-1] + hi[-1]) / 2) / E * 100 - SFEE, int(tc[-1])


# ───────────── backtest cohorts ─────────────
def bt_dist():
    DS = importlib.import_module("dist_exit_sim")
    NS = importlib.import_module("nospot_exit_sim")
    M = pd.read_csv(os.path.join(R, "reports", "DIST_EXIT_PARITY_2026-12-14_data", "bt_fills.csv.gz"))
    ref = pd.read_csv(os.path.join(R, "reports", "THEORY6_ADD1_2026-12-14_data", "bt_dist.csv.gz"))[["pair", "te", "why0", "net0"]]
    ref = ref.rename(columns={"te": "entry_ms"})
    M = M.merge(ref, on=["pair", "entry_ms"], how="inner")
    rows = []
    for pair, sub in M.groupby("pair"):
        days = sorted({int(T) // DAY + k for T in sub.entry_ms.values for k in range(-1, 3)})
        one, okd = DS.load1m(pair, days)
        if one is None:
            continue
        t, o, h, l, c = one
        tick = NS.tick_of(*one[1:5])
        for r in sub.itertuples():
            T = int(r.entry_ms)
            a = int(np.searchsorted(t, T))
            if a >= len(t) or t[a] != T:
                continue
            b = int(np.searchsorted(t, T + 25 * H1))
            tt, oo, hh, ll, cc = t[a:b], o[a:b], h[a:b], l[a:b], c[a:b]
            E = float(oo[0])
            k0, g0, x0 = walk_dist(tt, oo, hh, ll, cc, E, T, r.tp0, r.sl0, tick)
            rec = dict(pair=pair, te=T, why0=r.why0, net0=r.net0, k=k0, base=cost_dist(k0, g0), x_base=x0)
            for dx, dl in CELLS:
                k, g, x = walk_dist(tt, oo, hh, ll, cc, E, T, r.tp0, r.sl0, tick, dx, dl)
                rec[f"{dx}_{dl:g}"], rec[f"{dx}_{dl:g}|k"], rec[f"{dx}_{dl:g}|x"] = cost_dist(k, g), k, x
            rows.append(rec)
    return pd.DataFrame(rows)


def bt_exh():
    SB = _mod("SB", "SHORT_AFTER_BTC_DROP_2026-12-17.py")
    keys = SB.exh_bt()[["pair", "entry_ms"]]
    C = importlib.import_module("STATE_EXIT_2026-11-21_common")
    G = pd.read_csv(os.path.join(R, "reports", "EXH_E2_GRID_2026-12-12_bt.csv"))
    Kp = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_crowded_2d.pkl"))
    Kp = Kp[~(Kp.btc_fund < 0)].drop_duplicates(["pair", "entry_ms"])
    G = G.merge(Kp[["pair", "entry_ms", "sl", "atrp"]], on=["pair", "entry_ms"], how="left")
    G = G.merge(keys, on=["pair", "entry_ms"], how="inner").drop_duplicates(["pair", "entry_ms"])
    rows = []
    for r in G.itertuples():
        T = int(r.entry_ms)
        a = C.k1m(r.pair, T, T + DAY)
        if a is None or not len(a["t"]) or int(a["t"][0]) != T or len(a["t"]) < 600:
            continue
        t, o, h, l, c = a["t"], a["o"], a["h"], a["l"], a["c"]
        E, sl, tp = float(o[0]), float(r.sl), min(20 * float(r.atrp), 7.0)
        tc = t + MIN
        k0, n0, x0 = walk_exh(tc, o, l, h, c, E, sl, tp, T)
        rec = dict(pair=r.pair, te=T, why0=k0, net0=r.w7, k=k0, base=n0, x_base=x0)
        for dx, dl in CELLS:
            k, n, x = walk_exh(tc, o, l, h, c, E, sl, tp, T, dx, dl)
            rec[f"{dx}_{dl:g}"], rec[f"{dx}_{dl:g}|k"], rec[f"{dx}_{dl:g}|x"] = n, k, x
        rows.append(rec)
    return pd.DataFrame(rows)


# ───────────── batch ─────────────
def batch(exp):
    DD = _mod("DD", "DIST_EXIT_DEEPDIVE_2026-12-19.py")
    SH = DD.SH
    LSm = importlib.import_module("scout_long_stop4")
    from services.distribution import row_levels
    from services.exhaustion import entry_leg_slip
    P = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"), parse_dates=["o"])
    P["k"] = P.pair + P.o.dt.strftime("%m-%d %H:%M") + P.s
    blocked = set(P.k[P.blk.fillna("") != ""])
    o = pd.read_csv(exp, low_memory=False)
    o = o[o.entry_strategy.isin(["DISTRIBUTION_SHORT", "EXHAUSTION_SHORT"]) & (o.status == "CLOSED")].copy()
    o["o"] = pd.to_datetime(o.opened_at)
    o = o[~(o.pair + o.o.dt.strftime("%m-%d %H:%M") + o.entry_strategy).isin(blocked)]
    now, bud, rows = int(time.time() * 1000), LSm.Budget(), []
    for r in o.sort_values("o").itertuples():
        E = SH._f(r.entry_price)
        if r.entry_strategy == "DISTRIBUTION_SHORT":
            slip = SH._f(getattr(r, "entry_dist_model_slip_pct", None)) or 0.0
            tp0, sl = row_levels(r, SH._TH_NS)
        else:
            slip = SH._f(getattr(r, "entry_exh_model_slip_pct", None)) or 0.0
            tp0, sl = SH._f(r.entry_exh_tp_pct), SH._f(r.entry_exh_sl_pct)
        es = entry_leg_slip(slip, getattr(r, "entry_depth_mode", None), SH._f(getattr(r, "entry_depth_walk_pct", None)))
        te = int(r.o.value // 1_000_000)
        bars = SH.fetch_bars(r.pair, te, now, bud)
        if not bars or not (tp0 and sl):
            continue
        b0 = DD.walk_g(bars, E, te, tp0, sl, slip, es)
        rec = dict(s=r.entry_strategy, pair=r.pair, o=r.o, te=te, booked=r.pnl_percentage, base=b0[1], k=b0[0],
                   x_base=b0[2])
        for dx, dl in CELLS:
            rec[f"{dx}_{dl:g}"], rec[f"{dx}_{dl:g}|k"], rec[f"{dx}_{dl:g}|x"] = decay_g(SH, bars, E, te, tp0, sl, slip, es, dx, dl)
        rows.append(rec)
    return pd.DataFrame(rows)


def decay_g(SH, bars, E, te, tp, sl, slip, es, dx, dl):
    """scout walk_x conventions + decay (same rule as the backtest walkers)."""
    b = [q for q in bars if int(q[0]) >= int(te) // MIN * MIN + MIN]
    s = max(float(slip or 0.0), 0.0)
    se = s if es is None else max(float(es), 0.0)
    sx = max(s, SH.EXIT_SLIP_MIN)
    own = E * (1 + sl / 100)
    taker = lambda px: float(-(px / E - 1) * 100 - SH.FEE_IN - SH.FEE_TK - se - sx)
    armed_t = te + dx * H1 if dl < tp else None
    first = True
    for q in b:
        t, op, hi, lo = int(q[0]), float(q[1]), float(q[2]), float(q[3])
        if t >= te + 24 * H1:
            return taker(op), "TIME", t
        line = tp
        if armed_t is not None and t >= armed_t:
            line = dl
            if first:
                first = False
                if op <= E * (1 - dl / 100):
                    return taker(op), "DECAY_MKT", t
        if hi >= own:
            return taker(max(op, own)), "STOP", t
        if lo <= E * (1 - (line + SH.THRU) / 100):
            return float(line - SH.FEE_IN - SH.FEE_MK - se), ("TP" if line == tp else "DECAY_TP"), t
    return np.nan, "PENDING", None


# ───────────── reads ─────────────
def risk(net, xms, d0, d1):
    days = np.arange(d0, d1 + 1)
    r = pd.Series(np.asarray(net, float)).groupby((np.asarray(xms, "int64") // DAY)).sum().reindex(days, fill_value=0.0).values * SIZE / 100
    eq = np.cumprod(1 + r)
    return (eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100


def interval(d, day, lvl):
    s = pd.DataFrame(dict(d=d, k=day)).groupby("k").d.agg(["sum", "size"])
    S, N = s["sum"].values, s["size"].values
    m = [S[i].sum() / N[i].sum() for i in (rng.integers(0, len(S), len(S)) for _ in range(3000))]
    a = (1 - lvl) / 2 * 100
    return np.percentile(m, [a, 100 - a])


def table(G, label, backtest):
    L = []
    d0, d1 = int(G.te.min() // DAY), int(np.nanmax([G.x_base.max()] + [G[f"{x}_{l:g}|x"].max() for x, l in CELLS]) // DAY)
    b_dcr, b_dd = risk(G.base, G.x_base, d0, d1)
    L.append(f"| cell (after X h → TP L) | changed fills | saved (Δ>0) · Σ | cut (Δ<0) · Σ | Δ / fill | interval{' (Bonferroni 99.58 %)' if backtest else ' (90 %)'} | "
             f"{'half-years Δ>0 | ' if backtest else ''}Σ Δ w/o best 5 % | %/day {b_dcr:+.3f} → | max DD {b_dd:.1f} → | verdict |")
    L.append("|---" * (11 if backtest else 10) + "|")
    res = {}
    hy = pd.to_datetime(G.te, unit="ms")
    hy = (hy.dt.year.astype(str) + "-H" + np.where(hy.dt.month <= 6, "1", "2")).values
    for x, l in CELLS:
        c = f"{x}_{l:g}"
        dlt = (G[c] - G.base).values
        ch = np.abs(dlt) > 1e-9
        lo, hi = interval(dlt, (G.te // DAY).values, 1 - 0.05 / 12 if backtest else 0.90)
        per = pd.Series(dlt).groupby(hy).mean()
        cd = np.sort(dlt[ch])
        kk = max(1, int(round(0.05 * len(cd)))) if len(cd) else 0
        wo = cd[:-kk].sum() if len(cd) > kk else 0.0
        a_dcr, a_dd = risk(G[c], G[c + "|x"].fillna(G.x_base), d0, d1)
        ok = backtest and dlt.mean() > 0 and lo > 0 and (per > 0).sum() >= 5 and a_dcr >= b_dcr and a_dd >= b_dd and wo > 0
        res[c] = (dlt.mean(), ok)
        L.append(f"| {x} h → {l:g} % | {int(ch.sum())} | {int((dlt > 1e-9).sum())} · {dlt[dlt > 0].sum():+.1f} | {int((dlt < -1e-9).sum())} · {dlt[dlt < 0].sum():+.1f} | "
                 f"{dlt.mean():+.3f} | {lo:+.3f} … {hi:+.3f} | {f'{(per > 0).sum()}/{len(per)} | ' if backtest else ''}{wo:+.1f} | {a_dcr:+.3f} | {a_dd:.1f} | "
                 f"{('PASS' if ok else 'fail') if backtest else ('better' if dlt.sum() > 0 else 'worse' if dlt.sum() < 0 else '=')} |")
    return L, res


def main(exp):
    L = ["# EXH / DIST — lower the TP after X hours (2026-12-19)\n",
         "Pre-registration: `reports/SHORT_TP_DECAY_2026-12-19_PREREG.md` (unchanged). Code: `scripts/SHORT_TP_DECAY_2026-12-19.py`. "
         "Δ = decay − today on the same walker, net % per fill, no funding in the walks. %/day = daily compound at size 0.61.\n"]
    verdict = {}
    for name, fn in (("DIST", bt_dist), ("EXH", bt_exh)):
        f = os.path.join(DATA, f"bt_{name}.pkl")
        G = pd.read_pickle(f) if os.path.exists(f) else fn()
        G.to_pickle(f)
        n0 = len(G)
        ref = pd.read_csv(os.path.join(R, "reports", "THEORY6_ADD1_2026-12-14_data", f"bt_{name.lower()}.csv.gz"), usecols=["pair", "te", "why0"])
        G = G.drop(columns="why0").merge(ref.drop_duplicates(["pair", "te"]), on=["pair", "te"], how="left")
        par = G.k.str.upper().str[:4] == G.why0.astype(str).str.upper().str[:4]     # outcome kind vs the THEORY6 study (net0 carries funding)
        gap = (G.base - G.net0).abs()
        G = G[par].reset_index(drop=True)
        hold = (G.x_base - G.te) / H1
        L.append(f"## {name} backtest (today's stack) — {len(G)} fills ({n0 - len(G)} dropped: walk exit kind ≠ the THEORY6 study's) · "
                 f"|walk − study net| median {gap.median():.2f} (the study's net carries funding; the walks do not)\n")
        L.append(f"Today's exit on these fills: avg {G.base.mean():+.2f} · exits {G.k.value_counts().to_dict()} · median hold TP "
                 f"{hold[G.k == 'TP'].median():.1f} h vs STOP {hold[G.k == 'STOP'].median():.1f} h.\n")
        T, res = table(G, name, True)
        L += T + [""]
        verdict[name] = res
    B = batch(exp)
    B.to_pickle(os.path.join(DATA, "batch.pkl"))
    for s, g in B.groupby("s"):
        g = g.reset_index(drop=True)
        par = (g.base - g.booked).abs().median()
        L.append(f"## {s} — current batch on today's filters: {len(g)} fills · parity walk vs booked median |gap| {par:.2f} (booked carries funding)\n")
        T, _ = table(g, s, False)
        L += T + [""]
    L.append("## Verdict\n")
    for name, res in verdict.items():
        best = max(res.items(), key=lambda kv: kv[1][0])
        L.append(f"- {name}: {sum(ok for _, ok in res.values())} of {len(res)} cells pass · best Δ / fill {best[0]} {best[1][0]:+.3f}")
    write_keep(OUT, "\n".join(L) + "\n", "## What it means")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
