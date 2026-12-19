#!/usr/bin/env python3
"""EXH / DIST with the WILLY exit and trailing versions (pre-registered: reports/SHORT_WILLY_EXIT_2026-12-19_PREREG.md). Research only.

Variants (Δ vs today's exit on the same path): W_EXACT (TP +1.25 net maker · stop −4 net · late TP +0.25 from 30 min · 90 min cap) ·
W_RUNNER (stop −4 · late +0.25 from 30 min before arming · arms at net +1.22 → line max(best net − 2 × ATR5m, +0.10) · 90 min cap) ·
W_RUNNER_OWN (today's exit + the runner trail armed at +1.25) · M_TRAIL (own stop, no TP, arm +0.40 → max(best − 1 × ATR5m, +0.10), 24 h).
Datasets: current batch on today's filters (real 1m futures path, scout conventions, ATR5m = the entry_atr_pct stamp) · backtest today's
stack (DIST DL 752 V0 / EXH DL 769 keys; ATR5m rebuilt from 1m → 5m Wilder ATR(14) before the entry, checked against the stamp on the batch).
Each dataset keeps its own reference walker for TODAY's exit (parity shown) and its own fee / TP-touch conventions for the variants.
Usage: venv/bin/python -I scripts/SHORT_WILLY_EXIT_2026-12-19.py <orders export>"""
import importlib
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
OUT = os.path.join(R, "reports", "SHORT_WILLY_EXIT_2026-12-19.md")
DATA = os.path.join(R, "reports", "SHORT_WILLY_EXIT_2026-12-19_data")
os.makedirs(DATA, exist_ok=True)
MIN, H1, DAY = 60_000, 3_600_000, 86_400_000
SIZE = 0.609375
VARS = ["W_EXACT", "W_RUNNER", "W_RUNNER_OWN", "M_TRAIL"]
rng = np.random.default_rng(19)


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def write_keep(path, text, marker):
    tail = ""
    if os.path.exists(path):
        old = open(path).read()
        i = old.find(marker)
        if i >= 0:
            tail = "\n" + old[i:]
    open(path, "w").write(text + tail)


def atr5m(t, h, l, c, T, n=14):
    """Wilder ATR(14) % of the last CLOSED 5m bar before T, from 1m bars (8 h window)."""
    m = (t >= T - 8 * H1) & (t < T)
    if m.sum() < 100:
        return np.nan
    df = pd.DataFrame(dict(b=(t[m] // (5 * MIN)), h=h[m], l=l[m], c=c[m]))
    df = df[df.b < T // (5 * MIN)]                         # closed 5m bars only (review)
    g = df.groupby("b").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
    pc = g.c.shift(1)
    tr = np.maximum(g.h - g.l, np.maximum((g.h - pc).abs(), (g.l - pc).abs())).dropna().values
    if len(tr) < n + 5:
        return np.nan
    a = tr[:n].mean()
    for x in tr[n:]:
        a = (a * (n - 1) + x) / n
    return float(a / g.c.values[-1] * 100)


class Cost:
    """per-dataset conventions: net of a maker TP at gross g, net of a taker exit at gross g, TP touch test."""
    def __init__(self, mk, tk, touch):
        self.mk, self.tk, self.touch = mk, tk, touch      # mk / tk = cost points; touch(low_px, line_px) → bool


def walk_v(t, o, h, l, E, te, cst, var, own_tp, own_sl, atr):
    """generic short walk for the 4 variants. Bars [t open ms, o, h, l]; from the first bar given. Per bar: time cap at the open →
    stop / trail on the HIGH (gap → the open) → TP on the LOW → best low update. Net % booked."""
    g = lambda px: -(px / E - 1) * 100
    taker = lambda px: g(px) - cst.tk
    px_of_net_tk = lambda net: E * (1 - (net + cst.tk) / 100)
    px_of_net_mk = lambda net: E * (1 - (net + cst.mk) / 100)
    if var in ("W_EXACT", "W_RUNNER"):
        stop_px, hold, tp = px_of_net_tk(-4.0), 90 * MIN, 1.25
    else:
        stop_px, hold, tp = E * (1 + own_sl / 100), 24 * H1, (own_tp if var == "W_RUNNER_OWN" else None)
    best, armed, moved = E, False, False
    for i in range(len(t)):
        ti = int(t[i])
        if ti >= te + hold:
            return taker(o[i]), "CAP" if hold < 24 * H1 else "TIME", ti
        peak = taker(best)                                   # best net so far (taker basis), from EARLIER bars
        if var == "W_RUNNER" and not armed and g(best) - cst.mk >= 1.25:      # engine arm_at = T − (taker − maker) on the taker net = maker net ≥ T
            armed = True
        if var == "W_RUNNER_OWN" and not armed and g(best) - cst.mk >= 1.25:
            armed = True
        if var == "M_TRAIL" and not armed and peak >= 0.40:
            armed = True
        line_px = stop_px
        if armed:
            k = 1.0 if var == "M_TRAIL" else 2.0
            pk = max(peak, 1.25 - (cst.tk - cst.mk)) if var != "M_TRAIL" else peak   # engine: the peak is at least the target once armed
            ln = max(pk - k * atr, 0.10)
            line_px = min(line_px, px_of_net_tk(ln))
        if h[i] >= line_px:
            why = "STOP" if line_px >= stop_px - 1e-12 else "TRAIL"
            # (review) a trail line raised by the PREVIOUS bar's new low was crossed inside that bar → book the line, not this open
            fill = line_px if (why == "TRAIL" and moved) else max(o[i], line_px)
            return taker(fill), why, ti
        if not armed or var == "W_RUNNER_OWN":
            cur_tp = tp
            if var in ("W_EXACT", "W_RUNNER") and ti >= te + 30 * MIN:
                cur_tp = 0.25
            if var == "W_RUNNER" and not armed and cur_tp == 1.25:
                cur_tp = None                                # the runner does not sell at the target: it arms (checked next bar)
            if cur_tp is not None and cst.touch(l[i], px_of_net_mk(cur_tp)):
                return cur_tp, ("TP" if cur_tp >= 1.25 else "LATE_TP"), ti
        moved = l[i] < best
        best = min(best, l[i])
    return np.nan, "PENDING", None


# ───────────── backtest ─────────────
_BUD = {}


def atr_fapi(pair, T):
    LSm = importlib.import_module("scout_long_stop4")
    bud = _BUD.setdefault("b", LSm.Budget())
    pre = LSm.fapi_klines(pair, "1m", (T // MIN - 8 * 60) * MIN, 900, bud, os.path.join(R, "reports", "backtest_cache", "scout_dist_tp"),
                          int(time.time() * 1000), fetch=True)
    if not pre:
        return np.nan
    a = np.asarray([q[:5] for q in pre], float)
    return atr5m(a[:, 0], a[:, 2], a[:, 3], a[:, 4], T)

def bt_dist():
    DS, NS = importlib.import_module("dist_exit_sim"), importlib.import_module("nospot_exit_sim")
    TD = _mod("TD", "SHORT_TP_DECAY_2026-12-19.py")
    M = pd.read_csv(os.path.join(R, "reports", "DIST_EXIT_PARITY_2026-12-14_data", "bt_fills.csv.gz"))
    rows = []
    for pair, sub in M.groupby("pair"):
        days = sorted({int(T) // DAY + k for T in sub.entry_ms.values for k in range(-1, 3)})
        one, okd = DS.load1m(pair, days)
        if one is None:
            continue
        t, o, h, l, c = one
        tick = NS.tick_of(*one[1:5])
        cst = Cost(0.05 + 0.02 + 0.10, 0.05 + 0.05 + 0.10 + 0.10, lambda lo, px, tick=tick: lo <= px - tick)
        for r in sub.itertuples():
            T = int(r.entry_ms)
            a = int(np.searchsorted(t, T))
            if a >= len(t) or t[a] != T:
                continue
            b = int(np.searchsorted(t, T + 25 * H1))
            E = float(o[a])
            k0, g0, x0 = TD.walk_dist(t[a:b], o[a:b], h[a:b], l[a:b], c[a:b], E, T, r.tp0, r.sl0, tick)
            atr = atr5m(t, h, l, c, T)
            if atr != atr:                                   # (review) day −1 missing from the local cache → public fapi 1m, cached
                atr = atr_fapi(pair, T)
            rec = dict(pair=pair, te=T, base=TD.cost_dist(k0, g0), k=k0, x_base=x0, atr=atr)
            for v in VARS:
                n, w, x = walk_v(t[a:b], o[a:b], h[a:b], l[a:b], E, T, cst, v, r.tp0 - cst.mk, r.sl0, atr) if atr == atr else (np.nan, "NOATR", None)
                rec[v], rec[v + "|k"], rec[v + "|x"] = n, w, x
            rows.append(rec)
    return pd.DataFrame(rows)


def bt_exh():
    TD = _mod("TD", "SHORT_TP_DECAY_2026-12-19.py")
    SB = _mod("SB", "SHORT_AFTER_BTC_DROP_2026-12-17.py")
    C = importlib.import_module("STATE_EXIT_2026-11-21_common")
    keys = SB.exh_bt()[["pair", "entry_ms"]]
    G = pd.read_csv(os.path.join(R, "reports", "EXH_E2_GRID_2026-12-12_bt.csv"))
    Kp = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_crowded_2d.pkl"))
    Kp = Kp[~(Kp.btc_fund < 0)].drop_duplicates(["pair", "entry_ms"])
    G = G.merge(Kp[["pair", "entry_ms", "sl", "atrp"]], on=["pair", "entry_ms"], how="left")
    G = G.merge(keys, on=["pair", "entry_ms"], how="inner").drop_duplicates(["pair", "entry_ms"])
    cst = Cost(TD.QFEE, TD.SFEE, lambda lo, px: lo < px)
    rows = []
    for r in G.itertuples():
        T = int(r.entry_ms)
        a = C.k1m(r.pair, T - 8 * H1, T + DAY + H1)
        if a is None or not len(a["t"]):
            continue
        t, o, h, l, c = (np.asarray(a[k], float) for k in ("t", "o", "h", "l", "c"))
        j = int(np.searchsorted(t, T))
        if j >= len(t) or int(t[j]) != T or len(t) - j < 600:
            continue
        E, sl, tp = float(o[j]), float(r.sl), min(20 * float(r.atrp), 7.0)
        e = int(np.searchsorted(t, T + DAY))                 # today's walker reads exactly [T, T + 24 h) as in THEORY6
        k0, n0, x0 = TD.walk_exh(t[j:e] + MIN, o[j:e], l[j:e], h[j:e], c[j:e], E, sl, tp, T)
        atr = atr5m(t, h, l, c, T)
        rec = dict(pair=r.pair, te=T, base=n0, k=k0, x_base=x0, ref=r.w7, atr=atr)
        for v in VARS:
            n, w, x = walk_v(t[j:], o[j:], h[j:], l[j:], E, T, cst, v, tp - TD.QFEE, sl, atr) if atr == atr else (np.nan, "NOATR", None)
            rec[v], rec[v + "|k"], rec[v + "|x"] = n, w, x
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
    now, bud, rows, atrchk = int(time.time() * 1000), LSm.Budget(), [], []
    cache = os.path.join(R, "reports", "backtest_cache", "scout_dist_tp")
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
        atr = SH._f(r.entry_atr_pct)
        pre = LSm.fapi_klines(r.pair, "1m", (te // MIN - 8 * 60) * MIN, 900, bud, cache, now, fetch=True)
        if pre:
            a = np.asarray([q[:5] for q in pre], float)
            atrchk.append((atr, atr5m(a[:, 0], a[:, 2], a[:, 3], a[:, 4], te)))
        b0 = DD.walk_g(bars, E, te, tp0, sl, slip, es)
        bb = np.asarray([q[:5] for q in bars if int(q[0]) >= te // MIN * MIN + MIN], float)
        se, sx = (slip if es is None else max(float(es), 0.0)), max(slip, SH.EXIT_SLIP_MIN)
        cst = Cost(SH.FEE_IN + SH.FEE_MK + se, SH.FEE_IN + SH.FEE_TK + se + sx,
                   lambda lo, px, E=E: lo <= px - E * SH.THRU / 100)
        rec = dict(s=r.entry_strategy, pair=r.pair, o=r.o, te=te, booked=r.pnl_percentage, base=b0[1], k=b0[0], x_base=b0[2], atr=atr)
        for v in VARS:
            own_tp_net = tp0 - SH.FEE_IN - SH.FEE_MK - se
            n, w, x = walk_v(bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3], E, te, cst, v, own_tp_net, sl, atr) if atr else (np.nan, "NOATR", None)
            rec[v], rec[v + "|k"], rec[v + "|x"] = n, w, x
        rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(atrchk, columns=["stamp", "rebuilt"])


# ───────────── reads ─────────────
def risk(net, xms, d0, d1):
    days = np.arange(d0, d1 + 1)
    r = pd.Series(np.asarray(net, float)).groupby(np.asarray(xms, "int64") // DAY).sum().reindex(days, fill_value=0.0).values * SIZE / 100
    eq = np.cumprod(1 + r)
    return (eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100, r.min() * 100


def interval(d, day, lvl):
    s = pd.DataFrame(dict(d=d, k=day)).groupby("k").d.agg(["sum", "size"])
    S, N = s["sum"].values, s["size"].values
    m = [S[i].sum() / N[i].sum() for i in (rng.integers(0, len(S), len(S)) for _ in range(3000))]
    a = (1 - lvl) / 2 * 100
    return np.percentile(m, [a, 100 - a])


NAMES = {"W_EXACT": "WILLY exit exact (TP +1.25 · stop −4 · +0.25 after 30 min · 90 min)",
         "W_RUNNER": "WILLY runner (stop −4 · arm +1.25 → trail 2×ATR, floor +0.10 · 90 min)",
         "W_RUNNER_OWN": "today's exit + WILLY runner trail (arm +1.25 → 2×ATR, floor +0.10)",
         "M_TRAIL": "momentum-long trail (own stop · arm +0.40 → 1×ATR, floor +0.10 · 24 h)"}


def table(G, backtest):
    n_in = len(G)
    G = G[G[VARS].notna().all(axis=1)].reset_index(drop=True)
    d0 = int(G.te.min() // DAY)
    d1 = int(np.nanmax([G.x_base.max()] + [pd.to_numeric(G[v + "|x"]).max() for v in VARS]) // DAY)
    b = risk(G.base, G.x_base, d0, d1)
    hy = pd.to_datetime(G.te, unit="ms")
    hy = (hy.dt.year.astype(str) + "-H" + np.where(hy.dt.month <= 6, "1", "2")).values
    L = [f"{len(G)} fills ({n_in - len(G)} out: no ATR or a path that ends early) · today's exit {(G.base > 0).mean() * 100:.0f} % · {G.base.mean():+.2f} / fill · Σ {G.base.sum():+.1f} · "
         f"%/day {b[0]:+.3f} · max DD {b[1]:.1f} % · worst day {b[2]:.1f} % · exits {G.k.value_counts().to_dict()}\n",
         "| exit | WR | avg % | Σ % | Δ / fill | interval" + (" (Bonferroni 98.75 %)" if backtest else " (90 %)") + " | better / worse fills | "
         + ("half-years Δ>0 | " if backtest else "") + "Σ Δ w/o best 5 % | %/day | max DD | worst day | exits | verdict |",
         "|---" * (13 if backtest else 12) + "|",
         f"| **today's exit** | {(G.base > 0).mean() * 100:.0f} % | {G.base.mean():+.2f} | {G.base.sum():+.1f} | – | – | – | " + ("– | " if backtest else "")
         + f"– | {b[0]:+.3f} | {b[1]:.1f} % | {b[2]:.1f} % | | |"]
    res = {}
    for v in VARS:
        x = G[v].values
        d = x - G.base.values
        lo, hi = interval(d, (G.te // DAY).values, 1 - 0.05 / 4 if backtest else 0.90)
        per = pd.Series(d).groupby(hy).mean()
        cd = np.sort(d[np.abs(d) > 1e-9])
        kk = max(1, int(round(0.05 * len(cd)))) if len(cd) else 0
        wo = cd[:-kk].sum() if len(cd) > kk else 0.0
        a = risk(x, pd.to_numeric(G[v + "|x"]).fillna(G.x_base).values, d0, d1)
        ok = backtest and d.mean() > 0 and lo > 0 and (per > 0).sum() >= 5 and a[0] >= b[0] and a[1] >= b[1] and wo > 0
        res[v] = (d.mean(), ok)
        mix = ", ".join(f"{k} {n}" for k, n in G[v + "|k"].value_counts().items())
        L.append(f"| {NAMES[v]} | {(x > 0).mean() * 100:.0f} % | {x.mean():+.2f} | {x.sum():+.1f} | {d.mean():+.2f} | {lo:+.2f} … {hi:+.2f} | "
                 f"{(d > 1e-9).sum()} / {(d < -1e-9).sum()} | " + (f"{(per > 0).sum()}/{len(per)} | " if backtest else "")
                 + f"{wo:+.1f} | {a[0]:+.3f} | {a[1]:.1f} % | {a[2]:.1f} % | {mix} | "
                 + (("PASS" if ok else "fail") if backtest else ("better" if d.sum() > 0 else "worse")) + " |")
    return L, res


def main(exp):
    L = ["# EXH / DIST with the WILLY exit and trailing versions (2026-12-19)\n",
         "Pre-registration: `reports/SHORT_WILLY_EXIT_2026-12-19_PREREG.md` (unchanged). Code: `scripts/SHORT_WILLY_EXIT_2026-12-19.py`. "
         "Net % per fill, no funding in the walks; %/day = daily compound at size 0.61. Batch first, backtest second.\n"]
    B, A = batch(exp)
    B.to_pickle(os.path.join(DATA, "batch.pkl"))
    ok = A.dropna()
    L.append(f"ATR5m check (rebuilt from 1m vs the entry_atr_pct stamp, {len(ok)} batch fills): median ratio {(ok.rebuilt / ok.stamp).median():.2f} · "
             f"median |diff| {(ok.rebuilt - ok.stamp).abs().median():.2f} pts.\n")
    for s, g in B.groupby("s"):
        g = g.reset_index(drop=True)
        L.append(f"## {s} — current batch on today's filters · parity today's walk vs booked median |gap| {(g.base - g.booked).abs().median():.2f} "
                 f"(booked carries funding)\n")
        T, _ = table(g, False)
        L += T + [""]
    verdict = {}
    for name, fn in (("DIST", bt_dist), ("EXH", bt_exh)):
        f = os.path.join(DATA, f"bt_{name}.pkl")
        G = pd.read_pickle(f) if os.path.exists(f) else fn()
        G.to_pickle(f)
        extra = (f" · today's walk vs w7 max |gap| {(G.base - G.ref).abs().max():.3f}" if "ref" in G
                 else " · today's walk = the DL 752 V0_1m exit kind on every fill (level gap = funding, which the walks leave out)")
        L.append(f"## {name} backtest (today's stack){extra} · ATR5m missing on {int(G.atr.isna().sum())} fills (out)\n")
        T, res = table(G, True)
        L += T + [""]
        verdict[name] = res
    L.append("## Verdict\n")
    for name, res in verdict.items():
        L.append(f"- {name}: {sum(o for _, o in res.values())} of {len(res)} pass · " + " · ".join(f"{v} {m:+.2f}" for v, (m, _) in res.items()))
    write_keep(OUT, "\n".join(L) + "\n", "## What it means")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
