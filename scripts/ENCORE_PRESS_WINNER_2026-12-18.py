#!/usr/bin/env python3
"""ENCORE "press the winner" — add one extra ticket to an early-strong open ENCORE re-buy (pre-registered:
reports/ENCORE_PRESS_WINNER_2026-12-18_PREREG.md). 4 frozen cells (A1_10 · A2_10 · A1_5 · A30_10) + RANDOM-ADD and BIGGER-BASE controls,
on the W/L-audit cohort (≥ $130M, R ≥ 1, CHURN skip, MARKET_CRASH removed, one-per-coin) and on the pre-registered ENCORE_LOW ($80–130M)
second out-of-sample set; the 5 real ENCORE fills priced for information. Re-uses scripts/ENCORE_EXIT_SEARCH_2026-12-18.py (today's exit
walk / build / one / path booking) and the ENCORE_CRASH caches (read-only, 0 fapi weight except the 5 real fills). Research only.
Usage: venv/bin/python -I -B scripts/ENCORE_PRESS_WINNER_2026-12-18.py [real-export.csv]"""
import importlib
import os
import pickle
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(R, "reports", "ENCORE_PRESS_WINNER_2026-12-18_data")
OUT = os.path.join(R, "reports", "ENCORE_PRESS_WINNER_2026-12-18.md")
EXPORT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-18_12-18-45.csv")
sys.path[:0] = [os.path.join(R, "scripts"), R]
sys.argv = [sys.argv[0]]
SE = importlib.import_module("ENCORE_EXIT_SEARCH_2026-12-18")          # today's exit walk, build(), one(), path(), api()
CW = importlib.import_module("ENCORE_CRASH_2026-12-09_walk")           # crash_state(), EX.run (parity on LOW)
C, W = SE.C, SE.W
MIN, HR, DAY, FEE, XSIZE = SE.MIN, SE.HR, SE.DAY, SE.FEE, SE.XSIZE
CELLS = {"A1_10": (60, 10.0), "A2_10": (120, 10.0), "A1_5": (60, 5.0), "A30_10": (30, 10.0)}
RA = range(30, 121)                  # random-add minutes
NDRAW, NBOOT = 1000, 4000
rng = np.random.default_rng(1218)
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def walk3(G, q, ft, fr, E=None, nmax=7200):
    """today's exit (copied from SE.walk TODAY) + checkpoint marks + the add leg for every add minute a ∈ [30, 120]."""
    t, o, h, l, c, v, tb = (G[k] for k in ("t", "o", "h", "l", "c", "qv", "tb"))
    n = min(len(t), q + nmax)
    E = o[q] * 1.001 if E is None else E
    hs = E * (100 - 10 + FEE) / (100 - FEE)
    atr = SE.S130.atr1h(dict(t=t, h=h, l=l, c=c))
    pk = np.maximum.accumulate(np.r_[E, h[q:n]])[:-1]
    best = np.maximum.accumulate(np.r_[E, h[q:n]])[1:]
    gain = (best / E - 1) * 100
    lo, op, A = l[q:n], o[q:n], atr[q:n]
    N = n - q
    cv, cb = np.r_[0, np.cumsum(v)], np.r_[0, np.cumsum(tb)]

    def book(i, px, Ee=E, i0=0):
        px *= .999
        m = (ft > t[q + i0]) & (ft <= t[q + i] + MIN - 1)
        f = -sum(r * o[min(np.searchsorted(t, x), n - 1)] / Ee * 100 for x, r in zip(ft[m], fr[m]))
        return (px / Ee - 1) * 100 - FEE - FEE * px / Ee + f

    e = np.nonzero((t[q:n] + MIN) % (15 * MIN) == 0)[0]
    e = e[e >= 29]
    vs = lambda i, k: cv[i + 1] - cv[max(i + 1 - k, 0)]
    bs = lambda i, k: cb[i + 1] - cb[max(i + 1 - k, 0)]
    net = lambda i, k: 2 * bs(i, k) - vs(i, k)
    newhi = np.r_[True, best[1:] > best[:-1]]
    last = np.maximum.accumulate(np.where(newhi, np.arange(N), 0))
    fade = None
    for x in e:
        i = q + x
        if gain[x] >= 30 and x - last[x] < 15 and c[i] > c[max(i - 720, 0)] and net(i, 240) < .5 * (net(i, 480) - net(i, 240)) and net(i, 480) - net(i, 240) > 0:
            fade = int(x)
            break
    base = np.fmax(pk - 5 * A, hs)
    z = np.nonzero(lo <= base)[0]
    a0 = int(z[0]) if len(z) else 10 ** 9
    BIG = 10 ** 9
    fd = fade if fade is not None else BIG
    if a0 < BIG and a0 <= fd:
        today = (book(a0, min(base[a0], op[a0])), a0, "stop" if base[a0] <= hs * 1.0000001 else "trail")
    elif fd + 1 < N:
        today = (book(fd + 1, op[fd + 1]), fd + 1, "signal")
    else:
        today = (book(N - 1, c[n - 1]), N - 1, "end")
    marks = {tm: (book(tm - 1, c[q + tm - 1]) if tm - 1 < N else np.nan) for tm in (30, 60, 120)}
    addn, addb, adds = np.full(len(RA), np.nan), np.full(len(RA), np.nan), np.zeros(len(RA), bool)
    for k, a in enumerate(RA):
        # open through bar a−1 (no line touch, no fade signal on bars ≤ a−1) and the add bar exists
        if not (a0 > a - 1 and fd > a - 1 and a < N):
            continue
        Ea = op[a] * 1.001
        hsa = Ea * (100 - 10 + FEE) / (100 - FEE)
        line = np.fmax(base[a:], hsa)
        zz = np.nonzero(lo[a:] <= line)[0]
        j = a + int(zz[0]) if len(zz) else BIG
        if j < BIG and j <= fd:
            addn[k], addb[k], adds[k] = book(j, min(line[j - a], op[j]), Ea, a), j, hsa > base[j] and line[j - a] <= hsa * 1.0000001
        elif fd + 1 < N:
            addn[k], addb[k] = book(fd + 1, op[fd + 1], Ea, a), fd + 1
        else:
            addn[k], addb[k] = book(N - 1, c[n - 1], Ea, a), N - 1
    return dict(today=today, marks=marks, addn=addn, addb=addb, adds=adds, N=N, peak=gain[-1] if N else np.nan)


def load(p, te, ent_t):
    a = C.k1m(p, te - 2 * DAY, te + 10 * DAY)
    if a is None:
        return None, None
    a = C.grid(a, max(te - 2 * DAY, int(a["t"][0])), min(te + 10 * DAY, int(a["t"][-1]) + MIN))
    G = dict(t=a["t"], o=a["o"], h=a["h"], l=a["l"], c=a["c"], qv=a["qv"], tb=a["tbq"])
    return G, int(np.searchsorted(G["t"], ent_t))


def row_of(r, x, extra):
    d = dict(nm=r["nm"], pair=r["pair"], te=int(r["te"]), ent_t=int(r["ent_t"]), TODAY=x["today"][0], TODAY_h=x["today"][1] / 60,
             TODAY_how=x["today"][2], TODAY_exit=int(r["ent_t"]) + x["today"][1] * MIN, **{f"m{k}": v for k, v in x["marks"].items()}, **extra)
    d["addn"], d["adds"] = x["addn"], x["adds"]
    d["addx"] = int(r["ent_t"]) + x["addb"] * MIN            # add-leg exit time (nan when no add)
    return d


def hi_rows():
    f = os.path.join(D, "hi.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    F = SE.build()
    ew = pd.read_pickle(os.path.join(W, "enc_walk.pkl"))[["nm", "pair", "te", "crash"]]
    F = F.merge(ew, on=["nm", "pair", "te"], how="left", validate="one_to_one")
    F["zone"] = (F.taker24h <= .503) & (F.vol24_7d > 1.613)
    F = F[(F.R >= 1) & ~F.zone & ~F.crash.astype(bool)].reset_index(drop=True)
    rows = []
    for r in F.to_dict("records"):
        G, q = load(r["pair"], int(r["te"]), int(r["ent_t"]))
        ft, fr = C.funding(r["pair"])
        x = walk3(G, q, ft, fr)
        rows.append(row_of(r, x, dict(ref_TODAY=r["TODAY"])))
    Z = pd.DataFrame(rows)
    Z.to_pickle(f)
    return Z


def low_rows():
    f = os.path.join(D, "low.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    mp = pickle.load(open(os.path.join(W, "macro.pkl"), "rb"))
    M = {k[0]: np.array(mp[v], float) for k, v in (("b", "btc_1h"), ("e", "eth_1h"), ("d", "btc_1d"))}
    rows, skipped = [], 0
    for nm in ("DEV", "OOS"):
        U = pd.read_pickle(os.path.join(W, f"enc_{nm}_B.pkl"))
        U = U[(U.trg == "UP10") & (U.usd24 >= 80e6) & (U.usd24 < 130e6)]
        for r in U.to_dict("records"):
            r["nm"] = nm
            p, te = r["pair"], int(r["te"])
            G, q = load(p, te, int(r["ent_t"]))
            if G is None or q < 1500:
                skipped += 1
                continue
            ft, fr = C.funding(p)
            x = walk3(G, q, ft, fr)
            ref = CW.EX.run(G, q, ft, fr, None)["cvd_div@30"][0]          # ENCORE_EXIT run() today's exit → code parity
            b9 = C.k1m(p, te - 9 * DAY, te + 10 * DAY)
            g9 = C.grid(b9, max(te - 9 * DAY, int(b9["t"][0])), min(te + 10 * DAY, int(b9["t"][-1]) + MIN))
            q9 = int(np.searchsorted(g9["t"], r["ent_t"]))
            vv, tbq = g9["qv"], g9["tbq"]
            S = lambda arr, k: arr[max(q9 - k, 0):q9].sum()
            tk = S(tbq, 1440) / max(S(vv, 1440), 1e-9) if q9 >= 2900 else np.nan
            v7 = S(vv, 1440) / max(S(vv, 10080) / 7, 1e-9) if q9 >= 2900 else np.nan
            on, _ = CW.crash_state(M, int(r["ent_t"]))
            rows.append(row_of(r, x, dict(ref_TODAY=ref, R=r["R"], taker24h=tk, vol24_7d=v7, crash=on, usd24=r["usd24"])))
        print(nm, "LOW walked", sum(1 for z in rows if z["nm"] == nm), flush=True)
    Z = pd.DataFrame(rows)
    Z.attrs["skipped"] = skipped
    Z.to_pickle(f)
    return Z


def fires(x, cell):
    tm, thr = CELLS[cell]
    a = np.array([v[tm - 30] for v in x.addn])
    return (x[f"m{tm}"].values >= thr) & np.isfinite(a), np.where(np.isfinite(a), a, 0.0), np.array([v[tm - 30] for v in x.addx], float), np.array([v[tm - 30] for v in x.adds])


def dpath(legs):
    """legs: list of (exit_ms array, pnl % array) → (%/day, max DD %, worst day %) at XSIZE, every calendar day."""
    ts = np.concatenate([a for a, _ in legs])
    pn = np.concatenate([b for _, b in legs])
    if not len(ts):
        return np.nan, np.nan, np.nan
    day = (ts // DAY).astype(int)
    r = pd.Series(pn * XSIZE / 100).groupby(day).sum()
    r = r.reindex(np.arange(day.min(), day.max() + 1), fill_value=0.0).clip(lower=-0.99)
    eq = np.cumprod(1 + r.values)
    return (eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(eq) - 1).min() * 100, r.min() * 100


def maxnull_p(X):
    """day-bootstrap studentised max-null over the cells (exit-search code). X: trades with Δ_<cell> columns."""
    ud, inv = np.unique((X.ent_t // DAY).values, return_inverse=True)
    Dm = np.column_stack([X[f"D_{c}"].values for c in CELLS])
    S = np.zeros((len(ud), len(CELLS)))
    np.add.at(S, inv, Dm)
    nd = np.bincount(inv)
    m = Dm.mean(0)
    ix = np.random.default_rng(1218).integers(0, len(ud), (NBOOT, len(ud)))
    b = S[ix].sum(1) / nd[ix].sum(1)[:, None] - m
    se = b.std(0) + 1e-9
    tt = m / se
    nul = (b / se).max(1)
    return {c: float((nul >= tt[j]).mean()) for j, c in enumerate(CELLS)}


def random_add(X):
    """1,000 draws: per trade a random add minute in [30,120] regardless of P&L → (per-fire avg array, Δ-mean array)."""
    Am = np.vstack(X.addn.values) if len(X) else np.zeros((0, len(RA)))
    k = rng.integers(0, len(RA), (NDRAW, len(X)))
    V = Am[np.arange(len(X))[None, :], k]
    fin = np.isfinite(V)
    pf = np.where(fin, V, 0).sum(1) / np.maximum(fin.sum(1), 1)
    dm = np.where(fin, np.clip(V, -100, 100), 0).mean(1)
    return pf, dm, fin.sum(1)


def prep(X):
    X = X.copy()
    for c in CELLS:
        f, a, ax, st = fires(X, c)
        X[f"F_{c}"], X[f"A_{c}"], X[f"AX_{c}"], X[f"S_{c}"] = f, np.where(f, a, 0.0), np.where(f, ax, np.nan), f & st
        X[f"D_{c}"] = np.clip(X[f"A_{c}"], -100, 100)
    return X


def era_block(X, tag, ref_dd):
    """per-cell table for one era set X (one-per-coin today's set)."""
    out = {}
    td, tdd, twd = dpath([(X.TODAY_exit.values, X.TODAY.values)])
    pf_r, dm_r, nf_r = random_add(X)
    say(f"\n### {tag} — N {len(X)} trades · today: avg {X.TODAY.mean():+.2f} · %/day {td:+.3f} · max DD {tdd:.1f} · worst day {twd:.1f} · giants (≥ +30) {int((X.TODAY >= 30).sum())}")
    say(f"RANDOM-ADD (1,000 draws, minute ∈ [30,120], no P&L condition): fires/draw median {np.median(nf_r):.0f} · add-leg avg per fire median {np.median(pf_r):+.2f} · 90th pct {np.percentile(pf_r, 90):+.2f} · Δ/trade 90th pct {np.percentile(dm_r, 90):+.2f}")
    say("| cell | fires | add WR | add avg | add w/o best 3 | own −10 stops | fires on giants · add Σ on them | Δ/trade (25 · 26 or era) | Δ w/o best 3 | combined %/day | combined max DD | bigger-base k · %/day · max DD | random-add 90th pct (per fire) | beats random | beats bigger base |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in CELLS:
        f = X[f"F_{c}"].values
        a = X[f"A_{c}"].values[f]
        n = int(f.sum())
        dd_ = X[f"D_{c}"]
        yrs = sorted(set(X.yr))
        ystr = " · ".join(f"{dd_[X.yr == y].mean():+.2f}" for y in yrs) if tag.startswith("2025") or "25-26" in tag else f"{dd_.mean():+.2f}"
        wob = dd_.sort_values().iloc[:-3].mean()
        cd, cdd, cwd = dpath([(X.TODAY_exit.values, X.TODAY.values), (X[f"AX_{c}"].values[f], a)])
        k = 1 + n / max(len(X), 1)
        bd, bdd, _ = dpath([(X.TODAY_exit.values, X.TODAY.values * k)])
        r90 = np.percentile(pf_r, 90)
        g = f & (X.TODAY.values >= 30)
        beat_r = n >= 8 and a.mean() > r90
        beat_b = n >= 1 and cd > bd and cdd >= bdd
        out[c] = dict(n=n, avg=a.mean() if n else np.nan, dmean=dd_.mean(), wob=wob, cd=cd, cdd=cdd, beat_r=beat_r, beat_b=beat_b,
                      ydelta={y: dd_[X.yr == y].mean() for y in yrs}, dd_ok=cdd >= 1.5 * ref_dd if ref_dd is not None else None)
        say(f"| {c} | {n} | {(a > 0).mean() if n else np.nan:.0%} | {a.mean() if n else np.nan:+.2f} | {np.sort(a)[:-3].mean() if n > 3 else np.nan:+.2f} | {int(X[f'S_{c}'].sum())} | "
            f"{int(g.sum())} · {X[f'A_{c}'].values[g].sum():+.1f} | {ystr} | {wob:+.2f} | {cd:+.3f} | {cdd:.1f} | {k:.2f} · {bd:+.3f} · {bdd:.1f} | {r90:+.2f} | "
            f"{'yes' if beat_r else ('n<8' if n < 8 else 'no')} | {'yes' if beat_b else 'no'} |")
    out["_today"] = (td, tdd)
    return out


def real_part():
    d = pd.read_csv(EXPORT, low_memory=False)
    A = d[(d.cell_multiplier_source == "ENCORE_LONG") & (d.status == "CLOSED")].sort_values("opened_at")
    import time as _t
    now = int(_t.time() * 1000)
    rows = []
    for r in A.to_dict("records"):
        ent = int(pd.Timestamp(r["opened_at"]).value // 10 ** 6)
        fk = os.path.join(D, f"real_{r['pair']}_{ent}.pkl")
        if os.path.exists(fk):
            G, ft, fr = pd.read_pickle(fk)
        else:
            s, o = ent // MIN * MIN - 3 * DAY, []
            e = min(ent + 5 * DAY + MIN, now - MIN)
            while s < e:
                x = SE.api(f"/fapi/v1/klines?symbol={r['pair']}&interval=1m&startTime={s}&endTime={e}&limit=1500")
                if not x:
                    break
                o += [z for z in x if int(z[6]) < now]
                s = int(x[-1][0]) + MIN
                _t.sleep(.3)
            a = np.array([[float(z) for z in x[:11]] for x in o])
            G = dict(t=a[:, 0].astype("int64"), o=a[:, 1], h=a[:, 2], l=a[:, 3], c=a[:, 4], qv=a[:, 7], tb=a[:, 10])
            fu = SE.api(f"/fapi/v1/fundingRate?symbol={r['pair']}&startTime={ent - DAY}&limit=1000")
            ft = np.array([int(z["fundingTime"]) for z in fu], "int64")
            fr = np.array([float(z["fundingRate"]) for z in fu])
            pd.to_pickle((G, ft, fr), fk)
        q = int(np.searchsorted(G["t"], ent // MIN * MIN))
        x = walk3(G, q, ft, fr, E=float(r["entry_price"]), nmax=min(7200, len(G["t"]) - q))
        row = dict(pair=r["pair"], opened=r["opened_at"][:16], booked=float(r["pnl_percentage"]), TODAY=x["today"][0], how=x["today"][2],
                   **{f"m{k}": v for k, v in x["marks"].items()})
        for c, (tm, thr) in CELLS.items():
            av = x["addn"][tm - 30]
            fire = np.isfinite(av) and x["marks"][tm] >= thr
            row[c] = av if fire else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    os.makedirs(D, exist_ok=True)
    say("# ENCORE press-the-winner — raw output (PREREG: reports/ENCORE_PRESS_WINNER_2026-12-18_PREREG.md)\n")
    H = hi_rows()
    par = (H.TODAY - H.ref_TODAY).abs().max()
    say(f"PARITY ≥ $130M: today's exit re-walked (walk3) vs ENCORE_EXIT_SEARCH walk.pkl TODAY: max |Δ| {par:.4f} on {len(H)} rows (gate < 0.01)")
    if not par < .01:
        say("PARITY FAILED — STOP")
        return
    Lw = low_rows()
    parl = (Lw.TODAY - Lw.ref_TODAY).abs().max()
    say(f"PARITY LOW: walk3 today's exit vs ENCORE_EXIT_2026-12-01 run() cvd_div@30: max |Δ| {parl:.4f} on {len(Lw)} rows (gate < 0.01) · rows without data / q < 1500 skipped: {Lw.attrs.get('skipped', '?')}")
    if not parl < .01:
        say("PARITY FAILED (LOW) — STOP")
        return
    nL0 = len(Lw)
    Lw["zone"] = (Lw.taker24h <= .503) & (Lw.vol24_7d > 1.613)
    nz, nc = int(((Lw.R >= 1) & Lw.zone).sum()), int(((Lw.R >= 1) & ~Lw.zone & (Lw.crash == True)).sum())  # noqa: E712
    Lw = Lw[(Lw.R >= 1) & ~Lw.zone & ~(Lw.crash == True)].reset_index(drop=True)  # noqa: E712
    say(f"LOW rows {nL0} → R ≥ 1 ∧ CHURN skip ({nz} removed) ∧ MARKET_CRASH removed ({nc}) → {len(Lw)}")
    sets = {}
    for nmX, X in (("HI", H), ("LOW", Lw)):
        X = X.copy()
        X["era"] = np.where(X.nm == "OOS", "2021-24", "2025-26")
        X["yr"] = pd.to_datetime(X.ent_t, unit="ms").dt.year
        T = pd.concat([SE.one(X[X.era == e], "TODAY") for e in ("2025-26", "2021-24")]).reset_index(drop=True)
        sets[nmX] = prep(T)
    T = sets["HI"]
    say(f"today's one-per-coin set ≥ $130M (crash-guarded): 2025-26 {int((T.era == '2025-26').sum())} · 2021-24 {int((T.era == '2021-24').sum())} (expected 106 / 45)")
    TL = sets["LOW"]
    say(f"ENCORE_LOW one-per-coin set: 2025-26 {int((TL.era == '2025-26').sum())} · 2021-24 {int((TL.era == '2021-24').sum())}")
    # sanity vs the audit's checkpoint table (audit 'open' = not closed by t)
    x = T[T.era == "2025-26"]
    say(f"checkpoint sanity (audit §E: 2025-26 open & > +10 at 60 min = 13): audit definition {int(((x.TODAY_h * 60 >= 60) & (x.m60 > 10)).sum())} · "
        f"this study (no exit decided on bars ≤ 59, ≥ +10) {int(x.F_A1_10.sum())}")
    d1, dd1, _ = SE.path(x.assign(TODAY_h=x.TODAY_h), "TODAY")
    d2, dd2, _ = dpath([(x.TODAY_exit.values, x.TODAY.values)])
    say(f"path sanity 2025-26 today: SE.path %/day {d1:+.3f} · max DD {dd1:.1f} vs dpath {d2:+.3f} · {dd2:.1f}")

    say("\n## Per-cell tables (add leg = % of its own notional = % of the base ticket; Δ/trade = add leg averaged over ALL the era's trades, 0 when no add, winsorised ± 100)")
    res = {}
    for nmX, S_ in (("≥ $130M", T), ("ENCORE_LOW $80–130M", TL)):
        for e in ("2025-26", "2021-24"):
            X = S_[S_.era == e].reset_index(drop=True)
            ref = era_block(X, f"{e} · {nmX}", None)
            res[(nmX, e)] = (X, ref)
    pv = maxnull_p(res[("≥ $130M", "2021-24")][0])
    say("\n2021-24 (≥ $130M) day-bootstrap studentised max-null p over the 4 cells: " + " · ".join(f"{c} {p:.3f}" for c, p in pv.items()))

    say("\n## PASS check (frozen)")
    say("| cell | Δ 2025 | Δ 2026 | Δ 2021-24 | w/o best 3 25-26 · 21-24 | OOS p | fires 21-24 (≥ 8) | beats random (25-26 · 21-24) | beats bigger base (25-26 · 21-24) | max DD ≤ today × 1.5 (25-26 · 21-24) | LOW Δ 25-26 · 21-24 (fires) | verdict |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|")
    verdict = {}
    for c in CELLS:
        a, b = res[("≥ $130M", "2025-26")][1][c], res[("≥ $130M", "2021-24")][1][c]
        la, lb = res[("ENCORE_LOW $80–130M", "2025-26")][1][c], res[("ENCORE_LOW $80–130M", "2021-24")][1][c]
        ta, tb_ = res[("≥ $130M", "2025-26")][1]["_today"][1], res[("≥ $130M", "2021-24")][1]["_today"][1]
        dda, ddb = a["cdd"] >= 1.5 * ta, b["cdd"] >= 1.5 * tb_
        y25, y26 = a["ydelta"].get(2025, np.nan), a["ydelta"].get(2026, np.nan)
        lowt = [(x["n"] >= 8, x["dmean"] > 0) for x in (la, lb)]
        low_ok = any(t for t, _ in lowt) and all(pos for t, pos in lowt if t)
        core = y25 > 0 and y26 > 0 and b["dmean"] > 0 and a["wob"] > 0 and b["wob"] > 0 and pv[c] <= .10 and a["beat_r"] and b["beat_r"] and a["beat_b"] and b["beat_b"] and dda and ddb and low_ok
        v = "NOT TESTABLE (2021-24 < 8 fires)" if b["n"] < 8 else ("PASS" if core else "fail")
        verdict[c] = v
        say(f"| {c} | {y25:+.2f} | {y26:+.2f} | {b['dmean']:+.2f} | {a['wob']:+.2f} · {b['wob']:+.2f} | {pv[c]:.3f} | {b['n']} | {'y' if a['beat_r'] else 'n'} · {'y' if b['beat_r'] else 'n'} | "
            f"{'y' if a['beat_b'] else 'n'} · {'y' if b['beat_b'] else 'n'} | {'y' if dda else 'n'} · {'y' if ddb else 'n'} | {la['dmean']:+.2f} ({la['n']}) · {lb['dmean']:+.2f} ({lb['n']}) | {v} |")

    say("\n## Pre-registered fallback: pooled UNSEEN set = 2021-24 ≥ $130M ∪ LOW 2021-24 ∪ LOW 2025-26")
    P = pd.concat([res[("≥ $130M", "2021-24")][0], res[("ENCORE_LOW $80–130M", "2021-24")][0], res[("ENCORE_LOW $80–130M", "2025-26")][0]]).reset_index(drop=True)
    pp = maxnull_p(P)
    pf_r, _, _ = random_add(P)
    r90 = np.percentile(pf_r, 90)
    say(f"N {len(P)} trades · random-add per-fire avg median {np.median(pf_r):+.2f} · 90th pct {r90:+.2f}")
    say("| cell | fires | add WR | add avg | add w/o best 3 | Δ/trade | Δ w/o best 3 | p (max-null, 4 cells) | beats random 90th | → |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    fb = {}
    for c in CELLS:
        f = P[f"F_{c}"].values
        a = P[f"A_{c}"].values[f]
        n = int(f.sum())
        wob = P[f"D_{c}"].sort_values().iloc[:-3].mean()
        ok = n >= 8 and P[f"D_{c}"].mean() > 0 and wob > 0 and pp[c] <= .10 and (a.mean() if n else -1e9) > r90
        fb[c] = ok
        say(f"| {c} | {n} | {(a > 0).mean() if n else np.nan:.0%} | {a.mean() if n else np.nan:+.2f} | {np.sort(a)[:-3].mean() if n > 3 else np.nan:+.2f} | {P[f'D_{c}'].mean():+.2f} | {wob:+.2f} | {pp[c]:.3f} | "
            f"{'yes' if n >= 8 and a.mean() > r90 else 'no'} | {'OBSERVE CANDIDATE' if ok else 'no'} |")

    say("\n## Add-leg anatomy (≥ $130M, both eras): how the fired adds ended")
    say("| cell | era | fires | own −10 stop | trail / fade / end | add avg on today's giants (N) | add avg on today's non-giants (N) | base avg on the fired trades |")
    say("|---|---|---|---|---|---|---|---|")
    for c in CELLS:
        for e in ("2025-26", "2021-24"):
            X = res[("≥ $130M", e)][0]
            f = X[f"F_{c}"].values
            g = f & (X.TODAY.values >= 30)
            ng = f & (X.TODAY.values < 30)
            say(f"| {c} | {e} | {int(f.sum())} | {int(X[f'S_{c}'].sum())} | {int(f.sum() - X[f'S_{c}'].sum())} | {X[f'A_{c}'].values[g].mean() if g.any() else np.nan:+.2f} ({int(g.sum())}) | "
                f"{X[f'A_{c}'].values[ng].mean() if ng.any() else np.nan:+.2f} ({int(ng.sum())}) | {X.TODAY.values[f].mean() if f.any() else np.nan:+.2f} |")

    try:
        Rl = real_part()
        say("\n## REAL ENCORE fills (information only; Binance 1m at the real entry price)")
        say("| pair | opened | booked | today walk | mark 30 / 60 / 120 min | " + " | ".join(CELLS) + " |")
        say("|---|---|---|---|---|" + "---|" * len(CELLS))
        for r in Rl.itertuples():
            say(f"| {r.pair} | {r.opened} | {r.booked:+.2f} | {r.TODAY:+.2f} ({r.how}) | {r.m30:+.1f} / {r.m60:+.1f} / {r.m120:+.1f} | " +
                " | ".join("—" if not np.isfinite(getattr(r, c)) else f"{getattr(r, c):+.2f}" for c in CELLS) + " |")
        say("Σ add legs: " + " · ".join(f"{c} {np.nansum(Rl[c]):+.2f} ({int(Rl[c].notna().sum())} fires)" for c in CELLS))
    except Exception as e:  # noqa: BLE001
        say(f"\nREAL fills: not priced ({e})")

    say("\nVERDICT per cell: " + " · ".join(f"{c} {v}" for c, v in verdict.items()))
    say("Fallback (pooled unseen) observe candidates: " + (", ".join(c for c, v in fb.items() if v) or "none"))
    with open(os.path.join(D, "raw_output.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
