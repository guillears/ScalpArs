#!/usr/bin/env python3
"""ENCORE — squeeze vs breakout burst exit (pre-registered: reports/ENCORE_SQUEEZE_EXIT_2026-12-18_PREREG.md).
A 1m burst (high ≥ prev close + m × ATR(1h), ≥ +10 %) followed by FALLING open interest (shorts closing) → market sale; rising OI → keep.
Re-walks the live-rule ENCORE re-buys (ENCORE_EXIT_SEARCH walk set) + the real ENCORE fills. Research only.
Usage: venv/bin/python -I -B scripts/ENCORE_SQUEEZE_EXIT_2026-12-18.py [real-export.csv ...]"""
import importlib
import io
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(R, "reports", "ENCORE_SQUEEZE_EXIT_2026-12-18_data")
MD = os.path.join(D, "metr")
EXPORTS = sys.argv[1:]
sys.path[:0] = [os.path.join(R, "scripts"), R]
SE = importlib.import_module("ENCORE_EXIT_SEARCH_2026-12-18")   # sets C, S130, api, one(), path()
C, S130 = SE.C, SE.S130
MIN, HR, DAY, FEE = 60_000, 3_600_000, 86_400_000, .05
CELLS = ["SQ2_0", "SQ2_2", "SQ3_0", "SQ3_2"]
CTRL = "BO2_0"
OUT = os.path.join(R, "reports", "ENCORE_SQUEEZE_EXIT_2026-12-18.md")
rng = np.random.default_rng(12182)
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def met_day(p, ds):
    f = os.path.join(MD, p, ds + ".npz")
    if os.path.exists(f):
        return
    os.makedirs(os.path.dirname(f), exist_ok=True)
    z = C._get(f"{C.VIS}/daily/metrics/{p}/{p}-metrics-{ds}.zip")
    if not z:
        np.savez(f, t=np.array([], "int64"), oi=np.array([]))
        return
    zz = zipfile.ZipFile(io.BytesIO(z))
    x = pd.read_csv(zz.open(zz.namelist()[0]))
    t = (pd.to_datetime(x.create_time) - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)
    np.savez(f, t=t.values.astype("int64"), oi=pd.to_numeric(x["sum_open_interest"], errors="coerce").values.astype(float))


def met(p, t0, t1):
    P = []
    for ds in C.days_of(t0, t1):
        f = os.path.join(MD, p, ds + ".npz")
        if os.path.exists(f):
            z = np.load(f)
            if len(z["t"]):
                P.append((z["t"], z["oi"]))
    if not P:
        return None
    t = np.concatenate([a for a, _ in P])
    o = np.concatenate([b for _, b in P])
    s = np.argsort(t, kind="stable")
    t, o = t[s], o[s]
    k = np.isfinite(o) & (o > 0)
    return t[k], o[k]


def walk(G, q, ft, fr, M, E=None, nmax=7200):
    t, o, h, l, c, v, tb = (G[k] for k in ("t", "o", "h", "l", "c", "qv", "tb"))
    n = min(len(t), q + nmax)
    E = o[q] * 1.001 if E is None else E
    hs = E * (100 - 10 + FEE) / (100 - FEE)
    atr = S130.atr1h(dict(t=t, h=h, l=l, c=c))
    pk = np.maximum.accumulate(np.r_[E, h[q:n]])[:-1]
    best = np.maximum.accumulate(np.r_[E, h[q:n]])[1:]
    gain = (best / E - 1) * 100
    lo, op, A = l[q:n], o[q:n], atr[q:n]
    N = n - q
    cv, cb = np.r_[0, np.cumsum(v)], np.r_[0, np.cumsum(tb)]

    def book(i, px):
        px *= .999
        m = (ft > t[q]) & (ft <= t[q + i] + MIN - 1)
        f = -sum(r * o[min(np.searchsorted(t, x), n - 1)] / E * 100 for x, r in zip(ft[m], fr[m]))
        return (px / E - 1) * 100 - FEE - FEE * px / E + f

    def ex(line, sig=None):
        z = np.nonzero(lo <= line)[0]
        a = z[0] if len(z) else 10 ** 9
        b = sig if sig is not None else 10 ** 9
        if a < 10 ** 9 and a <= b:
            return book(a, min(line[a], op[a])), a, "stop" if line[a] <= hs * 1.0000001 else "trail"
        if b + 1 < N:                    # signal on bar b → market sale at the next bar's open (= ENCORE_EXIT run())
            return book(b + 1, op[b + 1]), b + 1, "signal"
        return book(N - 1, c[n - 1]), N - 1, "end"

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
    line = np.fmax(pk - 5 * A, hs)
    out = {"TODAY": ex(line, fade)}
    bursts = {}
    for m in (2, 3):
        pc = c[q - 1:n - 1]
        lev = pc + m * np.nan_to_num(A, nan=np.inf)
        bursts[m] = np.nonzero((h[q:n] >= lev) & (h[q:n] >= E * 1.10))[0]
    info = []
    for cell, m, cut in (("SQ2_0", 2, 0.0), ("SQ2_2", 2, -2.0), ("SQ3_0", 3, 0.0), ("SQ3_2", 3, -2.0), ("BO2_0", 2, None)):
        sig = fade
        for x in bursts[m]:
            if sig is not None and x >= sig:
                break
            if M is None:
                break
            tt, oo = M
            j0 = np.searchsorted(tt, t[q + x], "right") - 1          # last snapshot ≤ the bar's open
            j1 = np.searchsorted(tt, t[q + x] + MIN, "left")         # first snapshot ≥ the bar's end
            if j0 < 0 or j1 >= len(tt) or tt[j1] - t[q + x] > 10 * MIN or t[q + x] - tt[j0] > 10 * MIN:
                continue
            ch = (oo[j1] / oo[j0] - 1) * 100
            if cell == "SQ2_0" and x <= out["TODAY"][1]:       # theory read: bursts while today's exit still holds (review)
                info.append(ch)
            hit = (ch > 0) if cut is None else ((ch < 0) if cut == 0.0 else (ch <= cut))
            if hit:
                b = int(np.searchsorted(t[q:n], tt[j1] + MIN, "left")) - 1   # sells at the open of the first bar ≥ snapshot + 1 min
                if sig is None or b < sig:
                    sig = b
                break
        out[cell] = ex(line, sig)
    out["_peak"] = gain[-1] if N else np.nan
    out["_N"] = N
    out["_oi_first_spa2"] = info[0] if info else np.nan        # first 2 × ATR burst while held (not the SPA2 limit fire)
    return out


def build():
    f = os.path.join(D, "walk.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    base = pd.read_pickle(os.path.join(R, "reports", "ENCORE_EXIT_SEARCH_2026-12-18_data", "walk.pkl"))
    base["zone"] = (base.taker24h <= .503) & (base.vol24_7d > 1.613)
    base = base[(base.R >= 1) & ~base.zone].reset_index(drop=True)
    md = {(r.pair, d) for r in base.itertuples() for d in C.days_of(r.ent_t - DAY, r.ent_t + 5 * DAY + DAY)}
    print("metrics days", len(md), flush=True)
    with ThreadPoolExecutor(8) as ex_:
        list(ex_.map(lambda x: met_day(*x), sorted(md)))
    rows = []
    for r in base.to_dict("records"):
        p, te = r["pair"], int(r["te"])
        a = C.k1m(p, te - 2 * DAY, te + 10 * DAY)
        a = C.grid(a, max(te - 2 * DAY, int(a["t"][0])), min(te + 10 * DAY, int(a["t"][-1]) + MIN))
        G = dict(t=a["t"], o=a["o"], h=a["h"], l=a["l"], c=a["c"], qv=a["qv"], tb=a["tbq"])
        q = int(np.searchsorted(G["t"], r["ent_t"]))
        ft, fr = C.funding(p)
        x = walk(G, q, ft, fr, met(p, r["ent_t"] - DAY, r["ent_t"] + 6 * DAY))
        d = dict(nm=r["nm"], pair=p, te=te, ent_t=r["ent_t"], R=r["R"], peak=x.pop("_peak"), oi_spa2=x.pop("_oi_first_spa2"),
                 SPA2=r["SPA2"], SPA2_how=r["SPA2_how"], ref_today=r["TODAY"], peak_held=r["peak_held"])
        x.pop("_N")
        for k, (nt, b, how) in x.items():
            d[k], d[k + "_h"], d[k + "_how"] = nt, b / 60, how
        rows.append(d)
    F = pd.DataFrame(rows)
    F.to_pickle(f)
    return F


def real_rows():
    A = []
    for f in EXPORTS:
        d = pd.read_csv(f, low_memory=False)
        if "entry_strategy" in d:
            A.append(d[(d.entry_strategy == "ENCORE_LONG") & (d.status == "CLOSED")])
    if not A:
        return pd.DataFrame()
    A = pd.concat(A).drop_duplicates(["opened_at", "pair"], keep="last").sort_values("opened_at")
    now = int(time.time() * 1000)
    rows = []
    for r in A.to_dict("records"):
        ent = int(pd.Timestamp(r["opened_at"]).value // 10 ** 6)
        s, o = ent // MIN * MIN - 3 * DAY, []
        e = min(ent + 5 * DAY + MIN, now - MIN)
        while s < e:
            x = SE.api(f"/fapi/v1/klines?symbol={r['pair']}&interval=1m&startTime={s}&endTime={e}&limit=1500")
            if not x:
                break
            o += [z for z in x if int(z[6]) < now]
            s = int(x[-1][0]) + MIN
            time.sleep(.3)
        a = np.array([[float(z) for z in x[:11]] for x in o])
        G = dict(t=a[:, 0].astype("int64"), o=a[:, 1], h=a[:, 2], l=a[:, 3], c=a[:, 4], qv=a[:, 7], tb=a[:, 10])
        q = int(np.searchsorted(G["t"], ent // MIN * MIN))
        fu = SE.api(f"/fapi/v1/fundingRate?symbol={r['pair']}&startTime={ent - DAY}&limit=1000")
        ft = np.array([int(z["fundingTime"]) for z in fu], "int64")
        fr = np.array([float(z["fundingRate"]) for z in fu])
        ts, oi, s = [], [], ent - HR
        while s < e:
            x = SE.api(f"/futures/data/openInterestHist?symbol={r['pair']}&period=5m&startTime={s}&limit=500")
            if not x:
                break
            ts += [int(z["timestamp"]) for z in x]
            oi += [float(z["sumOpenInterest"]) for z in x]
            s = ts[-1] + 5 * MIN
            time.sleep(.3)
        M = (np.array(ts, "int64"), np.array(oi)) if ts else None
        x = walk(G, q, ft, fr, M, E=float(r["entry_price"]), nmax=min(7200, len(G["t"]) - q))
        d = dict(pair=r["pair"], opened=r["opened_at"][:16], booked=float(r["pnl_percentage"]), oi_spa2=x.pop("_oi_first_spa2"), peak=x.pop("_peak"))
        x.pop("_N")
        for k, (nt, b, how) in x.items():
            d[k], d[k + "_how"] = nt, how
        rows.append(d)
    return pd.DataFrame(rows)


def main():
    os.makedirs(D, exist_ok=True)
    F = build()
    par = (F.TODAY - F.ref_today).abs()
    say(f"rows {len(F)} (live rule) · parity TODAY vs ENCORE_EXIT_SEARCH walk: max |Δ| {par.max():.4f} (gate < 0.01)")
    if not par.max() < 0.01:
        say("PARITY FAILED — stop")
        return
    F["era"] = np.where(F.nm == "OOS", "2021-24", "2025-26")
    F["yr"] = pd.to_datetime(F.ent_t, unit="ms").dt.year
    T = pd.concat([SE.one(F[F.era == e], "TODAY") for e in ("2025-26", "2021-24")])
    cov = T.oi_spa2.notna().sum(), int(T.SPA2_how.eq("limit").sum())
    say(f"today's set 2025-26 {int((T.era == '2025-26').sum())} · 2021-24 {int((T.era == '2021-24').sum())} · OI read on {cov[0]} first 2 × ATR bursts while held")
    say("\n## Theory check — OI change on the first 2 × ATR burst while today's exit still holds: giants (today ≥ +100) vs round-trips vs the rest")
    g = T.TODAY >= 100
    rt = (T.peak_held >= 20) & (T.TODAY < 5)
    for nm, k in (("giants ≥ +100", g), ("round-trips (best while held ≥ +20, sold < +5)", rt), ("other", ~g & ~rt)):
        z = T.oi_spa2[k].dropna()
        say(f"  {nm}: bursts with OI read {len(z)} / {int(k.sum())} · OI change median {z.median():+.2f} % · share OI down {(z < 0).mean():.0%} · ≤ −2 % {(z <= -2).mean():.0%}")
    say("\n## Cells — paired Δ vs today (winsorised ± 100); OOS p = 2021–24 day-bootstrap studentised max-null over the 4 SQ cells")
    say("| cell | 2025 Δ | 2026 Δ | 2021–24 Δ | w/o best 3 (25-26 / 21-24) | OOS p | fires (25-26 / 21-24) | helped / hurt | giants cut | verdict |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    O = T[T.era == "2021-24"]
    days = (O.ent_t // DAY).values
    ud, inv = np.unique(days, return_inverse=True)
    Dm = np.column_stack([(O[c] - O.TODAY).clip(-100, 100).values for c in CELLS])
    S = np.zeros((len(ud), len(CELLS))); np.add.at(S, inv, Dm)
    nd = np.bincount(inv)
    m = Dm.mean(0)
    ix = rng.integers(0, len(ud), (4000, len(ud)))
    b = S[ix].sum(1) / nd[ix].sum(1)[:, None] - m
    se = b.std(0) + 1e-9
    nul = (b / se).max(1)
    P = {c: float((nul >= m[j] / se[j]).mean()) for j, c in enumerate(CELLS)}
    res = {}
    dv = T[T.era == "2025-26"]
    for c in CELLS + [CTRL]:
        dd_ = (dv[c] - dv.TODAY).clip(-100, 100)
        oo = (O[c] - O.TODAY).clip(-100, 100)
        y25, y26 = dd_[dv.yr == 2025].mean(), dd_[dv.yr == 2026].mean()
        wob = (dd_.sort_values().iloc[:-3].mean(), oo.sort_values().iloc[:-3].mean())
        al = pd.concat([dd_, oo])
        fi = (int((dd_.abs() > 1e-9).sum()), int((oo.abs() > 1e-9).sum()))
        gc = int(((T.TODAY >= 100) & (T[c] < 50)).sum())
        p = P.get(c, np.nan)
        ok = c in CELLS and y25 > 0 and y26 > 0 and oo.mean() > 0 and wob[0] > 0 and wob[1] > 0 and p <= 0.10
        res[c] = (ok, dd_.mean(), oo.mean())
        say(f"| {c}{' (control)' if c == CTRL else ''} | {y25:+.2f} | {y26:+.2f} | {oo.mean():+.2f} | {wob[0]:+.2f} / {wob[1]:+.2f} | "
            f"{'' if np.isnan(p) else f'{p:.3f}'} | {fi[0]} / {fi[1]} | {int((al > 1e-9).sum())} / {int((al < -1e-9).sum())} | {gc} | {'PASS' if ok else ('—' if c == CTRL else 'fail')} |")
    th = all(res["SQ2_0"][k] > res[CTRL][k] for k in (1, 2))
    for c in ("SQ2_0", CTRL):
        z = pd.concat([(dv[c] - dv.TODAY), (O[c] - O.TODAY)]).clip(-100, 100)
        e2 = np.r_[np.repeat("25-26", len(dv)), np.repeat("21-24", len(O))]
        f_ = z.abs().values > 1e-9
        say(f"  per fire (post-hoc, review): {c} " + " · ".join(f"{k} {z.values[f_ & (e2 == k)].mean():+.2f} on {int((f_ & (e2 == k)).sum())}" for k in ("25-26", "21-24")))
    say(f"\nTheory check (SQ2_0 Δ > BO2_0 Δ in both eras): {'YES' if th else 'NO'} — 25-26 {res['SQ2_0'][1]:+.2f} vs {res[CTRL][1]:+.2f} · 21-24 {res['SQ2_0'][2]:+.2f} vs {res[CTRL][2]:+.2f}")
    say("\n## Risk view (own one-per-coin set, 0.5 × 5×; information)")
    say("| cell | era | N | WR | avg | w/o best 3 | %/day | max DD | worst day |")
    say("|---|---|---|---|---|---|---|---|---|")
    for c in ["TODAY"] + CELLS:
        for e in ("2025-26", "2021-24"):
            x = SE.one(F[F.era == e], c)
            d, dd, wd = SE.path(x, c)
            say(f"| {c} | {e} | {len(x)} | {(x[c] > 0).mean():.0%} | {x[c].mean():+.2f} | {x[c].sort_values().iloc[:-3].mean():+.2f} | {d:+.3f} | {dd:.1f} | {wd:.1f} |")
    Rl = real_rows()
    if len(Rl):
        say("\n## REAL ENCORE fills (all 5 = the current batch), own 1m path + Binance 5m OI history")
        say("| cell | " + " | ".join(f"{r.pair[:-4]} {r.opened[5:10]}" for r in Rl.itertuples()) + " | Σ | Δ |")
        say("|---|" + "---|" * (len(Rl) + 2))
        for c in ["TODAY"] + CELLS + [CTRL]:
            say(f"| {c} | " + " | ".join(f"{getattr(r, c):+.1f} ({getattr(r, c + '_how')[:4]})" for r in Rl.itertuples()) + f" | {Rl[c].sum():+.1f} | {(Rl[c] - Rl.TODAY).sum():+.1f} |")
        say("OI change on the first 2 × ATR burst while held: " + " · ".join(f"{r.pair[:-4]} {r.oi_spa2:+.2f} %" if r.oi_spa2 == r.oi_spa2 else f"{r.pair[:-4]} no burst" for r in Rl.itertuples()))
    ok = [c for c in CELLS if res[c][0]]
    say(f"\nPASS cells: {', '.join(ok) if ok and th else 'none'}" + ("" if th else " (theory check failed → no cell can pass)"))
    with open(OUT, "w") as f:
        f.write("# ENCORE — squeeze vs breakout burst exit (pre-registered: ENCORE_SQUEEZE_EXIT_2026-12-18_PREREG.md) — raw output\n\n" + "\n".join(L) + "\n")


if __name__ == "__main__":
    main()
