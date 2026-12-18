#!/usr/bin/env python3
"""ENCORE — best exit search after INIT 12-17/18 (pre-registered: reports/ENCORE_EXIT_SEARCH_2026-12-18_PREREG.md).
Cells on top of today's exit (−10 net stop + 5 × ATR(1h) trail + buyers-fade @30 + 120 h): close-based trail peak, trail multiplier,
fixed resting TP, resting spike limit, BTC-shock exit. Re-walks the DL 689 / DL 776 ≥ $130M UP10 re-buys on their 1m paths
(ENCORE_EXIT_2026-12-01 run() booking) + the REAL ENCORE fills on their own Binance 1m paths. Research only.
Usage: venv/bin/python -I -B scripts/ENCORE_EXIT_SEARCH_2026-12-18.py [real-export.csv ...]"""
import importlib
import json
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_data")
D = os.path.join(R, "reports", "ENCORE_EXIT_SEARCH_2026-12-18_data")
EXPORTS = sys.argv[1:]
sys.path[:0] = [os.path.join(R, "scripts"), R]
sys.argv = [sys.argv[0], "DEV,OOS"]
BLD = importlib.import_module("ENCORE_CRASH_2026-12-09_build")
C = BLD.C
S130 = importlib.import_module("scout_ht_encore130_677")
MIN, HR, DAY, CUT, FEE = 60_000, 3_600_000, 86_400_000, 130e6, .05
XSIZE = 0.5 * 0.24375 * 5
CELLS = ["PKC1", "PKC5", "K3", "K4", "K6", "K7", "TP20", "TP30", "TP50", "TP100", "SP8", "SP12", "SP15", "SPA2", "SPA3", "BTC15", "BTC25"]
OUT = os.path.join(R, "reports", "ENCORE_EXIT_SEARCH_2026-12-18.md")
rng = np.random.default_rng(1218)
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def api(path):
    for k in range(5):
        try:
            with urllib.request.urlopen("https://fapi.binance.com" + path, timeout=15) as r:
                w = int(r.headers.get("X-MBX-USED-WEIGHT-1M", "0") or 0)
                if w > 900:
                    time.sleep(30)
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            if "418" in str(e) or "429" in str(e):
                raise
            time.sleep(2 + 2 * k)
    raise RuntimeError(path)


def btc15():
    """BTCUSDT futures 15m closes (close time = open + 15 min) → (t_close_ms, close)."""
    f = os.path.join(D, "btc15m.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    s, out, end = int(pd.Timestamp("2021-10-01").value // 10 ** 6), [], int(time.time() * 1000)
    while s < end:
        x = api(f"/fapi/v1/klines?symbol=BTCUSDT&interval=15m&startTime={s}&limit=1500")
        if not x:
            break
        out += [(int(z[0]) + 15 * MIN, float(z[4])) for z in x if int(z[6]) < end]
        s = int(x[-1][0]) + 15 * MIN
        time.sleep(.25)
    a = (np.array([z[0] for z in out], "int64"), np.array([z[1] for z in out]))
    pd.to_pickle(a, f)
    return a


BT, BC = None, None


def walk(G, q, ft, fr, E=None, nmax=7200):
    """today's exit (= ENCORE_EXIT run() A5 + cvd_div@30) + the pre-registered cells → {cell: (net, exit bar, how)}."""
    t, o, h, l, c, v, tb = (G[k] for k in ("t", "o", "h", "l", "c", "qv", "tb"))
    n = min(len(t), q + nmax)
    E = o[q] * 1.001 if E is None else E
    hs = E * (100 - 10 + FEE) / (100 - FEE)
    atr = S130.atr1h(dict(t=t, h=h, l=l, c=c))
    pk = np.maximum.accumulate(np.r_[E, h[q:n]])[:-1]
    best = np.maximum.accumulate(np.r_[E, h[q:n]])[1:]
    gain = (best / E - 1) * 100
    lo, hi, op, A = l[q:n], h[q:n], o[q:n], atr[q:n]
    N = n - q
    cv, cb = np.r_[0, np.cumsum(v)], np.r_[0, np.cumsum(tb)]

    def book(i, px):
        px *= .999
        m = (ft > t[q]) & (ft <= t[q + i] + MIN - 1)
        f = -sum(r * o[min(np.searchsorted(t, x), n - 1)] / E * 100 for x, r in zip(ft[m], fr[m]))
        return (px / E - 1) * 100 - FEE - FEE * px / E + f

    def ex(line, sig=None, lev=None):
        """earliest of: line touch (low ≤ line; first on a shared bar), resting limit (high ≥ lev × 1.001, fills at max(lev, open)),
        signal at bar b → next open. → (net, bar, how)"""
        z = np.nonzero(lo <= line)[0]
        a = z[0] if len(z) else 10 ** 9
        k = 10 ** 9
        if lev is not None:
            z = np.nonzero(hi >= lev * 1.001)[0]
            k = z[0] if len(z) else 10 ** 9
        b = sig if sig is not None else 10 ** 9
        if a < 10 ** 9 and a <= k and a <= b:
            return book(a, min(line[a], op[a])), a, "stop" if line[a] <= hs * 1.0000001 else "trail"
        if k < 10 ** 9 and k <= b:
            return book(k, max(lev[k], op[k])), k, "limit"
        if b + 1 < N:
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
    st = lambda line: np.fmax(line, hs)
    out = {"TODAY": ex(st(pk - 5 * A), fade)}
    # ① close-based peaks
    pkc1 = np.maximum.accumulate(np.r_[E, c[q:n]])[:-1]
    out["PKC1"] = ex(st(pkc1 - 5 * A), fade)
    f5 = (t[q:n] + MIN) % (5 * MIN) == 0
    pkc5 = np.maximum.accumulate(np.r_[E, np.where(f5, c[q:n], -np.inf)])[:-1]
    out["PKC5"] = ex(st(pkc5 - 5 * A), fade)
    # ④ multiplier
    for k in (3, 4, 6, 7):
        out[f"K{k}"] = ex(st(pk - k * A), fade)
    base = st(pk - 5 * A)
    # ② fixed TP
    for x in (20, 30, 50, 100):
        out[f"TP{x}"] = ex(base, fade, np.full(N, E * (1 + x / 100)))
    # ③ spike limits (level from the previous 1m close; armed when the level is ≥ +10 % over entry)
    pc = c[q - 1:n - 1]
    for s in (8, 12, 15):
        lev = pc * (1 + s / 100)
        out[f"SP{s}"] = ex(base, fade, np.where(lev >= E * 1.10, lev, np.inf))
    for m in (2, 3):
        lev = pc + m * np.nan_to_num(A, nan=np.inf)
        out[f"SPA{m}"] = ex(base, fade, np.where(lev >= E * 1.10, lev, np.inf))
    # ⑤ BTC shock at 15m closes
    for cell, thr in (("BTC15", -1.5), ("BTC25", -2.5)):
        sig = fade
        for x in e:
            if fade is not None and x >= fade:
                break
            j = np.searchsorted(BT, t[q + x] + MIN)
            if j < len(BT) and BT[j] == t[q + x] + MIN and j >= 4 and (BC[j] / BC[j - 4] - 1) * 100 <= thr:
                sig = int(x)
                break
        out[cell] = ex(base, sig)
    out["_peak"] = gain[-1] if N else np.nan
    out["_peak_held"] = gain[out["TODAY"][1]] if N else np.nan       # best gain while today's exit still held (review: not the whole 120 h)
    out["_N"] = N
    return out


def build():
    f = os.path.join(D, "walk.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    ref = pd.read_pickle(os.path.join(W, "enc_walk.pkl"))[["nm", "pair", "te", "taker24h", "vol24_7d", "FADE"]]
    rows = []
    for nm in ("DEV", "OOS"):
        U = pd.read_pickle(os.path.join(W, f"enc_{nm}_B.pkl"))
        U = U[(U.trg == "UP10") & (U.usd24 >= CUT)]
        for r in U.to_dict("records"):
            p, te = r["pair"], int(r["te"])
            a = C.k1m(p, te - 2 * DAY, te + 10 * DAY)
            a = C.grid(a, max(te - 2 * DAY, int(a["t"][0])), min(te + 10 * DAY, int(a["t"][-1]) + MIN))
            G = dict(t=a["t"], o=a["o"], h=a["h"], l=a["l"], c=a["c"], qv=a["qv"], tb=a["tbq"])
            q = int(np.searchsorted(G["t"], r["ent_t"]))
            ft, fr = C.funding(p)
            if q < 1500:
                continue
            x = walk(G, q, ft, fr)
            d = dict(nm=nm, pair=p, te=te, ent_t=int(r["ent_t"]), R=r["R"], peak=x.pop("_peak"), peak_held=x.pop("_peak_held"))
            x.pop("_N")
            for k, (nt, b, how) in x.items():
                d[k], d[k + "_h"], d[k + "_how"] = nt, b / 60, how
            rows.append(d)
        print(nm, "walked", sum(1 for z in rows if z["nm"] == nm), flush=True)
    F = pd.DataFrame(rows).merge(ref, on=["nm", "pair", "te"], how="left")
    F.to_pickle(f)
    return F


def one(d, c):
    end, k = {}, []
    for i, r in d.sort_values("ent_t").iterrows():
        if r.ent_t >= end.get(r.pair, 0):
            k.append(i)
            end[r.pair] = r.ent_t + r[c + "_h"] * 3.6e6
    return d.loc[k]


def path(d, c):
    if not len(d):
        return np.nan, np.nan, np.nan
    day = ((d.ent_t + d[c + "_h"] * 3.6e6) // DAY).astype(int)
    r = (d[c] * XSIZE / 100).groupby(day).sum()
    r = r.reindex(np.arange(day.min(), day.max() + 1), fill_value=0.0).clip(lower=-0.99)
    eq = np.cumprod(1 + r.values)
    return (eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(eq) - 1).min() * 100, r.min() * 100


def real_rows():
    """REAL ENCORE fills (dedup opened_at, pair over the given exports) re-walked on their own Binance 1m paths."""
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
            x = api(f"/fapi/v1/klines?symbol={r['pair']}&interval=1m&startTime={s}&endTime={e}&limit=1500")
            if not x:
                break
            o += [z for z in x if int(z[6]) < now]
            s = int(x[-1][0]) + MIN
            time.sleep(.3)
        a = np.array([[float(z) for z in x[:11]] for x in o])
        G = dict(t=a[:, 0].astype("int64"), o=a[:, 1], h=a[:, 2], l=a[:, 3], c=a[:, 4], qv=a[:, 7], tb=a[:, 10])
        q = int(np.searchsorted(G["t"], ent // MIN * MIN))
        fu = api(f"/fapi/v1/fundingRate?symbol={r['pair']}&startTime={ent - DAY}&limit=1000")
        ft = np.array([int(z["fundingTime"]) for z in fu], "int64")
        fr = np.array([float(z["fundingRate"]) for z in fu])
        x = walk(G, q, ft, fr, E=float(r["entry_price"]), nmax=min(7200, len(G["t"]) - q))
        d = dict(pair=r["pair"], opened=r["opened_at"][:16], booked=float(r["pnl_percentage"]), booked_how=r["close_reason"],
                 peak=x.pop("_peak"), peak_held=x.pop("_peak_held"), open_end=bool(e >= now - 2 * MIN and x["_N"] < 7200))
        x.pop("_N")
        for k, (nt, b, how) in x.items():
            d[k], d[k + "_how"], d[k + "_h"] = nt, how, b / 60
        rows.append(d)
    return pd.DataFrame(rows)


def main():
    global BT, BC
    os.makedirs(D, exist_ok=True)
    BT, BC = btc15()
    F = build()
    par = (F.TODAY - F.FADE).abs()
    say(f"rows walked {len(F)} · parity today's exit vs enc_walk FADE: max |Δ| {par.max():.4f} (gate < 0.01)")
    if not par.max() < 0.01:
        say("PARITY FAILED — stop")
        return
    F["zone"] = (F.taker24h <= .503) & (F.vol24_7d > 1.613)
    F = F[(F.R >= 1) & ~F.zone].reset_index(drop=True)
    F["era"] = np.where(F.nm == "OOS", "2021-24", "2025-26")
    F["yr"] = pd.to_datetime(F.ent_t, unit="ms").dt.year
    T = pd.concat([one(F[F.era == e], "TODAY") for e in ("2025-26", "2021-24")])
    say(f"live-rule rows (R ≥ 1, CHURN skip): {len(F)} · today's one-per-coin set: 2025-26 {int((T.era == '2025-26').sum())} · 2021-24 {int((T.era == '2021-24').sum())}")
    say("\n## Today's exit (reference)")
    for e in ("2025-26", "2021-24"):
        x = T[T.era == e]
        d, dd, wd = path(x, "TODAY")
        say(f"  {e}: N {len(x)} · WR {(x.TODAY > 0).mean():.0%} · avg {x.TODAY.mean():+.2f} · w/o best 3 {x.TODAY.sort_values().iloc[:-3].mean():+.2f} · "
            f"%/day {d:+.3f} · max DD {dd:.1f} · worst day {wd:.1f} · giants ≥ +100 {int((x.TODAY >= 100).sum())} · "
            f"best ≥ +20 WHILE HELD but sold < +5: {int(((x.peak_held >= 20) & (x.TODAY < 5)).sum())}")
    say("\n## Cells — paired Δ vs today on today's trades (winsorised ± 100); OOS p = 2021–24 day-bootstrap STUDENTISED max-null over all cells")
    say("| cell | 2025 Δ | 2026 Δ | 2021–24 Δ | w/o best 3 (25-26 / 21-24) | OOS p | WR today → cell (25-26) | giants cut (25-26 / 21-24) | fires (25-26 / 21-24) | verdict |")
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
    tt = m / se
    nul = (b / se).max(1)
    res = {}
    for j, c in enumerate(CELLS):
        dv = T[T.era == "2025-26"]
        dd_ = (dv[c] - dv.TODAY).clip(-100, 100)
        y25, y26 = dd_[dv.yr == 2025].mean(), dd_[dv.yr == 2026].mean()
        wob = (dd_.sort_values().iloc[:-3].mean(), pd.Series(Dm[:, j]).sort_values().iloc[:-3].mean())
        p = float((nul >= tt[j]).mean())
        gc = (int(((dv.TODAY >= 100) & (dv[c] < 50)).sum()), int(((O.TODAY >= 100) & (O[c] < 50)).sum()))
        fi = (int((dv[c + "_how"].isin(["limit", "signal"]) & (dd_ != 0)).sum()) if c[:2] in ("TP", "SP", "BT") else int((dd_.abs() > 1e-9).sum()),
              int((O[c + "_how"].isin(["limit", "signal"]) & ((O[c] - O.TODAY).abs() > 1e-9)).sum()) if c[:2] in ("TP", "SP", "BT") else int((Dm[:, j] != 0).sum()))
        ok = y25 > 0 and y26 > 0 and m[j] > 0 and wob[0] > 0 and wob[1] > 0 and p <= 0.10
        res[c] = ok
        say(f"| {c} | {y25:+.2f} | {y26:+.2f} | {m[j]:+.2f} | {wob[0]:+.2f} / {wob[1]:+.2f} | {p:.3f} | {(dv.TODAY > 0).mean():.0%} → {(dv[c] > 0).mean():.0%} | "
            f"{gc[0]} / {gc[1]} | {fi[0]} / {fi[1]} | {'PASS' if ok else 'fail'} |")
    say("\n## Risk view (each cell's OWN one-position-per-coin set, 0.5 × 5×; information)")
    say("| cell | era | N | WR | avg | w/o best 3 | %/day | max DD | worst day |")
    say("|---|---|---|---|---|---|---|---|---|")
    for c in ["TODAY"] + CELLS:
        for e in ("2025-26", "2021-24"):
            x = one(F[F.era == e], c)
            d, dd, wd = path(x, c)
            say(f"| {c} | {e} | {len(x)} | {(x[c] > 0).mean():.0%} | {x[c].mean():+.2f} | {x[c].sort_values().iloc[:-3].mean():+.2f} | {d:+.3f} | {dd:.1f} | {wd:.1f} |")
    say("\n## Round-trip shape (today's set, 2025-26 + 2021-24): trades whose best WHILE HELD ≥ +20 % and today sells < +5 % — what each cell books on THEM vs the rest")
    say("| cell | round-trips N | today avg | cell avg | rest N | rest Δ |")
    say("|---|---|---|---|---|---|")
    rt = (T.peak_held >= 20) & (T.TODAY < 5)
    for c in CELLS:
        say(f"| {c} | {int(rt.sum())} | {T.TODAY[rt].mean():+.2f} | {T[c][rt].mean():+.2f} | {int((~rt).sum())} | {(T[c] - T.TODAY)[~rt].clip(-100, 100).mean():+.2f} |")
    Rl = real_rows()
    if len(Rl):
        say("\n## REAL ENCORE fills (current batch = every real ENCORE trade so far), re-walked on their own 1m paths at the real entry price")
        say("parity: TODAY vs booked → " + " · ".join(f"{r.pair} {r.TODAY:+.2f} vs {r.booked:+.2f}" for r in Rl.itertuples()))
        say("| cell | " + " | ".join(f"{r.pair[:-4]} {r.opened[5:10]}" for r in Rl.itertuples()) + " | Σ | Δ vs TODAY |")
        say("|---|" + "---|" * (len(Rl) + 2))
        for c in ["TODAY"] + CELLS:
            say(f"| {c} | " + " | ".join(f"{getattr(r, c):+.1f} ({getattr(r, c + '_how')[:4]})" for r in Rl.itertuples()) +
                f" | {Rl[c].sum():+.1f} | {(Rl[c] - Rl.TODAY).sum():+.1f} |")
        say("(an 'end' exit = still open at the data end, marked at the last close)")
        Rl.to_csv(os.path.join(D, "real.csv"), index=False)
    say("\nPASS cells: " + (", ".join(c for c, v in res.items() if v) or "none"))
    with open(OUT, "w") as f:
        f.write("# ENCORE — best exit search (pre-registered: ENCORE_EXIT_SEARCH_2026-12-18_PREREG.md) — raw output\n\n" + "\n".join(L) + "\n")


if __name__ == "__main__":
    main()
