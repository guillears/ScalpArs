#!/usr/bin/env python3
"""ENCORE — CAP on the 5 × ATR(1h) trail distance (pre-registered: reports/ENCORE_TRAIL_CAP_2026-12-18_PREREG.md).
line = max(running best − min(5 × ATR, cap % × running best), −10 net stop); fade @30 / stop / 120 h unchanged. Re-walks the DL 776 / 777 rows
(ENCORE_EXIT_SEARCH machinery, parity first) + the REAL ENCORE fills. Research only.
Usage: venv/bin/python -I -B scripts/ENCORE_TRAIL_CAP_2026-12-18.py exports_archive/scalpars_orders_paper_2026-12-18_12-18-45.csv"""
import importlib
import os
import sys
import time

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORTS = sys.argv[1:]
sys.path[:0] = [os.path.join(R, "scripts"), R]
X = importlib.import_module("ENCORE_EXIT_SEARCH_2026-12-18")   # sets sys.argv for its own build import; we keep EXPORTS above
C, S130, BLD = X.C, X.S130, X.BLD
MIN, DAY, CUT, FEE, XSIZE = X.MIN, X.DAY, X.CUT, X.FEE, X.XSIZE
W = X.W
D = os.path.join(R, "reports", "ENCORE_TRAIL_CAP_2026-12-18_data")
OUT = os.path.join(R, "reports", "ENCORE_TRAIL_CAP_2026-12-18_raw.md")
CAPS = [15, 20, 25, 30]
CELLS = [f"CAP{c}" for c in CAPS]
T1, T2 = 4.23, 5.83
rng = np.random.default_rng(1218)
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def walk(G, q, ft, fr, E=None, nmax=7200):
    """today's exit (copied from ENCORE_EXIT_SEARCH walk TODAY) + CAP cells → {cell: (net, exit bar, how, affected)}."""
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
    base = st(pk - 5 * A)
    out = {"TODAY": ex(base, fade) + (False,)}
    for cp in CAPS:
        line = st(pk - np.minimum(5 * A, cp / 100 * pk))       # NaN ATR → NaN → stop only (as today)
        r = ex(line, fade)
        aff = bool(np.any(line[:r[1] + 1] > base[:r[1] + 1] * (1 + 1e-12)))
        out[f"CAP{cp}"] = r + (aff,)
    out["_atr"] = A[0] / E * 100 if N and np.isfinite(A[0]) else np.nan
    out["_peak_held"] = gain[out["TODAY"][1]] if N else np.nan
    out["_N"] = N
    return out


def flat(x, d):
    d["atr_e"], d["peak_held"] = x.pop("_atr"), x.pop("_peak_held")
    x.pop("_N")
    for k, (nt, b, how, aff) in x.items():
        d[k], d[k + "_h"], d[k + "_how"], d[k + "_aff"] = nt, b / 60, how, aff
    return d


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
            rows.append(flat(walk(G, q, ft, fr), dict(nm=nm, pair=p, te=te, ent_t=int(r["ent_t"]), R=r["R"])))
        print(nm, "walked", sum(1 for z in rows if z["nm"] == nm), flush=True)
    F = pd.DataFrame(rows).merge(ref, on=["nm", "pair", "te"], how="left")
    F.to_pickle(f)
    return F


def real_rows():
    A = []
    for f in EXPORTS:
        d = pd.read_csv(f, low_memory=False)
        A.append(d[(d.cell_multiplier_source == "ENCORE_LONG") & (d.status == "CLOSED")])
    if not A:
        return pd.DataFrame()
    A = pd.concat(A).drop_duplicates(["opened_at", "pair"], keep="last").sort_values("opened_at")
    now = int(time.time() * 1000)
    rows = []
    for r in A.to_dict("records"):
        ent = int(pd.Timestamp(r["opened_at"]).value // 10 ** 6)
        cf = os.path.join(D, f"real_{r['pair']}_{ent}.pkl")
        if os.path.exists(cf):
            G, ft, fr, e = pd.read_pickle(cf)
        else:
            s, o = ent // MIN * MIN - 3 * DAY, []
            e = min(ent + 5 * DAY + MIN, now - MIN)
            while s < e:
                x = X.api(f"/fapi/v1/klines?symbol={r['pair']}&interval=1m&startTime={s}&endTime={e}&limit=1500")
                if not x:
                    break
                o += [z for z in x if int(z[6]) < now]
                s = int(x[-1][0]) + MIN
                time.sleep(.3)
            a = np.array([[float(z) for z in x[:11]] for x in o])
            G = dict(t=a[:, 0].astype("int64"), o=a[:, 1], h=a[:, 2], l=a[:, 3], c=a[:, 4], qv=a[:, 7], tb=a[:, 10])
            fu = X.api(f"/fapi/v1/fundingRate?symbol={r['pair']}&startTime={ent - DAY}&limit=1000")
            ft = np.array([int(z["fundingTime"]) for z in fu], "int64")
            fr = np.array([float(z["fundingRate"]) for z in fu])
            pd.to_pickle((G, ft, fr, e), cf)
        q = int(np.searchsorted(G["t"], ent // MIN * MIN))
        x = walk(G, q, ft, fr, E=float(r["entry_price"]), nmax=min(7200, len(G["t"]) - q))
        rows.append(flat(x, dict(pair=r["pair"], opened=r["opened_at"][:16], booked=float(r["pnl_percentage"]), booked_how=r["close_reason"])))
    return pd.DataFrame(rows)


def stats(x, c):
    d, dd, wd = X.path(x, c)
    s = x[c].sort_values()
    return f"{len(x)} | {(x[c] > 0).mean():.0%} | {x[c].mean():+.2f} | {s.iloc[:-3].mean():+.2f} | {x[c].median():+.2f} | {d:+.3f} | {dd:.1f} | {wd:.1f}"


def main():
    os.makedirs(D, exist_ok=True)
    F = build()
    ES = pd.read_pickle(os.path.join(R, "reports", "ENCORE_EXIT_SEARCH_2026-12-18_data", "walk.pkl"))
    M = F.merge(ES[["nm", "pair", "te", "TODAY"]].rename(columns={"TODAY": "ES_TODAY"}), on=["nm", "pair", "te"], how="left")
    p1, p2 = (M.TODAY - M.ES_TODAY).abs().max(), (F.TODAY - F.FADE).abs().max()
    say(f"rows walked {len(F)} · parity uncapped vs exit-search TODAY max |Δ| {p1:.4f} · vs enc_walk FADE {p2:.4f} (gate < 0.0001)")
    if not (p1 < 1e-4 and p2 < 1e-4 and len(F) == 710):
        say("PARITY FAILED — stop")
        return
    F["zone"] = (F.taker24h <= .503) & (F.vol24_7d > 1.613)
    F = F[(F.R >= 1) & ~F.zone].reset_index(drop=True)
    F["era"] = np.where(F.nm == "OOS", "2021-24", "2025-26")
    F["yr"] = pd.to_datetime(F.ent_t, unit="ms").dt.year
    F["terc"] = np.select([F.atr_e <= T1, F.atr_e <= T2], ["calm ≤4.23", "mid 4.23–5.83"], np.where(F.atr_e.isna(), "no ATR", "high >5.83"))
    T = pd.concat([X.one(F[F.era == e], "TODAY") for e in ("2025-26", "2021-24")])
    say(f"live-rule rows {len(F)} · today's one-per-coin set 2025-26 {int((T.era == '2025-26').sum())} · 2021-24 {int((T.era == '2021-24').sum())}")

    say("\n## Each cell on its OWN one-per-coin set (0.5 × 5× one size)")
    say("| cell | era | N | WR | avg | w/o best 3 | median | %/day | max DD | worst day |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for c in ["TODAY"] + CELLS:
        for e in ("2025-26", "2021-24"):
            say(f"| {c} | {e} | {stats(X.one(F[F.era == e], c), c)} |")

    say("\n## Paired Δ vs TODAY on today's set (winsorised ± 100) · OOS p = 2021–24 day-bootstrap studentised max-null over 4 cells")
    say("| cell | affected 25-26 / 21-24 | changed 25-26 / 21-24 | 2025 Δ | 2026 Δ | 2021–24 Δ | w/o best 3 (25-26 / 21-24) | OOS p | giants ≥+30 kept 25-26 · 21-24 · pooled | verdict |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    O = T[T.era == "2021-24"]
    dv = T[T.era == "2025-26"]
    days = (O.ent_t // DAY).values
    ud, inv = np.unique(days, return_inverse=True)
    Dm = np.column_stack([(O[c] - O.TODAY).clip(-100, 100).values for c in CELLS])
    S = np.zeros((len(ud), len(CELLS)))
    np.add.at(S, inv, Dm)
    nd = np.bincount(inv)
    m = Dm.mean(0)
    ix = rng.integers(0, len(ud), (4000, len(ud)))
    b = S[ix].sum(1) / nd[ix].sum(1)[:, None] - m
    se = b.std(0) + 1e-9
    tt = m / se
    nul = (b / se).max(1)
    res = {}
    for j, c in enumerate(CELLS):
        dd_ = (dv[c] - dv.TODAY).clip(-100, 100)
        y25, y26 = dd_[dv.yr == 2025].mean(), dd_[dv.yr == 2026].mean()
        wob = (dd_.sort_values().iloc[:-3].mean(), pd.Series(Dm[:, j]).sort_values().iloc[:-3].mean())
        p = float((nul >= tt[j]).mean())
        g = [(x.TODAY >= 30) for x in (dv, O)]
        gk = [int((x[c][gi] >= 30).sum()) for x, gi in zip((dv, O), g)]
        gn = [int(gi.sum()) for gi in g]
        gp = (gk[0] + gk[1]) / max(gn[0] + gn[1], 1)
        af = (int(dv[c + "_aff"].sum()), int(O[c + "_aff"].sum()))
        ch = (int((dd_.abs() > 1e-9).sum()), int((np.abs(Dm[:, j]) > 1e-9).sum()))
        ok = y25 > 0 and y26 > 0 and m[j] > 0 and wob[0] > 0 and wob[1] > 0 and p <= 0.10 and gp >= 0.90
        v = "NOT TESTABLE" if af[1] < 8 else ("PASS" if ok else "fail")
        res[c] = v
        say(f"| {c} | {af[0]} / {af[1]} | {ch[0]} / {ch[1]} | {y25:+.2f} | {y26:+.2f} | {m[j]:+.2f} | {wob[0]:+.2f} / {wob[1]:+.2f} | {p:.3f} | "
            f"{gk[0]}/{gn[0]} · {gk[1]}/{gn[1]} · {gp:.0%} | {v} |")

    say("\n## By ATR tercile at entry (today's set; cuts 4.23 / 5.83 % fixed) — paired Δ vs TODAY (winsorised ± 100), affected rows")
    say("| tercile | era | N | today avg | today exit stop / trail / fade-end % | " + " | ".join(f"{c} Δ (aff)" for c in CELLS) + " |")
    say("|---|---|---|---|---|" + "---|" * len(CELLS))
    for e in ("2025-26", "2021-24"):
        for tc in ("calm ≤4.23", "mid 4.23–5.83", "high >5.83", "no ATR"):
            x = T[(T.era == e) & (T.terc == tc)]
            if not len(x):
                continue
            hw = x.TODAY_how.value_counts(normalize=True)
            say(f"| {tc} | {e} | {len(x)} | {x.TODAY.mean():+.2f} | {hw.get('stop', 0):.0%} / {hw.get('trail', 0):.0%} / {hw.get('signal', 0) + hw.get('end', 0):.0%} | "
                + " | ".join(f"{(x[c] - x.TODAY).clip(-100, 100).mean():+.2f} ({int(x[c + '_aff'].sum())})" for c in CELLS) + " |")

    say("\n## Giants (today ≥ +30 on today's set): Σ today vs Σ cell, by era")
    say("| era | N giants | Σ today | " + " | ".join(f"Σ {c}" for c in CELLS) + " |")
    say("|---|---|---|" + "---|" * len(CELLS))
    for e in ("2025-26", "2021-24"):
        x = T[(T.era == e) & (T.TODAY >= 30)]
        say(f"| {e} | {len(x)} | {x.TODAY.sum():+.1f} | " + " | ".join(f"{x[c].sum():+.1f}" for c in CELLS) + " |")

    Rl = real_rows()
    if len(Rl):
        say("\n## REAL ENCORE fills (all 5 = current batch), re-walked on their own 1m paths at the real entry price — information only")
        say(f"parity TODAY vs booked (Σ): {Rl.TODAY.sum():+.1f} vs {Rl.booked.sum():+.1f} · N {len(Rl)} · ATR at entry " + " · ".join(f"{a:.1f}" for a in Rl.atr_e))
        say("| cell | N | Σ | avg | WR | affected | Δ Σ vs TODAY |")
        say("|---|---|---|---|---|---|---|")
        for c in ["TODAY"] + CELLS:
            say(f"| {c} | {len(Rl)} | {Rl[c].sum():+.1f} | {Rl[c].mean():+.2f} | {(Rl[c] > 0).mean():.0%} | {int(Rl[c + '_aff'].sum())} | {(Rl[c] - Rl.TODAY).sum():+.1f} |")
        Rl.to_csv(os.path.join(D, "real.csv"), index=False)
    say("\nverdicts: " + " · ".join(f"{c} {v}" for c, v in res.items()))
    with open(OUT, "w") as f:
        f.write("# ENCORE trail CAP — raw output (PREREG: ENCORE_TRAIL_CAP_2026-12-18_PREREG.md)\n\n" + "\n".join(L) + "\n")


if __name__ == "__main__":
    main()
