#!/usr/bin/env python3
"""ENCORE — RATCHET trail (line never falls) on TODAY's exit (−10 stop · 5 × ATR(1h) trail · buyers-fade @30 · 120 h) + the DL 693 crash guard
(pre-registered: reports/ENCORE_RATCHET_2026-12-20_PREREG.md). Re-uses the ENCORE_TRAIL_CAP_2026-12-18 walk + rows (parity first) and the real fills.
Research only. Usage: venv/bin/python -I -B scripts/ENCORE_RATCHET_2026-12-20.py <export.csv> [...]"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORTS = sys.argv[1:]
sys.path[:0] = [os.path.join(R, "scripts"), R]
TC = importlib.import_module("ENCORE_TRAIL_CAP_2026-12-18")
X, S130 = TC.X, TC.S130
MIN, DAY, FEE = X.MIN, X.DAY, X.FEE
XSIZE = 0.75 * 0.24375 * 5                       # today's ENCORE size (DL 783), one size for every fill
D = os.path.join(R, "reports", "ENCORE_RATCHET_2026-12-20_data")
OUT = os.path.join(R, "reports", "ENCORE_RATCHET_2026-12-20_raw.md")
rng = np.random.default_rng(1220)
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def walk(G, q, ft, fr, E=None, nmax=7200):
    """TC.walk's TODAY + the RATCHET line → {cell: (net, exit bar, how, affected)}."""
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
    raw = pk - 5 * A
    base = st(raw)
    rat = np.fmax.accumulate(raw) if N else raw        # running max ignoring NaN (a NaN hour keeps the last line, as the engine keeps its last ATR)
    rat = np.where(np.isnan(raw) & np.isnan(rat), np.nan, rat)
    rl = st(rat)
    out = {"TODAY": ex(base, fade) + (False,)}
    r = ex(rl, fade)
    out["RATCHET"] = r + (bool(np.any(rl[:r[1] + 1] > base[:r[1] + 1] * (1 + 1e-12))),)
    out["_atr"] = A[0] / E * 100 if N and np.isfinite(A[0]) else np.nan
    out["_peak_held"] = gain[out["TODAY"][1]] if N else np.nan
    out["_N"] = N
    return out


TC.walk = walk                                    # TC.build / TC.real_rows call the module-level walk
TC.D = D
TC.EXPORTS = EXPORTS


def stats(x, c):
    d, dd, wd = path(x, c)
    s = x[c].sort_values()
    return f"{len(x)} | {(x[c] > 0).mean():.0%} | {x[c].mean():+.2f} | {s.iloc[:-3].mean():+.2f} | {d:+.3f} | {dd:.1f} | {wd:.1f}"


def path(d, c):
    if not len(d):
        return np.nan, np.nan, np.nan
    day = ((d.ent_t + d[c + "_h"] * 3.6e6) // DAY).astype(int)
    r = (d[c] * XSIZE / 100).groupby(day).sum()
    r = r.reindex(np.arange(day.min(), day.max() + 1), fill_value=0.0).clip(lower=-0.99)
    eq = np.r_[1.0, np.cumprod(1 + r.values)]
    return (eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(eq) - 1).min() * 100, r.min() * 100


def main():
    os.makedirs(D, exist_ok=True)
    F = TC.build()
    ES = pd.read_pickle(os.path.join(R, "reports", "ENCORE_EXIT_SEARCH_2026-12-18_data", "walk.pkl"))
    M = F.merge(ES[["nm", "pair", "te", "TODAY"]].rename(columns={"TODAY": "ES_TODAY"}), on=["nm", "pair", "te"], how="left")
    p1, p2 = (M.TODAY - M.ES_TODAY).abs().max(), (F.TODAY - F.FADE).abs().max()
    say(f"rows walked {len(F)} · parity TODAY vs exit-search TODAY max |Δ| {p1:.4f} · vs enc_walk FADE {p2:.4f} (gate < 0.0001)")
    if not (p1 < 1e-4 and p2 < 1e-4 and len(F) == 710):
        say("PARITY FAILED — stop")
        return
    F["zone"] = (F.taker24h <= .503) & (F.vol24_7d > 1.613)
    F = F[(F.R >= 1) & ~F.zone].reset_index(drop=True)
    F["era"] = np.where(F.nm == "OOS", "2021-24", "2025-26")
    F["yr"] = pd.to_datetime(F.ent_t, unit="ms").dt.year
    B = pd.read_csv(os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_blocked.csv"))
    F["ent_s"] = pd.to_datetime(F.ent_t, unit="ms").dt.strftime("%Y-%m-%d %H:%M")
    key = set(zip(B.pair, B.entry))
    F["crash"] = [(p, s) in key for p, s in zip(F.pair, F.ent_s)]
    n0 = len(F)
    F = F[~F.crash].reset_index(drop=True)
    say(f"live-rule rows {n0} → crash-guard removes {n0 - len(F)} (blocked list {len(key)} unique entries) → {len(F)}")
    T = pd.concat([X.one(F[F.era == e], "TODAY") for e in ("2025-26", "2021-24")])

    say("\n## Each cell on its OWN one-per-coin set (0.75 × 5× one size, X = 0.914)")
    say("| cell | era | N | WR | avg | w/o best 3 | %/day | max DD | worst day |")
    say("|---|---|---|---|---|---|---|---|---|")
    for c in ("TODAY", "RATCHET"):
        for e in ("2025-26", "2021-24"):
            say(f"| {c} | {e} | {stats(X.one(F[F.era == e], c), c)} |")

    dv, O = T[T.era == "2025-26"], T[T.era == "2021-24"]
    dd_ = (dv.RATCHET - dv.TODAY).clip(-100, 100)
    do = (O.RATCHET - O.TODAY).clip(-100, 100)
    days = (O.ent_t // DAY).values
    ud, inv = np.unique(days, return_inverse=True)
    S = np.bincount(inv, weights=do.values)
    nd = np.bincount(inv)
    ix = rng.integers(0, len(ud), (4000, len(ud)))
    bm = S[ix].sum(1) / nd[ix].sum(1)
    p = float((bm <= 0).mean())
    wob = (dd_.sort_values().iloc[:-3].mean(), do.sort_values().iloc[:-3].mean())
    g = [(x.TODAY >= 30) for x in (dv, O)]
    gk = [int((x.RATCHET[gi] >= 30).sum()) for x, gi in zip((dv, O), g)]
    gn = [int(gi.sum()) for gi in g]
    gp = (gk[0] + gk[1]) / max(gn[0] + gn[1], 1)
    gs = [(x.TODAY[gi].sum(), x.RATCHET[gi].sum()) for x, gi in zip((dv, O), g)]
    af = (int(dv.RATCHET_aff.sum()), int(O.RATCHET_aff.sum()))
    y25, y26 = dd_[dv.yr == 2025].mean(), dd_[dv.yr == 2026].mean()
    d0 = [path(X.one(F[F.era == e], "TODAY"), "TODAY")[0] for e in ("2025-26", "2021-24")]
    d1 = [path(X.one(F[F.era == e], "RATCHET"), "RATCHET")[0] for e in ("2025-26", "2021-24")]
    say("\n## Paired Δ vs TODAY on today's set (winsorised ± 100)")
    say("| affected 25-26 / 21-24 | 2025 Δ | 2026 Δ | 2021–24 Δ | w/o best-3 Δ (25-26 / 21-24) | 2021–24 day-bootstrap P(Δ ≤ 0) | giants ≥ +30 kept 25-26 · 21-24 · pooled | Σ giants today → ratchet 25-26 · 21-24 |")
    say("|---|---|---|---|---|---|---|---|")
    say(f"| {af[0]} / {af[1]} | {y25:+.2f} | {y26:+.2f} | {do.mean():+.2f} | {wob[0]:+.2f} / {wob[1]:+.2f} | {p:.3f} | {gk[0]}/{gn[0]} · {gk[1]}/{gn[1]} · {gp:.0%} | "
        f"{gs[0][0]:+.0f} → {gs[0][1]:+.0f} · {gs[1][0]:+.0f} → {gs[1][1]:+.0f} |")
    ok = y25 > 0 and y26 > 0 and do.mean() > 0 and wob[0] > 0 and wob[1] > 0 and p <= 0.10 and gp >= 0.90 and d1[0] >= d0[0] and d1[1] >= d0[1]
    v = "NOT TESTABLE" if af[1] < 8 else ("CANDIDATE" if ok else "FAIL")
    say(f"\nDCR today → ratchet: 2025-26 {d0[0]:+.3f} → {d1[0]:+.3f} · 2021-24 {d0[1]:+.3f} → {d1[1]:+.3f} %/day")

    say("\n## Where it acts (affected rows on today's set): today's exit reason → Δ")
    say("| era | today exit | N affected | avg today | avg ratchet | Σ Δ |")
    say("|---|---|---|---|---|---|")
    for e, x in (("2025-26", dv), ("2021-24", O)):
        a = x[x.RATCHET_aff]
        for hw, y in a.groupby("TODAY_how"):
            say(f"| {e} | {hw} | {len(y)} | {y.TODAY.mean():+.2f} | {y.RATCHET.mean():+.2f} | {(y.RATCHET - y.TODAY).sum():+.1f} |")

    Rl = TC.real_rows()
    if len(Rl):
        say("\n## REAL ENCORE fills, re-walked on their own 1m paths at the real entry price (information only)")
        say(f"parity TODAY vs booked (Σ): {Rl.TODAY.sum():+.1f} vs {Rl.booked.sum():+.1f} · N {len(Rl)}")
        say("| cell | N | Σ | avg | WR | affected | Δ Σ vs TODAY |")
        say("|---|---|---|---|---|---|---|")
        for c in ("TODAY", "RATCHET"):
            say(f"| {c} | {len(Rl)} | {Rl[c].sum():+.1f} | {Rl[c].mean():+.2f} | {(Rl[c] > 0).mean():.0%} | {int(Rl[c + '_aff'].sum())} | {(Rl[c] - Rl.TODAY).sum():+.1f} |")
        say("| pair | opened | booked | today walk | ratchet |")
        say("|---|---|---|---|---|")
        for r in Rl.itertuples():
            say(f"| {r.pair} | {r.opened} | {r.booked:+.1f} ({r.booked_how}) | {r.TODAY:+.1f} ({r.TODAY_how}) | {r.RATCHET:+.1f} ({r.RATCHET_how}) |")
        Rl.to_csv(os.path.join(D, "real.csv"), index=False)
    say(f"\nverdict (frozen rule): RATCHET {v}")
    with open(OUT, "w") as f:
        f.write("# ENCORE RATCHET on today's exit — raw output (PREREG: ENCORE_RATCHET_2026-12-20_PREREG.md)\n\n" + "\n".join(L) + "\n")


if __name__ == "__main__":
    main()
