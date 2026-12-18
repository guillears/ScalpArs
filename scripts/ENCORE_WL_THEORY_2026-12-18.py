#!/usr/bin/env python3
"""ENCORE — winners vs losers, THEORY FIRST, under today's exit (pre-registered: reports/ENCORE_WL_THEORY_2026-12-18_PREREG.md + ADDENDUM 1).
Cohort = the DL 776 / 777 walk set (ENCORE_EXIT_SEARCH build(), parity vs enc_walk FADE), R ≥ 1, CHURN skip, MARKET_CRASH rows removed,
then one position per coin on today's exit. 13 pre-registered entry variables (no look-ahead: bars / snapshots closed before ent_t),
fixed directions + cuts (medians of 2025–26 written to cuts.json BEFORE outcomes are joined), 3-era reads, family-wise day-block null.
Steps: feat (features + cuts, no outcomes) → eval (anatomy, 1D, BTC regime × variable 2D, verdict). Research only.
Usage: venv/bin/python -I -B scripts/ENCORE_WL_THEORY_2026-12-18.py feat|eval"""
import importlib
import io
import json
import os
import pickle
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(R, "reports", "ENCORE_WL_THEORY_2026-12-18_data")
W = os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_data")
SQ_MD = os.path.join(R, "reports", "ENCORE_SQUEEZE_EXIT_2026-12-18_data", "metr")   # read-only reuse (OI only)
STEP = sys.argv[1] if len(sys.argv) > 1 else "eval"
sys.path[:0] = [os.path.join(R, "scripts"), R]
sys.argv = [sys.argv[0]]
SE = importlib.import_module("ENCORE_EXIT_SEARCH_2026-12-18")   # build(), one(), C (patched 1m / funding readers)
C, BLD = SE.C, SE.BLD
MIN, HR, DAY = 60_000, 3_600_000, 86_400_000
OUT = os.path.join(R, "reports", "ENCORE_WL_THEORY_2026-12-18.md")
SPOT = "https://data.binance.vision/data/spot/daily/klines"
os.makedirs(D, exist_ok=True)
MYK1, MYMD, MYSP = (os.path.join(D, x) for x in ("k1m", "metr", "spot"))
for x in (MYK1, MYMD, MYSP):
    os.makedirs(x, exist_ok=True)

# the 1m reader: our folder first, then the ENCORE_CRASH + STATE_EXIT caches (never written); fetches land in OUR folder
_old_path = BLD._path
BLD._path = lambda p, ds: (lambda f: f if os.path.exists(f) else _old_path(p, ds))(os.path.join(MYK1, p, ds + ".npz"))
C.K1 = MYK1

VARS = [  # name, family, good side ('hi' / 'lo'), cut ('med' or a round number)
    ("spot_share24", "F1 who buys", "hi", "med"), ("taker24h", "F1 who buys", "hi", "med"), ("taker_red", "F1 who buys", "hi", "med"),
    ("oi_4h", "F2 positioning", "hi", 0.0), ("oi_vs_px24", "F2 positioning", "hi", "med"), ("funding", "F2 positioning", "lo", 0.01),
    ("vol_conc24", "F3 persistence", "lo", "med"), ("buyhrs12", "F3 persistence", "hi", "med"), ("vol24_7d", "F3 persistence", "hi", "med"),
    ("vs_vwap24", "F4 extension", "lo", "med"), ("ret60", "F4 extension", "lo", "med"),
    ("btc24", "F5 market", "hi", 0.0), ("btc_reg", "F5 market", "hi", 0.0)]
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def cohort():
    F = SE.build()
    par = (F.TODAY - F.FADE).abs().max()
    assert par < 0.01, f"parity failed {par}"
    ew = pd.read_pickle(os.path.join(W, "enc_walk.pkl"))[["nm", "pair", "te", "crash"]]
    F = F.merge(ew, on=["nm", "pair", "te"], how="left", validate="one_to_one")
    assert F.crash.notna().all()
    F["zone"] = (F.taker24h <= .503) & (F.vol24_7d > 1.613)
    F = F[(F.R >= 1) & ~F.zone].reset_index(drop=True)
    F["era"] = np.where(F.nm == "OOS", "2021-24", "2025-26")
    pre = {e: len(SE.one(F[F.era == e], "TODAY")) for e in ("2025-26", "2021-24")}
    G = F[~F.crash.astype(bool)]
    T = pd.concat([SE.one(G[G.era == e], "TODAY") for e in ("2025-26", "2021-24")]).reset_index(drop=True)
    T["yr"] = pd.to_datetime(T.ent_t, unit="ms").dt.year
    T["eyr"] = np.where(T.era == "2021-24", "2021-24", T.yr.astype(str))
    return T, par, pre


# ---------- data (data.binance.vision only: no fapi weight used) ----------
def met_day(p, ds):
    f = os.path.join(MYMD, p, ds + ".npz")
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
        for base in (MYMD, SQ_MD):
            f = os.path.join(base, p, ds + ".npz")
            if os.path.exists(f):
                z = np.load(f)
                if len(z["t"]):
                    P.append((z["t"], z["oi"]))
                break
    if not P:
        return None
    t, o = np.concatenate([a for a, _ in P]), np.concatenate([b for _, b in P])
    s = np.argsort(t, kind="stable")
    t, o = t[s], o[s]
    k = np.isfinite(o) & (o > 0)
    return t[k], o[k]


def spot_names(p):
    n = [p]
    for pre in ("1000000", "1000", "1M"):
        if p.startswith(pre):
            n.append(p[len(pre):])
    return n


def spot_day(s, ds):
    f = os.path.join(MYSP, s, ds + ".npy")
    if os.path.exists(f):
        return
    os.makedirs(os.path.dirname(f), exist_ok=True)
    z = C._get(f"{SPOT}/{s}/1h/{s}-1h-{ds}.zip")
    a = np.zeros((0, 2))
    if z:
        rows = C._csv_rows(zipfile.ZipFile(io.BytesIO(z)).open(zipfile.ZipFile(io.BytesIO(z)).namelist()[0]).read())
        a = np.array([[float(r[0]), float(r[7])] for r in rows]).reshape(-1, 2)
        if len(a) and a[0, 0] > 1e14:          # spot files from 2025 carry microseconds
            a[:, 0] /= 1000
    np.save(f, a)


def spot_bars(p, t0, t1):
    for s in spot_names(p):
        A = [np.load(os.path.join(MYSP, s, ds + ".npy")) for ds in C.days_of(t0, t1) if os.path.exists(os.path.join(MYSP, s, ds + ".npy"))]
        A = np.concatenate(A) if A else np.zeros((0, 2))
        if len(A):
            return A, s
    return np.zeros((0, 2)), None


def macro():
    M = pickle.load(open(os.path.join(W, "macro.pkl"), "rb"))
    b = np.array(M["btc_1h"], float)
    d = np.array(M["btc_1d"], float)
    dc = pd.Series(d[:, 4])
    reg = ((dc.ewm(span=50, adjust=False).mean() / dc.ewm(span=200, adjust=False).mean() - 1) * 100).values
    return (b[:, 0].astype("int64") + HR, b[:, 4]), (d[:, 0].astype("int64") + DAY, reg)


def feats(r, BTC1, BTCD):
    p, ent = r["pair"], int(r["ent_t"])
    a = C.k1m(p, ent - 8 * DAY, ent + MIN)
    if a is None:
        return {}
    G = C.grid(a, ent - 8 * DAY, ent + MIN)
    t, o, h, l, c, v, tb = G["t"], G["o"], G["h"], G["l"], G["c"], G["qv"], G["tbq"]
    q = int(np.searchsorted(t, ent))
    assert t[q] == ent
    f = {"cov7d": float(G["present"][q - 10080:q].mean())}
    S = lambda arr, n: arr[q - n:q].sum()
    f["taker24h"] = S(tb, 1440) / max(S(v, 1440), 1e-9)
    O5, C5 = o[q - 240:q].reshape(48, 5)[:, 0], c[q - 240:q].reshape(48, 5)[:, -1]
    V5, T5 = v[q - 240:q].reshape(48, 5).sum(1), tb[q - 240:q].reshape(48, 5).sum(1)
    dn = C5 < O5
    f["taker_red"] = T5[dn].sum() / V5[dn].sum() if V5[dn].sum() > 0 else np.nan
    H24 = v[q - 1440:q].reshape(24, 60).sum(1)
    f["vol_conc24"] = H24.max() / max(H24.sum(), 1e-9)
    f["buyhrs12"] = float(((2 * tb[q - 720:q].reshape(12, 60).sum(1) - v[q - 720:q].reshape(12, 60).sum(1)) > 0).sum())
    f["vol24_7d"] = S(v, 1440) / max(S(v, 10080) / 7, 1e-9) if f["cov7d"] > .9 else np.nan
    vw = (v[q - 1440:q] * (h + l + c)[q - 1440:q] / 3).sum() / max(S(v, 1440), 1e-9)
    f["vs_vwap24"] = (c[q - 1] / vw - 1) * 100
    f["ret60"] = (c[q - 1] / c[q - 61] - 1) * 100
    ret24 = (c[q - 1] / c[q - 1441] - 1) * 100
    ft, fr = C.funding(p)
    z = np.searchsorted(ft, ent) - 1                       # last settlement strictly before the entry
    f["funding"] = fr[z] * 100 if z >= 0 and ent - ft[z] < 9 * HR else np.nan
    M = met(p, ent - 2 * DAY, ent + MIN)
    if M is not None:
        mt, mo = M
        def oi(back):
            j = np.searchsorted(mt, ent - 5 * MIN - back * MIN, "right") - 1
            return mo[j] if j >= 0 and ent - 5 * MIN - back * MIN - mt[j] < 30 * MIN else np.nan
        f["oi_4h"] = (oi(0) / oi(240) - 1) * 100
        f["oi_vs_px24"] = (oi(0) / oi(1440) - 1) * 100 - ret24
    else:
        f["oi_4h"] = f["oi_vs_px24"] = np.nan
    H = ent // HR * HR                                     # the 24 FULL hours before the entry hour
    sp, sname = spot_bars(p, H - 25 * HR, H)
    pv = v[(t >= H - 24 * HR) & (t < H)].sum()
    sv = sp[(sp[:, 0] >= H - 24 * HR) & (sp[:, 0] < H), 1].sum() if len(sp) else 0.0
    f["spot_share24"] = sv / pv if pv > 0 else np.nan
    f["spot_sym"] = sname or ""
    j = np.searchsorted(BTC1[0], ent, "right") - 1         # last BTC 1h bar CLOSED at or before entry
    f["btc24"] = (BTC1[1][j] / BTC1[1][j - 24] - 1) * 100
    k = np.searchsorted(BTCD[0], ent, "right") - 1         # last daily candle CLOSED before entry
    f["btc_reg"] = BTCD[1][k]
    f["btc_day_close"] = int(BTCD[0][k])
    return f


def feat():
    T, par, pre = cohort()
    say(f"cohort: parity {par:.4f} · before crash guard {pre} · after: " + str(T.era.value_counts().to_dict()))
    need = sorted({(r.pair, ds) for r in T.itertuples() for ds in C.days_of(r.ent_t - 8 * DAY, r.ent_t + MIN)
                   if not BLD._path(r.pair, ds)})
    print("1m days to fetch", len(need), flush=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda x: C.fetch_kday(*x), need))
    C._KC.clear()
    md = sorted({(r.pair, ds) for r in T.itertuples() for ds in C.days_of(r.ent_t - 2 * DAY, r.ent_t + MIN)
                 if not os.path.exists(os.path.join(SQ_MD, r.pair, ds + ".npz"))})
    print("metrics days", len(md), flush=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda x: met_day(*x), md))
    sd = sorted({(s, ds) for r in T.itertuples() for s in spot_names(r.pair) for ds in C.days_of(r.ent_t // HR * HR - 25 * HR, r.ent_t // HR * HR)})
    print("spot days", len(sd), flush=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda x: spot_day(*x), sd))
    BTC1, BTCD = macro()
    rows = []
    for r in T.to_dict("records"):
        rows.append(dict(nm=r["nm"], pair=r["pair"], te=r["te"], ent_t=r["ent_t"], **feats(r, BTC1, BTCD)))
    X = pd.DataFrame(rows)
    X.to_pickle(os.path.join(D, "features.pkl"))
    # join check (features only, no outcomes): our taker24h / vol24_7d vs the walk set's own columns
    J = X.merge(T[["nm", "pair", "te", "taker24h", "vol24_7d"]], on=["nm", "pair", "te"], suffixes=("", "_ref"), validate="one_to_one")
    say(f"join check: taker24h max |Δ| {(J.taker24h - J.taker24h_ref).abs().max():.4f} · vol24_7d median |Δ| {(J.vol24_7d - J.vol24_7d_ref).abs().median():.4f} "
        f"(max {(J.vol24_7d - J.vol24_7d_ref).abs().max():.3f})")
    dv = X[X.nm == "DEV"]
    cuts = {v: (float(dv[v].median()) if c == "med" else float(c)) for v, _, _, c in VARS}
    cov = {v: {e: float(X[X.nm == n][v].notna().mean()) for e, n in (("2025-26", "DEV"), ("2021-24", "OOS"))} for v, *_ in VARS}
    json.dump(dict(cuts=cuts, coverage=cov, written_utc=pd.Timestamp.utcnow().isoformat()), open(os.path.join(D, "cuts.json"), "w"), indent=1)
    say("cuts frozen (outcome-free): " + " · ".join(f"{k} {v:.4g}" for k, v in cuts.items()))
    say("coverage: " + " · ".join(f"{k} {c['2025-26']:.0%}/{c['2021-24']:.0%}" for k, c in cov.items()))
    say(f"spot listed (share > 0): 2025-26 {(dv.spot_share24 > 0).mean():.0%} · 2021-24 {(X[X.nm == 'OOS'].spot_share24 > 0).mean():.0%}")


# ---------- evaluation ----------
def welch(y, g):
    a, b = y[g], y[~g]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b) + 1e-12)


def tmat(Y, Gs, Ks):
    """Welch t per candidate (vectorised over shuffles): Y = draws × n, Gs / Ks = cand × n bool (good side / scored)."""
    out = []
    for g, k in zip(Gs, Ks):
        a, b = g & k, ~g & k
        na, nb = a.sum(), b.sum()
        if na < 2 or nb < 2:
            out.append(np.full(Y.shape[0], np.nan))
            continue
        ya, yb = Y[:, a], Y[:, b]
        out.append((ya.mean(1) - yb.mean(1)) / np.sqrt(ya.var(1, ddof=1) / na + yb.var(1, ddof=1) / nb + 1e-12))
    return np.array(out).T


def day_block_perm(days, n, draws, rng):
    """ENCORE_WL shuf(): whole days in a random order, rows re-dealt with a random roll (draws × n index matrix)"""
    ud = np.unique(days)
    pos = [np.nonzero(days == d)[0] for d in ud]
    M = np.empty((draws, n), int)
    for k in range(draws):
        ix = np.concatenate([pos[i] for i in rng.permutation(len(ud))])
        M[k] = np.roll(ix, rng.integers(n))
    return M


def side(X, v, how, cut):
    x = X[v].values.astype(float)
    k = np.isfinite(x)
    g = (x > cut) if how == "hi" else (x <= cut)
    return g & k, k


def stretches(X):
    """BTC regime stretch id per fill: runs of consecutive closed days with the same BTC_BULL sign"""
    _, (dt, reg) = None, macro()[1]
    bull = reg > 0
    run = np.r_[0, np.cumsum(bull[1:] != bull[:-1])]
    k = np.searchsorted(dt, X.ent_t.values, "right") - 1
    return run[k]


def fmt(x, p=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{p}f}"


def read(X, g, k, era_col="eyr"):
    """per era: good N / avg / giant rate, other N / avg / giant rate, gap"""
    o = {}
    for e in ("2025", "2026", "2021-24"):
        m = (X[era_col] == e).values & k
        a, b = X.TODAY.values[m & g], X.TODAY.values[m & ~g]
        o[e] = dict(na=len(a), nb=len(b), aa=a.mean() if len(a) else np.nan, ab=b.mean() if len(b) else np.nan,
                    ga=(a >= 30).mean() if len(a) else np.nan, gb=(b >= 30).mean() if len(b) else np.nan,
                    wa=(a > 0).mean() if len(a) else np.nan, wb=(b > 0).mean() if len(b) else np.nan,
                    gap=(a.mean() - b.mean()) if len(a) >= 5 and len(b) >= 5 else np.nan)
    return o


def wob3(X, g, k, era):
    m = (X.era == era).values & k
    y = X.TODAY.values.copy()
    best = np.argsort(np.where(m, y, -np.inf))[-3:]
    mm = m.copy()
    mm[best] = False
    a, b = y[mm & g], y[mm & ~g]
    return a.mean() - b.mean() if len(a) and len(b) else np.nan


def giants_kept(X, g, k, regime_mask=None):
    rm = np.ones(len(X), bool) if regime_mask is None else regime_mask
    out, ok = {}, True
    gi = (X.TODAY.values >= 30) & k & rm
    pooled = None
    for e in ("2025-26", "2021-24"):
        m = gi & (X.era == e).values
        out[e] = (int((m & g).sum()), int(m.sum()))
    small = [e for e in out if out[e][1] < 3]
    if small:
        n_g = sum(v[0] for v in out.values()); n = sum(v[1] for v in out.values())
        pooled = (n_g, n)
        ok = n > 0 and n_g / n >= .6
        for e in out:
            if out[e][1] >= 3:
                ok &= out[e][0] / out[e][1] >= .6
    else:
        ok = all(v[0] / v[1] >= .6 for v in out.values())
    return out, pooled, ok


def evaluate():
    T, par, pre = cohort()
    X = pd.read_pickle(os.path.join(D, "features.pkl"))
    CU = json.load(open(os.path.join(D, "cuts.json")))
    cuts, cov = CU["cuts"], CU["coverage"]
    X = X.merge(T[["nm", "pair", "te", "TODAY", "TODAY_h", "TODAY_how", "peak_held", "era", "eyr", "yr"]], on=["nm", "pair", "te"], validate="one_to_one")
    X = X.sort_values("ent_t").reset_index(drop=True)
    X["stretch"] = stretches(X)
    X["bull"] = X.btc_reg > 0
    rng = np.random.default_rng(1218)
    say(f"# ENCORE — winners vs losers, theory first, under today's exit — raw output (PREREG: ENCORE_WL_THEORY_2026-12-18_PREREG.md)\n")
    say(f"cohort: parity today vs enc_walk FADE {par:.4f} · one-per-coin before crash guard {pre} · after guard: 2025-26 {int((X.era == '2025-26').sum())} "
        f"(2025 {int((X.eyr == '2025').sum())} · 2026 {int((X.eyr == '2026').sum())}) · 2021-24 {int((X.era == '2021-24').sum())}")
    say("cuts (frozen before outcomes, cuts.json " + CU["written_utc"][:16] + "): " + " · ".join(f"{k} {v:.4g}" for k, v in cuts.items()))

    # ---- anatomy
    say("\n## Anatomy (today's exit) — giants (≥ +30) / other winners (0 … +30) / losers (≤ 0)")
    say("| era | group | N | share | avg net | median hold h | avg REACH while held | REACH ≥ +10 first | stop | trail | fade | time |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for e in ("2025", "2026", "2021-24"):
        x = X[X.eyr == e]
        for nm, m in (("GIANT", x.TODAY >= 30), ("WIN <30", (x.TODAY > 0) & (x.TODAY < 30)), ("LOSER", x.TODAY <= 0)):
            y = x[m]
            hw = y.TODAY_how.value_counts()
            say(f"| {e} | {nm} | {len(y)} | {len(y) / max(len(x), 1):.0%} | {fmt(y.TODAY.mean())} | {y.TODAY_h.median():.1f} | {fmt(y.peak_held.mean(), 1)} | "
                f"{(y.peak_held >= 10).mean():.0%} | {hw.get('stop', 0)} | {hw.get('trail', 0)} | {hw.get('signal', 0)} | {hw.get('end', 0)} |")
    for e in ("2025-26", "2021-24"):
        x = X[X.era == e]
        s = x.TODAY.sort_values(ascending=False)
        say(f"- {e}: N {len(x)} · WR {(x.TODAY > 0).mean():.0%} · avg {x.TODAY.mean():+.2f} · w/o best 3 {s.iloc[3:].mean():+.2f} · giants {int((x.TODAY >= 30).sum())} "
            f"carry Σ {x.TODAY[x.TODAY >= 30].sum():+.0f} of Σ {x.TODAY.sum():+.0f} · losers' median REACH {x.peak_held[x.TODAY <= 0].median():+.1f} % · "
            f"losers hold median {x.TODAY_h[x.TODAY <= 0].median():.1f} h vs giants {x.TODAY_h[x.TODAY >= 30].median():.1f} h")

    # ---- 1D
    names = [v for v, *_ in VARS]
    Gs, Ks = zip(*[side(X, v, how, cuts[v]) for v, _, how, _ in VARS])
    Gs, Ks = np.array(Gs), np.array(Ks)
    yc = np.minimum(X.TODAY.values, 100)
    nulls = {}
    for e in ("2021-24", "2025-26"):
        m = (X.era == e).values
        idx = np.nonzero(m)[0]
        P = day_block_perm((X.ent_t.values[idx] // DAY), len(idx), 4000, rng)
        Yn = yc[idx][P]
        obs = tmat(yc[idx][None, :], Gs[:, idx], Ks[:, idx])[0]
        nl = np.nanmax(tmat(Yn, Gs[:, idx], Ks[:, idx]), 1)
        nulls[e] = (obs, np.array([np.mean(nl >= o) if np.isfinite(o) else np.nan for o in obs]))
    say("\n## 1D — GOOD side vs other (avg net %, raw) · gap = good − other · p = one-sided family max-null (day-block, 13 vars, net clipped +100, 4,000 draws)")
    say("| var | family | good side | coverage 25-26/21-24 | 2025 good N·avg·G% / other | 2026 good / other | 2021-24 good / other | gap 2025 · 2026 · 21-24 | w/o best 3 gap 25-26 · 21-24 | t·p 21-24 (decides) | t·p 25-26 (info) | giants kept 25-26 · 21-24 | PASS |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    res = {}
    for j, (v, fam, how, _) in enumerate(VARS):
        g, k = Gs[j], Ks[j]
        o = read(X, g, k)
        w = (wob3(X, g, k, "2025-26"), wob3(X, g, k, "2021-24"))
        gk, pooled, gok = giants_kept(X, g, k)
        t21, p21 = nulls["2021-24"][0][j], nulls["2021-24"][1][j]
        t25, p25 = nulls["2025-26"][0][j], nulls["2025-26"][1][j]
        d_ok = all(np.isfinite(o[e]["gap"]) and o[e]["gap"] > 0 for e in o)
        ok = d_ok and all(np.isfinite(x) and x > 0 for x in w) and np.isfinite(p21) and p21 <= .10 and gok
        res[v] = dict(ok=ok, d_ok=d_ok, o=o, w=w, p21=p21)
        cell = lambda e: f"{o[e]['na']}·{fmt(o[e]['aa'], 1)}·{o[e]['ga']:.0%} / {o[e]['nb']}·{fmt(o[e]['ab'], 1)}·{o[e]['gb']:.0%}" if o[e]["na"] and o[e]["nb"] else f"{o[e]['na']} / {o[e]['nb']}"
        gtxt = f"{gk['2025-26'][0]}/{gk['2025-26'][1]} · {gk['2021-24'][0]}/{gk['2021-24'][1]}" + (f" (pooled {pooled[0]}/{pooled[1]})" if pooled else "")
        say(f"| {v} | {fam} | {'>' if how == 'hi' else '≤'} {cuts[v]:.3g} | {cov[v]['2025-26']:.0%}/{cov[v]['2021-24']:.0%} | {cell('2025')} | {cell('2026')} | {cell('2021-24')} | "
            f"{fmt(o['2025']['gap'], 1)} · {fmt(o['2026']['gap'], 1)} · {fmt(o['2021-24']['gap'], 1)} | {fmt(w[0], 1)} · {fmt(w[1], 1)} | {fmt(t21)} · {p21:.2f} | {fmt(t25)} · {p25:.2f} | {gtxt} | {'PASS' if ok else 'fail'} |")
    nd = sum(r["d_ok"] for r in res.values())
    say(f"\ndirection right in all three eras: {nd} of 13 ({', '.join(v for v, r in res.items() if r['d_ok']) or 'none'}) · by chance ≈ 13 × 1/8 ≈ 1.6")
    say("signs (2025 / 2026 / 2021-24, + = theory's side earned more): " + " · ".join(
        f"{v} " + "".join("+" if np.isfinite(r['o'][e]['gap']) and r['o'][e]['gap'] > 0 else ("−" if np.isfinite(r['o'][e]['gap']) else "·") for e in ("2025", "2026", "2021-24"))
        for v, r in res.items()))
    passed = [v for v, r in res.items() if r["ok"]]
    say("1D PASS: " + (", ".join(passed) or "none"))
    if len(passed) >= 2:
        say("(2D of 1D passers would be read here — pre-registered.)")

    # ---- REACH (descriptive)
    say("\n## REACH (best gain while held, %) by side — descriptive, 2025-26 · 2021-24")
    say("| var | good 25-26 | other 25-26 | good 21-24 | other 21-24 |")
    say("|---|---|---|---|---|")
    for j, v in enumerate(names):
        g, k = Gs[j], Ks[j]
        q = lambda e, s: X.peak_held.values[(X.era == e).values & k & (g if s else ~g)].mean()
        say(f"| {v} | {fmt(q('2025-26', 1), 1)} | {fmt(q('2025-26', 0), 1)} | {fmt(q('2021-24', 1), 1)} | {fmt(q('2021-24', 0), 1)} |")

    # ---- ADDENDUM 1: BTC_BULL × every variable
    say("\n## ADDENDUM 1 — BTC daily regime (BTC_BULL = 1d EMA50 > EMA200, last closed day) × every variable")
    for e in ("2025-26", "2021-24"):
        x = X[X.era == e]
        say(f"- {e}: bull {int(x.bull.sum())} fills · {x[x.bull].stretch.nunique()} stretches · avg {x.TODAY[x.bull].mean():+.2f} · giants {int((x.TODAY[x.bull] >= 30).sum())} | "
            f"bear {int((~x.bull).sum())} fills · {x[~x.bull].stretch.nunique()} stretches · avg {x.TODAY[~x.bull].mean():+.2f} · giants {int((x.TODAY[~x.bull] >= 30).sum())}")
    v2 = [v for v in names if v != "btc_reg"]
    cand = [(v, rg) for v in v2 for rg in (True, False)]
    G2 = np.array([Gs[names.index(v)] for v, rg in cand])
    K2 = np.array([Ks[names.index(v)] & (X.bull.values == rg) for v, rg in cand])
    n2 = {}
    for e in ("2021-24", "2025-26"):
        idx = np.nonzero((X.era == e).values)[0]
        P = np.array([rng.permutation(len(idx)) for _ in range(2000)])     # shuffled WITHIN era (rows re-dealt)
        obs = tmat(yc[idx][None, :], G2[:, idx], K2[:, idx])[0]
        nl = np.nanmax(tmat(yc[idx][P], G2[:, idx], K2[:, idx]), 1)
        n2[e] = (obs, np.array([np.mean(nl >= o) if np.isfinite(o) else np.nan for o in obs]))
    say("\nQuadrants per era: N · avg net · giants (GOOD side | other side), inside each regime; p = one-sided max-null over all 24 regime × variable candidates (shuffle within era, 2,000)")
    say("| var | regime | 2025 good | 2025 other | 2026 good | 2026 other | 2021-24 good | 2021-24 other | gap 25 · 26 · 21-24 | w/o best 3 25-26 · 21-24 | stretches good/other (25-26; 21-24) | p 21-24 · 25-26 | giants kept | PASS |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    pass2 = []
    for c, (v, rg) in enumerate(cand):
        g, k = G2[c], K2[c]
        o = read(X, g, k)
        w = (wob3(X, g, k, "2025-26"), wob3(X, g, k, "2021-24"))
        gk, pooled, gok = giants_kept(X, g, k, X.bull.values == rg)
        st = {e: (X.stretch[(X.era == e).values & k & g].nunique(), X.stretch[(X.era == e).values & k & ~g].nunique()) for e in ("2025-26", "2021-24")}
        st_ok = all(a >= 2 and b >= 2 for a, b in st.values())
        p21, p25 = n2["2021-24"][1][c], n2["2025-26"][1][c]
        d_ok = all(np.isfinite(o[e]["gap"]) and o[e]["gap"] > 0 for e in o)
        ok = d_ok and all(np.isfinite(x) and x > 0 for x in w) and np.isfinite(p21) and p21 <= .10 and gok and st_ok
        if ok:
            pass2.append(f"{v}|{'bull' if rg else 'bear'}")
        q = lambda e, s: (lambda y: f"{len(y)}·{fmt(y.mean(), 1) if len(y) else '—'}·{int((y >= 30).sum())}")(X.TODAY.values[(X.eyr == e).values & k & (g if s else ~g)])
        say(f"| {v} | {'bull' if rg else 'bear'} | {q('2025', 1)} | {q('2025', 0)} | {q('2026', 1)} | {q('2026', 0)} | {q('2021-24', 1)} | {q('2021-24', 0)} | "
            f"{fmt(o['2025']['gap'], 1)} · {fmt(o['2026']['gap'], 1)} · {fmt(o['2021-24']['gap'], 1)} | {fmt(w[0], 1)} · {fmt(w[1], 1)} | "
            f"{st['2025-26'][0]}/{st['2025-26'][1]}; {st['2021-24'][0]}/{st['2021-24'][1]} | {p21:.2f} · {p25:.2f} | "
            f"{gk['2025-26'][0]}/{gk['2025-26'][1]} · {gk['2021-24'][0]}/{gk['2021-24'][1]}{' (pooled ' + str(pooled[0]) + '/' + str(pooled[1]) + ')' if pooled else ''} | {'PASS' if ok else 'fail'} |")
    say("\n2D PASS: " + (", ".join(pass2) or "none"))
    nd2 = sum(1 for c in range(len(cand)) if all(np.isfinite(read(X, G2[c], K2[c])[e]["gap"]) and read(X, G2[c], K2[c])[e]["gap"] > 0 for e in ("2025", "2026", "2021-24")))
    say(f"2D candidates with the theory's direction in all three eras: {nd2} of 24 (many eras have < 5 per side inside a regime → fail by rule)")
    say(f"\nVERDICT: {'PASS → observe candidate(s): ' + ', '.join(passed + pass2) if passed or pass2 else 'NOTHING passes — no observe line, no change'}")
    X.to_pickle(os.path.join(D, "eval_rows.pkl"))
    with open(os.path.join(D, "eval_raw.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    dict(feat=feat, eval=evaluate)[STEP]()
