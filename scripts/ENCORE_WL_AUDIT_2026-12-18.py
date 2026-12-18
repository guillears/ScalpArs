#!/usr/bin/env python3
"""ENCORE W/L — ADVERSARIAL AUDIT of the 12-18 theory null (pre-registered: reports/ENCORE_WL_AUDIT_2026-12-18_PREREG.md).
A power · B giant-rate / rank statistics · C exhaustive 2D (78 pairs × 4 quadrants) · D new theory variables (coin age, distance to
highs, prior pumps, 30-day range position, hour) · E post-entry early separation + a 4-cell no-progress exit · F era-blocked model.
Reuses the theory study's cohort / features (ENCORE_WL_THEORY_2026-12-18) and the exit-search walk (ENCORE_EXIT_SEARCH_2026-12-18).
Data: data.binance.vision only (futures 1d monthly klines, 5m metrics) — 0 fapi weight. Research only.
Steps: data → dfeat (D features + cuts, no outcomes) → eval.   Usage: venv/bin/python -I -B scripts/ENCORE_WL_AUDIT_2026-12-18.py data|dfeat|eval"""
import importlib
import io
import json
import math
import os
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(R, "reports", "ENCORE_WL_AUDIT_2026-12-18_data")
STEP = sys.argv[1] if len(sys.argv) > 1 else "eval"
sys.path[:0] = [os.path.join(R, "scripts"), R]
sys.argv = [sys.argv[0]]
TH = importlib.import_module("ENCORE_WL_THEORY_2026-12-18")     # cohort(), features, nulls (its own caches, read-only)
SE, C, BLD = TH.SE, TH.C, TH.BLD
MIN, HR, DAY = 60_000, 3_600_000, 86_400_000
FEE = SE.FEE
OUT = os.path.join(R, "reports", "ENCORE_WL_AUDIT_2026-12-18.md")
TD = os.path.join(R, "reports", "ENCORE_WL_THEORY_2026-12-18_data")
DK, MYMD = os.path.join(D, "d1"), os.path.join(D, "metr")
for x in (D, DK, MYMD):
    os.makedirs(x, exist_ok=True)
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix=data/futures/um/monthly/klines/{s}/1d/"
NAMES = [v for v, *_ in TH.VARS]
DVARS = [("age_d", "lo", 90.0), ("d_ath", "hi_eq", -10.0), ("d_90", "hi_eq", -10.0), ("pumps30", "lo", 0.0), ("rpos30", "hi_eq", 0.80)]
ECELLS = {"T1_0": (60, 0.0), "T2_0": (120, 0.0), "T2_m3": (120, -3.0), "T4_0": (240, 0.0)}
CHK = (30, 60, 120, 240)
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def fmt(x, p=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{p}f}"


# ================= data (data.binance.vision only) =================
def s3_months(s):
    raw = C._get(S3.format(s=s))
    return sorted(set(re.findall(r"-1d-(\d{4}-\d{2})\.zip</Key>", raw.decode()))) if raw else []


def d1_month(s, m):
    f = os.path.join(DK, s, m + ".npy")
    if os.path.exists(f):
        return
    os.makedirs(os.path.dirname(f), exist_ok=True)
    z = C._get(f"{C.VIS}/monthly/klines/{s}/1d/{s}-1d-{m}.zip")
    a = np.zeros((0, 5))
    if z:
        zz = zipfile.ZipFile(io.BytesIO(z))
        rows = C._csv_rows(zz.read(zz.namelist()[0]))
        a = np.array([[float(r[k]) for k in range(5)] for r in rows]).reshape(-1, 5)
        if len(a) and a[0, 0] > 1e14:
            a[:, 0] //= 1000
    np.save(f, a)


def daily(s):
    p = os.path.join(DK, s)
    A = [np.load(os.path.join(p, f)) for f in sorted(os.listdir(p))] if os.path.isdir(p) else []
    A = [a for a in A if len(a)]
    if not A:
        return np.zeros((0, 5))
    a = np.concatenate(A)
    a = a[np.argsort(a[:, 0], kind="stable")]
    return a[np.r_[True, np.diff(a[:, 0]) > 0]]


def met_day(p, ds):
    for base in (MYMD, TH.MYMD, TH.SQ_MD):
        if os.path.exists(os.path.join(base, p, ds + ".npz")):
            return
    f = os.path.join(MYMD, p, ds + ".npz")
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
        for base in (MYMD, TH.MYMD, TH.SQ_MD):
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
    k = np.isfinite(o[s]) & (o[s] > 0)
    return t[s][k], o[s][k]


def data():
    X = pd.read_pickle(os.path.join(TD, "features.pkl"))           # features only (no outcomes)
    last = X.groupby("pair").ent_t.max()
    with ThreadPoolExecutor(8) as ex:
        mon = dict(zip(last.index, ex.map(s3_months, last.index)))
    jobs = [(s, m) for s, ms in mon.items() for m in ms if m <= pd.Timestamp(last[s], unit="ms").strftime("%Y-%m")]
    print("pairs", len(mon), "no listing", [s for s, m in mon.items() if not m], "monthly 1d files", len(jobs), flush=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: d1_month(*j), jobs))
    md = sorted({(r.pair, ds) for r in X.itertuples() for ds in C.days_of(r.ent_t, r.ent_t + 4 * HR + 10 * MIN)})
    print("post-entry metrics days", len(md), flush=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: met_day(*j), md))
    print("data done", flush=True)


# ================= D features (no outcomes) =================
def dfeat_row(p, ent):
    K = daily(p)
    d0 = ent // DAY * DAY
    k = K[K[:, 0] < d0]
    if not len(k):
        return dict(age_d=np.nan, d_ath=np.nan, d_90=np.nan, pumps30=np.nan, rpos30=np.nan, listed=np.nan, relist=False, hour=int(ent % DAY // HR))
    gaps = np.nonzero(np.diff(k[:, 0]) > 60 * DAY)[0]
    start = k[gaps[-1] + 1, 0] if len(gaps) else k[0, 0]
    k = k[k[:, 0] >= start]
    a = C.k1m(p, d0 - DAY, ent)
    m = (a["t"] >= d0) & (a["t"] < ent)
    cl = a["c"][a["t"] < ent][-1]
    ih, il = (a["h"][m].max(), a["l"][m].min()) if m.any() else (-np.inf, np.inf)
    ath = max(k[:, 2].max(), ih)
    k90 = k[k[:, 0] >= d0 - 90 * DAY]
    h90 = max(k90[:, 2].max() if len(k90) else -np.inf, ih)
    kp = k[(k[:, 0] >= d0 - 33 * DAY) & (k[:, 0] < d0 - 3 * DAY)]
    k30 = k[k[:, 0] >= d0 - 30 * DAY]
    hi30, lo30 = max(k30[:, 2].max() if len(k30) else -np.inf, ih), min(k30[:, 3].min() if len(k30) else np.inf, il)
    return dict(age_d=(ent - start) / DAY, d_ath=(cl / ath - 1) * 100, d_90=(cl / h90 - 1) * 100,
                pumps30=float((kp[:, 2] >= 1.3 * kp[:, 1]).sum()), rpos30=(cl - lo30) / (hi30 - lo30) if hi30 > lo30 else np.nan,
                listed=int(start), relist=bool(len(gaps)), hour=int(ent % DAY // HR))


def dside(x, how, cut):
    k = np.isfinite(x)
    g = (x <= cut) if how == "lo" else (x >= cut)
    return g & k, k


def dfeat():
    X = pd.read_pickle(os.path.join(TD, "features.pkl"))
    rows = [dict(nm=r.nm, pair=r.pair, te=r.te, ent_t=r.ent_t, **dfeat_row(r.pair, int(r.ent_t))) for r in X.itertuples()]
    Y = pd.DataFrame(rows)
    Y.to_pickle(os.path.join(D, "dfeat.pkl"))
    dv = Y[Y.nm == "DEV"]
    cuts, note = {}, {}
    for v, how, cut in DVARS:
        g, k = dside(dv[v].values.astype(float), how, cut)
        if min(g.sum(), (k & ~g).sum()) < 10:
            cuts[v], note[v] = float(dv[v].median()), f"fallback median (round cut {cut} left {int(g.sum())} / {int((k & ~g).sum())})"
        else:
            cuts[v], note[v] = cut, f"round cut ({int(g.sum())} good / {int((k & ~g).sum())} other in 2025-26)"
    cov = {v: {e: float(Y[Y.nm == n][v].notna().mean()) for e, n in (("2025-26", "DEV"), ("2021-24", "OOS"))} for v, *_ in DVARS}
    json.dump(dict(cuts=cuts, note=note, coverage=cov, written_utc=pd.Timestamp.utcnow().isoformat()), open(os.path.join(D, "dcuts.json"), "w"), indent=1)
    print(json.dumps(dict(cuts=cuts, note=note, coverage=cov), indent=1))
    print("relisted (gap > 60 d):", int(Y.relist.sum()), "· age median DEV / OOS", dv.age_d.median(), Y[Y.nm == "OOS"].age_d.median())


# ================= statistics helpers =================
def zprop(Y, Gs, Ks):
    out = []
    for g, k in zip(Gs, Ks):
        a, b = g & k, ~g & k
        na, nb = a.sum(), b.sum()
        if na < 2 or nb < 2:
            out.append(np.full(Y.shape[0], np.nan))
            continue
        sa, sb = Y[:, a].sum(1), Y[:, b].sum(1)
        p = (sa + sb) / (na + nb)
        se = np.sqrt(p * (1 - p) * (1 / na + 1 / nb))
        out.append(np.where(se > 0, (sa / na - sb / nb) / np.where(se > 0, se, 1), 0.0))
    return np.array(out).T


def mwz(Y, Gs, Ks):
    out = []
    for g, k in zip(Gs, Ks):
        a, b = g & k, ~g & k
        na, nb = a.sum(), b.sum()
        if na < 2 or nb < 2:
            out.append(np.full(Y.shape[0], np.nan))
            continue
        sub = Y[:, k]
        rk = pd.DataFrame(sub).rank(axis=1, method="average").values
        ga = g[k]
        m = na + nb
        out.append((rk[:, ga].sum(1) - na * (m + 1) / 2) / np.sqrt(na * nb * (m + 1) / 12))
    return np.array(out).T


def fam(X, Gs, Ks, y, fn, era, draws, rng):
    idx = np.nonzero((X.era == era).values)[0]
    P = TH.day_block_perm(X.ent_t.values[idx] // DAY, len(idx), draws, rng)
    obs = fn(y[idx][None, :], Gs[:, idx], Ks[:, idx])[0]
    nl = np.nanmax(fn(y[idx][P], Gs[:, idx], Ks[:, idx]), 1)
    return obs, np.array([np.mean(nl >= o) if np.isfinite(o) else np.nan for o in obs]), nl


def fisher_1s(a, na, b, nb):
    """one-sided Fisher (good side has MORE giants): P(X ≥ a), X ~ hypergeom(total na+nb, successes a+b, draws na)"""
    N, K = na + nb, a + b
    den = math.comb(N, na)
    return sum(math.comb(K, x) * math.comb(N - K, na - x) for x in range(a, min(K, na) + 1)) / den


def per_era(X, g, k, ycol="TODAY"):
    o = {}
    for e in ("2025", "2026", "2021-24"):
        m = (X.eyr == e).values & k
        a, b = X[ycol].values[m & g], X[ycol].values[m & ~g]
        o[e] = dict(na=len(a), nb=len(b), ga=int((a >= 30).sum()), gb=int((b >= 30).sum()),
                    ra=(a >= 30).mean() if len(a) else np.nan, rb=(b >= 30).mean() if len(b) else np.nan,
                    aa=a.mean() if len(a) else np.nan, ab=b.mean() if len(b) else np.nan,
                    mra=np.nan, ok5=len(a) >= 5 and len(b) >= 5)
        if len(a) and len(b):
            rk = pd.Series(np.minimum(np.r_[a, b], 100)).rank().values
            o[e]["mrgap"] = rk[:len(a)].mean() - rk[len(a):].mean()
        else:
            o[e]["mrgap"] = np.nan
        o[e]["fisher"] = fisher_1s(o[e]["ga"], len(a), o[e]["gb"], len(b)) if len(a) and len(b) else np.nan
    return o


def auc(s, y):
    y = y.astype(bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    r = pd.Series(s).rank().values
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def logit_fit(Xm, y, lam=1.0):
    Z = np.c_[np.ones(len(Xm)), Xm]
    w = np.zeros(Z.shape[1])
    I = np.eye(Z.shape[1])
    I[0, 0] = 0
    for _ in range(50):
        p = 1 / (1 + np.exp(-Z @ w))
        H = Z.T @ (Z * (p * (1 - p))[:, None]) + lam * I
        gr = Z.T @ (p - y) + lam * I @ w
        st = np.linalg.solve(H, gr)
        w -= st
        if np.abs(st).max() < 1e-8:
            break
    return w


def logit_score(w, Xm):
    return np.c_[np.ones(len(Xm)), Xm] @ w


def tree2(Xm, y, minleaf=8):
    """depth-2 Gini tree → returns a scoring function (leaf giant rate)."""
    def best_split(ix):
        bst = (None, None, np.inf)
        for j in range(Xm.shape[1]):
            xs = np.unique(Xm[ix, j])
            for c in (xs[:-1] + xs[1:]) / 2:
                l, r = ix[Xm[ix, j] <= c], ix[Xm[ix, j] > c]
                if len(l) < minleaf or len(r) < minleaf:
                    continue
                gi = sum(len(s) * (1 - y[s].mean() ** 2 - (1 - y[s].mean()) ** 2) for s in (l, r))
                if gi < bst[2]:
                    bst = (j, c, gi)
        return bst
    ix = np.arange(len(y))
    j, c, _ = best_split(ix)
    if j is None:
        return lambda Z: np.full(len(Z), y.mean()), "no split"
    l, r = ix[Xm[:, j] <= c], ix[Xm[:, j] > c]
    sub = []
    for s in (l, r):
        j2, c2, _ = best_split(s)
        if j2 is None:
            sub.append((None, None, y[s].mean(), y[s].mean()))
        else:
            sub.append((j2, c2, y[s[Xm[s, j2] <= c2]].mean(), y[s[Xm[s, j2] > c2]].mean()))

    def f(Z):
        out = np.empty(len(Z))
        for i, z in enumerate(Z):
            jj, cc, a, b = sub[0] if z[j] <= c else sub[1]
            out[i] = a if jj is None or z[jj] <= cc else b
        return out
    return f, (j, c, sub)


# ================= E: walk with the no-progress cells =================
def walk2(G, q, ft, fr, nmax=7200):
    """= ENCORE_EXIT_SEARCH walk() TODAY logic (copied) + the 4 frozen time-stop cells + checkpoint marks."""
    t, o, h, l, c, v, tb = (G[k] for k in ("t", "o", "h", "l", "c", "qv", "tb"))
    n = min(len(t), q + nmax)
    E = o[q] * 1.001
    hs = E * (100 - 10 + FEE) / (100 - FEE)
    atr = SE.S130.atr1h(dict(t=t, h=h, l=l, c=c))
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
    base = np.fmax(pk - 5 * A, hs)
    out = {"TODAY": ex(base, fade)}
    marks = {}
    for tm in CHK:
        x = tm - 1
        marks[tm] = book(x, c[q + x]) if x < N else np.nan
    for cell, (tm, thr) in ECELLS.items():
        x = tm - 1
        sig = fade
        if x < N - 1 and marks.get(tm, book(x, c[q + x])) <= thr:
            sig = x if fade is None else min(fade, x)
        out[cell] = ex(base, sig)
    return out, marks


def e_rows():
    """the theory cohort BEFORE one-per-coin (R ≥ 1, CHURN skip, crash rows removed), each walked with the cells."""
    f = os.path.join(D, "ewalk.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    F = SE.build()
    ew = pd.read_pickle(os.path.join(TH.W, "enc_walk.pkl"))[["nm", "pair", "te", "crash"]]
    F = F.merge(ew, on=["nm", "pair", "te"], how="left", validate="one_to_one")
    F["zone"] = (F.taker24h <= .503) & (F.vol24_7d > 1.613)
    F = F[(F.R >= 1) & ~F.zone & ~F.crash.astype(bool)].reset_index(drop=True)
    rows = []
    for r in F.to_dict("records"):
        p, te = r["pair"], int(r["te"])
        a = C.k1m(p, te - 2 * DAY, te + 10 * DAY)
        a = C.grid(a, max(te - 2 * DAY, int(a["t"][0])), min(te + 10 * DAY, int(a["t"][-1]) + MIN))
        G = dict(t=a["t"], o=a["o"], h=a["h"], l=a["l"], c=a["c"], qv=a["qv"], tb=a["tbq"])
        q = int(np.searchsorted(G["t"], r["ent_t"]))
        ft, fr = C.funding(p)
        x, mk = walk2(G, q, ft, fr)
        d = dict(nm=r["nm"], pair=p, te=te, ent_t=int(r["ent_t"]), ref_TODAY=r["TODAY"])
        for k_, (nt, b, how) in x.items():
            d[k_], d[k_ + "_h"], d[k_ + "_how"] = nt, b / 60, how
        for tm, v in mk.items():
            d[f"m{tm}"] = v
        M = met(p, int(r["ent_t"]) - 30 * MIN, int(r["ent_t"]) + 4 * HR + 10 * MIN)
        if M is not None:
            mt, mo = M
            def oi_at(tt):
                j = np.searchsorted(mt, tt, "right") - 1
                return mo[j] if j >= 0 and tt - mt[j] < 30 * MIN else np.nan
            o0 = oi_at(int(r["ent_t"]))
            for tm in CHK:
                d[f"oi{tm}"] = (oi_at(int(r["ent_t"]) + tm * MIN) / o0 - 1) * 100
        rows.append(d)
    Z = pd.DataFrame(rows)
    Z.to_pickle(f)
    return Z


# ================= evaluation =================
def evaluate():
    rng = np.random.default_rng(20261218)
    X = pd.read_pickle(os.path.join(TD, "eval_rows.pkl")).sort_values("ent_t").reset_index(drop=True)
    cuts = json.load(open(os.path.join(TD, "cuts.json")))["cuts"]
    DC = json.load(open(os.path.join(D, "dcuts.json")))
    Y = pd.read_pickle(os.path.join(D, "dfeat.pkl"))
    X = X.merge(Y.drop(columns=["ent_t", "nm"]), on=["pair", "te"], how="left", validate="one_to_one")
    X["giant"] = (X.TODAY >= 30).astype(float)
    yc = np.minimum(X.TODAY.values, 100)
    yg = X.giant.values
    Gs, Ks = map(np.array, zip(*[TH.side(X, v, how, cuts[v]) for v, _, how, _ in TH.VARS]))
    say("# ENCORE W/L AUDIT — raw output (PREREG: reports/ENCORE_WL_AUDIT_2026-12-18_PREREG.md)\n")
    say(f"cohort (theory study eval_rows): " + " · ".join(f"{e} {int((X.eyr == e).sum())} fills · {int(X[X.eyr == e].giant.sum())} giants · {X[X.eyr == e].pair.nunique()} coins" for e in ("2025", "2026", "2021-24")))
    top = X[X.era == "2021-24"].groupby("pair").TODAY.agg(["size", "sum"]).sort_values("size", ascending=False).head(3)
    say("2021-24 concentration: " + " · ".join(f"{p} {int(r['size'])} fills Σ {r['sum']:+.0f}" for p, r in top.iterrows()) +
        f" · giants by coin {X[(X.era == '2021-24') & (X.giant > 0)].pair.value_counts().to_dict()}")

    # ---------------- A. POWER ----------------
    say("\n## A. POWER — what could the first test see?")
    say("Giant-rate ratio r = good-side giant rate ÷ other side's, halves split, era giant total kept; one-sided Fisher; 4,000 sims")
    say("| era | N | giants | base rate | r=1.5 α.05 / fam | r=2 | r=3 | r=4 | r=6 |")
    say("|---|---|---|---|---|---|---|---|---|")
    pw = {}
    for e in ("2025", "2026", "2021-24", "2025-26"):
        m = (X.eyr == e).values if e != "2025-26" else (X.era == e).values
        n, g = int(m.sum()), int(yg[m].sum())
        n1, n2 = n // 2, n - n // 2
        cells = []
        for r in (1.5, 2, 3, 4, 6):
            p0 = g / (n1 * r + n2)
            p1 = min(r * p0, 1)
            a = rng.binomial(n1, p1, 4000)
            b = rng.binomial(n2, p0, 4000)
            ps = np.array([fisher_1s(int(x), n1, int(y), n2) for x, y in zip(a, b)])
            pw[(e, r)] = ((ps <= .05).mean(), (ps <= .10 / 13).mean())
            cells.append(f"{pw[(e, r)][0]:.0%} / {pw[(e, r)][1]:.0%}")
        say(f"| {e} | {n} | {g} | {g / n:.0%} | " + " | ".join(cells) + " |")
    # original statistic: Welch t (clipped) vs the ORIGINAL 2021-24 family max-null 90th pct
    _, _, nl0 = fam(X, Gs, Ks, yc, TH.tmat, "2021-24", 4000, rng)
    c90 = np.quantile(nl0, .90)
    bal = np.array([min((Gs[j] & Ks[j] & (X.era == "2021-24").values).sum(), (~Gs[j] & Ks[j] & (X.era == "2021-24").values).sum()) >= 10 for j in range(13)])
    _, _, nl1 = fam(X, Gs[bal], Ks[bal], yc, TH.tmat, "2021-24", 4000, rng)
    say(f"\nOriginal decisive leg: Welch t on net clipped +100 must reach the 2021-24 13-variable day-block max-null 90th pct = t ≥ {c90:.2f}"
        f" (single-test one-sided 90 % ≈ 1.30; the same null over only the {int(bal.sum())} variables with ≥ 10 fills per side in 2021-24: {np.quantile(nl1, .90):.2f}"
        f" — the unbalanced splits ({', '.join(n for n, b in zip(NAMES, bal) if not b)}) give heavy-tailed t in small groups and inflate the family bar)")
    say("Simulated: good side giant rate = r × other (era total kept), giant nets drawn from the era's giants, others from its non-giants; power of each leg (4,000 sims)")
    say("| r | P(gap>0) 2025 | P(gap>0) 2026 | P(gap>0 ∧ t ≥ crit) 2021-24 | all three (direction + decisive leg; upper bound, ignores w/o-best-3 and giants-kept legs) |")
    say("|---|---|---|---|---|")
    pools = {e: (yc[(X.eyr == e).values & (yg > 0)], yc[(X.eyr == e).values & (yg == 0)]) for e in ("2025", "2026", "2021-24")}

    def sim_t(e, r, k=4000):
        m = (X.eyr == e).values
        n, g = int(m.sum()), int(yg[m].sum())
        n1, n2 = n // 2, n - n // 2
        p0 = g / (n1 * r + n2)
        p1 = min(r * p0, 1)
        gp, op_ = pools[e]
        ga, gb = rng.binomial(n1, p1, k), rng.binomial(n2, p0, k)
        out_gap, out_t = np.empty(k), np.empty(k)
        for i in range(k):
            a = np.r_[rng.choice(gp, ga[i]), rng.choice(op_, n1 - ga[i])]
            b = np.r_[rng.choice(gp, gb[i]), rng.choice(op_, n2 - gb[i])]
            out_gap[i] = a.mean() - b.mean()
            out_t[i] = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / n1 + b.var(ddof=1) / n2 + 1e-12)
        return out_gap, out_t
    for r in (1, 1.5, 2, 3, 4, 6):
        g25, _ = sim_t("2025", r)
        g26, _ = sim_t("2026", r)
        g21, t21 = sim_t("2021-24", r)
        p25, p26, p21 = (g25 > 0).mean(), (g26 > 0).mean(), ((g21 > 0) & (t21 >= c90)).mean()
        pw[("orig", r)] = p25 * p26 * p21
        say(f"| {r} | {p25:.0%} | {p26:.0%} | {p21:.0%} | {p25 * p26 * p21:.0%} |")
    say("\nMinimum detectable avg-net gap (clipped +100) at 80 % power, halves split, normal approx")
    say("| era | N | sd | MDE α 0.05 one-sided | MDE α 0.0077 (13-var family) | observed sd of giants' share |")
    say("|---|---|---|---|---|---|")
    for e in ("2025", "2026", "2021-24"):
        y = yc[(X.eyr == e).values]
        n = len(y)
        se = y.std(ddof=1) * np.sqrt(1 / (n // 2) + 1 / (n - n // 2))
        say(f"| {e} | {n} | {y.std(ddof=1):.1f} | {(1.645 + .842) * se:.1f} pts | {(2.42 + .842) * se:.1f} pts | giants {int(yg[(X.eyr == e).values].sum())} |")

    # ---------------- B. RIGHT STATISTIC ----------------
    def pool_txt(g, k):
        a, b = yg[g & k], yg[~g & k]
        return f"{int(a.sum())}/{len(a)} ({a.mean():.0%}) vs {int(b.sum())}/{len(b)} ({b.mean():.0%}) · {fisher_1s(int(a.sum()), len(a), int(b.sum()), len(b)):.3f}"
    say("\n## B. RIGHT STATISTIC — the same 13 (frozen cuts / directions) on GIANT RATE and RANK")
    res = {}
    for nm_, fn, yv in (("giant", zprop, yg), ("rank", mwz, yc)):
        f21 = fam(X, Gs, Ks, yv, fn, "2021-24", 4000, rng)
        f25 = fam(X, Gs, Ks, yv, fn, "2025-26", 4000, rng)
        res[nm_] = (f21, f25)
    say("| var | good | 2025 good G/N vs other G/N | 2026 | 2021-24 | Fisher 1-s p 25 · 26 · 21-24 | giant z·famp 21-24 (decides) · 25-26 | rank: mean-rank gap 25 · 26 · 21-24 | MW z·famp 21-24 · 25-26 | giants kept 25-26 · 21-24 | pooled 151 G rate good vs other · Fisher 1-s p (info; ×13 for the family) | giant PASS | rank PASS |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    passB = []
    for j, (v, _, how, _) in enumerate(TH.VARS):
        g, k = Gs[j], Ks[j]
        o = per_era(X, g, k)
        gk, pooled, gok = TH.giants_kept(X, g, k)
        dg = all(o[e]["ok5"] and o[e]["ra"] > o[e]["rb"] for e in o)
        dr = all(o[e]["ok5"] and o[e]["mrgap"] > 0 for e in o)
        (zo, zp, _), (zo5, zp5, _) = res["giant"]
        (mo, mp, _), (mo5, mp5, _) = res["rank"]
        okg = dg and zp[j] <= .10 and gok
        okr = dr and mp[j] <= .10 and gok
        if okg:
            passB.append(f"{v} (giant)")
        if okr:
            passB.append(f"{v} (rank)")
        c = lambda e: f"{o[e]['ga']}/{o[e]['na']} vs {o[e]['gb']}/{o[e]['nb']}"
        say(f"| {v} | {'>' if how == 'hi' else '≤'} {cuts[v]:.3g} | {c('2025')} | {c('2026')} | {c('2021-24')} | "
            f"{o['2025']['fisher']:.2f} · {o['2026']['fisher']:.2f} · {o['2021-24']['fisher']:.2f} | {fmt(zo[j])}·{zp[j]:.2f} · {fmt(zo5[j])}·{zp5[j]:.2f} | "
            f"{fmt(o['2025']['mrgap'], 1)} · {fmt(o['2026']['mrgap'], 1)} · {fmt(o['2021-24']['mrgap'], 1)} | {fmt(mo[j])}·{mp[j]:.2f} · {fmt(mo5[j])}·{mp5[j]:.2f} | "
            f"{gk['2025-26'][0]}/{gk['2025-26'][1]} · {gk['2021-24'][0]}/{gk['2021-24'][1]} | {pool_txt(g, k)} | {'PASS' if okg else 'fail'} | {'PASS' if okr else 'fail'} |")
    ndg = sum(all(per_era(X, Gs[j], Ks[j])[e]["ok5"] and per_era(X, Gs[j], Ks[j])[e]["ra"] > per_era(X, Gs[j], Ks[j])[e]["rb"] for e in ("2025", "2026", "2021-24")) for j in range(13))
    say(f"\ngiant-rate direction right in all three eras: {ndg} of 13 · B PASS: {', '.join(passB) or 'none'}")
    say(f"crit (90th pct of the family max-null, 2021-24): giant z {np.quantile(res['giant'][0][2], .9):.2f} · rank z {np.quantile(res['rank'][0][2], .9):.2f}")

    # ---------------- C. EXHAUSTIVE 2D ----------------
    say("\n## C. EXHAUSTIVE 2D — 78 pairs × 4 quadrants (frozen cuts), cell vs rest; find on 2025-26 (1,000 within-year shuffles), confirm once on 2021-24")
    cells, cm = [], []
    for a in range(13):
        for b in range(a + 1, 13):
            for sa in (True, False):
                for sb in (True, False):
                    m = (Gs[a] if sa else ~Gs[a]) & (Gs[b] if sb else ~Gs[b]) & Ks[a] & Ks[b]
                    cells.append((NAMES[a] + ("+" if sa else "−"), NAMES[b] + ("+" if sb else "−")))
                    cm.append(m)
    cm = np.array(cm)
    allk = np.ones(len(X), bool)
    dev = np.nonzero((X.era == "2025-26").values)[0]
    oos = np.nonzero((X.era == "2021-24").values)[0]
    scored = cm[:, dev].sum(1) >= 8
    say(f"cells {len(cells)} · scored on 2025-26 (≥ 8 fills) {int(scored.sum())}")

    def cstat(Yd, M, kind):
        """cell vs rest; Yd draws × n; M cells × n bool → draws × cells (giant z or Welch t)"""
        Mf = M.astype(float)
        na, nb = Mf.sum(1), (1 - Mf).sum(1)
        sa, sb = Yd @ Mf.T, Yd @ (1 - Mf).T
        if kind == "giant":
            p = (sa + sb) / (na + nb)
            se = np.sqrt(p * (1 - p) * (1 / na + 1 / nb))
            return np.where(se > 0, (sa / na - sb / nb) / np.where(se > 0, se, 1), 0.0)
        qa, qb = (Yd ** 2) @ Mf.T, (Yd ** 2) @ (1 - Mf).T
        va, vb = (qa - sa ** 2 / na) / (na - 1), (qb - sb ** 2 / nb) / (nb - 1)
        return (sa / na - sb / nb) / np.sqrt(va / na + vb / nb + 1e-12)
    yr = X.eyr.values[dev]
    Pd = np.empty((1000, len(dev)), int)
    for i in range(1000):
        ix = np.arange(len(dev))
        for e in ("2025", "2026"):
            w = np.nonzero(yr == e)[0]
            ix[w] = w[rng.permutation(len(w))]
        Pd[i] = ix
    passC = []
    for kind, yv in (("giant", yg), ("avg", yc)):
        M = cm[scored][:, dev]
        obs = cstat(yv[dev][None, :], M, kind)[0]
        nl = np.nanmax(np.abs(cstat(yv[dev][Pd], M, kind)), 1)
        fp = np.array([np.mean(nl >= abs(o)) for o in obs])
        order = np.argsort(-np.abs(obs))[:10]
        sid = np.nonzero(scored)[0][order]
        sgn = np.sign(obs[order])
        Mo = cm[sid][:, oos]
        Po = np.array([rng.permutation(len(oos)) for _ in range(4000)])
        oo = cstat(yv[oos][None, :], Mo, kind)[0] * sgn
        on = cstat(yv[oos][Po], Mo, kind) * sgn
        pc = np.array([np.mean(on[:, i] >= oo[i]) if np.isfinite(oo[i]) else np.nan for i in range(10)])
        pf = np.array([np.mean(np.nanmax(on, 1) >= oo[i]) if np.isfinite(oo[i]) else np.nan for i in range(10)])
        say(f"\n### {kind} statistic — top 10 cells on 2025-26 (family crit 90 % |stat| ≥ {np.quantile(nl, .9):.2f})")
        say("| # | cell | rule | 2025-26 stat · fam p | 2025 cell vs rest (N·avg·G) | 2026 | 2021-24 cell vs rest | 21-24 signed stat · p cell · p top-10 fam | same sign 3 eras (≥5) | giants rule | PASS |")
        say("|---|---|---|---|---|---|---|---|---|---|---|")
        for i, (cid, s) in enumerate(zip(sid, sgn)):
            m = cm[cid]
            o = per_era(X, m, allk)
            sign_ok = all(o[e]["ok5"] and ((o[e]["ra"] - o[e]["rb"]) if kind == "giant" else (o[e]["aa"] - o[e]["ab"])) * s > 0 for e in o)
            gk, pooled, gok = TH.giants_kept(X, m if s > 0 else ~m, allk)
            ok = fp[order[i]] <= .10 and sign_ok and np.isfinite(pf[i]) and pf[i] <= .10 and gok
            if ok:
                passC.append(f"{cells[cid]} ({kind}, {'keep' if s > 0 else 'skip'})")
            q = lambda e: f"{o[e]['na']}·{fmt(o[e]['aa'], 1)}·{o[e]['ga']} / {o[e]['nb']}·{fmt(o[e]['ab'], 1)}·{o[e]['gb']}"
            say(f"| {i + 1} | {cells[cid][0]} & {cells[cid][1]} | {'keep cell' if s > 0 else 'skip cell'} | {obs[order[i]]:+.2f} · {fp[order[i]]:.2f} | {q('2025')} | {q('2026')} | {q('2021-24')} | "
                f"{oo[i]:+.2f} · {pc[i]:.2f} · {pf[i]:.2f} | {'yes' if sign_ok else 'no'} | {gk['2025-26'][0]}/{gk['2025-26'][1]} · {gk['2021-24'][0]}/{gk['2021-24'][1]} kept | {'PASS' if ok else 'fail'} |")
        say(f"2025-26 cells with family p ≤ 0.10: {int((fp <= .10).sum())} · top-10 cells with the same sign on 2021-24: {int((oo > 0).sum())} of 10 (chance ≈ 5)")
    say("\nC PASS: " + (", ".join(passC) or "none"))

    # ---------------- D. NEW THEORY VARIABLES ----------------
    say("\n## D. NEW THEORY VARIABLES (no overhead supply / first discovery) — cuts frozen in dcuts.json before outcomes " + DC["written_utc"][:16])
    say("cuts: " + " · ".join(f"{v} {DC['cuts'][v]:.4g} ({DC['note'][v]})" for v, *_ in DVARS))
    say("coverage: " + " · ".join(f"{v} {DC['coverage'][v]['2025-26']:.0%}/{DC['coverage'][v]['2021-24']:.0%}" for v, *_ in DVARS) +
        f" · relisted symbols (gap > 60 d): {int(X.relist.fillna(False).sum())}")
    say("medians 2025-26 / 2021-24: " + " · ".join(f"{v} {X[X.era == '2025-26'][v].median():.3g} / {X[X.era == '2021-24'][v].median():.3g}" for v, *_ in DVARS))
    DG, DKs = map(np.array, zip(*[dside(X[v].values.astype(float), how, DC["cuts"][v]) for v, how, _ in DVARS]))
    ft21 = fam(X, DG, DKs, yc, TH.tmat, "2021-24", 4000, rng)
    ft25 = fam(X, DG, DKs, yc, TH.tmat, "2025-26", 4000, rng)
    fg21 = fam(X, DG, DKs, yg, zprop, "2021-24", 4000, rng)
    fg25 = fam(X, DG, DKs, yg, zprop, "2025-26", 4000, rng)
    say("| var | good side | 2025 good N·avg·G / other | 2026 | 2021-24 | avg gap 25 · 26 · 21-24 | w/o best 3 25-26 · 21-24 | t·famp 21-24 · 25-26 | giant z·famp 21-24 · 25-26 | giants kept | avg PASS | giant PASS |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|")
    passD = []
    for j, (v, how, _) in enumerate(DVARS):
        g, k = DG[j], DKs[j]
        o = per_era(X, g, k)
        w = (TH.wob3(X, g, k, "2025-26"), TH.wob3(X, g, k, "2021-24"))
        gk, pooled, gok = TH.giants_kept(X, g, k)
        da = all(o[e]["ok5"] and o[e]["aa"] > o[e]["ab"] for e in o)
        dg = all(o[e]["ok5"] and o[e]["ra"] > o[e]["rb"] for e in o)
        oka = da and all(np.isfinite(x) and x > 0 for x in w) and ft21[1][j] <= .10 and gok
        okg = dg and fg21[1][j] <= .10 and gok
        passD += [f"{v} (avg)"] * oka + [f"{v} (giant)"] * okg
        q = lambda e: f"{o[e]['na']}·{fmt(o[e]['aa'], 1)}·{o[e]['ga']} / {o[e]['nb']}·{fmt(o[e]['ab'], 1)}·{o[e]['gb']}"
        gap = lambda e: o[e]["aa"] - o[e]["ab"] if o[e]["ok5"] else np.nan
        say(f"| {v} | {'≤' if how == 'lo' else '≥'} {DC['cuts'][v]:.3g} | {q('2025')} | {q('2026')} | {q('2021-24')} | {fmt(gap('2025'), 1)} · {fmt(gap('2026'), 1)} · {fmt(gap('2021-24'), 1)} | "
            f"{fmt(w[0], 1)} · {fmt(w[1], 1)} | {fmt(ft21[0][j])}·{ft21[1][j]:.2f} · {fmt(ft25[0][j])}·{ft25[1][j]:.2f} | {fmt(fg21[0][j])}·{fg21[1][j]:.2f} · {fmt(fg25[0][j])}·{fg25[1][j]:.2f} | "
            f"{gk['2025-26'][0]}/{gk['2025-26'][1]} · {gk['2021-24'][0]}/{gk['2021-24'][1]} | {'PASS' if oka else 'fail'} | {'PASS' if okg else 'fail'} |")
    say("\nD PASS: " + (", ".join(passD) or "none"))
    say("\nSpot × coin age (age ≤ cut = young) — N · avg net · giants (information; spot already seen)")
    say("| era | spot & young | spot & old | no-spot & young | no-spot & old |")
    say("|---|---|---|---|---|")
    for e in ("2025", "2026", "2021-24"):
        x = X[X.eyr == e]
        sp, yg_ = x.spot_share24 > 0, x.age_d <= DC["cuts"]["age_d"]
        q = lambda m: f"{int(m.sum())} · {fmt(x.TODAY[m].mean(), 1) if m.any() else '—'} · {int((x.TODAY[m] >= 30).sum())}"
        say(f"| {e} | {q(sp & yg_)} | {q(sp & ~yg_)} | {q(~sp & yg_)} | {q(~sp & ~yg_)} |")
    say("\nEntry hour UTC (information only) — N · avg net · giants")
    say("| era | 00-06 | 06-12 | 12-18 | 18-24 |")
    say("|---|---|---|---|---|")
    for e in ("2025-26", "2021-24"):
        x = X[X.era == e]
        say(f"| {e} | " + " | ".join(f"{int(m.sum())} · {fmt(x.TODAY[m].mean(), 1)} · {int((x.TODAY[m] >= 30).sum())}" for m in [(x.hour // 6) == b for b in range(4)]) + " |")

    # ---------------- E. POST-ENTRY ----------------
    say("\n## E. POST-ENTRY EARLY SEPARATION + the frozen no-progress exit family")
    Z = e_rows()
    par = (Z.TODAY - Z.ref_TODAY).abs().max()
    say(f"walk parity TODAY vs walk.pkl: max |Δ| {par:.4f} on {len(Z)} rows (gate < 0.01)")
    if not par < .01:
        say("PARITY FAILED — E stopped")
    else:
        Z["era"] = np.where(Z.nm == "OOS", "2021-24", "2025-26")
        Z["yr"] = pd.to_datetime(Z.ent_t, unit="ms").dt.year
        T = pd.concat([SE.one(Z[Z.era == e], "TODAY") for e in ("2025-26", "2021-24")]).reset_index(drop=True)
        chk = T.merge(X[["pair", "te"]], on=["pair", "te"], how="inner")
        say(f"today's one-per-coin set: 2025-26 {int((T.era == '2025-26').sum())} · 2021-24 {int((T.era == '2021-24').sum())} · matches the audit cohort {len(chk)} / {len(X)}")
        T["eyr"] = np.where(T.era == "2021-24", "2021-24", T.yr.astype(str))
        T["giant"] = T.TODAY >= 30
        say("\nCheckpoints: net at t (mark at the close, still-open trades) → giant share · N · avg final net")
        say("| era | t | closed by t: N · giants | open & net ≤ 0 | open & net > 0 | open & > +5 | open & > +10 | giants' median net at t | losers' median net at t | OI Δ since entry: giants · losers (median %) |")
        say("|---|---|---|---|---|---|---|---|---|---|")
        for e in ("2025-26", "2021-24"):
            x = T[T.era == e]
            for tm in CHK:
                closed = x.TODAY_h * 60 < tm
                op_ = ~closed
                mk = x[f"m{tm}"]
                q = lambda m: f"{int(m.sum())} · {(x.giant[m].mean() if m.any() else np.nan):.0%} G · {fmt(x.TODAY[m].mean(), 1)}"
                oi = x.get(f"oi{tm}")
                say(f"| {e} | {tm} min | {int(closed.sum())} · {int(x.giant[closed].sum())} | {q(op_ & (mk <= 0))} | {q(op_ & (mk > 0))} | {q(op_ & (mk > 5))} | {q(op_ & (mk > 10))} | "
                    f"{fmt(mk[x.giant].median(), 1)} | {fmt(mk[x.TODAY <= 0].median(), 1)} | {fmt(oi[x.giant].median(), 1) if oi is not None else '—'} · {fmt(oi[x.TODAY <= 0].median(), 1) if oi is not None else '—'} |")
        say(f"giants with net ≤ 0 at 1 h / 2 h / 4 h: " + " · ".join(f"{e} {int(((T.era == e) & T.giant & (T.m60 <= 0)).sum())} / {int(((T.era == e) & T.giant & (T.m120 <= 0)).sum())} / {int(((T.era == e) & T.giant & (T.m240 <= 0)).sum())} of {int(((T.era == e) & T.giant).sum())}" for e in ("2025-26", "2021-24")))
        say("\nExit cells (paired Δ = cell − today, winsorised ± 100, on today's set); OOS p = 2021-24 day-bootstrap STUDENTISED max-null over the 4 cells (4,000)")
        say("| cell | 2025 Δ | 2026 Δ | 2021-24 Δ | w/o best 3 Δ 25-26 · 21-24 | OOS p | fires 25-26 · 21-24 | fired fills that were today's losers | giants ≥ +30 kept 25-26 · 21-24 | PASS |")
        say("|---|---|---|---|---|---|---|---|---|---|")
        CE = list(ECELLS)
        O = T[T.era == "2021-24"]
        ud, inv = np.unique((O.ent_t // DAY).values, return_inverse=True)
        Dm = np.column_stack([(O[c] - O.TODAY).clip(-100, 100).values for c in CE])
        S = np.zeros((len(ud), len(CE)))
        np.add.at(S, inv, Dm)
        nd = np.bincount(inv)
        mm = Dm.mean(0)
        ix = rng.integers(0, len(ud), (4000, len(ud)))
        bb = S[ix].sum(1) / nd[ix].sum(1)[:, None] - mm
        se = bb.std(0) + 1e-9
        tt = mm / se
        nul = (bb / se).max(1)
        passE = []
        dv = T[T.era == "2025-26"]
        for j, c in enumerate(CE):
            dd = (dv[c] - dv.TODAY).clip(-100, 100)
            y25, y26 = dd[dv.yr == 2025].mean(), dd[dv.yr == 2026].mean()
            wob = (dd.sort_values().iloc[:-3].mean(), pd.Series(Dm[:, j]).sort_values().iloc[:-3].mean())
            p = float((nul >= tt[j]).mean())
            fired = (T[c + "_how"] == "signal") & (T.TODAY_how != "signal") | ((T[c] - T.TODAY).abs() > 1e-9)
            gk = [(int((x.giant & (x[c] >= 30)).sum()), int(x.giant.sum())) for x in (dv, O)]
            gok = all(a / b >= .9 for a, b in gk if b)
            ok = y25 > 0 and y26 > 0 and mm[j] > 0 and wob[0] > 0 and wob[1] > 0 and p <= .10 and gok
            if ok:
                passE.append(c)
            fl = fired & (T.TODAY <= 0)
            say(f"| {c} | {y25:+.2f} | {y26:+.2f} | {mm[j]:+.2f} | {wob[0]:+.2f} · {wob[1]:+.2f} | {p:.3f} | {int((fired & (T.era == '2025-26')).sum())} · {int((fired & (T.era == '2021-24')).sum())} | "
                f"{int(fl.sum())} of {int(fired.sum())} | {gk[0][0]}/{gk[0][1]} · {gk[1][0]}/{gk[1][1]} | {'PASS' if ok else 'fail'} |")
        say("\nRisk view (each cell's OWN one-per-coin set; 0.5 × 5×; information)")
        say("| cell | era | N | WR | avg | w/o best 3 | %/day | max DD | worst day |")
        say("|---|---|---|---|---|---|---|---|---|")
        for c in ["TODAY"] + CE:
            for e in ("2025-26", "2021-24"):
                x = SE.one(Z[Z.era == e], c)
                d_, dd_, wd = SE.path(x, c)
                say(f"| {c} | {e} | {len(x)} | {(x[c] > 0).mean():.0%} | {x[c].mean():+.2f} | {x[c].sort_values().iloc[:-3].mean():+.2f} | {d_:+.3f} | {dd_:.1f} | {wd:.1f} |")
        say("\nE PASS: " + (", ".join(passE) or "none"))

    # ---------------- F. MODEL ----------------
    say("\n## F. ERA-BLOCKED MODEL — fit 2025-26 → score 2021-24 (target GIANT)")
    fv = NAMES + ["age_l", "d_ath", "d_90", "pumps30", "rpos30"]
    X["age_l"] = np.log1p(X.age_d)
    M = X[fv].astype(float).values
    dmask = (X.era == "2025-26").values
    mu, sd = np.nanmean(M[dmask], 0), np.nanstd(M[dmask], 0) + 1e-9
    Ms = np.nan_to_num((M - mu) / sd)
    ytr, yte = yg[dmask], yg[~dmask]
    w = logit_fit(Ms[dmask], ytr)
    tr, tinfo = tree2(Ms[dmask], ytr)
    tr_name = (f"{fv[tinfo[0]]} ≤ {tinfo[1] * sd[tinfo[0]] + mu[tinfo[0]]:.3g} → " + " | ".join(
        f"[{fv[s[0]] if s[0] is not None else '—'} split · leaf G {s[2]:.0%} / {s[3]:.0%}]" for s in tinfo[2])) if isinstance(tinfo, tuple) else tinfo
    say(f"features {len(fv)}: {', '.join(fv)} · L2 logistic λ 1 · depth-2 tree (≥ 8 per leaf): {tr_name}")
    say(f"logistic top weights (std units): " + " · ".join(f"{fv[i]} {w[i + 1]:+.2f}" for i in np.argsort(-np.abs(w[1:]))[:6]))
    say("| model | in-sample AUC 2025-26 | OOS AUC 2021-24 | 95 % bootstrap CI | permutation p (2,000) | fit 2025 → 2026 AUC |")
    say("|---|---|---|---|---|---|")
    y25m, y26m = (X.eyr == "2025").values, (X.eyr == "2026").values
    for nm_, sc_in, sc_out, f2526 in (
            ("logistic", logit_score(w, Ms[dmask]), logit_score(w, Ms[~dmask]),
             auc(logit_score(logit_fit(Ms[y25m], yg[y25m]), Ms[y26m]), yg[y26m])),
            ("tree d2", tr(Ms[dmask]), tr(Ms[~dmask]), auc(tree2(Ms[y25m], yg[y25m])[0](Ms[y26m]), yg[y26m]))):
        a_in, a_out = auc(sc_in, ytr), auc(sc_out, yte)
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(yte), len(yte))
            bs.append(auc(sc_out[i], yte[i]))
        bs = np.array(bs)
        pp = np.mean([auc(sc_out, rng.permutation(yte)) >= a_out for _ in range(2000)])
        say(f"| {nm_} | {a_in:.2f} | {a_out:.2f} | {np.nanquantile(bs, .025):.2f} – {np.nanquantile(bs, .975):.2f} | {pp:.3f} | {f2526:.2f} |")
    say(f"(2021-24 has {int(yte.sum())} giants of {len(yte)}: the CI is wide by construction)")
    X.to_pickle(os.path.join(D, "audit_rows.pkl"))
    with open(os.path.join(D, "eval_raw.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    dict(data=data, dfeat=dfeat, eval=evaluate)[STEP]()
