#!/usr/bin/env python3
"""ENCORE_VOLCUT 2026-12-01 — is ENCORE's $130M 24 h volume floor special? (operator: "handpicked? why not 100M, 80M, 150M?")
Rules set before the numbers: same machine, exit 5 × ATR(1h) (what runs; 20 % trail shown), turnover ≥ 1 (P1) and ≥ 1 or unknown (P2), one position per coin, CHURN skip applied at
EVERY level (rebuilt from 1h klines: taker share 24 h, 24 h volume / 7-day mean; parity shown on the ≥ $130M rows). Floors 0 / 50 / 80 / 100 / 130 / 150 / 200 / 300M and the bands between.
Another floor replaces $130M only if it is better on 2025–26 AND 2021–24 (avg and avg without best 3), otherwise no change. Luck: volume shuffled against the results
per trade (not per day), best above − below over the floors — it does not count that volume was picked among ~60 variables (that family p = 0.11).
argv: scratch folder (enc_*_B.pkl, enc_feat.pkl)"""
import io, os, sys, zipfile, urllib.request, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
W = sys.argv[1]; H = 3_600_000; DAY = 24 * H; F = [0, 50, 80, 100, 130, 150, 200, 300]; CD = os.path.join(W, "h1t"); os.makedirs(CD, exist_ok=True); rng = np.random.default_rng(7)
def get(p, m):
    f = os.path.join(CD, f"{p}-{m}.npy")
    if os.path.exists(f) and os.path.getmtime(f) > 1e9: return
    a, cur = [], m == pd.Timestamp.now(tz="UTC").strftime("%Y-%m")
    try:
        z = urllib.request.urlopen(f"https://data.binance.vision/data/futures/um/monthly/klines/{p}/1h/{p}-1h-{m}.zip", timeout=40).read()
        t = zipfile.ZipFile(io.BytesIO(z)); a = [l.split(",") for l in t.read(t.namelist()[0]).decode().splitlines() if l[:1].isdigit()]
    except Exception:
        try: s = int(pd.Timestamp(m + "-01").timestamp() * 1000); a = json.load(urllib.request.urlopen(f"https://fapi.binance.com/fapi/v1/klines?symbol={p}&interval=1h&startTime={s}&endTime={s + 32 * DAY}&limit=800", timeout=40))
        except Exception: pass
    if not a: return                                     # a failed fetch is never cached (the row stays unreadable and is dropped)
    np.save(f, np.array([[float(q[0]), float(q[7]), float(q[10])] for q in a]).reshape(-1, 3))
    if cur: os.utime(f, (0, 0))                          # the running month is refetched next run
U = []
for nm in ("DEV", "OOS"):
    B = pd.read_pickle(f"{W}/enc_{nm}_B.pkl"); B = B[(B.trg == "UP10") & ~(B.R < 1)]; U.append(B.assign(nm=nm))
U = pd.concat(U, ignore_index=True); mon = lambda t: pd.Timestamp(t, unit="ms").strftime("%Y-%m")
need = sorted({(r.pair, mon(t)) for r in U.itertuples() for t in (r.ent_t - 8 * DAY, r.ent_t)})
with ThreadPoolExecutor(8) as e: list(e.map(lambda q: get(*q), need))
def ch(r):
    a = np.concatenate([np.zeros((0, 3))] + [np.load(g) for g in (os.path.join(CD, f"{r.pair}-{m}.npy") for m in sorted({mon(r.ent_t - 8 * DAY), mon(r.ent_t)})) if os.path.exists(g)])
    if not len(a): return np.nan, np.nan
    a = a[np.argsort(a[:, 0])]; a = a[a[:, 0] + H <= r.ent_t]; d = a[a[:, 0] >= r.ent_t - DAY - H][-24:]; w = a[a[:, 0] >= r.ent_t - 7 * DAY - H][-168:]      # 24 h ÷ (7 days INCLUDING them ÷ 7), as the bot
    return (d[:, 2].sum() / d[:, 1].sum() if len(d) >= 20 else np.nan, d[:, 1].sum() / (w[:, 1].sum() / 7) if len(w) >= 48 else np.nan)
X = np.array([ch(r) for r in U.itertuples()]); U["tk"], U["v7"] = X[:, 0], X[:, 1]
f = pd.read_pickle(f"{W}/enc_feat.pkl")[["nm", "pair", "te", "taker24h", "vol24_7d"]]; U = U.merge(f, on=["nm", "pair", "te"], how="left"); m = U.taker24h.notna(); A = (U.tk <= .503) & (U.v7 > 1.613); Z = (U.taker24h <= .503) & (U.vol24_7d > 1.613)
print("parity on >=130M rows:", m.sum(), "agree %.3f" % (A[m] == Z[m]).mean(), "| corr tk %.3f v7 %.3f" % (U.tk[m].corr(U.taker24h[m]), U.v7[m].corr(U.vol24_7d[m])), "| <130M unreadable", U.tk[~m].isna().sum(), "of", (~m).sum())
U = U[m | (U.tk.notna() & U.v7.notna())].copy(); A, Z, m = A[U.index], Z[U.index], m[U.index]; U["zone"] = np.where(m, Z, A); U["cls"] = np.where(U.R >= 1, "P1", "unk"); U["M"] = U.usd24 / 1e6
for c, k in (("A5", "5xATR1h"), ("T20", "trail20%")): U[c] = U[k].str[0].astype(float); U[c + "h"] = U[k].str[3].astype(float)
def one(d, c):
    end, k = {}, []
    for i, r in d.sort_values("ent_t").iterrows():
        if r.ent_t >= end.get(r.pair, 0): k.append(i); end[r.pair] = r.ent_t + r[c + "h"] * H
    return d.loc[k]
def st(d, c, days):
    if len(d) < 4: return f"{len(d):3d} · n/a"
    x = np.sort(d[c])[::-1]; g = d[c].groupby(d.te // DAY).agg(["sum", "count"]).values; i = rng.integers(0, len(g), (2000, len(g))); P = (g[i, 0].sum(1) > 0).mean()
    cl = ((d.ent_t + d[c + "h"] * H) // DAY); r = d[c].groupby(cl).sum() * .24 / 100; q = np.cumprod(1 + r.sort_index().values); dd = (q / np.maximum.accumulate(np.r_[1, q])[1:] - 1).min()
    return f"{len(x):3d} · {(x > 0).mean():4.0%} · {x.mean():+6.2f} · w/o3 {x[3:].mean():+6.2f} · P {P:.2f} · DCR {(q[-1] ** (1 / days) - 1) * 100:+.3f} · DD {dd:.0%}"
U.drop(columns=["5xATR1h", "trail20%", "3xATR1h", "trail30%"]).to_pickle(f"{W}/enc_volcut.pkl")
for c in ("A5", "T20"):
    for nm in ("DEV", "OOS"):
        for cn, cls in (("P1 turnover>=1", ("P1",)), ("P2 +unknown", ("P1", "unk"))):
            D = U[(U.nm == nm) & U.cls.isin(cls)]; days = (D.te.max() - D.te.min()) / DAY; K = D[~D.zone.astype(bool)]
            print(f"\n{c} {nm} {cn}: after CHURN skip")
            for a in F: print(f"  >= {a:3d}M  {st(one(K[K.M >= a], c), c, days)}   [no skip: {st(one(D[D.M >= a], c), c, days)[:38]}]")
            for a, b in zip(F, F[1:] + [1e9]): print(f"     band {a}-{b if b < 1e9 else 'up'}  {st(one(K[(K.M >= a) & (K.M < b)], c), c, days)}")
            if nm == "DEV" or cls == ("P1", "unk"):
                Q = one(K, c); y = Q[c].values; v = Q.M.values; S = lambda vv: max(y[vv >= a].mean() - y[vv < a].mean() for a in F[1:] if 10 <= (vv >= a).sum() <= len(y) - 10)
                o = S(v); nul = [S(v[rng.permutation(len(v))]) for _ in range(2000)]; print(f"     luck (max over floors, above minus below): {o:+.2f}  p {np.mean(np.array(nul) >= o):.3f}")
for nm, cls in (("DEV", ("P1",)), ("OOS", ("P1", "unk"))):
    D = U[(U.nm == nm) & U.cls.isin(cls) & (U.M >= 80) & (U.M < 130)]; days = 1e3; print(f"\n{nm} 80-130M 5xATR: CHURN kept {st(one(D, 'A5'), 'A5', days)[:40]} | skipped {st(one(D[~D.zone.astype(bool)], 'A5'), 'A5', days)[:40]}")
if os.path.exists(os.path.join(W, "httrend_B.pkl")):
    X = pd.read_pickle(os.path.join(W, "htgood.pkl")); B = pd.read_pickle(os.path.join(W, "httrend_B.pkl")); M = X[X.m == "M3"][["src", "pair", "te", "usd24"]]; Q = B[(B.trg == "UP10") & (B.src == "REAL")].merge(M, on=["src", "pair", "te"]); Q["M"] = 10 ** Q.usd24 / 1e6; Q["v"] = Q["5xATR1h"].str[0].astype(float); ev = (Q.pair == "EVAAUSDT") & (Q.te >= 1795900000000)
    print("\nreal HT re-buys: <130M", (Q.M < 130).sum(), "wins", ((Q.M < 130) & (Q.v > 0)).sum(), "avg %.2f" % Q[Q.M < 130].v.mean(), "kept", ((Q.M < 130) & (Q.kept == True)).sum(), "| >=130M without EVAA 11-29", ((Q.M >= 130) & ~ev).sum(), "wins", ((Q.M >= 130) & ~ev & (Q.v > 0)).sum(), "avg %.2f" % Q[(Q.M >= 130) & ~ev].v.mean(), "| EVAA 11-29 (open) %.0f" % Q[ev].v.max())
