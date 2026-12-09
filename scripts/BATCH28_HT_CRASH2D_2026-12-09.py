#!/usr/bin/env python3
"""HT × BTC crash 2D theory test — frozen in reports/BATCH28_HT_CRASH2D_PREREG_2026-12-09.md (research only)."""
import json, os, time, urllib.request
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
def get(url):
    with urllib.request.urlopen(url, timeout=30) as r: return json.loads(r.read())
c1 = os.path.join(OUT, "btc_1d_2023.pkl")
if not os.path.exists(c1):
    d = get(f"https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=1d&startTime={int(pd.Timestamp('2023-06-01').value//10**6)}&limit=1500")
    pd.DataFrame([[x[0], float(x[2]), float(x[4])] for x in d], columns=["t", "h", "c"]).to_pickle(c1)
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
b = pd.read_pickle(os.path.join(OUT, "btc_1h_2025.pkl")).drop_duplicates("t").set_index("t").sort_index()
b["off24"] = (b.c / b.h.rolling(24).max() - 1) * 100; b["r4"] = b.c.pct_change(4) * 100; b["e200"] = ema(b.c, 200)
dl = b.c.diff(); up = dl.clip(lower=0).ewm(alpha=1/14, adjust=False).mean(); dn = (-dl.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean(); b["rsi"] = 100 - 100 / (1 + up / dn)
b["off30"] = (b.c / b.h.rolling(720).max() - 1) * 100
d = pd.read_pickle(c1).drop_duplicates("t").set_index("t").sort_index(); d["bear"] = ema(d.c, 50) < ema(d.c, 200)
def feats(te_ms):
    te = np.asarray(te_ms, dtype="int64")
    i = np.clip(np.searchsorted(b.index.values, (te // 3_600_000) * 3_600_000 - 3_600_000, side="right") - 1, 0, len(b) - 1)
    j = np.clip(np.searchsorted(d.index.values, (te // 86_400_000) * 86_400_000 - 86_400_000, side="right") - 1, 0, len(d) - 1)
    x = b.iloc[i].reset_index(drop=True)
    return pd.DataFrame(dict(D1=(x.off24 <= -3).values, D2=(x.r4 <= -2).values, D3=(x.rsi < 35).values,
                             T1=d.bear.iloc[j].values, T2=(x.off30 <= -15).values, T3=(x.c < x.e200).values))
A = pd.read_csv(os.path.join(R, "reports", "HT_FILTER_THEORY_AUDIT_2026-11-28.csv"), low_memory=False)
A = A[(A.cohort == "BACKTEST") & ~A.FS.astype(bool) & ~A.BU.astype(bool) & (pd.to_numeric(A.dip, errors="coerce").fillna(99) >= 0.7) & A.net.notna()].reset_index(drop=True)
A = pd.concat([A, feats(A.te.values)], axis=1); t = pd.to_datetime(A.te, unit="ms"); A["day"] = t.dt.normalize(); A["half"] = t.dt.year.astype(str) + "-H" + ((t.dt.month > 6) + 1).astype(str)
H = pd.read_csv(os.path.join(OUT, "ht_cohort.csv"), low_memory=False); H = H[H.blk.isna()].reset_index(drop=True)
H["te"] = [pd.Timestamp(x).value // 10**6 for x in H.op]; H = pd.concat([H, feats(H.te.values)], axis=1)
st = lambda g: f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f}" if len(g) else "0"
rng = np.random.default_rng(1209); days = A.day.unique(); dix = {dd: np.where(A.day.values == dd)[0] for dd in days}
def ci(z, n=2000):
    out = []
    for _ in range(n):
        s = np.concatenate([dix[dd] for dd in rng.choice(days, len(days))]); zz = z[s]; v = A.net.values[s]
        if zz.any() and (~zz).any(): out.append(v[zz].mean() - v[~zz].mean())
    return np.percentile(out, [5, 95])
cells = [(dn, tn) for dn in ("D1", "D2", "D3") for tn in ("T1", "T2", "T3")]
obs = {}
print("backtest kept:", st(A), "· real:", st(H))
for dn, tn in cells:
    z = (A[dn] & A[tn]).values; obs[(dn, tn)] = A.net[z].mean() - A.net[~z].mean() if z.any() else 0
    lo, hi = ci(z); dz = (A[dn] & ~A[tn]).values
    halves = " · ".join(f"{h} {st(A[z & (A.half == h).values])} vs {A.net[~z & (A.half == h).values].mean():+.2f}" for h in sorted(A.half.unique()))
    zr = (H[dn] & H[tn]).values
    print(f"\n{dn}∧{tn}: BT zone {st(A[z])} ({A.day[z].nunique()} days) vs rest {st(A[~z])} · Δ {obs[(dn, tn)]:+.2f} CI {lo:+.2f}…{hi:+.2f} · drop∧NOT-trend {st(A[dz])}"
          f"\n   {halves}\n   REAL zone {st(H[zr])} ({pd.to_datetime(H.op[zr], format='mixed').dt.date.nunique()} days; B28 {int((zr & (H.era == 'B28').values).sum())}) vs rest {st(H[~zr])}")
# family-wise null: shuffle net across days (day blocks permuted), best negative Δ over the 9 cells
null = []
for _ in range(2000):
    perm = rng.permutation(days); mp = dict(zip(days, perm))
    v = np.concatenate([A.net.values[dix[mp[dd]]][:len(dix[dd])] if len(dix[mp[dd]]) >= len(dix[dd]) else np.resize(A.net.values[dix[mp[dd]]], len(dix[dd])) for dd in days])
    order = np.concatenate([dix[dd] for dd in days]); vv = np.empty(len(A)); vv[order] = v
    null.append(min(vv[(A[dn] & A[tn]).values].mean() - vv[~(A[dn] & A[tn]).values].mean() for dn, tn in cells if (A[dn] & A[tn]).any()))
best = min(obs.values()); print(f"\nfamily-wise: best (most negative) Δ {best:+.2f} · p {np.mean(np.array(null) <= best):.3f}")
A.to_csv(os.path.join(OUT, "ht_crash2d_bt.csv"), index=False)
