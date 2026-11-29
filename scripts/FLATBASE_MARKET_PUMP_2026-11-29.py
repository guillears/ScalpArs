#!/usr/bin/env python3
"""FLATBASE: coin pump or market pump — see reports/FLATBASE_MARKET_PUMP_2026-11-29_PREREG.md. Research only. Hourly panel from the local 5m caches
(2024-12 → 2026-11-15); the batch fills (after the cache) from $FS_SCRATCH/mk1h.pkl (Binance 1h, today's top 130 coins — a later universe, stated)."""
import glob, os
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SC = os.environ["FS_SCRATCH"]; HR = 3_600_000; rng = np.random.default_rng(1129)
pk = os.path.join(SC, "panel1h.pkl"); SRC = [os.path.join(R, "reports", "backtest_cache_2025", "k5m_full"), os.path.join(R, "reports", "backtest_cache", "k5m_full")]
if not os.path.exists(pk):
    C, Q = {}, {}
    for p in sorted({os.path.basename(f)[:-4] for d in SRC for f in glob.glob(d + "/*USDT.csv")}):
        x = pd.concat([pd.read_csv(os.path.join(d, p + ".csv"), usecols=["open_time", "c", "qvol"]) for d in SRC if os.path.exists(os.path.join(d, p + ".csv"))]).drop_duplicates("open_time", keep="last").sort_values("open_time")
        g = x.groupby(x.open_time // HR * HR); C[p] = g.c.last(); Q[p] = g.qvol.sum()
    pd.to_pickle((pd.DataFrame(C).sort_index(), pd.DataFrame(Q).sort_index()), pk)
C, Q = pd.read_pickle(pk); print("panel", C.shape, pd.to_datetime(C.index[[0, -1]], unit="ms").tolist())
def series(C, Q):
    r8 = (C / C.shift(8) - 1) * 100; alt = [c for c in C if c != "BTCUSDT"]
    if Q is not None:
        rk = Q.rolling(24).sum()[alt].rank(axis=1, ascending=False); a = r8[alt].where(rk <= 100)
    else: a = r8[alt]
    n = a.notna().sum(axis=1); med = a.median(axis=1).where(n >= 50); up = ((a > 5).sum(axis=1) / n * 100).where(n >= 50)
    idx = C.index.astype("datetime64[ms]").astype("int64").values if C.index.dtype.kind == "M" else C.index.values.astype("int64")
    return pd.DataFrame(dict(med=med.values, up=up.values, btc=r8.BTCUSDT.values), index=idx + HR)          # value at the hour CLOSE
A = series(C, Q); L = pd.read_pickle(os.path.join(SC, "mk1h.pkl")); B = series(L, None); print("live panel", L.shape)
A = pd.concat([A[A.index < B.index[9]], B.iloc[9:]]) if A.index[-1] > B.index[9] else pd.concat([A, B.iloc[9:]])
M24 = pd.DataFrame({k: A[k].rolling(24, min_periods=20).max() for k in ("up", "med", "btc")})
def feat(te, sp):
    h = int(te) // HR * HR; s = int(sp) // HR * HR
    return (M24.up.get(h, np.nan), M24.med.get(h, np.nan), A.med.get(s, np.nan) if sp else np.nan, M24.btc.get(h, np.nan))
F = pd.read_pickle(os.path.join(SC, "fb_wl.pkl")); b = pd.read_csv(os.path.join(R, "reports", "FLATBASE_NOPROGRESS_STOP_2026-11-27_data", "base.csv")); b = b[b.src == "BT"].copy()
MM = ["M1", "M2", "M3", "M4"]
sp_real = [int(pd.Timestamp(x).value // 10**6) if isinstance(x, str) else 0 for x in F.get("entry_frenzy_spike_at", pd.Series([None] * len(F)))]
F[MM] = [feat(t, s) for t, s in zip(F.te, sp_real)]; b[MM] = [feat(t, int(e.split("|")[1])) for t, e in zip(b.te, b.ep)]
s = lambda g: f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f}" if len(g) else "0"
print("\nREAL coverage", F[MM].notna().sum().to_dict()); print(F[["opened_at", "pair", "blk", "net"] + MM].round(2).assign(net=lambda d: d.net.round(1)).to_string())
for c in MM:
    m_ = F[c].notna(); md = F[c].median(); print(c, f"median {md:.2f} | high {s(F[m_ & (F[c] > md)])} (master {s(F[m_ & (F[c] > md) & (F.blk == 'master')])}) low {s(F[m_ & (F[c] <= md)])} (master {s(F[m_ & (F[c] <= md) & (F.blk == 'master')])})")
print("real M1 >= 35:", s(F[F.M1 >= 35]), "master", s(F[(F.M1 >= 35) & (F.blk == "master")]))
b["day"] = pd.to_datetime(b.te, unit="ms").dt.strftime("%Y-%m-%d"); b["mon"] = b.day.str[:7]; b["half"] = [f"{x.year}H{1 if x.month < 7 else 2}" for x in pd.to_datetime(b.te, unit="ms")]; b = b[b.M1.notna() & b.M3.notna()].reset_index(drop=True); print("\nBACKTEST scored", s(b))
def pn(g):
    u = g.day.unique(); ix = [g.net.values[g.day.values == d] for d in u]; return np.mean([np.concatenate([ix[i] for i in rng.integers(0, len(u), len(u))]).mean() < 0 for _ in range(2000)])
T = {}
for c in MM:
    q = b[c].quantile([1 / 3, 2 / 3, .9]); print(c, "terciles", [s(g) for _, g in b.groupby(pd.cut(b[c], [-99, q.iloc[0], q.iloc[1], 999]), observed=True)], "top decile", s(b[b[c] > q.iloc[2]]), f"cut {q.iloc[2]:.1f}")
    for nm, cut in (("T3", q.iloc[1]), ("D10", q.iloc[2])): T[f"{c} {nm}"] = (b[c] > cut).values
    z = b[c] > q.iloc[1]; print("   T3 by half", " ; ".join(f"{h} {s(g[z[g.index]])} vs {s(g[~z[g.index]])}" for h, g in b.groupby("half")), "| P(mean<0)", round(pn(b[z]), 2))
z = b.M1 >= 35; print("M1 >= 35 (the 11-26 level):", s(b[z]), f"days {b[z].day.nunique()} P(mean<0) {pn(b[z]):.2f} vs rest", s(b[~z]), "| halves", " ; ".join(f"{h} {s(g[z[g.index]])} vs {s(g[~z[g.index]])}" for h, g in b.groupby("half")))
T["M1>=35"] = z.values; y = b.net.values; idx = [np.nonzero(b.mon.values == m)[0] for m in b.mon.unique()]
def st(v): return np.array([(v[q].mean() - v[~q].mean()) / np.sqrt(v.var() * (1 / q.sum() + 1 / (~q).sum())) for q in T.values()])
o = st(y); mx = []; 
for _ in range(3000):
    v = y.copy()
    for ix in idx: v[ix] = v[rng.permutation(ix)]
    mx.append(st(v).min())
print("gaps", {k: round(float(y[q].mean() - y[~q].mean()), 2) for k, q in T.items()}, "| family p (worst direction)", round(float(np.mean(np.array(mx) <= o.min())), 3))
X = .61; D = pd.date_range(pd.to_datetime(b.te.min(), unit="ms").floor("D"), pd.to_datetime(b.tx.max(), unit="ms").floor("D"))
def dc(g): r = (g.net * X / 100).groupby(pd.to_datetime(g.tx, unit="ms").dt.floor("D")).sum().reindex(D, fill_value=0); e = (1 + r).cumprod(); return f"DCR {(e.iloc[-1] ** (1 / len(D)) - 1) * 100:+.3f} DD {(e / e.cummax().clip(lower=1) - 1).min() * 100:.1f}"
print("before", s(b), dc(b), "| after blocking M1 >= 35", s(b[~z]), dc(b[~z]))
