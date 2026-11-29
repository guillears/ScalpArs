#!/usr/bin/env python3
"""HT_MOONSHOT_OOS_2026-11-29 — the lead (BTC 1d EMA50 <= EMA200 at the last closed day ∧ 14-day range before entry > 158 %; rule: after the +6 touch keep the position, stop −4 (or +0.2),
30 % profit give-back once +30 %) on the setups the lead was NOT found on: the HT setups today's filters refuse (same rebuild), real fills. Cuts frozen from the 260. argv: htmoon.pkl"""
import sys, os, json, time, urllib.request, importlib, warnings, pickle, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]
PK = sys.argv[1]; sys.argv = [sys.argv[0], os.path.join(os.path.dirname(PK), "ht65.pkl")]; HM = importlib.import_module("HT_MOONSHOT_2026-11-29"); C = HM.C; HR, DAY, MIN = HM.HR, HM.DAY, HM.MIN
ex = ["run100 stop-4 gb30@30 24h", "run50 stop-4 gb30@30 24h", "run100 stop+0.2 gb30@30 24h", "run50 stop+0.2 gb30@30 24h"]; HM.CELLS = {k: v for k, v in HM.CELLS.items() if k in ex or v is None}
OUT = os.path.join(os.path.dirname(PK), "htmoon_oos.pkl")
Z = pd.read_pickle(PK); D = pd.read_csv(os.path.join(R, "reports", "HT_BLOCKERS_AUDIT_2026-11-27.csv")); D = D[D.net.notna()]; seen = set(zip(Z[Z.src == "BT"].pair, Z[Z.src == "BT"].te)); D = D[[(p, t) not in seen for p, t in zip(D.pair, D.te)]]; D["today_pass"] = (D.vs_vwap > 0) & ~D.NH.astype(bool) & ~D.BU.astype(bool)
print("other setups", len(D), "that pass filters but shared a coin", int(D.today_pass.sum()))
api = HM.api
def r14(a):
    p, t = a
    try: x = api(f"/fapi/v1/klines?symbol={p}&interval=1h&startTime={t - 336 * HR}&endTime={t - 1}&limit=400")
    except Exception: return np.nan
    return (max(float(k[2]) for k in x) / min(float(k[3]) for k in x) - 1) * 100 if x and len(x) > 200 else np.nan
k = api("/fapi/v1/klines?symbol=BTCUSDT&interval=1d&limit=1500"); bd = pd.DataFrame([(int(x[0]), float(x[4])) for x in k], columns=["t", "c"]); bd["gap"] = (bd.c.ewm(span=50, adjust=False).mean() / bd.c.ewm(span=200, adjust=False).mean() - 1) * 100; gap = lambda t: bd.gap[bd.t + DAY <= t].iloc[-1]
D["gap"] = [gap(t) for t in D.te]
s = np.sign(bd[bd.t >= pd.Timestamp("2025-01-01").value // 10**6].gap); c = (s != s.shift()).cumsum(); print("regime stretches since 2025:", [(str(pd.to_datetime(bd.t[g.index[0]], unit="ms"))[:10], len(g), "BEAR" if g.iloc[0] < 0 else "BULL") for _, g in s.groupby(c)])
if os.path.exists(OUT): D = pd.read_pickle(OUT)
else:
    with ThreadPoolExecutor(4) as e: D["f14"] = list(e.map(r14, zip(D.pair, D.te.astype("int64"))))
    need = {(p, ds) for p, te in zip(D.pair, D.te) for ds in C.days_of(int(te) - 6 * HR, int(te) + DAY + HR)}; miss = [q for q in need if not os.path.exists(os.path.join(C.K1, q[0], q[1] + ".npz"))]; print("fetch", len(miss), flush=True)
    with ThreadPoolExecutor(12) as e: list(e.map(lambda q: C.fetch_kday(*q), miss))
    C._KC.clear(); res = []
    for r in D.to_dict("records"):
        te = int(r["te"]); a = C.k1m(r["pair"], te - 6 * HR, te + 2 * DAY)
        try: gg = C.grid(a, te - 6 * HR, min(te + 2 * DAY, int(a["t"][-1]) + MIN)); ft, fr = C.funding(r["pair"]); res.append(HM.evalu(HM.arr({q: gg[q] for q in "tohlc"}, te, ft, fr, float(r["E"])), float(r["E"])))
        except Exception as x: res.append(None)
    D["ok"] = [q is not None for q in res]
    for c_ in ["TODAY", "MFE"] + ex: D[c_] = [(q or {}).get(c_) for q in res]
    D.to_pickle(OUT)
D = D[D.ok]; print("priced", len(D), "parity", float((D.TODAY.str[0] - D.net).abs().median()))
D["day"] = D.te // DAY; D["half"] = [f"{q.year}-H{1 if q.month <= 6 else 2}" for q in pd.to_datetime(D.te, unit="ms")]
def rep(F, l):
    tp = np.array([x[2] == "TP" for x in F.TODAY]); r = np.random.default_rng(3)
    if len(F) < 1: return
    o = []
    for c_ in (ex[0], ex[2]):
        d = (F[c_].str[0] - F.TODAY.str[0]).astype(float); t = d.sort_values(ascending=False); g = d.groupby(F.day).sum().values; b = [r.choice(g, len(g)).sum() for _ in range(2000)]; o.append(f"{c_[7:]} Δ {d.mean():+.2f} wo3 {t[3:].sum() / len(t):+.2f} P {np.mean(np.array(b) > 0):.2f}")
    print(f"{l:40s} N {len(F)} days {F.day.nunique()} TP {tp.sum()} of TP ≥+20 {((F.MFE >= 20) & tp).sum() / max(tp.sum(), 1):.0%} today {F.TODAY.str[0].mean():+.2f} | " + " | ".join(o))
w = D.f14 > 157.86; be = D.gap <= 0
for l, m in (("REFUSED setups: bear ∧ wide (the lead)", be & w), ("  bear ∧ not wide", be & ~w), ("  bull ∧ wide", ~be & w), ("  bull ∧ not wide", ~be & ~w), ("  bear all", be), ("  bull all", ~be), ("  bear ∧ wide, zone ≤ −4.85", (D.gap <= -4.85) & w)): rep(D[m], l)
for h in sorted(D.half.unique()): rep(D[be & w & (D.half == h)], "  lead " + h)
X = Z[Z.src != "BT"].copy(); X["f14"] = [r14((p, int(t))) for p, t in zip(X.pair, X.te)]; X["gap"] = [gap(int(t)) for t in X.te]; X["half"] = "real"
for l, m in (("REAL bear ∧ wide, kept", (X.gap <= 0) & (X.f14 > 157.86) & X.kept), ("REAL bear ∧ wide, all", (X.gap <= 0) & (X.f14 > 157.86)), ("REAL bear, all", X.gap <= 0), ("REAL bull ∧ wide, all", (X.gap > 0) & (X.f14 > 157.86))): rep(X[m], l)
y = X[(X.gap <= 0) & (X.f14 > 100)]; print(y.assign(t=pd.to_datetime(y.te, unit="ms"), td=y.TODAY.str[0], w=y.TODAY.str[2], a=y[ex[0]].str[0], b=y[ex[2]].str[0])[["t", "pair", "kept", "gap", "f14", "MFE", "w", "td", "a", "b"]].round(1).to_string())
