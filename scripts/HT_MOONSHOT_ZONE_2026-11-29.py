#!/usr/bin/env python3
"""HT_MOONSHOT_ZONE_2026-11-29 — the post-hoc backtest zone (flat14 wide × BTC daily EMA50 / 200 gap low): definition parity, unseen real fills, and a luck test that
re-searches every median quadrant × 12 runner exits. Research only. argv: htmoon.pkl"""
import sys, json, time, itertools, urllib.request, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore"); Z = pd.read_pickle(sys.argv[1]); rng = np.random.default_rng(7); H = 3_600_000
def api(u):
    for i in range(5):
        try: return json.load(urllib.request.urlopen("https://fapi.binance.com" + u, timeout=20))
        except Exception: time.sleep(2 * (i + 1))
    return None
b = pd.read_csv("reports/BASELINE_TRADES_WILLY_HT_2026-11-18.csv", low_memory=False); b = b[b.sleeve == "FRENZY_WILLY_HT"].drop_duplicates(["pair", "entry_ms"])
POST = ("net", "exit_ms", "reason", "res", "funding", "target", "worked", "reach", "recovered", "path_res", "E", "day", "half", "spike_ms", "sleeve", "opened", "close", "live", "nomiss", "funding.1")
q = Z[Z.src == "BT"].copy(); q["entry_ms"] = q.te.astype("int64"); J = q.merge(b.drop(columns=[c for c in POST if c in b]), on=["pair", "entry_ms"], how="left", suffixes=("", "_b")).merge(b[["pair", "entry_ms", "spike_ms"]], on=["pair", "entry_ms"], how="left"); tp = np.array([x[2] == "TP" for x in J.TODAY])
ex = [c for c in J.columns if c.startswith("run") and "24h" in c and any(k in c for k in ("run100", "run50")) and any(k in c for k in ("gb30@30", "gb50@30", "4atr", "8atr"))]; print("exits", len(ex))
feats = [c for c in b.columns if c not in POST + ("pair", "entry_ms") and pd.to_numeric(J[c], errors="coerce").notna().mean() > .8 and pd.to_numeric(J[c], errors="coerce").nunique() > 3]
T = J[tp].reset_index(drop=True); med = {c: (pd.to_numeric(T[c], errors="coerce"), pd.to_numeric(T[c], errors="coerce").median()) for c in feats}
M, nm = [], []
for a, c in itertools.combinations(med, 2):
    va, vc = med[a][0], med[c][0]
    for x, y in itertools.product((1, 0), (1, 0)):
        m = ((va > med[a][1]) if x else (va <= med[a][1])) & ((vc > med[c][1]) if y else (vc <= med[c][1]))
        if m.sum() >= 15: M.append(m.values.astype(float)); nm.append((a, x, c, y))
M = np.array(M); n = M.sum(1)
D = np.stack([T[c].str[0].astype(float) - T.TODAY.str[0].astype(float) for c in ex], 1)
W = np.clip(D, -99, 60)          # winsorised at +60: one BR / ZEREBRO cannot make a cell
def stat(X): s = M @ X; mu = s / n[:, None]; v = (M @ X**2) / n[:, None] - mu**2; return mu / np.sqrt(np.maximum(v, .5) / n[:, None])
for lb, X in (("raw Δ", D), ("winsorised +60", W)):
    o = stat(X); nul = np.array([stat(X[rng.permutation(len(X))]).max() for _ in range(1000)]); i, j = np.unravel_index(np.argsort(-o, axis=None)[:5], o.shape); print(lb, "tests", o.size)
    for a, c in zip(i, j): print("  ", nm[a], ex[c], "N", int(n[a]), "mean Δ", round((M[a] @ X[:, c]) / n[a], 2), "t", round(o[a, c], 2), "family p", round((nul >= o[a, c]).mean(), 3))
    k = [a for a, q_ in enumerate(nm) if {q_[0], q_[2]} == {"flat14", "btc_1d_ema50_200"} and dict(((q_[0], q_[1]), (q_[2], q_[3]))) == {"flat14": 1, "btc_1d_ema50_200": 0}][0]; c = int(o[k].argmax()); print("  ZONE best exit", ex[c], round((M[k] @ X[:, c]) / n[k], 2), "t", round(o[k, c], 2), "family p", round((nul >= o[k, c]).mean(), 3))
F0, G0 = med["flat14"][1], med["btc_1d_ema50_200"][1]; print("cuts flat14", F0, "btc gap", G0)
def rng14(p, t):
    x = api(f"/fapi/v1/klines?symbol={p}&interval=1h&startTime={t - 14 * 24 * H}&endTime={t - 1}&limit=400"); time.sleep(.15)
    return (max(float(k[2]) for k in x) / min(float(k[3]) for k in x) - 1) * 100 if x and len(x) > 200 else np.nan
smp = J[tp & J.flat14.notna().values].sample(25, random_state=1); par = pd.DataFrame(dict(f=smp.flat14.values, spike=[rng14(p, int(s)) for p, s in zip(smp.pair, smp.spike_ms)], ent=[rng14(p, int(s)) for p, s in zip(smp.pair, smp.entry_ms)])); print("flat14 parity corr", par.corr().round(2).f.to_dict(), "median abs diff", (par.spike - par.f).abs().median(), (par.ent - par.f).abs().median()); print(par.head(8).round(1).to_string())
k = api("/fapi/v1/klines?symbol=BTCUSDT&interval=1d&limit=1500"); bd = pd.DataFrame([(int(x[0]), float(x[4])) for x in k], columns=["t", "c"]); bd["gap"] = (bd.c.ewm(span=50, adjust=False).mean() / bd.c.ewm(span=200, adjust=False).mean() - 1) * 100; gap = lambda t: bd.gap[bd.t + 24 * H <= t].iloc[-1]
JJ = J[J.btc_1d_ema50_200.notna()]; g2 = np.array([gap(t) for t in JJ.te]); print("btc gap parity corr", np.corrcoef(g2, JJ.btc_1d_ema50_200)[0, 1], "median abs diff", np.median(abs(g2 - JJ.btc_1d_ema50_200)))
use = "spike" if (par.spike - par.f).abs().median() < (par.ent - par.f).abs().median() else "ent"
X = Z[Z.src != "BT"].copy(); X["f14"] = [rng14(p, int(t)) for p, t in zip(X.pair, X.te)]; X["gap"] = [gap(int(t)) for t in X.te]; X["zone"] = (X.f14 > F0) & (X.gap <= G0); X["gaplow"] = X.gap <= G0
tpx = np.array([x[2] == "TP" for x in X.TODAY]); e = X[X.pair == "EVAAUSDT"].iloc[-1]; print("EVAA 11-29 flat14", round(e.f14, 1), "gap", round(e.gap, 2), "zone", e.zone); print("real gap by batch", X.groupby("src").gap.agg(["min", "max"]).round(1).to_dict())
for lb, m in (("kept", X.kept.values), ("all 65", np.ones(len(X), bool))):
    for zl, zm in (("zone", X.zone.values), ("wide 14d range only", (X.f14 > F0).values), ("rest", ~X.zone.values)):
        s = X[m & zm]; h = s[[x[2] == "TP" for x in s.TODAY]]
        if len(s): print(lb, zl, "fills", len(s), "TP hits", len(h), "≥ +20", int((s.MFE >= 20).sum()), {c: round((s[c].str[0] - s.TODAY.str[0]).mean(), 2) for c in ("run100 stop+0.2 gb30@30 24h", "run100 stop-4 gb50@30 24h", "run100 stop+3 gb50@30 24h", "run100 stop+5 4atr 24h")})
