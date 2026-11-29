#!/usr/bin/env python3
"""HT_CONT_2D_2026-11-29 — what separates good from bad re-entries (research only). Cases = rule ① (UP10, 4×ATR, SL 10) and ② (RECLAIM, 4×ATR, SL 6) of HT_CONT_2026-11-29: every backtest episode
(HT-kept and refused) + real fills. Every variable is known at the re-entry minute. 1D (median / terciles, both sides) and EVERY pair (median quadrants + tercile corners);
score = t of the zone's mean net (winsorised +60) vs the rest; family-wise p = max-t over every test, labels shuffled 1,000×. Survivors read on 2025 / 2026, kept / refused, then the real fills (never searched).
argv: folder of htcont.pkl. Blind spots: order book, liquidations (Route B only since 11-19), breadth, social / news, spot flow."""
import importlib, itertools, json, os, pickle, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; W = sys.argv[1]; sys.argv = [sys.argv[0], os.path.join(W, "ht65.pkl")]
HM = importlib.import_module("HT_MOONSHOT_2026-11-29"); C, MIN, HR, DAY, api = HM.C, HM.MIN, HM.HR, HM.DAY, HM.api; rng = np.random.default_rng(29)
X = pd.read_pickle(os.path.join(W, "htcont.pkl")); X = X[X.trg.isin(["UP10", "RECLAIM"])].copy(); F = os.path.join(W, "cont2d_feats.pkl")
btc1h = None


def px(p, i, a, b, l=1500):
    out, s = [], a
    while s < b:
        x = api(f"/fapi/v1/klines?symbol={p}&interval={i}&startTime={s}&endTime={b - 1}&limit={l}")
        if not x: break
        out += x; s = int(x[-1][0]) + 1
        if len(x) < l: break
    return np.array([[float(v) for v in q[:11]] for q in out]) if out else np.zeros((0, 11))


def feats(r):
    p, te, q = r["pair"], int(r["te"]), int(r["ent_t"]); f = {}
    try:
        h = px(p, "1h", q - 14 * DAY - HR, q - 1); m = px(p, "1m", q - 6 * HR, q); hh = h[h[:, 0] + HR <= q]
        if len(m) < 200 or len(hh) < 100: return None
        c = m[-1, 4]; qv = m[:, 7]; tb = m[:, 10]
        for n in (5, 15, 60, 240): f[f"ret{n}m"] = (c / m[-n - 1, 4] - 1) * 100
        f["vol5_60"] = qv[-5:].sum() / 5 / max(qv[-60:].sum() / 60, 1e-9); f["vol60_360"] = qv[-60:].sum() / 60 / max(qv.sum() / len(qv), 1e-9); f["taker15"] = tb[-15:].sum() / max(qv[-15:].sum(), 1e-9); f["taker60"] = tb[-60:].sum() / max(qv[-60:].sum(), 1e-9)
        f["usd60"] = np.log10(max(qv[-60:].sum(), 1)); f["usd_5m"] = np.log10(max(qv[-5:].sum(), 1)); f["pos6h"] = (c - m[:, 3].min()) / max(m[:, 2].max() - m[:, 3].min(), 1e-12); f["range6h"] = (m[:, 2].max() / m[:, 3].min() - 1) * 100
        f["upwick5"] = (m[-5:, 2].max() - c) / max(m[-5:, 2].max() - m[-5:, 3].min(), 1e-12); f["atr15"] = r["atr"]
        f["ret24h"] = (c / hh[-25, 4] - 1) * 100; f["ret72h"] = (c / hh[-73, 4] - 1) * 100; f["range14d"] = (hh[:, 2].max() / hh[:, 3].min() - 1) * 100; f["off14hi"] = (c / hh[:, 2].max() - 1) * 100; f["off14lo"] = (c / hh[:, 3].min() - 1) * 100
        f["vol24_vs7d"] = hh[-24:, 7].sum() / max(hh[-168:, 7].sum() / 7, 1e-9); f["usd24"] = np.log10(max(hh[-24:, 7].sum(), 1)); f["hour"] = (q % DAY) // HR
        f["min_ht_to_reentry"] = (q - te) / MIN; f["min_tp_to_reentry"] = r["q_after"]; f["dip_below_entry"] = r["dip"]; f["above_ht"] = r["up"]
        ft, fr = C.funding(p)
        if len(ft): k = np.searchsorted(ft, q) - 1; f["funding"] = fr[k] * 100 if k >= 0 else np.nan
    except Exception: return None
    f.update(r["mk"](q) if callable(r.get("mk")) else {}); return f


def oi(p, q):
    """vision metrics (5m): OI change 1h / 4h, top-trader position L/S, taker L/S — cached by the store."""
    try:
        for ds in C.days_of(q - DAY, q): C.fetch_mday(p, ds)
        T, O, TP, TL = [], [], [], []
        for ds in C.days_of(q - DAY, q):
            z = np.load(os.path.join(C.MET, p, ds + ".npz")); T += list(z["t"]); O += list(z["oi"]) if "oi" in z else []; TP += list(z["top_pos"]) if "top_pos" in z else []; TL += list(z["taker_ls"]) if "taker_ls" in z else []
        T = np.array(T); k = np.searchsorted(T, q - 5 * MIN) - 1
        if k < 60 or len(O) != len(T): return {}
        return dict(oi_1h=(O[k] / O[k - 12] - 1) * 100, oi_4h=(O[k] / O[k - 48] - 1) * 100, oi_to_vol=np.log10(max(O[k], 1)), toppos=TP[k], toppos_4h=TP[k] - TP[k - 48], takerls=TL[k])
    except Exception: return {}


def build():
    k = px("BTCUSDT", "1h", int(X.te.min()) - 40 * DAY, int(X.ent_t.max()) + HR); t = k[:, 0] + HR; c = k[:, 4]; d = px("BTCUSDT", "1d", int(X.te.min()) - 400 * DAY, int(X.ent_t.max()) + DAY); dt = d[:, 0] + DAY; dc = pd.Series(d[:, 4]); gap = (dc.ewm(span=50, adjust=False).mean() / dc.ewm(span=200, adjust=False).mean() - 1).values * 100
    def mk(q):
        i = np.searchsorted(t, q, "right") - 1; j = np.searchsorted(dt, q, "right") - 1; hi = k[max(i - 719, 0):i + 1, 2].max(); g = k[max(i - 23, 0):i + 1]
        return dict(btc_1h=(c[i] / c[i - 1] - 1) * 100, btc_4h=(c[i] / c[i - 4] - 1) * 100, btc_24h=(c[i] / c[i - 24] - 1) * 100, btc_72h=(c[i] / c[i - 72] - 1) * 100, btc_gap1d=gap[j], btc_off30=(c[i] / hi - 1) * 100, btc_rng24=(g[:, 2].max() / g[:, 3].min() - 1) * 100)
    rows = []
    for r in X.to_dict("records"): rows.append({**{z: r[z] for z in ("src", "pair", "te", "trg", "ent_t", "up")}, "q_after": np.nan, "dip": np.nan, "atr": np.nan, "mk": mk})
    fe = feats
    with ThreadPoolExecutor(4) as ex: G = list(ex.map(lambda a: (time.sleep(.1), fe(a))[1], rows))
    with ThreadPoolExecutor(10) as ex: O = list(ex.map(lambda a: oi(a["pair"], int(a["ent_t"])), rows))
    out = pd.DataFrame([{**(g or {}), **o} for g, o in zip(G, O)]); out["ok"] = [g is not None for g in G]; out.index = X.index; out.to_pickle(F); return out


def screen(tr, ex):
    m = X.trg == tr; D = X[m]; y = D[ex].str[0].astype(float).clip(upper=60).values; raw = D[ex].str[0].astype(float).values; V = FE.loc[D.index]; bt = (D.src != "REAL").values; y26 = (D.te >= pd.Timestamp("2026-01-01").value // 10**6).values; ps = (D.src == "PASS").values
    yb = y[bt]; n = bt.sum(); cols = [c for c in V.columns if c not in ("ok", "above_ht") and V.loc[D.index[bt], c].notna().mean() > .7 and V.loc[D.index[bt], c].nunique() > 4]; VV = {c: pd.to_numeric(V[c], errors="coerce").values for c in cols}; Mx, nm = [], []
    qs = {c: np.nanquantile(VV[c][bt], [1 / 3, .5, 2 / 3]) for c in cols}; cut = lambda c, i, s: (VV[c] > qs[c][i]) if s else (VV[c] <= qs[c][i])
    for c in cols:
        for i in range(3):
            for s in (0, 1): Mx.append(cut(c, i, s)); nm.append(f"{c} {'>' if s else '≤'} {qs[c][i]:.4g}")
    n1 = len(Mx)
    for a, b in itertools.combinations(cols, 2):
        for s, u in itertools.product((0, 1), (0, 1)): Mx.append(cut(a, 1, s) & cut(b, 1, u)); nm.append(f"{a} {'>' if s else '≤'} {qs[a][1]:.4g}  &  {b} {'>' if u else '≤'} {qs[b][1]:.4g}")
        for s, u in itertools.product((0, 1), (0, 1)): Mx.append(cut(a, 2 if s else 0, s) & cut(b, 2 if u else 0, u)); nm.append(f"{a} {'>' if s else '≤'} {qs[a][2 if s else 0]:.4g}  &  {b} {'>' if u else '≤'} {qs[b][2 if u else 0]:.4g} [terc]")
    Mx = np.array(Mx); Mb = Mx[:, bt].astype(float); nn = Mb.sum(1); keep = (nn >= 25) & (nn <= n - 25); sd = yb.std()
    def tt(v): s = Mb @ v; return (s / nn - (v.sum() - s) / (n - nn)) / (v.std() * np.sqrt(1 / nn + 1 / (n - nn)))
    o = np.where(keep, tt(yb), 0); nul = np.array([np.where(keep, tt(rng.permutation(yb)), 0) for _ in range(1000)]); mxh, mxl = nul.max(1), nul.min(1); print(f"\n===== {tr} {ex}: backtest {n} ({(yb > 0).mean():.0%} wins, {yb.mean():+.2f} winsorised, {raw[bt].mean():+.2f} raw) · {len(cols)} variables · tests {int(keep[:n1].sum())} 1D + {int(keep[n1:].sum())} 2D")
    for lab, idx, sg in (("BEST zones", np.argsort(-o)[:12], 1), ("WORST zones", np.argsort(o)[:12], -1)):
        print(lab)
        for i in idx:
            z = Mx[i]; a = z & bt; rl = z & ~bt; rr = ~z & ~bt; f = lambda mm: f"{mm.sum()}·{raw[mm].mean():+.1f}" if mm.any() else "0"
            fp = (mxh >= o[i]).mean() if sg > 0 else (mxl <= o[i]).mean(); print(f"  {nm[i][:92]:92s} t {o[i]:+.2f} fam p {fp:.3f} | zone {a.sum()} {(raw[a] > 0).mean():.0%} {raw[a].mean():+.2f} (wo3 {np.sort(raw[a])[:-3].mean():+.2f}) rest {raw[bt & ~z].mean():+.2f} | 25 {f(a & ~y26)} 26 {f(a & y26)} | kept {f(a & ps)} refused {f(a & ~ps)} | REAL in {f(rl)} out {f(rr)}")
    i1 = np.argsort(-o[:n1])[:5]; print("best 1D", [(nm[i], round(o[i], 2)) for i in i1], "| worst 1D", [(nm[i], round(o[i], 2)) for i in np.argsort(o[:n1])[:5]])


FE = pd.read_pickle(F) if os.path.exists(F) else build(); print("features", FE.shape, "ok", FE.ok.mean(), "coverage", FE.notna().mean().round(2).sort_values().head(12).to_dict())
for tr, ex in (("UP10", "4atr/SL10"), ("RECLAIM", "4atr/SL6"), ("UP10", "TP6/SL6")): screen(tr, ex)
