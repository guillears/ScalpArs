#!/usr/bin/env python3
"""FLATBASE_LONGTREND_2026-11-29 — features of the trend LONGER than 14 days before the pump (PREREG beside). Step 1: klines + features → _data/feat.pkl. Research only."""
import os, sys, time, json, warnings
import numpy as np, pandas as pd, requests
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]
OUT = os.path.join(R, "reports", "FLATBASE_LONGTREND_2026-11-29_data"); os.makedirs(os.path.join(OUT, "k"), exist_ok=True); HR, DAY, B5 = 3_600_000, 86_400_000, 300_000
used = 0
def kl(pair, iv, end, n):
    global used
    f = os.path.join(OUT, "k", f"{pair}_{iv}_{end}.npy")
    if os.path.exists(f): return np.load(f)
    if used >= 1000: time.sleep(62 - time.time() % 60); used = 0
    r = requests.get("https://fapi.binance.com/fapi/v1/klines", params=dict(symbol=pair, interval=iv, endTime=int(end) - 1, limit=n), timeout=20)
    if r.status_code in (418, 429): raise SystemExit(f"Binance {r.status_code}")
    used = int(r.headers.get("X-MBX-USED-WEIGHT-1M", used + 5)); a = np.array([[float(v) for v in (q[0], q[1], q[2], q[3], q[4], q[6])] for q in r.json()]) if r.status_code == 200 else np.zeros((0, 6))
    np.save(f, a); time.sleep(.06); return a
def ema(x, n): return pd.Series(x).ewm(span=n, adjust=False).mean().values
def feats(pair, spike_ms, entry_ms, E, peak=None):
    base = int(spike_ms) - 5 * B5       # spike_ms is the ON bar's CLOSE, so this is close − 25 min (the live base bar is close − 30 min: 5 minutes, closed daily / 4 h bars only)
    o = {}
    D = kl(pair, "1d", spike_ms, 299); H = kl(pair, "4h", entry_ms, 499)
    if len(D) < 35 or len(H) < 60: return dict(n1d=len(D))
    d = D[D[:, 5] <= base]; c, h, l = d[:, 4], d[:, 2], d[:, 3]; n = len(c); o["n1d"] = n
    if n < 32: return o
    P0 = c[-1]
    for k in (30, 60, 90, 180): o[f"r{k}"] = (P0 / c[-k - 1] - 1) * 100 if n > k else np.nan
    e20, e50, e200 = ema(c, 20), ema(c, 50), ema(c, 200); bp = P0
    for k, e, mn in ((20, e20, 30), (50, e50, 50), (200, e200, 120)): o[f"d1_ema{k}"] = (bp / e[-1] - 1) * 100 if n >= mn else np.nan
    o["d1_s50"] = (e50[-1] / e50[-11] - 1) * 100 if n >= 60 else np.nan; o["d1_stack"] = float(np.sign(e20[-1] - e50[-1]) + np.sign(e50[-1] - e200[-1])) if n >= 120 else np.nan
    for k in (90, 180): o[f"dd{k}"] = (P0 / h[-k:].max() - 1) * 100 if n >= k * .8 else np.nan
    m = 60; y = np.log(c[-m:]); x = np.arange(len(y)); s, b = np.polyfit(x, y, 1); fit = s * x + b; o["reg60"] = (np.exp(s * 10) - 1) * 100 if n >= 55 else np.nan; o["r2_60"] = (1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()) * np.sign(s) if n >= 55 else np.nan
    if n >= 30: a1, a2, a3 = h[-30:-20].max(), h[-20:-10].max(), h[-10:].max(); o["lh"] = float(int(a2 < a1) + int(a3 < a2)); o["flat30"] = (c[-30:].max() / c[-30:].min() - 1) * 100; o["vol30"] = np.diff(np.log(c[-31:])).std() * 100
    # 12 h / 4 h before the pump
    hb = H[H[:, 5] <= base]; hc = hb[:, 4]
    if len(hc) >= 60:
        q = hb[(hb[:, 0] // (12 * HR)).argsort(kind="stable")]; g = pd.DataFrame(dict(k=hb[:, 0] // (12 * HR), c=hb[:, 4])).groupby("k").c.last().values; e12 = ema(g, 50); o["h12_ema50"] = (g[-1] / e12[-1] - 1) * 100 if len(g) >= 40 else np.nan; o["h12_s50"] = (e12[-1] / e12[-7] - 1) * 100 if len(g) >= 50 else np.nan
        e4, e42 = ema(hc, 50), ema(hc, 200); o["h4_ema50"] = (hc[-1] / e4[-1] - 1) * 100; o["h4_ema200"] = (hc[-1] / e42[-1] - 1) * 100 if len(hc) >= 150 else np.nan; o["h4_s50"] = (e4[-1] / e4[-7] - 1) * 100; o["h4_s200"] = (e42[-1] / e42[-19] - 1) * 100 if len(hc) >= 150 else np.nan
        # the break, read at the ENTRY (4h closes up to the entry, plus the entry price and the episode's peak)
        hx = H[(H[:, 0] > base - 4 * HR) & (H[:, 5] <= entry_ms)]; pk = max(float(hx[:, 2].max()) if len(hx) else 0., float(E)); o["e_vs_h4_200"] = (E / e42[-1] - 1) * 100 if len(hc) >= 150 else np.nan; o["e_vs_h12_50"] = (E / e12[-1] - 1) * 100 if len(g) >= 40 else np.nan
        o["pk_run"] = (pk / P0 - 1) * 100
        for nm, e in (("d1_50", e50), ("d1_200", e200)):
            ok = n >= (50 if nm == "d1_50" else 120); o[f"e_vs_{nm}"] = (E / e[-1] - 1) * 100 if ok else np.nan; o[f"pk_vs_{nm}"] = (pk / e[-1] - 1) * 100 if ok else np.nan
        for k in (30, 60, 90): hi = h[-k:].max() if n >= k * .8 else np.nan; o[f"e_vs_hi{k}"] = (E / hi - 1) * 100; o[f"pk_vs_hi{k}"] = (pk / hi - 1) * 100
        o["e_vs_reg60"] = (E / np.exp(s * 60 + b) - 1) * 100 if n >= 55 else np.nan
    return o


def main():
    w = pd.read_csv(os.path.join(R, "reports/OOS_REAL_FLATBASE_data/wl_features.csv"), low_memory=False); b = pd.read_csv(os.path.join(R, "reports/FLATBASE_NOPROGRESS_STOP_2026-11-27_data/base.csv")); b = b[b.src == "BT"]; nb = dict(zip(b.ep, b.net))
    rows = []
    for i, r in enumerate(w.itertuples()):
        sp = int(r.spike_ts); ent = int(r.cf_entry_t); kept = r.key in nb
        f = feats(r.pair, sp, ent, float(r.cf_entry_px)); rows.append(dict(src="KEPT" if kept else "REFUSED", pair=r.pair, te=ent, sp=sp, key=r.key, net=nb.get(r.key, r.X0_net), why=r.cf_today_why, E=r.cf_entry_px, **f))
        if i % 100 == 0: print(i, used, flush=True)
    X = pd.DataFrame(rows); print(X.src.value_counts().to_dict(), X.n1d.describe().round(0).to_dict()); X.to_pickle(os.path.join(OUT, "feat_bt.pkl"))
    import glob, scout_fb_net_tp_653 as FB
    o = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_*.csv"))) + [sys.argv[1]]], ignore_index=True); o = o[(o.entry_strategy == "FLATBASE_SHORT") & (o.status == "CLOSED")].drop_duplicates(["opened_at", "pair"], keep="last")
    kl_ = pd.read_csv(os.path.join(R, "reports/KEPT_LIST_FLATBASE_2026-11-21.csv")); kk = set((kl_[kl_.block == "MASTER"].k.str[:16] + kl_[kl_.block == "MASTER"].pair)); P = pd.read_csv(os.path.join(R, "reports/BATCH28_REVIEW_2026-11-27_data/before_after_1129_2058.csv")); P = P[P.s == "FLATBASE_SHORT"]; bk = set(P[P.blk.isna()].op + P[P.blk.isna()].pair); P["k"] = P.op + P.pair; bn = dict(zip(P.k, P.net))
    rr = []
    for r in o.to_dict("records"):
        te = int(pd.Timestamp(r["opened_at"]).value // 10**6); k = r["opened_at"][:16] + r["pair"]
        if pd.isna(r.get("entry_frenzy_spike_at")):
            q = [x for x in w[w.pair == r["pair"]].itertuples() if 0 < te - int(x.spike_ts) < 200 * HR]; sp = int(q[-1].spike_ts) if q else None
        else: sp = int(pd.Timestamp(r["entry_frenzy_spike_at"]).value // 10**6)
        if sp is None: rr.append(dict(src="REAL", pair=r["pair"], te=te, kept=k in kk or k in bk, nos=True)); continue
        try: z = FB.walk_fill(r["pair"], te // B5 * B5, float(r["entry_price"])); net = z["NTP_net"] if isinstance(z, dict) else np.nan; why = z.get("NTP_why") if isinstance(z, dict) else None
        except Exception as e: net, why = np.nan, repr(e)[:40]
        rr.append(dict(src="REAL", pair=r["pair"], te=te, sp=sp, kept=k in kk or k in bk, blk="master" if te < pd.Timestamp("2026-11-18").value // 10**6 else "batch", net=net if net == net else bn.get(k, np.nan), booked=r["pnl_percentage"], why=why, E=r["entry_price"], **feats(r["pair"], sp, te, float(r["entry_price"]))))
    Y = pd.DataFrame(rr); print(Y.groupby("kept").net.agg(["size", "count", "mean"])); print("no spike", Y.get("nos", pd.Series(dtype=float)).fillna(False).sum() if "nos" in Y else 0); Y.to_pickle(os.path.join(OUT, "feat_real.pkl"))


if __name__ == "__main__": main()
