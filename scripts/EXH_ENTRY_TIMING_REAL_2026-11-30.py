#!/usr/bin/env python3
"""EXH_ENTRY_TIMING real-fill leg (2026-11-30, research only): batch EXH fills kept by today's filters, 1m path, today's exit (TP 7 / SL min(1.5 ATR, 6) / 24 h).
Early = price of the forming candle at 5 / 10 min when RSI14 (15m) <= 70 there, CONFIRMED fills only (look-ahead upper bound). Funding not charged (same for all)."""
import importlib.util, json, os, sys, time, urllib.request, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); s = importlib.util.spec_from_file_location("m", os.path.join(HERE, "EXH_ENTRY_TIMING_2026-11-30.py"))
M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
B = pd.read_csv(sys.argv[1], low_memory=False); B = B[(B.entry_strategy == "EXHAUSTION_SHORT") & (B.status == "CLOSED")].drop_duplicates(["opened_at", "pair"])
n0 = len(B); h = B.entry_frenzy_hours.astype(float); wide = B.entry_exh_universe == "WIDE"
blk = (~wide & ((h < .5) | (B.entry_bear_pct.astype(float) > 80))) | ((B.entry_exh_spot_share_chg.astype(float) > -.0366) & (B.entry_exh_oi_vol.astype(float) > .128))
B = B[~blk]; print("EXH closed", n0, "kept by today's filters", len(B))
def g(p, i, st, lim):
    u = f"https://fapi.binance.com/fapi/v1/klines?symbol={p}&interval={i}&startTime={st}&limit={lim}"; time.sleep(.25); return json.load(urllib.request.urlopen(u))
rows = []
for r in B.itertuples():
    T = int(pd.Timestamp(r.opened_at).value // 10**6); bar = T // 900000 * 900000
    k = np.array([[float(q) for q in z[:5]] for z in g(r.pair, "1m", T // 60000 * 60000, 1450)]); t = k[:, 0].astype("int64"); o, hh, l, c = k[:, 1:].T
    k15 = [z for z in g(r.pair, "15m", bar - 400 * 900000, 400)]; C = np.array([float(z[4]) for z in k15 if z[0] < bar - 900000])
    f = {z[0] + 300000: float(z[4]) for z in g(r.pair, "5m", bar - 900000, 3)}
    E0 = float(r.entry_price); atr = float(r.entry_exh_atr_pct); tick = M.S.tick_of(o, hh, l, c); w = lambda i, E, mk: M.walk(t, o, hh, l, c, i, E, atr, .1, tick, 1, mk)[0]
    o[0] = min(o[0], E0); d = dict(pair=r.pair, LIVE=w(1, E0, False))
    for nm, (x, win, _) in {k_: v for k_, v in M.LATER.items() if v and not v[2]}.items():
        e = np.searchsorted(t, T + win * 60000); ht = np.nonzero(hh[1:e] >= E0 * (1 + x / 100) + tick)[0] + 1; go = np.nonzero(l[1:e] <= E0 * .93)[0] + 1
        d[nm] = np.nan if not len(ht) or (len(go) and go[0] <= ht[0]) else w(int(ht[0]), E0 * (1 + x / 100), True)
    for m in (1, 2):
        px = f.get(bar - 900000 + m * 300000); R = M.TB.rsi(np.r_[C, px], 14)[-1]; d[f"E{m*5}_gain"] = (px / E0 - 1) * 100 if R <= 70 else np.nan
    rows.append(d)
D = pd.DataFrame(rows)
for nm in ("LIVE", "L1", "L2", "L3", "L2_4h", "L3_4h"):
    z = D[nm].dropna(); ms = D.LIVE[D[nm].isna()]; print(f"{nm:6s} {len(z)} fills {(z>0).mean()*100:.0f}% avg {z.mean():+.2f} sum {z.sum():+.1f} | missed {len(ms)}: LIVE there sum {ms.sum():+.1f}")
z = .5 * D.LIVE + .5 * D.L2.fillna(0); print(f"HALF2 {(z>0).mean()*100:.0f}% avg {z.mean():+.2f} sum {z.sum():+.1f}")
for q in ("E5_gain", "E10_gain"): v = D[q].dropna(); print(q, len(v), "of", len(D), f"mean {v.mean():+.2f} median {v.median():+.2f} better-than-fill {(v>0).mean()*100:.0f}%")
