#!/usr/bin/env python3
"""EXH × BTC short-term heat (PREREG Part 3): B1 BTC 5m RSI (last closed bar, the engine's RSI via entry_feature_factory) ≥ 60 at entry · B3 hours since
the spike < 6 — on the EXH backtest 2024–26 (today's exit + filters), with and without the crowded-short block. Research only."""
import json, os, sys, time, urllib.request
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
sys.path[:0] = [os.path.join(R, "scripts"), R]
c5 = os.path.join(OUT, "btc_5m_2024.pkl")
if not os.path.exists(c5):
    rows, s, end, n = [], int(pd.Timestamp("2024-05-01").value // 10**6), int(time.time() * 1000), 0
    while s < end:
        for k in range(4):
            try:
                with urllib.request.urlopen(f"https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=5m&startTime={s}&limit=1500", timeout=90) as r:
                    w = int(r.headers.get("X-MBX-USED-WEIGHT-1M") or 0); d = json.loads(r.read()); break
            except Exception:
                time.sleep(10)
        if not d: break
        rows += d; s = d[-1][0] + 300_000; n += 1
        if w > 900: time.sleep(40)
        if len(d) < 1500: break
    pd.DataFrame([[x[0], float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])] for x in rows], columns=["open_time", "o", "h", "l", "c", "vol"]).to_pickle(c5)
k = pd.read_pickle(c5).drop_duplicates("open_time").sort_values("open_time")
import entry_feature_factory as EF
kk = k.assign(t=pd.to_datetime(k.open_time, unit="ms")).set_index("t")[["o", "h", "l", "c", "vol"]]
rsi = EF._ind(kk).rsi                                   # the engine's RSI on 5m closes (index = bar open)
close_ms = (k.open_time.values + 300_000)
E = pd.read_pickle(os.path.join(OUT, "exh_crowded_2d.pkl")).reset_index(drop=True)
te = E.entry_ms.values.astype("int64"); i = np.searchsorted(close_ms, te, side="right") - 1           # last 5m bar closed at / before the entry
E["btc_rsi5"] = np.where(i >= 0, rsi.values[np.clip(i, 0, len(rsi) - 1)], np.nan)
E["crowd"] = E.btc_fund < 0
# parity: the engine's stamp vs this rebuild on the B28 fills
K = pd.read_csv(os.path.join(OUT, "exh_macro_pair.csv"), low_memory=False); kt = np.array([pd.Timestamp(x).value // 10**6 for x in K.op])
j = np.searchsorted(close_ms, kt, side="right") - 1; reb = rsi.values[j]
for c in ("entry_btc_rsi_prev", "entry_btc_rsi", "entry_btc_rsi_closed"):
    s = pd.to_numeric(K[c], errors="coerce"); print(f"parity {c}: corr {np.corrcoef(s[s.notna()], reb[s.notna()])[0, 1]:.3f} · median |Δ| {np.nanmedian(np.abs(s - reb)):.2f}")
rng = np.random.default_rng(1209); dix = {x: np.where(E.day.values == x)[0] for x in np.unique(E.day)}
def ci(z):
    days = np.array(list(dix)); out = []
    for _ in range(1500):
        s = np.concatenate([dix[x] for x in rng.choice(days, len(days))])
        if z[s].any() and (~z[s]).any(): out.append(E.net.values[s][z[s]].mean() - E.net.values[s][~z[s]].mean())
    return np.percentile(out, [5, 95])
st = lambda x: f"{len(x)} · {(x > 0).mean():.0%} · {x.mean():+.2f}"
X = 0.5 * 0.24375 * 5; DAYS = np.arange(E.day.min(), E.xday.max() + 1)
def dcr(g):
    r = (g.net * X / 100).groupby(g.xday).sum().reindex(DAYS).fillna(0); e = np.r_[1, (1 + r).cumprod()]
    return f"{(e[-1] ** (1 / len(DAYS)) - 1) * 100:+.3f} %/day · DD {(e / np.maximum.accumulate(e) - 1).min() * 100:.1f} %"
print(f"\nBTC 5m RSI coverage {E.btc_rsi5.notna().mean():.1%} · dose: " + " · ".join(f"{a}–{b}: {st(E.net[(E.btc_rsi5 >= a) & (E.btc_rsi5 < b)])}" for a, b in ((0, 40), (40, 50), (50, 55), (55, 60), (60, 65), (65, 70), (70, 101))))
for n, z in (("B1 BTC 5m RSI ≥ 60", (E.btc_rsi5 >= 60).values), ("B3 hours since spike < 6", (pd.to_numeric(E.hrs, errors="coerce") < 6).values)):
    lo, hi = ci(z)
    hs = " · ".join(f"{h} {st(E.net[z & (E.hl == h).values])} vs {E.net[~z & (E.hl == h).values].mean():+.2f}" for h in sorted(E.hl.unique()) if (z & (E.hl == h).values).sum() >= 3)
    zc = z & ~E.crowd.values
    print(f"\n{n}: zone {st(E.net[z])} vs rest {st(E.net[~z])} · Δ CI {lo:+.2f}…{hi:+.2f}\n   {hs}")
    print(f"   blocking it: {dcr(E[~z])} · with CROWDED too: {dcr(E[~z & ~E.crowd.values])} (CROWDED alone {dcr(E[~E.crowd.values])} · none {dcr(E)})")
    print(f"   inside the CROWDED-kept trades: zone {st(E.net[zc])} vs rest {E.net[~z & ~E.crowd.values].mean():+.2f}")
E[["pair", "entry_ms", "btc_rsi5"]].to_csv(os.path.join(OUT, "exh_btc_rsi5.csv"), index=False)
