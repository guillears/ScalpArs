#!/usr/bin/env python3
"""EXH losers 12-05 → 12-09: macro vs pair, theory first (frozen in reports/BATCH28_REBOUND_PREREG_2026-12-09.md Part 2). Research only."""
import json, os, time, urllib.request
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
cf = os.path.join(OUT, "btc_funding_2024.pkl")
if not os.path.exists(cf):
    rows, s = [], int(pd.Timestamp("2024-01-01").value // 10**6)
    while True:
        with urllib.request.urlopen(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol=BTCUSDT&startTime={s}&limit=1000", timeout=90) as r:
            d = json.loads(r.read())
        if not d: break
        rows += d; s = int(d[-1]["fundingTime"]) + 1
        if len(d) < 1000: break
    pd.DataFrame([[int(x["fundingTime"]), float(x["fundingRate"])] for x in rows], columns=["t", "r"]).to_pickle(cf)
F = pd.read_pickle(cf).sort_values("t"); ft, fr = F.t.values, F.r.values
b = pd.read_pickle(os.path.join(OUT, "btc_1h_2024hl.pkl")).drop_duplicates("t").set_index("t").sort_index()
b["e13"], b["e50"] = ema(b.c, 13), ema(b.c, 50)
d = pd.read_pickle(os.path.join(OUT, "btc_1d_2023.pkl")).drop_duplicates("t").set_index("t").sort_index(); d["dd30"] = (d.c / d.h.rolling(30).max() - 1) * 100
t = b.index.values
def feats(te):
    te = np.asarray(te, dtype="int64")
    i = np.clip(np.searchsorted(t, (te // 3_600_000) * 3_600_000 - 3_600_000, side="right") - 1, 0, len(t) - 1)
    j = np.clip(np.searchsorted(d.index.values, (te // 86_400_000) * 86_400_000 - 86_400_000, side="right") - 1, 0, len(d) - 1)
    k = np.clip(np.searchsorted(ft, te, side="right") - 1, 0, len(ft) - 1)
    return pd.DataFrame(dict(M1=fr[k] < 0, M2=(d.dd30.values[j] <= -20) & (b.e13.values[i] > b.e50.values[i]), btc_fund=fr[k], btc_dd30=d.dd30.values[j]))
# ---- descriptive: B28 EXH fills, 12-05 13:00 → vs the rest
T = pd.read_csv(os.path.join(OUT, "today_stack.csv")); T = T[T.blk.isna() & (T.s == "EXHAUSTION_SHORT")].copy(); T["op"] = pd.to_datetime(T.op, format="mixed")
o = pd.read_csv(os.path.join(R, "reports", "BASELINE28_batch1117-1209_orders.csv"), low_memory=False); o["op"] = pd.to_datetime(o.opened_at.str[:19])
K = T[["pair", "op", "net"]].merge(o, on=["pair", "op"], how="left").reset_index(drop=True)
K = pd.concat([K, feats([x.value // 10**6 for x in K.op])], axis=1)
K["late"] = K.op >= "2026-12-05 13:00"
num = lambda c: pd.to_numeric(K[c], errors="coerce")
K["P1"] = num("entry_funding_rate") < 0
desc = []
for lab, g in (("12-05 → 12-09", K[K.late]), ("  …losers", K[K.late & (K.net <= 0)]), ("  …winners", K[K.late & (K.net > 0)]), ("11-18 → 12-05", K[~K.late])):
    desc.append(dict(group=lab, N=len(g), WR=f"{(g.net > 0).mean():.0%}" if len(g) else "–", avg=round(g.net.mean(), 2),
                     M1_share=f"{g.M1.mean():.0%}", M2_share=f"{g.M2.mean():.0%}", P1_share=f"{g.P1.mean():.0%}",
                     btc_fund_med=f"{g.btc_fund.median() * 100:+.4f}", coin_fund_med=f"{pd.to_numeric(g.entry_funding_rate, errors='coerce').median() * 100:+.4f}",
                     oi_vol_med=round(pd.to_numeric(g.entry_exh_oi_vol, errors="coerce").median(), 3), bear_med=round(pd.to_numeric(g.entry_bear_pct, errors="coerce").median(), 1),
                     hours_med=round(pd.to_numeric(g.entry_frenzy_hours, errors="coerce").median(), 1), ret1h_med=round(pd.to_numeric(g.entry_exh_ret_1h_pct, errors="coerce").median(), 2),
                     peak_med=round(pd.to_numeric(g.peak_pnl, errors="coerce").median(), 2)))
pd.set_option("display.width", 260); print(pd.DataFrame(desc).to_string(index=False))
print("\nB28 EXH by candidate (all 50):", {c: (f"zone {int(K[c].sum())} · {(K.net[K[c]] > 0).mean():.0%} · {K.net[K[c]].mean():+.2f}", f"rest {(K.net[~K[c]] > 0).mean():.0%} · {K.net[~K[c]].mean():+.2f}") for c in ("M1", "M2", "P1")})
# ---- backtests
E = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "runner_bt_exh_1129.pkl"))
k = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False); k = k[k.net_LIVE.notna()]
jk = np.clip(np.searchsorted(d.index.values, (k.entry_ms.values // 86_400_000) * 86_400_000 - 86_400_000, side="right") - 1, 0, len(d) - 1)
k = k[~((d.dd30.values[jk] <= -20) & (pd.to_numeric(k.fund_last, errors="coerce").fillna(-1).values >= 0.00005 - 1e-12))]
rng = np.random.default_rng(1209)
st = lambda x: f"{len(x)} · {(x > 0).mean():.0%} · {x.mean():+.2f}" if len(x) else "0"
def ci(te, net, z, n=2000):
    day = te // 86_400_000; days = np.unique(day); ix = {x: np.where(day == x)[0] for x in days}; out = []
    for _ in range(n):
        s = np.concatenate([ix[x] for x in rng.choice(days, len(days))])
        if z[s].any() and (~z[s]).any(): out.append(net[s][z[s]].mean() - net[s][~z[s]].mean())
    return np.percentile(out, [5, 95]) if out else (np.nan, np.nan)
for name, te, net in (("EXH backtest", E.entry_ms.values, E.net.values), ("DIST backtest", k.entry_ms.values, k.net_LIVE.values)):
    te = np.asarray(te, dtype="int64"); net = np.asarray(net, float); X = feats(te)
    hl = pd.to_datetime(te, unit="ms"); hl = hl.year.astype(str) + "-H" + ((hl.month > 6) + 1).astype(str)
    for c in ("M1", "M2"):
        z = X[c].values; lo, hi = ci(te, net, z)
        zs = np.sort(te[z]); nw = int(1 + (np.diff(zs) > 6 * 3_600_000).sum()) if len(zs) else 0
        hs = " · ".join(f"{h} {st(net[z & (hl == h)])} vs {net[~z & (hl == h)].mean():+.2f}" for h in sorted(set(hl)) if (z & (hl == h)).sum() >= 3)
        print(f"\n{name} {c}: zone {st(net[z])} (~{nw} windows) vs rest {st(net[~z])} · Δ 90 % CI {lo:+.2f}…{hi:+.2f}\n   {hs}")
K.to_csv(os.path.join(OUT, "exh_macro_pair.csv"), index=False)
