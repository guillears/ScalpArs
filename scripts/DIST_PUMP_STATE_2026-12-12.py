#!/usr/bin/env python3
"""DIST × how the market's recent PUMPS behaved (operator 12-12: "yes start with item 2, theory first"). Research only, DECISION_LOG 744.

THEORY (written before any outcome was read)
  DIST shorts the distribution of a pump (high-volume red 15m candle, top traders cutting longs, 1h RSI still ≥ 74). It earns only if the
  pump UNWINDS far (TP min(20 × ATR, 10 %)) before a 1.5 × ATR stop. How far pumps unwind is a property of the MARKET at the time: when
  dip buyers are active and money rotates between hot coins, pumps get bought back and hold; when the market is risk-off, they collapse.
  This batch: DIST trades reached +4 % only 44 % of the time (history 68 %) and 6 of 9 low-RSI losers went our way first, then were bought
  back — consistent with a "pumps hold" market. Measured ONLY from other coins' price action, known before the entry (never our own P&L):
   P1 MARKET PUMP RETRACE — median, over every FRENZY spike whose spike bar is in [T − 7 d, T) and whose 24 h follow-up window has CLOSED
      by T, of the drawdown from the post-spike peak (max high in [spike, spike + 6 h]) to the lowest low in the 24 h after that peak.
      SMALL retrace (pumps holding) → DIST WORSE.
   P2 THIS COIN'S PUMP RETRACE — the same, over the same coin's own earlier spikes in [T − 30 d, T) (≥ 1 needed, else unscored).
      SMALL retrace → WORSE.
   P3 PUMP HEAT — number of FRENZY spikes (all coins) with the spike bar in [T − 24 h, T). MANY → WORSE (rotation, dips bought).
  Cuts = DESIGN (< 2025-07) terciles of the kept DIST fills. Zones: P1 / P2 upper tercile (smallest drawdown = retrace closest to 0) ·
  P3 upper tercile. Read on ALL DIST and on the low-RSI subset (5m RSI ≤ 60, round): cell vs rest, DESIGN / HOLDOUT / half-years,
  90 % day-block CI of Δ; P1 / P3 are MARKET-wide → also counted in days. Pass = Δ < 0 in DESIGN and HOLDOUT with the HOLDOUT CI below 0,
  then the before → after (total %, DCR, max DD, equal-drawdown DCR) — the operator wants a MORE profitable bot, not a breakeven one.
DATA  spikes = reports/B29_DIST_PARITY_2026-12-11_data/allspk_ext.csv (10,290, through 12-11); 5m klines via frenzy_ta_build.load with the
  builder's sources + the DIST parity 5m tail (to 12-11); DIST backtest 1,493 kept (net_LIVE); batch 18 today's-filter fills (booked).
Usage: venv/bin/python -I scripts/DIST_PUMP_STATE_2026-12-12.py"""
import multiprocessing as mp
import os, sys
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(R, "scripts"), R):
    p in sys.path or sys.path.insert(0, p)
import unified_short_build as UB    # noqa: E402,F401  (patches TB sources like the builder)
import frenzy_ta_build as TB        # noqa: E402
TB.K5M_SRC.append(os.path.join(R, "reports", "B29_DIST_PARITY_2026-12-11_data", "k5m"))
H, DAY, X = 3_600_000, 86_400_000, 0.5 * 0.24375 * 5
OUT = os.path.join(R, "reports", "DIST_PUMP_STATE_2026-12-12_data"); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(744)


def _spike_stats(a):
    pair, rows = a
    x = TB.load(pair); out = []
    if x is None:
        return [(i, np.nan, np.nan) for i in rows.index]
    t, o, h, l, c = x[0], x[1], x[2], x[3], x[4]
    for i, r in rows.iterrows():
        s = int(r.spike_ms); a0 = np.searchsorted(t, s); a1 = np.searchsorted(t, s + 6 * H)
        if a1 - a0 < 60:
            out.append((i, np.nan, np.nan)); continue
        k = a0 + int(np.argmax(h[a0:a1])); pk, tp = h[k], int(t[k])
        b1 = np.searchsorted(t, tp + 24 * H)
        if b1 - k < 280:
            out.append((i, np.nan, np.nan)); continue
        out.append((i, (l[k + 1:b1].min() / pk - 1) * 100, tp + 24 * H))
    return out


def main():
    S = pd.read_csv(os.path.join(R, "reports", "B29_DIST_PARITY_2026-12-11_data", "allspk_ext.csv"))
    S = S.drop_duplicates(["pair", "spike_ms"]).reset_index(drop=True)
    f = os.path.join(OUT, "spikes_retrace.csv")
    if os.path.exists(f):
        S = pd.read_csv(f)
    else:
        res = []
        with mp.get_context("fork").Pool(6) as pool:
            for o in pool.imap_unordered(_spike_stats, [(p, g) for p, g in S.groupby("pair")], chunksize=4):
                res += o
        z = pd.DataFrame(res, columns=["i", "retrace", "known_ms"]).set_index("i")
        S = S.join(z); S.to_csv(f, index=False)
    S = S.sort_values("spike_ms").reset_index(drop=True)
    print(f"spikes {len(S)} · retrace read {S.retrace.notna().sum()} · median {S.retrace.median():.1f} %")
    sm, km, rt, sp = S.spike_ms.values, S.known_ms.values, S.retrace.values, S.pair.values

    def state(T, pair):
        m1 = (sm >= T - 7 * DAY) & (sm < T) & (km <= T) & ~np.isnan(rt)
        m2 = (sp == pair) & (sm >= T - 30 * DAY) & (sm < T) & (km <= T) & ~np.isnan(rt)
        return (np.median(rt[m1]) if m1.sum() >= 5 else np.nan, np.median(rt[m2]) if m2.any() else np.nan,
                int(((sm >= T - DAY) & (sm < T)).sum()))
    T_ = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False, usecols=["pair", "entry_ms", "rsi5", "net_LIVE"])
    k = pd.read_csv(os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data", "dist_backtest.csv"))[["pair", "entry_ms"]]
    B = k.merge(T_, on=["pair", "entry_ms"]).sort_values("entry_ms").reset_index(drop=True)
    B[["P1", "P2", "P3"]] = [state(int(t), p) for t, p in zip(B.entry_ms, B.pair)]
    B["d"] = pd.to_datetime(B.entry_ms, unit="ms"); B["day"] = B.d.dt.normalize()
    B["hl"] = B.d.dt.year.astype(str) + "-H" + np.where(B.d.dt.month <= 6, "1", "2")
    c = pd.read_csv(os.path.join(R, "reports", "EXH_DIST_WL_1212_2026-12-12_data", "cohort.csv")); b = c[c.sleeve == "DIST"].copy()
    b["Tms"] = (pd.to_datetime(b.opened_at) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    b[["P1", "P2", "P3"]] = [state(int(t), p) for t, p in zip(b.Tms, b.pair)]
    B.to_csv(os.path.join(OUT, "backtest_state.csv"), index=False); b.to_csv(os.path.join(OUT, "batch_state.csv"), index=False)
    D = B[B.d < "2025-07-01"]
    cuts = {v: D[v].quantile(2 / 3) for v in ("P1", "P2", "P3")}
    print("DESIGN upper-tercile cuts:", {k_: round(v, 2) for k_, v in cuts.items()},
          "| coverage backtest", {v: f"{B[v].notna().mean() * 100:.0f}%" for v in ("P1", "P2", "P3")},
          "| batch values P1", b.P1.round(1).tolist())
    rows = []
    for grp, Bg, bg in (("ALL DIST", B, b), ("RSI ≤ 60", B[B.rsi5 <= 60], b[b.entry_rsi <= 60])):
        for v, nm in (("P1", "market pumps holding (small retrace)"), ("P2", "this coin's pumps holding"), ("P3", "pump heat (many spikes 24 h)")):
            G = Bg[Bg[v].notna()]; z = (G[v] > cuts[v]).values; r = dict(group=grp, hyp=f"{v} {nm}")
            for era, m in (("DESIGN", (G.d < "2025-07-01").values), ("HOLDOUT", (G.d >= "2025-07-01").values)):
                cz, rz = G[m & z], G[m & ~z]
                uc, ur = cz.day.unique(), rz.day.unique()
                bs = [np.concatenate([cz.net_LIVE[cz.day == x].values for x in rng.choice(uc, len(uc))]).mean() -
                      np.concatenate([rz.net_LIVE[rz.day == x].values for x in rng.choice(ur, len(ur))]).mean() for _ in range(1500)] if len(uc) > 2 else [np.nan]
                r[era] = (f"{len(cz)} ({cz.day.nunique()} d) · {(cz.net_LIVE > 0).mean() * 100:.0f}% · {cz.net_LIVE.mean():+.2f} vs {rz.net_LIVE.mean():+.2f} · "
                          f"Δ CI {np.nanpercentile(bs, 5):+.2f} … {np.nanpercentile(bs, 95):+.2f}")
            hy = G.assign(z=z).groupby(["hl", "z"]).net_LIVE.agg(["size", "mean"]).unstack()
            ok = hy[(hy["size"][True] >= 5) & (hy["size"][False] >= 5)] if True in hy["size"] else hy.iloc[:0]
            r["halves_worse"] = f"{int((ok['mean'][True] < ok['mean'][False]).sum())} / {len(ok)}" if len(ok) else "–"
            g2 = bg[bg[v].notna()]; zb = (g2[v] > cuts[v]).values
            r["batch in / out"] = (f"{int(zb.sum())} · {g2[zb].pnl_percentage.mean():+.2f}" if zb.any() else "0") + \
                                  (f" / {int((~zb).sum())} · {g2[~zb].pnl_percentage.mean():+.2f}" if (~zb).any() else " / 0")
            rows.append(r)
    O = pd.DataFrame(rows); O.to_csv(os.path.join(R, "reports", "DIST_PUMP_STATE_2026-12-12.csv"), index=False)
    pd.set_option("display.width", 280); pd.set_option("display.max_colwidth", 90); print(O.to_string(index=False))


if __name__ == "__main__":
    main()
