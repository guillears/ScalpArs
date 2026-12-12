#!/usr/bin/env python3
"""DIST low-5m-RSI (≤ 60.3) deeper quant read (operator 12-12: "the possible block of 9 loosers is STRONG … i will still suggest a deeper
quant analysis"). Research only, DECISION_LOG 742. NEW vs DL 736–739: ① the path of the 9 batch losers (entry vs exit cause) · ② RSI
SPEED into the entry (5m RSI 3 bars before − at entry, rebuilt from futures 1m) · ③ the cohort's OWN recent results as a regime switch:
block a low-RSI signal when ≥ k of the last 5 CLOSED low-RSI fills lost (k = 3 / 4 / 5 shown, none picked) — measurable live ·
④ how unusual 9 / 9 is when fills cluster by day (day-block resampling of the history's low-RSI fills, sequences of 9 consecutive).
Backtest = 1,493 kept DIST fills (today's stack), outcome net_LIVE, exit time = LIVE_x. Batch = 18 today's-filter fills (booked).
Usage: venv/bin/python -I scripts/DIST_LOWRSI_DEEP_2026-12-12.py"""
import os, sys
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(R, "scripts"), R):
    p in sys.path or sys.path.insert(0, p)
CUT, DAY, M = 60.3, 86_400_000, 60_000
X = 0.5 * 0.24375 * 5
rng = np.random.default_rng(742)


def rsi_series(close):
    d = np.diff(close); up = pd.Series(np.clip(d, 0, None)).ewm(alpha=1 / 14, adjust=False).mean().values
    dn = pd.Series(np.clip(-d, 0, None)).ewm(alpha=1 / 14, adjust=False).mean().values
    return np.r_[np.nan, 100 - 100 / (1 + up / np.maximum(dn, 1e-12))]


def rsi_speed(t, c, te):
    """5m RSI at the last closed 5m bar before te minus 3 bars earlier (positive = fell). t / c = 1m arrays."""
    s = pd.Series(c, index=pd.to_datetime(t, unit="ms")); s = s[s.index < pd.to_datetime(te // 300000 * 300000, unit="ms")]
    k = s.resample("5min").last().dropna().values
    if len(k) < 40:
        return np.nan
    r = rsi_series(k); return r[-4] - r[-1]


def dcr(day, pct):
    r = pd.Series(np.asarray(pct, float) * X / 100).groupby(pd.to_datetime(pd.Series(day).values).normalize()).sum()
    days = pd.date_range(r.index.min(), r.index.max()); eq = np.cumprod([1 + r.get(x, 0.0) for x in days])
    return (eq[-1] ** (1 / len(days)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1, eq])[1:] - 1).min() * 100


def main():
    T = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False,
                    usecols=["pair", "entry_ms", "rsi5", "net_LIVE", "LIVE_x", "reach", "atr15_pct"])
    k = pd.read_csv(os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data", "dist_backtest.csv"))[["pair", "entry_ms"]]
    B = k.merge(T, on=["pair", "entry_ms"]).sort_values("entry_ms").reset_index(drop=True)
    B["d"] = pd.to_datetime(B.entry_ms, unit="ms"); B["xt"] = B.LIVE_x.fillna(B.entry_ms + DAY); B["low"] = B.rsi5 <= CUT
    c = pd.read_csv(os.path.join(R, "reports", "EXH_DIST_WL_1212_2026-12-12_data", "cohort.csv")); b = c[c.sleeve == "DIST"].copy()
    b["low"] = b.entry_rsi <= CUT; b = b.sort_values("opened_at")
    L = []
    # ① path of the 9 batch low-RSI fills (peak_pnl = best % before the close, booked tracker)
    g = b[b.low]
    L.append("## ① Path of the batch low-RSI fills (booked tracker)")
    L.append(f"  9 fills: reached ≥ +1 % first {int((g.peak_pnl >= 1).sum())} · ≥ +2 % {int((g.peak_pnl >= 2).sum())} · ≥ +4 % {int((g.peak_pnl >= 4).sum())} · "
             f"median best +{g.peak_pnl.median():.2f} % · never worked (< +1 %) {int((g.peak_pnl < 1).sum())}")
    hl = B[B.low]
    L.append(f"  history low-RSI: reach ≥ +1 % {np.mean(hl.reach >= 1) * 100:.0f} % · ≥ +4 % {np.mean(hl.reach >= 4) * 100:.0f} % "
             f"(batch {np.mean(g.peak_pnl >= 1) * 100:.0f} % / {np.mean(g.peak_pnl >= 4) * 100:.0f} %)")
    # ② RSI speed
    import dist_exit_sim as DSIM
    import scout_dist_tp_shadow as DT, scout_long_stop4 as LS
    sp = []
    for r in B.itertuples():
        one, _ = DSIM.load1m(r.pair, [int(r.entry_ms) // DAY - 1, int(r.entry_ms) // DAY])
        if one is None:
            sp.append(np.nan); continue
        t, o, h, l, cl = one; m = (t >= r.entry_ms - 6 * 3_600_000) & (t < r.entry_ms)
        sp.append(rsi_speed(t[m], cl[m], int(r.entry_ms)))
    B["speed"] = sp
    now = int(pd.Timestamp.now("UTC").value // 10**6); bud = LS.Budget(); bs = []
    for r in b.itertuples():
        te = int((pd.Timestamp(r.opened_at) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1))
        bars = [q for q in (DT.fetch_bars(r.pair, te - 6 * 3_600_000, now, bud) or []) if q[0] < te]
        bs.append(rsi_speed(np.array([q[0] for q in bars]), np.array([q[4] for q in bars]), te) if bars else np.nan)
    b["speed"] = bs
    L.append("\n## ② RSI speed into the entry (5m RSI 3 bars before − at entry; larger = faster fall)")
    q = B[B.low].speed.quantile([1 / 3, 2 / 3]).round(1).tolist()
    L.append(f"  history low-RSI terciles {q} · read {B.speed.notna().sum()} / {len(B)}")
    for nm, f in (("fast (upper tercile)", lambda s: s > q[1]), ("slow (lower tercile)", lambda s: s <= q[0])):
        zh = B.low & f(B.speed); zb = b.low & f(b.speed)
        L.append(f"  {nm}: history {int(zh.sum())} · {(B[zh].net_LIVE > 0).mean() * 100:.0f}% · {B[zh].net_LIVE.mean():+.2f} vs other low-RSI "
                 f"{B[B.low & ~f(B.speed)].net_LIVE.mean():+.2f} · batch {int(zb.sum())} · {b[zb].pnl_percentage.mean():+.2f}")
    # ③ own-results regime switch
    L.append("\n## ③ Block a low-RSI signal when ≥ k of the last 5 CLOSED low-RSI fills lost (live-measurable)")
    def switch(df, pnl, te, xt, kk):
        lo = df[df.low]; out = np.zeros(len(df), bool)
        for i, r in df.iterrows():
            if not r.low:
                continue
            prev = lo[(lo[xt] <= r[te])].tail(5)
            out[df.index.get_loc(i)] = len(prev) == 5 and (prev[pnl] <= 0).sum() >= kk
        return out
    b["te"] = (pd.to_datetime(b.opened_at) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    b["xt"] = (pd.to_datetime(b.closed_at, format="mixed") - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    b = b.reset_index(drop=True)
    for kk in (3, 4, 5):
        zh = switch(B, "net_LIVE", "entry_ms", "xt", kk); zb = switch(b, "pnl_percentage", "te", "xt", kk)
        d0, m0 = dcr(B.d, B.net_LIVE); d1, m1 = dcr(B.d[~zh], B.net_LIVE[~zh])
        hy = B.assign(z=zh, hl=B.d.dt.year.astype(str) + "-H" + np.where(B.d.dt.month <= 6, "1", "2")).groupby("hl").apply(
            lambda g_: g_[g_.z].net_LIVE.mean() if g_.z.any() else np.nan)
        L.append(f"  k = {kk}: history blocks {int(zh.sum())} · {(B[zh].net_LIVE > 0).mean() * 100:.0f}% · {B[zh].net_LIVE.mean():+.2f} "
                 f"(other low-RSI {B[B.low & ~zh].net_LIVE.mean():+.2f}) · total {B.net_LIVE.sum():+.0f} → {B[~zh].net_LIVE.sum():+.0f} · "
                 f"DCR {d0:+.3f} → {d1:+.3f} · max DD {m0:.1f} → {m1:.1f} · blocked avg by half-year {hy.round(2).dropna().to_dict()} | "
                 f"batch blocks {int(zb.sum())} · {b[zb].pnl_percentage.mean() if zb.any() else float('nan'):+.2f} (total {b.pnl_percentage.sum():+.1f} → {b[~zb].pnl_percentage.sum():+.1f})")
    # ④ how unusual is 9 / 9, day-clustered
    hl = B[B.low].copy(); hl["day"] = hl.d.dt.normalize()
    days = hl.day.drop_duplicates().values; byd = {d_: hl[hl.day == d_].net_LIVE.values for d_ in days}
    hits = 0; n = 20000
    for _ in range(n):
        seq = []
        while len(seq) < 9:
            seq.extend(byd[days[rng.integers(len(days))]])
        hits += all(x <= 0 for x in seq[:9])
    runs = (hl.net_LIVE <= 0).astype(int).values; best = cur = 0
    for v in runs:
        cur = cur + 1 if v else 0; best = max(best, cur)
    L.append(f"\n## ④ 9 / 9 losers: day-clustered resampling P = {hits / n:.4f} (iid 0.0026) · longest losing run of consecutive low-RSI fills in history: {best}")
    print("\n".join(L)); open(os.path.join(R, "reports", "DIST_LOWRSI_DEEP_2026-12-12.txt"), "w").write("\n".join(L))


if __name__ == "__main__":
    main()
