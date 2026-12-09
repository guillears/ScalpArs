#!/usr/bin/env python3
"""Crash state (definition A: BTC ≥ 5 % under its 24 h high ∧ 1h close < EMA50) × a second, theory-chosen dimension — fixed before reading
(B28 review, operator "going back to the 2D"): S1 bear market (BTC daily EMA50 < EMA200) · S2 still falling (BTC 1h close < 1h EMA13) ·
S3 early (< 12 h since the crash state turned ON). Long sleeves: HT backtest 2025-26 (today's rules), WILLY backtest 2026 (old exit), real fills
(HT master + B28, WILLY master + B28, ENCORE B28). Per cell: N · WR · avg · windows (and windows net positive). Research only."""
import os
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
b = pd.read_pickle(os.path.join(OUT, "btc_1h_2025.pkl")).drop_duplicates("t").set_index("t").sort_index()
b["off24"] = (b.c / b.h.rolling(24).max() - 1) * 100; b["e50"] = ema(b.c, 50); b["e13"] = ema(b.c, 13); b["crash"] = (b.off24 <= -5) & (b.c < b.e50)
d = pd.read_pickle(os.path.join(OUT, "btc_1d_2023.pkl")).drop_duplicates("t").set_index("t").sort_index(); d["bear"] = ema(d.c, 50) < ema(d.c, 200)
t = b.index.values; on = b.crash.values
start = np.full(len(t), -1, dtype="int64"); cur = -1; prev = -10**18
for i, (ti, o) in enumerate(zip(t, on)):
    if o:
        if cur < 0 or ti - prev > 6 * 3_600_000: cur = ti
        start[i] = cur; prev = ti
def feats(te):
    te = np.asarray(te, dtype="int64"); i = np.clip(np.searchsorted(t, (te // 3_600_000) * 3_600_000 - 3_600_000, side="right") - 1, 0, len(t) - 1)
    j = np.clip(np.searchsorted(d.index.values, (te // 86_400_000) * 86_400_000 - 86_400_000, side="right") - 1, 0, len(d) - 1)
    return pd.DataFrame(dict(crash=on[i], win=start[i], S1=d.bear.values[j], S2=(b.c.values[i] < b.e13.values[i]), S3=((t[i] - start[i]) < 12 * 3_600_000)))
rows = []
A = pd.read_csv(os.path.join(R, "reports", "HT_FILTER_THEORY_AUDIT_2026-11-28.csv"), low_memory=False)
A = A[(A.cohort == "BACKTEST") & ~A.FS.astype(bool) & ~A.BU.astype(bool) & (pd.to_numeric(A.dip, errors="coerce").fillna(99) >= 0.7) & A.net.notna()]
rows.append(("HT backtest", A.te.values, A.net.values))
Y = pd.read_csv(os.path.join(R, "reports", "B19_WILLY_YR5_FULLA.csv"), low_memory=False); Y = Y[Y.pct.notna()]
rows.append(("WILLY backtest (old exit)", Y.te.values, Y.pct.values))
H = pd.read_csv(os.path.join(OUT, "ht_cohort.csv"), low_memory=False); H = H[H.blk.isna()]
rows.append(("HT real (master + B28)", [pd.Timestamp(x).value // 10**6 for x in H.op], H.net.values))
m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False)
wm = m[(m.entry_strategy == "FRENZY_WILLY") & m.stack_keep.astype(bool) & (m.era != "B28")]
T = pd.read_csv(os.path.join(OUT, "today_stack.csv")); T = T[T.blk.isna()]
wb = T[T.s == "FRENZY_WILLY"]; eb = T[T.s == "ENCORE_LONG"]
rows.append(("WILLY real (master + B28)", [pd.Timestamp(str(x)[:19]).value // 10**6 for x in wm.opened_at] + [pd.Timestamp(x).value // 10**6 for x in wb.op],
             np.r_[pd.to_numeric(wm.stack_pct, errors="coerce").values, wb.net.values]))
rows.append(("ENCORE real (B28)", [pd.Timestamp(x).value // 10**6 for x in eb.op], eb.net.values))
def cell(net, win):
    if not len(net): return "0"
    w = pd.Series(net).groupby(win).sum()
    return f"{len(net)} · {(net > 0).mean():.0%} · {net.mean():+.2f} · {len(w)} win ({int((w > 0).sum())} +)"
for name, te, net in rows:
    F = feats(te); net = np.asarray(net, float); c = F.crash.values
    print(f"\n{name}: all {len(net)} · avg {net.mean():+.2f} · in crash {cell(net[c], F.win.values[c])} · outside {len(net) - c.sum()} · {net[~c].mean():+.2f}")
    for s, lab in (("S1", ("bear market", "bull market")), ("S2", ("still falling (< EMA13)", "bouncing (> EMA13)")), ("S3", ("early (< 12 h)", "late (≥ 12 h)"))):
        z = c & F[s].values; r = c & ~F[s].values
        print(f"   {s}: {lab[0]:24s} {cell(net[z], F.win.values[z]):40s} | {lab[1]:22s} {cell(net[r], F.win.values[r])}")
