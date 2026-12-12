#!/usr/bin/env python3
"""TP 4 % for DIST and EXH on today's filters (operator 12-12: "Study TP 4% for DIST and EXH … before and after, first in B28, then in
backtest"). Research only, no bot change. Re-uses the B29 machinery (DL 726):
EXH  real = B29_EXH_WL kept cohort (today's stack) restricted to B28 (opened ≤ 2026-12-09 12:29); walker of B29_EXH_TPSTATE (ticks 5 min
     then 1m, TP books X − 0.065, stop −SL − 0.19, 24 h close − 0.19, no funding) TP 7 (today) vs TP 4, like-for-like.
     backtest = bt_tp_state.csv (EXH 2024–26, today's exit + filters − CROWDED_SHORTS, 1m bars, 1,830 fills), same walker.
DIST real = B29_DIST_WL kept fills (DL 651 out) in B28; today = Exit B walk (TP min(20×ATR, 10) / SL min(1.5×ATR, 6) / 24 h);
     TP 4 = +4.05 trade-through before the stop within 24 h and 4 < own TP → +3.93, else today's walk.
     backtest = the 1,493 kept fills (today's stack) on 1m: TP 4 hit → 3.93, else the backtest's own net (funding of the replaced exit
     dropped → ≈ +0.1 bias toward TP 4; stop first on a bar touching both).
One size X = 0.5 × 0.24375 × 5; DCR = calendar-day compound (0 on no-fill days); backtest DCR uses the ENTRY day.
Usage: venv/bin/python -I scripts/TP4_EXH_DIST_2026-12-12.py"""
import importlib.util, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
for p in (HERE, R, os.path.join(HERE, "best_case")):
    p in sys.path or sys.path.insert(0, p)
X = 0.5 * 0.24375 * 5
B28_END = pd.Timestamp("2026-12-09 12:29")
OUT = os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data"); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(1212)

def _futures_only(QT):
    """(DL 732) the B29 tick cache falls back to SPOT 1s klines for fills older than the fapi aggTrades window (13 of 15 DIST B28 files) —
    spot prints are not our futures fills (KERNEL / SENT touched +4 % on spot, never on futures) → keep futures ticks only, else the
    walk starts on futures 1m bars from the minute after the fill."""
    _agg = QT.agg
    def agg(pair, t0, t1, E):
        import time as _t
        if not os.path.exists(os.path.join(QT.TICKS, f"{pair}_{t0}.csv")) and _t.time() * 1000 - t0 > 1.9 * 86_400_000:
            return pd.DataFrame(columns=["T", "lo", "hi", "src"])   # (review) old fill, no cache → no spot fetch to discard
        tk = _agg(pair, t0, t1, E)
        return tk[tk.src == "fut_ticks"].reset_index(drop=True) if len(tk) and "src" in tk else tk
    QT.agg = agg


def dcr(day, pct, d0, d1):
    r = pd.Series(np.asarray(pct, float) * X / 100).groupby(pd.to_datetime(pd.Series(day).values).normalize()).sum()
    days = pd.date_range(pd.Timestamp(d0).normalize(), pd.Timestamp(d1).normalize())
    g = np.prod([1 + r.get(d, 0.0) for d in days])
    return (g ** (1 / len(days)) - 1) * 100


def boot(dl, day, B=4000):
    dl = np.asarray(dl, float); day = pd.to_datetime(pd.Series(day).values).normalize()
    u = np.unique(day); idx = [np.where(day == d)[0] for d in u]
    s = np.array([dl[i].sum() for i in idx]); n = np.array([len(i) for i in idx])
    m = []
    for _ in range(B):
        k = rng.integers(0, len(u), len(u)); m.append(s[k].sum() / n[k].sum())
    return np.percentile(m, [5, 95])


def row(label, before, after, day, closeday, pairs, d0, d1):
    b, a = np.asarray(before, float), np.asarray(after, float); dl = a - b
    lo, hi = boot(dl, day)
    j = np.argmax(dl)
    return dict(block=label, N=len(b), days=pd.to_datetime(pd.Series(day).values).normalize().nunique(),
                WR_b=(b > 0).mean() * 100, WR_a=(a > 0).mean() * 100, avg_b=b.mean(), avg_a=a.mean(),
                dcr_b=dcr(closeday, b, d0, d1), dcr_a=dcr(closeday, a, d0, d1),
                d_avg=dl.mean(), ci90_lo=lo, ci90_hi=hi, d_sum=dl.sum(),
                d_sum_wo_top=dl.sum() - dl[j] if len(dl) else np.nan, top_pair=list(pairs)[j] if len(dl) else "",
                saved=int(((b < 0) & (dl > 1e-9)).sum()), saved_sum=dl[(b < 0) & (dl > 1e-9)].sum(),
                cut=int(((b > 0) & (dl < -1e-9)).sum()), cut_sum=dl[(b > 0) & (dl < -1e-9)].sum())


rows = []
# ───────────── EXH
E = os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data")
st = pd.read_csv(os.path.join(E, "real_tp_state.csv")); co = pd.read_csv(os.path.join(E, "cohort.csv"))
assert len(st) == len(co) and (st.pair.values == co.pair.values).all()
st["closed_at"] = pd.to_datetime(co.closed_at.values, format="mixed"); st["o"] = pd.to_datetime(st.opened_at)
b28 = st[st.o <= B28_END]
rows.append(row("EXH · B28 real (today's stack)", b28.w7, b28.w4, b28.o, b28.closed_at, b28.pair, "2026-11-18", "2026-12-09"))
rows.append(row("EXH · B28 + 4 later (to 12-11)", st.w7, st.w4, st.o, st.closed_at, st.pair, "2026-11-18", "2026-12-11"))
bt = pd.read_csv(os.path.join(E, "bt_tp_state.csv")); bt["d"] = pd.to_datetime(bt.entry_ms, unit="ms")
rows.append(row("EXH · backtest ALL", bt.w7, bt.w4, bt.d, bt.d, bt.pair, bt.d.min(), bt.d.max()))
for h, g in bt.groupby("hl"):
    rows.append(row(f"EXH · backtest {h}", g.w7, g.w4, g.d, g.d, g.pair, g.d.min(), g.d.max()))
exh_book = (b28.net.mean(), (b28.net > 0).mean() * 100)

# ───────────── DIST
sp = importlib.util.spec_from_file_location("qt", os.path.join(HERE, "B29_DIST_QUICKTP_2026-12-11.py"))
QT = importlib.util.module_from_spec(sp); sys.modules["qt"] = QT; _a = sys.argv[:]; sys.argv = sys.argv[:1]; sp.loader.exec_module(QT); sys.argv = _a
QT.XS = (4.0,); QT.TS = (1440,); _futures_only(QT)
Rl = QT.real(); Rl.to_csv(os.path.join(OUT, "dist_real.csv"), index=False)
Rl["o"] = pd.to_datetime(Rl.opened_at); Rl["c"] = pd.to_datetime(Rl.closed_at, format="mixed")
rb = Rl[Rl.o <= B28_END]
rows.append(row("DIST · B28 real (today's stack)", rb.today, rb["q4_1440"], rb.o, rb.c, rb.pair, "2026-11-18", "2026-12-09"))
rows.append(row("DIST · B28 + 2 later (to 12-11)", Rl.today, Rl["q4_1440"], Rl.o, Rl.c, Rl.pair, "2026-11-18", "2026-12-11"))
dist_book = (rb.booked.mean(), (rb.booked > 0).mean() * 100, np.nanmedian(np.abs(rb.today - rb.booked)))
B = QT.backtest(); ok = B.ok.fillna(False).astype(bool) & B.net.notna(); Bk = B[ok].copy()
hit = Bk.tq4.notna() & (Bk.stop_m.isna() | (Bk.tq4 < Bk.stop_m)) & (4.0 < Bk.tp)
Bk["tp4"] = Bk.net.where(~hit, 4.0 - QT.NET_Q); Bk["d"] = pd.to_datetime(Bk.entry_ms, unit="ms")
Bk["hl"] = Bk.d.dt.year.astype(str) + "-H" + np.where(Bk.d.dt.month <= 6, "1", "2")
Bk[["pair", "entry_ms", "era", "net", "tp", "tq4", "stop_m", "tp4"]].to_csv(os.path.join(OUT, "dist_backtest.csv"), index=False)
rows.append(row("DIST · backtest ALL", Bk.net, Bk.tp4, Bk.d, Bk.d, Bk.pair, Bk.d.min(), Bk.d.max()))
for e in ("DESIGN", "HOLDOUT"):
    g = Bk[Bk.era == e]; rows.append(row(f"DIST · backtest {e}", g.net, g.tp4, g.d, g.d, g.pair, g.d.min(), g.d.max()))
for h, g in Bk.groupby("hl"):
    rows.append(row(f"DIST · backtest {h}", g.net, g.tp4, g.d, g.d, g.pair, g.d.min(), g.d.max()))

T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "summary.csv"), index=False)
pd.set_option("display.width", 250)
print(T.round(2).to_string(index=False))
print(f"\nEXH B28 booked (incl. funding/slip): avg {exh_book[0]:+.2f} WR {exh_book[1]:.0f}%")
print(f"DIST B28 booked: avg {dist_book[0]:+.2f} WR {dist_book[1]:.0f}% · walk vs booked median |diff| {dist_book[2]:.2f}")
print(f"DIST backtest rows {ok.sum()} of {len(B)}; TP4 hit {hit.sum()}")
