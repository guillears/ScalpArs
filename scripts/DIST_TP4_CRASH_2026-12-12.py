#!/usr/bin/env python3
"""DIST TP 4 % ONLY in the BTC bear crash (operator 12-12: "study DIST TP 4 only in the BTC bear crash"). Research only. DECISION_LOG 733.
Prior: DL 730 (S2 "BTC ≤ −20 % under 30d high" alone: backtest TP 4 −0.99 / fill, 45 fills) · DL 724 crash definition. New: the exact DL 724
crash (BTC last closed 1d EMA50 < EMA200 ∧ BTC ≤ −20 % under its 30-day high; scout_dist_thin_crash_724.day_states / episodes, runs merged
over gaps ≤ 3 days) and the read in EPISODE units (a market-wide state: one crash = one observation).
Rule tested: TP 4 when the fill opens in the crash, today's Exit B (min(20 × ATR, 10)) otherwise.
Inputs (all futures prices): real = reports/TP45_RECHECK_2026-12-12_fills.csv (walk_x, one walker; DIST only) · backtest =
reports/TP4_EXH_DIST_2026-12-12_data/dist_backtest.csv (1,493 kept fills on today's stack; TP 4 hit → 3.93, else the backtest's own net).
BTC 1d: reports/B29_EXH_WL_2026-12-11_data/btc_1d.json.
Usage: venv/bin/python -I scripts/DIST_TP4_CRASH_2026-12-12.py"""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
for p in (HERE, R):
    p in sys.path or sys.path.insert(0, p)
import scout_dist_thin_crash_724 as TC     # noqa: E402
DAY = 86_400_000
X = 0.5 * 0.24375 * 5
rng = np.random.default_rng(733)


def main():
    rows = [[int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4])] for k in
            json.load(open(os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data", "btc_1d.json")))]
    st = TC.day_states(rows)
    runs = TC.episodes({d: s[2] for d, s in st.items()})
    first_read = min(d for d, s in st.items() if s[2] is not None)

    def tag(ms):
        d = int(ms) // DAY
        s = st.get(d, (None, None, None))[2]
        return s, (TC.episode_of(d, runs) if s else None)

    bt = pd.read_csv(os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data", "dist_backtest.csv"))
    rl = pd.read_csv(os.path.join(R, "reports", "TP45_RECHECK_2026-12-12_fills.csv"))
    rl = rl[rl.sleeve == "DIST"].copy()
    rl["ms"] = (pd.to_datetime(rl.o) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    for df, c in ((bt, "entry_ms"), (rl, "ms")):
        t = [tag(m) for m in df[c]]
        df["crash"] = [x[0] for x in t]; df["ep"] = [x[1] for x in t]
    bt = bt.rename(columns={"net": "today"})
    L = [f"BTC crash days readable from {pd.to_datetime(first_read * DAY, unit='ms'):%Y-%m-%d}; crash episodes in the BTC data: {len(runs)}"]
    for a, b in runs:
        L.append(f"  episode {pd.to_datetime(a * DAY, unit='ms'):%Y-%m-%d} → {pd.to_datetime(b * DAY, unit='ms'):%Y-%m-%d} ({b - a + 1} days)")

    def block(name, g):
        if not len(g):
            return f"{name}: 0 fills"
        d = (g.tp4 - g.today)
        return (f"{name}: N {len(g)} · WR {(g.today > 0).mean() * 100:.0f} → {(g.tp4 > 0).mean() * 100:.0f} % · total {g.today.sum():+.1f} → "
                f"{g.tp4.sum():+.1f} (Σ Δ {d.sum():+.1f}) · avg {g.today.mean():+.2f} → {g.tp4.mean():+.2f} · saved {int(((g.today < 0) & (d > 1e-9)).sum())} "
                f"({d[(g.today < 0) & (d > 1e-9)].sum():+.1f}) · cut {int(((g.today > 0) & (d < -1e-9)).sum())} ({d[(g.today > 0) & (d < -1e-9)].sum():+.1f})")

    L.append("\n## Backtest (1,493 kept fills, today's stack)")
    L.append(block("IN the crash", bt[bt.crash == True]))            # noqa: E712
    L.append(block("outside (crash state False)", bt[bt.crash == False]))   # noqa: E712
    L.append(block("unread (before the EMA200 warm-up)", bt[bt.crash.isna()]))
    L.append("\n### per crash episode (backtest)")
    E = []
    for ep, g in bt[bt.crash == True].groupby("ep"):                # noqa: E712
        dl = (g.tp4 - g.today).sum()
        E.append(dl)
        L.append("  " + block(f"{pd.to_datetime(ep * DAY, unit='ms'):%Y-%m-%d}", g) + f" · days {pd.to_datetime(g.entry_ms, unit='ms').dt.normalize().nunique()}")
    E = np.array(E)
    if len(E):
        boots = [E[rng.integers(0, len(E), len(E))].sum() for _ in range(4000)]
        L.append(f"  episodes better with TP 4: {int((E > 0).sum())} / {len(E)} · Σ Δ {E.sum():+.1f} · episode-bootstrap 90 % "
                 f"{np.percentile(boots, 5):+.1f} … {np.percentile(boots, 95):+.1f}")
    # rule DCR over the whole backtest: TP 4 in crash, today elsewhere
    bt["d"] = pd.to_datetime(bt.entry_ms, unit="ms")
    alt = np.where(bt.crash == True, bt.tp4, bt.today)              # noqa: E712
    def dcr(v):
        r = (pd.Series(v) * X / 100).groupby(bt.d.dt.normalize().values).sum()
        days = pd.date_range(bt.d.min().normalize(), bt.d.max().normalize())
        return (np.prod([1 + r.get(x, 0.0) for x in days]) ** (1 / len(days)) - 1) * 100
    L.append(f"  whole backtest DCR (one size): today {dcr(bt.today):+.3f} → TP 4 in crash only {dcr(alt):+.3f} %/day · total {bt.today.sum():+.0f} → {alt.sum():+.0f}")
    L.append("\n## Real fills (futures walk, export 2026-12-12 18:16)")
    for coh, m in (("as traded", rl.kept | True), ("today's filters", rl.kept)):
        L.append(block(f"{coh} · IN the crash", rl[m & (rl.crash == True)]))           # noqa: E712
        L.append(block(f"{coh} · outside", rl[m & (rl.crash == False)]))             # noqa: E712
        for ep, g in rl[m & (rl.crash == True)].groupby("ep"):                        # noqa: E712
            L.append("    " + block(f"episode {pd.to_datetime(ep * DAY, unit='ms'):%Y-%m-%d}", g))
    print("\n".join(L))
    out = os.path.join(R, "reports", "DIST_TP4_CRASH_2026-12-12_data"); os.makedirs(out, exist_ok=True)
    bt.to_csv(os.path.join(out, "backtest_tagged.csv"), index=False); rl.to_csv(os.path.join(out, "real_tagged.csv"), index=False)


if __name__ == "__main__":
    main()
