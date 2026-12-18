"""ENCORE_LONG size scan (DL 783, 2026-12-18): today's exit on the crash-guarded one-per-coin ≥ $130M set (press-winner hi.pkl, 106 / 45),
%/day · max DD · worst day · one −10 stop at each invest × leverage, plus daily-series Kelly X with a 30-day block-bootstrap 5th pct.
ENCORE alone (no concurrency with HT / EXH / DIST); stops booked at −10.1, no gap / liquidation modelled. Research only."""
import os, sys, importlib, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SE = importlib.import_module("ENCORE_EXIT_SEARCH_2026-12-18")
H = pd.read_pickle(os.path.join(HERE, "..", "reports", "ENCORE_PRESS_WINNER_2026-12-18_data/hi.pkl"))
H["era"] = np.where(H.nm == "OOS", "2021-24", "2025-26")
T = pd.concat([SE.one(H[H.era == e], "TODAY") for e in ("2025-26", "2021-24")]).reset_index(drop=True)
T["yr"] = pd.to_datetime(T.ent_t, unit="ms").dt.year
DAY = 86400000
def daily(d):
    day = ((d.ent_t + d.TODAY_h * 3.6e6) // DAY).astype(int)
    r = (d.TODAY / 100).groupby(day).sum()
    return r.reindex(np.arange(day.min(), day.max() + 1), fill_value=0.0)
def stats(r, X):
    x = (r.values * X).clip(-0.99)
    eq = np.cumprod(1 + x)
    return (eq[-1] ** (1 / len(x)) - 1) * 100, (eq / np.maximum.accumulate(eq) - 1).min() * 100, x.min() * 100, (eq[-1]-1)*100
sizes = [("today 0.5×5×", .5*.24375*5), ("0.75×5×", .75*.24375*5), ("0.5×8×", .5*.24375*8), ("0.75×6×", .75*.24375*6), ("0.75×7×", .75*.24375*7), ("HT 0.75×8×", .75*.24375*8)]
rng = np.random.default_rng(7)
for e, d in [("2025-26", T[T.era == "2025-26"]), ("2021-24", T[T.era == "2021-24"]), ("2026 only", T[T.yr == 2026]), ("2025 only", T[T.yr == 2025])]:
    r = daily(d)
    # Kelly on the daily series (growth-optimal X) + 5th pct by 30-day block bootstrap
    grid = np.linspace(0.05, 4, 80)
    def kel(v):
        g = [np.mean(np.log(np.clip(1 + v * X, 1e-6, None))) for X in grid]
        return grid[int(np.argmax(g))]
    v = r.values; k = kel(v); B = []
    n = len(v); bl = 30
    for _ in range(400):
        idx = np.concatenate([np.arange(s, s + bl) % n for s in rng.integers(0, n, n // bl + 1)])[:n]
        B.append(kel(v[idx]))
    print(f"\n## {e}: N {len(d)} · avg {d.TODAY.mean():+.2f} · w/o best3 {d.TODAY.sort_values().iloc[:-3].mean():+.2f} · days {n} · full Kelly X {k:.2f} · 5th pct {np.percentile(B,5):.2f} · half-Kelly@5th {np.percentile(B,5)/2:.2f}")
    print("| size | X | %/day | max DD | worst day | total | one −10 stop |")
    for nm, X in sizes:
        a, dd, wd, tot = stats(r, X)
        print(f"| {nm} | {X:.3f} | {a:+.3f} | {dd:.1f} | {wd:.1f} | {tot:+.0f} | {-10*X:.1f} |")
