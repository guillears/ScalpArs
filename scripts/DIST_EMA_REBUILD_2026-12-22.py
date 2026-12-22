#!/usr/bin/env python3
"""DIST_EMA_REBUILD (2026-12-22, research only) — rebuild the price-vs-EMA13 / EMA5 entry stamps on the DIST backtest (blind spot of the
12-21 KAT1 vs KAT2 read: real batch "price above EMA13 at entry" 18 · 50 % · +2.07 vs 11 · 27 % · −1.03 on Exit B).
Frozen before the numbers (direction from the real batch): ABOVE EMA13 (> 0) better · ABOVE EMA5 ∧ ADX rising better · RSI 5m ≥ 70 better.
Stamp parity: the live stamp (services.trading_engine _stamp_backfill → services.indicators.calculate_indicators on the 100 5m bars read 2–5 s
after the fill, the forming bar with its REAL o / h / l / c, only ind['price'] overridden by the fill price; pair_entry_stamps). Rebuild = the 99
CLOSED 5m bars before the entry bar + one bar at the fill price (o = h = l = c = price, volume 0) — no look-ahead; checked first on the real fills.
Backtest = the DIST_WL_2026-12-19 today's-stack set (RSI1h ≥ 74.07 minus the DL 651 crash×funding blocks), net_LIVE = Exit B;
entry price = the open of the 5m bar starting at entry_ms (the backtest enters at the 15m close).
Run: venv/bin/python -I scripts/DIST_EMA_REBUILD_2026-12-22.py [orders_export.csv] → reports/DIST_EMA_REBUILD_2026-12-22_raw.md"""
import importlib.util
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(HERE)
for p in (HERE, R):
    p in sys.path or sys.path.insert(0, p)
from services.indicators import calculate_indicators   # noqa: E402

OUT = os.path.join(R, "reports", "DIST_EMA_REBUILD_2026-12-22_data")
K5 = os.path.join(OUT, "k5")
M5 = 300_000


def fetch5(pair, end_ms):
    """the 100 5m bars with open ≤ end_ms (oldest first) → array [open, o, h, l, c, v]. Cached. None = unreadable."""
    os.makedirs(K5, exist_ok=True)
    f = os.path.join(K5, f"{pair}_{end_ms}.npy")
    if os.path.exists(f):
        a = np.load(f)
        return a if len(a) else None
    u = f"https://fapi.binance.com/fapi/v1/klines?symbol={pair}&interval=5m&endTime={end_ms}&limit=100"
    for _ in range(3):
        try:
            r = urllib.request.urlopen(u, timeout=15)
            w = int(r.headers.get("x-mbx-used-weight-1m", "0") or 0)
            a = np.array([[float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])] for x in json.load(r)])
            if w > 900:
                time.sleep(61 - time.time() % 60)
            np.save(f, a if len(a) else np.empty((0, 6)))
            return a if len(a) else None
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):
                raise SystemExit(f"Binance {e.code} — stopped")
            return None
        except Exception:
            time.sleep(2)
    return None


def stamps(closed, t_ms, price):
    """the live formulas on 99 closed bars + the fill bar at `price`. → (dist_from_ema13 %, price_vs_ema5 %, adx_delta, rsi)."""
    bars = [list(x) for x in closed[-99:]] + [[float((t_ms // M5) * M5), price, price, price, price, 0.0]]
    ind = calculate_indicators(bars) or {}
    e5, e13, adx, adx1, rsi = ind.get("ema5"), ind.get("ema13"), ind.get("adx"), ind.get("adx_prev1"), ind.get("rsi")
    f = lambda a, b: (a - b) / b * 100 if (a is not None and b) else np.nan
    return (f(price, e13), f(price, e5), (adx - adx1) if (adx is not None and adx1 is not None) else np.nan, rsi if rsi is not None else np.nan)


def real(exp):
    o = pd.read_csv(exp, low_memory=False)
    o = o[(o.entry_strategy == "DISTRIBUTION_SHORT") & (o.status == "CLOSED")].copy()
    rows = []
    for r in o.itertuples():
        t = int(pd.Timestamp(str(r.opened_at)[:19], tz="UTC").value // 10**6)
        k = fetch5(r.pair, t)
        if k is None or len(k) < 60:
            continue
        closed = k[k[:, 0] + M5 <= t]
        e13, e5, adxd, rsi = stamps(closed, t, float(r.entry_price))
        rows.append(dict(pair=r.pair, t=t, s_e13=pd.to_numeric(r.entry_dist_from_ema13_pct, errors="coerce"), r_e13=e13,
                         s_e5=pd.to_numeric(r.entry_price_vs_ema5_pct, errors="coerce"), r_e5=e5,
                         s_adxd=pd.to_numeric(r.entry_adx_delta, errors="coerce"), r_adxd=adxd, s_rsi=pd.to_numeric(r.entry_rsi, errors="coerce"), r_rsi=rsi))
    return pd.DataFrame(rows)


def backtest():
    sp = importlib.util.spec_from_file_location("wl", os.path.join(HERE, "DIST_WL_2026-12-19.py"))
    _a = sys.argv[:]
    sys.argv = sys.argv[:1]
    WL = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(WL)
    sys.argv = _a
    K = WL.backtest()
    rows = []
    for r in K.itertuples():
        t = int(r.entry_ms)
        k = fetch5(r.pair, t)
        if k is None or len(k) < 60:
            continue
        nb = k[k[:, 0] == (t // M5) * M5]
        if not len(nb):
            continue
        price = float(nb[0, 1])
        closed = k[k[:, 0] + M5 <= t]
        e13, e5, adxd, rsi = stamps(closed, t, price)
        rows.append(dict(pair=r.pair, t=t, net=r.net, e13=e13, e5=e5, adxd=adxd, rsi=rsi))
    d = pd.DataFrame(rows)
    d.attrs["n_in"] = len(K)
    return d


def main():
    exp = sys.argv[1] if len(sys.argv) > 1 else None
    L = ["# DIST_EMA_REBUILD 2026-12-22 — raw", ""]
    if exp:
        p = real(exp)
        L += ["## Stamp parity on the real DIST fills (rebuild vs the live stamp)", "",
              f"N {len(p)} · median |Δ| EMA13 dist {np.nanmedian(abs(p.r_e13 - p.s_e13)):.3f} pts · EMA5 {np.nanmedian(abs(p.r_e5 - p.s_e5)):.3f} · "
              f"ADX Δ {np.nanmedian(abs(p.r_adxd - p.s_adxd)):.3f} · RSI {np.nanmedian(abs(p.r_rsi - p.s_rsi)):.3f} · same sign EMA13 "
              f"{np.mean(np.sign(p.r_e13) == np.sign(p.s_e13)):.0%} · EMA5 {np.mean(np.sign(p.r_e5) == np.sign(p.s_e5)):.0%} · ADX Δ "
              f"{np.mean(np.sign(p.r_adxd) == np.sign(p.s_adxd)):.0%}", ""]
    d = backtest()
    d["yr"] = pd.to_datetime(d.t, unit="ms").dt.year
    L += [f"## Backtest — {d.attrs['n_in']} kept → {len(d)} rebuilt · all {len(d)} · WR {np.mean(d.net > 0):.0%} · {d.net.mean():+.2f} %/fill (Exit B)", "",
          "| split (frozen direction: yes = better) | yes: N · WR · %/fill | no | per year yes vs no |", "|---|---|---|---|"]
    f = lambda g: f"{len(g)} · {np.mean(g.net > 0):.0%} · {g.net.mean():+.2f}"
    for name, m in [("price ABOVE EMA13", d.e13 > 0), ("price ABOVE EMA5", d.e5 > 0), ("ABOVE EMA5 ∧ ADX rising", (d.e5 > 0) & (d.adxd > 0)),
                    ("ADX rising", d.adxd > 0), ("RSI 5m ≥ 70", d.rsi >= 70)]:
        L.append(f"| {name} | {f(d[m])} | {f(d[~m])} | " + " · ".join(
            f"{y}: {d[m & (d.yr == y)].net.mean():+.2f} ({int((m & (d.yr == y)).sum())}) vs {d[~m & (d.yr == y)].net.mean():+.2f}" for y in sorted(d.yr.unique())) + " |")
    d["q"] = pd.qcut(d.e13, 5, labels=False)
    L += ["", "EMA13 distance quintiles (backtest): " + " · ".join(
        f"Q{int(q) + 1} [{g.e13.min():+.1f} … {g.e13.max():+.1f}] {f(g)}" for q, g in d.groupby("q")), ""]
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(os.path.join(OUT, "bt.csv"), index=False)
    open(os.path.join(R, "reports", "DIST_EMA_REBUILD_2026-12-22_raw.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
