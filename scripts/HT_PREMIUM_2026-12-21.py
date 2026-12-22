#!/usr/bin/env python3
"""HT_PREMIUM (2026-12-21, research only) — futures vs spot (Binance premium index, 5m) on WILLY_HT fills: Part A entry W/L, Part B in-trade exit.
Pre-registration: reports/HT_PREMIUM_2026-12-21_PREREG.md. Fills = reports/HT_WILLY_EXIT_2026-12-21_data/fills.csv (45 real, today's stack);
1m price cache = HT_DELAY_2026-12-21; premium cached under reports/HT_PREMIUM_2026-12-21_data/prem (weight-guarded).
Run: venv/bin/python -I scripts/HT_PREMIUM_2026-12-21.py → reports/HT_PREMIUM_2026-12-21_raw.md"""
import importlib
import json
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts")]
D = importlib.import_module("HT_DELAY_2026-12-21")
W = importlib.import_module("HT_WILLY_EXIT_2026-12-21")
MIN, M5 = 60_000, 300_000
OUT = os.path.join(R, "reports", "HT_PREMIUM_2026-12-21_data")
PC = os.path.join(OUT, "prem")
F_IN, F_TK, SLIP = 0.05, 0.05, 0.10
PRIMARY = -1.00


def prem(pair, t):
    """5m premium closes (open_time ms, close %) from entry − 2 h to entry + 25 h. Cached."""
    os.makedirs(PC, exist_ok=True)
    f = os.path.join(PC, f"{pair}_{t}.npy")
    if os.path.exists(f):
        return np.load(f)
    s = (t // M5) * M5 - 2 * 3_600_000
    u = f"https://fapi.binance.com/fapi/v1/premiumIndexKlines?symbol={pair}&interval=5m&startTime={s}&limit=325"
    for _ in range(3):
        try:
            r = urllib.request.urlopen(u, timeout=15)
            w = int(r.headers.get("x-mbx-used-weight-1m", "0") or 0)
            a = np.array([[float(x[0]), float(x[4]) * 100] for x in json.load(r)])
            if w > 900:
                time.sleep(61 - time.time() % 60)
            if len(a):
                np.save(f, a)
            return a if len(a) else None
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):
                raise SystemExit(f"Binance {e.code} — stopped")
            return None
        except Exception:
            time.sleep(2)
    return None


def walk_prem(k, e, p, t, thr, widen=None, need_up=False):
    """today's exit (TP +6 / −4 / 24 h, net-exact) + sell at the first 5m premium close ≤ thr (or ≤ P0 + widen). → (net, kind, fire minute)."""
    stop_mv, tp_mv = -W.STOP + F_IN + F_TK, W.HT_TP + F_IN + W.F_MK
    m0 = (t // MIN) * MIN
    p0 = p[p[:, 0] + M5 <= m0]
    p0 = p0[-1, 1] if len(p0) else np.nan
    cut = (p0 + widen) if widen is not None else thr
    closes = {int(ot + M5): v for ot, v in p if ot + M5 > m0}       # 5m close time → premium
    n = min(len(k), W.HT_HOLD)
    for j in range(n):
        hi, lo = W.mv(k[j, 2], e), W.mv(k[j, 3], e)
        if lo <= stop_mv:
            return -W.STOP - SLIP, "STOP", None
        if hi >= tp_mv:
            return W.HT_TP, "TP", None
        tc = int(k[j, 0]) + MIN                                       # this 1m bar's close time
        v = closes.get(tc)
        if v is not None and np.isfinite(cut) and v <= cut:
            net = W.mv(k[j, 4], e) - F_IN - F_TK - SLIP
            if (not need_up) or net + SLIP >= 1.0:
                return net, "PREM", j
    if n < W.HT_HOLD:
        return np.nan, "SHORT", None
    return W.mv(k[n - 1, 4], e) - F_IN - F_TK - SLIP, "TIME", None


def auc(x, y):
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    n1, n0 = y.sum(), (~y).sum()
    if n1 < 3 or n0 < 3:
        return np.nan
    rk = pd.Series(x).rank().values
    return (rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def g(x):
    x = np.asarray(x, float)
    return f"{len(x)} · {np.mean(x > 0):.0%} · {x.mean():+.2f}" if len(x) else "0"


def main():
    f = pd.read_csv(os.path.join(R, "reports", "HT_WILLY_EXIT_2026-12-21_data", "fills.csv"))
    M = importlib.import_module("HT_LOSERS_CROWD2D_2026-12-20")
    c = M.cohort()
    c["t"] = c.opened_at.str[:19].map(lambda s: int(pd.Timestamp(s, tz="UTC").value // 10**6))
    ep = dict(zip(zip(c.pair, c.t), pd.to_numeric(c.entry_price, errors="coerce")))
    rows, miss = [], []
    for r in f.itertuples():
        k = D.fetch(r.pair, (int(r.t) // MIN) * MIN)
        p = prem(r.pair, int(r.t))
        e = ep.get((r.pair, int(r.t)))
        if k is None or p is None or len(p) < 30 or e is None:
            miss.append(r.pair)
            continue
        m0 = (int(r.t) // MIN) * MIN
        pre = p[p[:, 0] + M5 <= m0]
        p0 = pre[-1, 1] if len(pre) else np.nan
        p1h = pre[-12:, 1].mean() if len(pre) >= 12 else np.nan
        today = W.walk(k, e, W.HT_TP, W.HT_HOLD)
        # descriptive (post-entry, never an entry variable): min premium from entry to today's exit, premium at the price peak
        exit_j = next((j for j in range(min(len(k), W.HT_HOLD)) if W.mv(k[j, 3], e) <= -W.STOP + F_IN + F_TK or W.mv(k[j, 2], e) >= W.HT_TP + F_IN + W.F_MK),
                      min(len(k), W.HT_HOLD) - 1)
        inside = p[(p[:, 0] + M5 > m0) & (p[:, 0] + M5 <= k[exit_j, 0] + MIN)]
        pk_j = int(np.argmax(k[:exit_j + 1, 2]))
        at_pk = p[(p[:, 0] <= k[pk_j, 0])]
        at_pk = at_pk[-1, 1] if len(at_pk) else np.nan
        row = dict(block=r.block, pair=r.pair, t=int(r.t), booked=r.booked, today=today[0], today_k=today[1], P0=p0, P1h=p1h,
                   dP_pre=p0 - (pre[-13, 1] if len(pre) >= 13 else np.nan),
                   Pmin_in=inside[:, 1].min() if len(inside) else np.nan, P_at_peak=at_pk,
                   peak_net=W.mv(k[pk_j, 2], e) - F_IN - F_TK, mins_to_exit=exit_j)
        cells = {f"T{abs(th):.2f}": (th, None, False) for th in (-0.50, -0.75, -1.00, -1.50)}
        cells.update({f"T{abs(th):.2f}_up": (th, None, True) for th in (-0.50, -0.75, -1.00, -1.50)})
        cells.update({"WID0.30": (None, -0.30, False), "WID0.30_up": (None, -0.30, True)})
        for name, (th, wd, up) in cells.items():
            net, kind, fj = walk_prem(k, e, p, int(r.t), th, wd, up)
            row[name], row[name + "_k"], row[name + "_j"] = net, kind, fj
        rows.append(row)
    d = pd.DataFrame(rows)
    d["Wn"] = d.today > 0
    L = ["# HT_PREMIUM 2026-12-21 — raw (pre-registration: reports/HT_PREMIUM_2026-12-21_PREREG.md)", "",
         f"**N reconcile:** fills {len(f)} → priced {len(d)} (master {int((d.block == 'master').sum())} · batch {int((d.block == 'batch').sum())}); "
         f"no premium / price data: {miss or 'none'}",
         f"**Parity (today walk vs booked):** same sign {(np.sign(d.today) == np.sign(d.booked)).mean():.0%} · mean gap {np.mean(d.today - d.booked):+.2f}", ""]
    # ---- Part A
    L += ["## Part A — premium at entry, winners vs losers (today's exit)", "",
          "| block | winners N · median P0 | losers N · median P0 | AUC (P0 higher = winner) | P0 ≤ −0.5 % | P0 > −0.5 % |", "|---|---|---|---|---|---|"]
    for b, gg in [("master", d[d.block == "master"]), ("batch", d[d.block == "batch"]), ("batch w/o EDEN", d[(d.block == "batch") & (d.pair != "EDENUSDT")]), ("both", d)]:
        w_, l_ = gg[gg.Wn], gg[~gg.Wn]
        L.append(f"| {b} | {len(w_)} · {w_.P0.median():+.3f} | {len(l_)} · {l_.P0.median():+.3f} | {auc(gg.P0.values, gg.Wn.values):.2f} | "
                 f"{g(gg[gg.P0 <= -0.5].today)} | {g(gg[gg.P0 > -0.5].today)} |")
    L += ["", "Other entry-time premium reads (both blocks, AUC higher value = winner): "
          + " · ".join(f"{v} {auc(d[v].values, d.Wn.values):.2f}" for v in ["P0", "P1h", "dP_pre"]), ""]
    L += ["Descriptive only (AFTER entry — not usable at entry): median of the lowest premium inside the trade — winners "
          f"{d[d.Wn].Pmin_in.median():+.3f} vs losers {d[~d.Wn].Pmin_in.median():+.3f}; premium at the price peak — winners {d[d.Wn].P_at_peak.median():+.3f} "
          f"vs losers {d[~d.Wn].P_at_peak.median():+.3f}; losers that reached ≥ +3 % net (give-backs) {int(((~d.Wn) & (d.peak_net >= 3)).sum())}", ""]
    q = d.copy()
    q["P0_bin"] = pd.cut(q.P0, [-99, -1.0, -0.5, -0.2, 0.0, 99], labels=["≤ −1.0", "−1.0…−0.5", "−0.5…−0.2", "−0.2…0", "> 0"])
    L += ["P0 buckets (both blocks): " + " · ".join(f"{b} {g(x.today)}" for b, x in q.groupby("P0_bin", observed=False)), ""]
    # ---- Part B
    L += ["## Part B — in-trade exit (primary: sell at the first 5m premium close ≤ −1.00 %)", "",
          "| cell | master Δ | master w/o best 1 | batch Δ | batch w/o best 1 | fires (m / b) | stops saved / TPs cut | DCR %/day both today → rule | max DD | worst day |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for name in [c_ for c_ in d.columns if c_.startswith(("T", "WID")) and not c_.endswith(("_k", "_j")) and c_ not in ("today", "today_k", "t")]:
        cells = []
        for b in ("master", "batch"):
            gg = d[d.block == b]
            dl = (gg[name] - gg.today).values
            cells += [dl.mean(), np.sort(dl)[:-1].mean()]
        fm = int((d[d.block == "master"][name + "_k"] == "PREM").sum())
        fb = int((d[d.block == "batch"][name + "_k"] == "PREM").sum())
        dl = d[name] - d.today
        sv = int(((d.today_k == "STOP") & (dl > 0)).sum())
        ct = int(((d.today_k == "TP") & (dl < 0)).sum())
        z0, z1 = D.dcr(d.t, d.today), D.dcr(d.t, d[name])
        res[name] = cells
        L.append(f"| {name}{' ← primary' if name == 'T1.00' else ''} | {cells[0]:+.2f} | {cells[1]:+.2f} | {cells[2]:+.2f} | {cells[3]:+.2f} | {fm} / {fb} | "
                 f"{sv} / {ct} | {z0[0]:+.2f} → {z1[0]:+.2f} | {z0[1]:.1f} → {z1[1]:.1f} | {z0[2]:.1f} → {z1[2]:.1f} |")
    pm = res["T1.00"]
    ok = all(x > 0 for x in pm)
    L += ["", f"**Frozen bar (primary T1.00, Δ > 0 and w/o best 1 > 0 in master AND batch):** {' · '.join(f'{x:+.2f}' for x in pm)} → "
          f"**{'CANDIDATE for the backtest step' if ok else 'NO CHANGE'}**", ""]
    fz = d[d["T1.00_k"] == "PREM"]
    L += ["Primary fires: " + "; ".join(f"{r['block']} {r['pair']} {pd.Timestamp(r['t'], unit='ms'):%m-%d} min {int(r['T1.00_j'])} today {r['today_k']} {r['today']:+.2f} → {r['T1.00']:+.2f}"
                                       for _, r in fz.iterrows()), ""]
    e = d[d.pair == "EDENUSDT"]
    if len(e):
        r = e.iloc[0]
        L += [f"EDEN: P0 {r.P0:+.3f} · today {r.today:+.2f} → T1.00 {r['T1.00']:+.2f} ({r['T1.00_k']}, min {r['T1.00_j']}) · T0.75 {r['T0.75']:+.2f} · "
              f"WID0.30 {r['WID0.30']:+.2f} ({r['WID0.30_k']}, min {r['WID0.30_j']})", ""]
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(os.path.join(OUT, "fills.csv"), index=False)
    open(os.path.join(R, "reports", "HT_PREMIUM_2026-12-21_raw.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
