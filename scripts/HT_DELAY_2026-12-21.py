#!/usr/bin/env python3
"""HT_DELAY (2026-12-21, research only) — FRENZY_WILLY_HT entered 2 / 5 minutes later, on today's exit (+6 / −4 / 24 h).
Pre-registration: reports/HT_DELAY_2026-12-21_PREREG.md (frozen bar, written before any number).
Real cohort = DL 798 (scripts/HT_LOSERS_CROWD2D_2026-12-20.cohort: master 13 + batch 31); backtest = HT_BEAR2D bt_fills crash-kept.
1m futures klines fetched once (weight-guarded, ≤ 900 used / min) and cached in reports/HT_DELAY_2026-12-21_data/k1m.
Run: venv/bin/python -I scripts/HT_DELAY_2026-12-21.py  → reports/HT_DELAY_2026-12-21_raw.md"""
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
OUT = os.path.join(R, "reports", "HT_DELAY_2026-12-21_data")
K1 = os.path.join(OUT, "k1m")
MIN, DAY = 60_000, 86_400_000
TP, SL, HOLD = 6.0, 4.0, 1440
FEE_IN, FEE_TP, FEE_OUT, SLIP = 0.05, 0.02, 0.05, 0.10
X = 0.75 * 0.24375 * 8
DELAYS = (2, 5)
RNG = np.random.default_rng(20261221)


def fetch(pair, t0):
    """1m bars [t0, t0 + 1500 min) → array (open_time, o, h, l, c). Cached. None = unreadable."""
    os.makedirs(K1, exist_ok=True)
    f = os.path.join(K1, f"{pair}_{t0}.npy")
    if os.path.exists(f):
        return np.load(f)
    u = f"https://fapi.binance.com/fapi/v1/klines?symbol={pair}&interval=1m&startTime={t0}&limit=1500"
    for _ in range(3):
        try:
            r = urllib.request.urlopen(u, timeout=15)
            w = int(r.headers.get("x-mbx-used-weight-1m", "0") or 0)
            a = np.array([[float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4])] for x in json.load(r)])
            if w > 900:
                time.sleep(61 - time.time() % 60)
            if len(a):
                np.save(f, a)
                return a
            return None
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):
                raise SystemExit(f"Binance {e.code} — stopped")
            return None
        except Exception:
            time.sleep(2)
    return None


def walk(k, j, e):
    """from bar j (inclusive), entry e → (net %, kind). Same bar TP + stop = stop."""
    up, dn = e * (1 + TP / 100), e * (1 - SL / 100)
    j1 = min(len(k), j + HOLD)
    for jj in range(j, j1):
        if k[jj, 3] <= dn:
            return -SL - FEE_IN - FEE_OUT - SLIP, "STOP"
        if k[jj, 2] >= up:
            return TP - FEE_IN - FEE_TP, "TP"
    if j1 - j < HOLD:
        return np.nan, "SHORT"
    return (k[j1 - 1, 4] / e - 1) * 100 - FEE_IN - FEE_OUT, "TIME"


def price(pair, t_fill, e0):
    """t_fill ms; e0 = booked entry (real) or None (backtest: open of the bar at t_fill). → dict per variant."""
    m0 = (int(t_fill) // MIN) * MIN
    k = fetch(pair, m0)
    if k is None or len(k) < 10 or int(k[0, 0]) != m0:
        return None
    out = {}
    e = float(e0) if e0 is not None and np.isfinite(e0) else k[0, 1]
    out["D0"] = walk(k, 0, e)
    for d in DELAYS:
        out[f"D{d}"] = walk(k, d, k[d, 1])
    return out


def build():
    M = importlib.import_module("HT_LOSERS_CROWD2D_2026-12-20")
    d = M.cohort()
    rows = []
    for r in d.rename(columns={"_src": "srcset"}).itertuples():
        t = int(pd.Timestamp(r.opened_at[:19], tz="UTC").value // 10**6)
        p = price(r.pair, t, pd.to_numeric(r.entry_price, errors="coerce"))
        if p is None:
            continue
        rows.append(dict(set=("master" if r.srcset == "master" else "batch"), pair=r.pair, t=t, booked=r.net, **{f"{v}": p[v][0] for v in p},
                         **{f"{v}_k": p[v][1] for v in p}))
    b = pd.read_csv(os.path.join(R, "reports", "HT_BEAR2D_2026-12-10_data", "bt_fills.csv"))
    b = b[b.crash != 1]
    for r in b.itertuples():
        p = price(r.pair, int(r.te), None)
        if p is None:
            continue
        yr = pd.Timestamp(int(r.te), unit="ms").year
        rows.append(dict(set=f"BT {yr}", pair=r.pair, t=int(r.te), booked=r.net, **{f"{v}": p[v][0] for v in p}, **{f"{v}_k": p[v][1] for v in p}))
    out = pd.DataFrame(rows)
    out.attrs["n_in"] = {"real": len(d), "BT": len(b)}
    return out


def txt(x):
    x = np.asarray(x, float)
    return f"{len(x)} · {np.mean(x > 0) * 100:.0f} % · avg {x.mean():+.2f} · Σ {x.sum():+.1f}"


def dcr(t, p):
    """one size X, every calendar day of the set → (DCR %/day, max DD %, worst day %)."""
    day = pd.to_datetime(np.asarray(t), unit="ms").floor("D")
    r = pd.Series(np.asarray(p) * X / 100, index=day).groupby(level=0).sum()
    r = r.reindex(pd.date_range(r.index.min(), r.index.max(), freq="D"), fill_value=0.0)
    e = np.r_[1.0, (1 + r.values).cumprod()]
    return (max(e[-1], 1e-9) ** (1 / len(r)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100


def boot_lo(t, dlt):
    day = pd.to_datetime(np.asarray(t), unit="ms").floor("D")
    g = pd.Series(np.asarray(dlt)).groupby(day.values)
    s, n = g.sum().values, g.size().values
    i = RNG.integers(0, len(s), (2000, len(s)))
    return float(np.percentile(s[i].sum(1) / n[i].sum(1), 5))


def main():
    df = build()
    n_in, n_priced = df.attrs.get("n_in", {}), {"real": int(df.set.isin(["master", "batch"]).sum()), "BT": int(df.set.str.startswith("BT").sum())}
    df = df.dropna(subset=["D0"] + [f"D{d}" for d in DELAYS])
    n_kept = {"real": int(df.set.isin(["master", "batch"]).sum()), "BT": int(df.set.str.startswith("BT").sum())}
    L = ["# HT_DELAY 2026-12-21 — raw (pre-registration: reports/HT_DELAY_2026-12-21_PREREG.md)", ""]
    re_ = df[df.set.isin(["master", "batch"])]
    agree = (np.sign(re_.D0) == np.sign(re_.booked)).mean()
    L += ["**N reconcile (cohort → priced → kept, never silent):** " + " · ".join(f"{k} {n_in.get(k, '?')} → {n_priced[k]} → {n_kept[k]}" for k in ("real", "BT")), ""]
    L += [f"**Parity (real, D0 walk vs booked net):** N {len(re_)} · same sign {agree:.0%} · mean gap {np.mean(re_.D0 - re_.booked):+.2f} %/fill", ""]
    L += ["| set | D0 today | D2 | D5 | Δ D2 | Δ D5 | saved / lost D2 | saved / lost D5 | DCR D0 → D2 → D5 (%/day) | max DD D0 / D2 / D5 | worst day D0 / D2 / D5 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    bar = {d: [] for d in DELAYS}
    for s in ["master", "batch", "BT 2025", "BT 2026"]:
        g = df[df.set == s]
        if not len(g):
            continue
        cells = [s, txt(g.D0)] + [txt(g[f"D{d}"]) for d in DELAYS]
        z = {v: dcr(g.t, g[v]) for v in ["D0"] + [f"D{d}" for d in DELAYS]}
        for d in DELAYS:
            dl = (g[f"D{d}"] - g.D0).mean()
            bar[d].append((s, dl))
            cells.append(f"{dl:+.2f}")
        for d in DELAYS:
            sv = ((g.D0_k == "STOP") & (g[f"D{d}_k"] == "TP")).sum()
            ls = ((g.D0_k == "TP") & (g[f"D{d}_k"] == "STOP")).sum()
            cells.append(f"{sv} / {ls}")
        cells.append(" → ".join(f"{z[v][0]:+.3f}" for v in z))
        cells.append(" / ".join(f"{z[v][1]:.1f}" for v in z))
        cells.append(" / ".join(f"{z[v][2]:.1f}" for v in z))
        L.append("| " + " | ".join(cells) + " |")
    bt = df[df.set.str.startswith("BT")]
    L += ["", "**Frozen bar per delay:**"]
    for d in DELAYS:
        dl_bt = bt[f"D{d}"] - bt.D0
        lo = boot_lo(bt.t, dl_bt)
        wo3 = np.sort(dl_bt.values)[:-3].mean()
        dl_re = (re_[f"D{d}"] - re_.D0).values
        wo1 = np.sort(dl_re)[:-1].mean()
        legs = [x > 0 for _, x in bar[d]] + [lo > 0, wo3 > 0 and wo1 > 0]
        L.append(f"- D{d}: Δ by set " + " · ".join(f"{s} {x:+.2f}" for s, x in bar[d]) + f" · BT day-boot 95 % lower {lo:+.2f} · w/o best 3 BT {wo3:+.2f}"
                 f" · w/o best 1 real {wo1:+.2f} → {sum(legs)} / {len(legs)} legs → **{'CANDIDATE (operator decides)' if all(legs) else 'NO CHANGE'}**")
    L += ["", "Exit kinds (all sets): " + " · ".join(f"{v} " + ", ".join(f"{k} {n}" for k, n in df[f'{v}_k'].value_counts().items())
                                                for v in ["D0"] + [f"D{d}" for d in DELAYS])]
    df.to_csv(os.path.join(OUT, "fills.csv"), index=False)
    open(os.path.join(R, "reports", "HT_DELAY_2026-12-21_raw.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
