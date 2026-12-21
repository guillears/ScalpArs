#!/usr/bin/env python3
"""HT_ZONE2D (2026-12-20, research only) — the shallow-dip zone (0.7–1.4 % under the spike high) × a second variable, on the 12-10 HT
backtest (today's stack + exit, crash-kept), frozen 2025 cuts → 2026 holdout → real fills. Pre-registration: Addendum 1 of
reports/HT_CROWD2D_2026-12-20_PREREG.md. Run: venv/bin/python -I scripts/HT_ZONE2D_2026-12-20.py   (no network)"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts")]
D = os.path.join(R, "reports", "HT_WL_BT2REAL_2026-12-10_data")
ZLO, ZHI = 0.7, 1.4
PRE = {"Z1 hours since the 6 h high": "k_hi_age_h", "Z2 5m RSI": "k_rsi", "Z3 last-hour volume vs 24 h": "k_prevol1h",
       "Z4 BTC 1 h return": "b_ret1h", "Z5 run size": "k_run24"}
rng = np.random.default_rng(1220)


def s(x):
    return f"{len(x):3d} · {x.W.mean() if len(x) else 0:4.0%} · {x.net.mean() if len(x) else 0:+5.2f}"


def load():
    B = pd.read_pickle(os.path.join(D, "bt_feats.pkl"))
    B = B[B.crash != 1].copy()
    B["W"] = B.net > 0
    B["yr"] = pd.to_datetime(B.te, unit="ms").dt.year
    B["day"] = pd.to_datetime(B.te, unit="ms").dt.strftime("%Y-%m-%d")
    Rl = pd.read_pickle(os.path.join(D, "real_feats.pkl"))
    Rl = Rl[Rl.crash != 1].copy()
    Rl["W"] = Rl.net > 0
    return B, Rl


def cuts(z25):
    return {k: (0.0 if c == "b_ret1h" else float(np.nanmedian(z25[c]))) for k, c in PRE.items()}


def main():
    B, Rl = load()
    zone = lambda x: x[(x.w_dip > ZLO) & (x.w_dip <= ZHI)]
    print(f"BACKTEST crash-kept {len(B)} · zone {ZLO}–{ZHI} %: 2025 {s(zone(B[B.yr == 2025]))} · 2026 {s(zone(B[B.yr == 2026]))}"
          f" · ≥ 1.4 %: 2025 {s(B[(B.yr == 2025) & (B.w_dip > ZHI)])} · 2026 {s(B[(B.yr == 2026) & (B.w_dip > ZHI)])}")
    z25, z26 = zone(B[B.yr == 2025]), zone(B[B.yr == 2026])
    zr = zone(Rl)
    print(f"REAL (12-10 cohort, crash-kept, rebuilt dip): zone {s(zr)} · rest {s(Rl[Rl.w_dip > ZHI])}")
    K = cuts(z25)
    obs = {}
    print("\nPRE-REGISTERED (cut frozen on the 2025 zone; HIGH = above the cut)")
    for k, c in PRE.items():
        H25, H26, Hr = z25[c] > K[k], z26[c] > K[k], zr[c] > K[k]
        d25 = z25[H25].net.mean() - z25[~H25].net.mean()
        d26 = z26[H26].net.mean() - z26[~H26].net.mean()
        obs[k] = d25
        print(f"{k} (cut {K[k]:.3g}): 2025 HIGH {s(z25[H25])} | LOW {s(z25[~H25])} | Δ {d25:+.2f}   ·   "
              f"2026 HIGH {s(z26[H26])} | LOW {s(z26[~H26])} | Δ {d26:+.2f}   ·   real HIGH {s(zr[Hr])} | LOW {s(zr[~Hr])}")
    y = z25.net.values
    M = {k: (z25[c] > K[k]).values for k, c in PRE.items()}
    def mx(yy):
        return max(abs(yy[m].mean() - yy[~m].mean()) for m in M.values() if 0 < m.sum() < len(m))
    null = np.array([mx(rng.permutation(y)) for _ in range(2000)])
    for k, v in obs.items():
        print(f"  {k}: 2025 Δ {v:+.2f} · family-wise p {np.mean(null >= abs(v)):.3f}")
    # exploratory: every feature, median split inside the 2025 zone, then 2026 + real
    feats = [c for c in B.columns if c.startswith(("k_", "b_")) or c in ("f_rate", "w_prevol", "rs", "own_corr", "acorr", "bear", "dbear", "brsi", "drsi", "hours")]
    feats = [c for c in feats if pd.to_numeric(z25[c], errors="coerce").notna().mean() >= 0.8 and z25[c].nunique() > 4]
    res = []
    for c in feats:
        cut = float(np.nanmedian(z25[c])); H = (z25[c] > cut).values
        res.append((abs(z25[H].net.mean() - z25[~H].net.mean()), c, cut))
    res.sort(key=lambda t: -t[0])
    Ms = [(z25[c] > cut).values for _, c, cut in res]
    nx = np.array([max(abs(yy[m].mean() - yy[~m].mean()) for m in Ms if 0 < m.sum() < len(m)) for yy in (rng.permutation(y) for _ in range(1000))])
    print(f"\nEXPLORATORY: {len(res)} features inside the 2025 zone · best |Δ| {res[0][0]:.2f} · family-wise p {np.mean(nx >= res[0][0]):.3f}")
    for a, c, cut in res[:8]:
        H26, Hr = z26[c] > cut, zr[c] > cut
        d26 = z26[H26].net.mean() - z26[~H26].net.mean()
        print(f"  {c:12s} cut {cut:8.3g} · 2025 Δ {(z25[z25[c] > cut].net.mean() - z25[z25[c] <= cut].net.mean()):+.2f} · 2026 Δ {d26:+.2f}"
              f" (HIGH {s(z26[H26])} | LOW {s(z26[~H26])}) · real HIGH {s(zr[Hr])} | LOW {s(zr[~Hr])}")
    # the same search on BOTH years pooled with year-consistency (screen only)
    print("\nSCREEN on the whole zone (80): both years same sign, |Δ| ≥ 1 in each")
    for c in feats:
        cut = float(np.nanmedian(pd.concat([z25[c], z26[c]])))
        a = [z[z[c] > cut].net.mean() - z[z[c] <= cut].net.mean() for z in (z25, z26)]
        if np.sign(a[0]) == np.sign(a[1]) and min(abs(a[0]), abs(a[1])) >= 1:
            Hr = zr[c] > cut
            print(f"  {c:12s} cut {cut:8.3g} · 2025 Δ {a[0]:+.2f} · 2026 Δ {a[1]:+.2f} · real HIGH {s(zr[Hr])} | LOW {s(zr[~Hr])}")


if __name__ == "__main__":
    main()
