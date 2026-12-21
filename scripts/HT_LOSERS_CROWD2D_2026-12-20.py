#!/usr/bin/env python3
"""HT_LOSERS_CROWD2D (2026-12-20, research only, DECISION_LOG 798) — FRENZY_WILLY_HT losers: what separates them, every watch line,
"bought near the spike high", and the pre-registered crowding × second-variable test (reports/HT_CROWD2D_2026-12-20_PREREG.md).

Cohort (today's stack + exit): the 41 real fills of HT_WL_BT2REAL 12-10 (reports/HT_WL_BT2REAL_2026-12-10_data/real_feats.pkl, net re-priced
at +6 / −4 / 24 h), crash-kept (DL 693) → 33, + every HT fill opened after 2026-12-10 08:56 UTC (as traded, today's stack live), stamps
from scripts/sweep_separators.load_real (master + newest orders export). The 3 admitted refusals (no stamps, no ratio) are out → 44.
Crowding = Binance account long/short ratios at entry from the DL 580 scout cache (reports/.willy_ht_lines_cache.json, run
scripts/scout_willy_ht_lines.py <export> first), frozen cut top > 1.19 OR global > 1.0624.
Run: venv/bin/python -I scripts/HT_LOSERS_CROWD2D_2026-12-20.py   (no network)"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts")]
import sweep_separators as S  # noqa: E402

NEW_AFTER = "2026-12-10T08:56"          # the 12-10 study's last fill (SKYAI 08:55)
FWD_TP6 = "2026-11-21T21:09"            # DL 608 TP +6 re-base (scout cohort)
TOP_CUT, GLOB_CUT = 1.19, 1.0624        # DL 580, frozen
rng = np.random.default_rng(1220)


def cohort():
    d = S.load_real("FRENZY_WILLY_HT")
    rf = pd.read_pickle(os.path.join(R, "reports", "HT_WL_BT2REAL_2026-12-10_data", "real_feats.pkl"))
    rf["k"] = list(zip(rf.pair, rf.op19.astype(str).str.replace(" ", "T")))
    net, keep, wdip = dict(zip(rf.k, rf.net)), set(rf[rf.crash != 1].k), dict(zip(rf.k, rf.w_dip))
    d["k"] = list(zip(d.pair, d.opened_at))
    d = d[[(k in keep) or o > NEW_AFTER for k, o in zip(d.k, d.opened_at)]].reset_index(drop=True)
    d["net"] = [net.get(k, p) for k, p in zip(d.k, d.pnl_percentage)]
    d["W"] = d.net > 0
    d["day"] = d.opened_at.str[:10]
    cache = json.load(open(os.path.join(R, "reports", ".willy_ht_lines_cache.json")))
    ms = (pd.to_datetime(d.opened_at) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    top, glob = [], []
    for p, m in zip(d.pair, ms):
        v = next((v for k, v in cache.items() if k.count("|") == 1 and k.split("|")[0] == p and abs(int(k.split("|")[1]) - m) <= 3000
                  and isinstance(v, list)), [np.nan, np.nan])
        top.append(v[0]); glob.append(v[1])
    d["top"], d["glob"] = np.array(top, float), np.array(glob, float)
    d["crowd"] = np.where(d.top.isna() & d.glob.isna(), "unscored", np.where((d.top > TOP_CUT) | (d.glob > GLOB_CUT), "CROWDED", "not"))
    num = lambda c: pd.to_numeric(d[c], errors="coerce")
    d["dip_any"] = num("entry_frenzy_willy_dip_pct").fillna(pd.Series([wdip.get(k) for k in d.k]))
    d["fill_off"] = (num("entry_price") / num("entry_frenzy_willy_spike_high") - 1) * 100
    d["shape"] = np.where(d.W, "WIN", np.where(d.peak_pnl < 1, "NEVER_WORKED", np.where(d.peak_pnl >= 3, "GAVE_BACK_3+", "MID_1_3")))
    d["dur_min"] = (pd.to_datetime(d.closed_at, format="mixed") - pd.to_datetime(d.opened_at)).dt.total_seconds() / 60
    return d


def g(x):
    return f"{len(x)} · {x.W.mean():.0%} · {x.net.mean():+.2f} · {x.day.nunique()} d" if len(x) else "0"


def auc(M, y):
    out = []
    for j in range(M.shape[1]):
        v = M[:, j]; ok = ~np.isnan(v); vv, yy = v[ok], y[ok]; n1 = yy.sum(); n0 = len(yy) - n1
        if n1 < 3 or n0 < 3:
            out.append(np.nan); continue
        rk = pd.Series(vv).rank().values
        out.append((rk[yy].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return np.array(out)


def screen(d):
    d = d.assign(entry_ls_top=d.top, entry_ls_glob=d.glob)
    cols = [c for c in d.columns if c.startswith("entry_") and pd.to_numeric(d[c], errors="coerce").notna().mean() >= 0.8
            and pd.to_numeric(d[c], errors="coerce").nunique() >= 4]
    M = np.column_stack([pd.to_numeric(d[c], errors="coerce").values for c in cols])
    for name, y in (("losers vs winners", (d.net < 0).values), ("never-worked vs rest", ((d.net < 0) & (d.peak_pnl < 1)).values),
                    ("gave-back / mid losers vs rest", ((d.net < 0) & (d.peak_pnl >= 1)).values)):
        a = auc(M, y); s = np.abs(a - 0.5); obs = np.nanmax(s)
        null = [np.nanmax(np.abs(auc(M, rng.permutation(y)) - 0.5)) for _ in range(300)]
        print(f"\n{name}: N {len(d)} (target {y.sum()}) · {len(cols)} variables · best |AUC−0.5| {obs:.3f} · family-wise p {(np.array(null) >= obs).mean():.2f}")
        for j in np.argsort(-np.nan_to_num(s))[:6]:
            print(f"  {cols[j][6:]:34s} AUC {a[j]:.2f} · target median {np.nanmedian(M[y, j]):.4g} vs {np.nanmedian(M[~y, j]):.4g}")


def inter(y, C, H):
    q = lambda m: y[m].mean() if m.sum() else np.nan
    return (q(H & C) - q(H & ~C)) - (q(~H & C) - q(~H & ~C))


def crowd2d(d):
    d = d[d.crowd != "unscored"].reset_index(drop=True)
    C, y, per, day = (d.crowd == "CROWDED").values, d.net.values, (d.opened_at > NEW_AFTER).values, d.day.values
    num = lambda c: pd.to_numeric(d[c], errors="coerce").values
    pre = {"T1 BTC off 30d high": (num("entry_btc_off30d_high_pct"), "median"), "T2 BTC 24h return": (num("entry_btc_1d_ret_pct"), "sign"),
           "T4 dip depth": (d.dip_any.values.astype(float), "median"), "T5 run %": (num("entry_frenzy_run_pct"), "median")}
    v3 = num("entry_btc_4h_ema50_200_gap_pct")
    print(f"\nT3 BTC 4h EMA50−200 gap: range {np.nanmin(v3):.2f} … {np.nanmax(v3):.2f} — never > 0 on these fills → cannot be tested")
    Hs = {}
    for k, (v, how) in pre.items():
        H = v > 0 if how == "sign" else v > np.nanmedian(v); Hs[k] = H
        print(f"\n{k} ({'> 0' if how == 'sign' else '> median ' + format(np.nanmedian(v), '.3g')} = HIGH)")
        for lab, m in (("HIGH", H), ("LOW", ~H)):
            for p, pm in (("≤12-10", ~per), ("after", per), ("all", np.ones(len(d), bool))):
                a, b = m & pm & C, m & pm & ~C
                f = lambda z: f"{z.sum():2d} · {(y[z] > 0).mean() if z.sum() else 0:4.0%} · {y[z].mean() if z.sum() else 0:+5.2f} · {len(set(day[z]))} d"
                dl = (y[a].mean() - y[b].mean()) if a.sum() and b.sum() else float("nan")
                print(f"  {lab:4s} {p:6s} crowded {f(a)}   not {f(b)}   Δ {dl:+.2f}")
    null = [max(abs(inter(yy, C, H)) for H in Hs.values()) for yy in (rng.permutation(y) for _ in range(2000))]
    for k, H in Hs.items():
        v = inter(y, C, H)
        print(f"{k}: interaction {v:+.2f} · family-wise p {np.mean(np.array(null) >= abs(v)):.3f}")
    res = []
    for c in [c for c in d.columns if c.startswith("entry_")]:
        v = pd.to_numeric(d[c], errors="coerce")
        if v.notna().mean() < 0.8 or v.nunique() <= 4:
            continue
        H = (v > v.median()).values
        if min((H & C).sum(), (H & ~C).sum(), (~H & C).sum(), (~H & ~C).sum()) < 5:
            continue
        res.append((abs(inter(y, C, H)), inter(y, C, H), c, H))
    res.sort(key=lambda t: -t[0])
    nx = [max(abs(inter(yy, C, t[3])) for t in res) for yy in (rng.permutation(y) for _ in range(500))]
    print(f"\nEXPLORATORY crowding × {len(res)} stamps: best |interaction| {res[0][0]:.2f} · family-wise p {np.mean(np.array(nx) >= res[0][0]):.3f}")
    for t in res[:6]:
        print(f"  {t[2][6:]:32s} {t[1]:+.2f}")


def main():
    d = cohort()
    print(f"COHORT today's stack + exit: {g(d)} · losers {(~d.W).sum()} · new since 12-10: {g(d[d.opened_at > NEW_AFTER])}")
    print("\nLOSER SHAPES (peak before the stop)")
    print(d[~d.W].groupby("shape").agg(N=("W", "size"), peak=("peak_pnl", "median"), minutes=("dur_min", "median")).round(1).to_string())
    print("\nCROWDING (frozen DL 580 cut)")
    for nm, x in (("all", d), ("≤ 12-10", d[d.opened_at <= NEW_AFTER]), ("after 12-10", d[d.opened_at > NEW_AFTER])):
        print(f"  {nm:12s} crowded {g(x[x.crowd == 'CROWDED'])} | not {g(x[x.crowd == 'not'])} | unscored {(x.crowd == 'unscored').sum()}")
    s = d[d.crowd != "unscored"]; days = s.day.unique()
    dl = lambda x: x[x.crowd == "CROWDED"].net.mean() - x[x.crowd == "not"].net.mean()
    bs = [dl(pd.concat([s[s.day == q] for q in rng.choice(days, len(days))])) for _ in range(3000)]
    print(f"  Δ crowded − not {dl(s):+.2f} · day-bootstrap 90 % {np.percentile(bs, 5):+.2f} … {np.percentile(bs, 95):+.2f} · P(Δ ≤ 0) {np.mean(np.array(bs) <= 0):.2f}")
    print("\nNEAR_SPIKE_HIGH (fill within 1.4 % of the spike high)")
    print(f"  zone {g(d[d.fill_off > -1.4])} | rest {g(d[d.fill_off <= -1.4])} | unscored {d.fill_off.isna().sum()}")
    print("  decision dip depth (stamp, else the 12-10 rebuild):")
    print(d.groupby(pd.cut(d.dip_any, [0, 1.4, 2, 2.5, 3, 4, 100])).apply(
        lambda x: pd.Series({"N": len(x), "WR": x.W.mean(), "avg": x.net.mean(), "days": x.day.nunique()})).round(2).to_string())
    print("\nALL-VARIABLE W/L SCREEN (entry_* + the two ratios)")
    screen(d)
    print("\nPRE-REGISTERED CROWDING × SECOND VARIABLE (reports/HT_CROWD2D_2026-12-20_PREREG.md)")
    crowd2d(d)


if __name__ == "__main__":
    main()
