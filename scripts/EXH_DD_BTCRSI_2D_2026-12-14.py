#!/usr/bin/env python3
"""EXH × (BTC ≤ −20 % under its 30-day high ∧ BTC 5m RSI ≥ 60) — the pre-registered 2D entry filter test
(reports/EXH_DD_BTCRSI_2D_2026-12-14_PREREG.md). Research only. Batch (today's stack, newest export) first, then the 2-year backtest (decides).
Usage: venv/bin/python -I scripts/EXH_DD_BTCRSI_2D_2026-12-14.py <orders export>"""
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X = 0.5 * 0.24375 * 5
DD, RSI = -20.0, 60.0
SENS = ((-25.0, 60.0, "drawdown ≤ −25 %"), (-20.0, 55.0, "RSI ≥ 55"))
rng = np.random.default_rng(14)


def btc_prev_dd30():
    k = pd.DataFrame(json.load(urllib.request.urlopen("https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=1d&limit=1500", timeout=30))).iloc[:, :5].astype(float)
    k.columns = ["t", "o", "h", "l", "c"]
    k.index = pd.to_datetime(k.t, unit="ms")
    return ((k.c / k.h.rolling(30).max() - 1) * 100).shift(1)        # the LAST CLOSED daily close, known at any time of day d


def episodes(days, gap=3):
    ds, n, last = sorted(set(pd.to_datetime(list(days)))), 0, None
    for d in ds:
        if last is None or (d - last).days > gap:
            n += 1
        last = d
    return n


def path(net, cl, d0, d1):
    days = pd.date_range(d0, d1)
    r = pd.Series(np.asarray(net, float) * X / 100).groupby(pd.to_datetime(pd.Series(list(cl))).dt.normalize().values).sum().reindex(days).fillna(0.0)
    e = np.r_[1.0, (1 + r).cumprod().values]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100


def s(g, col):
    x = g[col]
    return f"{len(g)} · {(x > 0).mean():.0%} · {x.mean():+.2f} · Σ {x.sum():+.1f} · {g.day.nunique()} d" if len(g) else "0"


def block_table(g, col, z, cl, d0, d1, lab):
    b = path(g[col], g[cl], d0, d1); a = path(g[col][~z], g[cl][~z], d0, d1)
    print(f"| {lab} | {s(g, col)} | {s(g[~z], col)} | {g[col].sum():+.1f} → {g[col][~z].sum():+.1f} | {b[0]:+.3f} → {a[0]:+.3f} | {b[1]:.1f} → {a[1]:.1f} | {b[2]:.1f} → {a[2]:.1f} |")


def main(exp):
    prev = btc_prev_dd30()
    # ── batch (today's stack)
    P = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"), parse_dates=["o", "cl"])
    P = P[(P.s == "EXHAUSTION_SHORT") & (P.blk.fillna("") == "") & P.net.notna()].copy()
    o = pd.read_csv(exp, low_memory=False)
    o = o[o.entry_strategy == "EXHAUSTION_SHORT"]
    o["k"] = o.pair + "|" + o.opened_at.str.replace("T", " ").str[:16]
    P["k"] = P.pair + "|" + P.o.astype(str).str[:16]
    st = o.set_index("k")
    P["brsi"] = P.k.map(pd.to_numeric(st.entry_btc_rsi_closed, errors="coerce"))
    P["stamp_dd"] = P.k.map(pd.to_numeric(st.entry_btc_off30d_high_pct, errors="coerce"))
    P["day"] = P.o.dt.normalize(); P["dd"] = P.day.map(prev)
    P["lday"] = (P.cl - pd.Timedelta(hours=3)).dt.normalize()
    print(f"BATCH: EXH kept {len(P)} · BTC RSI stamp coverage {P.brsi.notna().mean():.0%} · previous-close drawdown range {P.dd.min():.1f} … {P.dd.max():.1f} %")
    z = ((P.dd <= DD) & (P.brsi >= RSI)).values
    print("\n| set | before N · WR · avg | after (zone blocked) | total % | DCR %/day | max DD | worst day |\n|---|---|---|---|---|---|---|")
    block_table(P, "net", z, "cl", "2026-11-18", "2026-12-14", "batch 11-18 → 12-14 (main)")
    for dd, rs, lab in SENS:
        block_table(P, "net", ((P.dd <= dd) & (P.brsi >= rs)).values, "cl", "2026-11-18", "2026-12-14", f"batch — {lab}")
    print(f"\nbatch zone: {s(P[z], 'net')}")
    t = P[P.lday == pd.Timestamp("2026-12-14")]
    zt = ((t.dd <= DD) & (t.brsi >= RSI)).values
    print("\nTODAY (12-14, local day) EXH fills:")
    for r_, zz in zip(t.itertuples(), zt):
        print(f"   {r_.pair:14} {r_.o:%H:%M} UTC · BTC RSI {r_.brsi:.1f} · BTC dd {r_.dd:.1f} % · net {r_.net:+.2f} · {'BLOCKED' if zz else 'kept'}")
    print(f"   today before Σ {t.net.sum():+.2f} → after Σ {t.net[~zt].sum():+.2f}")
    # ── backtest
    b = pd.read_csv(os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data", "bt_tp_state.csv"))
    r = pd.read_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_btc_rsi5.csv")).drop_duplicates(["pair", "entry_ms"])
    b = b.merge(r, on=["pair", "entry_ms"], how="left")
    kept = pd.read_csv(os.path.join(R, "reports", "THEORY6_ADD1_2026-12-14_data", "bt_exh.csv.gz"), usecols=["pair", "te"])   # (fix) the 1,672 kept on today's stack (PREREG)
    b = b.merge(kept.rename(columns={"te": "entry_ms"}).drop_duplicates(), on=["pair", "entry_ms"], how="inner")
    print(f"backtest cohort: {len(b)} kept fills (PREREG: 1,672)")
    b["day"] = pd.to_datetime(b.entry_ms, unit="ms").dt.normalize(); b["dd"] = b.day.map(prev)
    b["cl"] = b.day                                                     # backtest: entry day as booking day (EXH holds ≤ 24 h), as DL 726
    w, l_ = b.w7[b.w7 > 0].mean(), -b.w7[b.w7 <= 0].mean(); BE = l_ / (w + l_)
    z = ((b.dd <= DD) & (b.btc_rsi5 >= RSI)).values; Z = b[z]
    dsum = Z.groupby("day").w7.agg(["sum", "size"]); S, N = dsum["sum"].values, dsum["size"].values
    m = [S[i].sum() / N[i].sum() for i in (rng.integers(0, len(S), len(S)) for _ in range(4000))]
    lo, hi = np.percentile(m, [2.5, 97.5])
    loss = Z[Z.w7 < 0]; sd = (loss.groupby("day").w7.sum().min() / loss.w7.sum()) if len(loss) else 0; sp = (loss.groupby("pair").w7.sum().min() / loss.w7.sum()) if len(loss) else 0
    hy = Z.groupby("hl").w7.agg(["size", "mean"]); hq = hy[hy["size"] >= 5]
    ne = episodes(Z.day)
    d0, d1 = b.day.min(), pd.Timestamp("2026-12-11")
    pb, pa = path(b.w7, b.cl, d0, d1), path(b.w7[~z], b.cl[~z], d0, d1)
    legs = {"① WR < breakeven": (Z.w7 > 0).mean() < BE, "② avg < 0, 95 % day CI below 0": hi < 0,
            "③ ≥ 8 days ∧ ≥ 3 episodes ∧ no day / pair ≥ 50 % of loss": Z.day.nunique() >= 8 and ne >= 3 and sd < .5 and sp < .5,
            "④ N ≥ 15": len(Z) >= 15, "⑤ negative in ≥ 2/3 of half-years with ≥ 5 zone fills": len(hq) > 0 and (hq["mean"] < 0).sum() / len(hq) >= 2 / 3,
            "⑥ DCR up ∧ max DD not worse": pa[0] > pb[0] and pa[1] >= pb[1] - 1e-9}
    print(f"\nBACKTEST (decides): zone {s(Z, 'w7')} vs rest {s(b[~z], 'w7')} · breakeven WR {BE:.1%} · zone mean 95 % day CI {lo:+.2f} … {hi:+.2f} · "
          f"episodes {ne} · largest day {sd:.0%} / pair {sp:.0%} of the zone loss")
    print("half-years (zone):", " · ".join(f"{h} {int(r_['size'])} · {r_['mean']:+.2f}" for h, r_ in hy.iterrows()))
    print(f"max DD exact {pb[1]:.4f} → {pa[1]:.4f}")
    print(f"blocking: total {b.w7.sum():+.0f} → {b.w7[~z].sum():+.0f} · DCR {pb[0]:+.3f} → {pa[0]:+.3f} · max DD {pb[1]:.1f} → {pa[1]:.1f} · worst day {pb[2]:.1f} → {pa[2]:.1f}")
    print("legs:", " · ".join(f"{k} {'✓' if v else '✗'}" for k, v in legs.items()))
    for dd, rs, lab in SENS:
        zz = ((b.dd <= dd) & (b.btc_rsi5 >= rs)).values; pz = path(b.w7[~zz], b.cl[~zz], d0, d1)
        print(f"sensitivity {lab}: zone {s(b[zz], 'w7')} · blocking DCR {pb[0]:+.3f} → {pz[0]:+.3f} · max DD {pb[1]:.1f} → {pz[1]:.1f}")
    verdict = ("FILTER CANDIDATE" if all(legs.values()) else
               "OBSERVE / HALF-SIZE CANDIDATE" if (legs["① WR < breakeven"] and legs["③ ≥ 8 days ∧ ≥ 3 episodes ∧ no day / pair ≥ 50 % of loss"] and legs["④ N ≥ 15"] and legs["⑥ DCR up ∧ max DD not worse"]) else "REFUTED")
    print(f"\nVERDICT: {verdict}")


if __name__ == "__main__":
    main(sys.argv[1])
