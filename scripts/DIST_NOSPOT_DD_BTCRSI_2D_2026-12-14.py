#!/usr/bin/env python3
"""DIST + NOSPOT × (BTC ≤ −20 % under its 30-day high ∧ BTC 5m RSI ≥ 60) — Addendum 1 of the pre-registered 2D entry-filter test
(reports/EXH_DD_BTCRSI_2D_2026-12-14_PREREG.md). Zone, sensitivities and the six legs FROZEN (copied from scripts/EXH_DD_BTCRSI_2D_2026-12-14.py).
Research only. Per sleeve: batch (B30 today's stack, newest export) first, then the backtest (decides).
Usage: venv/bin/python -I scripts/DIST_NOSPOT_DD_BTCRSI_2D_2026-12-14.py <orders export>"""
import json
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
OUT = os.path.join(R, "reports", "DIST_NOSPOT_DD_BTCRSI_2026-12-14_data")
os.makedirs(OUT, exist_ok=True)
TH = json.load(open(os.path.join(R, "trading_config.json")))["thresholds"]          # sleeve sizes live under "thresholds"
XS = {"DIST": TH["distribution_invest_mult"] * 0.24375 * TH["distribution_lev_mult"] * 20,
      "NOSPOT": TH["nospot_invest_mult"] * 0.24375 * TH["nospot_lev_mult"] * 20}
DD, RSI = -20.0, 60.0
SENS = ((-25.0, 60.0, "drawdown ≤ −25 %"), (-20.0, 55.0, "RSI ≥ 55"))


def get(url):
    for _ in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                w = int(r.headers.get("X-MBX-USED-WEIGHT-1M") or 0)
                return json.loads(r.read()), w
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):
                raise SystemExit(f"Binance {e.code} — stop")
            time.sleep(10)
        except Exception:
            time.sleep(10)
    raise SystemExit("fetch failed")


def btc_prev_dd30():
    f = os.path.join(OUT, "btc_1d_fapi.json")
    if not os.path.exists(f):
        d, _ = get("https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=1d&limit=1500")
        json.dump(d, open(f, "w"))
    k = pd.DataFrame(json.load(open(f))).iloc[:, :5].astype(float)
    k.columns = ["t", "o", "h", "l", "c"]
    k.index = pd.to_datetime(k.t, unit="ms")
    return ((k.c / k.h.rolling(30).max() - 1) * 100).shift(1)        # the LAST CLOSED daily close, known all day d


def btc_rsi5():
    """BTCUSDT fapi 5m closes 2023-06-01 → 2026-12-09 (B28 cache from 2024-05 + an own fetch before it) → the engine's RSI (entry_feature_factory)."""
    f = os.path.join(OUT, "btc_5m_2023_2024.pkl")
    if not os.path.exists(f):
        rows, s, end = [], int(pd.Timestamp("2023-06-01").value // 10**6), int(pd.Timestamp("2024-05-02").value // 10**6)
        while s < end:
            d, w = get(f"https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=5m&startTime={s}&limit=1500")
            if not d:
                break
            rows += d; s = d[-1][0] + 300_000
            time.sleep(0.6 if w < 600 else 30)
        pd.DataFrame([[x[0], float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])] for x in rows],
                     columns=["open_time", "o", "h", "l", "c", "vol"]).to_pickle(f)
    a = pd.read_pickle(f)
    b = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "btc_5m_2024.pkl"))
    k = pd.concat([a, b]).drop_duplicates("open_time", keep="last").sort_values("open_time")
    gaps = np.diff(k.open_time.values)
    import entry_feature_factory as EF
    kk = k.assign(t=pd.to_datetime(k.open_time, unit="ms")).set_index("t")[["o", "h", "l", "c", "vol"]]
    rsi = EF._ind(kk).rsi
    return k.open_time.values.astype("int64") + 300_000, rsi.values, int((gaps != 300_000).sum())


def rsi_at(close_ms, rsi, te):
    i = np.searchsorted(close_ms, np.asarray(te, "int64"), side="right") - 1          # last 5m bar closed at / before the entry
    return np.where(i >= 0, rsi[np.clip(i, 0, len(rsi) - 1)], np.nan)


def episodes(days, gap=3):
    ds, n, last = sorted(set(pd.to_datetime(list(days)))), 0, None
    for d in ds:
        if last is None or (d - last).days > gap:
            n += 1
        last = d
    return n


def path(net, cl, d0, d1, X):
    days = pd.date_range(d0, d1)
    r = pd.Series(np.asarray(net, float) * X / 100).groupby(pd.to_datetime(pd.Series(list(cl))).dt.normalize().values).sum().reindex(days).fillna(0.0)
    e = np.r_[1.0, (1 + r).cumprod().values]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100


def s(g, col="net"):
    x = g[col]
    return f"{len(g)} · {(x > 0).mean():.0%} · {x.mean():+.2f} · Σ {x.sum():+.1f} · {g.day.nunique()} d" if len(g) else "0"


def row(g, z, d0, d1, X, lab):
    b = path(g.net, g.cl, d0, d1, X); a = path(g.net[~z], g.cl[~z], d0, d1, X)
    return (f"| {lab} | {s(g[z])} | {s(g[~z])} | {g.net.sum():+.1f} → {g.net[~z].sum():+.1f} | {b[0]:+.3f} → {a[0]:+.3f} | "
            f"{b[1]:.1f} → {a[1]:.1f} | {b[2]:.1f} → {a[2]:.1f} |")


HDR = "| set | zone N · WR · avg · Σ · days | rest | total % before → after | DCR %/day | max DD % | worst day % |\n|---|---|---|---|---|---|---|"


def legs(b, z, BE, d0, d1, X, rng):
    Z = b[z]
    out = {"N": len(Z)}
    if len(Z) == 0:
        return out, {}
    dsum = Z.groupby("day").net.agg(["sum", "size"]); S, N = dsum["sum"].values, dsum["size"].values
    m = [S[i].sum() / N[i].sum() for i in (rng.integers(0, len(S), len(S)) for _ in range(4000))]
    lo, hi = np.percentile(m, [2.5, 97.5])
    loss = Z[Z.net < 0]
    sd = (loss.groupby("day").net.sum().min() / loss.net.sum()) if len(loss) else 0
    sp = (loss.groupby("pair").net.sum().min() / loss.net.sum()) if len(loss) else 0
    hy = Z.groupby("hl").net.agg(["size", "mean"]); hq = hy[hy["size"] >= 5]
    ne = episodes(Z.day)
    pb, pa = path(b.net, b.cl, d0, d1, X), path(b.net[~z], b.cl[~z], d0, d1, X)
    L = {"① WR < breakeven": (Z.net > 0).mean() < BE, "② avg < 0, 95 % day CI below 0": hi < 0,
         "③ ≥ 8 days ∧ ≥ 3 episodes ∧ no day / pair ≥ 50 % of loss": Z.day.nunique() >= 8 and ne >= 3 and sd < .5 and sp < .5,
         "④ N ≥ 15": len(Z) >= 15, "⑤ negative in ≥ 2/3 of half-years with ≥ 5 zone fills": len(hq) > 0 and (hq["mean"] < 0).sum() / len(hq) >= 2 / 3,
         "⑥ DCR up ∧ max DD not worse": pa[0] > pb[0] and pa[1] >= pb[1] - 1e-9}
    out.update(lo=lo, hi=hi, sd=sd, sp=sp, ne=ne, hy=hy, hq=hq, pb=pb, pa=pa, wr=(Z.net > 0).mean(), avg=Z.net.mean(), days=Z.day.nunique(),
               topday=(loss.groupby("day").net.sum().idxmin() if len(loss) else None), toppair=(loss.groupby("pair").net.sum().idxmin() if len(loss) else None))
    return out, L


def verdict(L, n):
    if n < 15:
        return "TOO FEW TO JUDGE (< 15 backtest zone fills)"
    if all(L.values()):
        return "FILTER CANDIDATE"
    if L["① WR < breakeven"] and L["③ ≥ 8 days ∧ ≥ 3 episodes ∧ no day / pair ≥ 50 % of loss"] and L["④ N ≥ 15"] and L["⑥ DCR up ∧ max DD not worse"]:
        return "OBSERVE / HALF-SIZE CANDIDATE"
    return "REFUTED"


def batch(name, strat, d0, prev, st, X):
    P = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"), parse_dates=["o", "cl"])
    allN = (P.s == strat).sum()
    P = P[(P.s == strat) & (P.blk.fillna("") == "") & P.net.notna()].copy()
    P["k"] = P.pair + "|" + P.o.astype(str).str[:16]
    P["brsi"] = P.k.map(pd.to_numeric(st.entry_btc_rsi_closed, errors="coerce"))
    P["stamp_dd"] = P.k.map(pd.to_numeric(st.entry_btc_off30d_high_pct, errors="coerce"))
    P["day"] = P.o.dt.normalize(); P["dd"] = P.day.map(prev)
    print(f"\n### {name} — ① batch B30 (today's stack, in-sample to nothing: the zone was frozen on EXH)\n")
    print(f"today_stack rows {allN} → kept {len(P)} · RSI stamp coverage {P.brsi.notna().mean():.0%} · previous-close drawdown "
          f"{P.dd.min():.1f} … {P.dd.max():.1f} % (live stamp {P.stamp_dd.min():.1f} … {P.stamp_dd.max():.1f} %) · BTC RSI {P.brsi.min():.1f} … {P.brsi.max():.1f}")
    print(f"fills with previous-close drawdown ≤ −20 %: {(P.dd <= DD).sum()} · with RSI ≥ 60: {(P.brsi >= RSI).sum()}\n")
    print(HDR)
    d1 = "2026-12-14"
    print(row(P, ((P.dd <= DD) & (P.brsi >= RSI)).values, d0, d1, X, f"batch {d0[5:]} → 12-14 (main, previous-close drawdown)"))
    print(row(P, ((P.stamp_dd <= DD) & (P.brsi >= RSI)).values, d0, d1, X, "batch — live stamp drawdown (beside)"))
    for dd, rs, lab in SENS:
        print(row(P, ((P.dd <= dd) & (P.brsi >= rs)).values, d0, d1, X, f"batch — {lab}"))
    z = ((P.dd <= DD) & (P.brsi >= RSI)).values
    t = P[P.day == pd.Timestamp("2026-12-14")]
    zt = ((t.dd <= DD) & (t.brsi >= RSI)).values
    print(f"\ntoday 12-14 (UTC): {len(t)} fills, {zt.sum()} in the zone · Σ {t.net.sum():+.2f} → {t.net[~zt].sum():+.2f}")
    return P, z


def backtest(name, b, d1, X, rng, src):
    print(f"\n### {name} — ② backtest (decides)\n\nsource: {src}")
    b = b.copy()
    b["day"] = pd.to_datetime(b.entry_ms, unit="ms").dt.normalize()
    b["cl"] = b.day                                         # entry day = booking day (holds ≤ 24 h; template / DL 726 convention)
    b["hl"] = b.day.dt.year.astype(str) + np.where(b.day.dt.month <= 6, "-H1", "-H2")
    w, l_ = b.net[b.net > 0].mean(), -b.net[b.net <= 0].mean(); BE = l_ / (w + l_)
    d0 = b.day.min()
    print(f"kept fills {len(b)} · {b.day.min():%Y-%m-%d} → {b.day.max():%Y-%m-%d} · WR {(b.net > 0).mean():.1%} · avg {b.net.mean():+.2f} · "
          f"breakeven WR {BE:.1%} (avg win {w:+.2f} / avg loss {-l_:+.2f}) · X {X:.4f} · BTC RSI coverage {b.btc_rsi5.notna().mean():.1%} · "
          f"drawdown coverage {b.dd.notna().mean():.1%}")
    res = {}
    for dd, rs, lab in ((DD, RSI, "MAIN ≤ −20 % ∧ RSI ≥ 60"),) + SENS:
        z = ((b.dd <= dd) & (b.btc_rsi5 >= rs)).values
        o, L = legs(b, z, BE, d0, d1, X, rng)
        res[lab] = (o, L, z)
        print(f"\n**{lab}** — zone {s(b[z])} vs rest {s(b[~z])}")
        if o["N"] == 0:
            continue
        print(f"- 95 % day-block CI of the zone mean {o['lo']:+.2f} … {o['hi']:+.2f} · episodes {o['ne']} · largest day {o['sd']:.0%} ({o['topday']:%Y-%m-%d}) / "
              f"pair {o['sp']:.0%} ({o['toppair']}) of the zone loss")
        print("- half-years (zone): " + " · ".join(f"{h} {int(r_['size'])} · {r_['mean']:+.2f}" for h, r_ in o["hy"].iterrows()))
        print(f"- blocking: total {b.net.sum():+.0f} → {b.net[~z].sum():+.0f} · DCR {o['pb'][0]:+.3f} → {o['pa'][0]:+.3f} · max DD {o['pb'][1]:.1f} → {o['pa'][1]:.1f}"
              f" · worst day {o['pb'][2]:.1f} → {o['pa'][2]:.1f}")
        print("- legs: " + " · ".join(f"{k} {'✓' if v else '✗'}" for k, v in L.items()))
        print(f"- verdict at this cut: {verdict(L, o['N'])}")
    dsplit = b[b.dd <= DD]
    print(f"\ncontext inside the drawdown (≤ −20 %): RSI ≥ 60 {s(dsplit[dsplit.btc_rsi5 >= RSI])} · RSI < 60 {s(dsplit[dsplit.btc_rsi5 < RSI])} · "
          f"outside the drawdown RSI ≥ 60 {s(b[(b.dd > DD) & (b.btc_rsi5 >= RSI)])}")
    o, L, _ = res["MAIN ≤ −20 % ∧ RSI ≥ 60"]
    v = verdict(L, o["N"]) if L else "TOO FEW TO JUDGE (0 zone fills)"
    print(f"\n**VERDICT {name}: {v}**")
    return v, o, BE


def main(exp):
    rng = np.random.default_rng(14)
    prev = btc_prev_dd30()
    close_ms, rsi, ngap = btc_rsi5()
    print(f"BTC 5m series: {len(rsi)} bars, {ngap} non-5m gaps · daily drawdown from {prev.dropna().index.min():%Y-%m-%d}")
    # RSI parity vs the EXH file (B28)
    e = pd.read_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_btc_rsi5.csv")).drop_duplicates(["pair", "entry_ms"])
    e["mine"] = rsi_at(close_ms, rsi, e.entry_ms.values)
    dif = (e.mine - e.btc_rsi5).abs()
    print(f"RSI parity vs exh_btc_rsi5.csv: {len(e)} rows · max |Δ| {dif.max():.4f} · within 0.01 on {(dif < 0.01).mean():.1%}")
    o = pd.read_csv(exp, low_memory=False)
    o["k"] = o.pair + "|" + o.opened_at.str.replace("T", " ").str[:16]
    summary = []
    # ── DIST
    st = o[o.entry_strategy == "DISTRIBUTION_SHORT"].set_index("k")
    batch("DIST", "DISTRIBUTION_SHORT", "2026-11-18", prev, st, XS["DIST"])
    b = pd.read_csv(os.path.join(R, "reports", "THEORY6_ADD1_2026-12-14_data", "bt_dist.csv.gz"), usecols=["pair", "te", "net0"])
    b = b.rename(columns={"te": "entry_ms", "net0": "net"})
    b["btc_rsi5"] = rsi_at(close_ms, rsi, b.entry_ms.values)
    b["dd"] = pd.to_datetime(b.entry_ms, unit="ms").dt.normalize().map(prev)
    v, oo, BE = backtest("DIST", b, pd.Timestamp("2026-11-18"), XS["DIST"], rng,
                         "reports/THEORY6_ADD1_2026-12-14_data/bt_dist.csv.gz (net0 = today's Exit B; the 1,493 kept on today's stack = RSI1h ≥ 74.07 "
                         "minus the DL 651 crash-funding blocks, = DL 752 set)")
    summary.append(("DIST", v, oo, BE))
    # ── NOSPOT
    st = o[o.entry_strategy == "NOSPOT_SHORT"].set_index("k")
    batch("NOSPOT", "NOSPOT_SHORT", "2026-12-11", prev, st, XS["NOSPOT"])
    d = pd.read_pickle(os.path.join(R, "reports", "NOSPOT_SLEEVE2_2026-12-11_data", "bt_trades.pkl"))
    d = d[(d.vd >= TH["nospot_vol_decay_min"]) & (d.glA_chg1h >= TH["nospot_gla_chg1h_min"])][["pair", "entry_ms", "net"]].copy()
    d["btc_rsi5"] = rsi_at(close_ms, rsi, d.entry_ms.values)
    d["dd"] = pd.to_datetime(d.entry_ms, unit="ms").dt.normalize().map(prev)
    v, oo, BE = backtest("NOSPOT", d, pd.Timestamp("2026-11-16"), XS["NOSPOT"], rng,
                         "reports/NOSPOT_SLEEVE2_2026-12-11_data/bt_trades.pkl (2,699 no-spot EXH signals, net = today's EXH exit) filtered to today's "
                         "NOSPOT rule vd ≥ 0.9685 ∧ glA_chg1h ≥ 0 (= DL 727 cell, 543)")
    summary.append(("NOSPOT", v, oo, BE))
    print("\n### summary")
    for n, v, oo, BE in summary:
        if oo.get("N"):
            print(f"{n}: zone {oo['N']} · {oo['wr']:.0%} (BE {BE:.0%}) · {oo['avg']:+.2f} · CI {oo['lo']:+.2f} … {oo['hi']:+.2f} · DCR {oo['pb'][0]:+.3f} → {oo['pa'][0]:+.3f} · "
                  f"max DD {oo['pb'][1]:.1f} → {oo['pa'][1]:.1f} → {v}")


if __name__ == "__main__":
    main(sys.argv[1])
