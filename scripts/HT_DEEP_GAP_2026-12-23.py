#!/usr/bin/env python3
"""HT_DEEP_GAP (2026-12-23, research only) — WILLY_HT entries with futures >= 1 % below spot: did spot run ahead (SPOT_LED) or did futures flush (FLUSH)?
Definitions frozen in reports/HT_DEEP_GAP_2026-12-23_PREREG.md. Run: venv/bin/python -I scripts/HT_DEEP_GAP_2026-12-23.py -> reports/HT_DEEP_GAP_2026-12-23_raw.md"""
import importlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts")]
G = importlib.import_module("HT_GAP_ENTRY_2026-12-21")
D, P = G.D, G.P
MIN, M5 = 60_000, 300_000
OUT = os.path.join(R, "reports", "HT_DEEP_GAP_2026-12-23_data")
RNG = np.random.default_rng(20261223)
SETS = ["REAL master", "REAL batch", "BT 2025", "BT 2026"]


def kl(kind, pair, t):
    """5m closes [open_ms, close], entry - 2 h ... + 2 h. kind: klines (futures) / indexPriceKlines (spot index). Cached."""
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, f"{kind}_{pair}_{t}.npy")
    if os.path.exists(f):
        return np.load(f)
    key = "symbol" if kind == "klines" else "pair"
    u = f"https://fapi.binance.com/fapi/v1/{kind}?{key}={pair}&interval=5m&startTime={(t // M5) * M5 - 7_200_000}&limit=48"
    for _ in range(3):
        try:
            r = urllib.request.urlopen(u, timeout=15)
            a = np.array([[float(x[0]), float(x[4])] for x in json.load(r)])
            if int(r.headers.get("x-mbx-used-weight-1m", "0") or 0) > 900:
                time.sleep(61 - time.time() % 60)
            if len(a):
                np.save(f, a)
            return a if len(a) else None
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):
                raise SystemExit(f"Binance {e.code} - stopped")
            return None
        except Exception:
            time.sleep(2)
    return None


def feats(pair, t):
    m = (int(t) // MIN) * MIN
    f, s, p = kl("klines", pair, int(t)), kl("indexPriceKlines", pair, int(t)), P.prem(pair, int(t))
    if f is None or s is None or p is None:
        return None
    x = pd.DataFrame(f, columns=["o", "fut"]).merge(pd.DataFrame(s, columns=["o", "spot"])).merge(pd.DataFrame(p[:, :2], columns=["o", "prem"]))
    pre = x[x.o + M5 <= m].tail(12)
    if len(pre) < 12 or pre.o.iloc[-1] - pre.o.iloc[0] != 11 * M5:
        return None
    post = x[(x.o >= pre.o.iloc[-1]) & (x.o <= pre.o.iloc[-1] + 12 * M5)]
    top = pre.loc[pre.fut.idxmax()]
    return dict(P0x=pre.prem.iloc[-1], gtop=top.prem, turned=pre.spot.iloc[-1] < pre.spot.max(),
                spot60=(pre.spot.iloc[-1] / pre.spot.iloc[0] - 1) * 100, fut60=(pre.fut.iloc[-1] / pre.fut.iloc[0] - 1) * 100,
                aspot=(post.spot.iloc[-1] / post.spot.iloc[0] - 1) * 100, afut=(post.fut.iloc[-1] / post.fut.iloc[0] - 1) * 100,
                aprem=post.prem.iloc[-1] - post.prem.iloc[0])


def main():
    d = G.load()
    d = d[~((d.P0 > -1.0) & (d.P0 <= -0.5))].reset_index(drop=True)   # today's stack: the DL 804 band never trades
    W, Lz = d[d.today > 0].today.mean(), abs(d[d.today <= 0].today.mean())
    be = Lz / (W + Lz) * 100
    c = d[d.P0 <= -1.0].copy()
    fx = {i: feats(r.pair, r.t) for i, r in c.iterrows()}
    c = c.join(pd.DataFrame.from_dict({i: v for i, v in fx.items() if v}, orient="index"))
    bad = c[c.gtop.isna()]
    k = c[c.gtop.notna()].copy()
    assert (abs(k.P0x - k.P0) < 1e-9).all()
    k["led"], k["turn"] = k.gtop <= -1.0, (k.gtop <= -1.0) & k.turned.astype(bool)
    L = ["# HT_DEEP_GAP 2026-12-23 — raw", "", f"Fills on today's stack {len(d)} · gap <= -1 %: {len(c)} · unreadable {len(bad)} · deeper than -10 %: {int((c.P0 <= -10).sum())} · breakeven WR {be:.1f} %", ""]
    L += ["| set | all gap <= -1 | FLUSH | SPOT_LED (T1) | SPOT_LED_TURNED (T2) |", "|---|---|---|---|---|"]
    for s in SETS + ["REAL all", "BT all", "ALL"]:
        a = k if s == "ALL" else k[k.set.str.startswith(s.split()[0])] if s.endswith("all") else k[k.set == s]
        L.append(f"| {s} | {G.g(a)} | {G.g(a[~a.led])} | {G.g(a[a.led])} | {G.g(a[a.turn])} |")
    L += ["", "Mechanism, 60 min after the entry bar (median): "]
    for n, a in (("FLUSH", k[~k.led]), ("SPOT_LED", k[k.led]), ("SPOT_LED_TURNED", k[k.turn])):
        L.append(f"- {n}: N {len(a)} · spot {a.aspot.median():+.2f} % · futures {a.afut.median():+.2f} % · gap change {a.aprem.median():+.2f} pts · before the entry (60 min): spot {a.spot60.median():+.1f} %, futures {a.fut60.median():+.1f} %")
    for col, name in (("led", "T1 SPOT_LED"), ("turn", "T2 SPOT_LED_TURNED")):
        b = k[k[col]]
        L += ["", f"## {name} blocked", "", "| set | %/fill before -> after | N | DCR %/day | max DD | worst day |", "|---|---|---|---|---|---|"]
        for s in SETS:
            a = d[d.set == s]
            m = a.index.isin(b.index)
            z0, z1 = D.dcr(a.t, a.today), D.dcr(a.t, np.where(m, 0.0, a.today))
            L.append(f"| {s} | {a.today.mean():+.2f} -> {a[~m].today.mean():+.2f} | {len(a)} -> {(~m).sum()} | {z0[0]:+.2f} -> {z1[0]:+.2f} | {z0[1]:.1f} -> {z1[1]:.1f} | {z0[2]:.1f} -> {z1[2]:.1f} |")
        g = b.groupby("day").today.agg(["sum", "size"])
        i = RNG.integers(0, len(g), (4000, len(g)))
        pn = (g["sum"].values[i].sum(1) / g["size"].values[i].sum(1) < 0).mean()
        ls = b[b.today < 0]
        tot = -ls.today.sum()
        td, tp = [(-ls.groupby(q).today.sum()).max() / tot * 100 for q in ("day", "pair")]
        x, n = k.today.values, len(b)
        obs = b.today.mean() - k[~k[col]].today.mean()
        sh = np.array([(lambda q: q[:n].mean() - q[n:].mean())(RNG.permutation(x)) for _ in range(10000)])
        real = b[b.set.str.startswith("REAL")]
        loo = [b.drop(j).today.mean() for j in b.index]
        w = (b.today > 0).mean() * 100
        L += ["", f"{G.g(b)} · WR vs breakeven {w:.0f} / {be:.1f} {'pass' if w < be else 'FAIL'} · P(avg<0) {pn:.3f} {'pass' if pn >= .95 else 'FAIL'} · days {len(g)} top day {td:.0f} % pair {tp:.0f} % "
              f"{'pass' if len(g) >= 8 and max(td, tp) < 50 else 'FAIL'} · N {n} {'pass' if n >= 15 else 'FAIL'} · BT25 {b[b.set == 'BT 2025'].today.mean():+.2f} · BT26 {b[b.set == 'BT 2026'].today.mean():+.2f} · real {G.g(real)} · "
              f"vs other gap fills {obs:+.2f}, shuffle p {(sh <= obs).mean():.3f} · leave-one-out {min(loo):+.2f} … {max(loo):+.2f}"]
    t = 1798010412000
    L += ["", f"DIA 12-23 (motivating, not counted): {feats('DIAUSDT', t)}"]
    open(os.path.join(R, "reports", "HT_DEEP_GAP_2026-12-23_raw.md"), "w").write("\n".join(L) + "\n")
    k.to_csv(os.path.join(OUT, "fills.csv"), index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
