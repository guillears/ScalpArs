#!/usr/bin/env python3
"""Short after a same-coin long stop (pre-registered: reports/SHORT_AFTER_LONG_STOP_2026-12-19_PREREG.md). Research only.

Shorts (backtest, today's stack) = DL 769 loaders exh_bt() / dist_bt() (scripts/SHORT_AFTER_BTC_DROP_2026-12-17.py).
Trigger longs = HT today's-stack G-363 (reports/HT_REGIME_2026-12-14_data/ht_signals_g363.csv) + plain WILLY from
reports/BASELINE_TRADES_WILLY_HT_2026-11-18.csv. Real fills = the current batch on TODAY's filters (B30 today_stack + later booked).
Usage: venv/bin/python -I scripts/SHORT_AFTER_LONG_STOP_2026-12-19.py <orders export>"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = 3_600_000
DAY = 86_400_000
OUT = os.path.join(R, "reports", "SHORT_AFTER_LONG_STOP_2026-12-19.md")
rng = np.random.default_rng(19)


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


SB = _mod("SB", "SHORT_AFTER_BTC_DROP_2026-12-17.py")


def write_keep(path, text, marker):
    """write the generated part; keep the hand-written tail from `marker` on (if the file already has it)."""
    tail = ""
    if os.path.exists(path):
        old = open(path).read()
        i = old.find(marker)
        if i >= 0:
            tail = "\n" + old[i:]
    open(path, "w").write(text + tail)


def triggers():
    g = pd.read_csv(os.path.join(R, "reports", "HT_REGIME_2026-12-14_data", "ht_signals_g363.csv"))
    w = pd.read_csv(os.path.join(R, "reports", "BASELINE_TRADES_WILLY_HT_2026-11-18.csv"), low_memory=False)
    w = w[w.sleeve == "FRENZY_WILLY"]
    T = pd.concat([pd.DataFrame(dict(pair=g.pair, xt=g.xt.astype("int64"), net=g.net, src="HT")),
                   pd.DataFrame(dict(pair=w.pair, xt=w.exit_ms.astype("int64"), net=w.net, src="WILLY"))], ignore_index=True)
    return T.dropna(subset=["xt"]).sort_values("xt").reset_index(drop=True)


def common_span(T):
    """the PREREG window = the trigger sources' COMMON span (both HT and WILLY can fire)."""
    g = T.groupby("src").xt
    return int(g.min().max()), int(g.max().min())


def tag(S, T, ms_col="entry_ms"):
    """per short: lost_3h / lost_1h / won_3h (no losing long in 3 h) / any_3h"""
    out = {k: np.zeros(len(S), bool) for k in ("P1", "S1", "C_win", "C_any")}
    by = {p: d for p, d in T.groupby("pair")}
    for i, (p, e) in enumerate(zip(S.pair.values, S[ms_col].values)):
        d = by.get(p)
        if d is None:
            continue
        m3 = (d.xt.values < e) & (d.xt.values >= e - 3 * H)       # entry in (close, close + 3 h] (PREREG)
        m1 = (d.xt.values < e) & (d.xt.values >= e - H)
        lost = d.net.values < 0
        out["P1"][i] = (m3 & lost).any()
        out["S1"][i] = (m1 & lost).any()
        out["C_win"][i] = (m3 & ~lost).any() and not (m3 & lost).any()
        out["C_any"][i] = m3.any()
    for k, v in out.items():
        S[k] = v
    return S


def ub95(y, day):
    g = pd.Series(np.asarray(y, float)).groupby(np.asarray(day)).apply(list).tolist()
    if len(g) < 2:
        return np.nan
    m = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(4000)]
    return float(np.quantile(m, 0.95))


def luck(K, z, B=10000):
    obs = K.net[z].mean()
    pools = {h: K.net[(~z) & (K.hy == h)].values for h in K.hy.unique()}   # half-year mix matched (PREREG)
    need = K[z].hy.value_counts().to_dict()
    sims = np.zeros(B)
    for b in range(B):
        sims[b] = np.concatenate([rng.choice(pools[h], n, replace=True) for h, n in need.items() if len(pools[h])]).mean()
    return float((sims <= obs).mean())


def row(name, d):
    if not len(d):
        return f"| {name} | 0 | – | – | – | – |"
    return f"| {name} | {len(d)} | {(d.net > 0).mean() * 100:.0f} % | {d.net.mean():+.2f} | {d.net.sum():+.1f} | {d.day.nunique()} |"


def legs(K, cell):
    z = K[cell].values
    zn, rest = K[z], K[~z]
    w, l_ = K.net[K.net > 0].mean(), -K.net[K.net <= 0].mean()
    be = l_ / (w + l_)
    res = dict(N=len(zn), days=zn.day.nunique(), be=be)
    if len(zn) < 15 or zn.day.nunique() < 8:
        res["verdict"] = "NOT TESTABLE"
    loss = -zn.net.clip(upper=0)
    res["top_day"] = loss.groupby(zn.day).sum().max() / loss.sum() if loss.sum() > 0 else 0
    res["top_pair"] = loss.groupby(zn.pair).sum().max() / loss.sum() if loss.sum() > 0 else 0
    res["wr"] = (zn.net > 0).mean() if len(zn) else np.nan
    res["ub"] = ub95(zn.net.values, zn.day.values) if len(zn) >= 2 else np.nan
    res["yrs"] = {y: (zn.net[zn.yr == y].mean(), rest.net[rest.yr == y].mean(), int((zn.yr == y).sum())) for y in sorted(K.yr.unique())}
    res["p"] = luck(K, z) if len(zn) >= 2 else np.nan
    cw = K[K.C_win.values]
    res["cwin"] = cw.net.mean() if len(cw) else np.nan
    res["rest"] = rest.net.mean()
    if "verdict" not in res:
        L = [res["wr"] < be, res["ub"] < 0, res["top_day"] < 0.5 and res["top_pair"] < 0.5, True,
             all(a < b for a, b, n in res["yrs"].values() if n), res["p"] <= 0.05,
             (len(cw) < 15) or (res["cwin"] >= res["rest"] - 1)]
        res["legs"] = L
        res["verdict"] = "PASS" if all(L) else "FAIL"
    return res


def real_batch(exp):
    P = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"), parse_dates=["o", "cl"])
    o = pd.read_csv(exp, low_memory=False)
    o = o[o.status == "CLOSED"].copy()
    o["o"], o["cl"] = pd.to_datetime(o.opened_at), pd.to_datetime(o.closed_at)
    new = o[o.o > P.o.max()]
    A = pd.concat([P, pd.DataFrame(dict(s=new.entry_strategy, pair=new.pair, o=new.o, cl=new.cl, net=new.pnl_percentage, blk=np.nan))],
                  ignore_index=True)
    A = A[A.blk.fillna("") == ""]
    A["entry_ms"] = A.o.values.astype("datetime64[ms]").astype("int64")
    L = A[A.s.isin(["FRENZY_WILLY", "FRENZY_WILLY_HT"])]
    T = pd.DataFrame(dict(pair=L.pair, xt=L.cl.values.astype("datetime64[ms]").astype("int64"), net=L.net)).dropna()
    S = A[A.s.isin(["EXHAUSTION_SHORT", "DISTRIBUTION_SHORT"])].copy()
    S["day"] = S.o.dt.normalize()
    return tag(S.reset_index(drop=True), T)


def main(exp):
    T = triggers()
    lo, hi = common_span(T)
    L = []
    say = L.append
    say("# Short after a same-coin long stop — RESULTS (2026-12-19)\n")
    say("Pre-registration: `reports/SHORT_AFTER_LONG_STOP_2026-12-19_PREREG.md` (written before any outcome, unchanged). "
        "Code: `scripts/SHORT_AFTER_LONG_STOP_2026-12-19.py`. Net % per fill (fees, slippage, funding as the loaders book them).\n")
    say(f"Trigger longs: HT today's stack {int((T.src == 'HT').sum())} + WILLY {int((T.src == 'WILLY').sum())} replay fills, "
        f"window = their common span {pd.to_datetime(lo, unit='ms'):%Y-%m-%d} → {pd.to_datetime(hi, unit='ms'):%Y-%m-%d}; lost = net < 0 "
        f"({(T.net < 0).mean() * 100:.0f} %).\n")
    verdicts = {}
    for name, fn in (("EXH", SB.exh_bt), ("DIST", SB.dist_bt)):
        K = fn()
        n_all = len(K)
        K = K[(K.entry_ms >= lo) & (K.entry_ms <= hi)].reset_index(drop=True)
        K["day"] = K.entry_ms // DAY
        K["yr"] = pd.to_datetime(K.entry_ms, unit="ms").dt.year
        K["hy"] = K.half.astype(str)
        K = tag(K, T)
        say(f"## {name} backtest (today's stack) — {len(K)} fills in the trigger window ({n_all - len(K)} outside it dropped)\n")
        say("| cell | N | WR | avg % | Σ % | days |\n|---|---|---|---|---|---|")
        say(row("all", K))
        for c in ("P1", "S1", "C_win", "C_any"):
            say(row(c, K[K[c]]))
        say(row("rest (not P1)", K[~K.P1]))
        say("")
        for c in ("P1", "S1"):
            r = legs(K, c)
            yrs = " · ".join(f"{y}: {a:+.2f} vs rest {b:+.2f} (N {n})" if n else f"{y}: –" for y, (a, b, n) in r["yrs"].items())
            say(f"**{c}:** N {r['N']} on {r['days']} days · WR {r['wr'] * 100:.0f} % vs breakeven {r['be'] * 100:.0f} % · "
                f"95 % upper bound {r['ub']:+.2f} · top day {r['top_day'] * 100:.0f} % / top pair {r['top_pair'] * 100:.0f} % of the loss · "
                f"{yrs} · luck p {r['p']:.3f} · C_win avg {r['cwin']:+.2f} vs rest {r['rest']:+.2f} → **{r['verdict']}**"
                + (f" (legs {''.join('✓' if x else '✗' for x in r['legs'])})" if "legs" in r else "") + "\n")
            verdicts[(name, c)] = r["verdict"]
    S = real_batch(exp)
    say("## Real fills — current batch 11-18 → 12-19 on TODAY's filters (in-sample: the lead came from here; never counted)\n")
    say("| sleeve | cell | N | WR | avg % | Σ % | days |\n|---|---|---|---|---|---|---|")
    for s, g in S.groupby("s"):
        for c in ("P1", "C_win"):
            say(row(f"{s} | {c}", g[g[c]]))
        say(row(f"{s} | rest (not P1)", g[~g.P1]))
    say("")
    say("## Verdict\n")
    for k, v in verdicts.items():
        say(f"- {k[0]} {k[1]}: **{v}**")
    write_keep(OUT, "\n".join(L) + "\n", "## Input checks")
    print("\n".join(L))


if __name__ == "__main__" and "--cwin" not in sys.argv:
    main(sys.argv[1])


# ───────────── addendum (operator 12-19, post-hoc): the C_win cell as a removal case (breakeven-cohort rule) ─────────────
def impact(K, z, X, d0, d1):
    days = pd.date_range(d0, d1)

    def p(d):
        r = (pd.Series(d.net.values * X / 100).groupby(pd.to_datetime(d.book_ms.values, unit="ms").normalize()).sum()
             .reindex(days).fillna(0.0))
        e = np.r_[1.0, (1 + r).cumprod().values]
        return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100
    return p(K), p(K[~z])


def cwin_main(exp):
    T = triggers()
    lo, hi = common_span(T)
    L = ["\n## Addendum 1 (operator, after the results: \"what about this? … we dont want a breakeven bot\") — C_win as a REMOVAL case\n",
         "Post-hoc: C_win was a control, its weakness was seen in the results. Read here as a block (removal) under the breakeven-cohort rule, "
         "never armed from this read. Same frozen definition: short ≤ 3 h after a same-coin long that WON, with no losing long in the window.\n"]
    for name, fn in (("EXH", SB.exh_bt), ("DIST", SB.dist_bt)):
        K = fn()
        K = K[(K.entry_ms >= lo) & (K.entry_ms <= hi)].reset_index(drop=True)
        K["day"] = K.entry_ms // DAY
        K["yr"] = pd.to_datetime(K.entry_ms, unit="ms").dt.year
        K["hy"] = K.half.astype(str)
        K = tag(K, T)
        z = K.C_win.values
        zn = K[z]
        d0 = pd.to_datetime(K.entry_ms.min(), unit="ms").normalize()
        d1 = pd.to_datetime(K.book_ms.max(), unit="ms").normalize()
        (b_d, b_dd, b_w), (a_d, a_dd, a_w) = impact(K, z, 0.609375, d0, d1)
        p = luck(K, z)
        lo_, hi_ = np.quantile([rng.choice(zn.net.values, len(zn)).mean() for _ in range(4000)], [0.05, 0.95])
        ub = ub95(zn.net.values, zn.day.values)
        w, l_ = K.net[K.net > 0].mean(), -K.net[K.net <= 0].mean()
        L.append(f"### {name} backtest ({d0:%Y-%m-%d} → {d1:%Y-%m-%d}, size X 0.61)\n")
        L.append("| | N | WR | avg % | Σ % | %/day | max DD | worst day |\n|---|---|---|---|---|---|---|---|")
        L.append(f"| before | {len(K)} | {(K.net > 0).mean() * 100:.0f} % | {K.net.mean():+.2f} | {K.net.sum():+.1f} | {b_d:+.3f} | {b_dd:.1f} % | {b_w:.1f} % |")
        L.append(f"| blocked (C_win) | {len(zn)} | {(zn.net > 0).mean() * 100:.0f} % | {zn.net.mean():+.2f} | {zn.net.sum():+.1f} | | | |")
        L.append(f"| after | {len(K) - len(zn)} | {(K.net[~z] > 0).mean() * 100:.0f} % | {K.net[~z].mean():+.2f} | {K.net[~z].sum():+.1f} | {a_d:+.3f} | {a_dd:.1f} % | {a_w:.1f} % |\n")
        hy = K.groupby("hy").apply(lambda d: f"{d.name}: {d.net[d.C_win].mean():+.2f} (N {int(d.C_win.sum())}) vs rest {d.net[~d.C_win].mean():+.2f}")
        L.append("Per half-year (blocked vs rest): " + " · ".join(hy.values) + "\n")
        loss = -zn.net.clip(upper=0)
        L.append(f"Blocked cell: breakeven WR {l_ / (w + l_) * 100:.0f} % · day-clustered 95 % upper bound {ub:+.2f} · avg 90 % range {lo_:+.2f} … {hi_:+.2f} · "
                 f"luck p {p:.3f} (random same-size set this weak) · {zn.day.nunique()} days · top pair {loss.groupby(zn.pair).sum().max() / max(loss.sum(), 1e-9) * 100:.0f} % of the loss · "
                 f"exits: {int(zn.tp.sum())} TP / {int(zn.stop.sum())} stop / {int((~zn.tp & ~zn.stop).sum())} other · "
                 f"leave-best-out avg {zn.net.drop(zn.net.idxmax()).mean():+.2f}\n")
    S = real_batch(exp)
    L.append("### Current batch 11-18 → 12-19 on TODAY's filters (size X 0.61; in-sample)\n")
    L.append("| sleeve | before N · WR · avg · Σ | blocked N · avg · Σ (pairs) | after N · WR · avg · Σ | %/day before → after |\n|---|---|---|---|---|")
    for s, g in S.groupby("s"):
        z = g.C_win.values
        days = pd.date_range("2026-11-18", "2026-12-19")

        def dc(d):
            r = (d.net * 0.609375 / 100).groupby(d.cl.dt.normalize()).sum().reindex(days).fillna(0)
            return ((1 + r).prod() ** (1 / len(days)) - 1) * 100
        bz = g[z]
        L.append(f"| {s} | {len(g)} · {(g.net > 0).mean() * 100:.0f} % · {g.net.mean():+.2f} · {g.net.sum():+.1f} | "
                 f"{len(bz)} · {bz.net.mean() if len(bz) else 0:+.2f} · {bz.net.sum():+.1f} ({', '.join(bz.pair.str.replace('USDT', ''))}) | "
                 f"{len(g) - len(bz)} · {(g.net[~z] > 0).mean() * 100:.0f} % · {g.net[~z].mean():+.2f} · {g.net[~z].sum():+.1f} | {dc(g):+.3f} → {dc(g[~z]):+.3f} |")
    new = "\n".join(L) + "\n"
    old = open(OUT).read() if os.path.exists(OUT) else ""
    a, b = old.find("\n## Addendum 1"), old.find("\n**Addendum 1 verdict")
    open(OUT, "w").write(old[:a] + new + old[b:] if a >= 0 and b > a else old + new)   # re-run replaces the generated block, keeps the verdict
    print("\n".join(L))


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "--cwin":
    cwin_main(sys.argv[1])
