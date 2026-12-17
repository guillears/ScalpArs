#!/usr/bin/env python3
"""EXH / NOSPOT — no short after BTC already dropped ≥ 5 % under its 24 h high (research only).
Pre-registered: reports/SHORT_AFTER_BTC_DROP_2026-12-17_PREREG.md (frozen before this run).
ZONE = last CLOSED BTCUSDT 1h close ≤ −5 % under the max high of the last 24 closed 1h bars (fapi), at the entry minute.
Cohorts = the DL 763 today's-stack cohorts (EXH minus DL 760, NOSPOT minus DL 761); DIST = control (information only).
Usage: venv/bin/python -I scripts/SHORT_AFTER_BTC_DROP_2026-12-17.py <orders export>"""
import importlib.util
import json
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
TH = json.load(open(os.path.join(R, "trading_config.json")))["thresholds"]
DAY = 86_400_000
H = 3_600_000
CUT = -5.0
INFO_CUTS = (-4.0, -6.0, -7.0)
OUT = os.path.join(R, "reports", "SHORT_AFTER_BTC_DROP_2026-12-17.md")
CACHE = os.path.join(R, "reports", "SHORT_AFTER_BTC_DROP_2026-12-17_data")
rng = np.random.default_rng(17)
L = []


def p(x=""):
    print(x)
    L.append(x)


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


NS = _mod("NS", "NOSPOT_CRASH_PAUSE_2026-12-15.py")
Z = NS.Z
XS = dict(EXH=TH["exhaustion_invest_mult"] * 0.24375 * TH["exhaustion_lev_mult"] * 20,
          NOSPOT=TH["nospot_invest_mult"] * 0.24375 * TH["nospot_lev_mult"] * 20,
          DIST=TH["distribution_invest_mult"] * 0.24375 * TH["distribution_lev_mult"] * 20)


# ---------------------------------------------------------------- BTC 1h state
def btc1h():
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, "btc1h.pkl")
    old = pd.read_pickle(f) if os.path.exists(f) else None
    out, s = [], int(pd.Timestamp("2023-06-01", tz="UTC").timestamp() * 1000) if old is None else int(old.t.iloc[-30])
    while True:
        r = json.loads(urllib.request.urlopen(f"https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=1h&startTime={s}&limit=1500",
                                              timeout=20).read())
        if not r:
            break
        out += r
        s = r[-1][0] + H
        time.sleep(0.25)
        if len(r) < 1500:
            break
    n = pd.DataFrame(out).iloc[:, :5].astype(float)
    n.columns = ["t", "o", "h", "l", "c"]
    b = pd.concat([old, n]) if old is not None else n
    b = b.drop_duplicates("t", keep="last").sort_values("t").reset_index(drop=True)
    b.to_pickle(f)
    return b


B = btc1h()
_T = B.t.values.astype("int64")
_OFF = (B.c / B.h.rolling(24).max() - 1).values * 100


def off24(ms):
    """% under the 24 h high on the last 1h bar CLOSED at or before ms (bar open t closes at t + 1h)."""
    ms = np.asarray(ms, "int64")
    i = np.searchsorted(_T + H, ms, side="right") - 1
    v = np.where(i >= 0, _OFF[np.clip(i, 0, len(_OFF) - 1)], np.nan)
    return v


# ---------------------------------------------------------------- helpers
def s(y):
    y = np.asarray(y, float)
    return f"{len(y)} · {(y > 0).mean():.0%} · {y.mean():+.2f}" if len(y) else "0"


def ub95(y, day):
    y = np.asarray(y, float)
    g = pd.Series(y).groupby(np.asarray(day)).apply(list).tolist()
    if len(g) < 2:
        return np.nan
    m = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(4000)]
    return float(np.quantile(m, 0.95))


def path(net, ms, X, d0, d1):
    days = pd.date_range(d0, d1)
    r = (pd.Series(np.asarray(net, float) * X / 100).groupby(pd.to_datetime(np.asarray(ms, "int64"), unit="ms").normalize())
         .sum().reindex(days).fillna(0.0))
    e = np.r_[1.0, (1 + r).cumprod().values]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100, float(np.asarray(net, float).sum())


def ba_row(lab, net, ms, z, X, d0, d1):
    b, a = path(net, ms, X, d0, d1), path(net[~z], ms[~z], X, d0, d1)
    p(f"| {lab} | {s(net)} | {int(z.sum())} · {s(net[z]).split(' · ', 1)[1] if z.sum() else '—'} | {s(net[~z])} "
      f"| {b[3]:+.1f} → {a[3]:+.1f} | {b[0]:+.3f} → {a[0]:+.3f} | {b[1]:.1f} → {a[1]:.1f} | {b[2]:.2f} → {a[2]:.2f} |")
    return b, a


HDR = ("| cohort | before N · WR · avg % | blocked N · WR · avg | after N · WR · avg | Σ % before → after | %/day (one size) | max DD % | worst day % |\n"
       "|---|---|---|---|---|---|---|---|")


# ---------------------------------------------------------------- backtest cohorts (DL 763 loaders)
def exh_bt():
    E = _mod("E", "EXH_CRASH_PAUSE_2026-12-15.py")
    bear, dd = E.btc_crash_by_day()
    close_ms, rsi, _ = Z.btc_rsi5()
    b = pd.read_csv(os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data", "bt_tp_state.csv"))
    r = pd.read_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_btc_rsi5.csv")).drop_duplicates(["pair", "entry_ms"])
    b = b.merge(r, on=["pair", "entry_ms"], how="left")
    kept = pd.read_csv(os.path.join(R, "reports", "THEORY6_ADD1_2026-12-14_data", "bt_exh.csv.gz"), usecols=["pair", "te", "why0", "dur_h"])
    b = b.merge(kept.rename(columns={"te": "entry_ms"}).drop_duplicates(["pair", "entry_ms"]), on=["pair", "entry_ms"], how="inner")
    b["d"] = pd.to_datetime(b.entry_ms, unit="ms").dt.normalize()
    b["dd"] = b.d.map(dd)
    b = b[~((b.dd <= TH["exhaustion_ddrsi_btc_dd_max_pct"]) & (b.btc_rsi5 >= TH["exhaustion_ddrsi_btc_rsi_min"]))].reset_index(drop=True)
    return pd.DataFrame(dict(pair=b.pair, entry_ms=b.entry_ms.astype("int64"), book_ms=b.entry_ms.astype("int64"), net=b.w7, half=b.hl,
                             stop=b.why0.astype(str).str.upper().str.contains("STOP|SL"), tp=b.why0.astype(str).str.upper().str.contains("TP"),
                             mins=b.dur_h * 60))


def nospot_bt():
    prev = Z.btc_prev_dd30()
    close_ms, rsi, _ = Z.btc_rsi5()
    Y = pd.read_pickle(os.path.join(R, "reports", "NOSPOT_SLEEVE2_2026-12-11_data", "bt_trades.pkl"))
    Y = Y[(Y.vd >= TH["nospot_vol_decay_min"]) & (Y.glA_chg1h >= TH["nospot_gla_chg1h_min"])].copy()
    Y["btc_rsi5"] = Z.rsi_at(close_ms, rsi, Y.entry_ms.values)
    Y["dd"] = pd.to_datetime(Y.entry_ms, unit="ms").dt.normalize().map(prev)
    Y = Y[~((Y.dd <= TH["exhaustion_ddrsi_btc_dd_max_pct"]) & (Y.btc_rsi5 >= TH["exhaustion_ddrsi_btc_rsi_min"]))].reset_index(drop=True)
    return pd.DataFrame(dict(pair=Y.pair, entry_ms=Y.entry_ms.astype("int64"), book_ms=Y.exit_ms.astype("int64"), net=Y.net, half=Y.half,
                             stop=Y.exit_kind.values == 1, tp=Y.exit_kind.values == 0, mins=(Y.exit_ms - Y.entry_ms) / 60000))


def dist_bt():
    d = pd.read_csv(os.path.join(R, "reports", "THEORY6_EXITS_2026-12-14_data", "bt_dist.csv.gz"))
    hl = pd.to_datetime(d.entry_ms, unit="ms")
    return pd.DataFrame(dict(pair=d.pair, entry_ms=d.entry_ms.astype("int64"), book_ms=d.entry_ms.astype("int64"), net=d.base_1m,
                             half=hl.dt.year.astype(str) + np.where(hl.dt.month <= 6, "-H1", "-H2"),
                             stop=d.base_1m_k.astype(str).str.upper().str.contains("STOP|SL"), tp=d.base_1m_k.astype(str).str.upper().str.contains("TP"),
                             mins=(d.base_1m_x - d.entry_ms) / 60000))


# ---------------------------------------------------------------- real fills
SLV = {"EXHAUSTION_SHORT": "EXH", "NOSPOT_SHORT": "NOSPOT", "DISTRIBUTION_SHORT": "DIST"}


def real(exp):
    P = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"), parse_dates=["o", "cl"])
    P = P[P.s.isin(SLV)].copy()
    P["kept"] = P.blk.fillna("") == ""
    P = P[P.net.notna()][["s", "pair", "o", "net", "kept"]]
    o = pd.read_csv(exp, low_memory=False)
    o = o[o.entry_strategy.isin(SLV) & (o.status == "CLOSED")].copy()
    o["o"] = pd.to_datetime(o.opened_at)
    o = o[o.o > P.o.max()]
    d_, _ = Z.get("https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=1d&limit=60")      # fresh (the shared cache can end early)
    k_ = pd.DataFrame(d_).iloc[:, :5].astype(float)
    k_.index = pd.to_datetime(k_[0], unit="ms")
    prev = ((k_[4] / k_[2].rolling(30).max() - 1) * 100).shift(1)
    dd = o.o.dt.normalize().map(prev)
    brsi = pd.to_numeric(o.entry_btc_rsi_closed, errors="coerce")
    z76 = (dd <= TH["exhaustion_ddrsi_btc_dd_max_pct"]) & (brsi >= TH["exhaustion_ddrsi_btc_rsi_min"]) & o.entry_strategy.isin(["EXHAUSTION_SHORT", "NOSPOT_SHORT"])
    new = pd.DataFrame(dict(s=o.entry_strategy, pair=o.pair, o=o.o, net=o.pnl_percentage, kept=~z76.values, stamp=o.entry_btc_off24h_pct))
    A = pd.concat([P, new], ignore_index=True)
    A["sl"] = A.s.map(SLV)
    A["ms"] = A.o.values.astype("datetime64[ms]").astype("int64")
    A["off"] = off24(A.ms.values)
    return A, P.o.max()


# ---------------------------------------------------------------- main
def legs_for(name, K, X, d0, d1, realK):
    z = (K.off <= CUT).values
    zn, zo = K[z], K[~z]
    loss = -zn.net.clip(upper=0)
    day = zn.entry_ms // DAY
    top_day = loss.groupby(day).sum().max() / loss.sum() if loss.sum() > 0 else 0
    top_pair = loss.groupby(zn.pair).sum().max() / loss.sum() if loss.sum() > 0 else 0
    leg1 = len(zn) >= 15 and day.nunique() >= 8 and top_day < 0.5 and top_pair < 0.5
    w, l_ = K.net[K.net > 0].mean(), -K.net[K.net <= 0].mean()
    be = l_ / (w + l_)
    u = ub95(zn.net.values, day.values)
    leg2 = (zn.net > 0).mean() < be and u < 0
    b, a = path(K.net, K.book_ms, X, d0, d1), path(K.net[~z], K.book_ms[~z], X, d0, d1)
    leg3 = a[0] >= b[0] and a[1] >= b[1]
    hh = [(h, g) for h, g in K.assign(z=z).groupby("half") if g.z.sum() >= 3]
    worse = sum(g.net[g.z].mean() < g.net[~g.z].mean() for _, g in hh)
    leg4 = len(hh) > 0 and worse >= np.ceil(2 * len(hh) / 3)
    # luck: zone days moved onto random fill days, each keeping its zone COUNT (matched statistic: mean of that many fills of the target day)
    dK = (K.entry_ms // DAY).values
    ud, inv = np.unique(dK, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(ud))]
    kz = np.bincount(inv[z], minlength=len(ud))
    zd = np.where(kz > 0)[0]
    yv = K.net.values
    null = []
    for _ in range(2000):
        tgt = rng.choice(len(ud), len(zd), replace=False)
        pick = [rng.choice(idx[t], min(kz[o], len(idx[t])), replace=False) for o, t in zip(zd, tgt)]
        null.append(yv[np.concatenate(pick)].mean())
    obs = zn.net.mean()
    pv = float((np.array(null) <= obs).mean())
    sens = {c: (K.net[K.off <= c].mean(), K.net[K.off > c].mean(), int((K.off <= c).sum())) for c in INFO_CUTS}
    leg5 = pv < 0.05 and all(v[0] < v[1] for v in sens.values())
    rz = realK[realK.off <= CUT]
    from_lb = NS.lb80(rz.net.values, (rz.ms // DAY).values) if len(rz) >= 2 else np.nan
    leg6 = not (len(rz) and rz.net.mean() > 0 and from_lb > 0)
    p(f"\n### {name} — verdict legs\n")
    p(f"- {'✅' if leg1 else '❌'} 1 zone N {len(zn)} on {day.nunique()} days · top day {top_day:.0%} · top coin {top_pair:.0%} of the zone loss")
    p(f"- {'✅' if leg2 else '❌'} 2 zone WR {(zn.net > 0).mean():.0%} vs breakeven {be:.0%} · zone mean {obs:+.2f}, 95 % day-block upper bound {u:+.2f}")
    p(f"- {'✅' if leg3 else '❌'} 3 %/day {b[0]:+.3f} → {a[0]:+.3f} · max DD {b[1]:.1f} → {a[1]:.1f}")
    p(f"- {'✅' if leg4 else '❌'} 4 half-years with ≥ 3 zone fills: zone worse in {worse} / {len(hh)} ("
      + " · ".join(f"{h} {s(g.net[g.z])} vs {g.net[~g.z].mean():+.2f}" for h, g in hh) + ")")
    p(f"- {'✅' if leg5 else '❌'} 5 luck: matched day-shuffle p {pv:.3f} · cuts " + " · ".join(f"{c:g} %: {v[2]} · {v[0]:+.2f} vs {v[1]:+.2f}" for c, v in sens.items()))
    p(f"- {'✅' if leg6 else '❌'} 6 real zone fills {s(rz.net)} · 80 % LB {from_lb:+.2f}")
    ok = all((leg1, leg2, leg3, leg4, leg5, leg6))
    only2 = leg1 and leg3 and leg4 and leg5 and leg6 and not leg2
    v = "FILTER CANDIDATE (operator decides)" if ok else ("OBSERVE candidate (fails only on confidence)" if only2 else "NO CHANGE")
    p(f"\n**{name} VERDICT: {v}**")
    return v


def main(exp):
    p("# EXH / NOSPOT — no short after BTC already dropped ≥ 5 % in 24 h (research only)\n")
    p("Pre-registered: reports/SHORT_AFTER_BTC_DROP_2026-12-17_PREREG.md. ZONE = last closed BTC 1h close ≤ −5 % under the 24 h high. "
      "net % at 1× after modelled costs; %/day at one size per sleeve over every calendar day.\n")
    A, cut_o = real(exp)
    cohorts = dict(EXH=exh_bt(), NOSPOT=nospot_bt(), DIST=dist_bt())
    for k, K in cohorts.items():
        K["off"] = off24(K.entry_ms.values)
        p(f"{k} backtest {len(K)} · zone coverage {K.off.notna().mean():.1%}")
    # stamp parity on the real fills
    st = A.dropna(subset=["stamp"]) if "stamp" in A else A.iloc[:0]
    if len(st):
        p(f"\nparity: 1h read vs the 5m engine stamp on {len(st)} newest fills — same side of −5 %: {((st.off <= CUT) == (st.stamp <= CUT)).mean():.0%}")

    p("\n## 1 · Backtest — before → after (decides)\n")
    p(HDR)
    for k, K in cohorts.items():
        d0 = pd.to_datetime(K.entry_ms.min(), unit="ms").normalize()
        d1 = pd.to_datetime(K.book_ms.max(), unit="ms").normalize()
        ba_row(f"{k}{' (control, info)' if k == 'DIST' else ''}", K.net.values, K.book_ms.values, (K.off <= CUT).values, XS[k], d0, d1)

    p("\n## 2 · Theory predictions (backtest, information)\n")
    p("| sleeve | cohort | N · WR · avg | stop rate | median min to stop | TP rate |\n|---|---|---|---|---|---|")
    for k, K in cohorts.items():
        for lab, m in (("zone −5 … −8", (K.off <= CUT) & (K.off > -8)), ("zone ≤ −8", K.off <= -8), ("outside", K.off > CUT)):
            g = K[m]
            p(f"| {k} | {lab} | {s(g.net)} | {g.stop.mean():.0%} | {g.mins[g.stop].median():.0f} | {g.tp.mean():.0%} |" if len(g) else f"| {k} | {lab} | 0 | | | |")

    p("\n## 3 · Current batch (B30 from 2026-11-18, today's stack, + newer closed fills) — before → after\n")
    A["day"] = A.o.dt.normalize()
    d0, d1 = A.day.min(), A.day.max()
    p(HDR)
    for k in ("EXH", "NOSPOT", "DIST"):
        g = A[(A.sl == k) & A.kept]
        ba_row(f"{k}{' (control)' if k == 'DIST' else ''}", g.net.values, g.ms.values, (g.off <= CUT).values, XS[k], d0, d1)
    g = A[A.kept & A.sl.isin(["EXH", "NOSPOT"])]
    z = (g.off <= CUT).values
    X = np.where(g.sl == "EXH", XS["EXH"], XS["NOSPOT"])
    bb = path(g.net.values * X / XS["EXH"], g.ms.values, XS["EXH"], d0, d1)
    aa = path((g.net.values * X / XS["EXH"])[~z], g.ms.values[~z], XS["EXH"], d0, d1)
    p(f"| EXH + NOSPOT together | {s(g.net)} | {int(z.sum())} | {s(g.net[~z])} | {g.net.sum():+.1f} → {g.net[~z].sum():+.1f} "
      f"| {bb[0]:+.3f} → {aa[0]:+.3f} | {bb[1]:.1f} → {aa[1]:.1f} | {bb[2]:.2f} → {aa[2]:.2f} |")
    p("\nblocked batch fills: " + " · ".join(f"{r.pair} {r.sl} {r.o:%m-%d %H:%M} BTC {r.off:+.1f} % → {r.net:+.2f}"
                                             for r in A[A.kept & A.sl.isin(["EXH", "NOSPOT"]) & (A.off <= CUT)].sort_values("o").itertuples()))

    p("\n## 4 · Today (fills opened 2026-12-16 UTC) — before → after\n")
    t = A[A.kept & (A.day == pd.Timestamp("2026-12-16"))]
    p("| coin | sleeve | opened UTC | BTC vs 24 h high (1h read) | rule B | net % |\n|---|---|---|---|---|---|")
    for r in t.sort_values("o").itertuples():
        blk = "BLOCKED" if (r.sl in ("EXH", "NOSPOT") and r.off <= CUT) else "kept"
        p(f"| {r.pair} | {r.sl} | {r.o:%H:%M} | {r.off:+.1f} % | {blk} | {r.net:+.2f} |")
    for k in ("EXH", "NOSPOT"):
        g = t[t.sl == k]
        z = (g.off <= CUT).values
        p(f"\n{k} today: {s(g.net)} → after {s(g.net[~z])} (Σ {g.net.sum():+.2f} → {g.net[~z].sum():+.2f})")

    p("\n## 5 · Verdict legs (pre-registered)\n")
    vs = {}
    for k in ("EXH", "NOSPOT"):
        K = cohorts[k]
        d0 = pd.to_datetime(K.entry_ms.min(), unit="ms").normalize()
        d1 = pd.to_datetime(K.book_ms.max(), unit="ms").normalize()
        vs[k] = legs_for(k, K, XS[k], d0, d1, A[(A.sl == k) & A.kept])
    p("\n## Verdict\n\n" + " · ".join(f"**{k}: {v}**" for k, v in vs.items()))
    open(OUT, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
