#!/usr/bin/env python3
"""NOSPOT_SHORT — pause during the BTC bear crash? (research only; reports/NOSPOT_CRASH_PAUSE_2026-12-15_PREREG.md, frozen before the run)

Backtest: NOSPOT_SLEEVE2 bt_trades.pkl filtered to today's NOSPOT rule (= the DL 727 cell, 543) minus the DL 761 zone (BTC last closed daily
close ≤ −20 % under its 30-day high ∧ BTC closed 5m RSI ≥ 60). Rule P: no entry while `crash` (DL 727: 1d EMA50 < EMA200 ∧ ≤ −20 %).
Verdict legs 1–5 as pre-registered; theory predictions + sensitivities reported beside.
Usage: venv/bin/python -I scripts/NOSPOT_CRASH_PAUSE_2026-12-15.py <orders export>"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
D = os.path.join(R, "reports", "NOSPOT_SLEEVE2_2026-12-11_data")
TH = json.load(open(os.path.join(R, "trading_config.json")))["thresholds"]
X = TH["nospot_invest_mult"] * 0.24375 * TH["nospot_lev_mult"] * 20
DDC, RSIC = TH["exhaustion_ddrsi_btc_dd_max_pct"], TH["exhaustion_ddrsi_btc_rsi_min"]
DAY = 86_400_000
rng = np.random.default_rng(15)


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


Z = _mod("Z", "DIST_NOSPOT_DD_BTCRSI_2D_2026-12-14.py")       # btc_prev_dd30 / btc_rsi5 / rsi_at (same reads as DL 761)


def path(net, cl_ms, d0, d1):
    days = pd.date_range(d0, d1)
    r = (pd.Series(np.asarray(net, float) * X / 100)
         .groupby(pd.to_datetime(np.asarray(cl_ms, "int64"), unit="ms").normalize()).sum().reindex(days).fillna(0.0))
    e = np.r_[1.0, (1 + r).cumprod().values]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100


def s(y):
    y = np.asarray(y, float)
    return f"{len(y)} · {(y > 0).mean():.0%} · {y.mean():+.2f} · Σ {y.sum():+.1f}" if len(y) else "0"


def lb80(y, day):
    """one-sided 80 % day-block bootstrap lower bound of the mean."""
    y = np.asarray(y, float)
    if len(y) < 2:
        return np.nan
    g = pd.Series(y).groupby(np.asarray(day)).apply(list).tolist()
    m = []
    for _ in range(4000):
        pick = rng.integers(0, len(g), len(g))
        v = np.concatenate([g[i] for i in pick])
        m.append(v.mean())
    return float(np.quantile(m, 0.20))


def joint(C, keep):
    """scripts/joint_short_sim book (EXH + FB + L4 + DIST, WILLY out) + NOSPOT lowest priority — as NOSPOT_CELL check2."""
    import joint_short_sim as J
    C = C[keep]
    tk = C.exit_kind.values != 0
    sl = C.slip.values.astype(float)
    gross = C.net.values + sl + 0.05 + np.where(tk, sl + 0.05, 0.02)
    net0 = gross - 0.10 - 0.05 - np.where(tk, 0.10 + 0.05, 0.02)
    T0, _ = J.load()
    T0 = T0[T0.sleeve != "WILLY"].reset_index(drop=True)
    J.PRIO["NSC"] = 5
    add = pd.DataFrame(dict(sleeve="NSC", pair=C.pair.values, entry_ms=C.entry_ms.values.astype("int64"), exit_ms=C.exit_ms.values.astype("int64"),
                            net=net0, nt=1 + tk, stop=C.exit_kind.values == 1, depth=J.depth_of(C.q5.values.astype(float)), name="NSC"))
    T = pd.concat([T0, add], ignore_index=True)
    T = T[(T.entry_ms >= J.D0ms) & (T.entry_ms < J.D1ms)].copy()
    T["prio"] = T.sleeve.map(J.PRIO)
    T = T.sort_values(["entry_ms", "prio"]).reset_index(drop=True)
    sm = J.sim(T, cap=False)
    r = J.row("x", T, sm)
    k = sm["taken"] & (T.sleeve.values == "NSC")
    return dict(dcr=r["dcr_1size"], maxdd=r["maxdd"], worst=r["worst_day"], taken=int(k.sum()), offered=int((T.sleeve.values == "NSC").sum()))


def main(exp):
    prev = Z.btc_prev_dd30()
    close_ms, rsi, _ = Z.btc_rsi5()
    Y = pd.read_pickle(os.path.join(D, "bt_trades.pkl"))
    Y = Y[(Y.vd >= TH["nospot_vol_decay_min"]) & (Y.glA_chg1h >= TH["nospot_gla_chg1h_min"])].copy()
    Y["btc_rsi5"] = Z.rsi_at(close_ms, rsi, Y.entry_ms.values)
    Y["dd"] = pd.to_datetime(Y.entry_ms, unit="ms").dt.normalize().map(prev)
    Y["z761"] = (Y.dd <= DDC) & (Y.btc_rsi5 >= RSIC)
    print(f"# NOSPOT crash pause — backtest {len(Y)} (DL 727 cell) · DL 761 zone {int(Y.z761.sum())} · kept {int((~Y.z761).sum())} · "
          f"RSI coverage {Y.btc_rsi5.notna().mean():.1%} · X {X:.3f}")
    K = Y[~Y.z761].reset_index(drop=True)
    d0 = pd.to_datetime(K.entry_ms.min(), unit="ms").normalize()
    d1 = pd.to_datetime(max(K.exit_ms.max(), K.entry_ms.max()), unit="ms").normalize()
    cr = K.crash.values.astype(bool)
    print(f"span {d0:%Y-%m-%d} → {d1:%Y-%m-%d} ({(d1 - d0).days + 1} days)\n")
    print("## Cohorts (today's stack = DL 761 zone removed; net % at 1×, after modelled costs)\n")
    print("| cohort | N · WR · avg · Σ | stop rate | median min to stop | TP / time exits | episodes (+) | 80 % LB |\n|---|---|---|---|---|---|---|")
    for lab, m in (("crash (paused by P)", cr), ("not crash (kept)", ~cr), ("all", np.ones(len(K), bool))):
        g = K[m]
        st = g.exit_kind.values == 1
        mins = (g.exit_ms.values[st] - g.entry_ms.values[st]) / 60000
        ep = g[g.crash.astype(bool)].groupby("crash_ep").net.mean() if lab.startswith("crash") else pd.Series(dtype=float)
        eps = f"{len(ep)} ({(ep > 0).sum()})" if len(ep) else "—"
        print(f"| {lab} | {s(g.net)} | {st.mean():.0%} | {np.median(mins):.0f} | {(g.exit_kind.values != 1).mean():.0%} "
              f"| {eps} | {lb80(g.net.values, g.entry_ms.values // DAY):+.2f} |")
    print()
    print("crash episodes (kept fills): " + " · ".join(f"ep {int(e)} {len(g)} · {g.net.mean():+.2f}"
                                                      for e, g in K[cr].groupby("crash_ep")))

    # legs 1–2 and sensitivities
    def before_after(mask_pause, lab):
        b = path(K.net, K.exit_ms, d0, d1)
        a = path(K.net[~mask_pause], K.exit_ms[~mask_pause], d0, d1)
        print(f"| {lab} | {int(mask_pause.sum())} · {K.net[mask_pause].mean():+.2f} | {len(K)} · Σ {K.net.sum():+.1f} → {int((~mask_pause).sum())} · Σ "
              f"{K.net[~mask_pause].sum():+.1f} | {b[0]:+.3f} → {a[0]:+.3f} | {b[1]:.1f} → {a[1]:.1f} | {b[2]:.2f} → {a[2]:.2f} |")
        return b, a
    print("\n## Before → after (NOSPOT alone, one size, every calendar day)\n")
    print("| rule | paused N · avg | fills before → after | DCR %/day | max DD % | worst day % |\n|---|---|---|---|---|---|")
    b, a = before_after(cr, "**P: pause in the crash (decides)**")
    bear = K.btc_ema_gap.values < 0
    for m, lab in ((K.dd.values <= -20, "info: drawdown ≤ −20 % alone"), ((K.dd.values <= -30) & bear, "info: drawdown ≤ −30 % ∧ EMA bear"),
                   (bear, "info: EMA50 < EMA200 alone")):
        before_after(np.asarray(m, bool), lab)
    leg1 = a[0] >= b[0]
    leg2 = (a[1] > b[1]) and (a[2] > b[2])

    # leg 3: shared book
    jb, ja = joint(K, np.ones(len(K), bool)), joint(K, ~cr)
    print(f"\n## Shared book (EXH + FB + L4 + DIST + NOSPOT lowest priority, slots shared)\n\n| | DCR %/day (one size) | max DD % | worst day % | NOSPOT taken / offered |"
          f"\n|---|---|---|---|---|\n| before | {jb['dcr']:+.3f} | {jb['maxdd']:.1f} | {jb['worst']:.2f} | {jb['taken']} / {jb['offered']} |"
          f"\n| after P | {ja['dcr']:+.3f} | {ja['maxdd']:.1f} | {ja['worst']:.2f} | {ja['taken']} / {ja['offered']} |")
    leg3 = ja["dcr"] >= jb["dcr"] and ja["maxdd"] >= jb["maxdd"]

    # leg 4: leave one crash episode out
    eps = sorted(set(K.crash_ep[cr].astype(int)))
    ok = 0
    print("\n## Leave one crash episode out (legs 1 + 2)\n\n| episode left out | DCR before → after | max DD | worst day | holds |\n|---|---|---|---|---|")
    for e in eps:
        keep = ~(cr & (K.crash_ep.values == e))
        Kl = K[keep]
        pl = cr[keep]
        bl, al = path(Kl.net, Kl.exit_ms, d0, d1), path(Kl.net[~pl], Kl.exit_ms[~pl], d0, d1)
        h = al[0] >= bl[0] and al[1] > bl[1] and al[2] > bl[2]
        ok += h
        print(f"| ep {e} | {bl[0]:+.3f} → {al[0]:+.3f} | {bl[1]:.1f} → {al[1]:.1f} | {bl[2]:.2f} → {al[2]:.2f} | {'✓' if h else '✗'} |")
    leg4 = ok >= 3

    # leg 5: real fills (DL 727 real cell, in-sample + B30 forward), DL 761-kept, crash era
    P = pd.read_pickle(os.path.join(D, "real_cohort.pkl"))
    P = P[(P.scout_status == "PRICED") & (P.vd >= TH["nospot_vol_decay_min"]) & (P.glA_chg1h >= TH["nospot_gla_chg1h_min"])].copy()
    P["btc_rsi5"] = Z.rsi_at(close_ms, rsi, P["T"].values)
    P["dd"] = pd.to_datetime(P["T"], unit="ms").dt.normalize().map(prev)
    P = P[~((P.dd <= DDC) & (P.btc_rsi5 >= RSIC))]
    o = pd.read_csv(exp, low_memory=False)
    o = o[(o.entry_strategy == "NOSPOT_SHORT") & (o.status == "CLOSED")].copy()
    o["ms"] = pd.to_datetime(o.opened_at).values.astype("datetime64[ms]").astype("int64")      # unit-safe (pandas may parse to [s])
    d_, _ = Z.get("https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=1d&limit=60")      # fresh: the cache may end before the newest fill
    k_ = pd.DataFrame(d_).iloc[:, :5].astype(float)
    k_.index = pd.to_datetime(k_[0], unit="ms")
    prev_f = ((k_[4] / k_[2].rolling(30).max() - 1) * 100).shift(1)
    o["dd"] = pd.to_datetime(o.ms, unit="ms").dt.normalize().map(prev_f)
    o["z"] = (o.dd <= DDC) & (pd.to_numeric(o.entry_btc_rsi_closed, errors="coerce") >= RSIC)
    print(f"\n## Real fills\n\nB30 NOSPOT under today's filters (DL 761 zone = last closed daily drawdown ≤ {DDC:g} % ∧ closed 5m BTC RSI ≥ {RSIC:g}):\n")
    print("| coin | opened UTC | BTC drawdown % | BTC RSI (closed 5m) | DL 761 | net % |\n|---|---|---|---|---|---|")
    for _, r_ in o.sort_values("ms").iterrows():
        print(f"| {r_.pair} | {r_.opened_at[:16]} | {r_.dd:.1f} | {float(r_.entry_btc_rsi_closed):.1f} | {'BLOCKED' if r_.z else 'kept'} | {r_.pnl_percentage:+.2f} |")
    o["crash"] = o.dd <= -20                    # the B30 crash = drawdown leg only (EMA50 < EMA200 since 2026-11; checked on the 1,500-day read)
    real = np.r_[P.pct[P.crash.astype(bool)].values, o.pnl_percentage[~o.z & o.crash].values]
    rday = np.r_[P["T"][P.crash.astype(bool)].values // DAY, o.ms[~o.z & o.crash].values // DAY]
    lb = lb80(real, rday)
    print(f"\nreal crash era, DL 761-kept: DL 727 cell {s(P.pct[P.crash.astype(bool)])} (in-sample) + B30 {s(o.pnl_percentage[~o.z & o.crash])} → {s(real)} · 80 % day-block LB {lb:+.2f}")
    leg5 = not (real.mean() > 0 and lb > 0)

    # info: the kept 'everything else' cohort by half-year / year (operator ask)
    nc = K[~cr].copy()
    nc["yr"] = pd.to_datetime(nc.entry_ms, unit="ms").dt.year
    print("\n## Everything else (not crash), today's stack — by half-year\n\n| half-year | N · WR · avg · Σ | 80 % LB |\n|---|---|---|")
    for h, g in nc.groupby("half"):
        print(f"| {h} | {s(g.net)} | {lb80(g.net.values, g.entry_ms.values // DAY):+.2f} |")
    pc = path(nc.net, nc.exit_ms, d0, d1)
    top = nc.groupby("pair").net.sum().sort_values(ascending=False)
    print(f"\nnot-crash only: DCR {pc[0]:+.3f} %/day · max DD {pc[1]:.1f} % · worst day {pc[2]:.2f} % · without the best fill "
          f"{nc.net.drop(nc.net.idxmax()).mean():+.2f} · top coin {top.index[0]} {top.iloc[0] / nc.net.sum():.0%} of Σ · "
          f"BTC daily bear (EMA50<EMA200, not crash) {s(nc.net[nc.btc_ema_gap < 0])} · bull {s(nc.net[nc.btc_ema_gap >= 0])}")

    legs = {"1 DCR not worse": leg1, "2 max DD and worst day better": leg2, "3 shared book DCR ≥, max DD not worse": leg3,
            "4 ≥ 3 / 4 leave-one-episode-out": leg4, "5 real fills do not contradict": leg5}
    print("\n## Verdict legs\n\n" + "\n".join(f"- {'✅' if v else '❌'} {k}" for k, v in legs.items()))
    print(f"\n**VERDICT: {'PAUSE CANDIDATE (operator decides)' if all(legs.values()) else 'NO CHANGE — NOSPOT stays on, the DL 727 revert alert reads at 20 fills'}**")


if __name__ == "__main__":
    main(sys.argv[1])
