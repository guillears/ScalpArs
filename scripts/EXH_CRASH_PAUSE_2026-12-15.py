#!/usr/bin/env python3
"""EXH — pause during the BTC bear crash? Addendum 1 of reports/NOSPOT_CRASH_PAUSE_2026-12-15_PREREG.md (research only).
Backtest: the 1,672 EXH fills kept on today's stack (THEORY6_ADD1 bt_exh × B29 bt_tp_state w7 = today's TP 7 exit) minus the DL 760 zone.
Usage: venv/bin/python -I scripts/EXH_CRASH_PAUSE_2026-12-15.py <orders export>"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
TH = json.load(open(os.path.join(R, "trading_config.json")))["thresholds"]
X = TH["exhaustion_invest_mult"] * 0.24375 * TH["exhaustion_lev_mult"] * 20
DDC, RSIC = TH["exhaustion_ddrsi_btc_dd_max_pct"], TH["exhaustion_ddrsi_btc_rsi_min"]
DAY = 86_400_000
rng = np.random.default_rng(15)


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


NS = _mod("NS", "NOSPOT_CRASH_PAUSE_2026-12-15.py")
NS.X = X
Z = NS.Z
s, lb80, path = NS.s, NS.lb80, NS.path


def btc_crash_by_day():
    """{day: (EMA50<EMA200 on the last closed day, last closed close vs 30-day high %)} from fapi BTCUSDT 1d (fresh, ≤ 2 weight)."""
    d, _ = Z.get("https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=1d&limit=1500")
    k = pd.DataFrame(d).iloc[:, :5].astype(float)
    k.columns = ["t", "o", "h", "l", "c"]
    k.index = pd.to_datetime(k.t, unit="ms")
    k = k.iloc[:-1]                                                     # closed days only
    bear = (k.c.ewm(span=50, adjust=False).mean() < k.c.ewm(span=200, adjust=False).mean())
    dd = (k.c / k.h.rolling(30).max() - 1) * 100
    nxt = k.index + pd.Timedelta(days=1)                                # known all of the next day
    return pd.Series(bear.values, index=nxt), pd.Series(dd.values, index=nxt)


def episodes(days):
    ep, last, e = {}, None, -1
    for d in sorted(set(days)):
        if last is None or (d - last).days > 4:
            e += 1
        ep[d] = e
        last = d
    return ep


def main(exp):
    bear, dd = btc_crash_by_day()
    close_ms, rsi, _ = Z.btc_rsi5()
    b = pd.read_csv(os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data", "bt_tp_state.csv"))
    r = pd.read_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_btc_rsi5.csv")).drop_duplicates(["pair", "entry_ms"])
    b = b.merge(r, on=["pair", "entry_ms"], how="left")
    kept = pd.read_csv(os.path.join(R, "reports", "THEORY6_ADD1_2026-12-14_data", "bt_exh.csv.gz"), usecols=["pair", "te"])
    b = b.merge(kept.rename(columns={"te": "entry_ms"}).drop_duplicates(), on=["pair", "entry_ms"], how="inner")
    b["d"] = pd.to_datetime(b.entry_ms, unit="ms").dt.normalize()
    b["dd"], b["bear"] = b.d.map(dd), b.d.map(bear).fillna(False).astype(bool)
    b["z760"] = (b.dd <= DDC) & (b.btc_rsi5 >= RSIC)
    print(f"# EXH crash pause — backtest {len(b)} kept (PREREG 1,672) · DL 760 zone {int(b.z760.sum())} · X {X:.3f}")
    K = b[~b.z760].reset_index(drop=True)
    K["net"] = K.w7
    K["exit_ms"] = K.entry_ms                                           # booked on the entry day (EXH holds ≤ 24 h), as DL 726 / 760
    cr = (K.bear & (K.dd <= -20)).values
    cdays = [d for d in bear.index if bool(bear.get(d)) and dd.get(d, 0) <= -20]     # every crash DAY (not only fill days), as the PREREG
    ep = episodes(cdays)
    K["ep"] = K.d.map(ep).fillna(-1).astype(int)
    d0, d1 = K.d.min(), pd.Timestamp("2026-12-11")
    print(f"span {d0:%Y-%m-%d} → {d1:%Y-%m-%d} · crash fills {int(cr.sum())} in {len(set(K.ep[cr]))} episodes\n")
    print("| cohort | N · WR · avg · Σ | 80 % LB | episodes (+) |\n|---|---|---|---|")
    for lab, m in (("crash (paused by P)", cr), ("not crash (kept)", ~cr), ("all", np.ones(len(K), bool))):
        g = K[m]
        e = g.groupby("ep").net.mean() if lab.startswith("crash") else pd.Series(dtype=float)
        print(f"| {lab} | {s(g.net)} | {lb80(g.net.values, g.entry_ms.values // DAY):+.2f} | {f'{len(e)} ({(e > 0).sum()})' if len(e) else '—'} |")
    print("\ncrash episodes: " + " · ".join(f"{K.d[K.ep == e].min():%Y-%m-%d} {len(g)} · {g.net.mean():+.2f}" for e, g in K[cr].groupby("ep")))
    print("crash by half-year: " + " · ".join(f"{h} {len(g)} · {g.net.mean():+.2f}" for h, g in K[cr].groupby("hl")))

    print("\n| rule | paused N · avg | fills · Σ before → after | DCR %/day | max DD % | worst day % |\n|---|---|---|---|---|---|")
    pb, pa = path(K.net, K.exit_ms, d0, d1), path(K.net[~cr], K.exit_ms[~cr], d0, d1)
    print(f"| **P (decides)** | {int(cr.sum())} · {K.net[cr].mean():+.2f} | {len(K)} · Σ {K.net.sum():+.0f} → {int((~cr).sum())} · Σ {K.net[~cr].sum():+.0f} "
          f"| {pb[0]:+.3f} → {pa[0]:+.3f} | {pb[1]:.1f} → {pa[1]:.1f} | {pb[2]:.2f} → {pa[2]:.2f} |")
    for m, lab in ((K.dd.values <= -20, "info: drawdown ≤ −20 % alone"), ((K.dd.values <= -30) & K.bear.values, "info: drawdown ≤ −30 % ∧ EMA bear"),
                   (K.bear.values, "info: EMA50 < EMA200 alone")):
        m = np.asarray(m, bool)
        p2 = path(K.net[~m], K.exit_ms[~m], d0, d1)
        print(f"| {lab} | {int(m.sum())} · {K.net[m].mean():+.2f} | → {int((~m).sum())} · Σ {K.net[~m].sum():+.0f} | {pb[0]:+.3f} → {p2[0]:+.3f} "
              f"| {pb[1]:.1f} → {p2[1]:.1f} | {pb[2]:.2f} → {p2[2]:.2f} |")
    leg1, leg2 = pa[0] >= pb[0], (pa[1] > pb[1] and pa[2] > pb[2])

    # leg 3 — shared book, its own EXH baseline rows paused in the crash
    import joint_short_sim as J
    T0, _ = J.load()
    T0 = T0[T0.sleeve != "WILLY"].reset_index(drop=True)
    td = pd.to_datetime(T0.entry_ms, unit="ms").dt.normalize()
    tc = (T0.sleeve.values == "EXH") & td.map(bear).fillna(False).astype(bool).values & (td.map(dd).values <= -20)

    def run(T):
        T = T.sort_values(["entry_ms", "prio"]).reset_index(drop=True)
        sm = J.sim(T, cap=False)
        return J.row("x", T, sm)
    jb, ja = run(T0.copy()), run(T0[~tc].copy())
    print(f"\nshared book (joint_short_sim, WILLY out; its EXH rows in the crash {int(tc.sum())} of {int((T0.sleeve == 'EXH').sum())}): "
          f"DCR {jb['dcr_1size']:+.3f} → {ja['dcr_1size']:+.3f} · max DD {jb['maxdd']:.1f} → {ja['maxdd']:.1f} · worst day {jb['worst_day']:.2f} → {ja['worst_day']:.2f}")
    leg3 = ja["dcr_1size"] >= jb["dcr_1size"] and ja["maxdd"] >= jb["maxdd"]

    # leg 4 — leave one crash episode out
    eps = sorted(set(K.ep[cr]))
    ok = 0
    rows = []
    for e in eps:
        keep = ~(cr & (K.ep.values == e))
        Kl, pl = K[keep], cr[keep]
        bl, al = path(Kl.net, Kl.exit_ms, d0, d1), path(Kl.net[~pl], Kl.exit_ms[~pl], d0, d1)
        h = al[0] >= bl[0] and al[1] > bl[1] and al[2] > bl[2]
        ok += h
        rows.append(f"{K.d[K.ep == e].min():%Y-%m-%d} {'✓' if h else '✗'}")
    print(f"leave one crash episode out: {ok} / {len(eps)} hold ({' · '.join(rows)})")
    leg4 = len(eps) > 0 and ok / len(eps) >= 0.75

    # leg 5 — real fills on today's stack (B30 + the newest export after 12-14 18:00)
    P = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"), parse_dates=["o", "cl"])
    P = P[(P.s == "EXHAUSTION_SHORT") & (P.blk.fillna("") == "") & P.net.notna()][["pair", "o", "net"]].copy()
    o = pd.read_csv(exp, low_memory=False)
    o = o[(o.entry_strategy == "EXHAUSTION_SHORT") & (o.status == "CLOSED")].copy()
    o["o"] = pd.to_datetime(o.opened_at)
    o["brsi"] = pd.to_numeric(o.entry_btc_rsi_closed, errors="coerce")
    o = o[o.o > P.o.max()]
    o["dd"] = o.o.dt.normalize().map(dd)
    o = o[~((o.dd <= DDC) & (o.brsi >= RSIC))]                          # newer fills: only the DL 760 zone is re-applied (E2 / B29 blocks not re-judged)
    new = o[["pair", "o"]].assign(net=o.pnl_percentage.values)
    A = pd.concat([P, new], ignore_index=True)
    A["d"] = A.o.dt.normalize()
    A["crash"] = A.d.map(bear).fillna(False).astype(bool) & (A.d.map(dd) <= -20)
    rc, rn = A[A.crash], A[~A.crash]
    lb = lb80(rc.net.values, rc.d.values)
    print(f"\nreal EXH on today's stack (B30 {len(P)} + {len(new)} newer): crash {s(rc.net)} · 80 % LB {lb:+.2f} · not crash {s(rn.net)} · "
          f"crash days {rc.d.min():%m-%d} → {rc.d.max():%m-%d}")
    leg5 = not (rc.net.mean() > 0 and lb > 0)

    legs = {"1 DCR not worse": leg1, "2 max DD and worst day better": leg2, "3 shared book": leg3, "4 leave-one-episode-out ≥ 75 %": leg4,
            "5 real fills do not contradict": leg5}
    print("\n" + "\n".join(f"- {'✅' if v else '❌'} {k}" for k, v in legs.items()))
    print(f"\n**VERDICT: {'PAUSE CANDIDATE (operator decides)' if all(legs.values()) else 'NO CHANGE'}**")


if __name__ == "__main__":
    main(sys.argv[1])
