#!/usr/bin/env python3
"""Whole-account sizing with the DIST trail at HT size (pre-registered: reports/ACCOUNT_SIZING_2026-12-19_PREREG.md). Research only.
Usage: venv/bin/python -I scripts/ACCOUNT_SIZING_2026-12-19.py <orders export>"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
OUT = os.path.join(R, "reports", "ACCOUNT_SIZING_2026-12-19.md")
DAY = 86_400_000
L = []
say = lambda s="": (print(s), L.append(s))


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


TH = _mod("TH", "DIST_TRAIL_HT_2026-12-19.py")     # stats / daily / book_cap / bt_sleeves / X0 / batch pieces
TS = _mod("TS", "EXH_TP_SIZE_2026-12-19.py")      # EXH today's-stack walks with TP caps (bt + batch)
X0, XD = TH.X0, TH.XD_AFTER
XE = {"0.5 × 5×": X0["EXHAUSTION_SHORT"], "0.75 × 5×": 0.75 * TH.SLOT * 5, "0.25 × 5×": 0.25 * TH.SLOT * 5}
OPTS = [("A today (DL 792): EXH TP 7 · 0.5 × 5×", 7, "0.5 × 5×", True), ("B: EXH TP 5 · 0.5 × 5×", 5, "0.5 × 5×", True),
        ("C: EXH TP 7 · 0.75 × 5×", 7, "0.75 × 5×", True), ("D: EXH TP 5 · 0.75 × 5×", 5, "0.75 × 5×", True),
        ("E: EXH TP 7 · 0.25 × 5× (half)", 7, "0.25 × 5×", True), ("F before DL 792: EXH TP 7 · DIST Exit B 0.5 × 5×", 7, "0.5 × 5×", False)]
KS = np.round(np.arange(0.05, 2.0001, 0.05), 2)


def k_at(fn):
    """largest K with worst day ≥ −20 % (fn(K) → daily returns)."""
    best = None
    for k in KS:
        if TH.stats(fn(k))[2] < -20:
            break
        best = k
    return best


def show(name, fn):
    a = TH.stats(fn(1.0))
    k = k_at(fn)
    b = TH.stats(fn(k)) if k else (np.nan,) * 4
    say(f"| {name} | {a[0]:+.2f} | {a[1]:.1f} % | {a[2]:.1f} % | {k if k else '< 0.05'} | {b[0]:+.2f} | {b[1]:.1f} % |")
    return dict(name=name, dcr=a[0], dd=a[1], wd=a[2], k=k, dcr_k=b[0], dd_k=b[1])


def main(exp):
    say("# Whole-account sizing with the DIST trail at HT size (2026-12-19)\n")
    say("Pre-registration: `reports/ACCOUNT_SIZING_2026-12-19_PREREG.md` (unchanged). Code: `scripts/ACCOUNT_SIZING_2026-12-19.py`. "
        "K = one multiplier on EVERY sleeve's size; 'at −20 %' = the largest K whose worst day stays ≥ −20 % of the account.\n")
    # ── backtest book
    BT, G = TH.bt_sleeves()
    BT.pop("EXHAUSTION_SHORT", None)                 # replaced by the today's-stack 1m walks below
    E = TS.bt()
    B0, B1 = pd.Timestamp("2025-02-03"), pd.Timestamp("2026-11-13")
    b0, b1 = B0.value // 10**6, (B1 + pd.Timedelta(days=1)).value // 10**6
    rows = []
    for s, (op, cl, net) in BT.items():
        k = (op >= b0) & (op < b1)
        rows.append(pd.DataFrame(dict(s=s, op=op[k], cl=cl[k], net=net[k], X=X0[s])))
    base = pd.concat(rows, ignore_index=True)
    g = G[(G.te >= b0) & (G.te < b1)]
    e = E[(E.te >= b0) & (E.te < b1)]
    def dist(trail):
        if trail:
            return pd.DataFrame(dict(s="DISTRIBUTION_SHORT", op=g.te.values, cl=pd.to_numeric(g["M_TRAIL|x"]).fillna(g.x_base).values, net=g.M_TRAIL.values, X=XD))
        return pd.DataFrame(dict(s="DISTRIBUTION_SHORT", op=g.te.values, cl=g.x_base.values, net=g.base.values, X=X0["DISTRIBUTION_SHORT"]))
    def exh(cap, size):
        return pd.DataFrame(dict(s="EXHAUSTION_SHORT", op=e.te.values, cl=pd.to_numeric(e[f"c{cap}|x"]).fillna(e.te).values, net=e[f"c{cap}"].values, X=XE[size]))
    say(f"## ① Backtest book {B0:%Y-%m-%d} → {B1:%Y-%m-%d} (HT · WILLY · ENCORE · EXH {len(e)} · DIST {len(g)}; live 4-position book)\n")
    say("| option | %/day @ listed sizes | max DD | worst day | K at worst day −20 % | %/day at K | max DD at K |\n|---|---|---|---|---|---|---|")
    res = []
    for name, cap, size, trail in OPTS:
        A = pd.concat([base, exh(cap, size), dist(trail)], ignore_index=True)
        Kp = A.iloc[TH.book_cap(A.op.values, A.cl.values)]
        res.append(show(name, lambda k, Kp=Kp: TH.daily(Kp.cl, Kp.net, Kp.X * k, B0, B1).values))
    say("")
    # share of the worst days
    A = pd.concat([base, exh(7, "0.5 × 5×"), dist(True)], ignore_index=True)
    Kp = A.iloc[TH.book_cap(A.op.values, A.cl.values)].copy()
    Kp["acct"] = Kp.net * Kp.X / 100 * 100
    Kp["day"] = pd.to_datetime(Kp.cl, unit="ms").dt.normalize()
    ds = Kp.groupby("day").acct.sum().sort_values()
    say("Option A — worst 5 book days (account %, by sleeve): " + " · ".join(
        f"{d:%Y-%m-%d} {v:+.1f} (" + ", ".join(f"{TH.NAME[s]} {x:+.1f}" for s, x in Kp[Kp.day == d].groupby("s").acct.sum().sort_values().items()) + ")"
        for d, v in ds.head(5).items()) + "\n")
    # ── batch book
    say("## ② Current batch book 11-18 → 12-19 on today's filters (in-sample; never decides alone)\n")
    Pb = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"), parse_dates=["o", "cl"])
    o = pd.read_csv(exp, low_memory=False)
    o = o[o.status == "CLOSED"].copy()
    o["o"], o["cl"] = pd.to_datetime(o.opened_at), pd.to_datetime(o.closed_at)
    new = o[o.o > Pb.o.max()]
    Bk = pd.concat([Pb, pd.DataFrame(dict(s=new.entry_strategy, pair=new.pair, o=new.o, cl=new.cl, net=new.pnl_percentage, blk=np.nan))], ignore_index=True)
    Bk = Bk[(Bk.blk.fillna("") == "") & Bk.s.isin(TH.CFG)].copy()
    Bk["te"] = Bk.o.values.astype("datetime64[ms]").astype("int64")
    Bk["clm"] = Bk.cl.values.astype("datetime64[ms]").astype("int64")
    W = pd.read_pickle(os.path.join(R, "reports", "SHORT_WILLY_EXIT_2026-12-19_data", "batch.pkl"))
    Bk = Bk.merge(W[W.s == "DISTRIBUTION_SHORT"][["pair", "te", "M_TRAIL", "M_TRAIL|x"]], on=["pair", "te"], how="left")
    EB = TS.batch(exp)
    Bk = Bk.merge(EB.rename(columns={c: "e_" + c for c in EB.columns if c not in ("pair", "te")}), on=["pair", "te"], how="left")
    d0, d1 = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-19")
    say("| option | %/day @ listed sizes | max DD | worst day | K at worst day −20 % | %/day at K | max DD at K |\n|---|---|---|---|---|---|---|")
    D, Ex = Bk.s == "DISTRIBUTION_SHORT", Bk.s == "EXHAUSTION_SHORT"
    for name, cap, size, trail in OPTS:
        net = Bk.net.values.copy()
        cl = Bk.clm.values.copy().astype(float)
        X = Bk.s.map(X0).values.astype(float)
        if trail:
            net[D] = Bk.M_TRAIL[D].values
            cl[D] = pd.to_numeric(Bk["M_TRAIL|x"][D]).fillna(Bk.clm[D]).values
            X[D] = XD
        ec = Bk[f"e_c{cap}"][Ex]
        net[Ex] = np.where(ec.notna(), ec.values, net[Ex])
        cl[Ex] = np.where(ec.notna(), pd.to_numeric(Bk[f"e_c{cap}|x"][Ex]).fillna(Bk.clm[Ex]).values, cl[Ex])
        X[Ex] = XE[size]
        show(name, lambda k, net=net, cl=cl, X=X: TH.daily(cl.astype("int64"), net, X * k, d0, d1).values)
    say("")
    # ── decision
    best = max(res, key=lambda r: (r["dcr_k"] if r["k"] else -9))
    ties = [r for r in res if r["k"] and r["dcr_k"] >= best["dcr_k"] - 0.05]
    pick = max(ties, key=lambda r: r["dd_k"])
    say("## Decision (pre-registered rule: highest backtest %/day at its −20 % K; within 0.05 = tie → smaller max DD)\n")
    say(f"Best %/day at K: {best['name']} ({best['dcr_k']:+.2f} at K {best['k']}) · ties within 0.05: {', '.join(r['name'] for r in ties)} → **{pick['name']}** at K {pick['k']} "
        f"({pick['dcr_k']:+.2f} %/day, max DD {pick['dd_k']:.1f} %)")
    open(OUT, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-19_12-32-13.csv"))
