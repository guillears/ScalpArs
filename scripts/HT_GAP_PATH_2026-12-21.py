#!/usr/bin/env python3
"""HT_GAP_PATH (2026-12-21, research only) — the futures-vs-spot gap's PATH inside WILLY_HT trades, jointly with open interest / flow, as a sell trigger.
Pre-registration: reports/HT_GAP_PATH_2026-12-21_PREREG.md (frozen before any number).
Re-used: 1m price cache + fetch (HT_DELAY_2026-12-21), net-exact walker (HT_WILLY_EXIT_2026-12-21), premium cache (HT_PREMIUM_2026-12-21),
5m metrics (STATE_EXIT_2026-11-21_common: OI $, top-trader position ratio, taker buy/sell volume ratio; data.binance.vision, 0 API weight).
Run: venv/bin/python -I scripts/HT_GAP_PATH_2026-12-21.py → reports/HT_GAP_PATH_2026-12-21_raw.md"""
import importlib
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts")]
D = importlib.import_module("HT_DELAY_2026-12-21")
W = importlib.import_module("HT_WILLY_EXIT_2026-12-21")
P = importlib.import_module("HT_PREMIUM_2026-12-21")
C = importlib.import_module("STATE_EXIT_2026-11-21_common")
MIN, M5 = 60_000, 300_000
F_IN, F_TK, SLIP = 0.05, 0.05, 0.10
RNG = np.random.default_rng(20261221)
NSHUF = 200
FEATS = ["netnow", "dd", "P", "dP_entry", "dP15", "dP30", "newlow", "dOI30", "dOI_entry", "taker15", "dtop30"]
MOTIV = {("EDENUSDT", "2026-12-21"), ("OUSDT", "2026-12-16")}


def at(ts, vals, t):
    i = np.searchsorted(ts, t, side="right") - 1
    return vals[i] if i >= 0 else np.nan


def fill_points(k, e, p, met, t):
    """→ (today net, today kind, list of decision-point dicts while today's trade is still open)."""
    today = W.walk(k, e, W.HT_TP, W.HT_HOLD)
    m0 = (t // MIN) * MIN
    pre = p[p[:, 0] + M5 <= m0]
    p0 = pre[-1, 1] if len(pre) else np.nan
    pc = {int(ot + M5): v for ot, v in p}
    if met is not None:
        mt = met["t"]
        oi0 = at(mt, met["oi"], m0)
    stop_mv, tp_mv = -W.STOP + F_IN + F_TK, W.HT_TP + F_IN + W.F_MK
    pts, pk, seen = [], -99.0, []
    for j in range(min(len(k), W.HT_HOLD)):
        hi, lo = W.mv(k[j, 2], e), W.mv(k[j, 3], e)
        if lo <= stop_mv or hi >= tp_mv:
            break
        pk = max(pk, hi - F_IN - F_TK)
        tc = int(k[j, 0]) + MIN
        v = pc.get(tc)
        if v is None:
            continue
        net = W.mv(k[j, 4], e) - F_IN - F_TK
        f = dict(j=j, sell=net - SLIP, netnow=net, dd=net - pk, P=v, dP_entry=v - p0,
                 dP15=v - pc.get(tc - 15 * MIN, np.nan), dP30=v - pc.get(tc - 30 * MIN, np.nan),
                 newlow=float(len(seen) > 0 and v < min(seen) - 0.10))
        seen.append(v)
        if met is not None:
            oi, oi30 = at(mt, met["oi"], tc), at(mt, met["oi"], tc - 30 * MIN)
            f["dOI30"] = (oi / oi30 - 1) * 100 if oi30 and np.isfinite(oi30) else np.nan
            f["dOI_entry"] = (oi / oi0 - 1) * 100 if oi0 and np.isfinite(oi0) else np.nan
            i = np.searchsorted(mt, tc, side="right")
            f["taker15"] = np.nanmean(met["taker_ls"][max(0, i - 3):i]) if i > 0 else np.nan
            f["dtop30"] = at(mt, met["top_pos"], tc) - at(mt, met["top_pos"], tc - 30 * MIN)
        else:
            f.update(dOI30=np.nan, dOI_entry=np.nan, taker15=np.nan, dtop30=np.nan)
        pts.append(f)
    return today[0], today[1], pts


def load():
    M = importlib.import_module("HT_LOSERS_CROWD2D_2026-12-20")
    c = M.cohort()
    c["t"] = c.opened_at.str[:19].map(lambda s: int(pd.Timestamp(s, tz="UTC").value // 10**6))
    ep = dict(zip(zip(c.pair, c.t), pd.to_numeric(c.entry_price, errors="coerce")))
    real = pd.read_csv(os.path.join(R, "reports", "HT_WILLY_EXIT_2026-12-21_data", "fills.csv"))[["block", "pair", "t"]]
    bt = pd.read_csv(os.path.join(R, "reports", "HT_DELAY_2026-12-21_data", "fills.csv"))
    bt = bt[bt.set.str.startswith("BT")].rename(columns={"set": "block"})[["block", "pair", "t"]]
    out, cov = [], dict(n=0, priced=0, met=0)
    for r in pd.concat([real, bt]).itertuples():
        cov["n"] += 1
        t, m0 = int(r.t), (int(r.t) // MIN) * MIN
        k, p = D.fetch(r.pair, m0), P.prem(r.pair, t)
        if k is None or len(k) < 100 or int(k[0, 0]) != m0 or p is None or len(p) < 30:
            continue
        e = ep.get((r.pair, t)) if r.block in ("master", "batch") else float(k[0, 1])
        if e is None or not np.isfinite(e):
            continue
        for ds in C.days_of(t - 3_600_000, t + 25 * 3_600_000):
            C.fetch_mday(r.pair, ds)
        met = C.metrics(r.pair, t - 3 * 3_600_000, t + 25 * 3_600_000)
        today, tk, pts = fill_points(k, e, p, met, t)
        if not np.isfinite(today):
            continue
        cov["priced"] += 1
        cov["met"] += met is not None
        day = pd.Timestamp(t, unit="ms").strftime("%Y-%m-%d")
        out.append(dict(block=r.block, pair=r.pair, t=t, day=day, today=today, today_k=tk, pts=pts, motiv=(r.pair, day) in MOTIV))
    return out, cov


def first_fire(fills, cond):
    """cond(point) → bool; → per-fill Δ array (sell at the first eligible point, else 0), fire flags."""
    dl, fired = np.zeros(len(fills)), np.zeros(len(fills), bool)
    for i, f in enumerate(fills):
        for q in f["pts"]:
            if q["netnow"] >= 1.0 and cond(q):
                dl[i], fired[i] = q["sell"] - f["today"], True
                break
    return dl, fired


def summarise(fills, dl, fired):
    a = np.array([f["today"] for f in fills])
    k = np.array([f["today_k"] for f in fills])
    t = np.array([f["t"] for f in fills])
    if not len(a):
        return dict(n=0)
    z0, z1 = D.dcr(t, a), D.dcr(t, a + dl)
    loo = [np.delete(dl, i).mean() for i in range(len(dl))] if len(dl) > 1 else [0]
    return dict(n=len(a), d=dl.mean(), wo1=np.sort(dl)[:-1].mean() if len(dl) > 1 else 0, fires=int(fired.sum()),
                days=len({f["day"] for f, x in zip(fills, fired) if x}), saved=dl[(k == "STOP") & fired].sum(), cut=dl[(k == "TP") & fired].sum(),
                nsv=int(((k == "STOP") & fired & (dl > 0)).sum()), nct=int(((k == "TP") & fired & (dl < 0)).sum()),
                dcr=f"{z0[0]:+.2f} → {z1[0]:+.2f}", dd=f"{z0[1]:.1f} → {z1[1]:.1f}", wd=f"{z0[2]:.1f} → {z1[2]:.1f}", loo=f"{min(loo):+.2f} … {max(loo):+.2f}")


def main():
    fills, cov = load()
    sets = {"DESIGN BT 2025": [f for f in fills if f["block"] == "BT 2025"], "HOLDOUT BT 2026": [f for f in fills if f["block"] == "BT 2026"],
            "REAL master": [f for f in fills if f["block"] == "master" and not f["motiv"]],
            "REAL batch": [f for f in fills if f["block"] == "batch" and not f["motiv"]],
            "motivating (EDEN, OUSDT 12-16)": [f for f in fills if f["motiv"]]}
    L = ["# HT_GAP_PATH 2026-12-21 — raw (pre-registration: reports/HT_GAP_PATH_2026-12-21_PREREG.md)", "",
         f"**N reconcile:** fills in {cov['n']} → priced {cov['priced']} · with 5m metrics {cov['met']} · " + " · ".join(f"{k} {len(v)}" for k, v in sets.items()), ""]
    allp = [q for f in fills for q in f["pts"] if q["netnow"] >= 1.0]
    L += ["**Coverage (decision points with the trade ≥ +1 % net):** " + f"{len(allp)} points · " + " · ".join(
        f"{c} {np.mean([np.isfinite(q.get(c, np.nan)) for q in allp]):.0%}" for c in FEATS), "",
          "Blind spots: no spot-side flow (only the premium); account long/short ratio not in the vision metrics read (top-trader position ratio used); "
          "metrics are 5m snapshots (a 1–4 min lag vs the live book).", ""]
    rules = {"A1 ABSORB": lambda q: q["dP30"] <= -0.20 and q["dOI30"] > 0,
             "A2 ABSORB_CONFIRM": lambda q: q["dP30"] <= -0.20 and q["dOI30"] > 0 and q["taker15"] < 1.0,
             "A3 NEW_WIDEST": lambda q: q["newlow"] > 0 and q["dOI_entry"] > 0,
             "A4 ABSORB_FROM_ENTRY": lambda q: q["dP_entry"] <= -0.30 and q["dOI_entry"] > 0,
             "C1 counter (gap widens, OI falls)": lambda q: q["dP30"] <= -0.20 and q["dOI30"] <= 0}
    L += ["## Primary — theory rules (sell at the first 5m close where the rule holds and the trade is ≥ +1 % net)", "",
          "| rule | set | N | Δ %/fill | w/o best 1 | fires (days) | stops saved n (Σ) | TPs cut n (Σ) | DCR %/day | max DD | worst day | LOO Δ |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    verdict = {}
    for name, rule in rules.items():
        res = {}
        for s, fl in sets.items():
            dl, fd = first_fire(fl, lambda q, rule=rule: bool(rule(q)))
            m = summarise(fl, dl, fd)
            res[s] = m
            if m["n"]:
                L.append(f"| {name} | {s} | {m['n']} | {m['d']:+.3f} | {m['wo1']:+.3f} | {m['fires']} ({m['days']}) | {m['nsv']} ({m['saved']:+.1f}) | "
                         f"{m['nct']} ({m['cut']:+.1f}) | {m['dcr']} | {m['dd']} | {m['wd']} | {m['loo']} |")
        if name.startswith("A"):
            rm, rb = res["REAL master"], res["REAL batch"]
            real_fires = rm["fires"] + rb["fires"]
            real_days = len({f["day"] for s in ("REAL master", "REAL batch") for f in sets[s]
                             for q in f["pts"] if q["netnow"] >= 1 and rule(q)})
            ok = (rm["d"] > 0 and rb["d"] > 0 and rm["wo1"] > 0 and rb["wo1"] > 0 and (rm["saved"] + rb["saved"]) >= -(rm["cut"] + rb["cut"])
                  and res["HOLDOUT BT 2026"]["d"] >= 0 and not (res["DESIGN BT 2025"]["d"] < 0 and res["HOLDOUT BT 2026"]["d"] < 0)
                  and real_fires >= 5 and real_days >= 4)
            verdict[name] = ok
    L += ["", "**Primary verdicts (frozen bar):** " + " · ".join(f"{k} {'CANDIDATE' if v else 'FAIL'}" for k, v in verdict.items()), ""]
    # ---- broad screen
    des = sets["DESIGN BT 2025"]
    dp = [q for f in des for q in f["pts"] if q["netnow"] >= 1.0]
    conds = []
    for c in FEATS:
        x = np.array([q.get(c, np.nan) for q in dp], float)
        x = x[np.isfinite(x)]
        if len(x) < 20:
            continue
        if c == "newlow":
            conds.append((f"{c}=1", c, ">", 0.5))
            continue
        t1, med, t2 = np.percentile(x, [33.3, 50, 66.7])
        conds += [(f"{c}≤{t1:.2f}", c, "<=", t1), (f"{c}≤{med:.2f}", c, "<=", med), (f"{c}>{med:.2f}", c, ">", med), (f"{c}≥{t2:.2f}", c, ">=", t2)]
    half = [x for x in conds if ("≤" in x[0] and "33" not in x[0]) or True]
    one = [(n, [(c, o, v)]) for n, c, o, v in conds]
    two = [(f"{a[0]} ∧ {b[0]}", [(a[1], a[2], a[3]), (b[1], b[2], b[3])]) for a, b in combinations(half, 2) if a[1] != b[1]]
    family = one + two

    def ev(q, cl):
        for c, o, v in cl:
            x = q.get(c, np.nan)
            if not np.isfinite(x):
                return False
            if (o == "<=" and not x <= v) or (o == ">" and not x > v) or (o == ">=" and not x >= v):
                return False
        return True

    # matrix of eligible points per DESIGN fill for the null (circular shift within the fill's eligible points)
    elig = [[q for q in f["pts"] if q["netnow"] >= 1.0] for f in des]
    today_d = np.array([f["today"] for f in des])
    Lmax = max(1, max(len(e) for e in elig))
    sell = np.full((len(des), Lmax), np.nan)
    for i, e in enumerate(elig):
        sell[i, :len(e)] = [q["sell"] for q in e]
    lens = np.array([len(e) for e in elig])
    shifts = [RNG.integers(0, np.maximum(lens, 1)) for _ in range(NSHUF)]

    def score(mask):
        any_ = mask.any(1)
        fi = mask.argmax(1)
        dl = np.where(any_, sell[np.arange(len(des)), fi] - today_d, 0.0)
        return dl.mean()

    obs, null_max = [], np.full(NSHUF, -np.inf)
    ar = np.arange(Lmax)
    for name, cl in family:
        mask = np.zeros((len(des), Lmax), bool)
        for i, e in enumerate(elig):
            mask[i, :len(e)] = [ev(q, cl) for q in e]
        s = score(mask)
        obs.append((name, cl, s, int(mask.any(1).sum())))
        for b in range(NSHUF):
            idx = (ar[None, :] + shifts[b][:, None]) % np.maximum(lens, 1)[:, None]
            sm = np.take_along_axis(mask, idx, 1) & (ar[None, :] < lens[:, None])
            null_max[b] = max(null_max[b], score(sm))
    q95 = np.percentile(null_max, 95)
    obs.sort(key=lambda x: -x[2])
    L += [f"## Broad screen — {len(family)} conditions (1D {len(one)} + 2D {len(two)}), each ∧ net ≥ +1 %, thresholds frozen on DESIGN", "",
          f"Family-wise null on DESIGN (circular shift within each fill's eligible points, {NSHUF} shuffles): 95th pct of the max mean Δ = **{q95:+.3f} %/fill**; "
          f"survivors (DESIGN Δ > null 95th) = **{sum(1 for o in obs if o[2] > q95)}**", "",
          "| # | condition | DESIGN Δ (fires) | beats null | HOLDOUT Δ (fires) | REAL master Δ (fires) | REAL batch Δ (fires) | motivating Δ |", "|---|---|---|---|---|---|---|---|"]
    for i, (name, cl, s, nf) in enumerate(obs[:20]):
        cells = []
        for sname in ("HOLDOUT BT 2026", "REAL master", "REAL batch", "motivating (EDEN, OUSDT 12-16)"):
            dl, fd = first_fire(sets[sname], lambda q, cl=cl: ev(q, cl))
            cells.append(f"{dl.mean():+.3f} ({int(fd.sum())})")
        L.append(f"| {i + 1} | {name} | {s:+.3f} ({nf}) | {'yes' if s > q95 else 'no'} | " + " | ".join(cells) + " |")
    out = os.path.join(R, "reports", "HT_GAP_PATH_2026-12-21_data")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame([dict(block=f["block"], pair=f["pair"], t=f["t"], today=f["today"], today_k=f["today_k"], **q) for f in fills for q in f["pts"]]).to_csv(
        os.path.join(out, "points.csv"), index=False)
    open(os.path.join(R, "reports", "HT_GAP_PATH_2026-12-21_raw.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
