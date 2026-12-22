#!/usr/bin/env python3
"""HT_TP_REJECT (2026-12-21, research only) — FRENZY_WILLY_HT sold after 3 failed tries just under the TP, on today's exit (+6 / −4 / 24 h).
Pre-registration: reports/HT_TP_REJECT_2026-12-21_PREREG.md (frozen before any number).
Cohort + 1m cache + walker = scripts/HT_DELAY_2026-12-21.py (re-used, not changed). EDEN 12-21 (motivating case) shown apart, in no leg.
Run: venv/bin/python -I scripts/HT_TP_REJECT_2026-12-21.py [EDEN orders export csv]  → reports/HT_TP_REJECT_2026-12-21_raw.md"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts")]
D = importlib.import_module("HT_DELAY_2026-12-21")
TP, SL, HOLD = D.TP, D.SL, D.HOLD
FEE_IN, FEE_TP, FEE_OUT, SLIP = D.FEE_IN, D.FEE_TP, D.FEE_OUT, D.SLIP
MIN = D.MIN
PRIMARY = (0.5, 3, 20)
CELLS = [(b, n, s) for b in (0.3, 0.5, 0.75) for n in (2, 3, 4) for s in (0, 20)]


def walk_rule(k, e, band, ntry, span):
    """today's walk + the rejection exit → (today net, today kind, rule net, rule kind, fired)."""
    up, dn, lo = e * (1 + TP / 100), e * (1 - SL / 100), e * (1 + (TP - band) / 100)
    j1 = min(len(k), HOLD)
    base = D.walk(k, 0, e)
    starts, in_try = [], False
    for j in range(j1):
        if k[j, 3] <= dn:
            return base + (-SL - FEE_IN - FEE_OUT - SLIP, "STOP", False)
        if k[j, 2] >= up:
            return base + (TP - FEE_IN - FEE_TP, "TP", False)
        h = k[j, 2]
        if h >= lo:
            if not in_try:
                starts.append(j)
                in_try = True
        elif in_try:
            in_try = False
            if len(starts) >= ntry and starts[ntry - 1] - starts[0] >= span:
                return base + ((k[j, 4] / e - 1) * 100 - FEE_IN - FEE_OUT - SLIP, "REJECT", True)
    if j1 < HOLD:
        return base + (np.nan, "SHORT", False)
    return base + ((k[j1 - 1, 4] / e - 1) * 100 - FEE_IN - FEE_OUT, "TIME", False)


def load(eden_csv):
    f = pd.read_csv(os.path.join(R, "reports", "HT_DELAY_2026-12-21_data", "fills.csv"))
    rows = []
    for r in f.itertuples():
        m0 = (int(r.t) // MIN) * MIN
        k = D.fetch(r.pair, m0)
        if k is None or len(k) < 10 or int(k[0, 0]) != m0:
            continue
        rows.append(dict(set=r.set, pair=r.pair, t=int(r.t), booked=r.booked, k=k, e=None))
    real = pd.DataFrame([x for x in rows if x["set"] in ("master", "batch")])
    # booked entry for real fills = the HT_DELAY cohort's entry price
    M = importlib.import_module("HT_LOSERS_CROWD2D_2026-12-20")
    c = M.cohort()
    c["t"] = c.opened_at.str[:19].map(lambda s: int(pd.Timestamp(s, tz="UTC").value // 10**6))
    ep = {(p, t): float(x) for p, t, x in zip(c.pair, c.t, pd.to_numeric(c.entry_price, errors="coerce"))}
    for x in rows:
        x["e"] = ep.get((x["pair"], x["t"])) if x["set"] in ("master", "batch") else float(x["k"][0, 1])
    if eden_csv and os.path.exists(eden_csv):
        o = pd.read_csv(eden_csv, low_memory=False)
        o = o[(o.pair == "EDENUSDT") & (o.entry_strategy == "FRENZY_WILLY_HT") & (o.opened_at.str.startswith("2026-12-21"))]
        for r in o.itertuples():
            t = int(pd.Timestamp(r.opened_at[:19], tz="UTC").value // 10**6)
            k = D.fetch("EDENUSDT", (t // MIN) * MIN)
            rows.append(dict(set="EDEN (motivating)", pair="EDENUSDT", t=t, booked=r.pnl_percentage, k=k, e=float(r.entry_price)))
    n_real = len(real)
    return [x for x in rows if x["e"] is not None and np.isfinite(x["e"])], n_real, len(f)


def run(rows, cell):
    out = []
    for x in rows:
        a, ak, b, bk, fired = walk_rule(x["k"], x["e"], *cell)
        out.append(dict(set=x["set"], pair=x["pair"], t=x["t"], booked=x["booked"], today=a, today_k=ak, rule=b, rule_k=bk, fired=fired))
    d = pd.DataFrame(out).dropna(subset=["today", "rule"])
    d["dl"] = d.rule - d.today
    return d


def main():
    eden = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("HT_EXPORT", "")
    rows, n_real, n_file = load(eden)
    L = ["# HT_TP_REJECT 2026-12-21 — raw (pre-registration: reports/HT_TP_REJECT_2026-12-21_PREREG.md)", ""]
    d = run(rows, PRIMARY)
    sets = ["master", "batch", "BT 2025", "BT 2026"]
    L += [f"**N reconcile:** HT_DELAY fills.csv {n_file} → loaded {len(rows)} (incl. EDEN) → priced {len(d)} · "
          + " · ".join(f"{s} {int((d.set == s).sum())}" for s in sets + ['EDEN (motivating)']), ""]
    re_ = d[d.set.isin(["master", "batch"])]
    L += [f"**Parity (real, today walk vs booked):** same sign {(np.sign(re_.today) == np.sign(re_.booked)).mean():.0%} · mean gap {np.mean(re_.today - re_.booked):+.2f}", ""]
    L += ["## Primary (band 0.5 % · 3 tries · ≥ 20 min)", "",
          "| set | N | today avg | rule avg | Δ /fill | fires | saved (Σ Δ) | cut (Σ Δ) | other fires (Σ Δ) | DCR today → rule | max DD | worst day |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    legs = {}
    for s in sets + ["BT all", "real", "EDEN (motivating)"]:
        g = d[d.set.str.startswith("BT")] if s == "BT all" else d[d.set.isin(["master", "batch"])] if s == "real" else d[d.set == s]
        if not len(g):
            continue
        f = g[g.fired]
        sv, ct = f[f.today_k != "TP"], f[f.today_k == "TP"]
        z0, z1 = D.dcr(g.t, g.today), D.dcr(g.t, g.rule)
        legs[s] = g.dl.mean()
        L.append(f"| {s} | {len(g)} | {g.today.mean():+.2f} | {g.rule.mean():+.2f} | {g.dl.mean():+.3f} | {len(f)} | "
                 f"{int((sv.dl > 0).sum())} ({sv.dl[sv.dl > 0].sum():+.1f}) | {len(ct)} ({ct.dl.sum():+.1f}) | "
                 f"{int(((f.today_k != 'TP') & (f.dl <= 0)).sum())} ({f[(f.today_k != 'TP') & (f.dl <= 0)].dl.sum():+.1f}) | "
                 f"{z0[0]:+.3f} → {z1[0]:+.3f} | {z0[1]:.1f} → {z1[1]:.1f} | {z0[2]:.1f} → {z1[2]:.1f} |")
    bt = d[d.set.str.startswith("BT")]
    nf = int(bt.fired.sum())
    wo3 = np.sort(bt.dl.values)[:-3].mean()
    wo1 = np.sort(re_.dl.values)[:-1].mean()
    lo = D.boot_lo(bt.t, bt.dl)
    checks = [("① ≥ 5 BT fires", nf >= 5, f"{nf}"), ("② Δ BT 2025 > 0", legs.get("BT 2025", 0) > 0, f"{legs.get('BT 2025', 0):+.3f}"),
              ("② Δ BT 2026 > 0", legs.get("BT 2026", 0) > 0, f"{legs.get('BT 2026', 0):+.3f}"), ("② Δ real > 0", legs.get("real", 0) > 0, f"{legs.get('real', 0):+.3f}"),
              ("③ BT w/o best 3 > 0", wo3 > 0, f"{wo3:+.3f}"), ("③ real w/o best 1 > 0", wo1 > 0, f"{wo1:+.3f}"), ("④ BT day-boot 95 % lower > 0", lo > 0, f"{lo:+.3f}")]
    L += ["", "**Frozen bar:**", ""] + [f"- {n}: {v} → {'pass' if ok else 'FAIL'}" for n, ok, v in checks]
    L += ["", f"**Verdict: {'CANDIDATE (operator decides)' if all(ok for _, ok, _ in checks) else 'NO CHANGE'}** ({sum(ok for _, ok, _ in checks)} / {len(checks)} legs)", ""]
    L += ["Fired fills (all sets): " + "; ".join(f"{r.set} {r.pair} {pd.Timestamp(r.t, unit='ms'):%Y-%m-%d} today {r.today_k} {r.today:+.2f} → {r.rule:+.2f}"
                                               for r in d[d.fired].itertuples()), ""]
    # how often does a fill even reach the band, and what happens after
    L += ["## Base rates — fills whose high reached the 0.5 % band (≥ +5.5 %) without the TP that bar", "",
          "| set | reached band | then TP | then STOP | then TIME | of those with ≥ 3 tries: TP / not |", "|---|---|---|---|---|---|"]
    for s in sets:
        g = [x for x in rows if x["set"] == s]
        reach, tp, st, tm, t3tp, t3no = 0, 0, 0, 0, 0, 0
        for x in g:
            a, ak, _, _, _ = walk_rule(x["k"], x["e"], 0.5, 99, 0)
            k, e = x["k"], x["e"]
            j1 = min(len(k), HOLD)
            hit = False
            starts, in_try = [], False
            for j in range(j1):
                if k[j, 3] <= e * (1 - SL / 100) or k[j, 2] >= e * (1 + TP / 100):
                    break
                if k[j, 2] >= e * 1.055:
                    hit = True
                    if not in_try:
                        starts.append(j)
                        in_try = True
                else:
                    in_try = False
            if hit:
                reach += 1
                tp += ak == "TP"
                st += ak == "STOP"
                tm += ak == "TIME"
                if len(starts) >= 3:
                    t3tp += ak == "TP"
                    t3no += ak != "TP"
        L.append(f"| {s} | {reach} | {tp} | {st} | {tm} | {t3tp} / {t3no} |")
    L += ["", "## Sensitivity (shown, never decides) — Δ %/fill BT 2025 · BT 2026 · real · fires BT / real", "",
          "| band | tries | span | Δ BT 2025 | Δ BT 2026 | Δ real | fires BT | fires real |", "|---|---|---|---|---|---|---|---|"]
    for cell in CELLS:
        g = run(rows, cell)
        b25, b26, rr = (g[g.set == "BT 2025"].dl.mean(), g[g.set == "BT 2026"].dl.mean(), g[g.set.isin(["master", "batch"])].dl.mean())
        L.append(f"| {cell[0]} | {cell[1]} | {cell[2]} | {b25:+.3f} | {b26:+.3f} | {rr:+.3f} | {int(g[g.set.str.startswith('BT')].fired.sum())} | "
                 f"{int(g[g.set.isin(['master', 'batch'])].fired.sum())} |" + (" ← primary" if cell == PRIMARY else ""))
    out = os.path.join(R, "reports", "HT_TP_REJECT_2026-12-21_data")
    os.makedirs(out, exist_ok=True)
    d.to_csv(os.path.join(out, "primary.csv"), index=False)
    open(os.path.join(R, "reports", "HT_TP_REJECT_2026-12-21_raw.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
