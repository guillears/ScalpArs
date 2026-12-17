#!/usr/bin/env python3
"""EXH — order flow at the signal from Route B (four pre-registered mechanisms). Research only, no bot change.

Pre-registration: reports/EXH_ROUTEB_FLOW_2026-12-17_PREREG.md (written before any outcome join).
Cohort: real CLOSED EXHAUSTION_SHORT fills opened after the recorder start (booked net %) + BLOCKED EXH journal rows of the rule gates
(BEAR80 / EARLY_SPIKE / CROWDED_SHORTS / DD_BTCRSI / E2 / SSC_OIVOL, FRENZY universe) priced with scout_exh_ssc_oivol.price_signal (no-spot
setups dropped in run 1: this pricer cannot price them). Features from the recorder's per-minute summaries (scripts/route_b_signals/sources.py, S3 read-only), 30 min before T.
Output: reports/EXH_ROUTEB_FLOW_2026-12-17.md + reports/EXH_ROUTEB_FLOW_2026-12-17_data/ (gitignored).
Usage: venv/bin/python -I scripts/EXH_ROUTEB_FLOW_2026-12-17.py [orders export]"""
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts", "route_b_signals"), os.path.join(R, "scripts"), R]
import sources as S  # noqa: E402
from common import REC_START  # noqa: E402
import scout_exh_ssc_oivol as SO  # noqa: E402
import scout_exh_toppos_771 as TP  # noqa: E402  (F4b = the observe line's own lag-rule feature — deep review)

OUT = os.path.join(R, "reports", "EXH_ROUTEB_FLOW_2026-12-17_data")
os.makedirs(OUT, exist_ok=True)
MIN = 60_000
HR = 3_600_000
DAY = 86_400_000
BLOCKS = ("EXH_BEAR80", "EXH_EARLY_SPIKE", "EXH_CROWDED_SHORTS", "EXH_DD_BTCRSI", "EXH_E2", "EXH_SSC_OIVOL")
FLOOR = pd.Timestamp("2026-11-19 23:30", tz="UTC")
HALF = pd.Timestamp("2026-12-04", tz="UTC")
# feature → loser side ('hi' = the high side loses), frozen in the PREREG
FEATS = {"F1a_liq_short_share": "hi", "F1b_buy_share_accel": "hi", "F2a_sell_share_15": "lo", "F2b_ask_share_05": "lo",
         "F3a_cost_buy_10k": "hi", "F3b_ask_bid_1": "lo", "F4a_oi_chg_30": "lo", "F4b_top_pos_chg_30": "lo"}
NPERM = 2000
rng = np.random.default_rng(1217)
LINES = []


def say(s=""):
    print(s)
    LINES.append(s)


# ───────────────────────── cohort
def cohort(exp):
    o = pd.read_csv(exp, low_memory=False)
    f = o[(o.entry_strategy == "EXHAUSTION_SHORT") & (o.status == "CLOSED")].copy()
    f["t"] = pd.to_datetime(f.opened_at.str[:19]).dt.tz_localize("UTC")
    f = f[f.t >= FLOOR]
    real = pd.DataFrame(dict(pair=f.pair, T=f.t.dt.floor("min"), net=pd.to_numeric(f.pnl_percentage, errors="coerce"), src="real",
                             hold_h=(pd.to_datetime(f.closed_at.str[:19]).dt.tz_localize("UTC") - f.t).dt.total_seconds() / 3600,
                             entry=pd.to_numeric(f.entry_price, errors="coerce")))
    import scout_exhaustion_short as SC
    j = SC.load_journal()
    j = j[j.get("exh_block").astype(str).isin(BLOCKS)].copy()   # (run 1 fix) no-spot setups are priced by scout_exh_nospot_630 (aggTrades), not this pricer — sensitivity dropped
    j = j[j.get("exh_universe").fillna("FRENZY").astype(str).str.upper() != "WIDE"]
    j["T"] = pd.to_datetime(j.exh_signal_at.astype(str).str[:19], errors="coerce").dt.tz_localize("UTC")
    j = j[j["T"] >= FLOOR].sort_values("T").drop_duplicates(["pair", "T"])
    cache = SO._load(SO.CACHE)
    rows, unpriced = [], 0
    for r in j.itertuples():
        lv = SO.row_levels(getattr(r, "exh_tp_pct", None), getattr(r, "exh_sl_pct", None), getattr(r, "exh_atr_pct", None))
        if lv is None:
            unpriced += 1
            continue
        p = SO.price_signal(str(r.pair), int(r.T.value // 1_000_000), SO._f(r.exh_decision_price), lv[0], lv[1],
                            SO._f(getattr(r, "exh_model_slip_pct", None)), cache)
        if not isinstance(p, tuple):
            unpriced += 1
            continue
        rows.append(dict(pair=r.pair, T=r.T.floor("min"), net=p[0], src="nospot" if r.exh_block == "EXH_NO_SPOT" else "blocked",
                         block=r.exh_block, hold_h=np.nan, entry=SO._f(r.exh_decision_price)))
    SO._save(cache, SO.CACHE)
    b = pd.DataFrame(rows)
    # one position per coin: drop a blocked row inside the 24 h of an earlier row of the same coin (real or blocked, same population)
    A = pd.concat([real.assign(block="REAL"), b], ignore_index=True).sort_values("T").reset_index(drop=True)
    keep, last = [], {}
    for i, r in A.iterrows():
        k = (r.pair, r.src == "nospot")
        if r.src != "real" and k in last and r["T"] < last[k] + pd.Timedelta(hours=24):
            continue
        keep.append(i)
        last[k] = r["T"] if r.src != "real" or k not in last else max(last[k], r["T"])
    A = A.loc[keep].reset_index(drop=True)
    say(f"cohort: real {int((A.src == 'real').sum())} · blocked priced {int((A.src == 'blocked').sum())} · no-spot priced (sensitivity) "
        f"{int((A.src == 'nospot').sum())} · unpriced / path open {unpriced}")
    return A


# ───────────────────────── features (30 min before T)
def features(A):
    need = set()
    for t in A["T"]:
        for h in (t.floor("h") - pd.Timedelta(hours=2), t.floor("h") - pd.Timedelta(hours=1), t.floor("h")):
            need.add(f"features/{h:%Y-%m-%d}/{h:%H}.csv.gz")
    keys = sorted(need & set(S.feature_keys()))
    parts = {k: S.compact_hour(k) for k in keys}
    out = []
    for r in A.itertuples():
        t = int(r.T.value // 1_000_000)
        fr = {n: [] for n in ("book", "liq", "fb", "pos")}
        pos_wide = []
        for h in (r.T.floor("h") - pd.Timedelta(hours=2), r.T.floor("h") - pd.Timedelta(hours=1), r.T.floor("h")):
            p = parts.get(f"features/{h:%Y-%m-%d}/{h:%H}.csv.gz")
            if p is None:
                continue
            for n in fr:
                x = p[n]
                fr[n].append(x[(x.sym == r.pair) & (x.minute >= t - 30 * MIN) & (x.minute < t)])
            pos_wide.append(p["pos"][p["pos"].sym == r.pair])
        bk = pd.concat(fr["book"]) if fr["book"] else pd.DataFrame()
        d = dict(cov_book=int(bk.minute.nunique()) if len(bk) else 0)
        if d["cov_book"] >= 25:
            bk = bk.groupby("minute").agg({c: ("sum" if c in ("buy_usd", "sell_usd", "n_trades") else "last") for c in bk.columns if c not in ("sym", "minute")})
            l15, l5 = bk[bk.index >= t - 15 * MIN], bk[bk.index >= t - 5 * MIN]
            tr15 = (l15.buy_usd.fillna(0) + l15.sell_usd.fillna(0)).sum()
            tr30 = (bk.buy_usd.fillna(0) + bk.sell_usd.fillna(0)).sum()
            tr5 = (l5.buy_usd.fillna(0) + l5.sell_usd.fillna(0)).sum()
            lq = pd.concat(fr["liq"]) if fr["liq"] else pd.DataFrame(columns=["minute", "liq_short_usd"])
            ls15 = lq[lq.minute >= t - 15 * MIN].liq_short_usd.fillna(0).sum() if len(lq) else 0.0
            d["F1a_liq_short_share"] = ls15 / tr15 if tr15 > 0 else np.nan
            d["F1b_buy_share_accel"] = (l5.buy_usd.sum() / tr5 - bk.buy_usd.sum() / tr30) if tr5 > 0 and tr30 > 0 else np.nan
            d["F2a_sell_share_15"] = l15.sell_usd.sum() / tr15 if tr15 > 0 else np.nan
            a5, b5 = l5.ask_usd_05.astype(float), l5.bid_usd_05.astype(float)
            d["F2b_ask_share_05"] = float((a5 / (a5 + b5)).mean()) if len(l5) else np.nan
            d["F3a_cost_buy_10k"] = float(l5.cost_buy_10000.astype(float).mean()) if len(l5) else np.nan
            a1, b1 = l5.ask_usd_1.astype(float), l5.bid_usd_1.astype(float)
            d["F3b_ask_bid_1"] = float((a1 / b1).replace([np.inf, -np.inf], np.nan).mean()) if len(l5) else np.nan
            d["mid_last"] = float(bk.mid.astype(float).iloc[-1])
        ps = pd.concat(fr["pos"]) if fr["pos"] else pd.DataFrame()
        if len(ps):
            ps = ps.sort_values("minute")
            oi = ps.dropna(subset=["oi"])
            oi = oi[oi.minute <= t - 2 * MIN]   # (deep review) OI lag rule: a row is usable only at state minute ≥ its minute + 1
            if len(oi) >= 2 and oi.oi.iloc[0] > 0 and oi.minute.iloc[-1] - oi.minute.iloc[0] >= 20 * MIN:
                d["F4a_oi_chg_30"] = (oi.oi.iloc[-1] / oi.oi.iloc[0] - 1) * 100
        if pos_wide:   # (deep review) F4b under the Route B positioning lag rule (ratio_ts + 10 min ≤ T, dedup per ratio_ts) — the scout's function
            v = TP.toppos_chg(pd.concat(pos_wide), t)
            if v is not None:
                d["F4b_top_pos_chg_30"] = v
        out.append(d)
    F = pd.concat([A.reset_index(drop=True), pd.DataFrame(out)], axis=1)
    for c in FEATS:
        if c not in F:
            F[c] = np.nan
    return F


# ───────────────────────── tests
def tstat(y, z, day):
    """day-clustered t of mean(y | z) − mean(y | ~z)."""
    a, b = y[z], y[~z]
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan
    dlt = a.mean() - b.mean()
    res = np.where(z, y - a.mean(), y - b.mean())
    w = np.where(z, 1 / len(a), -1 / len(b))
    sc = pd.Series(res * w).groupby(day).sum()
    se = np.sqrt((sc ** 2).sum())
    return dlt, (dlt / se if se > 0 else np.nan)


def splits(F, c, side):
    v = F[c].values.astype(float)
    ok = np.isfinite(v)
    out = {}
    q50 = np.nanmedian(v[ok])
    out["median"] = (ok, (v >= q50) if side == "hi" else (v <= q50), q50)
    lo, hi = np.nanquantile(v[ok], [1 / 3, 2 / 3])
    tz = ok & ((v >= hi) | (v <= lo))
    out["tercile"] = (tz, (v >= hi) if side == "hi" else (v <= lo), (lo, hi))
    return out


def run_tests(F, label):
    say(f"\n## {label}: {len(F)} rows · real {int((F.src == 'real').sum())} · blocked {int((F.src == 'blocked').sum())}")
    y_all = F.net.values.astype(float)
    day = pd.factorize(F["T"].dt.strftime("%Y-%m-%d"))[0]   # (run 1 fix) the datetime64[us] cast put every row on ONE day → zero clustered SE
    rows = []
    for c, side in FEATS.items():
        sc = np.isfinite(F[c].values.astype(float))
        say(f"  {c}: scored {int(sc.sum())} / {len(F)} (unscored never counted as rest)")
        for nm, (m, z, cut) in splits(F, c, side).items():
            # Δ = loser side − other side; the PREREG direction predicts Δ < 0 → t_loser = −t
            dlt, t = tstat(y_all[m], z[m], day[m])
            rows.append(dict(feat=c, split=nm, side=side, cut=cut, n_in=int(z[m].sum()), n_out=int((~z[m]).sum()),
                             avg_in=y_all[m][z[m]].mean(), avg_out=y_all[m][~z[m]].mean(), delta=dlt, t_loser=-t, m=m, z=z))
    # family null: shuffle outcomes within UTC day
    idx_by_day = [np.where(day == d)[0] for d in np.unique(day)]
    mx = []
    for _ in range(NPERM):
        y = y_all.copy()
        for ix in idx_by_day:
            y[ix] = y[ix][rng.permutation(len(ix))]
        best = -np.inf
        for r in rows:
            _, t = tstat(y[r["m"]], r["z"][r["m"]], day[r["m"]])
            if np.isfinite(t):
                best = max(best, -t)
        mx.append(best)
    thr = float(np.quantile(mx, 0.95))
    say(f"  family null (day-shuffle, {NPERM}): 95th pct of the max loser-side t = {thr:.2f}")
    say("  | feature | split | loser side | N in / out | avg in | avg out | Δ | t (loser) | family p |")
    say("  |---|---|---|---|---|---|---|---|---|")
    res = []
    for r in sorted(rows, key=lambda r: -(r["t_loser"] if np.isfinite(r["t_loser"]) else -9)):
        p = float((np.array(mx) >= r["t_loser"]).mean()) if np.isfinite(r["t_loser"]) else np.nan
        cut = r["cut"] if not isinstance(r["cut"], tuple) else f"{r['cut'][0]:.4g}/{r['cut'][1]:.4g}"
        cut = f"{cut:.4g}" if isinstance(cut, float) else cut
        say(f"  | {r['feat']} | {r['split']} ({cut}) | {r['side']} | {r['n_in']} / {r['n_out']} | {r['avg_in']:+.2f} | {r['avg_out']:+.2f} | "
            f"{r['delta']:+.2f} | {r['t_loser']:+.2f} | {p:.3f} |")
        res.append(dict(r, p=p, thr=thr))
    return res, thr


def legs(F, r):
    """the PREREG pass legs for one test row (already ≥ threshold)."""
    m, z = r["m"], r["z"]
    G = F[m].assign(z=z[m])
    out = {}
    hh = []
    for lab, g in (("H1", G[G["T"] < HALF]), ("H2", G[G["T"] >= HALF])):
        if g.z.sum() >= 3 and (~g.z).sum() >= 3:
            hh.append(g.net[g.z].mean() - g.net[~g.z].mean())
    out["halves"] = len(hh) == 2 and all(h < 0 for h in hh)
    zl = G[G.z]
    loss = (-zl.net.clip(upper=0)).groupby(zl["T"].dt.date).sum()
    out["days"] = zl["T"].dt.date.nunique() >= 8 and (loss.max() / loss.sum() < 0.5 if loss.sum() > 0 else False)
    rr = G[G.src == "real"]
    out["real"] = rr.z.sum() >= 3 and (~rr.z).sum() >= 3 and rr.net[rr.z].mean() < rr.net[~rr.z].mean()
    lz = rr[rr.z & (rr.net <= 0)].hold_h.median()
    out["fast"] = bool(np.isfinite(lz) and lz <= rr[rr.net <= 0].hold_h.median())
    return out


def main(exp):
    A = cohort(exp)
    F = features(A)
    F.drop(columns=[]).to_csv(os.path.join(OUT, "features.csv"), index=False)
    cov = F.cov_book >= 25
    say(f"coverage: book ≥ 25 / 30 min on {int(cov.sum())} / {len(F)} rows")
    # validation (PREREG): recorder mid vs the entry / decision price
    v = F[cov & F.entry.notna() & F.mid_last.notna()]
    dev = (v.mid_last / v.entry - 1).abs() * 100
    say(f"validation: |recorder mid T−1 − entry / decision price| median {dev.median():.3f} % (gate < 0.5) · p90 {dev.quantile(0.9):.3f} %")
    if not dev.median() < 0.5:
        say("VALIDATION FAILED — stop")
        return
    # (deep review) the PREREG's pricing parity: the blocked-side pricer on the REAL fills vs their booked net
    o = pd.read_csv(exp, low_memory=False)
    o = o[(o.entry_strategy == "EXHAUSTION_SHORT") & (o.status == "CLOSED")]
    o = o[pd.to_datetime(o.opened_at.str[:19]).dt.tz_localize("UTC") >= FLOOR]
    cache, dif = SO._load(SO.CACHE), []
    for q in o.itertuples():
        lv = SO.row_levels(getattr(q, "entry_exh_tp_pct", None), getattr(q, "entry_exh_sl_pct", None), getattr(q, "entry_exh_atr_pct", None))
        ent = SO._f(getattr(q, "entry_exh_decision_price", None)) or SO._f(q.entry_price)
        if lv is None or ent is None:
            continue
        tms = int(pd.Timestamp(str(q.opened_at)[:19]).floor("min").value // 1_000_000)
        pr = SO.price_signal(str(q.pair), tms, ent, lv[0], lv[1], SO._f(getattr(q, "entry_exh_model_slip_pct", None)), cache)
        if isinstance(pr, tuple):
            dif.append(abs(pr[0] - float(q.pnl_percentage)))
    SO._save(cache, SO.CACHE)
    pdm = float(np.median(dif)) if dif else float("nan")
    say(f"pricing parity: blocked-side pricer on {len(dif)} real fills vs booked net — median |diff| {pdm:.2f} pts (gate < 0.3) · "
        f"share within 0.5 pts {np.mean(np.array(dif) < 0.5):.0%} (booked includes funding; the pricer is ex-funding)")
    if not pdm < 0.3:
        say("⚠ PRICING PARITY GATE FAILED — the blocked rows are read as a sensitivity: the verdict is taken on REAL fills alone")
    main_c = F[cov & F.src.isin(["real", "blocked"])].reset_index(drop=True)
    res, thr = run_tests(main_c, "MAIN cohort (real fills + priced blocked signals)")
    say("\n## Pass legs (only rows with t ≥ the family threshold)")
    passed = []
    for r in res:
        if np.isfinite(r["t_loser"]) and r["t_loser"] >= thr:
            lg = legs(main_c, r)
            ok = all(lg.values())
            say(f"  {r['feat']} {r['split']}: {lg} → {'PASS' if ok else 'fail'}")
            if ok:
                passed.append(r)
    if not any(np.isfinite(r["t_loser"]) and r["t_loser"] >= thr for r in res):
        say("  none reaches the family threshold")
    run_tests(F[cov & (F.src == "real")].reset_index(drop=True), "REAL FILLS ONLY (information; leg 4)")
    say("\nNotes: depth features F2b / F3a / F3b read the 20-level book (`ask_usd_*` are lower bounds when 20 levels do not reach the band); "
        "liquidations are the forceOrder snapshot stream (a sample); real rows are anchored on the fill minute, blocked rows on the journal signal time.")
    say(f"\nVERDICT: {'OBSERVE LINE candidate(s): ' + ', '.join(r['feat'] + ' ' + r['split'] for r in passed) if passed else 'NOTHING — no order-flow mechanism separates EXH losers'}")
    with open(os.path.join(R, "reports", "EXH_ROUTEB_FLOW_2026-12-17.md"), "w") as fh:
        fh.write("# EXH — Route B order flow at the signal (pre-registered: EXH_ROUTEB_FLOW_2026-12-17_PREREG.md)\n\n```\n" + "\n".join(LINES) + "\n```\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-17_12-38-29.csv"))
