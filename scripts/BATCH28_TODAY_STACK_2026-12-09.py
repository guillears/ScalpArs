#!/usr/bin/env python3
"""BATCH28 (11-18 → 12-09) on TODAY's stack — every filter, exit and size armed on 2026-12-09, applied to every B28 fill (research only).
Extends BATCH28_BEFORE_AFTER_2026-11-29.py to the full batch and to the rules shipped after it (HT NEAR_HIGH 0.7 DL 678, FB price-only stop
DL 685, ENCORE fade exit DL 689, price cap 0.95 DL 667, sizes DL 668 / 669 / 681).

Per sleeve (a fill already taken under today's exit keeps its BOOKED %, else it is re-priced on its own path):
  EXH   exit: fills < 11-21 21:09 (DL 609 TP 10 → 7) re-priced from reports/BATCH28_REVIEW_2026-11-27_data/exh_batch_repriced.csv (funding in).
        filters: no-spot / SSC_OIVOL (that file's flags; later fills already passed the live gate) · BEAR80 (entry_bear_pct > 80) and EARLY_SPIKE
        (entry_frenzy_hours < 0.5) on the FRENZY universe only (WIDE is never blocked) — services.exhaustion.regime_block semantics.
  DIST  filter: DIST_CRASH_FUNDING (BTC last closed daily close ≤ −20 % under its 30-day high ∧ the coin's entry funding ≥ 0.00005) with
        services.distribution.btc_dd30 on the local BTC 5m cache resampled to 1d. Exit unchanged since 11-18. DL 599's faster entry (11-20) cannot
        be re-run on older fills (as traded, flagged).
  FB    filter: FUNDING_ABOVE_BASE (services.flatbase.funding_above_read, cut 0.00005). exit: EVERY fill re-walked with today's exit = net TP (DL 653)
        + price-only +10 % stop (DL 685) — scout_fb_net_tp_653.walk_fill key NTP_PSL_net.
  HT    filters (today): FAILED_SPIKE (vs-VWAP stamp ≤ 0) · NEAR_HIGH (decision dip < 0.7) · BURST (rebuilt) · price cap (drift > 0.95).
        exit: fills < 11-21 21:09 (DL 608 TP 5 → 6) re-walked at +6 / −4 / 24 h on 1m (HT_MARGIN_STUDY machinery); later fills keep booked %.
        ADDED: sole-NEAR_HIGH refusals in the 0.7–1.4 % slice (today admitted) before the DL 678 deploy, priced by scout_ht_near_high_split_675
        (decision + 8 s, 0.10 % slip, HT's live exit) — an UPPER bound (funding / depth guard, slots not modelled); BURST-zone ones stay out.
  WILLY price cap (drift > 0.95); exit / filters unchanged during B28.
  ENCORE the fills opened before the DL 689 deploy re-priced with the buyers-fade exit (scout_encore_long_677.fade_vs_trail Δ added to the booked %).
Sizes: today's one size per sleeve, X = invest × 0.24375 × 5 of the account (EXH / DIST 0.5, HT / WILLY 0.75, FB 0.2, ENCORE 0.3).
Slots and the shared book are NOT re-simulated (blocked fills free slots; admitted ones take them).
Output: reports/BATCH28_REVIEW_2026-12-09_data/today_stack.csv (one row per fill / admitted refusal) + the tables printed.
Usage: venv/bin/python -I scripts/BATCH28_TODAY_STACK_2026-12-09.py"""
import importlib
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
from services import distribution as DI, flatbase as FL  # noqa: E402

OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
os.makedirs(OUT, exist_ok=True)
MIN, HR, DAY = 60_000, 3_600_000, 86_400_000
SIZE = dict(EXHAUSTION_SHORT=.5, DISTRIBUTION_SHORT=.5, FRENZY_WILLY_HT=.75, FRENZY_WILLY=.75, FLATBASE_SHORT=.2, ENCORE_LONG=.3)
TP7_CUT = pd.Timestamp("2026-11-21 21:09")      # DL 608 / 609 deploy (the 11-29 tool's cut)
ms = lambda s: int(pd.Timestamp(s).value // 10**6)

o = pd.read_csv(os.path.join(R, "reports", "BASELINE28_batch1117-1209_orders.csv"), low_memory=False)
o = o[o.status == "CLOSED"].copy()
o["ts"] = pd.to_datetime(o.opened_at.str[:19]); o["cl"] = pd.to_datetime(o.closed_at.str[:19])
num = lambda r, c: pd.to_numeric(r.get(c), errors="coerce")

# ---------- BTC 30-day drawdown (DIST) from the local 5m cache
k5 = pd.read_csv(os.path.join(R, "reports", "backtest_cache", "k5m_full", "BTCUSDT.csv"))
k5["t"] = pd.to_datetime(k5.open_time, unit="ms")
d1 = k5.set_index("t").resample("1D").agg(dict(o="first", h="max", l="min", c="last")).dropna()
D1 = [[int(t.value // 10**6), r.o, r.h, r.l, r.c] for t, r in d1.iterrows()]
dd30 = lambda t_ms: DI.btc_dd30(D1, t_ms)

# ---------- EXH re-priced file (11-27 tool) + HT helpers
K = pd.read_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "exh_batch_repriced.csv"))
K["key"] = K.pair + pd.to_datetime(K["T"], unit="ms").dt.strftime("%Y-%m-%dT%H:%M")
C = importlib.import_module("STATE_EXIT_2026-11-21_common"); AU = importlib.import_module("HT_BLOCKERS_AUDIT_2026-11-27")
import scout_fb_net_tp_653 as FB  # noqa: E402


def scan_move(r, dp):
    v = num(r, "entry_frenzy_vwap")
    return (dp / (v * (1 + float(r["entry_frenzy_vs_vwap_pct"]) / 100)) - 1) * 100 if v == v else np.nan


def drift_of(r):
    sp = num(r, "entry_slippage_pct"); E = float(r["entry_price"]); DP = E / (1 + sp / 100) if sp == sp else E
    return np.nanmax([num(r, "entry_book_drift_pct"), scan_move(r, DP) if r.get("entry_frenzy_vs_vwap_pct") == r.get("entry_frenzy_vs_vwap_pct") else np.nan]), DP


def ht_row(r):
    """today's HT filters + the +6 / −4 / 24 h walk from the booked entry (HT_MARGIN_STUDY_2026-11-29 machinery)."""
    te = ms(r["opened_at"][:19]) // MIN * MIN; p = r["pair"]; E = float(r["entry_price"])
    H = num(r, "entry_frenzy_willy_spike_high")
    b = AU.one(dict(pair=p, te=te, H=H)) or {}
    dr, DP = drift_of(r)
    d = num(r, "entry_frenzy_willy_dip_pct")
    d = d if d == d else ((H - DP) / H * 100 if H == H else b.get("dip"))
    net = float(r["pnl_percentage"]); xt = r["cl"]
    if r["ts"] < TP7_CUT:
        a = C.k1m(p, te - 6 * HR, te + DAY + MIN); g = C.grid(a, te - 6 * HR, te + DAY + MIN); i0 = int(np.searchsorted(g["t"], te)); end = min(i0 + 1440, len(g["t"]))
        ft, fr = C.funding(p); F = C.fund_cum(g["t"], g["o"], E, 1, ft, fr, te); tp, sl = AU.ht_px(E, 6.0, 4.0)
        w = C.walk(g, i0, end, E, 1, tp, sl, F, 0.10, C.TAKER, "price", 4.0)
        net = float(w["net"]); xt = pd.to_datetime(int(g["t"][w["j"]]), unit="ms")
    vs = float(r["entry_frenzy_vs_vwap_pct"])
    blk = ("FAILED_SPIKE" if vs <= 0 else "NEAR_HIGH" if (d == d and d < 0.7) else "BURST" if b.get("burst") == "zone" else
           "PRICE_CAP" if dr == dr and dr > 0.95 + 1e-9 else "")
    return net, xt, blk, d, dr


rows = []
for r in o.to_dict("records"):
    s, net, cl, blk, note = r["entry_strategy"], float(r["pnl_percentage"]), r["cl"], "", ""
    if s == "EXHAUSTION_SHORT":
        k = K[K.key == r["pair"] + r["opened_at"][:16]]
        if r["ts"] < TP7_CUT:
            assert len(k) == 1, (r["pair"], r["opened_at"], len(k))
            net = float(k.net.iloc[0]); cl = pd.to_datetime(int(k.xm.iloc[0]), unit="ms"); note = "re-priced TP 7"
        univ = str(r.get("entry_exh_universe") or "FRENZY").upper()
        if len(k) and (bool(k.blk_nospot.iloc[0]) or bool(k.blk_ssc.iloc[0])):
            blk = "NO_SPOT / SSC_OIVOL"
        elif univ == "FRENZY" and num(r, "entry_bear_pct") > 80:
            blk = "BEAR80"
        elif univ == "FRENZY" and round(float(num(r, "entry_frenzy_hours")), 2) < 0.5:
            blk = "EARLY_SPIKE"
    elif s == "DISTRIBUTION_SHORT":
        dd = dd30(ms(r["opened_at"][:19]))
        fr = num(r, "entry_funding_rate")
        if dd is not None and dd <= -20 and fr == fr and fr >= 0.00005 - 1e-12:
            blk = "CRASH_FUNDING"
        if r["ts"] < pd.Timestamp("2026-11-20 18:00"):
            note = "pre-DL 599 entry timing (as traded)"
    elif s == "FLATBASE_SHORT":
        if FL.funding_above_read(num(r, "entry_funding_rate"), 0.00005):
            blk = "FUNDING_ABOVE_BASE"
        w = FB.walk_fill(r["pair"], ms(r["opened_at"][:19]), float(r["entry_price"]))
        if isinstance(w, dict):
            net = float(w["NTP_PSL_net"]); cl = pd.to_datetime(ms(r["opened_at"][:19]) + float(w["NTP_PSL_hold"]) * 60_000, unit="ms") if "NTP_PSL_hold" in w else cl
            note = f"re-walked net TP + price stop ({w.get('NTP_PSL_why', '')})"
        else:
            note = f"walk unavailable ({w}) — as traded"
    elif s == "FRENZY_WILLY_HT":
        net, cl, blk, dip, dr = ht_row(r)
        note = f"dip {dip:.2f} drift {dr:.2f}" + (" · re-walked TP 6" if r["ts"] < TP7_CUT else "")
    elif s == "FRENZY_WILLY":
        dr, _ = drift_of(r)
        if dr == dr and dr > 0.95 + 1e-9:
            blk = "PRICE_CAP"
    elif s == "ENCORE_LONG":
        if r["ts"] < pd.Timestamp("2026-12-03 22:00") and float(r.get("peak_pnl") or 0) >= 25:
            import scout_encore_long_677 as EN
            f = pd.DataFrame([dict(pair=r["pair"], o=r["ts"], closed_at=r["cl"], pnl_percentage=net)])
            dlt = EN.fade_vs_trail(f, int(pd.Timestamp.now(tz="UTC").value // 10**6))
            if dlt and dlt[0] is not None:
                net = float(r["pnl_percentage"]) + float(dlt[0]); note = f"buyers-fade re-price Δ {dlt[0]:+.1f}"
    rows.append(dict(s=s, pair=r["pair"], op=r["ts"], cl0=r["cl"], booked=float(r["pnl_percentage"]), usd=float(r["pnl"]), net=net, cl=cl, blk=blk,
                     note=note, src="fill"))

# ---------- HT refusals the 0.7 cut admits (before the DL 678 deploy)
NH = importlib.import_module("scout_ht_near_high_split_675")
SB, LS = NH.SB, NH.LS
b = NH.cohort(SB.load_blocked(None, NH.SINCE))
now = int(pd.Timestamp.now(tz="UTC").value // 10**6)
b = SB.price_all(b, now, fetch=True, store_path=SB.STORE)
bud = LS.Budget()
b["burst"] = [NH.burst_of(p, t, bud, now, True, None) for p, t in zip(b.pair, b.t_ms)]
b["grp2"] = [("BURST" if x == "zone" else (g if g is not None and g == g else "NONE")) for x, g in zip(b.burst, b.grp)]
b = pd.concat([SB.shadow_episodes(g) for _, g in b.groupby("grp2", sort=False)], ignore_index=True)
cut678 = NH._GK.dl_deploy_ms(678, lag_min=10, label="DL 678")
adm = b[(b.grp2 == "SLICE") & (b.status == "PRICED") & (b.t_ms < cut678)]
for q in adm.itertuples():
    t0 = pd.to_datetime(int(q.t_ms), unit="ms")
    rows.append(dict(s="FRENZY_WILLY_HT", pair=q.pair, op=t0, cl0=pd.NaT, booked=np.nan, usd=np.nan, net=float(q.pct), cl=t0 + pd.Timedelta(hours=float(getattr(q, "hold_h", 0) or 0)),
                     blk="", note="ADMITTED by the 0.7 cut (refused NEAR_HIGH, priced; upper bound)", src="admitted"))
print("admitted slice refusals:", len(adm), "· slice total", int((b.grp2 == "SLICE").sum()), "· pending", int((b[b.grp2 == "SLICE"].status == "PENDING").sum()))

P = pd.DataFrame(rows)
P["X"] = P.s.map(SIZE) * 0.24375 * 5
P.to_csv(os.path.join(OUT, "today_stack.csv"), index=False)
print(P.groupby(["s", "src"]).size().to_string())
print("blocked:", P[P.blk != ""].groupby(["s", "blk"]).net.agg(["size", "mean"]).round(2).to_string())
