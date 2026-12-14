#!/usr/bin/env python3
"""EXH_BEAR80 re-check on TODAY's stack (operator 12-14: "this statement is incorrect … are you considering the trades it blocked in current
traded ones? NO, so redo properly"). Research only, no bot change.

The DL 650 shadow gate prices EVERY BEAR80-blocked journal row ex-funding and compares it with the kept fills. That over-credits the
blocked side three ways, all fixed here:
  ① later filters — the engine judges BEAR80 BEFORE EXH_CROWDED_SHORTS (DL 694, 12-09) and EXH_E2 (DL 747, 12-12): a blocked row never met
    them. Today's stack re-applies both: CROWDED = BTC's last SETTLED funding < 0 at the signal (fapi fundingRate); E2 = the engine's own
    services.exhaustion.e2_features / e2_block on futures 5m klines (journal stamps when present).
  ② tradability — one EXHAUSTION position per coin: a blocked signal is tradable only if no real EXH / DIST / NOSPOT fill on that coin and
    no earlier tradable blocked signal on it is still open at the signal (shadow exit time from the same 1m walk).
  ③ cost parity — the blocked shadow gets the coin's real funding over its own hold (short: + rate × 100 per settlement), as the kept fills
    book it. Exit = the journaled TP / SL (today's exit), 1m, maker TP through, gap-aware taker stop + modelled slip, 24 h (XO.price_short).
  ④ (operator 12-14 catch) the zone also holds the REAL fills the batch traded in it BEFORE the block was armed (entry_bear_pct > 80, FRENZY
    universe, opened before the DL 650 deploy) — priced on today's exit by the DL 732 walker (reports/TP45_B30_2026-12-14_fills.csv
    `today`), CROWDED / E2 re-applied. Zone = pre-arm fills + post-arm refusals; before → after = today's kept EXH ± the zone.
Compared with: the kept EXH fills on today's stack in the same window (reports/B30_TODAY_STACK_2026-12-14_data/today_stack.csv, booked incl.
funding). Usage: venv/bin/python -I scripts/EXH_BEAR80_RECHECK_2026-12-14.py"""
import json
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
import scout_exh_regime_650 as RG  # noqa: E402
import scout_exh_ssc_oivol as SO  # noqa: E402
from services import exhaustion as EX  # noqa: E402
XO = SO.XO
OUT = os.path.join(R, "reports", "EXH_BEAR80_RECHECK_2026-12-14_data")
os.makedirs(OUT, exist_ok=True)
H = 3_600_000


def get(url):
    r = urllib.request.urlopen(url, timeout=20)
    if int(r.headers.get("X-MBX-USED-WEIGHT-1M", "0")) > 900:
        time.sleep(30)
    return json.loads(r.read())


def funding(sym, a, b):
    return [(int(x["fundingTime"]), float(x["fundingRate"])) for x in
            get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={sym}&startTime={a}&endTime={b}&limit=1000")]


def walk_exit(entry, bars, tp, sl):
    """minute index of the exit on the same rules as XO.price_short (stop first on a bar touching both) → (i, why)."""
    tpp, slp = entry * (1 - tp / 100), entry * (1 + sl / 100)
    for i, (o, h, l, c) in enumerate(bars):
        if h >= slp:
            return i, "SL"
        if l < tpp:
            return i, "TP"
    return len(bars) - 1, "TIME"


def main():
    j, f = SO.load()
    floor = RG.GK.dl_deploy_ms(650, label="EXH_BEAR80") if hasattr(RG, "GK") else None
    if floor is None:
        import scout_gatekit as GK
        floor = GK.dl_deploy_ms(650, label="EXH_BEAR80")
    rows = RG.cohort(j, floor, "EXH_BEAR80")
    print(f"BEAR80 blocked journal rows since the DL 650 deploy (FRENZY universe): {len(rows)}")
    t0 = int(pd.Timestamp("2026-11-17").value // 10**6)   # (fix) from before the batch: the pre-arm fills (≥ 11-18) need it too
    btcf = funding("BTCUSDT", t0, int(time.time() * 1000))
    th = SimpleTH()
    import scout_long_stop4 as LS
    bud, now = LS.Budget(), int(time.time() * 1000)
    out = []
    for r in rows:
        p, T = r["pair"], r["_t"]
        rec = dict(pair=p, t=pd.Timestamp(T, unit="ms"), bear=r.get("exh_bear_pct"), tp=r.get("exh_tp_pct"), sl=r.get("exh_sl_pct"))
        # ① CROWDED: last settled BTC funding at T
        st = [x for x in btcf if x[0] <= T]
        rec["btc_fund"] = st[-1][1] if st else np.nan
        rec["crowded"] = bool(st) and st[-1][1] < 0
        # ① E2
        ru, ag = SO._f(r.get("exh_runup3h_pct")), SO._f(r.get("exh_high_age_h"))
        if ru is None or ag is None:
            Tb = T // 300_000 * 300_000
            bars5 = LS.fapi_klines(p, "5m", Tb - 24 * H - 300_000, 300, bud, os.path.join(OUT, "k5m"), now, fetch=True) or []
            ru, ag = EX.e2_features([b for b in bars5 if b[0] + 300_000 <= Tb], Tb)
        rec["runup3h"], rec["high_age_h"] = ru, ag
        rec["e2"] = bool(EX.e2_block(ru, ag, "FRENZY", th)[0])
        # ③ price + exit time + funding
        entry, tp, sl, slip = SO._f(r.get("exh_decision_price")), SO._f(r.get("exh_tp_pct")), SO._f(r.get("exh_sl_pct")), SO._f(r.get("exh_model_slip_pct")) or 0.0
        t1 = T // 60_000 * 60_000
        bars = XO.path_bars(XO.fetch_1m(p, t1, SO.HOLD_MIN), t1)
        if not bars or entry is None or tp is None or sl is None:
            rec["net_xf"] = np.nan; out.append(rec); continue
        net, why = XO.price_short(entry, bars, tp, sl, SO.HOLD_MIN, slip)
        net -= max(0.0, slip)
        i, w2 = walk_exit(entry, bars, tp, sl)
        tx = t1 + (i + 1) * 60_000
        fr = funding(p, T, tx)
        fsum = sum(x[1] for x in fr if T < x[0] <= tx) * 100
        rec.update(net_xf=net, why=why, why2=w2, exit=pd.Timestamp(tx, unit="ms"), fund_pct=fsum, net=net + fsum)
        out.append(rec)
    B = pd.DataFrame(out).sort_values("t").reset_index(drop=True)
    # ② tradability: one position per coin — real EXH / DIST / NOSPOT fills, then earlier tradable blocked signals
    o = pd.read_csv(os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-14_11-43-16.csv"), low_memory=False)
    o = o[o.entry_strategy.isin(["EXHAUSTION_SHORT", "DISTRIBUTION_SHORT", "NOSPOT_SHORT"])]
    o["a"] = pd.to_datetime(o.opened_at.str[:19]); o["b"] = pd.to_datetime(o.closed_at.str[:19])
    held, open_shadow = [], {}
    for k, r in B.iterrows():
        real = o[(o.pair == r.pair) & (o.a <= r.t) & (o.b > r.t)]
        sh = open_shadow.get(r.pair)
        h = "real fill open" if len(real) else ("earlier blocked signal open" if (sh is not None and sh > r.t) else "")
        held.append(h)
        if not h and pd.notna(r.get("exit")) and not (r.crowded or r.e2):
            open_shadow[r.pair] = r.exit
    B["held"] = held
    B["today"] = np.where(B.held != "", "PAIR HELD", np.where(B.crowded, "CROWDED_SHORTS", np.where(B.e2, "E2", "BEAR80 only")))
    B.to_csv(os.path.join(OUT, "bear80_blocked.csv"), index=False)

    def s(x):
        x = pd.Series(x, dtype=float).dropna()
        return f"{len(x)} · {(x > 0).mean():.0%} · {x.mean():+.2f}" if len(x) else "0"
    print("\nEvery blocked row by what today's stack does with it:")
    for k, g in B.groupby("today"):
        print(f"  {k:16} {s(g.net)}  (ex-funding {s(g.net_xf)})")
    so = B[(B.today == "BEAR80 only") & B.net.notna()]   # (fix) a refusal whose 24 h path is not complete is left out
    print(f"\nScout's read (all rows, ex-funding): {s(B.net_xf)}")
    print(f"Re-checked (BEAR80 is the ONLY blocker, tradable, with funding): {s(so.net)} · days {so.t.dt.normalize().nunique()} · funding paid avg {so.fund_pct.mean():+.2f}")
    # kept EXH on today's stack, same window
    P = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"), parse_dates=["o", "cl"])
    k = P[(P.s == "EXHAUSTION_SHORT") & (P.blk.fillna("") == "") & P.net.notna()]
    a, b = B.t.min(), B.t.max() + pd.Timedelta(hours=24)
    kw = k[(k.o >= a) & (k.o <= b)]
    print(f"Kept EXH on today's stack, same window {a:%m-%d} → {b:%m-%d}: {s(kw.net)} · whole batch {s(k.net)}")
    # ④ pre-arm REAL fills in the zone
    X1 = 0.5 * 0.24375 * 5
    oo = pd.read_csv(os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-14_11-43-16.csv"), low_memory=False)
    oo = oo[(oo.entry_strategy == "EXHAUSTION_SHORT") & (oo.status == "CLOSED")]
    oo = oo[(pd.to_numeric(oo.entry_bear_pct, errors="coerce") > 80) & (oo.entry_exh_universe.fillna("FRENZY").str.upper() != "WIDE")]
    oo = oo[pd.to_datetime(oo.opened_at.str[:19]) < pd.Timestamp(floor, unit="ms")]
    TP = pd.read_csv(os.path.join(R, "reports", "TP45_B30_2026-12-14_fills.csv"))
    tpk = dict(zip(zip(TP.pair, TP.opened_at.str[:19]), zip(TP.today, TP.c)))
    pre = []
    for r in oo.itertuples():
        t = int(pd.Timestamp(r.opened_at[:19]).value // 10**6); Tb = t // 300_000 * 300_000
        st = [x for x in btcf if x[0] <= t]
        crowd = bool(st) and st[-1][1] < 0
        b5 = LS.fapi_klines(r.pair, "5m", Tb - 24 * H - 300_000, 300, bud, os.path.join(OUT, "k5m"), now, fetch=True) or []
        ru, ag = EX.e2_features([b for b in b5 if b[0] + 300_000 <= Tb], Tb)
        e2 = bool(EX.e2_block(ru, ag, "FRENZY", th)[0])
        net, cl = tpk.get((r.pair, r.opened_at[:19]), (np.nan, None))
        pre.append(dict(pair=r.pair, t=r.opened_at[:16], bear=r.entry_bear_pct, crowded=crowd, e2=e2, net=net, cl=cl,
                        today="CROWDED_SHORTS" if crowd else ("E2" if e2 else "BEAR80 only")))
    PR = pd.DataFrame(pre); PR.to_csv(os.path.join(OUT, "prearm_real_fills.csv"), index=False)
    print("\nPre-arm REAL fills in the zone:", PR[["pair", "t", "bear", "today", "net"]].round(2).to_string(index=False), sep="\n")
    pz = PR[PR.today == "BEAR80 only"]
    print(f"Zone: pre-arm real {s(pz.net)} + post-arm refusals {s(so.net)} = {s(pd.concat([pz.net, so.net]))}")

    def book(nets, cls):
        days = pd.date_range("2026-11-18", "2026-12-14")
        r = pd.Series(np.asarray(nets, float) * X1 / 100).groupby(pd.to_datetime(pd.Series(list(cls))).dt.normalize().values).sum()
        r = r.reindex(days).fillna(0.0); e = np.r_[1.0, (1 + r).cumprod().values]
        n = np.asarray(nets, float)
        return (f"{len(n)} · {(n > 0).mean():.0%} · {n.mean():+.2f} · total {n.sum():+.1f} · DCR {(e[-1] ** (1 / len(days)) - 1) * 100:+.3f} · "
                f"max DD {(e / np.maximum.accumulate(e) - 1).min() * 100:.1f} · worst day {r.min() * 100:.1f}")
    kc = P[(P.s == "EXHAUSTION_SHORT") & (P.blk.fillna("") == "") & P.net.notna()]
    print("BEFORE (BEAR80 on): " + book(kc.net, pd.to_datetime(kc.cl)))
    print("AFTER  (BEAR80 off): " + book(list(kc.net) + list(so.net) + list(pz.net),
                                          list(pd.to_datetime(kc.cl)) + list(so.exit) + list(pd.to_datetime(pz.cl))))
    print("\nBlocked, BEAR80 only (detail for audit):")
    print(so[["pair", "t", "bear", "btc_fund", "runup3h", "high_age_h", "why", "net_xf", "fund_pct", "net"]].round(3).to_string(index=False))


class SimpleTH:
    """the live config as attributes (EX.e2_block reads exhaustion_e2_* + the switch)."""
    def __init__(self):
        d = json.load(open(os.path.join(R, "trading_config.json")))
        d = d.get("thresholds", d)
        self.__dict__.update(d)


if __name__ == "__main__":
    main()
