#!/usr/bin/env python3
"""DIST order-flow EXIT study (research only — never changes bot code / config / tests).

Pre-registration: reports/DIST_ORDERFLOW_EXIT_2026-12-12_PREREG.md (theory, triggers, threshold RULES, split, pass bar, blind spots).

QUESTION  DISTRIBUTION_SHORT gives back trades that reached ≥ +4 % (a squeeze) while price-based exits (TP 3–8, trails, BE locks) trade the
          runners against the give-backs and lose (DL 603 / 645 / 728 / 732). Does an exit on ORDER FLOW turning against the short — a
          short-liquidation burst (T1), the ask side thinning vs entry (T2), aggressive taker buying (T3) — save give-backs without cutting
          runners?
SAMPLE    every DIST signal kept on today's stack: the DIST backtest's own L1 rows 11-18 → 12-11 (B29_DIST_PARITY new_rows.csv, kept) ∪ the
          real kept fills (TP45_RECHECK fills, stamps from the newest orders export); same pair within 15 min = one signal, the real fill wins.
          DESIGN = entry ≤ 2026-12-12 23:59 UTC; HOLDOUT = later (real fills from the orders exports [+ --extra-rows backtest-chain rows]).
PATH      futures 1m klines (scout_dist_tp_shadow.fetch_bars → public fapi, budgeted cache; never spot). Exit B = scout_dist_tp_shadow.walk_x
          unchanged. Trigger exit = market close at the open of the bar starting at trigger minute m + 2 min (house latency), taker 0.05 +
          max(model slip, 0.10), if Exit B has not exited on an earlier bar.
ROUTE B   the recorder's per-minute summaries (route_b_signals/sources.compact_hour hour cache; S3 read-only): liq_short_usd (all-market
          stream → a loaded hour with no row = $0), ask_usd_05, buy_usd / sell_usd, cost_buy_10000 (bps).
MODES     --thresholds   outcome-blind: the trigger variables over every DESIGN signal's [e0 + 1 min, e0 + 24 h) minutes → frozen
                         _data/thresholds.json (refuses to overwrite). Reads NO price path.
          --design       Exit B vs T1–T3 × {A2 armed at +2 %, A0} on DESIGN; timing null; writes the report + tables;
                         --freeze also writes reports/DIST_ORDERFLOW_EXIT_2026-12-12_SURVIVORS.json (refuses to overwrite).
          --holdout      refuses before ≥ 30 covered HOLDOUT signals or 2027-01-15 00:00 UTC; then reads the frozen survivors once.
Usage:    venv/bin/python -I scripts/DIST_ORDERFLOW_EXIT_2026-12-12.py --thresholds | --design [--freeze] | --holdout [--extra-rows CSV]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(HERE, "route_b_signals"))
import scout_dist_tp_shadow as DT              # noqa: E402  (Exit B walk + futures 1m fetch + costs, unchanged)
import scout_long_stop4 as LS                  # noqa: E402  (fapi budget)
from services.distribution import row_levels   # noqa: E402
from services.exhaustion import entry_leg_slip  # noqa: E402
import sources as S                            # noqa: E402  (Route B hour cache, S3 read-only)

TAG = "DIST_ORDERFLOW_EXIT_2026-12-12"
OUT = os.path.join(R, "reports", TAG + "_data")
os.makedirs(OUT, exist_ok=True)
PREREG = os.path.join(R, "reports", TAG + "_PREREG.md")
REPORT = os.path.join(R, "reports", TAG + ".md")
SURV = os.path.join(R, "reports", TAG + "_SURVIVORS.json")
THR = os.path.join(OUT, "thresholds.json")
NEW_ROWS = os.path.join(R, "reports", "B29_DIST_PARITY_2026-12-11_data", "new_rows.csv")
FILLS = os.path.join(R, "reports", "TP45_RECHECK_2026-12-12_fills.csv")
MIN, HOUR = 60_000, 3_600_000
DESIGN_END = pd.Timestamp("2026-12-13 00:00", tz="UTC")
HOLDOUT_N, HOLDOUT_DATE = 30, pd.Timestamp("2027-01-15 00:00", tz="UTC")
ARM_PCT = 2.0
LAG_MIN = 2
NDRAW, SEED = 4000, 12
PASS = dict(min_fired=5, p_fw=0.10)
TRIGS = ("T1", "T2", "T3")
ARMS = ("A2", "A0")
EXIT_SLIP_MIN = DT.EXIT_SLIP_MIN
FEE_IN, FEE_TK = DT.FEE_IN, DT.FEE_TK
TH_NS = DT._TH_NS
NOW = int(time.time() * 1000)


def ms(ts):
    return int((pd.Timestamp(ts).tz_localize("UTC") if pd.Timestamp(ts).tzinfo is None else pd.Timestamp(ts)).value // 1_000_000)


# ───────────────────────────────────────────────────────── cohort
def newest_orders():
    fs = glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_*.csv"))
    return max(fs, key=lambda f: S.export_stamp(os.path.basename(f)) or pd.Timestamp(0, tz="UTC"))


def _real_rows(O, keep_keys=None, since=None):
    O = O[(O.entry_strategy == "DISTRIBUTION_SHORT") & (O.status == "CLOSED")].copy()
    O["te"] = [ms(pd.Timestamp(x)) for x in O.opened_at.astype(str).str[:19]]
    if keep_keys is not None:
        O = O[[(str(a)[:19], p) in keep_keys for a, p in zip(O.opened_at, O.pair)]]
    if since is not None:
        O = O[O.te >= since]
        O = O[~O.close_reason.astype(str).str.upper().str.contains("MANUAL|OPERATOR|USER")]
    rows = []
    for r in O.itertuples():
        tp, sl = row_levels(r, TH_NS)
        slip = DT._f(getattr(r, "entry_dist_model_slip_pct", None)) or 0.0
        es = entry_leg_slip(slip, getattr(r, "entry_depth_mode", None), DT._f(getattr(r, "entry_depth_walk_pct", None)))
        rows.append(dict(src="real", pair=r.pair, te=int(r.te), E=float(r.entry_price), tp=tp, sl=sl, slip=slip,
                         es=0.0 if es is None else es, booked=float(r.pnl_percentage), close_reason=r.close_reason, bt_net=np.nan))
    return rows


def cohort(split, extra_rows=None):
    O = pd.read_csv(newest_orders(), low_memory=False)
    if split == "design":
        f = pd.read_csv(FILLS)
        f = f[(f.sleeve == "DIST") & f.kept.astype(bool)]
        keys = {(str(a)[:19], p) for a, p in zip(f.opened_at, f.pair)}
        real = _real_rows(O, keep_keys=keys)
        assert len(real) == len(f), f"real kept fills {len(real)} vs TP45 {len(f)}"
        b = pd.read_csv(NEW_ROWS)
        b = b[b.kept.astype(bool)]
    else:
        real = _real_rows(O, since=ms(DESIGN_END))
        b = pd.read_csv(extra_rows) if extra_rows else pd.DataFrame(columns=["pair", "entry_ms", "atr15_pct", "kept", "net"])
        b = b[b.kept.astype(bool)] if len(b) else b
        b = b[b.entry_ms.astype("int64") >= ms(DESIGN_END)] if len(b) else b
    out = list(real)
    nmatch = 0
    for r in b.itertuples():
        t = int(r.entry_ms)
        if any(x["pair"] == r.pair and abs(x["te"] - t) < 15 * MIN for x in real):
            nmatch += 1
            continue
        a = float(r.atr15_pct)
        out.append(dict(src="backtest", pair=r.pair, te=t + 15_000, E=np.nan, tp=min(20 * a, 10.0), sl=min(1.5 * a, 6.0), slip=0.10,
                        es=0.10, booked=np.nan, close_reason="", bt_net=float(r.net)))
    if not out:
        return pd.DataFrame(columns=["src", "pair", "te", "E", "tp", "sl", "slip", "es", "booked", "close_reason", "bt_net", "e0", "uid"]), \
            dict(real=0, backtest_kept=len(b), matched_to_real=0, signals=0, orders_export=os.path.basename(newest_orders()))
    C = pd.DataFrame(out).sort_values("te").reset_index(drop=True)
    C["e0"] = C.te // MIN * MIN
    if split == "design":
        C = C[C.te < ms(DESIGN_END)].reset_index(drop=True)
    C["uid"] = C.pair + "|" + pd.to_datetime(C.te, unit="ms").dt.strftime("%m-%d %H:%M")
    info = dict(real=len(real), backtest_kept=len(b), matched_to_real=nmatch, signals=len(C), orders_export=os.path.basename(newest_orders()))
    return C, info


# ───────────────────────────────────────────────────────── Route B
def hour_key(h):
    ts = pd.Timestamp(h, unit="ms", tz="UTC")
    return f"features/{ts:%Y-%m-%d}/{ts:%H}.csv.gz"


def load_route_b(C):
    syms = set(C.pair)
    cur_hour = NOW - NOW % HOUR
    hours = set()
    for e0 in C.e0:
        h = (e0 - 65 * MIN) - (e0 - 65 * MIN) % HOUR
        while h <= e0 + 24 * HOUR + 5 * MIN:
            if h < cur_hour:
                hours.add(h)
            h += HOUR
    listed = set(S.feature_keys())
    books, liqs, loaded = [], [], set()
    for h in sorted(hours):
        k = hour_key(h)
        if k not in listed:
            continue
        p = S.compact_hour(k)
        S._HOUR_MEMO.clear()
        if p is None:
            continue
        loaded.add(h)
        bk = p["book"]
        books.append(bk[bk.sym.isin(syms)][["sym", "minute", "n_book", "ask_usd_05", "buy_usd", "sell_usd", "cost_buy_10000"]])
        lq = p["liq"]
        liqs.append(lq[lq.sym.isin(syms)][["sym", "minute", "liq_short_usd"]])
    book = pd.concat(books, ignore_index=True)
    book = book.sort_values(["sym", "minute", "n_book"])
    g = book.groupby(["sym", "minute"], sort=False)
    book = pd.concat([g[["ask_usd_05", "cost_buy_10000"]].last(), g[["buy_usd", "sell_usd"]].sum(min_count=1)], axis=1).reset_index()
    liq = pd.concat(liqs, ignore_index=True).groupby(["sym", "minute"])["liq_short_usd"].sum().reset_index()
    for x in (book, liq):
        x["minute"] = x.minute.astype("int64")
    return book, liq, loaded, len(hours)


def signal_minutes(r, book, liq, loaded):
    """per-minute trigger variables for one signal on the grid [e0 − 60 min, e0 + 24 h + 3 min). PURE on its inputs."""
    e0 = int(r.e0)
    grid = np.arange(e0 - 60 * MIN, e0 + 24 * HOUR + 3 * MIN, MIN, dtype="int64")
    F = pd.DataFrame(index=grid)
    b = book[book.sym == r.pair].set_index("minute")
    b = b[(b.index >= grid[0]) & (b.index <= grid[-1])]
    F = F.join(b[["ask_usd_05", "buy_usd", "sell_usd", "cost_buy_10000"]])
    F["has_book"] = F.ask_usd_05.notna()
    hr_ok = np.array([(m - m % HOUR) in loaded for m in grid])
    q = liq[liq.sym == r.pair].set_index("minute").liq_short_usd
    F["liq"] = q.reindex(grid).fillna(0.0).values
    F.loc[~hr_ok, "liq"] = np.nan
    F["hour_ok"] = hr_ok
    F["liq3"] = F.liq.rolling(3, min_periods=3).sum()
    pre = F[(F.index >= e0 - 5 * MIN) & (F.index < e0)]
    ref_ask = pre.ask_usd_05.median() if pre.ask_usd_05.notna().sum() >= 3 else np.nan
    F["ask_ratio"] = F.ask_usd_05.rolling(3, min_periods=2).mean() / ref_ask if ref_ask and ref_ask > 0 else np.nan
    fl = F.buy_usd + F.sell_usd
    s_b = F.buy_usd.rolling(5, min_periods=4).sum()
    s_f = fl.rolling(5, min_periods=4).sum()
    pre60 = F[(F.index >= e0 - 60 * MIN) & (F.index < e0)]
    ref_f5 = (pre60.buy_usd + pre60.sell_usd).sum() / 12 if pre60.has_book.sum() >= 30 else np.nan
    F["buy5"] = np.where(s_f > 0, s_b / s_f, np.nan)
    F["flow_ok"] = (s_f >= ref_f5) if ref_f5 == ref_f5 else False
    F.attrs.update(ref_ask=ref_ask, ref_f5=ref_f5)
    return F


def trig_series(F, th):
    """boolean (fires) and scored masks per trigger at each minute."""
    sc = {"T1": F.liq3.notna(), "T2": F.ask_ratio.notna(), "T3": F.buy5.notna() & F.flow_ok.astype(bool)}
    fi = {"T1": sc["T1"] & (F.liq3 >= th["L"]), "T2": sc["T2"] & (F.ask_ratio <= th["ratio_q01"]),
          "T3": sc["T3"] & (F.buy5 >= th["Y"])}
    return fi, sc


# ───────────────────────────────────────────────────────── thresholds (outcome-blind)
def do_thresholds():
    if os.path.exists(THR):
        raise SystemExit(f"{THR} exists — thresholds are frozen; refusing to overwrite")
    C, info = cohort("design")
    book, liq, loaded, nh = load_route_b(C)
    pools = dict(liq3=[], ratio=[], buy5=[])
    per = []
    Fs = {}
    for r in C.itertuples():
        F = signal_minutes(r, book, liq, loaded)
        w = F[(F.index >= r.e0 + MIN) & (F.index < r.e0 + 24 * HOUR)]
        pools["liq3"].append(w.liq3.dropna().values)
        pools["ratio"].append(w.ask_ratio.dropna().values)
        pools["buy5"].append(w.buy5[w.flow_ok.astype(bool)].dropna().values)
        Fs[r.uid] = w
        per.append(dict(uid=r.uid, src=r.src, book_minutes=int(w.has_book.sum()), hours_ok=int(w.hour_ok.sum()),
                        ref_ask=F.attrs["ref_ask"], ref_f5=F.attrs["ref_f5"]))
    l3 = np.concatenate(pools["liq3"])
    nz = l3[l3 > 0]
    th = dict(L=float(np.percentile(nz, 95)), ratio_q01=float(np.percentile(np.concatenate(pools["ratio"]), 1)),
              Y=float(np.percentile(np.concatenate(pools["buy5"]), 99)))
    th["X"] = 1 - th["ratio_q01"]
    fire = {t: 0 for t in TRIGS}
    scored = {t: 0 for t in TRIGS}
    for uid, w in Fs.items():
        fi, sc = trig_series(w, th)
        for t in TRIGS:
            if sc[t].any():
                scored[t] += 1
                fire[t] += int(fi[t].any())
    meta = dict(frozen_utc=pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M:%S"), cohort=info, hours_needed=nh, hours_loaded=len(loaded),
                minutes=dict(liq3=int(len(l3)), liq3_nonzero=int(len(nz)), ratio=int(sum(len(x) for x in pools["ratio"])),
                             buy5_flow_ok=int(sum(len(x) for x in pools["buy5"]))),
                signals_scored=scored, signals_firing_24h=fire, thresholds=th)
    with open(THR, "w") as f:
        json.dump(meta, f, indent=1)
    pd.DataFrame(per).to_csv(os.path.join(OUT, "threshold_coverage.csv"), index=False)
    print(json.dumps(meta, indent=1))
    txt = (f"\nFrozen {meta['frozen_utc']} UTC by `--thresholds` (Route B values only; no price path read). DESIGN signals {info['signals']} "
           f"(real {info['real']}, backtest kept {info['backtest_kept']} of which {info['matched_to_real']} = a real fill). Route B hours "
           f"{len(loaded)} / {nh} loaded.\n\n| trigger | rule | frozen value | pool (minutes) | DESIGN signals scored · firing at least once in 24 h |\n"
           f"|---|---|---|---|---|\n"
           f"| T1 | 3-min short-liq $ ≥ L* (q95 of non-zero sums) | **L\\* = ${th['L']:,.0f}** | {len(nz):,} non-zero of {len(l3):,} | "
           f"{scored['T1']} · {fire['T1']} |\n"
           f"| T2 | ask $ ±0.5 % (3-min mean) ÷ pre-entry median ≤ q01 | **ratio ≤ {th['ratio_q01']:.3f} (X\\* = {th['X'] * 100:.1f} % thinner)** | "
           f"{meta['minutes']['ratio']:,} | {scored['T2']} · {fire['T2']} |\n"
           f"| T3 | 5-min taker-buy share ≥ Y* (q99, volume floor) | **Y\\* = {th['Y']:.3f}** | {meta['minutes']['buy5_flow_ok']:,} | "
           f"{scored['T3']} · {fire['T3']} |\n")
    with open(PREREG) as f:
        pr = f.read()
    pr = pr.replace("(pending — written by the script run, then frozen)", txt.strip())
    with open(PREREG, "w") as f:
        f.write(pr)


# ───────────────────────────────────────────────────────── walks
def walk_flow(bars, E, te, tp, sl, slip, es, x_ms, sx=None):
    """walk_x + a market exit at the OPEN of the first bar opening ≥ x_ms (taken before that bar's stop / TP). PURE."""
    b = [q for q in bars if int(q[0]) >= int(te) // MIN * MIN + MIN]
    s = max(float(slip or 0.0), 0.0)
    sx = max(s, EXIT_SLIP_MIN) if sx is None else sx
    stop, tpl = E * (1 + sl / 100), E * (1 - (tp + DT.THRU) / 100)
    tk = lambda px, xs: float(-(px / E - 1) * 100 - FEE_IN - FEE_TK - es - xs)
    for q in b:
        if int(q[0]) >= te + DT.HOLD_H * HOUR:
            return "TIME", tk(float(q[1]), max(s, EXIT_SLIP_MIN)), int(q[0])
        if x_ms is not None and int(q[0]) >= x_ms:
            return "FLOW", tk(float(q[1]), sx), int(q[0])
        if q[2] >= stop:
            return "STOP", tk(max(float(q[1]), stop), max(s, EXIT_SLIP_MIN)), int(q[0])
        if q[3] <= tpl:
            return "TP", float(tp - FEE_IN - DT.FEE_MK - es), int(q[0])
    return "PENDING", np.nan, None


def eligible(F, bars, r, x0, arm):
    """minutes m that can trigger an exit: m ≥ e0 + 1 min, armed by the end of m, exit bar (m + LAG) opens ≤ Exit B's exit bar."""
    b = [q for q in bars if int(q[0]) >= int(r.te) // MIN * MIN + MIN]
    t = np.array([int(q[0]) for q in b], dtype="int64")
    lo = np.minimum.accumulate(np.array([q[3] for q in b], dtype=float))
    idx = F.index.values
    ok = (idx >= r.e0 + MIN) & (idx + LAG_MIN * MIN <= x0)
    if arm == "A2":
        j = np.searchsorted(t, idx, side="right") - 1
        armed = np.where(j >= 0, lo[np.clip(j, 0, len(lo) - 1)] <= r.E * (1 - ARM_PCT / 100), False)
        ok &= armed
    return ok


# ───────────────────────────────────────────────────────── design / holdout read
def coverage(F, r, x0):
    win = F[(F.index >= r.e0) & (F.index <= x0)]
    n = max(len(win), 1)
    w1 = F[(F.index >= r.e0 - 5 * MIN) & (F.index <= x0)]
    cov = {"T1": bool(len(w1) and w1.hour_ok.all()),
           "T2": bool(win.has_book.sum() / n >= 0.8 and F.attrs["ref_ask"] == F.attrs["ref_ask"]),
           "T3": bool(win.has_book.sum() / n >= 0.8 and F.attrs["ref_f5"] == F.attrs["ref_f5"])}
    return cov


def evaluate(C, th, lag=LAG_MIN, book_slip=False):
    global LAG_MIN
    LAG_MIN = lag
    book, liq, loaded, nh = load_route_b(C)
    bud = LS.Budget()
    rows, elig = [], {}
    for r in C.itertuples():
        bars = DT.fetch_bars(r.pair, r.te, NOW, bud)
        if not bars:
            rows.append(dict(uid=r.uid, src=r.src, pair=r.pair, te=r.te, why_B="UNPRICED"))
            continue
        E = r.E if r.E == r.E else float(bars[0][1])          # backtest rows: the open of the 1m bar starting at the 15m close
        r = r._replace(E=E)
        wB, vB, x0 = DT.walk_x(bars, E, r.te, r.tp, r.sl, r.slip, r.es)
        if wB == "PENDING":
            rows.append(dict(uid=r.uid, src=r.src, pair=r.pair, te=r.te, why_B="PENDING"))
            continue
        b = [q for q in bars if r.te // MIN * MIN + MIN <= int(q[0]) < x0 + MIN]
        mfe = (1 - min(q[3] for q in b) / E) * 100 if b else np.nan
        F = signal_minutes(r, book, liq, loaded)
        cov = coverage(F, r, x0)
        fi, sc = trig_series(F, th)
        opens = {int(q[0]): float(q[1]) for q in bars}
        rec = dict(uid=r.uid, src=r.src, pair=r.pair, te=r.te, E=E, tp=r.tp, sl=r.sl, why_B=wB, net_B=vB, exitB_ms=x0, mfe_pct=mfe,
                   booked=r.booked, bt_net=r.bt_net, book_cov=float(F[(F.index >= r.e0) & (F.index <= x0)].has_book.mean()))
        for t in TRIGS:
            for a in ARMS:
                key = f"{t}_{a}"
                rec[f"cov_{key}"] = cov[t]
                if not cov[t]:
                    continue
                ok = eligible(F, bars, r, x0, a) & sc[t].values
                okf = ok & fi[t].values
                mins = F.index.values[ok]
                # the timing null's pool: every eligible scored minute's Δ (exit at the open of m + lag)
                dl = []
                for m in mins:
                    px = opens.get(int(m + lag * MIN))
                    dl.append(np.nan if px is None else (-(px / E - 1) * 100 - FEE_IN - FEE_TK - r.es - max(r.slip, EXIT_SLIP_MIN)) - vB)
                if okf.any():
                    m = int(F.index.values[okf][0])
                    sx = None
                    if book_slip:
                        cb = F.cost_buy_10000.get(m, np.nan)
                        sx = max(max(r.slip, EXIT_SLIP_MIN), cb / 100 if cb == cb else 0.0)
                    wF, vF, xF = walk_flow(bars, E, r.te, r.tp, r.sl, r.slip, r.es, m + lag * MIN, sx)
                    rec[f"fired_{key}"], rec[f"d_{key}"], rec[f"min_{key}"] = True, vF - vB, (m - r.e0) / MIN
                    rec[f"why_{key}"] = wF
                    elig[(r.uid, key)] = np.array([x for x in dl if x == x])
                else:
                    rec[f"fired_{key}"], rec[f"d_{key}"] = False, 0.0
        rows.append(rec)
    D = pd.DataFrame(rows)
    return D, elig, dict(hours_needed=nh, hours_loaded=len(loaded), fapi_used=bud.used, fapi_stop=bud.stop)


def label(r):
    if r.why_B == "TP":
        return "RUNNER (TP)"
    if r.why_B == "STOP":
        return "GAVE_BACK (≥ +4 then stop)" if r.mfe_pct >= 4 else ("STOP after +1…+4" if r.mfe_pct >= 1 else "NEVER_WORKED (stop)")
    return "TIME"


def summarise(D, elig, seed=SEED):
    rng = np.random.default_rng(seed)
    out, nulls = [], {}
    for t in TRIGS:
        for a in ARMS:
            k = f"{t}_{a}"
            g = D[D[f"cov_{k}"].fillna(False).astype(bool)]
            d = g[f"d_{k}"].astype(float).values
            fired = g[f"fired_{k}"].fillna(False).astype(bool).values
            sv, ct = d > 1e-9, d < -1e-9
            obs = float(d.sum())
            pools = [elig[(u, k)] for u in g.uid[fired] if len(elig.get((u, k), [])) > 0]
            nd = np.zeros(NDRAW)
            for p in pools:
                nd += p[rng.integers(0, len(p), NDRAW)]
            nulls[k] = nd
            best = float(np.max(d)) if len(d) else 0.0
            out.append(dict(row=k, N_cov=len(g), fired=int(fired.sum()), saved=int(sv.sum()), saved_sum=float(d[sv].sum()), cut=int(ct.sum()),
                            cut_sum=float(d[ct].sum()), sum_d=obs, wo_best=obs - max(best, 0.0) if fired.any() else 0.0,
                            mean_d=float(d.mean()) if len(d) else np.nan,
                            gb_saved=int(((g.lab == "GAVE_BACK (≥ +4 then stop)") & (g[f"d_{k}"] > 1e-9)).sum()),
                            gb_n=int((g.lab == "GAVE_BACK (≥ +4 then stop)").sum()),
                            run_cut=int(((g.lab == "RUNNER (TP)") & (g[f"d_{k}"] < -1e-9)).sum()), run_n=int((g.lab == "RUNNER (TP)").sum()),
                            null_mean=float(nd.mean()) if pools else np.nan, p_row=float((nd >= obs - 1e-12).mean()) if pools else np.nan))
    T = pd.DataFrame(out)
    # family-wise max-T over the rows that fired
    zs, zobs = [], {}
    for x in T.itertuples():
        nd = nulls[x.row]
        if x.fired and nd.std() > 0:
            zs.append((nd - nd.mean()) / nd.std())
            zobs[x.row] = (x.sum_d - nd.mean()) / nd.std()
    mx = np.max(np.vstack(zs), axis=0) if zs else None
    T["p_fw"] = [float((mx >= zobs[x.row] - 1e-12).mean()) if x.row in zobs else np.nan for x in T.itertuples()]
    T["PASS"] = [bool(x.fired >= PASS["min_fired"] and x.sum_d > 0 and x.wo_best > 0 and x.saved >= x.cut and x.p_fw == x.p_fw
                      and x.p_fw <= PASS["p_fw"]) for x in T.itertuples()]
    return T


def md_table(T):
    h = ("| row | N covered | fired | saved (n · Σ) | cut (n · Σ) | Σ Δ | Σ Δ w/o best | mean Δ | give-backs saved | runners cut | "
         "random-timing Σ Δ | p (row) | p (family) | DESIGN pass |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for x in T.itertuples():
        h += (f"| {x.row} | {x.N_cov} | {x.fired} | {x.saved} · {x.saved_sum:+.2f} | {x.cut} · {x.cut_sum:+.2f} | **{x.sum_d:+.2f}** | "
              f"{x.wo_best:+.2f} | {x.mean_d:+.2f} | {x.gb_saved} / {x.gb_n} | {x.run_cut} / {x.run_n} | "
              f"{x.null_mean:+.2f} | {x.p_row:.3f} | {x.p_fw:.3f} | {'✅' if x.PASS else '✗'} |\n")
    return h


def validate(D):
    v = {}
    re = D[(D.src == "real") & D.net_B.notna()]
    dd = (re.net_B - re.booked).abs()
    v["real_n"] = len(re)
    v["real_median_abs_diff"] = float(dd.median()) if len(re) else np.nan
    v["real_max_abs_diff"] = float(dd.max()) if len(re) else np.nan
    v["real_sign_flips"] = int((np.sign(re.net_B) != np.sign(re.booked)).sum())
    bt = D[(D.src == "backtest") & D.net_B.notna()]
    db = (bt.net_B - bt.bt_net).abs()
    v["bt_n"] = len(bt)
    v["bt_median_abs_diff"] = float(db.median()) if len(bt) else np.nan
    v["bt_max_abs_diff"] = float(db.max()) if len(bt) else np.nan
    v["bt_sign_flips"] = int((np.sign(bt.net_B) != np.sign(bt.bt_net)).sum())
    if os.path.exists(FILLS):
        f = pd.read_csv(FILLS)
        f = f[(f.sleeve == "DIST") & f.kept.astype(bool)]
        f["uid"] = f.pair + "|" + pd.to_datetime(f.opened_at.str[:19]).dt.strftime("%m-%d %H:%M")
        m = re.merge(f[["uid", "today"]], on="uid")
        v["real_vs_TP45_today_max_abs_diff"] = float((m.net_B - m.today).abs().max()) if len(m) else np.nan
        v["real_vs_TP45_matched"] = len(m)
    return v


def do_design(freeze):
    if not os.path.exists(THR):
        raise SystemExit("run --thresholds first (frozen thresholds missing)")
    th = json.load(open(THR))["thresholds"]
    C, info = cohort("design")
    D, elig, meta = evaluate(C, th)
    D["lab"] = [label(r) if r.why_B in ("TP", "STOP", "TIME") else "UNPRICED" for r in D.itertuples()]
    P = D[D.why_B.isin(["TP", "STOP", "TIME"])].copy()
    T = summarise(P, elig)
    v = validate(P)
    # sensitivities (never deciding)
    D1, el1, _ = evaluate(C, th, lag=1)
    D1["lab"] = [label(r) if r.why_B in ("TP", "STOP", "TIME") else "UNPRICED" for r in D1.itertuples()]
    T1 = summarise(D1[D1.why_B.isin(["TP", "STOP", "TIME"])].copy(), el1)
    Db, elb, _ = evaluate(C, th, lag=2, book_slip=True)
    Db["lab"] = [label(r) if r.why_B in ("TP", "STOP", "TIME") else "UNPRICED" for r in Db.itertuples()]
    Tb = summarise(Db[Db.why_B.isin(["TP", "STOP", "TIME"])].copy(), elb)
    D.to_csv(os.path.join(OUT, "design_signals.csv"), index=False)
    T.to_csv(os.path.join(OUT, "design_table.csv"), index=False)
    T1.to_csv(os.path.join(OUT, "design_table_lag1.csv"), index=False)
    Tb.to_csv(os.path.join(OUT, "design_table_bookslip.csv"), index=False)
    json.dump(dict(cohort=info, meta=meta, validation=v), open(os.path.join(OUT, "design_meta.json"), "w"), indent=1, default=str)
    pd.set_option("display.width", 250)
    print(json.dumps(dict(cohort=info, meta=meta, validation=v), indent=1, default=str))
    print(T.round(3).to_string(index=False))
    print("lag1\n", T1[["row", "fired", "sum_d", "wo_best", "saved", "cut", "p_fw"]].round(3).to_string(index=False))
    print("bookslip\n", Tb[["row", "fired", "sum_d", "wo_best", "saved", "cut", "p_fw"]].round(3).to_string(index=False))
    print(P.groupby(["src", "lab"]).size())
    surv = [x.row for x in T.itertuples() if x.PASS]
    if freeze:
        if os.path.exists(SURV):
            raise SystemExit(f"{SURV} exists — frozen; refusing to overwrite")
        json.dump(dict(frozen_utc=pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M:%S"), prereg=os.path.basename(PREREG),
                       thresholds=th, arm_pct=ARM_PCT, lag_min=LAG_MIN, survivors=surv,
                       design=T[["row", "N_cov", "fired", "saved", "cut", "sum_d", "wo_best", "p_row", "p_fw", "PASS"]].to_dict("records"),
                       holdout_read=dict(at_first_of=[f">= {HOLDOUT_N} covered HOLDOUT signals", str(HOLDOUT_DATE)],
                                         confirm="sum_d > 0 and sum_d without best > 0 and saved >= cut")),
                  open(SURV, "w"), indent=1)
    return D, T, T1, Tb, info, meta, v


def do_holdout(extra):
    if not os.path.exists(SURV):
        raise SystemExit("no frozen SURVIVORS.json — the DESIGN read is not frozen")
    sv = json.load(open(SURV))
    C, info = cohort("holdout", extra)
    if not len(C):
        raise SystemExit("REFUSED: 0 HOLDOUT signals yet")
    book, liq, loaded, _ = load_route_b(C)
    bud = LS.Budget()
    ncov = 0
    for r in C.itertuples():
        bars = DT.fetch_bars(r.pair, r.te, NOW, bud)
        if not bars:
            continue
        E = r.E if r.E == r.E else float(bars[0][1])
        wB, _, x0 = DT.walk_x(bars, E, r.te, r.tp, r.sl, r.slip, r.es)
        if wB == "PENDING":
            continue
        cov = coverage(signal_minutes(r._replace(E=E), book, liq, loaded), r, x0)
        ncov += int(any(cov.values()))
    now = pd.Timestamp.now("UTC")
    if ncov < HOLDOUT_N and now < HOLDOUT_DATE:
        raise SystemExit(f"REFUSED: {ncov} covered HOLDOUT signals (< {HOLDOUT_N}) and {now:%Y-%m-%d %H:%M} < {HOLDOUT_DATE:%Y-%m-%d} — "
                         "the pre-registered read point is not reached (no outcome computed)")
    if not sv["survivors"]:
        print("0 DESIGN survivors — nothing to confirm (HOLDOUT read is descriptive only)")
    D, elig, meta = evaluate(C, sv["thresholds"])
    D["lab"] = [label(r) if r.why_B in ("TP", "STOP", "TIME") else "UNPRICED" for r in D.itertuples()]
    T = summarise(D[D.why_B.isin(["TP", "STOP", "TIME"])].copy(), elig)
    T["CONFIRM"] = [bool(x.row in sv["survivors"] and x.sum_d > 0 and x.wo_best > 0 and x.saved >= x.cut) for x in T.itertuples()]
    T.to_csv(os.path.join(OUT, "holdout_table.csv"), index=False)
    D.to_csv(os.path.join(OUT, "holdout_signals.csv"), index=False)
    print(info, meta)
    print(T.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--thresholds", action="store_true")
    g.add_argument("--design", action="store_true")
    g.add_argument("--holdout", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--extra-rows")
    a = ap.parse_args()
    if a.thresholds:
        do_thresholds()
    elif a.design:
        do_design(a.freeze)
    else:
        do_holdout(a.extra_rows)


if __name__ == "__main__":
    main()
