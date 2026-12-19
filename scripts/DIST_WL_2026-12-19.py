#!/usr/bin/env python3
"""DIST_WL_2026-12-19 — DISTRIBUTION_SHORT winners vs losers, deep dive on the CURRENT batch (research only, no bot change).
Re-run of the frozen B29_DIST_WL_2026-12-11 machinery (same steps, same null, same splits) on today's cohort: every real DIST fill
11-18 → 12-19 kept on TODAY's filters = the B30 today_stack (≤ 12-14 17:45, blk empty) + every later fill (the live filters ran).
Operator 12-19: "Re do DIST winners vs loosers! since with current 27 trades we are breakeven per day ! analise deeply every variable".
--- original header (B29) ---

Sample = every real DIST fill on TODAY's DIST filters: B28 (11-18 → 12-09, the master holds no DIST before it) + the 2 fills after
12-09 12:29 (WOO, SHELL) from the 12-11 export. The 4 fills DL 651 (crash × funding) blocks today are taken from the B28 re-pricer
(reports/BATCH28_REVIEW_2026-12-09_data/today_stack.csv, blk = CRASH_FUNDING) and left out. Probes out (DIST has none).
Steps: ① reconcile N vs B28 · ② path decomposition (scripts/path_labels.py) with $ at ONE size X = 0.5 × 0.24375 × 5 · ③ give-back:
losers' reach, lock / BE / trail / lower-TP walks on the real 1m path (two-sided; live-stopped losers = saved / still stopped, winners =
cut / unchanged) · ④ W/L on every entry_* column ≥ 80 % coverage (+ hour, weekday): 1D (sign / median / terciles) and EXHAUSTIVE 2D
(median quadrants) on 3 targets (path WORKED, reach, booked net) with a shuffled-label family-wise null · ⑤ market variables in DAY units,
pair concentration · ⑥ backtest cross-check (reports/DIST_WL_2026-11-18_trades.csv.gz, today's stack = RSI1h ≥ 74.07 minus the DL 651
blocks) for the real top separators, DESIGN / HOLDOUT · ⑦ the locked expectancy bar on any loser side · ⑧ sizing (Kelly at the Wilson floor).
Usage: venv/bin/python -I scripts/B29_DIST_WL_2026-12-11.py [orders_export.csv]
Network: public fapi 1m klines for missing windows only (path_labels budget) + BTC 1d klines (2 requests). Outputs:
reports/B29_DIST_WL_2026-12-11_data/*.csv + console (the .md report quotes these numbers).
"""
import importlib.util
import itertools
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
for p in (HERE, R):
    p in sys.path or sys.path.insert(0, p)
import path_labels as PL                       # noqa: E402
import review_math as RM                       # noqa: E402
import scout_willy_timecap as WT               # noqa: E402
import scout_dist_tp_shadow as TDS             # noqa: E402
from best_case import one_size as OS           # noqa: E402

EXPORT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-19_12-32-13.csv")
B28 = os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv")   # (name kept) the B30 today's-stack file
BT = os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz")
OUT = os.path.join(R, "reports", "DIST_WL_2026-12-19_data")
X = 0.5 * 0.24375 * 5                 # one size (account fraction per 1 % of fill move × 100)
T0, T1 = "2026-11-18", "2026-12-19"   # batch calendar span (B28 start → this export)
BE_WR = 35.6                          # DIST breakeven WR frozen from the backtest (DL 639 / 688)
HOL = int(pd.Timestamp("2025-07-01").value // 10**6)
NSHUF = 2000
rng = np.random.default_rng(20261211)
P = print


def load():
    o = pd.read_csv(EXPORT, low_memory=False)
    d = o[(o.entry_strategy == "DISTRIBUTION_SHORT") & (o.status == "CLOSED")].copy()
    d["opened_at"] = d.opened_at.astype(str).str.replace(" ", "T").str[:19]
    b = pd.read_csv(B28)
    b = b[b.s == "DISTRIBUTION_SHORT"].copy()
    b["k"] = b.o.astype(str).str.replace(" ", "T").str[:19]
    blk = set(zip(b.k[b.blk.fillna("") != ""], b.pair[b.blk.fillna("") != ""]))
    d["blocked_651"] = [(k, p) in blk for k, p in zip(d.opened_at, d.pair)]
    d["in_b28"] = [(k, p) in set(zip(b.k, b.pair)) for k, p in zip(d.opened_at, d.pair)]
    d["net"] = pd.to_numeric(d.pnl_percentage, errors="coerce")
    return d.reset_index(drop=True), b


def wilson_lo(k, n, z=1.645):
    if n == 0:
        return float("nan")
    p = k / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def line(s):
    s = pd.Series(s, dtype=float).dropna()
    return f"{len(s)} · WR {(s > 0).mean() * 100:.0f} % · avg {s.mean():+.2f} · Σ {s.sum():+.1f}" if len(s) else "0"


# ───────────── ③ give-back walks ─────────────
def walk_lock(bars, E, te, tp, sl, arm, lock, slip=0.0):
    """Exit B + a lock: once the best low of the bars BEFORE this one is ≥ arm % below E, the stop moves to E × (1 − lock %) (lock 0 =
    breakeven gross); stop first on a bar touching both; a gap books the open; lock exit = taker. Same costs as TDS.walk_x. PURE."""
    b = [q for q in bars if int(q[0]) >= int(te) // 60000 * 60000 + 60000]
    if not b:
        return "UNPRICED", np.nan
    sx = max(slip, TDS.EXIT_SLIP_MIN)
    own, tpl = E * (1 + sl / 100), E * (1 - (tp + TDS.THRU) / 100)
    taker = lambda px: float(-(px / E - 1) * 100 - TDS.FEE_IN - TDS.FEE_TK - slip - sx)  # noqa: E731
    best = E
    for q in b:
        if int(q[0]) >= te + 24 * 3_600_000:
            return "TIME", taker(float(q[1]))
        armed = (1 - best / E) * 100 >= arm
        stop = min(own, E * (1 - lock / 100)) if armed else own
        if q[2] >= stop:
            return ("LOCK" if stop < own - 1e-12 else "STOP"), taker(max(float(q[1]), stop))
        if q[3] <= tpl:
            return "TP", float(tp - TDS.FEE_IN - TDS.FEE_MK)
        best = min(best, float(q[3]))
    return "PENDING", np.nan


def giveback(K):
    rows = []
    for r in K.itertuples():
        bars = WT.load_1m(r.pair)
        bars = bars[["open_time", "o", "h", "l", "c"]].values.tolist() if bars is not None and len(bars) else []
        te = int(pd.Timestamp(r.opened_at).value // 10**6)
        E, tp, sl, atr = float(r.entry_price), float(r.entry_dist_tp_pct), float(r.entry_dist_sl_pct), float(r.entry_dist_atr_pct)
        base = TDS.walk_x(bars, E, te, tp, sl)[:2]
        rec = dict(pair=r.pair, opened_at=r.opened_at, booked=r.net, stopped=r.net < 0, today=base[1], today_why=base[0])
        for arm in (2, 3, 4, 5, 6):
            for lock in (0.0, 1.0):
                why, v = walk_lock(bars, E, te, tp, sl, arm, lock)
                rec[f"lock_a{arm}_l{lock:g}"] = v
        rec["trail_647"] = TDS.walk_trail(bars, E, te, tp, sl, atr)[1]
        for t in (5.0, 8.0):
            rec[f"tp{t:g}"] = TDS.walk_x(bars, E, te, min(t, tp), sl)[1]
        rows.append(rec)
    return pd.DataFrame(rows)


# ───────────── ④ W/L screens ─────────────
def candidates(K):
    ec = [c for c in K.columns if c.startswith("entry_")]
    out = {}
    for c in ec:
        v = pd.to_numeric(K[c], errors="coerce")
        if v.isna().all():
            vv = K[c].astype(str).where(K[c].notna())
            if vv.notna().mean() >= 0.8 and 2 <= vv.nunique() <= 3:      # 2–3-level text / flag → one-hot of the commonest level
                top = vv.value_counts().index[0]
                out[f"{c}=={top}"] = (vv == top).astype(float).where(vv.notna())
            continue
        if v.notna().mean() >= 0.8 and v.nunique() >= 2:
            out[c] = v
    t = pd.to_datetime(K.opened_at)
    out["hour_utc"] = t.dt.hour.astype(float)
    out["weekday"] = t.dt.weekday.astype(float)
    V = pd.DataFrame(out)
    # drop exact duplicates (same split information)
    V = V.loc[:, ~V.T.duplicated()]
    return V


def splits(v):
    """→ list of (name, mask in, scored mask). sign · median · low tercile · high tercile (binary columns: the flag itself)."""
    s = v.notna().values
    x = v.values
    out = []
    u = np.unique(x[s])
    if len(u) == 2:
        out.append(("flag", (x == u[1]) & s, s))
        return out
    if (x[s] < 0).sum() >= 3 and (x[s] > 0).sum() >= 3:
        out.append(("<0", (x < 0) & s, s))
    med = np.nanmedian(x)
    out.append(("≤med", (x <= med) & s, s))
    q1, q2 = np.nanquantile(x, [1 / 3, 2 / 3])
    out.append(("lowT", (x <= q1) & s, s))
    out.append(("highT", (x >= q2) & s, s))
    return out


def zstat(IN, SC, Y):
    """IN / SC: (cells × n) 0/1 (in-cell, scored); Y: (n × P) targets (NaN-free on the scored rows). → (cells × P) standardised mean gap
    (in − rest) / sqrt(1/n_in + 1/n_rest), in units of the target's overall SD."""
    n_in = IN.sum(1, keepdims=True); n_sc = SC.sum(1, keepdims=True); n_out = n_sc - n_in
    s_in = IN @ Y; s_sc = SC @ Y
    with np.errstate(invalid="ignore", divide="ignore"):
        g = s_in / n_in - (s_sc - s_in) / n_out
        z = g / np.sqrt(1 / n_in + 1 / n_out)
    return z, n_in.ravel(), n_out.ravel()


def screen(V, y, name, min_n=3):
    ok = y.notna().values
    yv = y.values[ok]
    sd = yv.std(ddof=1)
    Vs = V[ok].reset_index(drop=True)
    n = len(yv)
    cells1, cells2 = [], []
    sp = {c: splits(Vs[c]) for c in Vs.columns}
    for c, L in sp.items():
        for nm, m, s in L:
            cells1.append((c, nm, m, s))
    med = {c: (Vs[c].values <= np.nanmedian(Vs[c].values)) for c in Vs.columns}
    for a, b in itertools.combinations(Vs.columns, 2):
        sa, sb = Vs[a].notna().values, Vs[b].notna().values
        s = sa & sb
        for qa in (True, False):
            for qb in (True, False):
                m = (med[a] == qa) & (med[b] == qb) & s
                cells2.append((f"{a} {'≤' if qa else '>'}med × {b} {'≤' if qb else '>'}med", "Q", m, s))
    res = {}
    for fam, cells in (("1D", cells1), ("2D", cells2)):
        IN = np.array([c[2] for c in cells], dtype=float); SC = np.array([c[3] for c in cells], dtype=float)
        nin, nout = IN.sum(1), SC.sum(1) - IN.sum(1)
        keep = (nin >= min_n) & (nout >= min_n)
        IN, SC = IN[keep], SC[keep]
        cl = [c for c, k in zip(cells, keep) if k]
        Y = (yv / sd)[:, None]
        z, ni, no = zstat(IN, SC, Y)
        z = z.ravel()
        # family-wise null: max |z| over the family per shuffle
        mx = np.empty(NSHUF)
        for i0 in range(0, NSHUF, 200):
            Yp = np.stack([rng.permutation(yv) / sd for _ in range(min(200, NSHUF - i0))], axis=1)
            zp, _, _ = zstat(IN, SC, Yp)
            mx[i0:i0 + Yp.shape[1]] = np.nanmax(np.abs(zp), axis=0)
        q95 = float(np.quantile(mx, 0.95))
        df = pd.DataFrame(dict(var=[c[0] for c in cl], split=[c[1] for c in cl], z=z, n_in=ni.astype(int), n_rest=no.astype(int),
                               mean_in=[yv[c[2]].mean() for c in cl],
                               mean_rest=[yv[c[3] & ~c[2]].mean() for c in cl]))
        df["p_fw"] = [(mx >= abs(v)).mean() for v in df.z]
        df = df.reindex(df.z.abs().sort_values(ascending=False).index)
        res[fam] = (df, q95, len(cl))
    return res, n


# ───────────── ⑥ backtest ─────────────
def backtest():
    sp = importlib.util.spec_from_file_location("dd", os.path.join(HERE, "DIST_DEEP_DIVE_2026-11-27.py"))
    _argv = sys.argv[:]; sys.argv = sys.argv[:1]
    DD = importlib.util.module_from_spec(sp); sp.loader.exec_module(DD)
    sys.argv = _argv
    t = pd.read_csv(BT, low_memory=False)
    K = t[t.rsi1h >= 74.07].copy()
    dd = DD.btc_dd()
    K["dd30"] = pd.to_datetime(K.entry_ms, unit="ms").dt.floor("D").map(dd)
    K["crash_blk"] = (K.dd30 <= -20).fillna(False) & (K.fund_last >= 0.005 - 1e-9)
    K = K[~K.crash_blk].copy()
    K["net"] = K.net_LIVE
    K["era"] = np.where(K.entry_ms < HOL, "DESIGN", "HOLDOUT")
    return K.reset_index(drop=True)


def _hourly(p):
    import exh_expand_build as B
    x = B.TB.load(p)
    if x is None or len(x[0]) < 600:
        return None
    H1 = 3_600_000
    return pd.Series(x[4], index=x[0] // H1 * H1 + H1).groupby(level=0).last()


def breadth4h(entry_ms):
    """share of the backtest spike universe (reports/EXHAUSTION_EXPAND_data/allspk_meta.csv, local 5m cache) up over 4 h at the last
    closed hour (n ≥ 30) — the backtest analogue of the live stamp entry_mkt_up4h_pct (live: the rolling top-100 by volume)."""
    import multiprocessing as mp
    H1 = 3_600_000
    E = pd.read_csv(os.path.join(R, "reports", "EXHAUSTION_EXPAND_data", "allspk_meta.csv"))
    hrs = np.arange(pd.Timestamp("2023-05-01").value // 10**6, pd.Timestamp("2026-11-19").value // 10**6, H1)
    up = np.zeros(len(hrs)); n = np.zeros(len(hrs))
    with mp.get_context("fork").Pool(6) as pool:
        for s in pool.imap_unordered(_hourly, sorted(E.pair.unique()), chunksize=8):
            if s is None:
                continue
            s = s[~s.index.duplicated()].reindex(hrs)
            r4 = s.values / s.shift(4).values - 1
            ok = np.isfinite(r4)
            up[ok] += r4[ok] > 0; n[ok] += 1
    br = np.where(n >= 30, up / np.maximum(n, 1), np.nan)
    k = np.searchsorted(hrs, np.asarray(entry_ms, dtype="int64"), side="right") - 1
    return np.where(k >= 0, br[np.maximum(k, 0)], np.nan)


MAP = {   # real stamp → backtest column (same definition or the closest; unit note in the report)
    "entry_dist_rsi1h": "rsi1h", "entry_dist_bar_ret_pct": "bar_ret_pct", "entry_dist_pos_chg_4h": "top_pos_chg4h",
    "entry_dist_pos_ratio": "top_pos_ls", "entry_dist_atr_pct": "atr15_pct", "entry_dist_vsw_mult": "vmult15",
    "entry_dist_di_diff1h": "di_diff1h", "entry_dist_gap15": "gap15", "entry_frenzy_hours": "hrs_since_spike",
    "entry_pair_volume_24h_usd": "vol24", "entry_dist_q5_usd": "q5", "entry_mcap_usd": "mcap", "entry_funding_rate": "fund_last",
    "entry_btc_rsi_1h": "btc_rsi1h", "entry_btc_1d_ret_pct": "btc_ret1d", "entry_btc_off30d_high_pct": "dd30",
}


def boot_day(v, days, B=4000):
    v = np.asarray(v, float); days = np.asarray(days)
    u = np.unique(days)
    idx = {d: np.where(days == d)[0] for d in u}
    ms = []
    for _ in range(B):
        pick = rng.choice(u, len(u))
        z = np.concatenate([v[idx[d]] for d in pick])
        ms.append(z.mean())
    ms = np.array(ms)
    return np.quantile(ms, 0.025), np.quantile(ms, 0.975), (ms < 0).mean()


def main():
    os.makedirs(OUT, exist_ok=True)
    d, b28 = load()
    P(f"# DIST W/L 12-19 — export {os.path.basename(EXPORT)}")
    P(f"DIST closed fills in the export: {len(d)} · in B30 today_stack (≤ 12-14 17:45): {int(d.in_b28.sum())} · new: {int((~d.in_b28).sum())} "
      f"({', '.join(d.pair[~d.in_b28])}) · DL 651-blocked today: {int(d.blocked_651.sum())} ({', '.join(d.pair[d.blocked_651])})")
    K = d[~d.blocked_651].copy().reset_index(drop=True)
    kb = K[K.in_b28]
    P(f"RECONCILE: B30 kept {len(kb)} · {line(kb.net)} (B30: 22 kept) · + new {len(K) - len(kb)} → kept {len(K)} · {line(K.net)}")
    # new fills on today's filters: the live filter ran → check the crash state stamp
    nw = K[~K.in_b28]
    for r in nw.itertuples():
        P(f"  new {r.pair} {r.opened_at[:16]}: BTC off 30 d high {r.entry_btc_off30d_high_pct:+.1f} % · funding {r.entry_funding_rate * 100:+.4f} % "
          f"· RSI1h {r.entry_dist_rsi1h:.1f} · booked {r.net:+.2f} ({r.close_reason})")

    # ② decomposition
    notes = []
    lab = PL.label_frame(K, fetch=True, notes=notes)
    K = pd.concat([K, lab[["path_label", "reach", "best", "group", "recovered", "pass_min"]]], axis=1)
    K["acct"] = K.net * X                       # account % at one size
    P(f"\n## ② Decomposition (one size X = {X:.4f}; account %% = fill %% × X)".replace("%%", "%"))
    g = K.groupby("group").agg(n=("net", "size"), sum_pct=("net", "sum"), acct=("acct", "sum"), reach_med=("reach", "median"))
    P(g.round(2).to_string())
    loss = K[K.net <= 0]
    ent = loss[loss.group.isin(["NEVER_WORKED", "STOPPED_RECOVERED"])].net.sum(); ext = loss[loss.group == "GAVE_BACK"].net.sum()
    P(f"loss side: entry (never worked / stopped-recovered) Σ {ent:+.1f} % · exit (gave back) Σ {ext:+.1f} % → study first: "
      f"{'EXIT' if ext < ent else 'ENTRY'}")
    P(f"path label: {K.path_label.value_counts().to_dict()} · notes {notes}")
    g.to_csv(os.path.join(OUT, "decomposition.csv"))

    # ③ give-back
    P("\n## ③ Give-back — losers' reach before the stop, and exit walks on the real 1m path (two-sided)")
    L = K[K.net < 0]
    for th in (1, 2, 3, 4, 5, 6, 8):
        P(f"  losers reaching ≥ +{th} % first: {(L.reach >= th).sum()} / {len(L)} · winners ≥ +{th}: {(K[K.net > 0].reach >= th).sum()} / {(K.net > 0).sum()}")
    G = giveback(K)
    G.to_csv(os.path.join(OUT, "giveback_walks.csv"), index=False)
    P(f"  parity today-walk vs booked: median |diff| {np.nanmedian(np.abs(G.today - G.booked)):.2f}")
    days = pd.to_datetime(K.closed_at, format="mixed").dt.normalize()
    cols = [c for c in G.columns if c.startswith(("lock_", "trail", "tp"))]
    rows = []
    for c in cols:
        dlt = G[c] - G.today
        st = G.stopped
        saved = ((st) & (dlt > 0.5)).sum(); cut = ((~st) & (dlt < -0.5)).sum()
        f_b = OS.frac(G.today, X); f_a = OS.frac(G[c], X)
        rows.append(dict(arm=c, mean_today=G.today.mean(), mean_alt=G[c].mean(), sum_delta=dlt.sum(), saved_losers=int(saved),
                         stopped_delta=dlt[st].sum(), cut_winners=int(cut), winners_delta=dlt[~st].sum(),
                         dcr_before=OS.dcr(K.closed_at, f_b, np.ones(len(K), bool), T0, T1),
                         dcr_after=OS.dcr(K.closed_at, f_a, np.ones(len(K), bool), T0, T1),
                         loo=RM.loo_text(dlt.values, list(G.pair))))
    W = pd.DataFrame(rows)
    W.to_csv(os.path.join(OUT, "giveback_grid.csv"), index=False)
    P(W.drop(columns="loo").round(2).to_string(index=False))
    for r in W.sort_values("sum_delta", ascending=False).head(3).itertuples():
        P(f"  LOO {r.arm}: {r.loo}")

    # backtest give-back base rates
    BTK = backtest()
    BTK.to_csv(os.path.join(OUT, "backtest_kept_ids.csv"), columns=["pair", "entry_ms", "net", "era"], index=False)
    bl = BTK[BTK.net < 0]
    P(f"\n  backtest today's stack {len(BTK)} · {line(BTK.net)}; losers reaching ≥ +2 / +4 / +6 / +8 first: "
      + " / ".join(f"{(bl.reach >= t).mean() * 100:.0f} %" for t in (2, 4, 6, 8))
      + f" · real: " + " / ".join(f"{(L.reach >= t).mean() * 100:.0f} %" for t in (2, 4, 6, 8)))
    for t in (2, 4, 6, 8):
        a = BTK[BTK.reach >= t]; ar = K[K.reach >= t]
        P(f"  P(TP 10 | reached +{t}): backtest {(a.net > 5).mean() * 100:.0f} % of {len(a)} · real {(ar.net > 5).mean() * 100:.0f} % of {len(ar)}")
    P(f"  backtest group mix: {BTK.group.value_counts(normalize=True).round(3).to_dict()}")

    # ④ W/L screens
    V = candidates(K)
    cov_all = [c for c in K.columns if c.startswith("entry_")]
    cov = K[cov_all].notna().mean()
    blind = [f"{c[6:]} {cov[c]:.0%}" for c in cov_all if 0 < cov[c] < 0.8]
    never = [c for c in cov_all if cov[c] == 0]
    P(f"\n## ④ W/L screen — {V.shape[1]} variables tested (entry_* ≥ 80 % scored, ≥ 2 values, duplicates dropped, + hour / weekday) · "
      f"blind spots (< 80 %): {', '.join(blind) or 'none'} · never stamped on DIST: {len(never)} · constant (1 value): "
      f"{sum(1 for c in cov_all if cov[c] >= 0.8 and pd.Series(K[c]).nunique() < 2)}")
    pd.DataFrame(dict(col=cov.index, coverage=cov.values)).to_csv(os.path.join(OUT, "coverage.csv"), index=False)
    targets = {"path": K.path_label.map({"WORKED": 1.0, "NEVER": 0.0}), "reach": pd.to_numeric(K.reach, errors="coerce"),
               "booked": K.net}
    top = {}
    for tn, y in targets.items():
        res, n = screen(V, y, tn)
        for fam, (df, q95, nt) in res.items():
            df.to_csv(os.path.join(OUT, f"screen_{tn}_{fam}.csv"), index=False)
            best = df.iloc[0]
            P(f"  [{tn} · {fam}] n {n} · tests {nt} · null 95 % max|z| {q95:.2f} · best |z| {abs(best.z):.2f} ({best['var']} {best.split}, "
              f"in {best.n_in} {best.mean_in:+.2f} vs rest {best.mean_rest:+.2f}, family p {best.p_fw:.2f}) · pass {int((df.z.abs() > q95).sum())}")
            top[(tn, fam)] = df.head(8)
    for (tn, fam), df in top.items():
        if fam == "1D":
            P(f"  top 1D on {tn}: " + " | ".join(f"{r['var'][6:] if r['var'].startswith('entry_') else r['var']} {r.split} z {r.z:+.2f} "
                                              f"({r.n_in}: {r.mean_in:+.2f} vs {r.mean_rest:+.2f})" for _, r in df.head(5).iterrows()))

    # ⑤ market variables in DAY units + pair concentration
    P("\n## ⑤ Market variables (DAY units) and pair concentration")
    K["day"] = pd.to_datetime(K.opened_at).dt.normalize()
    for c in ("entry_btc_off30d_high_pct", "entry_btc_1d_ret_pct", "entry_btc_rsi_1h", "entry_btc_4h_ema50_200_gap_pct", "entry_bear_pct",
              "entry_mkt_up4h_pct", "entry_alt_corr24"):
        if c not in K:
            continue
        dd_ = K.groupby("day").agg(v=(c, "mean"), net=("net", "mean"), n=("net", "size"))
        m = dd_.v.median()
        lo, hi = dd_[dd_.v <= m], dd_[dd_.v > m]
        P(f"  {c[6:]}: days ≤ median {m:+.2f}: {len(lo)} days · fill-avg {np.average(lo.net, weights=lo.n):+.2f} | > median: {len(hi)} days · "
          f"{np.average(hi.net, weights=hi.n):+.2f}")
    lp = K[K.net < 0].groupby("pair").net.sum().sort_values()
    P(f"  losers by pair: {lp.round(1).to_dict()} · top pair share of loss {lp.iloc[0] / lp.sum() * 100:.0f} % · fills on {K.day.nunique()} days")

    # ⑥ theory table: every loser mechanism's stamped variable, real median cut (frozen on the real fills) → real halves + backtest halves
    P("\n## ⑥ Theory variables — real median cut → real halves vs backtest halves at the same cut (today's stack; DESIGN < 2025-07 ≤ HOLDOUT)")
    BTK["weekday"] = pd.to_datetime(BTK.entry_ms, unit="ms").dt.weekday.astype(float)
    BTK["hour_utc"] = pd.to_datetime(BTK.entry_ms, unit="ms").dt.hour.astype(float)
    K["weekday"] = pd.to_datetime(K.opened_at).dt.weekday.astype(float)
    K["hour_utc"] = pd.to_datetime(K.opened_at).dt.hour.astype(float)
    BTK["breadth4h"] = breadth4h(BTK.entry_ms.values)
    P(f"  (backtest 4 h breadth analogue scored on {BTK.breadth4h.notna().mean() * 100:.0f} % of kept fills; median {BTK.breadth4h.median():.2f} "
      f"vs live stamp median {pd.to_numeric(K.entry_mkt_up4h_pct, errors='coerce').median():.2f})")
    mp = dict(MAP, weekday="weekday", hour_utc="hour_utc", entry_mkt_up4h_pct="breadth4h")
    rows = []
    for c, bc in mp.items():
        if c not in K or bc not in BTK:
            continue
        x = pd.to_numeric(K[c], errors="coerce")
        if c == "entry_funding_rate":
            x = x * 100                      # stamp = fraction; backtest fund_last = %
        bx = pd.to_numeric(BTK[bc], errors="coerce")
        cut = float(x.median())
        lo_r, hi_r = K.net[x <= cut], K.net[x > cut]
        lo_b, hi_b = BTK[(bx <= cut)], BTK[(bx > cut)]
        worse_real_low = lo_r.mean() < hi_r.mean()
        Bw = lo_b if worse_real_low else hi_b
        l_, h_, pn = boot_day(Bw.net.values, pd.to_datetime(Bw.entry_ms, unit="ms").dt.normalize().values, 2000) if len(Bw) > 20 else (np.nan,) * 3
        rec = dict(var=c, bt=bc, cut=cut, real_le=line(lo_r), real_gt=line(hi_r), bt_le=line(lo_b.net), bt_gt=line(hi_b.net),
                   bt_D_le=lo_b.net[lo_b.era == "DESIGN"].mean(), bt_D_gt=hi_b.net[hi_b.era == "DESIGN"].mean(),
                   bt_H_le=lo_b.net[lo_b.era == "HOLDOUT"].mean(), bt_H_gt=hi_b.net[hi_b.era == "HOLDOUT"].mean(),
                   real_worse="≤" if worse_real_low else ">", bt_worse_side_ci=f"[{l_:+.2f}, {h_:+.2f}] P(<0) {pn:.2f}",
                   same_sign=bool((lo_b.net.mean() < hi_b.net.mean()) == worse_real_low))
        rows.append(rec)
        P(f"  {c.replace('entry_', '')} (bt {bc}) cut {cut:.4g}: real ≤ {line(lo_r)} | > {line(hi_r)} || backtest ≤ {line(lo_b.net)} | > {line(hi_b.net)} "
          f"(D {rec['bt_D_le']:+.2f}/{rec['bt_D_gt']:+.2f} · H {rec['bt_H_le']:+.2f}/{rec['bt_H_gt']:+.2f}) · real-worse side in bt: "
          f"{rec['bt_worse_side_ci']} · same direction {rec['same_sign']}")
    # crash zone (DL 651's market variable) on the kept fills
    z = pd.to_numeric(K.entry_btc_off30d_high_pct, errors="coerce") <= -20
    zb = BTK.dd30 <= -20
    P(f"  crash zone (BTC ≤ −20 % under its 30 d high, kept after DL 651): real {line(K.net[z])} vs outside {line(K.net[~z])} · "
      f"backtest {line(BTK.net[zb])} vs outside {line(BTK.net[~zb])}")
    zf = z & (pd.to_numeric(K.entry_funding_rate, errors="coerce") < 0)
    P(f"     zone × funding < 0 (crowded short): real {line(K.net[zf])} · backtest {line(BTK.net[zb & (BTK.fund_last < 0)])}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "theory_vars.csv"), index=False)

    # ⑦ watch lines
    P("\n## ⑦ Watch lines on today's filters")
    fw = K[K.opened_at >= "2026-11-24T18:00:00"]
    br = pd.cut(fw.entry_dist_bar_ret_pct, [-1e9, -7.1, -3.0, 1e9], labels=["VERY BIG", "BIG", "SMALL"])
    for k_, s in fw.groupby(br, observed=False).net:
        P(f"  DIST_BIG_RED {k_}: {line(s)}")
    hi95 = K[K.entry_dist_rsi1h >= 95]
    P(f"  DIST_RSI95 (all kept): ≥ 95 {line(hi95.net)} vs < 95 {line(K.net[K.entry_dist_rsi1h < 95])} · forward ≥ 12-02: "
      f"{line(hi95.net[hi95.opened_at >= '2026-12-02T12:00:00'])}")

    # ⑧ sizing
    n, w = len(K), int((K.net > 0).sum())
    aw, al = K.net[K.net > 0].mean(), -K.net[K.net < 0].mean()
    be = al / (aw + al) * 100
    flo = wilson_lo(w, n) * 100
    bb = aw / al
    P(f"\n## ⑧ Sizing: {n} · WR {w / n * 100:.0f} % (Wilson 95 % floor {flo:.0f} %) vs breakeven {be:.1f} % (avg W {aw:+.2f} / L −{al:.2f}) · "
      f"Kelly at observed {(w / n - (1 - w / n) / bb):+.3f} · at floor {(flo / 100 - (1 - flo / 100) / bb):+.3f}")
    f_all = OS.frac(K.net, X)
    P(f"  DCR one size {T0} → {T1}: {OS.dcr(K.closed_at, f_all, np.ones(n, bool), T0, T1):+.3f} %/day · B28 part only "
      f"{OS.dcr(K.closed_at[K.in_b28], OS.frac(K.net[K.in_b28], X), np.ones(int(K.in_b28.sum()), bool), T0, '2026-12-14'):+.3f} %/day")
    eq = np.cumprod(1 + pd.Series(f_all).groupby(pd.to_datetime(K.closed_at, format='mixed').dt.normalize().values).sum()
                    .reindex(pd.date_range(T0, T1), fill_value=0).values)
    P(f"  max DD {(eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100:.1f} % · worst day "
      f"{pd.Series(f_all).groupby(pd.to_datetime(K.closed_at, format='mixed').dt.normalize().values).sum().min() * 100:.1f} %")
    # how unusual is the real window? share of consecutive 17-fill backtest windows (time order) with avg ≤ the real avg
    bn = BTK.sort_values("entry_ms").net.values
    w17 = np.convolve(bn, np.ones(n) / n, mode="valid")
    P(f"  backtest consecutive {n}-fill windows with avg ≤ {K.net.mean():+.2f}: {(w17 <= K.net.mean()).mean() * 100:.1f} % of {len(w17)} · "
      f"real mean 95 % day-bootstrap " + "[{:+.2f}, {:+.2f}] P(<0) {:.2f}".format(*boot_day(K.net.values, K.day.values)))
    ph = pd.cut(pd.to_datetime(K.opened_at), pd.to_datetime(["2026-11-17", "2026-11-22", "2026-12-03", "2026-12-05", "2026-12-12"]),
                labels=["slide 11-17→21", "range 11-22→12-02", "crash 12-03→04", "rebound 12-05→"], right=False)
    for k_, s_ in K.groupby(ph, observed=False).net:
        P(f"  phase {k_}: {line(s_)}")
    K.drop(columns=[c for c in K.columns if c not in ("pair", "opened_at", "closed_at", "net", "path_label", "reach", "group", "in_b28")]
           ).to_csv(os.path.join(OUT, "kept_fills_summary.csv"), index=False)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main()
