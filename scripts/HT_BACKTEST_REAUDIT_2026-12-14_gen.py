#!/usr/bin/env python3
"""HT backtest re-audit 2026-12-14 — an INDEPENDENT WILLY / HT signal generator ("G") on the engine's own functions (research only).

Why: the WILLY rebuild that produced the 1,142 HT signals (DL 655 / 701) is no longer on disk (code + sig_all.pkl gone), and its data ends
2026-11-17. G re-creates the entry side from the engine code so the backtest can (a) be checked against the rebuild over the overlap
(2026-10-20 → 11-17) and (b) be extended to 2026-12-14 for the fills since 11-17.

Per coin, every 5m pass T (bars closed up to T), read from services/trading_engine.py _frenzy_willy_eval + services/frenzy.py:
  read list   on the SPLIT shortlist at T (non-Alpha 25 + Alpha 25, move ≥ 15 % ∧ 24 h $ vol ≥ $20M ∧ COIN ∧ ≥ 90 d ∧ not blacklisted — the
              HT_UNIVERSE rebuild, 98–100 % parity with the live FOLLOW journal) OR flagged on the previous pass (frenzy_flagged: a VERIFIED
              episode whose spike is ≤ frenzy_max_hours = 96 h old — WILLY is judged only on flagged pairs).
  episode     services.frenzy.frenzy_walk on the last 1,499 closed 5m bars with the rebuild's normal-hour model (norm refreshed every
              360 + Σord(pair) % 120 min — the engine's staggered 6–8 h cache, copied from wsignals / ht_failed_spike_parity.norm_series).
  entry A     frenzy_willy_new_flag(prev spike, seen spike, spike): warm pair (read on the previous pass) → armed at T; cold pair → only when the
              spike bar closed ≤ 3 bars before (frenzy_willy_a_cold_max_bars) or R_NOMISS (no red bar closed since the spike and still inside
              the 60-min wait counted from the spike; the red bar then re-checks 24 h $ vol ≥ $20M). Entry B is OFF (config).
  red bar     the first closed bar with close < open (frenzy_willy_red) from the arming pass while T ≤ armed + 60 min → ONE decision row
              (the live engine ends the pending entry at that bar for every HT outcome except hold / pair held / turnover unread).
Output: reports/HT_BACKTEST_REAUDIT_2026-12-14_data/g_signals.pkl — every decision with spike, armed, cold / late / nomiss, the walk's
vs_vwap_pct (FAILED_SPIKE input), peak (spike high H), bar close, 24 h $ volume. Turnover routing, NEAR_HIGH / BURST / price cap /
MARKET_CRASH / funding guard / one-per-coin and the exit are applied by the report script.
Usage: venv/bin/python -I scripts/HT_BACKTEST_REAUDIT_2026-12-14_gen.py [T0 YYYY-MM-DD] [T1 YYYY-MM-DD]"""
import glob, json, os, sys
from multiprocessing import Pool
from types import SimpleNamespace
import numpy as np, pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [R]
from services.frenzy import frenzy_walk, frenzy_flagged, frenzy_willy_new_flag, frenzy_willy_red  # noqa: E402

D = os.path.join(R, "reports", "HT_BACKTEST_REAUDIT_2026-12-14_data")
SRC = [os.path.join(R, "reports", "backtest_cache", "k5m_full"), os.path.join(R, "reports", "HT_UNIVERSE_2026-12-09_data", "k5m_add"),
       os.path.join(D, "k5m_ext")]
M5, H1, DAY = 300_000, 3_600_000, 86_400_000
WIN = 1499
CFG = json.load(open(os.path.join(R, "trading_config.json")))
TH = SimpleNamespace(**CFG.get("thresholds", CFG))
WAIT = int(float(TH.frenzy_willy_red_max_wait_minutes) * 60_000)
COLD = int(TH.frenzy_willy_a_cold_max_bars)
VMIN = float(TH.frenzy_min_volume_usd)
FLAG_MS = 96 * H1


def bars(p):
    parts = [pd.read_csv(os.path.join(d, p + ".csv")) for d in SRC if os.path.exists(os.path.join(d, p + ".csv"))]
    parts = [x for x in parts if len(x)]
    if not parts:
        return None
    k = pd.concat(parts).drop_duplicates("open_time", keep="last").sort_values("open_time").reset_index(drop=True)
    for c in ("o", "h", "l", "c", "vol", "qvol"):
        k[c] = k[c].astype(float)
    return k


def norm_series(t, h, l, c, v, sym):
    """the rebuild's normal-hour model (copied from scripts/ht_failed_spike_parity.py norm_series ← wsignals.pair_signals)."""
    hk = t // H1
    hdf = pd.DataFrame({'k': hk, 'h': h, 'l': l, 'c': c, 'v': v}).groupby('k').agg(h=('h', 'max'), l=('l', 'min'), c=('c', 'last'),
                                                                                      v=('v', 'sum'), nb=('h', 'size'))
    hdf = hdf[hdf.nb == 12]
    hmed = (hdf.v * (hdf.h + hdf.l + hdf.c) / 3.0).rolling(720, min_periods=240).median()
    hkeys = hdf.index.values.astype(np.int64)
    P = (360 + sum(map(ord, sym)) % 120) * 60_000
    tr = ((t + M5) // P) * P
    pos = np.searchsorted(hkeys, (tr - M5 - 25 * H1) // H1, side='right') - 1
    return np.where(pos >= 0, hmed.values[np.clip(pos, 0, None)], np.nan)


def run(args):
    p, sl_T, t0, t1 = args
    k = bars(p)
    if k is None or len(k) < 400:
        return []
    t = k.open_time.values.astype(np.int64)
    # contiguous 5m grid (a missing bar = flat at the previous close, volume 0 — as a live read would show no trade)
    g = pd.DataFrame(index=np.arange(t[0], t[-1] + M5, M5))
    g = g.join(k.set_index("open_time")[["o", "h", "l", "c", "vol", "qvol"]])
    g["c"] = g.c.ffill(); g["o"] = g.o.fillna(g.c); g["h"] = g.h.fillna(g.c); g["l"] = g.l.fillna(g.c); g[["vol", "qvol"]] = g[["vol", "qvol"]].fillna(0)
    T = g.index.values.astype(np.int64)
    O, Hh, L, C, V, QV = (g[c].values for c in ("o", "h", "l", "c", "vol", "qvol"))
    NM = norm_series(T, Hh, L, C, V, p)
    vol24 = pd.Series(QV).rolling(288, min_periods=1).sum().values
    rows = np.column_stack([T, O, Hh, L, C, V]).tolist()
    sl = set(int(x) for x in sl_T)
    out = []
    prev = None; seen = None; flagged_prev = False; judged_prev = False; pend = None
    i0 = int(np.searchsorted(T, t0 - M5)); i1 = int(np.searchsorted(T, t1))
    for i in range(max(i0, WIN), i1):          # bar i = the bar just closed; the pass runs at its close Tp = T[i] + 5m
        Tp = int(T[i]) + M5
        on_sl = Tp in sl
        if not (on_sl or flagged_prev):        # not read this pass: no flag, no WILLY judgement (the pass-end sweep drops a pending entry)
            prev = None; flagged_prev = False; judged_prev = False; pend = None
            continue
        nm = NM[i]
        ep = frenzy_walk(rows[i - WIN + 1:i + 1], float(nm), TH) if nm == nm and nm > 0 else None
        warm = judged_prev
        judged_prev = True
        if not frenzy_flagged(ep, TH):         # engine: _frenzy_flags.pop(pair) → no WILLY eval, the previous-flag spike is gone
            prev = None; flagged_prev = False; pend = None
            continue
        sp = int(ep["spike_ts"])
        new = frenzy_willy_new_flag(prev, seen, sp)
        late = max(0, (Tp - sp) // M5)
        if seen is None or sp > seen:
            seen = sp
        if pend is not None and pend["spike"] != sp:
            pend = None
        if new and pend is None:
            cold_skip = (not warm) and late > COLD
            nomiss = False
            if cold_skip:
                j_sp = int(np.searchsorted(T, sp - M5))           # the spike bar (open = spike close − 5m)
                nomiss = bool(Tp <= sp + WAIT and not any(C[j] < O[j] for j in range(j_sp, i)))
            if not cold_skip or nomiss:
                a0 = sp if nomiss else Tp
                pend = dict(spike=sp, armed=a0, exp=a0 + WAIT, nomiss=nomiss, cold=not warm, late=late, armed_pass=Tp)
        if pend is not None:
            if Tp > pend["exp"]:
                pend = None
            elif frenzy_willy_red(ep):
                out.append(dict(pair=p, te=Tp, spike=sp, armed=pend["armed"], armed_pass=pend["armed_pass"], nomiss=pend["nomiss"],
                                cold=pend["cold"], late_at_arm=pend["late"], wait_bars=(Tp - pend["armed"]) // M5,
                                vs_vwap=(round(ep["vs_vwap_pct"], 3) if ep.get("vs_vwap_pct") is not None else np.nan),
                                peak=ep["peak"], bar_close=ep["price"], vwap=ep["vwap"], hours=(Tp - sp) / H1, vol24=vol24[i],
                                vol_ok=bool(vol24[i] >= VMIN), on_sl=on_sl))
                pend = None
        prev = sp; flagged_prev = True
    return out


def shortlist():
    """SPLIT shortlist passes per pair: HT_UNIVERSE qualifiers (≤ 2026-12-08) + the same rule rebuilt on k5m_ext after."""
    Q, VAL, META = pd.read_pickle(os.path.join(R, "reports", "HT_UNIVERSE_2026-12-09_data", "qualifiers.pkl"))
    META = META.set_index("pair")
    ext = []
    for f in glob.glob(os.path.join(D, "k5m_ext", "*.csv")):
        s = os.path.basename(f)[:-4]
        if s not in META.index:
            continue
        k = bars(s)
        if k is None:
            continue
        k = k[k.open_time >= pd.Timestamp("2026-12-06").value // 10**6]
        if len(k) < 300:
            continue
        g = k.set_index("open_time").reindex(np.arange(k.open_time.iloc[0], k.open_time.iloc[-1] + M5, M5))
        o = g.o.values.astype(float)
        o_first = pd.Series(o).bfill().shift(287).values
        o_first = np.where(np.isnan(o_first), o[~np.isnan(o)][0], o_first)
        c = g.c.ffill().values
        hi = g.h.rolling(288, min_periods=1).max().values; lo = g.l.rolling(288, min_periods=1).min().values
        qv = g.qvol.fillna(0).rolling(288, min_periods=1).sum().values
        chg = (c / o_first - 1) * 100
        rng = np.where((lo > 0) & (hi >= lo), (hi / np.where(lo > 0, lo, 1) - 1) * 100, 0.0)
        Tt = g.index.values + M5
        ok = (np.maximum(np.abs(chg), rng) >= 15) & (qv >= VMIN) & (Tt > pd.Timestamp("2026-12-09").value // 10**6)
        if ok.any():
            ext.append(pd.DataFrame(dict(T=Tt[ok], pair=s, chg=chg[ok], rng=rng[ok], vol=qv[ok])))
    Q = pd.concat([Q[Q["T"] <= pd.Timestamp("2026-12-09").value // 10**6]] + ext, ignore_index=True)
    Q = Q[Q.pair.map(META.elig).fillna(False).astype(bool) & (Q["T"] >= Q.pair.map(META.onboard) + 90 * DAY)].copy()
    Q["move"] = np.maximum(Q.chg.abs(), Q.rng); Q["chgq"] = Q.chg.abs() < 15; Q["alpha"] = Q.pair.map(META.alpha).astype(bool)
    Q = Q.sort_values(["T", "chgq", "move"], ascending=[True, True, False])
    Q["rk_grp"] = Q.groupby(["T", "alpha"]).cumcount() + 1
    return Q[Q.rk_grp <= 25]


if __name__ == "__main__":
    t0 = int(pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2026-10-20").value // 10**6)
    t1 = int(pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2026-12-15").value // 10**6)
    S = shortlist()
    S = S[(S["T"] >= t0 - FLAG_MS) & (S["T"] <= t1)]
    S.to_pickle(os.path.join(D, "shortlist_split.pkl"))
    jobs = [(p, g["T"].values, t0, t1) for p, g in S.groupby("pair")]
    print(f"{len(jobs)} coins on the SPLIT shortlist {pd.to_datetime(t0, unit='ms')} → {pd.to_datetime(t1, unit='ms')}", flush=True)
    with Pool(9) as pool:
        res = pool.map(run, jobs, chunksize=4)
    G = pd.DataFrame([r for x in res for r in x])
    G.to_pickle(os.path.join(D, "g_signals.pkl"))
    print(f"G decisions {len(G)} · cold {int(G.cold.sum())} · nomiss {int(G.nomiss.sum())} · late re-arms (> 1.5 h after the spike) {int((G.hours > 1.5).sum())}")
