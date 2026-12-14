#!/usr/bin/env python3
"""HT backtest RE-AUDIT 2026-12-14 — the three open items of DL 701 / 713 (research only; no bot / config / service change).
(operator: "really re-audit the backtest, make sure ALL filters are correctly applied, including the recent crash filter")

Inputs (local):
  A   reports/HT_FILTER_THEORY_AUDIT_2026-11-28.csv BACKTEST rows — the 1,142 unfiltered WILLY-rebuild HT signals 2025-01 → 2026-11-17 priced at
      today's exit (the DL 655 / 701 set); today's stack = FS off · dip ≥ 0.7 · BURST off · one per coin · MARKET_CRASH (audit step ③, reproduced).
  G   reports/HT_BACKTEST_REAUDIT_2026-12-14_data/g_signals.pkl — the independent generator on the engine's own functions
      (scripts/HT_BACKTEST_REAUDIT_2026-12-14_gen.py), 2026-10-20 → 2026-12-14: every WILLY / HT red-bar decision, unfiltered.
  real every FRENZY_WILLY_HT fill in exports_archive (dedup opened_at[:19] · pair · direction, last export wins; 82 fills 10-23 → 12-14).
  journal  every WILLY / BLOCK row of the decisions exports (exports_archive/scalpars_decisions_*.csv) — what the live bot did at each setup.
  parity   reports/HT_FAILED_SPIKE_PARITY_2026-11-19.csv (live vs rebuild anchor / red row / episode for the 49 window fills).
Pricing: scripts/STATE_EXIT_2026-11-21_common.walk on 1m (today's HT exit +6 net maker / −4 / 24 h, stop first in a bar, 0.10 stop slip, taker /
  maker fees, real funding). Backtest side = HT_BLOCKERS_AUDIT one() (E = 1m open at the entry minute × 1.001). Real side re-priced from its
  BOOKED entry price and minute.
DCR at ONE size X = 0.75 × 0.24375 × 8 = 1.4625 % of the account per 1 % move (r_d = Σ net % × X / 100 by close day, every calendar day)."""
import glob, importlib, json, os, re, sys, warnings
from types import SimpleNamespace
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
C = importlib.import_module("STATE_EXIT_2026-11-21_common")
AU = importlib.import_module("HT_BLOCKERS_AUDIT_2026-11-27")
import services.market_crash as MC  # noqa: E402
from services.watch_filters import ht_burst_state  # noqa: E402

D = os.path.join(R, "reports", "HT_BACKTEST_REAUDIT_2026-12-14_data")
MIN, M5, HR, DAY = 60_000, 300_000, 3_600_000, 86_400_000
X = 0.75 * 0.24375 * 8
TP6 = pd.Timestamp("2026-11-21 21:09")            # DL 608 deploy: HT on its own +6 / −4 / 24 h exit (earlier fills booked on older exits)
LIVE0 = pd.Timestamp("2026-10-23").value // 10**6
BT_END = None
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(str(s))


def ms(x):
    return int(pd.Timestamp(str(x)[:19]).value // 10**6)


def stat_line(g, col="net"):
    if not len(g):
        return "0"
    x = g[col]
    return f"{len(g)} · {(x > 0).mean():.0%} · {x.mean():+.2f}"


def dcr(g, d0, d1, col="net", tcol="xt"):
    if not len(g):
        return 0.0, 0.0
    d = pd.to_datetime(g[tcol], unit="ms").dt.normalize()
    Dd = pd.date_range(pd.Timestamp(d0).normalize(), pd.Timestamp(d1).normalize())
    r = (g[col] * X / 100).groupby(d.values).sum().reindex(Dd).fillna(0)
    e = np.r_[1, (1 + r).cumprod()]
    return (e[-1] ** (1 / len(Dd)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100


def one_per_coin(g):
    keep, busy = [], {}
    for r in g.sort_values("te").itertuples():
        if r.te < busy.get(r.pair, -1):
            keep.append(False); continue
        keep.append(True); busy[r.pair] = r.xt
    return g.sort_values("te")[np.array(keep, bool)] if len(g) else g


# ───────────────────────────── crash state (DL 693) ─────────────────────────────
def crash_hours():
    """crash_hours.pkl (ENCORE_CRASH 12-09, vectorised, 0 mismatches vs services.market_crash.state) to its end, then
    services.market_crash.state per closed hour on 5m-built BTC / ETH 1h + BTC 1d (k5m_full + k5m_ext) to 2026-12-14."""
    H = pd.read_pickle(os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_data", "crash_hours.pkl")).sort_values("t")
    H["on"] = H.on.map({True: True, False: False})
    def k(p):
        a = pd.concat([pd.read_csv(f) for f in (os.path.join(R, "reports", "backtest_cache", "k5m_full", p + ".csv"),
                                                 os.path.join(R, "reports", "HT_UNIVERSE_2026-12-09_data", "k5m_add", p + ".csv"),
                                                 os.path.join(D, "k5m_ext", p + ".csv")) if os.path.exists(f)]
                      ).drop_duplicates("open_time", keep="last").sort_values("open_time")
        a["t"] = pd.to_datetime(a.open_time, unit="ms")
        return a.set_index("t")
    b, e = k("BTCUSDT"), k("ETHUSDT")
    agg = dict(o="first", h="max", l="min", c="last")
    b1 = b.resample("1h").agg(agg).dropna(); e1 = e.resample("1h").agg(agg).dropna()
    d1 = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "btc_1d_2023.pkl"))   # t, h, c (daily, 2023 →)
    d1 = d1.set_index(pd.to_datetime(d1.t, unit="ms"))[["h", "c"]].assign(o=lambda x: x.c, l=lambda x: x.c)
    bd = b.resample("1D").agg(agg).dropna()
    d1 = pd.concat([d1[d1.index < bd.index[0]], bd]).sort_index()[["o", "h", "l", "c"]]
    rows = lambda df: [[int(t.value // 10**6), float(r.o), float(r.h), float(r.l), float(r.c), 0.0] for t, r in df.iterrows()]
    B, E, Dd = rows(b1), rows(e1), rows(d1)
    bt, et, dt = np.array([x[0] for x in B]), np.array([x[0] for x in E]), np.array([x[0] for x in Dd])
    TH = type("TH", (), {MC.FIELDS[kk]: v for kk, v in MC.DEFAULTS.items()})()
    out = []
    start = int(pd.Timestamp("2026-11-25").value // 10**6)
    for now in range(start, int(b1.index[-1].value // 10**6) + HR, HR):
        ib, ie, idd = (int(np.searchsorted(x, now, "right")) for x in (bt, et, dt))
        o_, _, _ = MC.state(B[max(ib - 1000, 0):ib], E[max(ie - 60, 0):ie], Dd[max(idd - 400, 0):idd], now, TH)
        out.append(dict(t=now, on=o_))
    N = pd.DataFrame(out)
    ov = N.merge(H, on="t", suffixes=("_new", "_old"))
    ov = ov[ov.on_old.notna() & ov.on_new.notna()]
    say(f"crash state: 12-09 file to {pd.to_datetime(H.t.max(), unit='ms')} · recomputed hourly from 11-25 · overlap {len(ov)} h, agreement "
        f"{(ov.on_new.astype(bool) == ov.on_old.astype(bool)).mean():.1%} · ON hours after 12-09 {int((N[N.t > H.t.max()].on == True).sum())}")
    return pd.concat([H[H.t <= H.t.max()], N[N.t > H.t.max()]]).sort_values("t").reset_index(drop=True)


def crash_at(Hc, te):
    i = np.searchsorted(Hc.t.values, np.asarray(te, np.int64), side="right") - 1
    v = Hc.on.values[np.clip(i, 0, len(Hc) - 1)]
    return np.array([x is True or x == 1 for x in v])


# ───────────────────────────── loaders ─────────────────────────────
def load_real():
    fs = sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_*.csv")))
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
    d = d[(d.entry_strategy.astype(str) == "FRENZY_WILLY_HT") & (d.status.astype(str) == "CLOSED")].copy()
    d["k"] = d.opened_at.astype(str).str[:19]
    u = d.sort_values("k").groupby(["k", "pair", "direction"], as_index=False).last()
    u = u[~u.close_reason.astype(str).str.contains("MANUAL|OPERATOR", case=False)]
    u["te"] = [ms(x) for x in u.k]
    return u.sort_values("te").reset_index(drop=True)


def load_journal():
    L = []
    for f in sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_decisions_*.csv"))):
        try:
            x = pd.read_csv(f, low_memory=False, usecols=lambda c: c in ("t", "e", "pair", "gate", "reason", "price"))
        except Exception:
            continue
        L.append(x[x.e.isin(["WILLY", "BLOCK", "BLOCKED"])])
    j = pd.concat(L).drop_duplicates()
    j["ts"] = [ms(x) for x in j.t]
    return j.sort_values("ts").reset_index(drop=True)


def reprice_real(r):
    """today's exit re-walked on 1m from the BOOKED entry price, from the open minute."""
    te = int(r.te) // MIN * MIN; p = r.pair; E = float(r.entry_price)
    a = C.k1m(p, te - 6 * HR, te + DAY + MIN)
    if a is None:
        return dict(r6=np.nan, r6_why=None, r6_xt=np.nan, r6_fund=np.nan)
    g = C.grid(a, te - 6 * HR, te + DAY + MIN); i0 = int(np.searchsorted(g["t"], te)); end = min(i0 + 1440, len(g["t"]))
    ft, fr = C.funding(p); F = C.fund_cum(g["t"], g["o"], E, 1, ft, fr, te); tp, sl = AU.ht_px(E, 6.0, 4.0)
    w = C.walk(g, i0, end, E, 1, tp, sl, F, 0.10, C.TAKER, "price", 4.0)
    if w is None:
        return dict(r6=np.nan, r6_why=None, r6_xt=np.nan, r6_fund=np.nan)
    return dict(r6=float(w["net"]), r6_why=w["why"], r6_xt=int(g["t"][w["j"]]), r6_fund=float(w["fund"]), r6_cover=float(g["present"][i0:end].mean()))


def fetch_needed(pairs_times):
    """1m days (vision, 0 weight; fapi for the last days) + funding months for every (pair, te) to price."""
    need = {}
    for p, te in pairs_times:
        for ds in C.days_of(te - 6 * HR, te + DAY + MIN):
            need.setdefault(p, set()).add(ds)
    n = 0
    for p, days in need.items():
        for ds in sorted(days):
            n += C.fetch_kday(p, ds)
        C.fetch_funding(p, sorted({ds[:7] for ds in days}))
    return n


# ───────────────────────────── main ─────────────────────────────
def main():
    global BT_END
    say("# HT backtest re-audit — 2026-12-14 (research only)")
    A = pd.read_csv(os.path.join(R, "reports", "HT_FILTER_THEORY_AUDIT_2026-11-28.csv"), low_memory=False)
    A = A[A.cohort == "BACKTEST"].sort_values("te").reset_index(drop=True)
    A["FS"], A["BU"] = A.FS.astype(bool), A.BU.astype(bool); A["dipn"] = pd.to_numeric(A.dip, errors="coerce")
    BT_END = int(A.te.max())
    Hc = crash_hours()
    A["crash"] = crash_at(Hc, A.te.values)
    A["fguard"] = (A.f_min <= 15) & (A.f_rate >= 0.05)
    k1 = A[~A.FS & (A.dipn >= 0.7) & ~A.BU]; k2 = one_per_coin(k1); k3 = k2[~k2.crash.values]
    say(f"\n## 0 · Reproduction of the 12-09 audit (A = 1,142 rebuild signals)\ntoday's stack (audit step ③): {stat_line(k3)} · "
        f"w/o best 3 {k3.net.sort_values().iloc[:-3].mean():+.2f} · DCR at X {X:.4f} {dcr(k3, '2025-01-19', '2026-11-17')[0]:+.3f} %/day · max DD {dcr(k3, '2025-01-19', '2026-11-17')[1]:.0f} %")
    fg = k3[k3.fguard]
    k3f = k3[~k3.fguard]
    say(f"FUNDING GUARD (DL 566 — applies to HT since DL 663, NOT in the 12-09 gate table; proxy = next settled rate ≥ +0.05 % within 15 min): "
        f"blocks {stat_line(fg)} → stack {stat_line(k3f)}")

    real = load_real(); J = load_journal()
    fetch_needed([(r.pair, int(r.te)) for r in real.itertuples()])
    rp = pd.DataFrame([reprice_real(r) for r in real.itertuples()]); real = pd.concat([real.reset_index(drop=True), rp], axis=1)
    real["booked"] = pd.to_numeric(real.pnl_percentage, errors="coerce")
    real["era"] = np.where(pd.to_datetime(real.k) < TP6, "pre-TP6 (old exit)", "TP6 (today's exit)")
    real["xt_real"] = [ms(x) for x in real.closed_at]
    # today's filters on the REAL stamps (BATCH28 rules: FS vs-VWAP ≤ 0 · NEAR_HIGH dip < 0.7 · BURST zone · price cap 0.95) + crash at entry
    Hb = pd.read_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "ht_cohort.csv"), low_memory=False)
    Hb = Hb[Hb.src == "fill"]; Hb["k"] = Hb.op.astype(str).str[:19].str.replace(" ", "T")
    bmap = {(k, p): b for k, p, b in zip(Hb.k, Hb.pair, Hb.blk)}
    def blk_real(r):
        if (r.k, r.pair) in bmap:
            b = bmap[(r.k, r.pair)]
            return "" if pd.isna(b) else str(b)
        vs = pd.to_numeric(r.entry_frenzy_vs_vwap_pct, errors="coerce"); dp = pd.to_numeric(r.entry_frenzy_willy_dip_pct, errors="coerce")
        pv = pd.to_numeric(getattr(r, "entry_frenzy_pre_vol15_dec", np.nan), errors="coerce"); cl = pd.to_numeric(getattr(r, "entry_frenzy_cloc15", np.nan), errors="coerce")
        return ("FAILED_SPIKE" if vs == vs and vs <= 0 else "NEAR_HIGH" if dp == dp and dp < 0.7 else
                "BURST" if (pv == pv and cl == cl and ht_burst_state(pv, cl) == "zone") else "")
    real["blk"] = [blk_real(r) for r in real.itertuples()]
    real["crash"] = crash_at(Hc, real.te.values)
    real["kept"] = (real.blk == "") & ~real.crash
    real.drop(columns=[c for c in real.columns if c.startswith("Unnamed")]).to_csv(os.path.join(D, "real_fills.csv"), index=False)
    say(f"\nreal HT fills: {len(real)} ({pd.to_datetime(real.te.min(), unit='ms'):%m-%d} → {pd.to_datetime(real.te.max(), unit='ms'):%m-%d}) · "
        f"inside the backtest window (≤ 11-17 12:45) {int((real.te <= BT_END).sum())} · after {int((real.te > BT_END).sum())} · kept by today's filters {int(real.kept.sum())}")
    say(f"real, today's filters, re-priced at today's exit from the booked entry: {stat_line(real[real.kept], 'r6')} (booked {stat_line(real[real.kept], 'booked')})")

    # G — generator
    G = pd.read_pickle(os.path.join(D, "g_signals.pkl")).sort_values("te").reset_index(drop=True)
    G["wait_bars"] = (G.te - G.armed) // M5          # the engine's _wb (bars from arming to the red bar's close)
    say(f"\nG (independent generator, engine functions): {len(G)} red-bar decisions {pd.to_datetime(G.te.min(), unit='ms'):%m-%d} → {pd.to_datetime(G.te.max(), unit='ms'):%m-%d}")
    # turnover route: the live journal's R at that red bar (±6 min) when the bot judged it; else 24 h $ vol ÷ (supply × price), supply from stamps
    rj = J[J.gate.isin(["FRENZY_WILLY_TURNOVER", "FRENZY_WILLY_HT_TAKEN", "WILLY_PLAIN_OFF", "FRENZY_WILLY_TURNOVER_UNREAD"]) & (J.e == "WILLY")].copy()
    rj["R"] = rj.reason.astype(str).str.extract(r"R=([0-9.]+)")[0].astype(float)
    sup = {}
    fs = sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_*.csv")))
    o = pd.concat([pd.read_csv(f, low_memory=False, usecols=lambda c: c in ("pair", "entry_mcap_usd", "entry_price")) for f in fs])
    o = o[(pd.to_numeric(o.entry_mcap_usd, errors="coerce") > 0) & (pd.to_numeric(o.entry_price, errors="coerce") > 0)]
    for p, g in o.groupby("pair"):
        sup[p] = float((g.entry_mcap_usd.astype(float) / g.entry_price.astype(float)).median())
    def route(r):
        x = rj[(rj.pair == r.pair) & ((rj.ts - r.te).abs() <= 6 * MIN) & rj.R.notna()]
        if len(x):
            return float(x.R.iloc[0]), "journal"
        if r.pair in sup and sup[r.pair] > 0:
            return r.vol24 / (sup[r.pair] * r.bar_close), "est"
        return np.nan, "none"
    rr = [route(r) for r in G.itertuples()]
    G["R"], G["Rsrc"] = [x[0] for x in rr], [x[1] for x in rr]
    G["ht"] = G.R >= 1.0
    say(f"turnover R for G: journal {int((G.Rsrc == 'journal').sum())} · stamp estimate {int((G.Rsrc == 'est').sum())} · unknown {int((G.Rsrc == 'none').sum())} "
        f"(unknown = no cap anywhere → NOT HT: the live bot refuses an unreadable turnover — FRENZY_WILLY_TURNOVER_UNREAD; sensitivity below)")
    G["R_unknown"] = G.Rsrc == "none"
    fetch_needed([(r.pair, int(r.te)) for r in G.itertuples()])
    pr = []
    for r in G.itertuples():
        b = AU.one(dict(pair=r.pair, te=int(r.te), H=float(r.peak))) or {}
        pr.append(b)
    P_ = pd.DataFrame(pr)
    G = pd.concat([G, P_[["live", "E", "dip", "pre_vol", "cloc", "burst", "net", "why", "xt", "cover"]]], axis=1)
    G["FS"] = G.vs_vwap <= 0
    G["NH"] = G.dip < 0.7
    G["BU"] = G.burst == "zone"
    G["CAP"] = (G.live / G.bar_close - 1) * 100 > 0.95 + 1e-9
    G["crash"] = crash_at(Hc, G.te.values)
    G["VOL"] = G.nomiss & ~G.vol_ok
    # funding guard proxy: the next settlement within 15 min of the entry, settled rate ≥ +0.05 %
    fgl = []
    for r in G.itertuples():
        ft, fr = C.funding(r.pair); j = np.searchsorted(ft, r.te, side="right")
        fgl.append(bool(j < len(ft) and ft[j] - r.te <= 15 * MIN and fr[j] * 100 >= 0.05))
    G["FG"] = fgl
    G["filt_keep"] = G.ht & ~G.FS & ~G.NH & ~G.BU & ~G.CAP & ~G.VOL & ~G.FG & G.net.notna()
    G.to_pickle(os.path.join(D, "g_priced.pkl"))

    # ═════════════ G vs the rebuild over the overlap ═════════════
    ov0, ov1 = int(pd.Timestamp("2026-10-23").value // 10**6), BT_END
    Ao = A[(A.te >= ov0) & (A.te <= ov1)]; Go = G[(G.te >= ov0) & (G.te <= ov1)]
    def has(df, p, t, w=15):
        return bool(((df.pair == p) & ((df.te - t).abs() <= w * MIN)).any())
    Ao_in = np.array([has(Go, r.pair, r.te) for r in Ao.itertuples()])
    Go_in = np.array([has(Ao, r.pair, r.te) for r in Go.itertuples()])
    say("\n## 1 · Is G a faithful rebuild? (10-23 → 11-17, the overlap with the 1,142 file)")
    say(f"rebuild HT signals {len(Ao)} · found by G (pair ± 15 min) {int(Ao_in.sum())} ({Ao_in.mean():.0%}) · G HT-routed decisions {int(Go.ht.sum())} · "
        f"of them in the rebuild {int(Go_in[Go.ht.values].sum())} ({Go_in[Go.ht.values].mean():.0%})")
    k3o = k3[(k3.te >= ov0)]
    k3o_in = np.array([has(Go, r.pair, r.te) for r in k3o.itertuples()])
    say(f"rebuild today's-stack kept signals in the overlap {len(k3o)} · in G {int(k3o_in.sum())}")
    gk = one_per_coin(Go[Go.filt_keep]); gk = gk[~gk.crash.values]
    say(f"same weeks, today's stack — rebuild {stat_line(k3o)} vs G {stat_line(gk)}")
    mA = [(r, A[(A.pair == r.pair) & ((A.te - r.te).abs() <= 15 * MIN)]) for r in Go.itertuples()]
    mA = [(r, a.iloc[0]) for r, a in mA if len(a)]
    say(f"on the {len(mA)} shared signals G = rebuild: FAILED_SPIKE {np.mean([bool(r.FS) == bool(a.FS) for r, a in mA]):.0%} · NEAR_HIGH "
        f"{np.mean([(r.dip < 0.7) == (float(a.dip) < 0.7) for r, a in mA]):.0%} · BURST {np.mean([bool(r.BU) == bool(a.BU) for r, a in mA]):.0%} · "
        f"net within 0.05 pt {np.mean([abs(r.net - a.net) <= 0.05 for r, a in mA]):.0%}")
    gu = Go[Go.R_unknown & ~Go.FS & ~Go.NH & ~Go.BU & Go.net.notna() & ~Go.crash]
    say(f"sensitivity — G decisions with NO cap anywhere (not in the rebuild either; would be TURNOVER_UNREAD live): {stat_line(gu)}")

    # ═════════════ ITEM 1 — recall gap ═════════════
    Wr = real[real.te <= BT_END].copy()
    def nearest(df, p, t, col="net"):
        c = df[(df.pair == p)]
        if not len(c):
            return np.nan, np.nan
        j = (c.te - t).abs().values.argmin()
        return (c.te.values[j] - t) / MIN, c[col].values[j]
    Wr["inA"] = [has(A, r.pair, r.te) for r in Wr.itertuples()]
    Wr["inG"] = [has(G, r.pair, r.te) for r in Wr.itertuples()]
    PA = pd.read_csv(os.path.join(R, "reports", "HT_FAILED_SPIKE_PARITY_2026-11-19.csv")); PA["k"] = PA.opened.str[:19]
    pm = PA.set_index(["k", "pair"])
    rows = []
    for r in Wr.itertuples():
        dA, nA = nearest(A, r.pair, r.te); hrs = float(r.entry_frenzy_hours) if pd.notna(r.entry_frenzy_hours) else np.nan
        jj = J[(J.pair == r.pair) & (J.ts >= r.te - 3 * HR) & (J.ts <= r.te + MIN)]
        arm = jj[jj.gate == "FRENZY_WILLY_ARMED_A"]
        arm_t = int(arm.ts.iloc[-1]) if len(arm) else None
        between = jj[(jj.ts >= (arm_t or r.te) - MIN)] if arm_t else jj
        delay = set(between.gate) & {"FRENZY_WILLY_MAX_SLOTS", "FRENZY_WILLY_TURNOVER_UNREAD", "FRENZY_WILLY_HT_MAX_SLOTS", "FRENZY_WILLY_PAIR_HELD"}
        pr_ = pm.loc[(r.k, r.pair)] if (r.k, r.pair) in pm.index else None
        if r.inA:
            why = "matched"
        elif pr_ is not None and str(pr_.dec_rebuild) == "NO_EPISODE":
            why = "C · rebuild normal-hour model sees no episode on that bar"
        elif hrs == hrs and hrs > 1.5:
            why = "B · late re-arm: the episode's spike re-anchored ≥ 1 bar later → a 'new flag' A hours after the spike"
        elif delay and dA == dA and -120 <= dA < 0:
            why = "A · same setup, live entry delayed by " + "/".join(sorted(x.replace("FRENZY_WILLY_", "") for x in delay)) + " (twin at an earlier red bar)"
        else:
            why = "D · different episode anchor (live joined the read late / anchored a newer spike)"
        rows.append(dict(pair=r.pair, opened=r.k, why=why, inG=r.inG, dA_min=dA, bt_net_nearest=nA, hours=hrs, booked=r.booked, r6=r.r6, kept=r.kept, blk=r.blk))
    U = pd.DataFrame(rows); U.to_csv(os.path.join(D, "item1_window_fills.csv"), index=False)
    say("\n## 2 · ITEM 1 — recall: real HT fills 10-23 → 11-17 (49) vs the 1,142 rebuild (pair ± 15 min)")
    say(f"matched {int(U.why.eq('matched').sum())} · unmatched {int((U.why != 'matched').sum())} · unmatched at today's exit (re-priced) {U[U.why != 'matched'].r6.mean():+.2f}")
    T1 = U[U.why != "matched"].groupby("why").agg(N=("pair", "size"), avg_r6=("r6", "mean"), kept_today=("kept", "sum"),
                                                     kept_avg=("r6", lambda s: s[U.loc[s.index, "kept"]].mean()), in_G=("inG", "sum"),
                                                     nearest_bt=("bt_net_nearest", "mean")).reset_index()
    say(C.md(T1))
    kk = U[U.kept]
    say(f"today's filters keep {len(kk)} of the 49: matched {int(kk.why.eq('matched').sum())} ({kk[kk.why == 'matched'].r6.mean():+.2f}) · unmatched "
        f"{int((kk.why != 'matched').sum())} ({kk[kk.why != 'matched'].r6.mean():+.2f}) → recall of KEPT fills {kk.why.eq('matched').mean():.0%}")
    say(f"G reproduces {int(U.inG.sum())} of 49 window fills ({U.inG.mean():.0%}); of the 13 the rebuild misses G finds {int(U[U.why != 'matched'].inG.sum())}")
    # late re-arms in the backtest itself (the mechanism is coded)
    B = pd.read_csv(os.path.join(R, "reports", "BASELINE_TRADES_WILLY_HT_2026-11-18.csv")); Bh = B[B.sleeve == "FRENZY_WILLY_HT"]
    lateB = ((Bh.entry_ms - Bh.spike_ms) / HR > 1.5)
    say(f"the mechanism is in the backtest too: rebuild HT entries > 1.5 h after the spike {int(lateB.sum())} of {len(Bh)} ({lateB.mean():.0%}); "
        f"G {int((G.hours > 1.5).sum())} of {len(G)} ({(G.hours > 1.5).mean():.0%}); real {int((real.entry_frenzy_hours.astype(float) > 1.5).sum())} of {len(real)} "
        f"({(real.entry_frenzy_hours.astype(float) > 1.5).mean():.0%})")
    for lab, g in (("late re-arms (> 1.5 h)", G[G.hours > 1.5]), ("on-time (≤ 1.5 h)", G[G.hours <= 1.5])):
        gg = g[g.filt_keep & ~g.crash]
        say(f"   G today's-filter kept, {lab}: {stat_line(gg)}")
    rl = real[real.kept]; rl_late = rl.entry_frenzy_hours.astype(float) > 1.5
    say(f"   real today's-filter kept: late {stat_line(rl[rl_late], 'r6')} · on-time {stat_line(rl[~rl_late], 'r6')}")

    # reverse — backtest kept signals live did not take
    say("\n### 2b · reverse: backtest kept signals the live bot did not take")
    real_t = real[["pair", "te"]]
    def taken(p, t, w=15):
        return bool(((real_t.pair == p) & ((real_t.te - t).abs() <= w * MIN)).any())
    def jwhy(p, t):
        x = J[(J.pair == p) & (J.ts >= t - 70 * MIN) & (J.ts <= t + 6 * MIN)]
        g = list(dict.fromkeys(x.gate.astype(str)))
        if not len(x):
            return "no journal row (coin not read live / old Alpha block)"
        pri = ["FRENZY_WILLY_HT_TAKEN", "FRENZY_WILLY_HT_DISLOC", "FRENZY_WILLY_DISLOC", "FRENZY_WILLY_HT_OPEN_REFUSED", "WILLY_PLAIN_OFF",
               "FRENZY_WILLY_HT_BLOCK_WILLY_FAILED_SPIKE", "FRENZY_WILLY_HT_BLOCK_WILLY_HT_NEAR_HIGH", "FRENZY_WILLY_HT_BLOCK_WILLY_HT_BURST_REJECTION",
               "FRENZY_WILLY_HT_MAX_SLOTS", "FRENZY_WILLY_MAX_SLOTS", "FRENZY_WILLY_PAIR_HELD", "FRENZY_WILLY_TURNOVER_UNREAD", "FRENZY_WILLY_RED_EXPIRED",
               "FRENZY_WILLY_A_NOMISS_MISSED", "FRENZY_WILLY_ARMED_A", "FRENZY_WILLY_TURNOVER"]
        for q in pri:
            if q in g:
                return q.replace("FRENZY_WILLY_", "")
        return "+".join(g)[:60]
    W0 = k3[k3.te >= LIVE0].copy(); W0["taken"] = [taken(r.pair, r.te) for r in W0.itertuples()]
    W0["jwhy"] = [jwhy(r.pair, r.te) for r in W0.itertuples()]
    say(f"rebuild window 10-23 → 11-17: kept {len(W0)} · taken {stat_line(W0[W0.taken])} · not taken {stat_line(W0[~W0.taken])}")
    say(C.md(W0[~W0.taken].groupby("jwhy").agg(N=("pair", "size"), avg=("net", "mean")).reset_index()))
    Gx = G[G.te > BT_END]; gk2 = one_per_coin(Gx[Gx.filt_keep]); gk2 = gk2[~gk2.crash.values].copy()
    gk2["taken"] = [taken(r.pair, r.te) for r in gk2.itertuples()]; gk2["jwhy"] = [jwhy(r.pair, r.te) for r in gk2.itertuples()]
    say(f"G extension 11-17 → 12-14: kept {len(gk2)} · taken {stat_line(gk2[gk2.taken])} · not taken {stat_line(gk2[~gk2.taken])}")
    say(C.md(gk2[~gk2.taken].groupby("jwhy").agg(N=("pair", "size"), avg=("net", "mean")).reset_index()))
    def jtxt(p, t):
        x = J[(J.pair == p) & (J.ts >= t - 70 * MIN) & (J.ts <= t + 6 * MIN) & (J.e == "WILLY")]
        return " | ".join(f"{pd.to_datetime(a, unit='ms'):%H:%M} {g.replace('FRENZY_WILLY_', '')} {str(rs)[:70] if pd.notna(rs) else ''}" for a, g, rs in zip(x.ts, x.gate, x.reason))
    nt = gk2[~gk2.taken].copy(); nt["journal"] = [jtxt(r.pair, r.te) for r in nt.itertuples()]
    nt["te_s"] = pd.to_datetime(nt.te, unit="ms").dt.strftime("%m-%d %H:%M")
    say(C.md(nt[["pair", "te_s", "jwhy", "vs_vwap", "dip", "hours", "net", "journal"]]))
    allw = pd.concat([W0.assign(src="rebuild"), gk2.assign(src="G")])
    say(f"both windows: taken {stat_line(allw[allw.taken])} vs not taken {stat_line(allw[~allw.taken])}")
    gk2.to_csv(os.path.join(D, "g_kept_ext.csv"), index=False); W0.to_csv(os.path.join(D, "rebuild_kept_window.csv"), index=False)

    # ═════════════ ITEM 2 — price gaps on matched fills ═════════════
    say("\n## 3 · ITEM 2 — price gaps on matched fills (real vs its backtest twin)")
    M = []
    for r in real.itertuples():
        src, df = ("rebuild", A) if r.te <= BT_END else ("G", G[G.ht])
        c = df[(df.pair == r.pair) & ((df.te - r.te).abs() <= 15 * MIN)]
        if not len(c):
            continue
        b = c.iloc[(c.te - r.te).abs().values.argmin()]
        M.append(dict(src=src, pair=r.pair, opened=r.k, era=r.era, kept=r.kept, dt_min=(r.te - b.te) / MIN,
                      dE_pct=(float(r.entry_price) / float(b.E) - 1) * 100 if pd.notna(b.get("E")) else np.nan,
                      booked=r.booked, real_reason=r.close_reason, r6=r.r6, r6_why=r.r6_why, bt=b.net, bt_why=b.why,
                      dx_min=(r.r6_xt - b.xt) / MIN if pd.notna(r.r6_xt) and pd.notna(b.xt) else np.nan, fund=r.r6_fund))
    M = pd.DataFrame(M)
    M["gap_booked"] = M.booked - M.bt; M["gap_same_exit"] = M.r6 - M.bt
    def cls(x):
        out = []
        if abs(x.gap_booked) > 1 and abs(x.gap_same_exit) <= 1:
            out.append("exit era (booked on an older WILLY exit; same exit → gap ≤ 1)")
        if abs(x.gap_same_exit) > 1:
            if x.r6_why != x.bt_why:
                out.append(f"outcome flip on the same exit ({x.r6_why} vs {x.bt_why}) — entry {x.dE_pct:+.2f} % / {x.dt_min:+.0f} min")
            else:
                out.append(f"same outcome, size of move differs (entry {x.dE_pct:+.2f} %)")
        return " · ".join(out) if out else "≤ 1 pt"
    M["class"] = [cls(x) for x in M.itertuples()]
    M.to_csv(os.path.join(D, "item2_matched.csv"), index=False)
    for src in ("rebuild", "G"):
        m = M[M.src == src]
        if not len(m):
            continue
        say(f"\n**{src} twins** — matched {len(m)}: booked {m.booked.mean():+.2f} · real re-priced at today's exit {m.r6.mean():+.2f} · backtest {m.bt.mean():+.2f} · "
            f"|gap| ≤ 0.5 on the same exit {(m.gap_same_exit.abs() <= 0.5).mean():.0%} · same outcome {(m.r6_why == m.bt_why).mean():.0%} · entry Δ median "
            f"{m.dE_pct.median():+.2f} % (p90 |Δ| {m.dE_pct.abs().quantile(.9):.2f}) · minute Δ median {m.dt_min.median():+.1f}")
        mk = m[m.kept]
        say(f"   kept by today's filters {len(mk)}: real re-priced {mk.r6.mean():+.2f} vs backtest {mk.bt.mean():+.2f} (booked {mk.booked.mean():+.2f})")
        T2 = m.groupby("class").agg(N=("pair", "size"), booked=("booked", "mean"), real_same_exit=("r6", "mean"), backtest=("bt", "mean")).reset_index()
        say(C.md(T2))
        say(C.md(m.groupby("era").agg(N=("pair", "size"), booked=("booked", "mean"), real_same_exit=("r6", "mean"), backtest=("bt", "mean"),
                                      gap_booked=("gap_booked", "mean"), gap_same_exit=("gap_same_exit", "mean")).reset_index()))

    # ═════════════ ITEM 3 — new fills + the extended backtest ═════════════
    say("\n## 4 · ITEM 3 — fills since the backtest end and since 12-09")
    for lab, t0 in (("since 11-17 (backtest end)", BT_END), ("since 12-09", ms("2026-12-09"))):
        rr_ = real[real.te > t0].copy()
        rr_["inG"] = [has(G[G.ht], r.pair, r.te) for r in rr_.itertuples()]
        rr_["inG_any"] = [has(G, r.pair, r.te, 120) for r in rr_.itertuples()]
        mm = M[(M.src == "G") & M.opened.isin(rr_.k)]
        say(f"{lab}: {len(rr_)} real fills · G twin ± 15 min {int(rr_.inG.sum())} ({rr_.inG.mean():.0%}) · same outcome on the same exit "
            f"{(mm.r6_why == mm.bt_why).mean():.0%} of {len(mm)} · real re-priced {mm.r6.mean():+.2f} vs G {mm.bt.mean():+.2f}")
        if lab.startswith("since 12-09"):
            t = rr_[["pair", "k", "booked", "r6", "r6_why", "kept", "blk", "inG", "inG_any", "entry_frenzy_hours"]].merge(
                mm[["opened", "bt", "bt_why", "dE_pct", "dt_min"]], left_on="k", right_on="opened", how="left").drop(columns="opened")
            say(C.md(t))
        miss = rr_[~rr_.inG]
        if len(miss):
            say(f"   no G twin: " + " · ".join(f"{r.pair} {r.k[5:16]} (h {float(r.entry_frenzy_hours):.1f}, kept {r.kept}, re-priced {r.r6:+.2f})" for r in miss.itertuples()))
    # the extended backtest on today's stack
    say("\n### the backtest extended with G (11-17 → 12-14) on today's stack")
    gk_e = one_per_coin(Gx[Gx.filt_keep]); gk_e = gk_e[~gk_e.crash.values]
    rk_e = real[(real.te > BT_END) & real.kept]
    d0, d1 = "2026-11-18", "2026-12-14"
    say(f"G today's stack {stat_line(gk_e)} · DCR {dcr(gk_e, d0, d1)[0]:+.3f} %/day · real kept fills {stat_line(rk_e, 'r6')} · DCR {dcr(rk_e, d0, d1, 'r6', 'r6_xt')[0]:+.3f} %/day")
    say(f"G blocked by: FS {int((Gx.ht & Gx.FS).sum())} · NEAR_HIGH {int((Gx.ht & ~Gx.FS & Gx.NH).sum())} · BURST {int((Gx.ht & ~Gx.FS & ~Gx.NH & Gx.BU).sum())} · "
        f"price cap {int((Gx.ht & ~Gx.FS & ~Gx.NH & ~Gx.BU & Gx.CAP).sum())} · funding guard {int((Gx.ht & ~Gx.FS & ~Gx.NH & ~Gx.BU & ~Gx.CAP & Gx.FG).sum())} · "
        f"crash {int((Gx.filt_keep & Gx.crash).sum())} · R < 1 (plain WILLY) {int((~Gx.ht).sum())}")
    # whole-window combined: rebuild to 11-17 + G after
    comb = pd.concat([k3[["pair", "te", "xt", "net", "half"]], gk_e[["pair", "te", "xt", "net"]].assign(half="2026-H2")]).sort_values("te")
    dd = dcr(comb, "2025-01-19", "2026-12-14")
    hs = " · ".join(f"{h} {len(x)}·{x.net.mean():+.2f}" for h, x in comb.groupby("half"))
    say(f"2-year + extension (rebuild ≤ 11-17, G after): {stat_line(comb)} · w/o best 3 {comb.net.sort_values().iloc[:-3].mean():+.2f} · DCR {dd[0]:+.3f} %/day · "
        f"max DD {dd[1]:.0f} % [{hs}]")
    open(os.path.join(D, "run_output.txt"), "w").write("\n".join(OUT))


if __name__ == "__main__":
    main()
