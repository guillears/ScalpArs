#!/usr/bin/env python3
"""👁 Scout — FB_CONFIRM watch line (pre-registered 2026-10-30, DECISION_LOG 417; OBSERVE ONLY — never changes config, no bot API; public 5m klines only).

QUESTION   Would FLATBASE_SHORT do better entering after a 4-hour close below the signal price, instead of at the signal? Operator 10-30: the trades go negative a lot first. Theory: if the coin cannot even
           close below where we wanted to short it, the drop has not started.
RULE       From each real fill (signal price E = its entry price, time te): at each UTC 4-hour candle close within 24 h after te, first close < E → shadow short at the next 5m open. None → NO TRADE. Same exit as live: stop
           first on a bar touching both, stop gross +10 % → net −10.09 (a gap books the open), TP gross −5 % → net +4.94 (the live booked values), else market at 72 h after te. No funding (paper rows carry none).
EVIDENCE   (in-sample, NEVER counted) B25 16 signals re-priced at +5 / −10: before 16 · 62 % · −0.62 %, real-account daily compound −0.43 → after 12 finished · 92 % · +3.75 %, +1.19, gross targets (at the net constants −0.70 → +3.69) (3 skipped, 1 unresolved); it removes 5 of the 6 stops. Only 3 of the
           16 really ran on +5 / −10. AGAINST: 2026 backtest 535 → 461 · +1.25 → +1.30 %/trade, total +670 → +601 pts, median hold 4.4 → 7.3 h. Found on these same fills → observe only.
COHORT     CLOSED FLATBASE_SHORT fills from the orders exports (export_glob: Downloads + exports_archive/), dedup (opened_at[:19], pair) — CLOSED beats OPEN, newest export wins; operator-closed out (scout_gatekit). COUNTED: opened ≥ the DECISION_LOG 417
           commit + 10 min (forward only). A fill is priced once its shadow is decided: skipped, TP, stop or 72 h; undecided → PENDING (holds the freeze). No klines → UNPRICED (holds the freeze).
FROZEN BAR (operator's aim: well above breakeven, same style as DL 416), read per SIGNAL, a skip counts 0 %: at the first prefix (by open time) of N ≥ 15 priced signals on ≥ 8 UTC days, decided ONCE, Δ = shadow − booked: ① mean Δ ≤ 0 → RETIRED; ② ENTRY CANDIDATE (operator decides; never
           automatic) iff mean Δ ≥ +0.50 %/signal ∧ shadow mean > 0 ∧ day-clustered bootstrap P(mean Δ > 0) ≥ 0.90 (4,000 resamples, seed 7) ∧ no single signal ≥ 50 % of the positive Σ Δ; ③ else KEEP OBSERVING. Deferred until the newest export was downloaded ≥ the prefix end + 72 h (a long-held fill
           could be missing). The read shows before → after with the daily compound return. observe_registry pins today's exit (a change → ⚠ STALE). A candidate ships only after the 30–50 % in-sample haircut, real-sizing daily compound, leave-one-out and a pre-committed revert.
✅ SHIPPED   2026-11-02, DECISION_LOG 428 (operator: "ship FB_CONFIRM with the revert gate" — DECLARED OVERRIDE at 4 of 15 signals): the engine
           (flatbase_confirm_hours 24) now opens every TRADE-routed S4 signal only at the first 4-h close below the S4 close within 24 h, else
           SKIPPED. The observe line above CLOSES at the DL 428 commit + 10 min (after it the real fills are already confirmed — a shadow would
           confirm twice); its frozen bar no longer decides. Fills from then on feed the REVERT GATE:
🔒 REVERT   the first 8 CLOSED confirmed fills (opened ≥ the DL 428 commit + 10 min, by open time, operator-closed out), decided ONCE: avg booked
           % < 0 OR ≥ 3 of them stopped (close_reason STOP_LOSS / BACKSTOP*) → REVERT (operator sets flatbase_confirm_hours 0 — waits already
           running finish on their own 24 h clock; never automatic) ·
           else KEEP. 3 stops among the first 8 decide early (no later fill can undo them). Deferred until the newest export is ≥ the 8th fill +
           72 h (an earlier-opened fill could still be open). Side line (no verdict): every SKIPPED episode (decisions export, e=FLATBASE
           SKIPPED) priced as if entered at its S4 close (next 5m open, +5 / −10, 72 h) = what the confirm gave up.
🏦 BANK-TYPE (DECISION_LOG 429, operator 2026-11-02: "keep any close below and track BANK-type trades"): every confirmed fill split by DEPTH =
           how far its confirm close sits below the S4 close, % (the ledger's OPENED price = the confirm close since DL 428; S4 close = the order's
           entry_frenzy_vwap × (1 + entry_frenzy_vs_vwap_pct / 100); joined on pair + spike). SHALLOW = depth < 1 % (BANK 10-26: 0.81 %, −10.09 —
           the registration, never counted). 🔒 frozen read, once, at the first 10 shallow fills: shallow avg < 0 ∧ shallow avg < the deep side's
           avg (deep N ≥ 5; fewer → the read waits) → 1 % MARGIN CANDIDATE (operator decides; never automatic) · else KEEP "any close below".
           Scored only when the ledger's OPENED reason names FB_CONFIRM and depth > 0.001 % (an S4-priced row — a revert to 0, a recovered
           order — is "not a confirm entry"); no ledger row → unscored.
📈 RE-SIZE  (operator 2026-11-02: "if FB_CONFIRM performs well, the re-sizing is next") a frozen KEEP opens the DL 363 ladder step
           0.2 → 0.5 invest for the operator (confirmed fills only, real-path DCR before → after, flatbase_max_open re-decided).
🎯 TP6      (DECISION_LOG 604, observe) FB_TP6_SHADOW: every new real fill walked at TP +6 vs +5 (real fill price); frozen ship read at
           ≥ 30 fills on ≥ 15 windows: one-sided 95 % window bootstrap P(Δ > 0) ∧ mean Δ without the best 5 % > 0 → SHIP CANDIDATE (operator).
🔁 RE-BASE  (DECISION_LOG 656, 2026-11-27, operator "re-base the three") every walk of TODAY's exit in this file — TP6 (fresh key
           FB_TP6_SHADOW@656), the FB_FUNDING_STOP gate (per era: price TP before the DL 653 deploy, net TP from it), the HH / NB / FA gates,
           the skipped side line and the M1 shadow — prices TP +5 net of the funding paid / the live stop (today(): price-only since DL 685) / 72 h with REAL funding
           (scout_fb_net_tp_653.walk_fill, 5m). None of those reads had frozen. The closed FB_CONFIRM observe line and the frozen REVERT
           gate stay on the exit they were decided on (history).
STATE      reports/SCOUT_FB_CONFIRM.json (gitignored; the revert verdict under key FLATBASE_SHORT_REVERT).
Usage: venv/bin/python -I scripts/scout_flatbase_confirm_watch.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
import export_glob as _EG          # noqa: E402  (Downloads + exports_archive/, DL 409)
import scout_gatekit as _GK        # noqa: E402  (operator-closed fills out · the DL commit time)
import scout_b1h_negflank as NF    # noqa: E402  (state I/O)
import scout_long_stop4 as LS      # noqa: E402  (budgeted, cached public fapi klines)

DL = 417
DL_SHIP = 428                       # ✅ FB_CONFIRM shipped (engine flatbase_confirm_hours) — closes the observe line, opens the revert gate
SLEEVE = "FLATBASE_SHORT"
REVERT_KEY, REVERT_N, REVERT_STOPS = "FLATBASE_SHORT_REVERT", 8, 3
RESIZE_FROM, RESIZE_TO = 0.2, 0.5   # 📈 a KEEP opens the DL 363 ladder step (operator 2026-11-02) — never automatic
BANK_KEY, BANK_DEPTH, BANK_N, BANK_DEEP_MIN = "FLATBASE_SHORT_BANK1", 1.0, 10, 5   # 🏦 (DECISION_LOG 429) shallow = confirm close < 1 % below S4
BANK_EPS = 1e-3                     # depth ≤ this = an S4-priced ledger row (a revert to 0, a recovered order) — never a confirm entry
STOP_REASONS = ("STOP_LOSS", "BACKSTOP_STOP", "BACKSTOP")
CONFIRM_H, MAX_H = 24, 72
STOP_GROSS, TP_GROSS = 10.0, 5.0
STOP_NET, TP_NET, TIME_FEE = -10.09, 4.94, 0.09
N_MIN, DAYS_MIN = 15, 8
D_MIN, P_MIN, SHARE_MAX = 0.50, 0.90, 0.50
BOOT_N, BOOT_SEED = 4000, 7
WAIT_MIN = MAX_H * 60
M5, H4, HOUR = 300_000, 14_400_000, 3_600_000
PAGE_BARS = 900                    # 75 h of 5m bars
_ROOT = os.path.dirname(_D)
STATE = os.path.join(_ROOT, "reports", "SCOUT_FB_CONFIRM.json")
CACHE = os.path.join(_ROOT, "reports", "backtest_cache", "scout_fb_confirm")
EXPORT_GLOB = os.path.expanduser("~/Downloads/scalpars_orders_paper_*.csv")
COLS = ("opened_at", "closed_at", "pair", "direction", "entry_strategy", "status", "entry_price", "pnl_percentage", "pnl", "close_reason",
        "entry_frenzy_spike_at", "entry_frenzy_vwap", "entry_frenzy_vs_vwap_pct",   # 🏦 (429) the S4 close = vwap × (1 + vs_vwap %)
        "exit_price", "funding_fee_usd", "quantity",   # 💸 (607) the funding-fired stop read
        "entry_funding_rate")                          # 🔧 (723) FUNDING_ABOVE_BASE on today's stack (BANK-TYPE / M1)
CANDIDATE = "ENTRY CANDIDATE (operator decides; never automatic)"
REGISTRATION = ("in-sample at registration (NEVER counted): B25 16 signals at +5 / −10 · −0.62 % → 12 finished · 92 % · +3.75 %, removes 5 of 6 stops; 2026 backtest +1.25 → +1.30 %/trade, total +670 → +601, holds longer")


def load(paths=None):
    """→ (closed FLATBASE fills — dedup, CLOSED beats OPEN, newest export wins —, the newest read export's download time or None)."""
    fr, read = [], []
    for f in (_EG.glob_exports(EXPORT_GLOB) if paths is None else paths):
        try:
            d = pd.read_csv(f, low_memory=False, usecols=lambda c: c in COLS)
        except Exception:
            continue
        if {"opened_at", "pair", "entry_strategy", "status"} <= set(d.columns):
            fr.append(d.assign(_m=os.path.getmtime(f)))
            read.append(f)
    newest = None
    for f in read:
        s = _EG.export_stamp(f)
        try:
            t = pd.Timestamp(s) if s else pd.Timestamp(os.path.getmtime(f), unit="s")
        except (OSError, ValueError):
            continue
        newest = t if newest is None or t > newest else newest
    if not fr:
        return pd.DataFrame(columns=list(COLS) + ["o", "day", "pct", "te"]), newest
    d = pd.concat(fr, ignore_index=True).reindex(columns=list(COLS) + ["_m"])
    d = d[d.entry_strategy.astype(str) == SLEEVE].copy()
    d["_k"] = d.opened_at.astype(str).str.replace(" ", "T").str[:19]
    d["_c"] = d.status.astype(str).str.upper().eq("CLOSED")
    d = d.sort_values(["_c", "_m"], kind="stable").drop_duplicates(["_k", "pair"], keep="last")
    d["o"] = pd.to_datetime(d._k, format="ISO8601", errors="coerce")
    c = d[d._c & d.o.notna()].copy()
    c["pct"] = pd.to_numeric(c.pnl_percentage, errors="coerce")
    c["E"] = pd.to_numeric(c.entry_price, errors="coerce")
    c = c[c.pct.notna() & c.E.notna()]
    c["day"] = c.o.dt.strftime("%Y-%m-%d")
    c["te"] = c.o.values.astype("datetime64[ms]").astype("int64")
    return c.sort_values(["o", "pair"]).reset_index(drop=True), newest


def price_shadow(bars, te, E, now_ms):
    """bars = [[open ms, o, h, l, c], …] 5m CLOSED, ascending, from te's bar. → (why, net %). why: SKIP (0 %) · TP · STOP · TIME · PENDING · UNPRICED. PURE."""
    if not len(bars):
        return "UNPRICED", np.nan
    b = np.asarray(bars, float)
    t, o, h, l, c = b[:, 0].astype("int64"), b[:, 1], b[:, 2], b[:, 3], b[:, 4]
    closes = (t + M5) % H4 == 0
    in_window = t + M5 <= te + CONFIRM_H * HOUR
    after = t + M5 > te
    hit = np.flatnonzero(closes & in_window & after & (c < E))
    last_close = int(t[-1]) + M5
    if not len(hit):
        return ("SKIP", 0.0) if last_close >= te + CONFIRM_H * HOUR else ("PENDING", np.nan)
    i0 = int(hit[0]) + 1
    if i0 >= len(t):
        return "PENDING", np.nan
    Ee = float(o[i0])
    for i in range(i0, len(t)):
        if t[i] >= te + MAX_H * HOUR:
            return "TIME", float(-(o[i] / Ee - 1) * 100 - TIME_FEE)
        line = Ee * (1 + STOP_GROSS / 100)
        if h[i] >= line:
            return "STOP", float(STOP_NET if o[i] < line else -(o[i] / Ee - 1) * 100 - TIME_FEE)
        if l[i] < Ee * (1 - TP_GROSS / 100):     # the paper resting TP needs a trade THROUGH the limit
            return "TP", TP_NET
    return "PENDING", np.nan


def fetch_bars(pair, te, now_ms, bud):
    """5m closed bars from te's bar for up to 75 h. → (bars or None on a budget / error stop)."""
    start = int(te) // M5 * M5
    pg = LS.fapi_klines(pair, "5m", start, PAGE_BARS, bud, CACHE, now_ms, fetch=True)
    if pg is None or getattr(bud, "errors", 0):
        return None
    return [q[:5] for q in pg]


def verdict(rows):
    """rows = priced signals (booked pct, shadow net, day, pair) → (state, detail). PURE."""
    n, nd = len(rows), rows.day.nunique() if len(rows) else 0
    if n < N_MIN or nd < DAYS_MIN:
        return "COLLECTING", f"{n}/{N_MIN} priced signals · {nd}/{DAYS_MIN} days"
    d = (rows.shadow - rows.pct).values
    md, ms = float(d.mean()), float(rows.shadow.mean())
    days = rows.day.values
    uniq = pd.unique(days)
    g = [d[days == u] for u in uniq]
    rng = np.random.default_rng(BOOT_SEED)
    s = np.array([np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(BOOT_N)])
    p = float((s > 0).mean())
    pos = d[d > 0].sum()
    top = float(d.max() / pos) if pos > 0 else 0.0
    det = (f"{n} signals · {nd} d · booked avg {rows.pct.mean():+.3f} % → shadow {ms:+.3f} % (skip = 0) · mean Δ {md:+.3f} · P(Δ > 0) {p:.2f} · top signal {top:.0%} of + Σ Δ · "
           f"skipped {(rows.why == 'SKIP').sum()}")
    if md <= 0:
        return "RETIRED", det
    if md >= D_MIN and ms > 0 and p >= P_MIN and top < SHARE_MAX:
        return CANDIDATE, det
    return "KEEP OBSERVING", det


def before_after(rows):
    """booked vs shadow: N · WR · avg · the daily compound return with each trade = the account (comparison only). PURE."""
    if not len(rows):
        return "no priced signals"
    span = pd.date_range(rows.o.min().normalize(), rows.o.max().normalize(), freq="D").strftime("%Y-%m-%d")

    def dcr(col):
        return (((1 + (rows.groupby("day")[col].sum() / 100).reindex(span).fillna(0)).prod()) ** (1 / len(span)) - 1) * 100
    k = rows[rows.why != "SKIP"]
    a = f"{len(k)} · {(k.shadow > 0).mean():.0%} · {k.shadow.mean():+.3f} %" if len(k) else "0 trades"
    return f"booked {len(rows)} · {(rows.pct > 0).mean():.0%} · {rows.pct.mean():+.3f} % · {dcr('pct'):+.3f} %/day → confirmed {a} · {dcr('shadow'):+.3f} %/day ({(rows.why == 'SKIP').sum()} skipped)"


def crossing_prefix(rows):
    seen = set()
    for k, d in enumerate(rows.day.values, 1):
        seen.add(d)
        if k >= N_MIN and len(seen) >= DAYS_MIN:
            return rows.iloc[:k]
    return None


def run(now_ms=None, paths=None, state_path=STATE, since_ms=None, bars_fn=None, ship_ms=None, dec_paths=None, m1_bars_fn=None, tp6_bars_fn=None,
        ntp_walk_fn=None, bank_stack_fn=None):
    """→ markdown lines. since_ms None → the DECISION_LOG 417 commit + 10 min (not in git → NOT EVALUABLE). state_path None → no write. bars_fn(pair, te, now_ms) → bars or None; None → public klines.
    ship_ms None → the DECISION_LOG 428 commit + 10 min (not in git yet → the observe line still runs, no revert gate); False → not shipped.
    dec_paths → the decisions exports for the SKIPPED side line (None → Downloads + exports_archive/).
    ntp_walk_fn → scout_fb_net_tp_653.walk_fill's signature (None → public klines + funding): every walk of TODAY's exit (DL 656).
    bank_stack_fn(fills) → (frame, info): the BANK-TYPE today's-stack builder (DL 723; None → today_stack_723.fb_today_stack)."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    L = [f"## 👁 FB_CONFIRM — FLATBASE_SHORT entered after a 4-hour close below the signal, vs today's entry (pre-registered 2026-10-30, DECISION_LOG {DL}, OBSERVE only)", ""]
    since_given = since_ms
    if since_ms is None:
        since_ms = _GK.dl_deploy_ms(DL, lag_min=10, label="FB_CONFIRM watch line")
    if since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {DL} commit is not in git yet; nothing is counted.", ""]
    since = pd.Timestamp(int(since_ms), unit="ms")
    if ship_ms is None:
        ship_ms = _GK.dl_deploy_ms(DL_SHIP, lag_min=10, label="FB_CONFIRM ship")
    ship = pd.Timestamp(int(ship_ms), unit="ms") if (ship_ms is not None and ship_ms is not False) else None   # False = not shipped (tests)
    c, newest = load(paths)
    allc = c
    c = c[c.o >= since] if len(c) else c
    if ship is not None and len(c):
        c = c[c.o < ship]   # ✅ (428) after the ship the real fills are confirmed already — the observe line is closed
    keep, ox = _GK.split_operator_closed(c) if len(c) else (c, c)
    bud = LS.Budget()
    why, sh, stopped = [], [], False
    for r in keep.itertuples():
        bars = bars_fn(r.pair, r.te, now_ms) if bars_fn else (None if stopped else fetch_bars(r.pair, r.te, now_ms, bud))
        if bars is None:
            stopped = True
            why.append("UNPRICED")
            sh.append(np.nan)
            continue
        w, v = price_shadow(bars, r.te, r.E, now_ms)
        why.append(w)
        sh.append(v)
    keep = keep.assign(why=why, shadow=sh) if len(keep) else keep.assign(why=pd.Series(dtype=object), shadow=pd.Series(dtype=float))
    priced = keep[keep.shadow.notna()]
    waiting = keep[keep.shadow.isna()]
    if ship is not None:
        L += [f"✅ SHIPPED — DECISION_LOG {DL_SHIP} (engine flatbase_confirm_hours): this observe line closed at {ship:%Y-%m-%d %H:%M} UTC; its frozen bar no longer decides — the REVERT gate below does.", ""]
    L += [f"Cohort: CLOSED {SLEEVE} fills opened ≥ {since:%Y-%m-%d %H:%M} UTC ({'DL ' + str(DL) + ' commit + 10 min' if since_given is None else 'floor given'}) · {_GK.operator_closed_line(ox)} · priced {len(priced)} · "
          f"skipped {(priced.why == 'SKIP').sum()} · pending / unpriced {len(waiting)}" + (" (" + ", ".join(f"{a} {b:%m-%d %H:%M}" for a, b in zip(waiting.pair, waiting.o)) + ")" if len(waiting) else "") + ".", "", "Before → after now: " + before_after(priced) + ".", ""]
    if stopped:
        L += ["⚠ kline fetch stopped this run (budget, cooldown or a network error): the rest stay unpriced; nothing freezes.", ""]
    st, ok = NF.du_load_state(state_path, now_ms) if state_path else ({}, True)
    rec = st.get(SLEEVE) if ok else None
    damaged = rec is not None and not (isinstance(rec, dict) and {"state", "detail", "at", "run_at"} <= set(rec))
    rec = None if damaged else rec
    if damaged:
        L.append("⚠ frozen record damaged — operator restore needed; this line does not freeze until then.")
    hold = []
    if not rec and ok and not damaged and ship is None:
        pre = crossing_prefix(priced) if len(priced) else None
        if pre is not None:
            last = pre.o.max()
            if (waiting.o <= last).any() or stopped:
                hold.append("a signal inside the prefix is not priced yet")
            elif newest is None or newest < last + pd.Timedelta(minutes=WAIT_MIN):
                hold.append(f"newest export < the crossing signal + {WAIT_MIN} min (a fill could still be open)")
            else:
                state, det = verdict(pre)
                rec = dict(state=state, detail=det, before_after=before_after(pre), at=f"{last:%Y-%m-%d %H:%M} UTC",
                           run_at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"),
                           keys=[f"{a:%Y-%m-%dT%H:%M:%S}|{b}|{w}" for a, b, w in zip(pre.o, pre.pair, pre.why)])
                if state_path:
                    st[SLEEVE] = rec
                    NF.du_save_state(st, state_path)
    live_state, live_det = verdict(priced)
    if rec and ok and state_path:
        L.append(f"**Frozen verdict (crossing at signal {rec['at']}, frozen {rec['run_at']}): {rec['state']}** ({rec['detail']})")
        L.append(f"Before → after at the crossing: {rec.get('before_after', '–')}")
        L.append(f"Live (information only, never re-decides): {live_state} — {live_det}")
    else:
        L.append(f"Now: ⏳ {live_state} ({live_det}).")
    if hold:
        L.append("⏸ freezing deferred: " + " · ".join(hold) + " — re-checked next run.")
    if not ok:
        L.append(f"⚠ frozen state corrupt — operator restore needed ({os.path.basename(state_path)}.*.bad); freezing skipped this run.")
    L += ["", f"Evidence: {REGISTRATION}.",
          f"FROZEN bar (DL {DL}, per signal, skip = 0): at N ≥ {N_MIN} priced signals on ≥ {DAYS_MIN} UTC days, decided ONCE — mean Δ ≤ 0 → RETIRED; {CANDIDATE} iff mean Δ ≥ {D_MIN:+.2f} ∧ shadow mean > 0 ∧ P(Δ > 0) ≥ {P_MIN:.2f} ({BOOT_N:,}, seed {BOOT_SEED}) ∧ "
          f"no signal ≥ {SHARE_MAX:.0%} of + Σ Δ; else KEEP OBSERVING.", ""]
    if ship is not None:
        post = allc[allc.o >= ship] if len(allc) else allc
        for nm, fn in (("revert gate", lambda: revert_lines(post, newest, now_ms, st if ok else None, state_path if ok else None)),
                       ("skipped side line", lambda: skipped_lines(ship, now_ms, dec_paths, ntp_walk_fn)),
                       ("higher-high gate", lambda: hh_lines(now_ms, st if ok else None, state_path if ok else None, dec_paths, ntp_walk_fn)),
                       ("near-base gate", lambda: nb_lines(now_ms, dec_paths, ntp_walk_fn)),
                       ("funding-above-base gate", lambda: fa_lines(now_ms, dec_paths, ntp_walk_fn)),
                       ("FB_TP6_SHADOW", lambda: tp6_lines(allc, now_ms, st if ok else None, state_path if ok else None, None, ntp_walk_fn, newest)),
                       ("FB funding stop", lambda: fs_lines(allc, now_ms, st if ok else None, state_path if ok else None, None, tp6_bars_fn, newest,
                                                            ntp_walk_fn)),
                       ("BANK-TYPE", lambda: bank_lines(post, now_ms, st if ok else None, state_path if ok else None, dec_paths, newest,
                                                        bars_fn=m1_bars_fn, walk_fn=ntp_walk_fn, ship=ship, stack_fn=bank_stack_fn))):
            try:   # one section's failure never hides the others (the revert gate above all)
                L += fn()
            except Exception as e:
                L += [f"⚠ {nm} unavailable this run ({str(e)[:80]})", ""]
    return L


def bank_depth(fills, led):
    """→ fills + depth (% the confirm close sits below the S4 close; NaN = unscored). led = the FLATBASE ledger (OPENED rows: price = the
    confirm close). Join on pair + spike (± 1 s). PURE."""
    f = fills.copy()
    s4 = pd.to_numeric(f.get("entry_frenzy_vwap"), errors="coerce") * (1 + pd.to_numeric(f.get("entry_frenzy_vs_vwap_pct"), errors="coerce") / 100)
    sp = pd.to_datetime(f.get("entry_frenzy_spike_at"), format="mixed", errors="coerce")
    f["spike_s"] = (sp.values.astype("datetime64[s]").astype("int64")) if len(f) else []
    f.loc[sp.isna(), "spike_s"] = -1
    op = led[led.fb_status.astype(str) == "OPENED"] if len(led) else led
    px = {}
    for r in op.itertuples():   # only an OPENED row decided at the confirm bar carries the confirm close (DL 428)
        if r.spike_ms == r.spike_ms and r.px is not None and r.px == r.px and "FB_CONFIRM" in str(getattr(r, "fb_reason", "") or ""):
            px[(r.pair, int(round(r.spike_ms / 1000)))] = float(r.px)
    cc = [px.get((p, int(s))) or px.get((p, int(s) - 1)) or px.get((p, int(s) + 1)) for p, s in zip(f.pair, f.spike_s)]
    cc = pd.to_numeric(pd.Series(cc, index=f.index, dtype=object), errors="coerce")
    d = (1 - cc / s4) * 100
    f["depth"] = d.where(d > BANK_EPS)   # ≤ 0.001 % (S4-priced) or below 0 → never a confirm entry → unscored
    return f


M1_MARGIN = 1.0                     # 🏦🪞 (DECISION_LOG 539) the M1 shadow: the confirm must close ≥ this % below the S4 close (the frozen DL 429 level)
S4_MATCH_PCT = 0.05                 # the S4 bar = the 4-h close before the fill whose close matches the stamped S4 price within this %


def m1_entry(bars, s4_px, te):
    """🏦🪞 (539) the M1 filter's ENTRY on ONE real shallow fill, from its own 5m path. bars = [[open ms, o, h, l, c], …] CLOSED, ascending,
    covering ≥ 24 h before te → 96 h after. The S4 bar = the 4-h close before te whose close matches s4_px (± S4_MATCH_PCT); M1 enters at
    the next 5m open after the FIRST 4-h close ≤ S4 × (1 − M1_MARGIN %) within 24 h of the S4 close (after te — the shallow confirm itself
    is < 1 %), else SKIP (0 %). → (why, entry bar open ms or None): ENTER · SKIP · PENDING · UNPRICED (no matching S4 bar / no path).
    The exit from that entry is today's (net_open, DL 656). PURE."""
    if not len(bars) or not (s4_px and s4_px > 0):
        return "UNPRICED", None
    b = np.asarray(bars, float)
    t, c = b[:, 0].astype("int64"), b[:, 4]
    ce = t + M5
    cand = np.flatnonzero((ce % H4 == 0) & (ce <= te - H4) & (ce >= te - CONFIRM_H * HOUR))   # 539 review: never the confirm bar itself
    if not len(cand):
        return "UNPRICED", None
    dev = np.abs(c[cand] / s4_px - 1) * 100
    k = int(len(dev) - 1 - np.argmin(dev[::-1]))   # a tie → the LATEST matching 4-h close (the S4 that started this wait)
    if dev[k] > S4_MATCH_PCT:
        return "UNPRICED", None
    end = int(ce[cand[k]]) + CONFIRM_H * HOUR
    hit = np.flatnonzero((ce % H4 == 0) & (ce > te) & (ce <= end) & (c <= s4_px * (1 - M1_MARGIN / 100)))
    if not len(hit):
        return ("SKIP", None) if int(ce[-1]) >= end else ("PENDING", None)
    return "ENTER", int(ce[hit[0]])


def fetch_bars_m1(pair, te, now_ms, bud):
    """5m closed bars from te − 24 h for 150 h (2 pages). → bars or None on a budget / error stop."""
    start = (int(te) - CONFIRM_H * HOUR) // M5 * M5
    out = []
    for k in range(2):
        st_ = start + k * PAGE_BARS * M5
        if st_ > now_ms:
            break
        pg = LS.fapi_klines(pair, "5m", st_, PAGE_BARS, bud, CACHE, now_ms, fetch=True)
        if pg is None or getattr(bud, "errors", 0):
            return None
        out += [q[:5] for q in pg]
        if len(pg) < PAGE_BARS:
            break
    return out


def m1_lines(sh, now_ms, bars_fn=None, walk_fn=None, cohort=None, base="today"):
    """🏦🪞 (539, operator 11-13: price every real shallow fill both ways) — observe only, NO verdict: the frozen DL 429 read decides.
    🔧 (723) cohort = the label of the shallow set (as booked (history) / today's stack); base = the word for the comparator column."""
    L = [f"  🪞 M1 shadow (DECISION_LOG 539, observe — the confirm must close ≥ {M1_MARGIN:g} % below S4, else keep waiting ≤ 24 h, else skip; "
         f"{NET_TXT})" + (f" — {cohort}" if cohort else "") + ":"]
    if not len(sh):
        return L + ["    no shallow fills yet."]
    bud = LS.Budget()
    rows = []
    for r in sh.itertuples():
        s4 = (float(r.entry_frenzy_vwap) * (1 + float(r.entry_frenzy_vs_vwap_pct) / 100)
              if pd.notna(getattr(r, "entry_frenzy_vwap", np.nan)) and pd.notna(getattr(r, "entry_frenzy_vs_vwap_pct", np.nan)) else None)
        bars = (bars_fn or fetch_bars_m1)(r.pair, int(r.te), now_ms, bud)
        why, t_in = m1_entry(bars or [], s4, int(r.te)) if bars is not None else ("UNPRICED", None)
        pct = 0.0 if why == "SKIP" else np.nan
        if why == "ENTER":                                   # 🔁 (656) the exit from M1's own entry = today's (net TP + funding stop)
            pct, ns = net_open(r.pair, t_in, now_ms, walk_fn)
            why = "PRICED" if ns == "PRICED" else ("UNPRICED" if ns == "NO_DATA" else "PENDING")
        rows.append((r, why, pct))
        L.append(f"    · {r.pair} {r.o:%m-%d %H:%M} {base} {r.pct:+.2f} % → M1 {why} {'' if pct != pct else f'{pct:+.2f} %'}")
    done = [(r, p) for r, w, p in rows if w in ("PRICED", "SKIP")]
    if done:
        a = sum(float(r.pct) for r, _ in done)
        b = sum(float(p) for _, p in done)
        L.append(f"    priced {len(done)} of {len(rows)}: {base} Σ {a:+.2f} → M1 Σ {b:+.2f} (Δ {b - a:+.2f} pts) · pending / unpriced {len(rows) - len(done)}")
    return L


BANK_STACK_TAG = "today's stack (DL 723)"   # 🔧 the cohort a BANK freeze written from DL 723 on was decided on (absent = as booked)


def bank_today(f, T, ship):
    """🔧 (DECISION_LOG 723) the BANK-TYPE cohort ON TODAY'S STACK: T = today_stack_723.fb_today_stack's frame (pinned master + the
    current batch on today's filters and exit), f = the real confirmed fills with their depth (bank_depth). Each today's-stack row whose
    REAL fill opened ≥ the ship takes that fill's depth and stamps (joined on pair + open second); pct = its today's-stack %. A row with no
    real fill (an HH refusal priced at the 5m open) or no scored depth → unscored. A real fill absent from T (blocked today) is out. PURE."""
    if T is None or not len(T):
        return pd.DataFrame(columns=list(f.columns) + ["pct"])
    d = f.assign(_k=f.pair.astype(str) + "|" + f.o.dt.floor("s").dt.strftime("%Y-%m-%dT%H:%M:%S")).drop_duplicates("_k").set_index("_k")
    rows = []
    for r in T.itertuples():
        when = r.ro if pd.notna(r.ro) else r.o
        if when < ship:
            continue
        k = f"{r.pair}|{pd.Timestamp(r.ro).floor('s'):%Y-%m-%dT%H:%M:%S}" if pd.notna(r.ro) else None
        base = d.loc[k].to_dict() if k is not None and k in d.index else dict(depth=np.nan, te=int(pd.Timestamp(r.o).value // 10**6))
        base.update(pair=r.pair, o=pd.Timestamp(when), pct=float(r.net), block=r.block)
        rows.append(base)
    out = pd.DataFrame(rows)
    return out.sort_values(["o", "pair"]).reset_index(drop=True) if len(out) else pd.DataFrame(columns=list(f.columns) + ["pct"])


def _bank_stack_default(fills, walk_fn=None):
    import today_stack_723 as TS
    return TS.fb_today_stack(fills, walk_fn=walk_fn)


def bank_lines(c, now_ms, st, state_path, dec_paths=None, newest=None, bars_fn=None, walk_fn=None, ship=None, stack_fn=None):
    """🏦 (429) the BANK-type tracker on the confirmed fills (opened ≥ the ship).
    🔧 (DECISION_LOG 723, operator 2026-12-11 "yes fix the four scouts") the read had not frozen (7 / 10 shallow) → from DL 723 on it is
    COUNTED and FROZEN on TODAY'S STACK (bank_today: pinned master + current batch on today's filters + today's exit); the as-booked split
    (fills today's filters block, fills booked on an older exit) stays printed as history. stack_fn(fills) → (frame, info) (default
    today_stack_723.fb_today_stack with walk_fn). A record frozen before DL 723 (no cohort tag) is never re-decided — it is annotated."""
    L = [f"### 🏦 BANK-TYPE — confirm close < {BANK_DEPTH:g} % below the S4 close (DECISION_LOG 429; registration BANK 10-26 0.81 % · −10.09, never counted)", ""]
    keep, _ = _GK.split_operator_closed(c) if len(c) else (c, c)
    if not len(keep):
        return L + ["  no confirmed fills yet.", ""]
    try:
        import scout_flatbase_short as FS
        led = FS.load_ledger(FS.read_decisions(dec_paths))
    except Exception as e:
        return L + [f"  ledger unreadable ({str(e)[:80]})", ""]
    try:
        f = bank_depth(keep.sort_values(["o", "pair"]), led)
    except Exception as e:   # never takes the revert gate down with it
        return L + [f"  depth unreadable ({str(e)[:80]})", ""]
    hsh, hdp, hun = f[f.depth < BANK_DEPTH], f[f.depth >= BANK_DEPTH], f[f.depth.isna()]

    def _s(g):
        return f"N {len(g)} · WR {(g.pct > 0).mean():.0%} · avg {g.pct.mean():+.3f} %" if len(g) else "N 0"
    L += ["  as booked (history — fills today's filters block and older-exit results included; never decides from DL 723 on):",
          f"  shallow (< {BANK_DEPTH:g} %): {_s(hsh)}", f"  deep (≥ {BANK_DEPTH:g} %): {_s(hdp)}",
          f"  unscored (not a confirm entry / no OPENED ledger row / stamp): N {len(hun)}"]
    for r in hsh.itertuples():
        L.append(f"    · {r.pair} {r.o:%m-%d %H:%M} depth {r.depth:.2f} % · {r.pct:+.2f} %")
    try:   # 🏦🪞 (539) never takes the frozen BANK read down with it
        L += m1_lines(hsh, now_ms, bars_fn, walk_fn, cohort="as booked (history)", base="booked")
    except Exception as e:
        L.append(f"  🪞 M1 shadow unavailable this run ({str(e)[:80]})")
    # 🔧 (723) TODAY'S STACK — the cohort the read counts and freezes on
    ship = ship if ship is not None else (keep.o.min() if len(keep) else None)
    try:
        T, info = (stack_fn or (lambda x: _bank_stack_default(x, walk_fn)))(keep)
        ft = bank_today(f, T, ship)
    except Exception as e:
        L.append(f"  🔧 today's-stack cohort unavailable this run ({type(e).__name__}: {str(e)[:80]}) — nothing freezes.")
        rec = (st or {}).get(BANK_KEY)                 # (723 review) a frozen verdict is still shown when the builder fails
        if isinstance(rec, dict) and {"state", "detail", "at", "run_at"} <= set(rec):
            L.append(f"**Frozen verdict ({rec['at']}, frozen {rec['run_at']}): {rec['state']}** ({rec['detail']})")
        return L + [""]
    sh, dp, un = ft[ft.depth < BANK_DEPTH], ft[ft.depth >= BANK_DEPTH], ft[ft.depth.isna()]
    L += [f"  🔧 TODAY'S STACK (DL 723 — counts and freezes; pinned master + current batch on today's filters + today's exit):",
          f"  shallow (< {BANK_DEPTH:g} %), today's stack: {_s(sh)}", f"  deep (≥ {BANK_DEPTH:g} %), today's stack: {_s(dp)}",
          f"  unscored, today's stack (HH refusals priced at the 5m open / no depth): {_s(un)} · deep + unscored {_s(pd.concat([dp, un]))}"]
    if info.get("blocked") or info.get("pending"):
        L.append("    out today: " + ", ".join(f"{p.replace('USDT', '')} {pd.Timestamp(o):%m-%d} {w}" for p, o, w in
                                              info.get("blocked", []) + info.get("pending", [])))
    for r in sh.itertuples():
        L.append(f"    · {r.pair} {r.o:%m-%d %H:%M} depth {r.depth:.2f} % · {r.pct:+.2f} %")
    try:
        L += m1_lines(sh, now_ms, bars_fn, walk_fn, cohort="today's stack (DL 723)", base="today's stack")
    except Exception as e:
        L.append(f"  🪞 M1 shadow (today's stack) unavailable this run ({str(e)[:80]})")
    rec = (st or {}).get(BANK_KEY)
    if rec is not None and not (isinstance(rec, dict) and {"state", "detail", "at", "run_at"} <= set(rec)):
        return L + [f"⚠ frozen BANK record damaged — operator restore needed ({BANK_KEY}); not re-decided.", ""]
    wait = None
    if rec is None and st is not None and len(sh) >= BANK_N and (newest is None or newest < sh.iloc[:BANK_N].o.max() + pd.Timedelta(minutes=WAIT_MIN)):
        wait = f"⏸ freezing deferred: newest export < the {BANK_N}th shallow fill + {WAIT_MIN} min."
    if rec is None and st is not None and len(sh) >= BANK_N and wait is None and len(dp[dp.o <= sh.iloc[:BANK_N].o.max()]) < BANK_DEEP_MIN:
        wait = f"⏸ freezing deferred: fewer than {BANK_DEEP_MIN} deep fills by the {BANK_N}th shallow one — no comparison yet."
    if rec is None and st is not None and len(sh) >= BANK_N and wait is None:
        pre = sh.iloc[:BANK_N]
        d_before = dp[dp.o <= pre.o.max()]
        cand = pre.pct.mean() < 0 and pre.pct.mean() < d_before.pct.mean()
        rec = dict(state=("1 % MARGIN CANDIDATE (operator decides; never automatic)" if cand else 'KEEP "any close below"'),
                   detail=f"shallow {_s(pre)} vs deep {_s(d_before)}", at=f"{pre.o.max():%Y-%m-%d %H:%M} UTC",
                   run_at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"), cohort=BANK_STACK_TAG)
        if state_path:
            st[BANK_KEY] = rec
            NF.du_save_state(st, state_path)
    if wait:
        L.append(wait)
    if rec:
        L.append(f"**Frozen verdict ({rec['at']}, frozen {rec['run_at']}): {rec['state']}** ({rec['detail']})")
        if rec.get("cohort") != BANK_STACK_TAG:   # 🔧 (723) frozen before the switch: never re-decided, annotated
            L.append(f"⚠ frozen on AS-BOOKED fills; today's stack reads: shallow {_s(sh)} vs deep {_s(dp)} (DL 723)")
    else:
        L.append(f"Now: ⏳ COLLECTING ({len(sh)}/{BANK_N} shallow fills on today's stack, DL 723) — at {BANK_N}: shallow avg < 0 ∧ below the deep side (deep N ≥ 5) → 1 % MARGIN CANDIDATE, else KEEP.")
    return L + [""]


def revert_verdict(g):
    """g = the confirmed fills (pct, close_reason) in open order → (state, detail). PURE. 3 stops decide early; else below N → COLLECTING."""
    n = len(g)
    stops = int(g.close_reason.astype(str).str.upper().str.split(" ").str[0].isin(STOP_REASONS).sum()) if n else 0
    det = f"{n} fills · WR {(g.pct > 0).mean():.0%} · avg {g.pct.mean():+.3f} % · stops {stops}" if n else "0 fills"
    if stops >= REVERT_STOPS:
        return "REVERT", det + f" (≥ {REVERT_STOPS} stops)"
    if n < REVERT_N:
        return "COLLECTING", f"{n}/{REVERT_N} fills · stops {stops}/{REVERT_STOPS}"
    return ("REVERT", det + " (avg < 0)") if g.pct.mean() < 0 else ("KEEP", det)


def revert_lines(c, newest, now_ms, st, state_path):
    """the 🔒 revert gate on the confirmed fills (opened ≥ the ship). st None = state unreadable → no freeze. An early REVERT (3 stops) freezes
    at once: a fill opened earlier that lands in a later export could push a stop out of the first 8 — accepted, the error is toward safety."""
    L = [f"### 🔒 FB_CONFIRM revert gate (DECISION_LOG {DL_SHIP}) — the first {REVERT_N} confirmed fills: avg < 0 or ≥ {REVERT_STOPS} stopped → REVERT "
         "(operator sets flatbase_confirm_hours 0 — waits already running finish on their own clock; never automatic) · else KEEP", ""]
    keep, ox = _GK.split_operator_closed(c) if len(c) else (c, c)
    g = keep.sort_values(["o", "pair"]).iloc[:REVERT_N] if len(keep) else keep
    rec = (st or {}).get(REVERT_KEY)
    if rec is not None and not (isinstance(rec, dict) and {"state", "detail", "at", "run_at"} <= set(rec)):
        return L + [f"⚠ frozen REVERT record damaged — operator restore needed ({REVERT_KEY}); not re-decided.", ""]
    if rec is None and st is not None and len(g):
        state, det = revert_verdict(g)
        if state != "COLLECTING":
            early = state == "REVERT" and len(g) < REVERT_N
            last = g.o.max()
            if not early and (newest is None or newest < last + pd.Timedelta(minutes=WAIT_MIN)):
                L.append(f"⏸ freezing deferred: newest export < the {REVERT_N}th fill + {WAIT_MIN} min (an earlier-opened fill could still be open).")
            else:
                rec = dict(state=state, detail=det, at=f"{last:%Y-%m-%d %H:%M} UTC", run_at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"))
                if state_path:
                    st[REVERT_KEY] = rec
                    NF.du_save_state(st, state_path)
    for r in g.itertuples():
        L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} · {r.pct:+.2f} % · {r.close_reason}")
    ls, ld = revert_verdict(g)
    L.append(f"Confirmed fills: {len(keep)} closed · {_GK.operator_closed_line(ox)}.")
    if rec:
        L.append(f"**Frozen verdict ({rec['at']}, frozen {rec['run_at']}): {rec['state']}** ({rec['detail']})")
        if rec['state'] == "KEEP":
            L.append(f"📈 RE-SIZE NEXT (operator 2026-11-02: \"if FB_CONFIRM performs well, the re-sizing is next\"): the DL 363 ladder step "
                     f"{RESIZE_FROM:g} → {RESIZE_TO:g} invest is OPEN for the operator — read it on the confirmed fills only (the ladder line in "
                     "scout_flatbase_short counts the whole run at this size), with real-path DCR before → after and flatbase_max_open re-decided.")
    else:
        L.append(f"Now: ⏳ {ls} ({ld})." + (f" A KEEP opens the re-size step {RESIZE_FROM:g} → {RESIZE_TO:g} (operator)." if ls != "REVERT" else ""))
    return L + [""]


NB_TAG = "NEAR_BASE"                # 📏 (DECISION_LOG 577) services.flatbase.NB_TAG — the SKIPPED reason prefix of a near-base refusal
NB_N, NB_EARLY_SUM = 10, 15.0          # 📏 (577) frozen revert gate: the first 10 priced skips Σ ≥ 0 → OFF; Σ > +15 pts earlier → OFF early
HH_TAG = "HIGHER_HIGH"              # 🔺 (DECISION_LOG 540) services.flatbase.HH_TAG — the SKIPPED reason prefix of a higher-high refusal
HH_KEY, HH_N, HH_EARLY_SUM = "FLATBASE_HIGHER_HIGH_REVERT", 5, 10.0
FA_TAG = "FUNDING_ABOVE_BASE"       # 💸 (DECISION_LOG 601) services.flatbase.FA_TAG — the SKIPPED reason prefix of a funding-above-base refusal
FA_N, FA_WIN, FA_EARLY_N = 8, 5, 4      # 💸 (601) TIGHT frozen revert gate (declared override, below the 95 % bar): the first ≥ 8 priced skips once they
                                        # span ≥ 5 market windows (distinct 4-h decision closes) → avg ≥ 0 → REVERT, else KEEP · the first 4 all winners → REVIEW


NET_DL, REBASE_DL = 653, 656         # 🔁 (DECISION_LOG 656) every walk in this file prices TODAY's exit: the net TP (653) + the funding stop (607)
NET_TXT = ("today's exit: TP +5 net of the funding paid (DL 653) / stop +10 on price only (DL 685 reverted DL 607's funding-counted stop) / "
           "72 h, real Binance funding, 5m walk, stop first on a bar touching both, 0.10 % slip on taker exits — scout_fb_net_tp_653.walk_fill "
           "(today's key follows the live flatbase_stop_counts_funding), re-based DL 656 · 685")


def _ntp():
    import scout_fb_net_tp_653 as NT   # the ONE Flatbase net-exit pricer (scout_fb_net_tp_653.walk_fill)
    return NT


def net_open(pair, te, now_ms, walk_fn=None):
    """🔁 (656) a refused / shadow setup shorted at the 5m open at te (ms, on the grid) under TODAY's exit → (net %, state): PRICED ·
    PENDING (the 72 h path is not published yet) · STOPPED (a fetch error — transient, holds the read, never dropped) · NO_DATA (no bars).
    walk_fn = scout_fb_net_tp_653.walk_fill's signature (tests inject one)."""
    fn = walk_fn or _ntp().walk_fill
    try:
        w = fn(str(pair), int(te), None, TP_GROSS, STOP_GROSS, now_ms, "open")
    except Exception:
        return np.nan, "STOPPED"
    if isinstance(w, dict):
        return float(_ntp().today(w)), "PRICED"   # 💸 (685) the live stop, never a fixed walk key
    return np.nan, ("NO_DATA" if w == "NO_DATA" else "PENDING")


def hh_verdict(vals):
    """🔒 (DECISION_LOG 540, frozen, declared override) the higher-high skips priced as if traded, in skip order → (state, detail):
    EARLY REVERT the moment Σ > +HH_EARLY_SUM · at the first HH_N priced: Σ ≥ 0 → REVERT, else KEEP · else COLLECTING. PURE."""
    v = [float(x) for x in vals if x == x]
    for k in range(1, min(len(v), HH_N) + 1):   # in skip order, decided at the FIRST point either rule fires (KEEP at 5 is final)
        t = sum(v[:k])
        if t > HH_EARLY_SUM:
            return "REVERT", f"EARLY: the first {k} skips would have made Σ {t:+.2f} pts > +{HH_EARLY_SUM:g} → switch flatbase_higher_high_block OFF (operator)"
        if k == HH_N:
            return ("REVERT", f"the first {HH_N} skips would have made Σ {t:+.2f} pts ≥ 0 → switch OFF (operator)") if t >= 0 else \
                   ("KEEP", f"the first {HH_N} skips would have lost Σ {t:+.2f} pts → KEEP the filter (final)")
    return "COLLECTING", f"{len(v)}/{HH_N} skips priced (Σ {sum(v):+.2f})"


def hh_lines(now_ms, st, state_path, dec_paths=None, walk_fn=None):
    """🔺 (540) every FLATBASE_HIGHER_HIGH refusal priced as if shorted at the confirm close (next 5m open, today's exit) + the frozen revert gate."""
    L = ["### 🔺 FLATBASE_HIGHER_HIGH (DECISION_LOG 540, declared override) — the skipped higher-high confirms priced as if traded (positive = the skip cost money; "
         f"{NET_TXT}; no entry slippage → tilt toward REVERT)", ""]
    try:
        import scout_flatbase_short as FS
        led = FS.load_ledger(FS.read_decisions(dec_paths))
        sk = led[(led.fb_status.astype(str) == "SKIPPED") & led.fb_reason.astype(str).str.startswith(HH_TAG) & led.s4_ms.notna()].sort_values("s4_ms")
    except Exception as e:
        return L + [f"  unreadable ({str(e)[:80]})", ""]
    rec = (st or {}).get(HH_KEY)
    if rec is not None and not (isinstance(rec, dict) and {"state", "detail", "run_at"} <= set(rec)):
        return L + [f"⚠ frozen {HH_KEY} record damaged — operator restore needed; not re-decided.", ""]
    if not len(sk):
        L.append("  none yet.")
    vals = []
    for r in sk.itertuples():
        te = int(r.s4_ms) + M5                                            # the confirm bar's close = the entry the filter refused
        v, vs = net_open(r.pair, te, now_ms, walk_fn)                     # 🔁 (656) today's exit, real funding
        if vs == "NO_DATA" and now_ms > te + (MAX_H + 24) * HOUR:   # (540 review) never priceable after the hold + 1 day → out, the gate never stalls
            L.append(f"  · {r.pair} confirm {pd.Timestamp(int(r.s4_ms), unit='ms'):%m-%d %H:%M} → NOT_EVALUABLE (no price path) — out of the gate")
            continue
        vals.append(v)
        L.append(f"  · {r.pair} confirm {pd.Timestamp(int(r.s4_ms), unit='ms'):%m-%d %H:%M} at {r.px} → " + (f"{v:+.2f} %" if v == v else "pending / unpriced"))
    done = []
    for v in vals:                                                         # in skip order; the gate waits at the first unpriced one
        if v != v:
            break
        done.append(v)
    state, detail = hh_verdict(done)
    if rec is None and state in ("REVERT", "KEEP") and st is not None and state_path:
        rec = dict(state=state, detail=detail, run_at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"))
        st[HH_KEY] = rec
        NF.du_save_state(st, state_path)
    L.append(f"**Frozen verdict ({rec['run_at']}): {rec['state']}** — {rec['detail']}" if rec else f"Now: ⏳ {state} — {detail}")
    if rec and len(done):
        L.append(f"  watch (no re-freeze): Σ over all {len(done)} priced skips {sum(done):+.2f} pts" + (" ⚠ > +10" if sum(done) > HH_EARLY_SUM else ""))
    L.append(f"  ⚠ interaction: the FB_CONFIRM revert / BANK gates now read fills the filter pre-screened — {len(done)} priced skip(s) "
             f"(Σ {sum(done):+.2f}) to add back when those gates are read (DECISION_LOG 540).")
    return L + [""]


def nb_verdict(vals):
    """📏 (577) the frozen revert rule on the priced near-base skips, in skip order (positive = the skip cost money)."""
    v = [x for x in vals if x == x]
    for k in range(1, min(len(v), NB_N) + 1):
        t = sum(v[:k])
        if t > NB_EARLY_SUM:
            return "REVERT", f"EARLY: the first {k} near-base skips would have made Σ {t:+.2f} pts > +{NB_EARLY_SUM:g} → set flatbase_min_dist_above_base_pct = 0 (operator)"
        if k == NB_N:
            return ("REVERT", f"the first {NB_N} skips would have made Σ {t:+.2f} pts ≥ 0 → set it to 0 (operator)") if t >= 0 else \
                   ("KEEP", f"the first {NB_N} skips would have lost Σ {t:+.2f} pts → KEEP the filter")
    return "COLLECTING", f"{len(v)}/{NB_N} skips priced (Σ {sum(v):+.2f})"


def fa_verdict(vals, windows=None):
    """💸 (601) the frozen revert rule on the priced funding-above-base skips, in skip order (positive = the skip cost money). vals = net %
    per skip, windows = its market window (the 4-h decision close, ms; None → every skip its own window). Alert only — never switches."""
    w0 = list(windows) if windows is not None else list(range(len(vals)))
    pairs = [(x, y) for x, y in zip(vals, w0) if x == x]   # (601 review) drop NaN skips WITH their window — values and windows stay aligned
    v, w = [x for x, _ in pairs], [y for _, y in pairs]
    for k in range(FA_N, len(v) + 1):
        if len(set(w[:k])) >= FA_WIN:
            m = sum(v[:k]) / k
            return (("REVERT", f"the first {k} skips ({len(set(w[:k]))} windows) averaged {m:+.2f} % ≥ 0 → set flatbase_funding_above_base_block OFF (operator)")
                    if m >= 0 else ("KEEP", f"the first {k} skips ({len(set(w[:k]))} windows) averaged {m:+.2f} % < 0 → KEEP the filter"))
    if len(v) >= FA_EARLY_N and all(x > 0 for x in v[:FA_EARLY_N]):
        return "REVIEW", f"the first {FA_EARLY_N} skips all won ({', '.join(f'{x:+.2f}' for x in v[:FA_EARLY_N])}) → operator review (no switch)"
    return "COLLECTING", f"{len(v)}/{FA_N} skips priced on {len(set(w))}/{FA_WIN} windows (avg {(sum(v) / len(v)) if v else 0:+.2f})"


def fa_lines(now_ms, dec_paths=None, walk_fn=None):
    """💸 (601) every FLATBASE_FUNDING_ABOVE_BASE refusal priced as if shorted at the decision close (next 5m open, today's exit) + the gate."""
    L = ["### 💸 FLATBASE_FUNDING_ABOVE_BASE (DECISION_LOG 601, declared override) — the skipped trades priced as if traded (positive = the skip "
         f"cost money; {NET_TXT} — the funding these shorts would have received is counted; no entry slippage → tilt toward REVERT)", ""]
    try:
        import scout_flatbase_short as FS
        led = FS.load_ledger(FS.read_decisions(dec_paths))
        sk = led[(led.fb_status.astype(str) == "SKIPPED") & led.fb_reason.astype(str).str.startswith(FA_TAG) & led.s4_ms.notna()].sort_values("s4_ms")
    except Exception as e:
        return L + [f"  unreadable ({str(e)[:80]})", ""]
    if not len(sk):
        L.append("  none yet.")
    vals, wins = [], []
    for r in sk.itertuples():
        te = int(r.s4_ms) + M5                                            # the decision bar's close = the entry the filter refused
        v, vs = net_open(r.pair, te, now_ms, walk_fn)                     # 🔁 (656) today's exit, real funding
        if vs == "NO_DATA" and now_ms > te + (MAX_H + 24) * HOUR:
            L.append(f"  · {r.pair} {pd.Timestamp(int(r.s4_ms), unit='ms'):%m-%d %H:%M} → NOT_EVALUABLE (no price path) — out of the gate")
            continue
        vals.append(v); wins.append((int(r.s4_ms) + M5) // (4 * HOUR))
        L.append(f"  · {r.pair} {pd.Timestamp(int(r.s4_ms), unit='ms'):%m-%d %H:%M} at {r.px} → " + (f"{v:+.2f} %" if v == v else "pending / unpriced"))
    done, dw = [], []
    for v, w in zip(vals, wins):
        if v != v:
            break
        done.append(v); dw.append(w)
    state, detail = fa_verdict(done, dw)
    L.append(f"Now: {state} — {detail}")
    return L + [""]


TP6_DL, TP6_KEY = 604, "FB_TP6_SHADOW@656"   # 🎯 (DECISION_LOG 604, operator 2026-11-20 "register the FB_TP6_SHADOW watch line") — OBSERVE only
                                        # 🔁 (656) re-based 2026-11-27 on the net TP: both sides priced under TODAY's exit → a fresh state key
TP6_TP, TP6_THRU = 6.0, 0.05            # the shadow TP (gross %) and the trade-through a resting maker TP needs (TP_GRID_2026-11-20_FB rule)
TP6_N, TP6_WIN, TP6_P = 30, 15, 0.95    # 🔒 frozen ship read: ≥ 30 new real fills on ≥ 15 market windows → one-sided 95 % window bootstrap
TP6_BOOT, TP6_SEED, TP6_TOP = 4000, 7, 0.05   # + leave-the-best-5 %-out mean Δ > 0 → SHIP CANDIDATE (operator decides; never automatic)
TP6_FEE = TP_GROSS - TP_NET             # the live booked TP cost (gross 5 → net 4.94: 0.06)
MIN1, TP6_PAGE = 60_000, 900


def walk_tp(bars, E, te, tp_gross):
    """FLATBASE exit at TP tp_gross % (resting, needs a trade ≥ TP6_THRU % through) / stop +10 % / 72 h, from the REAL fill price E at te,
    on 1m CLOSED bars [[open ms, o, h, l, c], …] from the minute AFTER the fill's minute (the fill minute's high / low include pre-fill
    prints — skipped; the same for −5 and −6, so the paired Δ is unaffected). Stop first on a bar touching both. → (why, net %); PENDING
    when the path ends before an exit. PURE."""
    b = [q for q in (bars or []) if int(q[0]) >= int(te) // MIN1 * MIN1 + MIN1]
    if not b or not (E and E > 0):
        return "UNPRICED", np.nan
    stop, tp = E * (1 + STOP_GROSS / 100), E * (1 - (tp_gross + TP6_THRU) / 100)
    for q in b:
        if int(q[0]) >= te + MAX_H * HOUR:
            return "TIME", float(-(q[1] / E - 1) * 100 - TIME_FEE)
        if q[2] >= stop:
            return "STOP", STOP_NET if q[1] < stop else float(-(q[1] / E - 1) * 100 - TIME_FEE)
        if q[3] <= tp:
            return "TP", float(tp_gross - TP6_FEE)
    return "PENDING", np.nan


def fetch_bars_1m(pair, te, now_ms, bud):
    """1m closed bars from te's minute for 72 h + 1 bar (5 pages). → bars or None on a budget / error stop."""
    start, end, out, e0 = int(te) // MIN1 * MIN1, int(te) + MAX_H * HOUR + MIN1, [], getattr(bud, "errors", 0)
    while start <= min(end, now_ms):
        pg = LS.fapi_klines(pair, "1m", start, TP6_PAGE, bud, CACHE, now_ms, fetch=True)
        if pg is None or getattr(bud, "errors", 0) > e0:   # (604 review) only THIS fill's errors stop it — cached later fills still price
            return None
        out += [q[:5] for q in pg]
        if len(pg) < TP6_PAGE:
            break
        start += TP6_PAGE * MIN1
    return out


def tp6_verdict(deltas, windows, seed=TP6_SEED):
    """🔒 (604) the frozen ship read on the paired Δ = net(TP −6) − net(TP −5) per fill, in fill order: at the first k ≥ TP6_N fills that
    span ≥ TP6_WIN windows → SHIP CANDIDATE iff the one-sided window-bootstrap P(mean Δ > 0) ≥ TP6_P ∧ the mean Δ without the best
    TP6_TOP of fills > 0, else NO SHIP (keep −5). Alert only — never switches. PURE."""
    pairs = [(float(d), w) for d, w in zip(deltas, windows) if d == d]
    for k in range(TP6_N, len(pairs) + 1):
        d = np.array([x for x, _ in pairs[:k]]); w = np.array([y for _, y in pairs[:k]])
        if len(set(w.tolist())) < TP6_WIN:
            continue
        u = np.unique(w); g = [d[w == x] for x in u]
        rng = np.random.default_rng(seed)
        m = np.array([np.concatenate([g[i] for i in rng.integers(0, len(u), len(u))]).mean() for _ in range(TP6_BOOT)])
        p = float((m > 0).mean())
        cut = max(1, int(np.ceil(TP6_TOP * k)))
        loo = float(np.sort(d)[:-cut].mean())
        tag = "SHIP CANDIDATE (operator decides; never automatic)" if (p >= TP6_P and loo > 0) else "NO SHIP — keep TP −5"
        return "NO SHIP" if tag.startswith("NO") else "SHIP CANDIDATE", (
            f"{tag}: first {k} fills on {len(u)} windows · mean Δ {d.mean():+.2f} pts/fill · P(Δ > 0) {p:.2f} (need ≥ {TP6_P:.2f}) · "
            f"without the best {cut} fill(s) {loo:+.2f} (need > 0)")
    n = len(pairs)
    return "COLLECTING", f"{n}/{TP6_N} fills priced on {len(set(w for _, w in pairs))}/{TP6_WIN} windows (mean Δ {(sum(x for x, _ in pairs) / n) if n else 0:+.2f})"


def tp6_prefix_k(windows):
    """the read's prefix length: the first k ≥ TP6_N spanning ≥ TP6_WIN windows, or None. PURE."""
    for k in range(TP6_N, len(windows) + 1):
        if len(set(windows[:k])) >= TP6_WIN:
            return k
    return None


def tp6_lines(c, now_ms, st=None, state_path=None, since_ms=None, walk_fn=None, newest=None, net_floor_ms="auto"):
    """🎯 (604; 🔁 re-based DL 656) FB_TP6_SHADOW: every new CLOSED FLATBASE fill walked under TODAY's exit at TP +6 and at TP +5 (both net
    of the funding paid, the live stop (today(), DL 685), real funding — scout_fb_net_tp_653.walk_fill, the same 5m model both sides, from the real
    fill price) → paired Δ + the frozen ship read (frozen once into the state file under TP6_KEY). Every fill since the DL 604 deploy is
    re-priced under today's exit (model vs model, so fills that traded the old price TP count too). c = load()'s CLOSED fills, read in open
    order; the freeze waits for the newest export ≥ the last priced fill + 72 h and for a run with no fetch stop (DL 604)."""
    L = [f"### 🎯 FB_TP6_SHADOW (DECISION_LOG {TP6_DL}, OBSERVE only; re-based DL {REBASE_DL}) — TP +6 vs today's +5, both net of the funding "
         f"paid, on every new real FLATBASE fill ({NET_TXT})", ""]
    if since_ms is None:
        since_ms = _GK.dl_deploy_ms(TP6_DL, lag_min=10, label="FB_TP6_SHADOW")
    if since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {TP6_DL} commit is not in git yet; nothing is counted.", ""]
    if net_floor_ms == "auto":
        net_floor_ms = _GK.dl_deploy_ms(NET_DL, lag_min=10, label="FLATBASE net TP")
    fn = walk_fn or _ntp().walk_fill
    cc = c[c.o >= pd.Timestamp(int(since_ms), unit="ms")] if len(c) else c
    keep, ox = _GK.split_operator_closed(cc) if len(cc) else (cc, cc)
    rec = (st or {}).get(TP6_KEY)
    if rec is not None and not (isinstance(rec, dict) and {"state", "detail", "run_at"} <= set(rec)):
        return L + [f"⚠ frozen {TP6_KEY} record damaged — operator restore needed; not re-decided.", ""]
    D, W, O, par, gave, stopped = [], [], [], [], 0, False
    for r in keep.itertuples():
        try:
            w5 = fn(str(r.pair), int(r.te), float(r.E), TP_GROSS, STOP_GROSS, now_ms, "fill")
            w6 = fn(str(r.pair), int(r.te), float(r.E), TP6_TP, STOP_GROSS, now_ms, "fill") if isinstance(w5, dict) else w5
        except Exception:
            w5 = w6 = None
            stopped = True                                         # (604 review) a fetch stop = transient: hold, never drop, never freeze
        if not (isinstance(w5, dict) and isinstance(w6, dict)):
            if w5 == "NO_DATA" and now_ms > int(r.te) + (MAX_H + 24) * HOUR:   # (604 review) never priceable after the hold + 1 day → out
                L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} → NOT_EVALUABLE (no complete price path) — out of the read")
                continue
            L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} booked {r.pct:+.2f} → pending / unpriced — holds the read")
            D.append(np.nan); W.append(int(r.te) // H4); O.append(r.o)
            continue
        T = _ntp().today                                   # 💸 (685) both sides under the live stop
        v5, v6, k5, k6 = float(T(w5)), float(T(w6)), T(w5, "why"), T(w6, "why")
        d = v6 - v5
        gave += int(k5 == "TP" and k6 == "STOP")
        if net_floor_ms is not None and int(r.te) >= int(net_floor_ms):   # only a fill that RAN the net TP can check the model
            par.append(abs(v5 - float(r.pct)))
        D.append(d); W.append(int(r.te) // H4); O.append(r.o)
        L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} booked {r.pct:+.2f} · +5 {k5} {v5:+.2f} · +6 {k6} {v6:+.2f} · Δ {d:+.2f}")
    done_d, done_w, done_o = [], [], []
    for d, w, o in zip(D, W, O):                # in fill order; the read waits at the first unpriced fill
        if d != d:
            break
        done_d.append(d); done_w.append(w); done_o.append(o)
    state, detail = tp6_verdict(done_d, done_w)
    hold = []                                   # (604 review) never freeze on an incomplete cohort
    if stopped:
        hold.append("a kline / funding fetch stopped this run")
    kk = tp6_prefix_k(done_w)                    # (605 review) only fills up to the read's prefix can change it
    if kk and (newest is None or newest < max(done_o[:kk]) + pd.Timedelta(minutes=WAIT_MIN)):
        hold.append(f"newest export < the last priced fill + {WAIT_MIN} min (an earlier-opened fill could still be open)")
    if rec is None and state != "COLLECTING" and not hold and st is not None and state_path:
        rec = dict(state=state, detail=detail, run_at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"))
        st[TP6_KEY] = rec
        NF.du_save_state(st, state_path)
    if not len(keep):
        L.append("  no new fills yet.")
    L.append(f"  cohort: CLOSED fills opened ≥ {pd.Timestamp(int(since_ms), unit='ms'):%Y-%m-%d %H:%M} UTC · {_GK.operator_closed_line(ox)} · priced {len(done_d)} · "
             f"Σ Δ {sum(done_d):+.2f} pts · 'hit +5 net, then stopped at +6' {gave}"
             + (f" · parity +5 walk vs booked (fills that ran the net TP, N {len(par)}): median |diff| {np.median(par):.2f}" if par else ""))
    L.append(f"**Frozen read ({rec['run_at']}): {rec['state']}** — {rec['detail']}" if rec else f"Now: ⏳ {state} — {detail}")
    if hold and not rec and state != "COLLECTING":
        L.append("  ⏸ freezing deferred: " + " · ".join(hold) + " — re-checked next run.")
    L.append("  🔒 if +6 is ever shipped: revert to +5 when ≥ 3 of the first 20 fills under +6 'hit +5, then stopped', or Σ Δ vs the +5 shadow < −10 pts "
             "(reports/TP_GRID_2026-11-20_FB.md §9).")
    return L + [""]


def nb_lines(now_ms, dec_paths=None, walk_fn=None):
    """📏 (577) every FLATBASE_NEAR_BASE refusal priced as if shorted at the confirm close (next 5m open, today's exit) + the frozen revert gate."""
    L = ["### 📏 FLATBASE_NEAR_BASE (DECISION_LOG 577) — the skipped near-base confirms priced as if traded (positive = the skip cost money; "
         f"{NET_TXT}; no entry slippage → tilt toward REVERT)", ""]
    try:
        import scout_flatbase_short as FS
        led = FS.load_ledger(FS.read_decisions(dec_paths))
        sk = led[(led.fb_status.astype(str) == "SKIPPED") & led.fb_reason.astype(str).str.startswith(NB_TAG) & led.s4_ms.notna()].sort_values("s4_ms")
    except Exception as e:
        return L + [f"  unreadable ({str(e)[:80]})", ""]
    if not len(sk):
        L.append("  none yet.")
    vals = []
    for r in sk.itertuples():
        te = int(r.s4_ms) + M5                                            # the confirm bar's close = the entry the filter refused
        v, vs = net_open(r.pair, te, now_ms, walk_fn)                     # 🔁 (656) today's exit, real funding
        if vs == "NO_DATA" and now_ms > te + (MAX_H + 24) * HOUR:
            L.append(f"  · {r.pair} confirm {pd.Timestamp(int(r.s4_ms), unit='ms'):%m-%d %H:%M} → NOT_EVALUABLE (no price path) — out of the gate")
            continue
        vals.append(v)
        L.append(f"  · {r.pair} confirm {pd.Timestamp(int(r.s4_ms), unit='ms'):%m-%d %H:%M} at {r.px} → " + (f"{v:+.2f} %" if v == v else "pending / unpriced"))
    done = []
    for v in vals:
        if v != v:
            break
        done.append(v)
    state, detail = nb_verdict(done)
    L.append(f"Now: {state} — {detail}")
    return L + [""]


def skipped_lines(ship, now_ms, dec_paths=None, walk_fn=None):
    """side line, no verdict: SKIPPED episodes (no 4-h close below the S4 close in the wait) priced as if entered at the S4 bar."""
    L = [f"### FB_CONFIRM — what the skips gave up (no verdict): SKIPPED episodes priced as if shorted at the S4 bar (next 5m open; {NET_TXT})", ""]
    try:
        import scout_flatbase_short as FS
        led = FS.load_ledger(FS.read_decisions(dec_paths))
        sk = led[(led.fb_status.astype(str) == "SKIPPED") & led.s4_ms.notna() & (led.s4_ms >= ship.value // 10**6 - 30 * 3_600_000)
                 & ~led.fb_reason.astype(str).str.startswith(HH_TAG)     # 🔺 (540) higher-high skips have their own section (their entry = the confirm bar)
                 & ~led.fb_reason.astype(str).str.startswith(NB_TAG)     # 📏 (577) near-base skips too
                 & ~led.fb_reason.astype(str).str.startswith(FA_TAG)]    # 💸 (601) funding-above-base skips too
    except Exception as e:
        return L + [f"  unreadable ({str(e)[:80]})", ""]
    if not len(sk):
        return L + ["  none yet.", ""]
    got = []
    for r in sk.itertuples():
        te = int(r.s4_ms) + M5                                            # the S4 bar's close = the old entry time
        v, _ = net_open(r.pair, te, now_ms, walk_fn)                      # 🔁 (656) one walker for every side line
        got.append(v)
        L.append(f"  · {r.pair} S4 {pd.Timestamp(int(r.s4_ms), unit='ms'):%m-%d %H:%M} at {r.px} → " + (f"{v:+.2f} %" if v == v else "pending / unpriced"))
    x = pd.Series(got).dropna()
    if len(x):
        L.append(f"  priced {len(x)} · WR {(x > 0).mean():.0%} · avg {x.mean():+.2f} % (positive = the skip cost money)")
    return L + [""]




FS_REVERT_DL = 685                        # ⛔ (DECISION_LOG 685, operator 2026-12-02 "revert the funding stop now") — the gate below is history
FS_DL, FS_KEY = 607, "FB_FUNDING_STOP"   # 💸 (DECISION_LOG 607, operator 2026-11-21 "yes, build it for flatbase") — ARMED, tight revert gate
FS_N = 5                                 # 🔒 frozen: the first 5 funding-fired stops → Σ Δ < 0 → REVERT · any CUT → REVIEW · else KEEP (alert only)
FS_EPS = 0.02                            # a STOP_LOSS whose exit sits ≥ this many points inside the +10 % price level = fired by the funding paid


def fs_fired(r) -> bool:
    """💸 (607) a CLOSED FLATBASE row the funding-inclusive stop closed: STOP_LOSS, funding PAID, and the exit price below the +10 % price level
    (the price-only stop could not have fired there). A market exit's slippage only lifts the exit price (a short buys back higher), so a
    price-level stop never lands inside by more than FS_EPS. PURE."""
    try:
        E, x, f = float(r.E), float(r.exit_price), float(r.funding_fee_usd)
    except (TypeError, ValueError, AttributeError):
        return False
    if str(getattr(r, "close_reason", "")) != "STOP_LOSS" or not (E > 0 and x > 0) or not (f < 0):
        return False
    return (x / E - 1) * 100 < STOP_GROSS - FS_EPS


def fs_verdict(deltas, cuts):
    """🔒 (607) the frozen revert read on the first FS_N funding-fired stops (fill order): Δ = booked − the price-only stop on the same fill.
    Σ Δ < 0 → REVERT · any CUT (the price-only stop would have ended in profit) → REVIEW · else KEEP. Alert only. PURE."""
    d, c = [float(x) for x in deltas[:FS_N]], list(cuts[:FS_N])
    if len(d) < FS_N:
        return "COLLECTING", f"{len(d)}/{FS_N} funding-fired stops priced (Σ Δ {sum(d):+.2f} pts · cuts {sum(c)})"
    tot, nc = sum(d), sum(c)
    if tot < 0:
        return "REVERT", f"REVERT candidate (operator decides; never automatic): first {FS_N} Σ Δ {tot:+.2f} pts < 0 · cuts {nc}"
    if nc:
        return "REVIEW", f"REVIEW: {nc} of the first {FS_N} would have ended in profit under the price-only stop · Σ Δ {tot:+.2f} pts"
    return "KEEP", f"KEEP: first {FS_N} Σ Δ {tot:+.2f} pts ≥ 0 · no cut"


def fs_lines(c, now_ms, st=None, state_path=None, since_ms=None, bars_fn=None, newest=None, walk_fn=None, net_floor_ms="auto"):
    """💸 (607) FB_FUNDING_STOP revert gate: every CLOSED FLATBASE fill since the DL 607 deploy that the funding-inclusive stop closed, re-walked
    under the price-only stop (+10 % / TP −5 resting / 72 h, walk_tp's 1m model from the real fill price) → Δ = booked − price-only. The
    price-only side is charged only the funding the row paid up to its real exit (the settlements after it are not fetched) — that flatters
    the price-only stop, i.e. errs toward REVERT. Frozen once at the first FS_N priced fired stops; the read waits at the first unpriced one.
    🔁 (DECISION_LOG 656, per-era) a fired stop opened ≥ the DL 653 deploy ran the NET take profit → its price-only side is the net TP with a
    price-only stop on the same path (walk_fill NTP_PSL: real funding to that side's own exit, 5m); earlier fills keep the price-TP walk above.
    Each fill is judged under the take profit it actually ran — the count runs on across the two eras."""
    L = [f"### 💸 FB_FUNDING_STOP (DECISION_LOG {FS_DL}, {'ARMED · alert-only revert gate' if _ntp().live_stop_counts_funding() else f'⛔ REVERTED DL {FS_REVERT_DL} · history only'}; re-based DL {REBASE_DL}) — the +10 % stop counts the "
         f"funding paid; each funding-fired stop vs the price-only stop on the same fill, under the take profit that fill ran (price TP before "
         f"the DL {NET_DL} deploy · net TP from it, real funding)", ""]
    if since_ms is None:
        since_ms = _GK.dl_deploy_ms(FS_DL, lag_min=10, label="FB_FUNDING_STOP")
    if since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {FS_DL} commit is not in git yet; nothing is counted.", ""]
    if net_floor_ms == "auto":
        net_floor_ms = _GK.dl_deploy_ms(NET_DL, lag_min=10, label="FLATBASE net TP")
    nfn = walk_fn or _ntp().walk_fill
    cc = c[c.o >= pd.Timestamp(int(since_ms), unit="ms")] if len(c) else c
    keep, ox = _GK.split_operator_closed(cc) if len(cc) else (cc, cc)
    rec = (st or {}).get(FS_KEY)
    if rec is not None and not (isinstance(rec, dict) and {"state", "detail", "run_at"} <= set(rec)):
        return L + [f"⚠ frozen {FS_KEY} record damaged — operator restore needed; not re-decided.", ""]
    n_stop = int((keep.close_reason.astype(str) == "STOP_LOSS").sum()) if len(keep) else 0
    fired = [r for r in keep.itertuples() if fs_fired(r)]
    bud, D, C, O, stopped, n_net = LS.Budget(), [], [], [], False, 0
    for r in fired:
        bars = bars_fn(r.pair, int(r.te), now_ms) if bars_fn else fetch_bars_1m(r.pair, int(r.te), now_ms, bud)
        stopped |= bars is None
        why, v = walk_tp(bars, float(r.E), int(r.te), TP_GROSS) if bars else ("UNPRICED", np.nan)
        q = pd.to_numeric(r.quantity, errors="coerce")
        paid = float(r.funding_fee_usd) / (float(r.E) * float(q)) * 100 if (q == q and q > 0) else np.nan
        tc = pd.to_datetime(str(r.closed_at).replace(" ", "T")[:19], format="ISO8601", errors="coerce")
        if bars and tc == tc:   # (607 review) a 1m high ≥ the +10 % level from the fill through the exit minute = a price-level stop (or a wick
            ce = int(tc.value // 1_000_000) // MIN1 * MIN1   # live polling rode through) — not a funding-fired stop: out, never counted
            lvl = float(r.E) * (1 + STOP_GROSS / 100)
            if any(int(b[0]) <= ce and float(b[2]) >= lvl for b in bars if int(b[0]) >= int(r.te) // MIN1 * MIN1 + MIN1):
                L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} booked {r.pct:+.2f} → the +10 % level traded before / at the exit — a price-level stop, not counted")
                continue
        if bars and net_floor_ms is not None and int(r.te) >= int(net_floor_ms):   # 🔁 (656) this fill ran the NET take profit
            try:
                w = nfn(str(r.pair), int(r.te), float(r.E), TP_GROSS, STOP_GROSS, now_ms, "fill")
            except Exception:
                w, stopped = None, True
            if isinstance(w, dict):
                a, why = float(w["NTP_PSL_net"]), f"net TP · {w['NTP_PSL_why']}"   # funding to its own exit already inside
                d, cut = float(r.pct) - a, a > 0
                D.append(d); C.append(cut); O.append(r.o); n_net += 1
                L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} booked {r.pct:+.2f} · price-only stop ({why}) {a:+.2f} · Δ {d:+.2f}"
                         + f" · model with the funding stop {w['NTP_why']} {float(w['NTP_net']):+.2f}" + (" · CUT" if cut else ""))
                continue
            if w == "NO_DATA" and now_ms > int(r.te) + (MAX_H + 24) * HOUR:
                L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} → NOT_EVALUABLE (no complete price path) — out of the read")
                continue
            L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} booked {r.pct:+.2f} → net-TP path pending / unpriced — holds the read")
            D.append(np.nan); C.append(False); O.append(r.o)
            continue
        if bars is not None and paid != paid and now_ms > int(r.te) + (MAX_H + 24) * HOUR:
            L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} → NOT_EVALUABLE (no quantity on the row) — out of the read")
            continue
        if v == v and paid == paid:
            a = v + paid                                       # the price-only stop's net, charged the funding this row paid (≤ the real one)
            d, cut = float(r.pct) - a, a > 0
            D.append(d); C.append(cut); O.append(r.o)
            L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} booked {r.pct:+.2f} (funding {paid:+.2f}) · price-only {why} {a:+.2f} · Δ {d:+.2f}" + (" · CUT" if cut else ""))
            continue
        if bars is not None and paid == paid and now_ms > int(r.te) + (MAX_H + 24) * HOUR:
            L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} → NOT_EVALUABLE (no complete price path) — out of the read")
            continue
        L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} booked {r.pct:+.2f} → {why} (pending / unpriced — holds the read)")
        D.append(np.nan); C.append(False); O.append(r.o)
    dd, cc2, oo = [], [], []
    for d, cu, o in zip(D, C, O):
        if d != d:
            break
        dd.append(d); cc2.append(cu); oo.append(o)
    state, detail = fs_verdict(dd, cc2)
    hold = []
    if stopped:
        hold.append("a kline fetch stopped this run")
    if len(dd) >= FS_N and (newest is None or newest < max(oo[:FS_N]) + pd.Timedelta(minutes=WAIT_MIN)):
        hold.append(f"newest export < the last read fill + {WAIT_MIN} min (an earlier-opened fill could still be open)")
    live = _ntp().live_stop_counts_funding()   # ⛔ (685) reverted → history only: never freezes a verdict on a rule that no longer runs
    if live and rec is None and state != "COLLECTING" and not hold and st is not None and state_path:
        rec = dict(state=state, detail=detail, run_at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"))
        st[FS_KEY] = rec
        NF.du_save_state(st, state_path)
    L.append(f"  cohort: CLOSED fills opened ≥ {pd.Timestamp(int(since_ms), unit='ms'):%Y-%m-%d %H:%M} UTC · {_GK.operator_closed_line(ox)} · "
             f"stops {n_stop} · funding-fired {len(fired)} · priced {len(dd)}" + (f" ({n_net} under the net TP)" if n_net else ""))
    L.append(f"**Frozen read ({rec['run_at']}): {rec['state']}** — {rec['detail']}" if rec else f"Now: ⏳ {state} — {detail}")
    if not live:
        L.append(f"  ⛔ REVERTED — DECISION_LOG {FS_REVERT_DL} (2026-12-02, operator): flatbase_stop_counts_funding OFF (the price-only +10 % stop again) on "
                 "the first 4 priced funding-fired stops (Σ Δ −21.8 pts, 2 cut winners: LAYER, MOVE; a 5th could not lift Σ above 0). History only — "
                 "never frozen; fills opened after the revert are never funding-fired.")
    if live and hold and not rec and state != "COLLECTING":
        L.append("  ⏸ freezing deferred: " + " · ".join(hold) + " — re-checked next run.")
    L.append("  Evidence (never counted): reports/FUNDING_STOP_2026-11-21.md — real 28 · +3.09 → +3.14 (KERNEL only) · backtest 545 · +1.14 → +1.15 %/fill, "
             "max drawdown −41.3 → −37.5 %, 74 saved / 1 cut.")
    return L + [""]


if __name__ == "__main__":
    print("\n".join(run()))
