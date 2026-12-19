#!/usr/bin/env python3
"""👁🌊 Scout — DIST_THIN_CRASH: DISTRIBUTION_SHORT fills on THIN coins (24 h $ volume ≤ $48.5M) while BTC is in the bear-crash state
(DECISION_LOG 724, operator 2026-12-11 "yes register it, reviews, commit and push"; OBSERVE only — alert-only, never changes config).

ORIGIN     reports/B29_CRASH_PAIR_2026-12-11.md (+ _PREREG.md, scripts/B29_CRASH_PAIR_2026-12-11.py): inside the crash cell only H5 (thin coin)
           had a CI excluding 0 and agreed with the real batch — but it FAILS the 95 % leg of the expectancy bar (CI −3.57 … +0.63) and is
           1 of 24 pre-registered reads → an OBSERVE line, frozen now, never re-fit.
COHORT     every CLOSED real DISTRIBUTION_SHORT fill opened ≥ DEPLOY_UTC (None → the DL 724 commit + 10 min from git, else NOT EVALUABLE),
           orders exports (paper + live, dedup (opened_at, pair, direction), CLOSED wins), operator-closed out, ON TODAY'S STACK
           (scripts/today_stack_723.dist_today_stack: RSI1h ≥ 74.07 (DL 586) + DIST_CRASH_FUNDING (DL 651) with the live config), net % =
           the booked % re-priced with the modelled slippage (scout_exh_wide_585.net_of — the DL 586 gate's net; Exit B unchanged since 586).
CRASH      at the fill's open: BTC last CLOSED 1d EMA50 < EMA200 (services.market_crash._ema, leg ③; the engine's ≤ 399 closed days, ≥ 220
           needed) ∧ the last closed daily close ≤ −20 % below the max high of the 30 closed days ending with it
           (services.distribution.btc_dd30) — the reads of reports/B29_SHORT_CRASH_PAUSE_2026-12-11. BTC 1d from public fapi klines (one
           budgeted request per UTC day, cached, stops on 418 / 429 / 403) merged with the local 5m cache. Unreadable → UNREAD (listed,
           never counted). The stamp entry_btc_off30d_high_pct is shown beside the helper's dd30 as a cross-check only.
EPISODE    crash-state UTC-day runs merged over gaps of ≤ 3 days (as reports/B29_SHORT_CRASH_PAUSE_2026-12-11). An episode "starts after the deploy" when its first day's 00:00 UTC ≥
           the deploy floor.
TAG        crash state ∧ entry_pair_volume_24h_usd ≤ 48.5e6 (the study's engine-stamp cut). Crash fill without a usable stamp → UNSCORED
           (listed, never counted). Untagged crash = crash ∧ stamp > 48.5e6.
🔒 GATE    (frozen 2026-12-11, alert only, never auto). Counted = the closed fills in open-time order up to the first still-OPEN fill (an open
           fill ends the prefix). The first prefix where the TAGGED fills reach ≥ 15 on ≥ 8 UTC days across ≥ 2 crash episodes that start
           after the deploy → CANDIDATE (filter candidate, operator decides) iff tagged WR < 35 % (the DIST breakeven pinned in the study)
           ∧ tagged avg < 0 · else RETIRE iff tagged avg ≥ the untagged crash avg (same prefix) · else KEEP OBSERVING → read again when the
           tagged fills reach 30 (same rules; a third outcome KEEP at 30 is final — the operator reviews). Before: COLLECTING n/15 · days ·
           episodes. Each read is written ONCE to reports/.dist_thin_crash_gate.json (key DIST_THIN_CRASH@724) and never re-read.
           Shown beside it: one-size daily compound (DL 503, X = invest 0.5 × 0.24375 × 5) with vs without the tagged fills.
🔁 RE-BASED 2026-12-19 (DECISION_LOG 794): DIST Exit B → the trail (DL 792) → the cohort = TRAIL fills only (distribution_trail_k > 0; the
           booked % IS the live exit) opened ≥ the LATER of DEPLOY_UTC / the DL 724 commit + 10 min and the DL 792 commit + 10 min (either missing
           → NOT EVALUABLE; episodes "after the deploy" use that floor); fresh state file reports/.dist_thin_crash_gate_rb792.json (the Exit B-era
           file is kept, never read). ⚠ BE_WR 0.35 stays the pre-committed Exit B breakeven (the trail books smaller wins → its breakeven is
           higher → the CANDIDATE leg leans conservative); re-freezing it is the operator's call.
Usage      venv/bin/python -I scripts/scout_dist_thin_crash_724.py [--since ISO (DRY-RUN, in-sample, the gate is not read)] [export.csv …]"""
import bisect
import json
import os
import sys
import time

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)

DL = 724
REBASE_DL = 792   # 🔁 (DECISION_LOG 794) DIST Exit B → the trail → fresh count from the DL 792 deploy + 10 min (fresh _rb792 state file)
KEY = "DIST_THIN_CRASH"
# ⚠ PLACEHOLDER — set to the DECISION_LOG 724 deploy (push time, UTC), e.g. "2026-12-11 19:30". None = the DL 724 commit + 10 min from git.
DEPLOY_UTC = None
SLEEVE = "DISTRIBUTION_SHORT"
VOL_COL = "entry_pair_volume_24h_usd"
VOL_CUT = 48.5e6                 # the study's engine-stamp cut (B29_CRASH_PAIR §2, ≈ the 1h-kline 37.15M non-crash median)
MERGE_GAP = 3                    # episodes: runs merged over gaps ≤ 3 days (B29_SHORT_CRASH_PAUSE)
DD_CUT = -20.0                   # BTC ≤ −20 % below its 30-day high (DL 651 read)
N_GATE, DAYS_GATE, EP_GATE, N_SECOND = 15, 8, 2, 30
BE_WR = 0.35                     # DIST breakeven WR pinned in the study
EMA_DAYS = 399                   # engine: 400-bar 1d fetch incl. the open bar → ≤ 399 closed days; ≥ D_SLOW + 20 needed
DAY = 86_400_000
STATE = os.path.join(_R, "reports", ".dist_thin_crash_gate_rb792.json")
CACHE_DIR = os.path.join(_R, "reports", "backtest_cache", "dist_thin_crash_724")
COLS = ("opened_at", "closed_at", "pair", "direction", "status", "entry_strategy", "pnl", "pnl_percentage", "close_reason",
        "notional_value", "entry_dist_model_slip_pct", "entry_dist_q5_usd", "entry_depth_mode", "entry_depth_walk_pct",
        "entry_funding_rate", "entry_dist_rsi1h", VOL_COL, "entry_btc_off30d_high_pct", "distribution_trail_k")
NEVER_FILLED = {"CANCELLED", "CANCELED", "FAILED", "REJECTED", "EXPIRED"}
EVIDENCE = ("backtest crash cell thin 32 · 28 % · −1.54 vs 21 · 57 % · +2.76 · volume terciles −0.88 / −0.04 / +2.23 · pre-batch crash "
            "zone 21 · −1.47 (negative in 5 of 6 episodes) · this batch 12 · −0.52 vs 5 · +1.20 (1h-kline cut) · fails the 95 % leg "
            "(day CI −3.57 … +0.63) · 1 of 24 pre-registered reads · related: Route B S2-b (DIST into a thin full-book ask)")


# ═══════════════════════════ pure core ═══════════════════════════
def _fin(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def crash_state(bear, dd):
    """True / False / None (unreadable). PURE."""
    if bear is None or dd is None:
        return None
    return bool(bear is True and dd <= DD_CUT + 1e-12)


def tag(crash, vol):
    """THIN (the tag) · THICK (untagged crash) · NONCRASH · UNSCORED (crash, no usable volume stamp) · UNREAD (crash state unknown). PURE."""
    if crash is None:
        return "UNREAD"
    if not crash:
        return "NONCRASH"
    v = _fin(vol)
    if v is None or v <= 0:
        return "UNSCORED"
    return "THIN" if v <= VOL_CUT else "THICK"


def day_states(rows):
    """{UTC day number: (bear, dd30, state)} for every day whose state the 1d rows can judge (rows [[open ms, o, h, l, c, …]]). The state of
    day d uses the days CLOSED before d 00:00 (= the engine's read at any time inside d). PURE."""
    from services import market_crash as MC
    from services.distribution import btc_dd30
    rows = sorted({int(r[0]): r for r in rows or []}.values(), key=lambda r: int(r[0]))
    if not rows:
        return {}
    t = [int(r[0]) for r in rows]
    need = MC.D_SLOW + 20
    out = {}
    for d in range(t[0] // DAY + 1, t[-1] // DAY + 2):
        now = d * DAY
        i = bisect.bisect_right(t, now - DAY)               # rows[:i] closed by `now`
        closed = rows[max(0, i - EMA_DAYS):i]
        bear = None
        if len(closed) >= need and int(closed[-1][0]) == now - DAY:    # the last closed day must be present (no stale close)
            dc = [float(r[4]) for r in closed]
            bear = MC._ema(dc, MC.D_FAST) < MC._ema(dc, MC.D_SLOW)
        dd = btc_dd30(rows[max(0, i - 40):i], now) if i and int(rows[i - 1][0]) == now - DAY else None
        out[d] = (bear, dd, crash_state(bear, dd))
    return out


def episodes(states, gap=MERGE_GAP):
    """{day: state bool / None} → [(first day, last day)] crash-state runs MERGED over gaps of ≤ `gap` non-crash days (3 — as
    reports/B29_SHORT_CRASH_PAUSE_2026-12-11 did: d − last ≤ 4 joins). PURE."""
    days = sorted(d for d, s in states.items() if s is True)
    runs = []
    for d in days:
        if runs and d - runs[-1][1] <= gap + 1:
            runs[-1][1] = d
        else:
            runs.append([d, d])
    return [tuple(r) for r in runs]


def episode_of(day, runs):
    for a, b in runs:
        if a <= day <= b:
            return a
    return None


def _st(s):
    """state value from day_states' tuple or a plain bool (tests pass plain bools)."""
    return s[2] if isinstance(s, tuple) else s


STALE_OPEN_MS = 7 * DAY           # an OPEN row older than this is not a live position (DIST 24 h / FB 72 h holds) → listed, not blocking


def build_rows(closed, open_o, floor_ms, states, holds=(), now_ms=None):
    """→ (counted rows in open order, pause note or None, stale opens). closed = today's-stack frame (o, pair, net, tc, vol, stamp_dd);
    open_o = open times of still-OPEN fills; holds = [(open time, why)] fills whose counted value is not final yet (no net % / booked but
    not re-walked / pending) — each ENDS the prefix like an open fill, so a later fix can never flip an earlier read. An OPEN row older than
    7 days at now_ms is a stale export row → listed ("stale open — check"), never blocking. PURE given now_ms."""
    floor = pd.Timestamp(int(floor_ms), unit="ms")
    now = pd.Timestamp(int(now_ms), unit="ms") if now_ms is not None else pd.Timestamp.utcnow().tz_localize(None)
    stops, stale = [], []
    for o in (open_o or []):
        o = pd.Timestamp(o)
        if o < floor:
            continue
        if now - o > pd.Timedelta(milliseconds=STALE_OPEN_MS):
            stale.append(o)
        else:
            stops.append((o, "fill still open"))
    stops += [(pd.Timestamp(o), why) for o, why in (holds or []) if pd.Timestamp(o) >= floor]
    stops.sort(key=lambda x: x[0])
    stop = stops[0][0] if stops else None
    st = {d: _st(s) for d, s in states.items()}
    runs = episodes(st)
    rows = []
    sub = closed[closed.o >= floor].sort_values(["o", "pair"]) if len(closed) else closed
    for r in sub.itertuples():
        if stop is not None and r.o >= stop:
            break
        day = int(pd.Timestamp(r.o).value // 10**6) // DAY
        c = st.get(day)
        tg = tag(c, getattr(r, "vol", None))
        ep = episode_of(day, runs) if c else None
        rows.append(dict(o=r.o, pair=r.pair, net=float(r.net), tc=int(r.tc), day=day, crash=c, vol=_fin(getattr(r, "vol", None)), tag=tg,
                         ep=ep, ep_new=(ep is not None and ep * DAY >= int(floor_ms)),
                         dd=(states.get(day)[1] if isinstance(states.get(day), tuple) else None),
                         stamp_dd=_fin(getattr(r, "stamp_dd", None))))
    note = f"{stop:%m-%d %H:%M} {stops[0][1]} — it and later-opened fills wait" if stop is not None else None
    return rows, note, sorted(stale)


def cohort(rows, which):
    return [r for r in rows if r["tag"] == which]


def stats(g):
    """N · WR · avg · Σ · days · episodes (all / new) of a cohort. PURE."""
    x = np.array([r["net"] for r in g], float)
    if not len(x):
        return dict(n=0, wr=float("nan"), avg=float("nan"), sum=0.0, days=0, eps=0, eps_new=0)
    return dict(n=len(x), wr=float((x > 0).mean()), avg=float(x.mean()), sum=float(x.sum()), days=len({r["day"] for r in g}),
                eps=len({r["ep"] for r in g if r["ep"] is not None}), eps_new=len({r["ep"] for r in g if r["ep_new"]}))


def fmt(s):
    if not s["n"]:
        return "0"
    return (f"{s['n']} · {s['wr']:.0%} · {s['avg']:+.2f} · Σ {s['sum']:+.2f} · {s['days']} d · {s['eps']} ep"
            + (f" ({s['eps_new']} new)" if s.get("eps_new") is not None else ""))


def judge(rows):
    """the frozen rules on one prefix → (verdict, text). PURE."""
    t, u = stats(cohort(rows, "THIN")), stats(cohort(rows, "THICK"))
    txt = f"tagged {fmt(t)} vs untagged crash {fmt(u)}"
    if t["wr"] < BE_WR and t["avg"] < 0:
        return "CANDIDATE", f"{txt} → WR < {BE_WR:.0%} ∧ avg < 0 → FILTER CANDIDATE (operator decides)"
    if u["n"] and t["avg"] >= u["avg"]:
        return "RETIRE", f"{txt} → tagged avg ≥ untagged crash avg → retire the line"
    return "KEEP", f"{txt} → neither bar met" + ("" if u["n"] else " (no untagged crash fill to compare)")


def gate(rows, read15_frozen=False):
    """→ dict(status, read15 (v, txt, n_rows) | None, final (v, txt) | None). The first prefix where tagged ≥ 15 on ≥ 8 days across ≥ 2
    NEW episodes is read; KEEP there → read again at the first prefix with tagged ≥ 30 (final). read15_frozen = a KEEP read at 15 is
    already frozen → only the read at 30 is looked for. PURE."""
    out = dict(read15=None, final=None)
    done15 = bool(read15_frozen)
    tagged = []
    for k, r in enumerate(rows):
        if r["tag"] != "THIN":
            continue
        tagged.append(r)
        s = stats(tagged)
        if not done15:
            if s["n"] >= N_GATE and s["days"] >= DAYS_GATE and s["eps_new"] >= EP_GATE:
                v, txt = judge(rows[:k + 1])
                out["read15"], done15 = (v, txt, k + 1), True
                if v != "KEEP":
                    out["final"] = (v, f"read at {s['n']} tagged: {txt}")
                    break
        elif s["n"] >= N_SECOND:
            v, txt = judge(rows[:k + 1])
            out["final"] = (v, f"read again at {s['n']} tagged: {txt}" + (" — final KEEP at 30: operator reviews" if v == "KEEP" else ""))
            break
    s = stats(tagged)
    out["status"] = (f"KEEP OBSERVING — read again at {N_SECOND} tagged (now {s['n']})" if done15 else
                     f"COLLECTING {s['n']}/{N_GATE} tagged · {s['days']}/{DAYS_GATE} days · {s['eps_new']}/{EP_GATE} new episodes")
    return out


def gate_lines(rows, state_path, now_ms=None):
    """🔒 each read frozen ONCE in state_path[KEY@DL] (read15 when it is KEEP, verdict when decided); a frozen verdict is shown and never
    re-read. Never raises on the state file."""
    key = f"{KEY}@{DL}"
    st = {}
    if state_path and os.path.exists(state_path):
        try:
            with open(state_path) as f:
                st = json.load(f) or {}
        except Exception:
            return [f"🔒 gate: ⚠ state file unreadable ({os.path.basename(state_path)}) — not read this run"]
    z = dict(st.get(key)) if isinstance(st.get(key), dict) else {}
    if z.get("verdict"):
        return [f"🔒 FROZEN ({z.get('at')}): **{z['verdict']}** — {z.get('text')}"]
    g = gate(rows, read15_frozen=bool(z.get("read15")))
    at = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime((now_ms or time.time() * 1000) / 1000))
    L, dirty = [], False
    if z.get("read15"):
        L.append(f"🔒 read at {N_GATE} (frozen {z['read15'].get('at')}): {z['read15']['verdict']} — {z['read15']['text']}")
    elif g["read15"] is not None:
        z["read15"] = dict(verdict=g["read15"][0], text=g["read15"][1], at=at)
        dirty = True
        L.append(f"🔒 read at {N_GATE} (alert only): **{g['read15'][0]}** — {g['read15'][1]}")
    if g["final"] is not None:
        z.update(verdict=g["final"][0], text=g["final"][1], at=at)
        dirty = True
        L.append(f"🔒 gate (frozen, alert only): **{g['final'][0]}** — {g['final'][1]}")
    else:
        L.append(f"🔒 gate (frozen, alert only): ⏳ {g['status']}")
    if dirty and state_path:
        try:
            st[key] = z
            tmp = f"{state_path}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump(st, f, indent=1)
            os.replace(tmp, state_path)
        except OSError:
            L.append("  ⚠ verdict not saved — not frozen, re-read next run")
    return L


def dcr_pair(rows, X, d0, d1):
    """one-size DCR %/day over every calendar day d0 … d1: all counted fills vs without the tagged ones. PURE."""
    import today_stack_723 as TS
    if not rows:
        return float("nan"), float("nan")
    a = [r for r in rows]
    b = [r for r in rows if r["tag"] != "THIN"]
    f = lambda g: TS.dcr([r["net"] for r in g], [r["tc"] for r in g], d0, d1, X) if g else 0.0
    return f(a), f(b)


# ═══════════════════════════ loaders (files / network) ═══════════════════════════
def load(paths=None):
    """→ (closed frame, open open-times, operator-closed n). DIST fills from every orders export (paper + live), dedup (opened_at, pair,
    direction) — a CLOSED row wins, then the newest export; never-filled out; operator-closed out (scout_gatekit)."""
    import export_glob as EG
    import scout_exh_wide_585 as W
    import scout_gatekit as GK
    paths = paths if paths is not None else sorted({p for pat in W.PATTERNS for p in EG.glob_exports(pat)}, key=os.path.getmtime)
    fr = []
    for k, f in enumerate(paths):
        try:
            x = pd.read_csv(f, low_memory=False, usecols=lambda c: c in COLS)
        except Exception:
            continue
        fr.append(x.reindex(columns=list(COLS)).assign(_m=k))
    if not fr:
        return pd.DataFrame(columns=list(COLS) + ["o"]), [], 0
    a = pd.concat(fr, ignore_index=True)
    a = a[(a.entry_strategy.astype(str) == SLEEVE) & (a.direction.astype(str).str.upper() == "SHORT")]
    a = a.assign(_k=a.opened_at.astype(str).str.replace(" ", "T").str[:19], _c=(a.status.astype(str).str.upper() == "CLOSED").astype(int))
    a = a.sort_values(["_c", "_m"], kind="stable").drop_duplicates(["_k", "pair", "direction"], keep="last")
    a = a[~a.status.astype(str).str.upper().isin(NEVER_FILLED)].copy()
    a["o"] = pd.to_datetime(a._k, errors="coerce")
    a = a[a.o.notna()]
    opn = [o for o, c in zip(a.o, a._c) if not c]
    c = a[a._c == 1]
    c = c[(pd.to_numeric(c.distribution_trail_k, errors="coerce") > 0).values]   # 🔁 (794) trail rows only (an Exit B row → out)
    ox = GK.operator_closed_mask(c)
    return c[~ox.values].sort_values("o").reset_index(drop=True), opn, int(ox.sum())


def btc_rows(now_ms=None, fetch=True):
    """BTC 1d rows: public fapi klines (the 500 CLOSED days before today, one cached request per UTC day, budgeted, stops on 418 / 429 / 403)
    merged over the local 5m cache (scripts/today_stack_723.btc_daily_rows, no fetch)."""
    import today_stack_723 as TS
    rows = {int(r[0]): r for r in TS.btc_daily_rows(fetch=False)}
    if fetch:
        try:
            import scout_long_stop4 as LS
            now = int(now_ms) if now_ms is not None else int(time.time() * 1000)
            start = (now // DAY - 500) * DAY
            for q in LS.fapi_klines("BTCUSDT", "1d", start, 500, LS.Budget(), CACHE_DIR, now) or []:
                rows[int(q[0])] = [int(q[0]), float(q[1]), float(q[2]), float(q[3]), float(q[4])]
        except Exception:
            pass
    return [rows[k] for k in sorted(rows)]


def today_stack(closed, btc):
    """→ (frame o, pair, net, tc, vol, stamp_dd · blocked [(pair, o, code)] · no-net [(pair, o)]) — scripts/today_stack_723 DIST builder."""
    import scout_exh_wide_585 as W
    import today_stack_723 as TS
    if not len(closed):
        return pd.DataFrame(columns=["o", "pair", "net", "tc", "vol", "stamp_dd"]), [], []
    nets = [W.net_of(r, "entry_dist_model_slip_pct", "entry_dist_q5_usd") for r in closed.itertuples()]
    a = closed.assign(net=nets)
    nonet = [(r.pair, r.o) for r in a.itertuples() if r.net is None or r.net != r.net]
    a = a[[x is not None and x == x for x in a.net]]
    k, blocked, _ = TS.dist_today_stack(a, btc)
    tc = [TS._close_ms(r, int(pd.Timestamp(r.o).value // 10**6)) for r in k.itertuples()]
    out = pd.DataFrame(dict(o=k.o.values, pair=k.pair.values, net=k.net.astype(float).values, tc=tc,
                            vol=pd.to_numeric(k[VOL_COL], errors="coerce").values,
                            stamp_dd=pd.to_numeric(k["entry_btc_off30d_high_pct"], errors="coerce").values))
    return out, blocked, nonet


def deploy_ms():
    import scout_gatekit as GK
    if DEPLOY_UTC:
        return GK.rebased_floor_ms(int(pd.Timestamp(DEPLOY_UTC).value // 1_000_000), REBASE_DL)   # 🔁 (794)
    return GK.rebased_floor_ms(GK.dl_deploy_ms(DL, lag_min=10, label="DIST_THIN_CRASH_724"), REBASE_DL)   # 🔁 (794) the later of both


# ═══════════════════════════ report ═══════════════════════════
def report(floor_ms, paths=None, now_ms=None, btc=None, dry_run=False, state_path=None, fetch=True):
    """→ printed lines. Never raises."""
    import today_stack_723 as TS
    head = [f"## 👁🌊 DL {DL} DIST_THIN_CRASH — DIST shorts on thin coins (24 h vol ≤ ${VOL_CUT / 1e6:g}M) in the BTC bear crash (OBSERVE, alert only)",
            f"tag: BTC last closed 1d EMA50 < EMA200 ∧ BTC ≤ {DD_CUT:g} % below its 30-day high (closed days; market_crash leg ③ + "
            f"distribution.btc_dd30) ∧ {VOL_COL} ≤ {VOL_CUT:.4g} · cohort on today's stack (RSI1h ≥ 74.07 + DL 651), net = re-priced booked % (the DL 792 trail; 🔁 794 trail rows only)",
            f"registration evidence (in-sample, NEVER counted): {EVIDENCE}"]
    try:
        if floor_ms is None:
            return head + [f"⚠ NOT EVALUABLE — DEPLOY_UTC is not set and the DECISION_LOG {DL} commit is not in git yet; nothing is counted.", ""]
        closed, opn, n_ox = load(paths)
        btc = btc if btc is not None else btc_rows(now_ms, fetch=fetch)
        states = day_states(btc)
        k, blocked, nonet = today_stack(closed, btc)
        rows, note, stale = build_rows(k, opn, floor_ms, states, holds=[(o, f"{p.replace('USDT', '')} has no net % yet") for p, o in nonet], now_ms=now_ms)
        since = pd.Timestamp(int(floor_ms), unit="ms")
        X = TS.one_size_x("distribution_invest_mult", 0.5)
        fl = pd.Timestamp(int(floor_ms), unit="ms")
        blk = [b for b in blocked if pd.Timestamp(b[1]) >= fl]
        L = head + [(f"🧪 DRY-RUN (cohort from {since:%Y-%m-%d %H:%M} UTC — in-sample, the frozen gate is NOT read)" if dry_run else
                     f"cohort: CLOSED {SLEEVE} fills opened ≥ {since:%Y-%m-%d %H:%M} UTC" + (" (DEPLOY_UTC)" if DEPLOY_UTC else f" (the later of the DL {DL} / {REBASE_DL} commits + 10 min — 🔁 794)"))
                    + f" · counted {len(rows)} · out by today's filters {len(blk)} · operator-closed out {n_ox}"]
        th, tk, nc = stats(cohort(rows, "THIN")), stats(cohort(rows, "THICK")), stats(cohort(rows, "NONCRASH"))
        L.append(f"  THIN in crash (tagged): {fmt(th)}")
        L.append(f"  THICK in crash (untagged): {fmt(tk)}")
        L.append(f"  not in the crash state: {fmt(nc)}")
        runs = episodes({d: s[2] for d, s in states.items()})
        if runs:
            last = runs[-1]
            L.append(f"  crash episodes (runs merged over gaps ≤ 3 days): {len(runs)} in the BTC data · latest "
                     f"{pd.Timestamp(last[0] * DAY, unit='ms'):%Y-%m-%d} → {pd.Timestamp(last[1] * DAY, unit='ms'):%Y-%m-%d}"
                     f" · new since the floor {sum(1 for a, _ in runs if a * DAY >= int(floor_ms))}")
        t_net = [r["net"] for r in cohort(rows, "THIN")]
        if len(t_net) >= 2:
            loo = [(sum(t_net) - x) / (len(t_net) - 1) for x in t_net]
            L.append(f"  LOO tagged avg: {min(loo):+.2f} … {max(loo):+.2f}")
        if rows:
            d1 = pd.Timestamp(max(r["tc"] for r in rows), unit="ms").normalize()
            a, b = dcr_pair(rows, X, since.normalize(), d1)
            L.append(f"  daily compound at one size X {X:.4f} ({since:%m-%d} → {d1:%m-%d}): all counted {a:+.3f} → without the tagged {b:+.3f} %/day")
        sc = [r for r in rows if r["crash"] and r["stamp_dd"] is not None and r["dd"] is not None]
        if sc:
            ok = sum(1 for r in sc if abs(r["stamp_dd"] - r["dd"]) <= 0.5)
            L.append(f"  stamp cross-check: entry_btc_off30d_high_pct within 0.5 pt of the helper's closed-day dd30 on {ok} / {len(sc)} crash fills "
                     "(the helper decides)")
        cov = [r for r in rows if r["crash"]]
        L.append(f"  {VOL_COL} coverage on crash fills: {sum(1 for r in cov if r['tag'] in ('THIN', 'THICK'))} / {len(cov)}")
        for lab, tg in (("UNSCORED (no volume stamp, never counted)", "UNSCORED"), ("UNREAD (crash state unreadable, never counted)", "UNREAD")):
            g = cohort(rows, tg)
            if g:
                L.append(f"  {lab}: " + ", ".join(f"{r['pair'].replace('USDT', '')} {pd.Timestamp(r['o']):%m-%d}" for r in g[:12]))
        if nonet:
            L.append("  no net % (out): " + ", ".join(f"{p.replace('USDT', '')} {pd.Timestamp(o):%m-%d}" for p, o in nonet[:8]))
        if blk:
            L.append("  out by today's filters: " + ", ".join(f"{p.replace('USDT', '')} {pd.Timestamp(o):%m-%d} {c}" for p, o, c in blk[:10]))
        if note:
            L.append(f"  ⏸ {note}")
        if stale:
            L.append("  stale open — check (open > 7 days in the exports, not blocking): " + ", ".join(f"{pd.Timestamp(o):%m-%d %H:%M}" for o in stale[:8]))
        if not dry_run:
            L += gate_lines(rows, state_path if state_path is not None else STATE, now_ms)
        return L + [""]
    except Exception as e:
        return head + [f"unreadable ({type(e).__name__}: {str(e)[:100]})", ""]


def run(now_ms=None, paths=None, floor_ms=None):
    return report(floor_ms if floor_ms is not None else deploy_ms(), paths=paths, now_ms=now_ms)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=None, help="DRY-RUN cohort start (in-sample sanity check; the gate is not read)")
    ap.add_argument("paths", nargs="*")
    ar = ap.parse_args()
    if ar.since:
        print("\n".join(report(int(pd.Timestamp(ar.since).value // 1_000_000), paths=(ar.paths or None), dry_run=True)))
    else:
        print("\n".join(run(paths=(ar.paths or None))))
