#!/usr/bin/env python3
"""⛔ RETIRED 2026-12-26 (DECISION_LOG 842): decided DROP at its 30-case read, no longer run; kept because the ENCORE scouts (677) import its functions.

🔁🎤 Scout — HT_ENCORE: a possible NEW sleeve that buys the coin AGAIN after WILLY_HT sold at +6 (DECISION_LOG 668, operator 2026-11-29 after EVAA ran
+129 % from HT's entry: "i want to insist around EVAA … trades like this can be game changers" · "entering as new sleeve not as HT" · "yes build the
observe line"). OBSERVE only — HT's own +6 exit is unchanged, nothing trades, public fapi data only.

RULE ①  (deciding)  after the +6 touch, the first finished 5m candle (≥ 5 min after the touch, ≤ 24 h) that closes ≥ +10 % above HT's entry → buy at the next
        1m open; sell when price falls 4 × the 15m ATR14 (frozen at the re-entry) from its best price so far, at −10 % net, or 24 h after the re-entry.
② (shown, never deciding)  price dips below +2 % after the touch, then a 5m candle closes back above +6 % → buy; 4 × ATR trail, −6 % stop, 24 h.
Also shown, never deciding: ① with a 3 × / 5 × ATR trail (EVAA 11-29: 27.5 % vs 29.3 % of trail width decided +42 or +103) · the volume split
        (24 h volume ÷ its 7-day daily average ≤ 1.582 at the re-entry: the best backtest separator, 1D luck p 0.12; EVAA 11-29 = 1.91 would NOT pass).
CASES   every HT setup that touches +6 before −4 within 24 h: REAL fills (booked +6 TP) and the setups HT's FILTERS refused (FAILED_SPIKE / NEAR_HIGH /
        BURST only — not FUNDING_GUARD / DEPTH_GUARD refusals; decisions BLOCKED rows, entry = refusal + 8 s at the decision price + 0.10 %, HT's +6 / −4 walk on 1m). A re-entry that overlaps an earlier counted one of
        that coin is SHADOWED, judged in re-entry order (the live bot holds one position per coin). Only cases opened ≥ the DL 668 commit decide; earlier REAL ones = IN-SAMPLE.
PRICE   1m public klines; taker 0.05 + 0.10 slip on entry and on market exits, a gap books the open, real funding (a long pays a positive rate).
        ⚠ Stated deviation: the study's costs (0.05 / 0.10) are kept so the line is the same ruler as the 310 backtest cases.
CONTROL (ex-funding, like the case side of the paired difference) the same exit bought at a RANDOM minute of the same 24 h window (10 draws per case, seeded by the coin and the touch minute).
🔒 READ  frozen ONCE (reports/SCOUT_HT_ENCORE_668.json, gitignored), cases in HT-open order: at the first prefix with N ≥ 30 on ≥ 8 UTC days —
        PASS = average WITHOUT its single best case > 0 ∧ mean (case − its control) > 0 → PAPER CANDIDATE (operator decides: small-size paper sleeve).
        Not PASS but the plain average > 0 → EXTEND once to 60 cases (same PASS test, else DROP). Plain average ≤ 0 at 30 → DROP.
        Resampled from the backtest: PAPER CANDIDATE 49 % if the backtest edge is real, 24 % if the edge is zero, 18 % at the random-minute level —
        a weak gate by nature (3 or 4 giants carry every average), so the operator also reads both averages and the top-coin share.
EVIDENCE (in-sample; reports/HT_CONT_2026-11-29_PREREG.md, HT_CONT_2026-11-29_cells.csv — 0 of 286 cells passed): ① backtest 310 · 35 % · +1.91 (without best
        +1.40, without best 3 +0.58), 2025 +3.27 / 2026 +1.19, beats the random minute of the same episode by +2.5 (paired; +3.0 on the pooled averages); real 23 · +6.5 (without best −0.4); master 8 · +21.2
        (without AKE 11-13 +1.6); batch 6 · +3.0 (without EVAA −4.8). ② 250 · +0.78 / without best 3 −0.55.
Usage: venv/bin/python -I scripts/scout_ht_encore_668.py"""
import json
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_gatekit as _GK            # noqa: E402
import scout_exh_wide_585 as _W        # noqa: E402  (shared orders loader)
import scout_long_stop4 as LS          # noqa: E402  (budgeted, cached public fapi klines)
import scout_tp_runner_636 as _TR      # noqa: E402  (the 15m ATR14 ruler + the +6 TP price)
import scout_dist_tp_shadow as _DT     # noqa: E402  (newest_export)
import scout_flatbase_short as _FB     # noqa: E402  (funding_sum_pct)
import scout_blocked_filters as _BF    # noqa: E402  (the refused HT setups)
import export_glob as _EG              # noqa: E402

HT_FILTERS = ("WILLY_FAILED_SPIKE", "WILLY_HT_FAILED_SPIKE", "WILLY_HT_NEAR_HIGH", "WILLY_HT_BURST_REJECTION", "WILLY_HT_PREMIUM_GAP", "WILLY_HT_FLAT_QUIET")   # 🫧 (804) premium gap · 🌫 (850) flat quiet = HT entry filters too
MEMO_VER = "v1"                             # bump when a rule constant or the pricing changes (a stored case is never reused across versions)
DL, KEY, HT = 668, "HT_ENCORE", "FRENZY_WILLY_HT"
STATE = os.path.join(_R, "reports", "SCOUT_HT_ENCORE_668.json")
CACHE = os.path.join(_R, "reports", "backtest_cache", "scout_ht_encore")
COLS = ("opened_at", "pair", "direction", "status", "entry_strategy", "pnl_percentage", "close_reason", "entry_price", "exit_price", "closed_at",
        "frenzy_willy_tp_target_pct")
MIN1, HOUR, DAY, PAGE = 60_000, 3_600_000, 86_400_000, 900
FEE, SLIP = 0.05, 0.10                      # the study's costs (% per side)
HT_TP, HT_SL, HT_HOLD_H, WIN_H = 6.0, 4.0, 24, 24
UP_PCT, K_ATR, SL1, SL2, RECL_DIP, RECL_UP = 10.0, 4.0, 10.0, 6.0, 2.0, 6.07
K_INFO = (3.0, 5.0)
VOL_CUT = 1.582                             # frozen (backtest median of ①)
N1, N2, DAYS_MIN, DRAWS, EARLY_N, STALE_H, EXPORT_HOLD_H = 30, 60, 8, 10, 15, 72, 24


def net_px(E, pct):
    """the price at which a taker exit of a long bought at E nets `pct` % (fees on both sides). PURE."""
    return E * (100 + pct + FEE) / (100 - FEE)


def ht_touch(bars, te_ms, E):
    """HT's +6 / −4 / 24 h walk on 1m from the entry minute, stop first inside a bar → ('TP' | 'STOP' | 'TIME' | 'PENDING', touch-minute open ms)."""
    m0 = int(te_ms) // MIN1 * MIN1
    tp, sl = E * (100 + HT_TP + FEE) / (100 - 0.02), net_px(E, -HT_SL)
    seg = [q for q in bars if m0 <= int(q[0]) < m0 + HT_HOLD_H * HOUR]
    for q in seg:
        if float(q[3]) <= sl:
            return "STOP", int(q[0])
        if float(q[2]) >= tp * 1.0005:
            return "TP", int(q[0])
    return ("TIME", None) if seg and int(seg[-1][0]) >= m0 + HT_HOLD_H * HOUR - MIN1 else ("PENDING", None)


def five_min_ends(bars):
    """indices of the last 1m bar of every FINISHED 5m bucket (a later bucket follows)."""
    return [i for i in range(len(bars) - 1) if int(bars[i][0]) // (5 * MIN1) != int(bars[i + 1][0]) // (5 * MIN1)]


def triggers(bars, E, touch_ms):
    """→ {'UP10': entry ms, 'RECLAIM': entry ms} (the open time of the 1m bar after the confirming 5m candle); absent = not triggered. Only minutes
    in [touch + 5 min, touch + 24 h). PURE (the study's rule: scripts/HT_CONT_2026-11-29.py triggers)."""
    m0 = int(touch_ms) // MIN1 * MIN1
    j = next((i for i, q in enumerate(bars) if int(q[0]) == m0), None)
    if j is None:
        return {}
    out, ends = {}, five_min_ends(bars)
    lo_min, k = np.inf, j + 1
    for b in ends:
        if b <= j + 4 or b >= min(j + WIN_H * 60, len(bars) - 2):
            continue
        a0 = next(i for i in range(b, -1, -1) if i == 0 or int(bars[i - 1][0]) // (5 * MIN1) != int(bars[b][0]) // (5 * MIN1))   # first 1m bar of the bucket
        while k < a0:                                                        # lowest low BEFORE this candle
            lo_min = min(lo_min, float(bars[k][3]))
            k += 1
        c = float(bars[b][4])
        if "UP10" not in out and c >= E * (1 + UP_PCT / 100):
            out["UP10"] = int(bars[b + 1][0])
        if "RECLAIM" not in out and lo_min < E * (1 + RECL_DIP / 100) and c > E * (1 + RECL_UP / 100):
            out["RECLAIM"] = int(bars[b + 1][0])
    return out


def walk(bars, q_ms, atr, sl, k=K_ATR):
    """the re-entry from the 1m bar opening at q_ms → dict(net ex-funding, why 'trail' | 'stop' | 'time', E, t_out = the exit bar's open) | None = PENDING.
    The line of bar i uses the best high up to bar i − 1; a gap through it books the open. PURE."""
    seg = [q for q in bars if int(q_ms) <= int(q[0]) < int(q_ms) + WIN_H * HOUR]
    if not seg or int(seg[0][0]) != int(q_ms):
        return None
    E = float(seg[0][1]) * (1 + SLIP / 100)
    best, sp = E, net_px(E, -sl)
    for q in seg:
        o, h, lo = float(q[1]), float(q[2]), float(q[3])
        tr = best * (1 - k * atr / 100)
        st = max(tr, sp)
        if lo <= st:
            px = min(st, o) * (1 - SLIP / 100)
            return dict(net=(px / E - 1) * 100 - 2 * FEE, why="trail" if tr > sp else "stop", E=E, t_out=int(q[0]))
        best = max(best, h)
    if int(seg[-1][0]) < int(q_ms) + WIN_H * HOUR - MIN1:
        return None
    return dict(net=(float(seg[-1][4]) * (1 - SLIP / 100) / E - 1) * 100 - 2 * FEE, why="time", E=E, t_out=int(seg[-1][0]))


def control(bars, pair, touch_ms, sl, k=K_ATR):
    """mean net (ex-funding) of the same exit bought at DRAWS random minutes of [touch + 5 min, touch + 24 h) — deterministic per (pair, touch minute).
    None = no draw priced (path pending / no ATR)."""
    m0 = int(touch_ms) // MIN1 * MIN1
    rng = np.random.default_rng(zlib.crc32(f"{pair}|{m0}".encode()))
    out = []
    for off in rng.integers(5, WIN_H * 60, DRAWS):
        q = m0 + int(off) * MIN1
        atr = _TR.atr15_pct(bars, q)
        w = walk(bars, q, atr, sl, k) if atr else None
        if w is not None:
            out.append(w["net"])
    return float(np.mean(out)) if out else None


def verdict(rows, stage1=False):
    """rows [dict(n=net incl. funding, nx=net ex-funding, c=control ex-funding | None, day)] in HT-open order → (verdict, text, k deciding prefix); 'EXTEND' = the one-time 30-case outcome (the caller freezes it, then passes stage1=True so a later
    row insertion cannot re-decide the 30 read). PURE."""
    def ok(x):
        n = np.array([r["n"] for r in x], float)
        d = np.array([r["nx"] - r["c"] for r in x if r["c"] is not None], float)   # both EX-funding: the draws carry none (668 review)
        return len(n) > 1 and (n.sum() - n.max()) / (len(n) - 1) > 0 and len(d) > 0 and d.mean() > 0

    def days(x):
        return len({r["day"] for r in x})
    k1 = next((k for k in range(N1, len(rows) + 1) if days(rows[:k]) >= DAYS_MIN), None)
    if k1 is None:
        return "COLLECTING", f"⏳ {len(rows)}/{N1} cases on {days(rows)}/{DAYS_MIN} days" + (f" · early look ({len(rows)} ≥ {EARLY_N}, no verdict)" if len(rows) >= EARLY_N else ""), 0
    x = rows[:k1]
    m = float(np.mean([r["n"] for r in x]))
    if not stage1 and ok(x):
        return "PAPER_CANDIDATE", f"first {k1}: average without its best case > 0 and above its random-minute control → small-size paper sleeve is the operator's call", k1
    if not stage1 and m <= 0:
        return "DROP", f"first {k1}: plain average {m:+.2f} ≤ 0 → drop", k1
    if not stage1:
        return "EXTEND", f"first {k1}: average {m:+.2f} > 0 but not without its best case / above its control → one extension to {N2}", k1
    k2 = next((k for k in range(N2, len(rows) + 1) if days(rows[:k]) >= DAYS_MIN), None)
    if k2 is None:
        return "COLLECTING", f"⏳ EXTENDED at 30 (average {m:+.2f} > 0 but not without its best case / above its control) — {len(rows)}/{N2} cases on {days(rows)} days", 0
    y = rows[:k2]
    return ("PAPER_CANDIDATE", f"first {k2} (extended): average without its best case > 0 and above its control", k2) if ok(y) else \
        ("DROP", f"first {k2} (extended): still fails without its best case / against its control → drop", k2)


def line_text(rows):
    """aggregate text (operator: summaries only)."""
    if not rows:
        return "no cases yet"
    n = np.array([r["n"] for r in rows], float)
    c = [r["c"] for r in rows if r.get("c") is not None]
    g = pd.Series(n).groupby([r["pair"] for r in rows]).sum()
    top = (f" · top coin {g.max() / n.sum() * 100:.0f} % of Σ" if n.sum() > 0 else "")
    wo = (n.sum() - n.max()) / (len(n) - 1) if len(n) > 1 else float("nan")
    mix = pd.Series([r["why"] for r in rows]).value_counts().to_dict()
    return (f"N {len(n)} · {(n > 0).mean() * 100:.0f} % wins · avg {n.mean():+.2f} % · without best {wo:+.2f} · median {np.median(n):+.2f} · Σ {n.sum():+.1f}{top} · exits {mix}"
            + (f" · random-minute control {np.mean(c):+.2f}" if c else ""))


def _bars(pair, t0, t1, now_ms, bud, full=False):
    """closed 1m bars [t0, t1) (pages of 900, cached when full). full=True keeps the 11 kline columns (🫗 DL 689: quote / taker-buy volume). None = a budget / error stop."""
    start, out, e0 = int(t0) // MIN1 * MIN1, [], getattr(bud, "errors", 0)
    while start < min(int(t1), now_ms):
        pg = LS.fapi_klines(pair, "1m", start, PAGE, bud, CACHE, now_ms, fetch=True, full=full)
        if pg is None or getattr(bud, "errors", 0) > e0:
            return None
        out += [q[:11] if full else q[:6] for q in pg]
        if len(pg) < PAGE:
            break
        start = int(pg[-1][0]) + MIN1
    seen, uniq = set(), []
    for q in out:
        if int(q[0]) not in seen:
            seen.add(int(q[0]))
            uniq.append(q)
    return [q for q in sorted(uniq, key=lambda z: int(z[0])) if int(q[0]) < int(t1)]


def vol24_vs7d(pair, q_ms, now_ms, bud, rows=None):
    """24 h $ volume ÷ the 7-day daily average at q (closed 1h bars; $ = base volume × close). None = unread."""
    if rows is None:
        st = int(q_ms) // HOUR * HOUR - 168 * HOUR
        rows = LS.fapi_klines(pair, "1h", st, 168, bud, CACHE, now_ms, fetch=True)
    if not rows:
        return None
    u = [float(r[5]) * float(r[4]) for r in rows if int(r[0]) + HOUR <= int(q_ms)][-168:]
    return (sum(u[-24:]) / (sum(u) / (len(u) / 24.0))) if len(u) >= 150 and sum(u) > 0 else None


def price_case(s, now_ms, bud, bars_fn=None, funding_fn=None, vol_fn=None):
    """s = dict(kind REAL | REFUSED, pair, te, E, touch_ms | None). → dict(...) for a case that reached +6 · 'NO_TP' (a refused setup that did not reach +6) ·
    'PENDING' · 'NOT_EVALUABLE: …'. dict has 'up' (① result or None = never triggered) and 're' (②)."""
    get = bars_fn or (lambda p, a, b: _bars(p, a, b, now_ms, bud))
    te, E = int(s["te"]), float(s["E"])
    m_te = te // MIN1 * MIN1
    b = get(s["pair"], m_te - 5 * HOUR, m_te + HT_HOLD_H * HOUR)
    if b is None:
        return "PENDING"
    touch = s.get("touch_ms")
    if touch is None:
        why, t = ht_touch(b, te, E)
        if why == "PENDING":
            return "PENDING" if now_ms < m_te + (HT_HOLD_H + STALE_H) * HOUR else "NOT_EVALUABLE: no complete HT path"
        if why != "TP":
            return "NO_TP"
        touch = t
    touch = int(touch) // MIN1 * MIN1
    end = touch + (2 * WIN_H) * HOUR + 5 * MIN1
    stale = now_ms >= end + STALE_H * HOUR
    b = get(s["pair"], touch - 5 * HOUR, end)
    if b is None:
        return "PENDING"
    tr = triggers(b, E, touch)
    last_seen = int(b[-1][0]) if b else 0
    if last_seen < touch + WIN_H * HOUR - 10 * MIN1 and "UP10" not in tr:
        return "PENDING" if not stale else "NOT_EVALUABLE: no complete 24 h window"
    out = dict(kind=s["kind"], pair=s["pair"], te=te, day=te // DAY, touch=touch, o=pd.Timestamp(te, unit="ms"), up=None, re=None, up3=None, up5=None, c=None, vol=None)
    for nm, sl, kk, tag in (("UP10", SL1, K_ATR, "up"), ("UP10", SL1, K_INFO[0], "up3"), ("UP10", SL1, K_INFO[1], "up5"), ("RECLAIM", SL2, K_ATR, "re")):
        if nm not in tr:
            continue
        atr = _TR.atr15_pct(b, tr[nm])
        if atr is None:
            if tag == "up":
                return "PENDING" if not stale else "NOT_EVALUABLE: no ATR"
            continue
        w = walk(b, tr[nm], atr, sl, kk)
        if w is None:
            if tag == "up":
                return "PENDING" if not stale else "NOT_EVALUABLE: no complete exit path"
            continue
        fs = (funding_fn or (lambda p, a, z: _FB.funding_sum_pct(p, a, z, bud, now_ms)))(s["pair"], tr[nm], w["t_out"])
        if fs is None and tag == "up" and not stale:
            return "PENDING"
        w["funding"] = None if fs is None else float(-fs)
        w["n"] = w["net"] + (w["funding"] or 0.0)
        out[tag] = dict(w, q=tr[nm])
    if out["up"] is not None:
        if last_seen < touch + WIN_H * HOUR - 10 * MIN1 + WIN_H * HOUR and not stale:
            return "PENDING"                        # the control's latest draw needs the full 48 h path
        out["c"] = control(b, s["pair"], touch, SL1)
        out["vol"] = (vol_fn or (lambda p, q: vol24_vs7d(p, q, now_ms, bud)))(s["pair"], out["up"]["q"])
    return out


MEMO = os.path.join(CACHE, "cases.json")


def _memo_load(path=MEMO):
    try:
        with open(path) as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def memo_final(pr, now_ms):
    """may this result be reused for ever? 'NO_TP', or a case whose whole 48 h path is past, with funding and the control read. PURE."""
    if pr == "NO_TP":
        return True
    if not isinstance(pr, dict) or now_ms < pr["touch"] + (2 * WIN_H + 1) * HOUR:
        return False
    return all(pr[t] is None or pr[t]["funding"] is not None for t in ("up", "up3", "up5", "re")) and (pr["up"] is None or (pr["c"] is not None and pr["vol"] is not None))


def setups(frame, blocked, since_ms, era_ms):
    """→ time-ordered setups: REAL +6-target TP fills of HT (opened ≥ the DL 608 era) + refused HT rows (opened ≥ since)."""
    out = []
    for r in (frame.itertuples() if frame is not None and len(frame) else []):
        if str(r.close_reason).upper().split(" ")[0] not in ("FRENZY_TP", "TP"):
            continue
        tgt = pd.to_numeric(pd.Series([getattr(r, "frenzy_willy_tp_target_pct", None)]), errors="coerce").iloc[0]
        ep = pd.to_numeric(pd.Series([r.entry_price]), errors="coerce").iloc[0]
        o = pd.Timestamp(str(r.opened_at)[:19])
        ts = pd.to_datetime(str(r.closed_at)[:19], errors="coerce")
        if not (ep and ep > 0) or pd.isna(ts) or abs((tgt if tgt == tgt else 0) - HT_TP) >= 0.05 or (era_ms is not None and o < pd.Timestamp(int(era_ms), unit="ms")):
            continue
        out.append(dict(kind="REAL", pair=str(r.pair), te=int(o.value // 1_000_000), E=float(ep), touch_ms=int(ts.value // 1_000_000)))
    for r in (blocked.itertuples() if blocked is not None and len(blocked) else []):
        # only refusals by HT's own FILTERS: a FUNDING_GUARD / DEPTH_GUARD refusal was not executable or not a filter (668 review)
        ln = [x.strip() for x in str(r.lines).replace("|", "+").split("+") if x.strip()]
        if int(r.te) >= int(since_ms) and ln and all(x in HT_FILTERS for x in ln):
            out.append(dict(kind="REFUSED", pair=str(r.pair), te=int(r.te), E=float(r.E), touch_ms=None))
    return sorted(out, key=lambda s: s["te"])


def _newest_dec():
    """the newest decisions export stamp (refused setups come from the decisions exports, not the orders exports)."""
    t = None
    for f in _EG.glob_exports(_BF.DEC_GLOB):
        s = _EG.export_stamp(f)
        try:
            x = pd.Timestamp(s) if s else pd.Timestamp(os.path.getmtime(f), unit="s")
        except (OSError, ValueError):
            continue
        t = x if t is None or x > t else t
    return t


def report(frame=None, blocked=None, since_ms=None, era_ms=None, state_path=STATE, now_ms=None, bars_fn=None, funding_fn=None, vol_fn=None, newest=None, newest_dec=None):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    L = [f"## 🔁🎤 {KEY} observe line (DECISION_LOG {DL}) — possible new sleeve: buy the coin again after WILLY_HT sold at +6 · ① 5m close ≥ +10 % above HT's entry, 4 × ATR trail, −10 stop, 24 h", ""]
    if since_ms is None:
        since_ms = _GK.dl_deploy_ms(DL, lag_min=0, label=KEY)
    if since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {DL} commit is not in git yet; nothing is counted.", ""]
    st = {}
    try:
        with open(state_path) as fh:
            st = json.load(fh)
    except FileNotFoundError:
        st = {}
    except (OSError, ValueError):
        st = None
    if not isinstance(st, dict):
        st = None
    if frame is None:
        frame = _W.load(sleeve=HT, cols=COLS)
        era_ms = _GK.dl_deploy_ms(608, lag_min=10, label=KEY + " era") if era_ms is None else era_ms
    if blocked is None:
        b = _BF.load_blocked(since_ms=int(since_ms))
        blocked = b[(b.sleeve == HT)] if len(b) else b
    bud = LS.Budget()
    newest = _DT.newest_export() if newest is None else newest
    newest_dec = _newest_dec() if newest_dec is None else newest_dec
    memo, memo_dirty = (_memo_load() if bars_fn is None else {}), False
    fwd, ins, ne, shadow, pend, ne_o, not_tp, no_up = [], [], {}, 0, 0, [], 0, 0
    for s in setups(frame, blocked, since_ms, era_ms):
        is_fwd = s["te"] >= int(since_ms)
        mk = f"{MEMO_VER}|{s['kind']}|{s['pair']}|{s['te']}|{s['E']:.10g}"
        pr = memo.get(mk) if bars_fn is None else None       # a finished case never changes → not re-fetched (the cache is local, gitignored)
        if pr is None:
            pr = price_case(s, now_ms, bud, bars_fn, funding_fn, vol_fn)
            if bars_fn is None and memo_final(pr, now_ms):
                memo[mk] = pr if isinstance(pr, str) else dict(pr, o=str(pr["o"]))
                memo_dirty = True
        if pr == "PENDING":
            pend += 1
            if is_fwd:
                break                               # open-time prefix: the forward read waits at the first unpriced setup
            continue
        if pr == "NO_TP":
            not_tp += is_fwd
            continue
        if isinstance(pr, str):
            ne[pr] = ne.get(pr, 0) + 1
            if is_fwd:
                ne_o.append(s["te"])
            continue
        no_up += is_fwd and pr["up"] is None
        (fwd if is_fwd else ins).append(pr)
    for xs, f in ((ins, False), (fwd, True)):            # one open position per coin, in RE-ENTRY order and on real overlap (668 review), ① and ② apart
        for tag in ("up", "re"):
            open_ = {}
            for i in sorted((i for i in range(len(xs)) if xs[i][tag] is not None), key=lambda i: (xs[i][tag]["q"], xs[i]["te"])):
                w = xs[i][tag]
                if open_.get(xs[i]["pair"], 0) > w["q"]:
                    if tag == "up":
                        shadow += f
                    xs[i] = dict(xs[i], **({"up": None, "up3": None, "up5": None} if tag == "up" else {"re": None}))
                else:
                    open_[xs[i]["pair"]] = w["t_out"]

    if memo_dirty:
        try:
            os.makedirs(CACHE, exist_ok=True)
            with open(MEMO + ".tmp", "w") as fh:
                json.dump(memo, fh)
            os.replace(MEMO + ".tmp", MEMO)
        except (OSError, TypeError, ValueError):
            pass

    def row(x, tag):
        return dict(n=x[tag]["n"], nx=x[tag]["net"], c=x["c"] if tag == "up" else None, day=x["day"], pair=x["pair"], why=x[tag]["why"], te=x["te"], kind=x["kind"], fund=x[tag]["funding"], vol=x["vol"])
    sel = lambda xs, tag, kind=None: [row(x, tag) for x in xs if x[tag] is not None and (kind is None or x["kind"] == kind)]
    L.append(f"  IN-SAMPLE (HT fills on the +6 exit before the DL {DL} commit, incl. EVAA 11-29; never deciding): ① {line_text(sel(ins, 'up'))} | ② {line_text(sel(ins, 're'))}")
    f1 = sel(fwd, "up")
    L.append(f"  FORWARD (opened ≥ {pd.Timestamp(int(since_ms), unit='ms'):%Y-%m-%d %H:%M} UTC; HT setups that reached +6: {len(fwd)} · never ≥ +10 in 24 h: {no_up} · shadowed: {shadow}"
             f" · refused setups that never reached +6: {not_tp})" + (f" · ≥ {pend} pending (the read waits at the first)" if pend else "") + (f" · not evaluable {ne}" if ne else ""))
    L.append(f"  ① DECIDING: {line_text(f1)}")
    L.append(f"     HT-kept fills {line_text(sel(fwd, 'up', 'REAL'))}")
    L.append(f"     refused by HT's filters {line_text(sel(fwd, 'up', 'REFUSED'))}")
    L.append(f"  info (never deciding) · ② {line_text(sel(fwd, 're'))}")
    L.append(f"     ① 3 × ATR trail {line_text(sel(fwd, 'up3'))}")
    L.append(f"     ① 5 × ATR trail {line_text(sel(fwd, 'up5'))}")
    v = [r for r in f1 if r["vol"] is not None]
    L.append(f"     ① by 24 h volume ÷ 7-day average (cut {VOL_CUT:g} frozen): ≤ {line_text([r for r in v if r['vol'] <= VOL_CUT])} || > {line_text([r for r in v if r['vol'] > VOL_CUT])}")
    s1 = st.get(KEY + ":stage1") if isinstance(st, dict) else None
    vd, txt, k = verdict(f1, stage1=bool(s1))
    hold = []
    if bud.stop:
        hold.append("a fetch stopped this run")
    if vd != "COLLECTING":
        dec = f1[:k]
        if newest is None or newest < pd.Timestamp(dec[-1]["te"], unit="ms") + pd.Timedelta(hours=EXPORT_HOLD_H):
            hold.append("newest orders export < the deciding case's open + 24 h")
        if newest_dec is None or newest_dec < pd.Timestamp(dec[-1]["te"], unit="ms") + pd.Timedelta(hours=EXPORT_HOLD_H):
            hold.append("newest decisions export < the deciding case's open + 24 h (refused setups come from it)")
        nf = sum(1 for x in dec if x["fund"] is None)
        if nf:
            hold.append(f"funding unread on {nf} deciding case(s)")
        nne = sum(1 for o in ne_o if o <= dec[-1]["te"])
        if nne > 0.10 * (k + nne):
            hold.append(f"{nne} forward setups NOT EVALUABLE (> 10 %) — check before reading")
    rec = st.get(KEY) if isinstance(st, dict) else None
    if st is None or (rec is not None and not (isinstance(rec, dict) and rec.get("verdict"))):
        L.append("  ⚠ state file corrupt — operator restore needed; not frozen this run.")
        rec = None
    elif vd != "COLLECTING" and not hold and rec is None:
        new = dict(verdict=vd, detail=txt, run_at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"))
        if vd == "EXTEND":                          # the 30-case outcome is frozen too — it can never be re-decided by a late row
            st[KEY + ":stage1"] = new
        else:
            st[KEY] = rec = new
        try:
            with open(state_path + ".tmp", "w") as fh:
                json.dump(st, fh, indent=1)
            os.replace(state_path + ".tmp", state_path)
        except OSError as e:
            L.append(f"  ⚠ state not saved ({e})")
    L.append(f"  **FROZEN ({rec.get('run_at')}): {rec.get('verdict')}** — {rec.get('detail')}" if rec else f"  Now: {vd} — {txt}" + (f" · 30-case stage frozen {s1.get('run_at')}: EXTEND" if s1 else "") + (" · ⏸ freezing deferred: " + " · ".join(hold) if hold else ""))
    return L + [""]


if __name__ == "__main__":
    print("\n".join(report()))
