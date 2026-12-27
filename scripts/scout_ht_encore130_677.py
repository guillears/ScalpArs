#!/usr/bin/env python3
"""🔁💰 Scout — ENCORE130: HT_ENCORE (DECISION_LOG 668) only on coins with ≥ $130M of 24 h volume, held up to 5 days with a wide trail (DECISION_LOG 677, operator
2026-12-01 after EVAA ran +705 % from HT's entry: "yes run 1, and build the watch line with 2" · "i want with both exits please"). OBSERVE only — HT keeps its +6.

RULE     after HT's +6 touch, the first finished 5m candle (≥ 5 min after the touch, ≤ 24 h) that closes ≥ +10 % above HT's entry, with the coin's last 24 h
         $ volume (closed 1m: base volume × close) ≥ $130M → buy the next 1m open. Stop −10 % net · 5 days · TWO co-equal exits, read apart:
         T20 = sell 20 % under the best price so far · A5 = sell 5 × ATR(1h) under it (mean true range of the last 14 closed hours, refreshed each hour, so the line
         may widen again, exactly as tested). A first candle under $130M refuses that HT setup for good.
CASES    as DL 668: REAL HT fills sold at +6 and the setups HT's FILTERS refused (②, 3.7 × more cases; weaker, shown apart). One ENCORE position per coin and exit, in
         re-entry order. Cases opened before the DL 677 commit (+ 10 min) are IN-SAMPLE and never decide. A case is priced once its whole 24 h + 5 day path is past.
PRICE    1m public klines, taker 0.05 + 0.10 slip, real funding; the line of a minute uses the best high of earlier minutes; a gap books the open.
CONTROL  the same exit bought at a random minute AT OR AFTER the trigger, up to 24 h after the touch (≥ 1 h wide; 10 draws, seeded by coin and touch; ex-funding both
         sides) — never before it: a draw before the +10 % candle already knows the +10 % came (the look-ahead of scout 668's control and of the first ENCORE_OOS read).
🔒 READ  per exit, frozen ONCE (reports/SCOUT_HT_ENCORE130_677.json, gitignored): N ≥ 30 on ≥ 8 days → average WITHOUT its best case > 0 ∧ beats the control = PAPER
         CANDIDATE (operator decides) · plain average > 0 only = one extension to 60 · ≤ 0 = DROP. Weak by nature: a no-edge sleeve shows a positive plain
         average at 30 trades 46 % of the time (backtest redraws), without its best case ≈ 21 %.
EVIDENCE (in-sample, 2025-02 → 2026-11; reports/HT_GOOD_COIN_2026-12-01.md): all setups ≥ $130M 154 · T20 +6.25 (without best 3 +3.5) · A5 +6.6 (+2.4); < $130M −2.5; luck p 0.11
         (0.43 over every exit); CHURN setups are NOT removed here (ENCORE_LONG skips them — its own scout_encore_long_677.py); today's-filter setups 42 · +9.7 / +15.3 (without best 3 +0.6 / +0.9). Unseen 2021-12 → 2024-12 read: reports/ENCORE_OOS_2026-12-01.md.
LOWER    🔉 ENCORE_LOW (DECISION_LOG 680, operator 2026-12-01: "why not 100M? 80M?"): the same line on coins with $80M ≤ 24 h volume < $130M, 5 × ATR(1h) decides (what
FLOOR    ENCORE_LONG runs; the 20 % trail and the $80–100M / $100–130M halves shown), cases opened ≥ the DL 680 commit (+ 10 min), its own one-position-per-coin. Same
         frozen read (key ENCORE_LOW:A5): passes = LOWER_FLOOR_CANDIDATE (operator decides) · DROP = KEEP_130M · 30 → 60 as above. CHURN setups not removed (as ENCORE130) and the bot skips them, so KEEP_130M is
         biased AGAINST the lower floor (2025–26 −4.0 → −1.5 with the skip); a low-volume position blocking a ≥ $130M one of the same coin is ignored.
         Evidence (reports/ENCORE_VOLCUT_2026-12-01.md): $80–130M 2025–26 56 · 23 % · −4.0 (30 · −1.5 after the CHURN skip) · 2021–24 (+ unknown supply) 28 · −2.8 (18 · −4.6).
LOCK     🔒 ENCORE_LOCK (DECISION_LOG 681, operator 2026-12-01: "yes run it, add the line"): the ≥ $130M cases again under 5 × ATR + a lock — once the best price of an EARLIER
         minute is ≥ +15 % the stop is never under +5 % net. TWO BOOKS, each with its own one position per coin (a lock sale frees the coin for the next re-buy, as the bot
         would), over the same window = up to the HT open of the 30th 5 × ATR case. A risk rule, not an edge claim; giants count in full. CHURN not removed.
         🔒 30 cases on ≥ 8 days (opened ≥ the DL 681 commit + 10 min; key ENCORE_LOCK): Σ of the lock book ≥ Σ of the 5 × ATR book ∧ its longest losing streak and max drawdown
         (equal size, re-buy order, closed trades) not worse ∧ one of them better → LOCK_CANDIDATE (operator decides) · else KEEP_5ATR. Frozen once. Weak by nature
         (reports/ENCORE_LOCK_2026-12-01.md: pass rates, and the 2025–26 average that rests on ONE re-buy, FHE +159).
🫗 FADE   (DECISION_LOG 689, re-based 2026-12-03): ENCORE_LONG now also sells on the buyers-fade exit (from +30: a 15m close with a fresh high, close above 12 h ago, net
REBASE   buying of the last 4 h < half of the 4 h before) → the 5 × ATR walks (A5 · LOCK · LOW · the A5 control) carry it (1m rows with the volume columns) and those three
         reads count cases opened from the DL 689 deploy under fresh keys (ENCORE130:A5@689 · ENCORE_LOCK@689 · ENCORE_LOW:A5@689); the 20 % trail read is unchanged.
🕐 EMA    (DECISION_LOG 848, re-based 2026-12-27): ENCORE_LONG now also sells a losing trade when an hourly candle closes below its EMA20 → the same walks carry it (1h bars
REBASE   from ≈ 400 h before) and A5 · LOCK · LOW count cases opened from the DL 848 deploy under fresh keys (…@848; no @689 read was ever frozen).
Usage: venv/bin/python -I scripts/scout_ht_encore130_677.py"""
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
import scout_ht_encore_668 as E6       # noqa: E402  (cases, triggers, bars, verdict text: one ruler)
import scout_long_stop4 as LS          # noqa: E402
import scout_flatbase_short as _FB     # noqa: E402
import scout_exh_wide_585 as _W        # noqa: E402
import scout_blocked_filters as _BF    # noqa: E402
import scout_dist_tp_shadow as _DT     # noqa: E402

DL, KEY = 677, "ENCORE130"
STATE = os.path.join(_R, "reports", "SCOUT_HT_ENCORE130_677.json")
CACHE = os.path.join(_R, "reports", "backtest_cache", "scout_ht_encore130")
MEMO, MEMO_VER = os.path.join(CACHE, "cases.json"), "v4"      # v2 = + the lock walk (DL 681) · v3 = 5 × ATR walks carry the buyers-fade exit (DL 689) · v4 = + the hourly EMA exit (DL 848)
DL_FADE, FADE_GAIN, EMA_H, EMA_BACK_H = 848, 30.0, 20, 400       # the era of today's ENCORE exit (🫗 689 → 🕐 848) · FROZEN = encore_fade_exit_min_gain_pct / encore_ema_exit_hours
MIN1, HOUR, DAY = E6.MIN1, E6.HOUR, E6.DAY
VOL_CUT, SL, HOLD_H, WIN_H, DRAWS, STALE_H = 130e6, 10.0, 120, E6.WIN_H, 10, 72      # FROZEN
DL_LOW, KEY_LOW, LOW_CUT, LOW_MID = 680, "ENCORE_LOW", 80e6, 100e6                   # FROZEN: band [80M, 130M), 5 × ATR decides
DL_LOCK, KEY_LOCK, LOCK_ARM, LOCK_FLOOR, LOCK_N = 681, "ENCORE_LOCK", 15.0, 5.0, 30          # FROZEN
LOW_NAME = {"PAPER_CANDIDATE": ("LOWER_FLOOR_CANDIDATE", "a lower volume floor is the operator's call"), "DROP": ("KEEP_130M", "the floor stays at $130M")}
EXITS = {"T20": ("pct", 20.0), "A5": ("atr", 5.0)}                                  # FROZEN, co-equal
NAMES = {"T20": "20 % trail", "A5": "5 × ATR(1h) trail"}
PATH_MS = (WIN_H + HOLD_H) * HOUR + 75 * MIN1


def arrays(bars):
    """1m rows → arrays; 11-column rows (🫗 DL 689) also give qv (quote volume) and tb (taker-buy quote)."""
    full = len(bars) > 0 and all(len(q) >= 11 for q in bars)
    k = 11 if full else 6
    a = np.array([[float(x) for x in q[:k]] for q in bars]).reshape(-1, k)
    A = dict(t=a[:, 0].astype("int64"), o=a[:, 1], h=a[:, 2], l=a[:, 3], c=a[:, 4], v=a[:, 5])
    if full:
        A.update(qv=a[:, 7], tb=a[:, 10])
    return A


def fade_first(A, i, n, E, gain=FADE_GAIN):
    """🫗 (DL 689) the first bar (relative to i) where the buyers-fade exit fires — the DL 677 cell cvd_div@30 / services.encore.buyers_fade, on bars i … n−1:
    a 15m close, ≥ 29 bars after the entry, best high since the entry (E counts) ≥ +gain and set in the last 15 bars, close > the close 720 bars earlier,
    net buying (2 × taker-buy − quote volume) of the 240 bars before the last 240 > 0 and of the last 240 < half of it. None = no fire / no volume columns. PURE."""
    if "qv" not in A or n - i < 30:
        return None
    t, h, c = A["t"], A["h"], A["c"]
    cv, cb = np.r_[0.0, np.cumsum(A["qv"])], np.r_[0.0, np.cumsum(A["tb"])]
    net = lambda j, k: 2 * (cb[j + 1] - cb[max(j + 1 - k, 0)]) - (cv[j + 1] - cv[max(j + 1 - k, 0)])
    best = np.maximum.accumulate(np.r_[E, h[i:n]])[1:]
    newhi = np.r_[True, best[1:] > best[:-1]] if len(best) else np.array([], bool)
    newhi[0] = best[0] > E
    last = np.maximum.accumulate(np.where(newhi, np.arange(len(best)), -10 ** 9))
    g = (best / E - 1) * 100
    for x in np.nonzero(((t[i:n] + MIN1) % (15 * MIN1) == 0) & (t[i:n] - t[i] >= 29 * MIN1) & (g >= gain))[0]:
        j = i + x
        if j < 720 or t[j] - t[j - 720] != 720 * MIN1 or x - last[x] >= 15 or not c[j] > c[j - 720]:
            continue                                                         # (690 deep) a gap in the last 12 h → no read there (the bot fails closed on gaps)
        p4 = net(j, 480) - net(j, 240)
        if p4 > 0 and net(j, 240) < 0.5 * p4:
            return int(x)
    return None


def ema_first(A, i, n, E, h1, length=EMA_H):
    """🕐 (DL 848) the first bar (relative to i) closing an hour whose close is below its EMA AND below the entry — services.encore.ema_line / ema_exit. h1 = closed
    1h rows (open ms, o, h, l, c …) from ≈ 400 h before the entry to the end of the path; None / too short → None (no fire). PURE."""
    b = sorted({int(r[0]): float(r[4]) for r in h1 or ()}.items())
    if len(b) < length + 1:
        return None
    T, c = np.array([x[0] for x in b], "int64") + HOUR, np.array([x[1] for x in b])
    e = pd.Series(c).ewm(span=length, adjust=False).mean().values
    ok = (T > A["t"][i]) & (c < e) & (c < E) & (np.arange(len(c)) >= length)
    for x in T[ok]:
        j = int(np.searchsorted(A["t"], x - MIN1))
        if j < n and int(A["t"][j]) == x - MIN1:
            return j - i
    return None


def hours_of(A):
    """closed 1h rows out of 1m arrays (whole hours only) — tests / callers without 1h klines. PURE."""
    b = A["t"] // HOUR
    u, st, k = np.unique(b, return_index=True, return_counts=True)
    return [[int(x) * HOUR, 0, 0, 0, float(A["c"][s + m - 1])] for x, s, m in zip(u, st, k) if (A["t"][s + m - 1] + MIN1) % HOUR == 0]


def vol24(A, q_ms):
    """$ volume of the 1,440 closed minutes before q (base volume × close). None = more than 40 minutes missing."""
    i, j = np.searchsorted(A["t"], [int(q_ms) - DAY, int(q_ms)])
    return float((A["v"][i:j] * A["c"][i:j]).sum()) if j - i >= 1400 else None


def atr1h(A):
    """per minute: mean true range of the last 14 hours closed by the END of the previous minute, in price (NaN before 14 full hours + a previous close). PURE."""
    b = A["t"] // HOUR
    u, st, n = np.unique(b, return_index=True, return_counts=True)
    e = st + n - 1
    done = (A["t"][e] + MIN1) % HOUR == 0                                   # the hour's last minute is in the data
    u, st, e = u[done], st[done], e[done]
    H = np.array([A["h"][x:y + 1].max() for x, y in zip(st, e)])
    Lo = np.array([A["l"][x:y + 1].min() for x, y in zip(st, e)])
    K = A["c"][e]
    out = np.full(len(A["t"]), np.nan)
    if not len(K):
        return out
    pc = np.r_[np.nan, K[:-1]]
    tr = np.maximum(H - Lo, np.maximum(np.abs(H - pc), np.abs(Lo - pc)))
    v = np.full(len(A["t"]), np.nan)
    v[e] = pd.Series(tr).rolling(14).mean().values
    return pd.Series(v).ffill().shift(1).values


def walk(A, q_ms, kind, k, atr=None, lock=None, fade=None, h1=None):
    """h1 = 1h rows: 🕐 the hourly EMA exit (DL 848) runs too (why 'ema', sold at the next 1m open, as the fade); None = without it.
    lock = (arm %, floor net %): once the best high of an earlier minute is ≥ +arm the stop is never under the floor. fade = the buyers-fade arm % (🫗 DL 689,
    today's ENCORE exit on top of the trail): a fire before the line is hit sells at the next 1m open (why 'fade'), as the study; rows without the volume columns never
    fire it. one ENCORE position from the 1m bar opening at q_ms → dict(net ex-funding, why, E, t_out) | None = pending / no ATR. PURE."""
    i, n = np.searchsorted(A["t"], [int(q_ms), int(q_ms) + HOLD_H * HOUR])
    if i >= len(A["t"]) or int(A["t"][i]) != int(q_ms):
        return None
    E = float(A["o"][i]) * (1 + E6.SLIP / 100)
    hs = E6.net_px(E, -SL)
    h, lo, o = A["h"][i:n], A["l"][i:n], A["o"][i:n]
    pk = np.maximum.accumulate(np.r_[E, h])[:-1]
    if kind == "pct":
        ln = pk * (1 - k / 100)
    else:
        if atr is None or not np.isfinite(atr[i]):
            return None
        ln = pk - k * atr[i:n]
    st = np.fmax(ln, hs)
    if lock is not None:                                                     # the floor price that nets +floor after the slip and both fees
        st = np.where(pk >= E * (1 + lock[0] / 100), np.fmax(st, E6.net_px(E, lock[1]) / (1 - E6.SLIP / 100)), st)
    z = np.nonzero(lo <= st)[0]
    if fade and "qv" not in A:
        return None                                                          # (690 deep) never price today's exit without the fade: no volume columns = unpriced
    fz = fade_first(A, i, n, E, fade) if fade else None
    ez = ema_first(A, i, n, E, h1) if h1 is not None else None
    sg = min([(x, w) for x, w in ((fz, "fade"), (ez, "ema")) if x is not None], default=None)
    if sg is not None and (not len(z) or int(z[0]) > sg[0]) and sg[0] + 1 < len(h):
        x, why = sg[0] + 1, sg[1]
        px = float(o[x])
    elif len(z):
        x, px = int(z[0]), None
        px, why = min(st[x], o[x]), ("lock" if lock is not None and st[x] > max(ln[x], hs) else "trail" if ln[x] > hs else "stop")
    elif len(h) and int(A["t"][n - 1]) >= int(q_ms) + HOLD_H * HOUR - MIN1:
        x, px, why = len(h) - 1, float(A["c"][n - 1]), "time"
    else:
        return None
    px = float(px) * (1 - E6.SLIP / 100)
    return dict(net=(px / E - 1) * 100 - E6.FEE - E6.FEE * px / E, why=why, E=E, t_out=int(A["t"][i + x]))


def control(A, pair, touch_ms, q_ms, atr, h1=None):
    """→ {exit: mean net ex-funding of DRAWS random minutes of [trigger, max(trigger + 1 h, touch + 24 h))} (None = no draw priced)."""
    m0 = int(touch_ms) // MIN1 * MIN1
    lo = int((int(q_ms) - m0) // MIN1)
    off = np.random.default_rng(zlib.crc32(f"{pair}|{m0}".encode())).integers(lo, max(lo + 60, WIN_H * 60), DRAWS)
    out = {}
    for x, (kind, k) in EXITS.items():
        w = [walk(A, m0 + int(q) * MIN1, kind, k, atr, fade=(FADE_GAIN if x == "A5" else None), h1=(h1 if x == "A5" else None)) for q in off]
        w = [q["net"] for q in w if q is not None]
        out[x] = float(np.mean(w)) if w else None
    return out


def price_case(s, now_ms, bud, bars_fn=None, funding_fn=None, h1_fn=None):
    """s as scout_ht_encore_668.price_case. → 'NO_TP' · 'PENDING' · 'NOT_EVALUABLE: …' · dict(hit = False: never +10 %) ·
    dict(hit = True, vol = 24 h $, T20 = {...}, A5 = {...}, c = control)."""
    get = bars_fn or (lambda p, a, b: E6._bars(p, a, b, now_ms, bud, full=True))   # 🫗 (689) volume columns for the fade walk
    get6 = bars_fn or (lambda p, a, b: E6._bars(p, a, b, now_ms, bud))              # (690 deep) the HT +6 path needs no volume columns
    te, E = int(s["te"]), float(s["E"])
    m_te, touch = te // MIN1 * MIN1, s.get("touch_ms")
    if touch is None:
        b = get6(s["pair"], m_te, m_te + E6.HT_HOLD_H * HOUR)
        if b is None:
            return "PENDING" if now_ms < m_te + (E6.HT_HOLD_H + STALE_H) * HOUR else "NOT_EVALUABLE: no HT path"
        why, touch = E6.ht_touch(b, te, E)
        if why == "PENDING":
            return "PENDING" if now_ms < m_te + (E6.HT_HOLD_H + STALE_H) * HOUR else "NOT_EVALUABLE: no complete HT path"
        if why != "TP":
            return "NO_TP"
    touch = int(touch) // MIN1 * MIN1
    stale = now_ms >= touch + PATH_MS + STALE_H * HOUR
    b = get(s["pair"], touch - 26 * HOUR, touch + WIN_H * HOUR + 10 * MIN1)
    if not b:
        return "PENDING" if not stale else "NOT_EVALUABLE: no price path"
    q = E6.triggers(b, E, touch).get("UP10")
    if q is None and int(b[-1][0]) < touch + WIN_H * HOUR - 10 * MIN1:
        return "PENDING" if not stale else "NOT_EVALUABLE: no complete 24 h window"
    out = dict(kind=s["kind"], pair=s["pair"], te=te, day=te // DAY, touch=touch, hit=q is not None, q=q)
    if q is None:
        return out
    out["vol"] = vol24(arrays(b), q)
    if out["vol"] is None:
        return "NOT_EVALUABLE: 24 h volume unread"
    if now_ms < touch + PATH_MS:
        return "PENDING"                                                     # re-entry ≤ 24 h + 5 days, and the control's latest draw needs the same path
    more = get(s["pair"], touch + WIN_H * HOUR + 10 * MIN1, touch + PATH_MS)
    if not more:
        return "PENDING" if not stale else "NOT_EVALUABLE: no exit path"
    A = arrays(sorted({int(x[0]): x for x in list(b) + list(more)}.values(), key=lambda x: int(x[0])))
    atr = atr1h(A)
    h0 = touch // HOUR * HOUR - EMA_BACK_H * HOUR                            # 🕐 (848) the EMA needs its own history; a page holds 400 + 24 + 120 + 2 h
    h1 = (h1_fn(s["pair"], h0) if h1_fn else hours_of(A) if bars_fn else LS.fapi_klines(s["pair"], "1h", h0, EMA_BACK_H + WIN_H + HOLD_H + 2, bud, CACHE, now_ms, fetch=True))
    if not h1:
        return "PENDING" if not stale else "NOT_EVALUABLE: no hourly bars"
    fund = funding_fn or (lambda p, a, z: _FB.funding_sum_pct(p, a, z, bud, now_ms))
    for x, (kind, k) in EXITS.items():
        w = walk(A, q, kind, k, atr, fade=(FADE_GAIN if x == "A5" else None), h1=(h1 if x == "A5" else None))
        if w is None:
            return "PENDING" if not stale else "NOT_EVALUABLE: no complete exit path"
        fs = fund(s["pair"], q, w["t_out"])
        if fs is None and not stale:
            return "PENDING"
        if fs is None:
            return "NOT_EVALUABLE: funding unread"
        w["funding"] = float(-fs)
        w["n"] = w["net"] + w["funding"]
        out[x] = w
    if out["vol"] >= VOL_CUT:                                                # the lock walk never touches the other reads: unread = LK None, retried, held by its own line
        w = walk(A, q, *EXITS["A5"], atr, (LOCK_ARM, LOCK_FLOOR), fade=FADE_GAIN, h1=h1)
        fs = None if w is None else (-out["A5"]["funding"] if w["t_out"] == out["A5"]["t_out"] else fund(s["pair"], q, w["t_out"]))
        out["LK"] = None if fs is None else dict(w, funding=float(-fs), n=w["net"] + float(-fs))
    out["c"] = control(A, s["pair"], touch, q, atr, h1)
    return out


def memo_final(pr, now_ms):
    if pr == "NO_TP":
        return True
    if not isinstance(pr, dict) or now_ms < pr["touch"] + (PATH_MS if pr["hit"] else (WIN_H + 1) * HOUR):
        return False
    return not pr["hit"] or (all(pr[x]["funding"] is not None for x in EXITS) and (pr["vol"] < VOL_CUT or pr.get("LK") is not None))


def one_per_coin(xs, ex):
    """drop re-entries that overlap an earlier counted one of the coin under exit ex (the live bot holds one position per coin) → (kept, dropped count)."""
    end, keep = {}, []
    ys = sorted(xs, key=lambda x: (x["q"], x["te"]))
    for x in ys:
        if x["q"] >= end.get(x["pair"], 0):
            keep.append(x)
            end[x["pair"]] = x[ex]["t_out"] + MIN1
    return sorted(keep, key=lambda x: x["te"]), len(ys) - len(keep)


def rows_of(xs, ex):
    return [dict(n=x[ex]["n"], nx=x[ex]["net"], c=x["c"].get(ex), day=x["day"], pair=x["pair"], why=x[ex]["why"], te=x["te"], kind=x["kind"], fund=x[ex]["funding"]) for x in xs]


def streak(v):
    m = c = 0
    for x in v:
        c = c + 1 if x <= 0 else 0
        m = max(m, c)
    return m


def drawdown(v):
    """the deepest fall of the running sum (% points, equal size). PURE."""
    e = np.r_[0.0, np.cumsum(np.asarray(v, float))]
    return float((e - np.maximum.accumulate(e)).min())


def lock_books(pool, cut_te=None):
    """(5 × ATR book, lock book) in re-buy order — each one position per coin under its own exit. PURE."""
    xs = [x for x in pool if cut_te is None or x["te"] <= cut_te]
    return tuple(sorted(one_per_coin(xs, ex)[0], key=lambda x: (x["q"], x["te"])) for ex in ("A5", "LK"))


def lock_verdict(pool):
    """cases with A5 and LK, any order → (verdict, text, k of the 5 × ATR book in HT-open order). PURE."""
    xs = one_per_coin(pool, "A5")[0]
    k = next((k for k in range(LOCK_N, len(xs) + 1) if len({x["day"] for x in xs[:k]}) >= E6.DAYS_MIN), None)
    if k is None:
        return "COLLECTING", f"⏳ {len(xs)}/{LOCK_N} cases on {len({x['day'] for x in xs})}/{E6.DAYS_MIN} days", 0
    A, B = lock_books(pool, xs[k - 1]["te"])
    a, b = [x["A5"]["n"] for x in A], [x["LK"]["n"] for x in B]
    s0, s1, d0, d1, e = streak(a), streak(b), drawdown(a), drawdown(b), 1e-9
    ok = sum(b) >= sum(a) - e and s1 <= s0 and d1 >= d0 - e and (s1 < s0 or d1 > d0 + e)
    return (("LOCK_CANDIDATE" if ok else "KEEP_5ATR"), f"first {k}: Σ {sum(a):+.1f} → {sum(b):+.1f} · losing streak {s0} → {s1} · drawdown {d0:.0f} → {d1:.0f} points"
            + (" → the operator's call" if ok else " → no change"), k)


def lock_text(pool):
    if not pool:
        return "no cases yet"
    A, B = lock_books(pool)
    a, b = np.array([x["A5"]["n"] for x in A]), np.array([x["LK"]["n"] for x in B])
    d = np.array([x["LK"]["n"] - x["A5"]["n"] for x in pool])
    return (f"N {len(a)} → {len(b)} · wins {(a > 0).mean() * 100:.0f} → {(b > 0).mean() * 100:.0f} % · avg {a.mean():+.2f} → {b.mean():+.2f} · Σ {a.sum():+.1f} → {b.sum():+.1f} · streak {streak(a)} → {streak(b)} · "
            f"drawdown {drawdown(a):.0f} → {drawdown(b):.0f} points · same case, info: changed {int((np.abs(d) > .01).sum())} (helped {int((d > .01).sum())} Σ {d[d > .01].sum():+.0f}, hurt {int((d < -.01).sum())} Σ "
            f"{d[d < -.01].sum():+.0f}, biggest cut {min(d.min(), 0):+.0f})")


def lock_pool(xs, now_ms):
    """cases the lock read may use: up to the first whose lock funding is still unread (a later retry can fill it); a case unread past its stale time is left out → (pool, left out, waiting). PURE."""
    pool, out = [], 0
    for x in sorted(xs, key=lambda x: x["te"]):
        if x.get("LK") is not None:
            pool.append(x)
        elif now_ms < x["touch"] + PATH_MS + STALE_H * HOUR:
            return pool, out, True
        else:
            out += 1
    return pool, out, False


def _load_json(p):
    try:
        with open(p) as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else None
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        return None


def _save_json(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as fh:
        json.dump(d, fh, indent=1)
    os.replace(p + ".tmp", p)


def freeze_read(L, st, state_path, key, f1, ne_o, bud, newest, newest_dec, now_ms, names=None, priced=None, read=None):
    """the frozen read of one key on its deciding rows f1: 30 → 60, frozen once, deferred while an input is stale. Appends its lines to L. names = {verdict: (name, what it means)};
    priced = open times of every PRICED forward setup: the 10 % not-evaluable share is taken of them (a thin group must not be deferred by a few unreadable setups of all sizes)."""
    names = names or {}
    rec, s1 = (st.get(key), st.get(key + ":stage1")) if st is not None else (None, None)
    vd, txt, k = read(f1) if read else E6.verdict(f1, stage1=bool(s1))
    hold = ["a fetch stopped this run"] if bud.stop else []
    if vd != "COLLECTING":
        dec = f1[:k]
        edge = pd.Timestamp(dec[-1]["te"], unit="ms") + pd.Timedelta(hours=E6.EXPORT_HOLD_H)
        hold += [n for n, x in (("newest orders export < the deciding case's open + 24 h", newest), ("newest decisions export < the deciding case's open + 24 h", newest_dec)) if x is None or x < edge]
        nf = sum(1 for r in dec if r.get("fund", 0) is None)
        nne = sum(1 for o in ne_o if o <= dec[-1]["te"])
        hold += [f"funding unread on {nf} deciding case(s)"] if nf else []
        n_ok = k if priced is None else sum(1 for o in priced if o <= dec[-1]["te"])
        hold += [f"{nne} forward setups NOT EVALUABLE (> 10 %) — check before reading"] if nne > 0.10 * (n_ok + nne) else []
    if vd in names:
        vd, txt = names[vd][0], txt.split(" → ")[0] + " → " + names[vd][1]
    if st is None or (rec is not None and not (isinstance(rec, dict) and rec.get("verdict"))):
        L.append("     ⚠ state file corrupt — operator restore needed; not frozen this run.")
        rec = None
    elif vd != "COLLECTING" and not hold and rec is None:
        new = dict(verdict=vd, detail=txt, run_at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"))
        st[key + ":stage1" if vd == "EXTEND" else key] = new
        rec = None if vd == "EXTEND" else new
        try:
            _save_json(state_path, st)
        except OSError as e:
            L.append(f"     ⚠ state not saved ({e})")
    L.append(f"     **FROZEN ({rec.get('run_at')}): {rec.get('verdict')}** — {rec.get('detail')}" if rec else f"     Now: {vd} — {txt}"
             + (f" · 30-case stage frozen {s1.get('run_at')}: EXTEND" if s1 else "") + (" · ⏸ freezing deferred: " + " · ".join(hold) if hold else ""))


def report(frame=None, blocked=None, since_ms=None, era_ms=None, state_path=STATE, now_ms=None, bars_fn=None, funding_fn=None, newest=None, newest_dec=None, low_ms=None, lock_ms=None,
           fade_ms=None):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    L = [f"## 🔁💰 {KEY} observe line (DECISION_LOG {DL}) — buy the coin again after HT's +6 only with ≥ $130M of 24 h volume · 5m close ≥ +10 %, −10 stop, 5 days · 20 % trail and 5 × ATR(1h) trail", ""]
    if since_ms is None:
        since_ms = _GK.dl_deploy_ms(DL, lag_min=10, label=KEY)
    if since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {DL} commit is not in git yet; nothing is counted.", ""]
    st = _load_json(state_path)
    if frame is None:
        frame = _W.load(sleeve=E6.HT, cols=E6.COLS)
        era_ms = _GK.dl_deploy_ms(608, lag_min=10, label=KEY + " era") if era_ms is None else era_ms
    if blocked is None:
        b = _BF.load_blocked(since_ms=int(since_ms))
        blocked = b[b.sleeve == E6.HT] if len(b) else b
    newest = _DT.newest_export() if newest is None else newest
    newest_dec = E6._newest_dec() if newest_dec is None else newest_dec
    bud, live = LS.Budget(), bars_fn is None
    memo, dirty = ((_load_json(MEMO) or {}) if live else {}), False
    fwd, ins, ne, pend, not_tp, no_up, ne_o, ok_te = [], [], {}, 0, 0, 0, [], []
    for s in E6.setups(frame, blocked, since_ms, era_ms):
        is_f = s["te"] >= int(since_ms)
        mk = f"{MEMO_VER}|{s['kind']}|{s['pair']}|{s['te']}|{s['E']:.10g}"
        pr = memo.get(mk) if live else None
        if pr is None:
            pr = price_case(s, now_ms, bud, bars_fn, funding_fn)
            if live and memo_final(pr, now_ms):
                memo[mk], dirty = pr, True
        if pr == "PENDING":
            pend += 1
            if is_f:
                break                                  # open-time prefix: the read waits at the first unpriced setup (up to 6 days)
            continue
        if is_f and (pr == "NO_TP" or isinstance(pr, dict)):
            ok_te.append(s["te"])
        if pr == "NO_TP":
            not_tp += is_f
        elif isinstance(pr, str):
            ne[pr] = ne.get(pr, 0) + 1
            if is_f:
                ne_o.append(s["te"])
        elif not pr["hit"]:
            no_up += is_f
        else:
            (fwd if is_f else ins).append(pr)
    if dirty:
        try:
            _save_json(MEMO, {k: v for k, v in memo.items() if str(k).startswith(MEMO_VER + "|")})   # (690 deep) older memo versions dropped
        except (OSError, TypeError, ValueError):
            pass
    hi = lambda xs: [x for x in xs if x["vol"] >= VOL_CUT]
    lo = lambda xs: [x for x in xs if x["vol"] < VOL_CUT]
    L.append(f"  FORWARD (HT setups opened ≥ {pd.Timestamp(int(since_ms), unit='ms'):%Y-%m-%d %H:%M} UTC) that touched +6 and closed ≥ +10 %: {len(fwd)} · ≥ $130M {len(hi(fwd))} · never ≥ +10 in 24 h {no_up}"
             f" · refused setups that never touched +6 {not_tp}" + (f" · ≥ {pend} pending (the read waits at the first; a case needs 6 days)" if pend else "") + (f" · not evaluable {ne}" if ne else ""))
    # 🕐 (DL 848, before it 🫗 DL 689) today's ENCORE exit = 5 × ATR + the buyers-fade exit from +30 + the hourly EMA20 while losing → every 5 × ATR read (A5 · LOCK · LOW) walks it and counts
    # cases opened from the DL 848 deploy under a fresh key (…@848); the 20 % trail read is unchanged (its exit did not change). Earlier A5 cases: info only.
    fade_ms = _GK.dl_deploy_ms(DL_FADE, lag_min=10, label=KEY + " fade") if fade_ms is None else fade_ms
    if fade_ms is None:
        L.append(f"  🫗 ⚠ the DECISION_LOG {DL_FADE} commit is not in git yet — the 5 × ATR reads (A5 · LOCK · LOW) count nothing.")
        fade_ms = 4_102_444_800_000                                          # 2100-01-01: nothing counts (printed as such, never a year-33658 stamp)
    fade_ms = int(fade_ms)
    for ex in EXITS:
        src = hi(fwd) if ex != "A5" else [x for x in hi(fwd) if x["te"] >= fade_ms]
        d, sh = one_per_coin(src, ex)
        f1 = rows_of(d, ex)
        L.append(f"  **{NAMES[ex]}**{' + 🫗 buyers-fade exit from +%g + 🕐 hourly EMA20 while losing (DL %d; cases ≥ %s UTC, re-based)' % (FADE_GAIN, DL_FADE, pd.Timestamp(fade_ms, unit='ms').strftime('%Y-%m-%d %H:%M')) if ex == 'A5' and fade_ms < 4_102_444_800_000 else ''}"
                 f" · DECIDING (≥ $130M, real + refused; {sh} overlap dropped): {E6.line_text(f1)}")
        if ex == "A5":
            L.append(f"     before the DL {DL_FADE} re-base (info, never deciding, today's exit): {E6.line_text(rows_of(one_per_coin([x for x in hi(fwd) if x['te'] < fade_ms], ex)[0], ex))}")
        for kd, nm in (("REAL", "real HT sales"), ("REFUSED", "refused by HT's filters")):
            L.append(f"     {nm}: {E6.line_text([r for r in f1 if r['kind'] == kd])}")
        L.append(f"     control group < $130M (never traded): {E6.line_text(rows_of(one_per_coin(lo(fwd), ex)[0], ex))}")
        L.append(f"     in-sample real fills ≥ $130M (never deciding, incl. EVAA 11-29): {E6.line_text(rows_of(one_per_coin(hi(ins), ex)[0], ex))}")
        freeze_read(L, st, state_path, f"{KEY}:{ex}" + ("@848" if ex == "A5" else ""), f1, [o for o in ne_o if ex != "A5" or o >= fade_ms], bud, newest, newest_dec, now_ms,
                    priced=(None if ex != "A5" else [o for o in ok_te if o >= fade_ms]))
    lock_ms = _GK.dl_deploy_ms(DL_LOCK, lag_min=10, label=KEY_LOCK) if lock_ms is None else lock_ms
    if lock_ms is None:
        L.append(f"  🔒 {KEY_LOCK}: ⚠ NOT EVALUABLE — the DECISION_LOG {DL_LOCK} commit is not in git yet; nothing is counted.")
    else:
        lk = max(int(lock_ms), int(since_ms), fade_ms)   # 🕐 (848) re-based
        pool, left, wait = lock_pool([x for x in hi(fwd) if x["te"] >= lk], now_ms)
        L.append(f"  🔒 **{KEY_LOCK} (DECISION_LOG {DL_LOCK}) — 5 × ATR + 🫗 fade vs the same + stop at +{LOCK_FLOOR:g} once +{LOCK_ARM:g} was reached (≥ $130M, cases ≥ {pd.Timestamp(lk, unit='ms'):%Y-%m-%d %H:%M} UTC, two books, alert only)**: {lock_text(pool)}"
                 + (f" · left out {left} (lock funding never read)" if left else "") + (" · waits at a case whose lock funding is unread" if wait else ""))
        for kd, nm in (("REAL", "real HT sales"), ("REFUSED", "refused by HT's filters")):
            L.append(f"     {nm}: {lock_text([x for x in pool if x['kind'] == kd])}")
        freeze_read(L, st, state_path, KEY_LOCK + "@848", one_per_coin(pool, "A5")[0], ne_o=[o for o in ne_o if o >= lk], bud=bud, newest=newest, newest_dec=newest_dec, now_ms=now_ms,
                    priced=[o for o in ok_te if o >= lk], read=lambda _f1: lock_verdict(pool))
    low_ms = _GK.dl_deploy_ms(DL_LOW, lag_min=10, label=KEY_LOW) if low_ms is None else low_ms
    if low_ms is None:
        return L + [f"  🔉 {KEY_LOW} ($80–130M): ⚠ NOT EVALUABLE — the DECISION_LOG {DL_LOW} commit is not in git yet; nothing is counted.", ""]
    low_ms = max(int(low_ms), int(since_ms), fade_ms)   # 🕐 (848) re-based
    band = [x for x in fwd if x["te"] >= low_ms and LOW_CUT <= x["vol"] < VOL_CUT]
    d, sh = one_per_coin(band, "A5")
    f1 = rows_of(d, "A5")
    L.append(f"  🔉 **{KEY_LOW} (DECISION_LOG {DL_LOW}) — would a lower volume floor pay? $80M ≤ 24 h volume < $130M, 5 × ATR(1h) trail + 🫗 fade, setups ≥ {pd.Timestamp(low_ms, unit='ms'):%Y-%m-%d %H:%M} UTC, alert only** · DECIDING"
             f" ({sh} overlap dropped): {E6.line_text(f1)}")
    for kd, nm in (("REAL", "real HT sales"), ("REFUSED", "refused by HT's filters")):
        L.append(f"     {nm}: {E6.line_text([r for r in f1 if r['kind'] == kd])}")
    for nm, xs in (("$80–100M", [x for x in band if x["vol"] < LOW_MID]), ("$100–130M", [x for x in band if x["vol"] >= LOW_MID])):
        L.append(f"     {nm} (info): {E6.line_text(rows_of(one_per_coin(xs, 'A5')[0], 'A5'))}")
    L.append(f"     20 % trail (info): {E6.line_text(rows_of(one_per_coin(band, 'T20')[0], 'T20'))}")
    freeze_read(L, st, state_path, KEY_LOW + ":A5@848", f1, [o for o in ne_o if o >= low_ms], bud, newest, newest_dec, now_ms, LOW_NAME, priced=[o for o in ok_te if o >= low_ms])
    return L + [""]


if __name__ == "__main__":
    print("\n".join(report()))
