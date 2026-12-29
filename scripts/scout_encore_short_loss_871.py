#!/usr/bin/env python3
"""🔁🩳👁 Scout — SHORT ENCORE AFTER A LOSS, 4-hour check (DECISION_LOG 871, operator 2026-12-29 "yes, add the 4-hour check to the watchlist"; OBSERVE only).

CASE      a booked EXHAUSTION_SHORT closed by its stop (STOP_LOSS, ≤ −1.5 %) after FLOOR. 4 hours after the stop the last closed
          5m candle is under EXHAUSTION's entry price and 24 h volume ≥ $20M → a paper short at the next 5m open. Otherwise = "no re-short".
PRICE     as the study (reports/SHORT_ENCORE_AFTER_LOSS_2026-12-29.md): 0.10 % slip, taker 0.05 / maker 0.02 fees, +10 net target / −10 net stop /
          5 days, 5m bars, the stop first inside a bar, settled funding. One paper short per coin at a time
          (a position the bot itself holds on the coin is not checked).
NO DATA   a coin with no candles 7 days after the stop (delisted) = LOST, left out; one that stops trading in the paper short closes at its last price.
READ      ONCE at the first 15 finished paper shorts: average > 0 ∧ average without the best > 0 → BRING TO OPERATOR · else RETIRE. Alert only.
PRIOR     backtest 254 · 57 % · +0.95 (2020–23 −0.15, 2023–24 +0.31, 2025–26 +1.66), whole account mixed, luck 0.77 → unproven.
Never changes a setting, never calls the bot. Usage: venv/bin/python -I scripts/scout_encore_short_loss_871.py"""
import json
import os
import sys
import time

import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_exh_wide_585 as _W              # noqa: E402  (orders loader, freeze-once helper)

STATE = os.path.join(_R, "reports", "SCOUT_ENCORE_SHORT_LOSS_871.json")
CACHE = os.path.join(_R, "reports", ".encore_short_loss_871_cache.json")
FLOOR = 1798556400000                         # 2026-12-29 15:00 UTC: only trades closed after this count (BANANA and earlier = the motive)
M5, HOUR = 300_000, 3_600_000
WAIT_H, HOLD_BARS, MIN_VOL, TP, SL, SLIP, TAKER, MAKER, GATE_N = 4, 1440, 20e6, 10.0, 10.0, 0.10, 0.05, 0.02, 15
GIVE_UP = 7 * 24 * HOUR                       # after the stop: every candle that will ever exist does (4 h + 5 days < 7 days)
COLS = ("opened_at", "closed_at", "pair", "direction", "status", "entry_strategy", "pnl_percentage", "close_reason", "entry_price")


def ms(s):
    return int(pd.Timestamp(str(s)[:19]).tz_localize("UTC").timestamp() * 1000)


def judge(entry, close_ms, bars, funding, now_ms):
    """bars = [(open ms, o, h, l, c, quote volume)] 5m, closed only → dict(state, net, trig, end). state: WAIT · NODATA · ABOVE · VOLUME · OPEN · DONE. Pure."""
    t0 = close_ms // M5 * M5 + M5 + WAIT_H * HOUR             # the first candle after the 4 hours: the paper entry
    if now_ms < t0 + M5:
        return dict(state="WAIT")
    ix = {int(b[0]): i for i, b in enumerate(bars)}
    if t0 not in ix or t0 - M5 not in ix:
        return dict(state="NODATA")
    i = ix[t0]
    if bars[i - 1][4] >= entry:
        return dict(state="ABOVE")
    if i < 280 or sum(b[5] for b in bars[max(i - 288, 0):i]) < MIN_VOL:
        return dict(state="VOLUME" if i >= 280 else "NODATA")
    e = bars[i][1] * (1 - SLIP / 100)
    tp, st = e * (1 - (TP + TAKER + MAKER) / 100), e * (1 + (SL - 2 * TAKER) / 100)
    path, x, fee, end = [b for b in bars[i:] if b[0] < t0 + HOLD_BARS * M5], None, TAKER, None
    for b in path:
        if b[2] >= st:
            x, end = max(st, b[1]) * (1 + SLIP / 100), b[0]
            break
        if b[3] <= tp * 0.9995:
            x, fee, end = tp, MAKER, b[0]
            break
    if x is None:
        if len(path) < HOLD_BARS and now_ms < close_ms + GIVE_UP:
            return dict(state="OPEN", trig=t0, net=(1 - path[-1][4] / e) * 100 - 2 * TAKER)
        x, end = path[-1][4] * (1 + SLIP / 100), path[-1][0] + M5
    f = sum(r * 100 for t, r in funding if t0 < t // 60_000 * 60_000 <= end and r is not None)   # Binance stamps a few ms late
    return dict(state="DONE", trig=t0, end=int(end), net=(1 - x / e) * 100 - TAKER - fee * x / e + f)


def gate(xs):
    if len(xs) < GATE_N:
        return "COLLECTING", f"{len(xs)}/{GATE_N} finished paper shorts"
    x = xs[:GATE_N]
    a, wo = sum(x) / GATE_N, (sum(x) - max(x)) / (GATE_N - 1)
    info = f"first {GATE_N}: {sum(v > 0 for v in x)} won · avg {a:+.2f} % · without best {wo:+.2f} %"
    return ("BRING TO OPERATOR", info) if a > 0 and wo > 0 else ("RETIRE", info + " → no edge after a loss")


def fetch(pair, close_ms, now_ms):
    import scout_exh_nospot_630 as NS
    a, end, out = close_ms // M5 * M5 - 25 * HOUR, min(now_ms, close_ms + (WAIT_H + 121) * HOUR), []
    while a < end:
        k = NS._get(f"https://fapi.binance.com/fapi/v1/klines?symbol={pair}&interval=5m&startTime={int(a)}&endTime={int(end)}&limit=1500")
        if not k:
            break
        out += [(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7])) for r in k if int(r[0]) + M5 <= now_ms]
        a = int(k[-1][0]) + M5
    f, a = [], close_ms // M5 * M5 + M5 + WAIT_H * HOUR       # from the paper entry; up to 120 hourly settlements
    if a < end:
        f = NS._get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={pair}&startTime={int(a)}&endTime={int(end)}&limit=1000") or []
    return out, [(int(r["fundingTime"]), float(r["fundingRate"])) for r in f if r.get("fundingRate") not in (None, "")]


def cases(a):
    a = a.assign(y=pd.to_numeric(a.pnl_percentage, errors="coerce"), e=pd.to_numeric(a.entry_price, errors="coerce"))
    a = a[a.y.le(-1.5) & a.e.gt(0) & a.closed_at.notna() & a.close_reason.astype(str).str.split().str[0].eq("STOP_LOSS")]
    r = sorted((ms(c), p, float(e)) for c, p, e in zip(a.closed_at, a.pair, a.e))
    return [x for x in r if x[0] >= FLOOR]


def report(frame=None, now_ms=None, fetch_fn=None, state_path=STATE, cache_path=CACHE):
    now_ms = int(now_ms or time.time() * 1000)
    a = _W.load(cols=COLS, sleeve="EXHAUSTION_SHORT") if frame is None else frame
    try:
        with open(cache_path) as fh:
            cache = json.load(fh)
    except Exception:
        cache = {}
    done, last, n, opn = [], {}, {}, []
    for c, p, e in (cases(a) if len(a) else []):
        k = f"{p}|{c}"
        r = cache.get(k)
        if r is None:
            try:
                r = dict(state="WAIT") if now_ms < c + WAIT_H * HOUR else judge(e, c, *(fetch_fn or fetch)(p, c, now_ms), now_ms)
            except Exception as x:                            # a network stop: the case waits for the next run, never dropped
                r = dict(state="NODATA" if getattr(x, "code", None) == 400 else "UNREAD", why=str(x)[:60])
            if r["state"] == "NODATA" and now_ms > c + GIVE_UP:
                r = dict(state="LOST")                        # delisted: it must not hold the verdict back for ever
            if r["state"] in ("ABOVE", "VOLUME", "DONE", "LOST"):
                cache[k] = r
        if r.get("trig") and r["trig"] < last.get(p, 0):
            r = dict(state="HELD")                            # the coin's previous paper short was still open
        n[r["state"]] = n.get(r["state"], 0) + 1
        if r["state"] == "OPEN":
            opn.append(f"{p} {r['net']:+.1f} %")
            last[p] = float("inf")
        if r["state"] == "DONE":
            done.append((r["end"], r["net"]))
            last[p] = r["end"]
    try:
        with open(cache_path, "w") as fh:
            json.dump(cache, fh)
    except Exception:
        pass
    blocked = n.get("UNREAD", 0) or n.get("NODATA", 0)
    xs = [v for _, v in sorted(done)]
    st, v, txt = _W.frozen(xs, state_path, (lambda q: ("COLLECTING", f"{gate(q)[1]} (a case could not be read: no verdict this run)")) if blocked else gate, now_ms)
    if st and "verdict" in st:
        v, txt = st["verdict"], f"{st.get('detail', '')} (frozen {st.get('run_at', '')})"
    nm = dict(WAIT="waiting for the 4 hours", ABOVE="price back above the entry", VOLUME="volume under $20M", HELD="coin already in a paper short",
              OPEN="paper short open", DONE="finished", NODATA="no candles", LOST="coin gone, left out", UNREAD="not read this run")
    return ["## 🔁🩳👁 DL 871 Short ENCORE after a LOSING EXH, 4-hour check (tracking only)", "", f"- **{v}** — {txt}",
            f"- finished: {len(xs)}" + (f" · {sum(x > 0 for x in xs) / len(xs) * 100:.0f} % wins · avg {sum(xs) / len(xs):+.2f} %" if xs else "")
            + " | prior backtest 254 · 57 % · +0.95 (unproven)",
            "- EXH losses since 2026-12-29 15:00 UTC: " + (" · ".join(f"{nm[k]} {c}" for k, c in n.items()) or "none yet"),
            *(["- open: " + ", ".join(opn)] if opn else []), ""]


if __name__ == "__main__":
    print("\n".join(report()))
