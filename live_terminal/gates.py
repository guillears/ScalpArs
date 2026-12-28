"""Gate wall (Live Terminal, DECISION_LOG 705): one row per MAIN live entry guard — what it guards, whether it would block NOW, and
the reading behind it. Read-only: each verdict uses the SAME judge AND the same input rule as the engine (services.exhaustion
crowded_block / regime_block, the engine's market-crash state, the breadth snapshot ≤ EXH_BREADTH_MAX_AGE_S old, the BTC funding
settlement ≤ 9 h old), so the wall agrees with the bot. Not shown (per-signal, not a market state): EXH_EARLY_SPIKE, the DIST
crash-funding filter, the depth guard, the armed watch-line filters — the decision tape lists those refusals as they happen.

Row states: "block" (a new entry would be refused now) · "pass" (live, letting entries through) · "off" (its switch or its sleeve is
off) · "unread" (live but its input is missing or stale — the engine fails OPEN, the trade goes through) · "tape" (the browser fills
it from the scan log: the momentum macro veto is a per-scan local, logged as [FILTER_BLOCK_ATTRIB]). Pure: never raises, no network."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

STATES = ("block", "pass", "off", "unread", "tape")
FUNDING_MAX_AGE_MS = 9 * 3_600_000          # the engine's _btc_settled_funding_read: a settlement older than 9 h → None (fail-open)


def _row(key: str, name: str, guards: str, state: str, reading: str) -> Dict[str, str]:
    return {"key": key, "name": name, "guards": guards, "state": state if state in STATES else "unread", "reading": reading}


def _ago(ms: Optional[float], now_s: float) -> str:
    try:
        m = max(0, int((now_s * 1000 - float(ms)) / 60_000))
        return f"read {m} min ago" if m < 120 else f"read {m // 60} h ago"
    except (TypeError, ValueError):
        return ""


def gate_wall(th: Any, crash_state: Optional[dict], btc_fs: Optional[tuple], bear_snap: Optional[tuple], ban_active: bool,
              now_s: Optional[float] = None, breadth_max_age_s: float = 1800.0) -> List[Dict[str, str]]:
    """th = config.trading_config.thresholds · crash_state = the engine's _market_crash_state ({on, why, at, …}) · btc_fs = the engine's
    _btc_fs_cache (read_ms, rate, settled_ms) · bear_snap = the engine's _market_stamps_snap (at_s, bull %, bear %, gvol, bear % 60 min ago) — the SAME
    snapshot EXH_BEAR80 reads, used only while ≤ breadth_max_age_s old · ban_active = Binance IP ban."""
    now_s = time.time() if now_s is None else float(now_s)
    rows: List[Dict[str, str]] = []

    # 🌋 MARKET_CRASH (DL 693) — new WILLY / WILLY_HT / ENCORE longs (blocks only when the state is True; None = fail-open)
    try:
        from services import market_crash as mc
        if not mc.params(th)["enabled"]:
            rows.append(_row("crash", "MARKET_CRASH", "WILLY · HT · ENCORE longs", "off", "guard switched off"))
        else:
            cs = crash_state or {}
            on = cs.get("on")
            why = str(cs.get("why") or "not read yet")[:150]
            age = _ago(cs.get("at"), now_s) if cs.get("at") else ""
            rows.append(_row("crash", "MARKET_CRASH", "WILLY · HT · ENCORE longs",
                             "block" if on is True else ("pass" if on is False else "unread"), why + (f" · {age}" if age else "")))
    except Exception as e:
        rows.append(_row("crash", "MARKET_CRASH", "WILLY · HT · ENCORE longs", "unread", f"read error ({type(e).__name__})"))

    # 🫂 EXH_CROWDED_SHORTS (DL 694) — new EXHAUSTION shorts
    try:
        from services import exhaustion as ex
        exh_on = ex.exhaustion_enabled(th)
        if not exh_on or not ex.crowded_enabled(th):
            rows.append(_row("crowded", "CROWDED_SHORTS", "EXH shorts", "off", "EXHAUSTION off" if not exh_on else "guard switched off"))
        else:
            rate = None
            if btc_fs and len(btc_fs) >= 3 and btc_fs[1] is not None and now_s * 1000 - float(btc_fs[2]) <= FUNDING_MAX_AGE_MS:
                rate = btc_fs[1]
            code, unread, _why = ex.crowded_block(rate, th)
            cut = ex.exhaustion_params(th)["crowded_max"]
            reading = (f"BTC funding {float(rate) * 100:+.4f} % · blocks below {cut * 100:+.4f} %" if rate is not None
                       else "BTC settled funding not read (or > 9 h old) — fail-open")
            rows.append(_row("crowded", "CROWDED_SHORTS", "EXH shorts", "unread" if unread else ("block" if code else "pass"), reading))
    except Exception as e:
        rows.append(_row("crowded", "CROWDED_SHORTS", "EXH shorts", "unread", f"read error ({type(e).__name__})"))

    # 🐻 EXH_BEAR80 (DL 650) — new EXHAUSTION shorts on FRENZY coins (WIDE coins are never blocked)
    try:
        from services import exhaustion as ex
        exh_on = ex.exhaustion_enabled(th)
        if not exh_on or not ex.bear80_enabled(th):
            rows.append(_row("bear80", "EXH_BEAR80", "EXH shorts (FRENZY coins)", "off", "EXHAUSTION off" if not exh_on else "guard switched off"))
        else:
            bear = None
            if (isinstance(bear_snap, tuple) and len(bear_snap) >= 3 and bear_snap[0]
                    and now_s - float(bear_snap[0]) <= breadth_max_age_s):
                bear = bear_snap[2]
            # the engine's judge; a signal 10 h after its spike so EXH_EARLY_SPIKE never answers for BEAR80 here
            code, unread, _why = ex.regime_block(bear, 36_000_000, 0, "FRENZY", th)
            bmax = ex.exhaustion_params(th)["bear_max"]
            reading = (f"market {float(bear):.0f} % bearish · blocks above {bmax:g} %" if bear is not None
                       else f"no breadth snapshot ≤ {breadth_max_age_s / 60:.0f} min old — fail-open")
            rows.append(_row("bear80", "EXH_BEAR80", "EXH shorts (FRENZY coins)",
                             "unread" if unread else ("block" if code == ex.B_BEAR80 else "pass"), reading))
    except Exception as e:
        rows.append(_row("bear80", "EXH_BEAR80", "EXH shorts (FRENZY coins)", "unread", f"read error ({type(e).__name__})"))

    # 📉 momentum BTC macro veto — a per-scan local in the engine; the browser reads it from [FILTER_BLOCK_ATTRIB]
    for side, key in (("long", "veto_long"), ("short", "veto_short")):
        on = getattr(th, f"momentum_{side}_entries_enabled", True) is not False
        rows.append(_row(key, f"MACRO VETO {side.upper()}", f"momentum {side}s",
                         "tape" if on else "off", "read from the scan log" if on else f"momentum {side} entries off"))

    # 🚫 Binance request ban — every entry
    rows.append(_row("ban", "BINANCE BAN", "every entry", "block" if ban_active else "pass",
                     "IP banned — no orders until it lifts" if ban_active else "no ban"))
    return rows
