"""Decision-tape PRE-FILL (Live Terminal, DECISION_LOG 707): the last N hours of decisions, read from the bot's own decision tables, so the
tape opens with history instead of the ~2 minutes the log ring buffer holds (a deploy restart empties that buffer).

Sources (current paper / live mode only, read-only):
  · exhaustion_signals / distribution_signals — every BLOCKED / REFUSED EXH and DIST signal (OPENED ones come from the orders)
  · flatbase_episodes — every episode that LEFT tracking in the window without a trade (NOT_FLAT, SKIPPED, REFUSED, MISSED, …)
  · blocked_signals — the armed watch-line / guard refusals (WILLY / HT / ENCORE …: MARKET_CRASH, armed filters)
  · orders — every bot fill opened and every bot position closed in the window (MANUAL excluded)
Each row becomes an event in the SAME shape as the live stream ({ts, level, tag, category, symbol, side, kv, msg}) with a message in the
same format as the engine's own log line, so the browser's tape (static/lt_tape.js) folds history and live lines with one parser.
Never raises: any table that cannot be read is skipped."""
from __future__ import annotations

import calendar
from datetime import datetime, timedelta, timezone
import re
from typing import Dict, List

from live_terminal.tag_map import category_for

MAX_EVENTS = 1500
FB_SILENT = ("TRACKING", "OPENED", "SHADOW", "EXPIRED")   # EXPIRED = the sweep's housekeeping, not a decision


def _ts(dt) -> float:
    return float(calendar.timegm(dt.timetuple())) + dt.microsecond / 1e6 if dt else 0.0


def _ev(ts: float, tag: str, pair: str, side, msg: str) -> Dict:
    return {"id": 0, "ts": ts, "level": "INFO", "tag": tag, "category": category_for(tag, "INFO"), "symbol": pair,
            "side": side, "kv": {}, "msg": msg, "hist": True}


async def history_events(db, is_paper: bool, hours: float = 24.0) -> List[Dict]:
    from sqlalchemy import and_, or_, select
    from models import BlockedSignal, DistributionSignal, ExhaustionSignal, FlatbaseEpisode, NospotSignal, Order
    since = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=max(1.0, min(72.0, float(hours or 24))))
    out: List[Dict] = []

    for model, tag in ((ExhaustionSignal, "EXHAUSTION_SHORT"), (DistributionSignal, "DISTRIBUTION_SHORT"), (NospotSignal, "NOSPOT_SHORT")):   # 🚫🔭 (727)
        try:
            res = await db.execute(select(model.pair, model.signal_at, model.status, model.block, model.reason).where(and_(
                model.is_paper == is_paper, model.signal_at >= since, model.status != "OPENED")))
            for pair, at, status, block, reason in res.all():
                out.append(_ev(_ts(at), tag, pair, "SHORT",
                               f"[{tag}] {pair} signal {at:%m-%d %H:%M} UTC: {status} ({block or status}) — {reason or status}"))
        except Exception:
            continue

    try:
        res = await db.execute(select(FlatbaseEpisode.pair, FlatbaseEpisode.decided_at, FlatbaseEpisode.status, FlatbaseEpisode.reason).where(and_(
            FlatbaseEpisode.is_paper == is_paper, FlatbaseEpisode.decided_at >= since, FlatbaseEpisode.status.notin_(FB_SILENT))))
        for pair, at, status, reason in res.all():
            out.append(_ev(_ts(at), "FLATBASE_SHORT", pair, "SHORT",
                           f"[FLATBASE_SHORT] {pair} episode: {status} ({status}) — {reason or status}"))
    except Exception:
        pass

    try:
        res = await db.execute(select(BlockedSignal.pair, BlockedSignal.at, BlockedSignal.sleeve, BlockedSignal.direction, BlockedSignal.lines).where(and_(
            BlockedSignal.is_paper == is_paper, BlockedSignal.at >= since)))
        for pair, at, sleeve, direction, lines in res.all():
            first = (lines or "BLOCKED").split("+")[0]
            out.append(_ev(_ts(at), str(sleeve or "BLOCKED"), pair, direction,
                           f"[{sleeve}] {pair} signal: BLOCKED ({first}) — refused by {lines or first}"))
    except Exception:
        pass

    try:
        res = await db.execute(select(Order.pair, Order.direction, Order.entry_strategy, Order.entry_price, Order.opened_at, Order.closed_at,
                                      Order.pnl, Order.close_reason, Order.status).where(and_(
            Order.is_paper == is_paper, or_(Order.opened_at >= since, Order.closed_at >= since),
            or_(Order.entry_strategy.is_(None), Order.entry_strategy != "MANUAL"))))
        for pair, d, es, ep, oa, ca, pnl, cr, st in res.all():
            es = re.sub(r"[^A-Z_]", "_", str(es or "MOMENTUM").upper())     # the tape reads "(SLEEVE)" as [A-Z_]+ (FLIP:FAN… → FLIP_FAN…)
            if oa and oa >= since:
                out.append(_ev(_ts(oa), "ENTRY_EXEC", pair, d, f"[ENTRY_EXEC] {pair} {d} ({es}): filled at {ep}"))
            if ca and ca >= since and st == "CLOSED" and pnl is not None:
                out.append(_ev(_ts(ca), "PORTFOLIO_CLOSE", pair, d,
                               f"[PORTFOLIO_CLOSE] {pair} {d} | PnL={float(pnl):+.4f} | reason={cr or 'CLOSED'} ({es})"))
    except Exception:
        pass

    out.sort(key=lambda e: e["ts"])
    return out[-MAX_EVENTS:]
