"""
SCALPARS Trading Platform - Main Application
"""
import asyncio
import json
import functools
import math
import time
import traceback
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional
import re

from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks, Form
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import RedirectResponse
from starlette.middleware.sessions import SessionMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import select, and_, or_, func, desc, delete, update
from sqlalchemy.ext.asyncio import AsyncSession

from database import init_db, get_db, AsyncSessionLocal, locked_commit, locked_execute_commit
from models import Order, Transaction, BotState, PairData, ConfigChangeLog, BnbSwapLog, Investor, InvestorLedger, FundExpense, PhantomFlip, NavSnapshot, MonitorPeriod, BearMonitorPeriod, SurgeTrigger, OrderbookSnap, WillyHoldBlock, FlatbaseEpisode, ExhaustionEpisode, ExhaustionSignal, DistributionSignal, MatchedLongRefusal, BlockedSignal, ExchangeDay, BackupRun, AltCorrUniverse
import config
from config import (
    trading_config, save_trading_config, load_trading_config,
    TradingConfig, ConfidenceConfig, SignalThresholds, InvestmentConfig
)
from services.binance_service import binance_service, set_ban_until, set_ban_persist_callback, get_ban_status, LIVE_CARD_TRANSFER_CACHE_S
from services.trading_engine import trading_engine, realtime_stop_loss_callback, _open_orders_cache, _cache_lock
from services.trading_engine import ManualLimitError, normalize_manual_pair, TradingEngine   # 📖📊 (584) DEPTH_CAP_JOURNAL_KEYS
DEPTH_CAP_ORDER_FIELDS = ('entry_cap_planned_usd', 'entry_cap_entry_side_usd', 'entry_cap_exit_side_usd', 'entry_cap_binding_side', 'entry_cap_final_usd',
                          'entry_cap_frac', 'entry_depth_walk_pct', 'entry_depth_mode', 'entry_slippage_pct', 'entry_book_usd_02', 'entry_book_usd_05',
                          'entry_book_usd_1', 'entry_book_exit_usd_02', 'entry_book_exit_usd_05', 'entry_book_exit_usd_1')   # 📖📊 (584) order rows → the 📖 badge
from services.position_add import add_exit_refusal as _add_exit_refusal   # ➕ (DECISION_LOG 324)
from services.resting_tp import RTP_SLEEVES as _RTP_SLEEVES   # 🎯 (DECISION_LOG 296)
from services.funding_accrual import clear_open_funding as _clear_open_funding   # 💸 (DECISION_LOG 607)
from services.paper_costs import funding_pct_of as _funding_pct_of   # 💸 (DECISION_LOG 613) Closed Orders Funding %
from services.flatbase import FLATBASE_CLASS as _FB_CLS, paid_funding_pct as _fb_paid_funding_pct   # 💸 (2026-11-21 · DL 607) sleeves whose stop reads the GROSS price move
from services.exhaustion import EXHAUSTION_CLASS as _EXH_CLS
from services.distribution import DISTRIBUTION_CLASS as _DIST_CLS
_PRICE_LEVEL_STOP_CLASS = tuple(_FB_CLS) + tuple(_EXH_CLS) + tuple(_DIST_CLS)
from services.golive_guards import algo_order_fired   # 🛡 (DECISION_LOG 816)
from services.golive_guards import RECONCILE_INTERVAL_TICKS, RECONCILE_FALLBACK_AFTER_SKIPS, RECONCILE_FALLBACK_EVERY   # 🔎 (DECISION_LOG 321)
from services.indicators import calculate_indicators, get_signal
from services.websocket_tracker import websocket_tracker

import os
import logging

# Setup logging - configure root logger to show all our messages
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
# Set level for all our loggers
logging.getLogger("services").setLevel(logging.INFO)
logger = logging.getLogger("scalpars")

# Live Terminal — attach the logging handler that captures every LogRecord
# into a thread-safe ring buffer for the /api/terminal/stream SSE endpoint.
# Purely additive: it sits alongside the existing stdout StreamHandler.
# Never raises (see live_terminal/handler.py).
from live_terminal.handler import install as _install_terminal_handler
from live_terminal.stream import (
    start_heartbeat as _start_terminal_heartbeat,
    stop_heartbeat as _stop_terminal_heartbeat,
    event_stream_generator as _terminal_event_stream,
)
_install_terminal_handler()

# Background task control
_scan_task = None
_monitor_task = None
_bnb_swap_task = None
_nav_task = None
_frenzy_task = None
_encore_task = None   # 🔁💰 (677)
_orderbook_task = None
_app_trade_task = None   # 🧾 (DECISION_LOG 329) Binance-app trade recorder
_alt_corr_task = None   # 📈 (DECISION_LOG 383) alt-correlation regime stamp refresher
_mkt_up4h_task = None   # 🌡 (DECISION_LOG 489) Market-hot (top-100 up over 4 h) (rolling top-100) stamp refresher
should_stop = False
_scan_lock = asyncio.Lock()
# 💰 Sep-21 — investor/NAV writes are read-modify-write across separate sessions, so two concurrent
# requests could both read shares=3000, both compute, and last-writer-wins. For a transfer that
# MINTS shares rather than just misreporting one row. SQLite has no row locking and `get_db`
# commits AFTER the handler returns — outside anything the handler holds — so the lock must span
# read -> mutate -> COMMIT. `_investor_serialized` does exactly that. Lock order is always
# _investor_lock -> db_write_lock (inside locked_commit), never the reverse, so it cannot deadlock.
_investor_lock = asyncio.Lock()


def _investor_serialized(fn):
    """Serialize an investor-mutating endpoint and commit INSIDE the lock.

    ⚠ The session is found by TYPE, not by the name "db". Deep review: looking it up as
    kwargs["db"] meant a future endpoint naming its session `session` would be serialized but
    NOT committed inside the lock — silently back to last-writer-wins share minting, with a
    green test suite. Missing session is now a hard error, never a skipped commit.

    ⚠ read-only PREVIEW calls skip the critical section entirely: they mutate nothing, and
    letting a modal preview queue behind (or block) a real transfer is pure contention.

    ⚠ PER-PROCESS lock. Correct under the Procfile's single uvicorn worker; running --workers 2
    would silently restore the race — if this ever moves to multiple workers the lock must become
    a DB-level one (SELECT ... FOR UPDATE on Postgres, or an advisory lock).

    ⚠ In LIVE mode the lock spans _get_nav_per_share -> binance_service.get_balance(), a network
    call with no explicit timeout, so a hung exchange stalls all investor endpoints. Paper mode
    (today) touches only the DB. Registered as a follow-up rather than fixed here.
    """
    @functools.wraps(fn)
    async def _wrapped(*args, **kwargs):
        _body = kwargs.get("body")
        if getattr(_body, "preview", False):
            return await fn(*args, **kwargs)            # read-only dry run — no lock, no commit
        _db = next((v for v in kwargs.values() if isinstance(v, AsyncSession)),
                   next((a for a in args if isinstance(a, AsyncSession)), None))
        if _db is None:
            raise RuntimeError(
                f"{fn.__name__} is @_investor_serialized but exposes no AsyncSession parameter — "
                f"the commit must happen INSIDE the lock or the race is back")
        async with _investor_lock:
            # Defensive: these routes have exactly one dependency (get_db) which emits no SQL, so
            # the session has not begun a transaction and will read A's committed write. Expiring
            # keeps that true if anyone later adds a dependency that reads on this session.
            _db.expire_all()
            # 📈 (DECISION_LOG 337) every share mutator runs here, so the > 0 -> 0 "fund emptied" edge is caught in ONE
            # place (a new /api/investors write route inherits it). Fail-open: a NAV-epoch error never blocks a money op.
            try:
                _shares_before = await _get_total_shares(_db)
            except Exception as _ee:
                _shares_before = None
                logger.error(f"[NAV_EPOCH] shares-before read failed in {fn.__name__}: {_ee}")
            result = await fn(*args, **kwargs)
            try:
                await _nav_epoch_after_share_change(_db, _shares_before)
            except Exception as _ee:
                logger.error(f"[NAV_EPOCH] epoch check failed after {fn.__name__}: {_ee}")
            # commit while still holding the lock, so the next waiter reads committed state rather
            # than its own snapshot. get_db's later commit is a true no-op (verified in review) —
            # it only re-enters the fair write queue once more, which is harmless.
            await locked_commit(_db)
            return result
    _wrapped.__investor_serialized__ = True             # explicit marker; __wrapped__ proves nothing
    return _wrapped



STAMP_GAP_SWEEP_TICKS = 300   # 🚨 (DECISION_LOG 405) monitor ticks (≈1 s) between stamp-gap sweeps


async def monitor_loop():
    """Fast loop (1s) for SL/TP checks and cache updates.
    
    Runs independently of scan_loop so stop-loss monitoring is never
    blocked by slow API calls in scan_and_trade.
    Also runs periodic reconciliation every ~15s (live mode only; DECISION_LOG 321 — was ~60s).
    """
    global should_stop
    logger.info("[MONITOR] Monitor loop started (1s cycle)")
    _RECONCILE_INTERVAL = RECONCILE_INTERVAL_TICKS   # 🔎 (DECISION_LOG 321) ≈15 s: a position closed in the Binance app leaves the dashboard fast (was 60)
    _reconcile_counter = _RECONCILE_INTERVAL - 10   # 🛡 (DECISION_LOG 292 ②) the first live reconcile (orphans + untracked positions) ~10 s after startup, not 60
    _stamp_gap_counter = STAMP_GAP_SWEEP_TICKS - 60   # 🚨 (405) first sweep ~60 s after startup, then every 5 min
    while not should_stop:
        try:
            # Aug-25 (35): yield to any in-flight close commit — this loop's 1Hz write stream
            # was the writer that starved the DOGE/SOL close commits (35s, twice). Bounded wait.
            _cp_wait = 0.0
            while getattr(trading_engine, 'close_db_priority', 0) > 0 and _cp_wait < 30.0:
                await asyncio.sleep(0.1)
                _cp_wait += 0.1
            async with AsyncSessionLocal() as db:
                await trading_engine.initialize(db)
                await trading_engine.update_open_positions(db)
                await trading_engine.update_orders_cache(db)
                await trading_engine.update_post_exit_tracking(db)

                _stamp_gap_counter += 1   # 🚨 (DECISION_LOG 405) the stamp-gap banner sweep, both modes, own task (never blocks this loop)
                if _stamp_gap_counter >= STAMP_GAP_SWEEP_TICKS:
                    _stamp_gap_counter = 0
                    trading_engine.schedule_stamp_gap_refresh()

                _reconcile_counter += 1
                if _reconcile_counter >= _RECONCILE_INTERVAL and not trading_engine.is_paper_mode:
                    _reconcile_counter = 0
                    try:
                        closed = await _reconcile_open_orders(db)
                        if closed:
                            logger.info(f"[MONITOR_RECONCILE] Auto-reconciled {len(closed)} orphan order(s)")
                    except Exception as e:
                        logger.error(f"[MONITOR_RECONCILE] Error during auto-reconciliation: {e}")
        except Exception as e:
            logger.error(f"[ERROR] Error in monitor loop: {e}")
            import traceback
            traceback.print_exc()
        await asyncio.sleep(1)


async def scan_loop():
    """Slow loop for scanning pairs and opening new positions.
    
    Runs in its own task so it never blocks the fast monitor_loop.
    Uses exponential backoff on failures to avoid hammering Binance
    after rate-limit bans.
    """
    global should_stop
    logger.info("[SCAN_LOOP] Waiting 10s before first scan (post-deploy cooldown)...")
    await asyncio.sleep(10)
    logger.info("[SCAN_LOOP] Scan loop started")
    scan_backoff = 1
    while not should_stop:
        try:
            async with AsyncSessionLocal() as db:
                await trading_engine.initialize(db)
                if trading_engine.is_running:
                    async with _scan_lock:
                        await trading_engine.scan_and_trade(db)
                    scan_backoff = 1
        except Exception as e:
            logger.error(f"[ERROR] Error in scan loop: {e}")
            import traceback
            traceback.print_exc()
            scan_backoff = min(scan_backoff * 2, 300)
            logger.warning(f"[SCAN_LOOP] Backing off {scan_backoff}s after error")
        await asyncio.sleep(scan_backoff)


_FRENZY_LOOP_SWITCHES = ('frenzy_long_enabled', 'frenzy_short_observe', 'frenzy_wide_enabled', 'frenzy_lite_enabled', 'frenzy_willy_enabled',
                         'flatbase_short_enabled', 'exhaustion_short_enabled', 'distribution_short_enabled')


def _frenzy_loop_on(th) -> bool:
    """(DL 587 review) the FRENZY pass runs while ANY sleeve on it is on — FLATBASE_SHORT / EXHAUSTION_SHORT / DISTRIBUTION_SHORT ride the
    same pass, so FRENZY_LONG off (DL 587) with every FRENZY sleeve off must not silence them (they fell back to the scan's late inline call).
    (re-review 10) the three short sleeves are read with the SAME helpers _update_frenzy uses (flatbase_enabled / exhaustion_enabled /
    distribution_enabled), never a raw getattr."""
    from services.flatbase import flatbase_enabled
    from services.exhaustion import exhaustion_enabled
    from services.distribution import distribution_enabled
    try:
        if flatbase_enabled(th) or exhaustion_enabled(th) or distribution_enabled(th):
            return True
    except Exception:
        pass
    return any(bool(getattr(th, k, False)) for k in _FRENZY_LOOP_SWITCHES[:5])


async def frenzy_loop():
    """🔥 Oct-3 (DECISION_LOG 191): the FRENZY pass ~4 s after EVERY 5-minute close, in its own task — no longer only after the full
    scan (60–120 s late; the backtest audit: that minute takes the FRENZY long from +0.35 to +0.09 %/trade). Opens stay protected by the
    per-pair lock and the bot-wide open lane (BOT_OPEN_LANE: one bot open at a time, so slot / gross-room / sizing checks never race the
    scan's opens). The scan's inline call remains as the fallback / retry pass and never waits for this one. Never stops on an error."""
    global should_stop
    await asyncio.sleep(15)   # post-deploy: let initialize() and the first scan start
    logger.info("[FRENZY_LOOP] started — the FRENZY pass runs ~4 s after every 5-minute close")
    while not should_stop:
        try:
            _now = time.time()
            await asyncio.sleep(max(1.0, (int(_now // 300) + 1) * 300 + 4 - _now))
            if should_stop:
                break
            _th = config.trading_config.thresholds
            if not _frenzy_loop_on(_th):   # 🪶 Oct-7 (243): LITE runs on the same pass · 🎲 Oct-8 (251) WILLY too · (587 review) FLATBASE / EXHAUSTION / DISTRIBUTION too
                # ⏪ Oct-6 catch-up: FRENZY fully OFF (paused or not) counts as judged — switching it back on never "catches up" a setup that
                # turned ON while the operator had FRENZY off (the per-pair unread map is cleared too). Never raises.
                await trading_engine._frenzy_judged_set(int(time.time() // 300) * 300_000 - 300_000, clear_pairs=True)
                continue
            async with AsyncSessionLocal() as db:
                await trading_engine.initialize(db)
                if trading_engine.is_running:
                    _t0 = time.time()
                    if await trading_engine._update_frenzy(db):
                        logger.info(f"[FRENZY_LOOP] pass done in {time.time() - _t0:.1f}s ({time.time() % 300:.0f}s into the bar)")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"[FRENZY_LOOP] error: {e}")
            await asyncio.sleep(30)


async def encore_loop():
    """🔁💰 (DECISION_LOG 677) ENCORE_LONG: ~2 s after every 5-minute close — setups / triggers / orders while the sleeve is on and the bot runs, and the open ENCORE
    positions' ATR + open-interest upkeep whether it is on or off. Its own task (never waits for the FRENZY pass or the scan). Never stops on an error."""
    global should_stop
    await asyncio.sleep(20)
    logger.info("[ENCORE_LOOP] started — the ENCORE pass runs ~2 s after every 5-minute close")
    while not should_stop:
        try:
            _now = time.time()
            await asyncio.sleep(max(1.0, (int(_now // 300) + 1) * 300 + 2 - _now))
            if should_stop:
                break
            async with AsyncSessionLocal() as db:
                await trading_engine.initialize(db)
            await trading_engine.encore_pass()   # opens only while the bot runs; the open positions' ATR upkeep always
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"[ENCORE_LOOP] error: {e}")
            await asyncio.sleep(30)


async def orderbook_loop():
    """📖 Oct-3 (DECISION_LOG 192): once a minute (20 s in, away from the 5-minute-close rush) an order-book snapshot of every pair with an open
    MANUAL position and every FRENZY-flagged pair (≤ 12) → orderbook_snaps. The control set for the order-book stamps on the operator's clicks
    (Binance keeps no historical books). Exported as BOOK rows in the Decisions CSV. Research only: nothing reads it for a decision.
    Kept 14 days. Never stops on an error."""
    global should_stop
    from services.orderbook_stats import snapshot_pairs, orderbook_metrics, OB_FIELDS
    from services.trading_engine import _frenzy_flags
    await asyncio.sleep(30)
    _last_prune = 0.0
    while not should_stop:
        try:
            _now = time.time()
            await asyncio.sleep(max(1.0, (int(_now // 60) + 1) * 60 + 20 - _now))
            if should_stop:
                break
            async with AsyncSessionLocal() as db:
                _man = [p for (p,) in (await db.execute(select(Order.pair).where(and_(Order.status == "OPEN", Order.entry_strategy == "MANUAL")).distinct())).all()]
                _pairs = snapshot_pairs(list(_frenzy_flags), _man)
                if _pairs:
                    _sem = asyncio.Semaphore(4)

                    async def _one(p):
                        async with _sem:
                            try:
                                _raw = await asyncio.wait_for(binance_service.fetch_orderbook_depth(f"{p[:-4]}/USDT:USDT", 500), 5.0)
                            except Exception:
                                _raw = None
                        return p, (orderbook_metrics(_raw['bids'], _raw['asks']) if _raw else None)
                    _res = await asyncio.gather(*[_one(p) for p in _pairs])
                    _at = datetime.utcfromtimestamp(int(time.time() // 60) * 60)
                    for p, m in _res:
                        if m:
                            db.add(OrderbookSnap(pair=p, at=_at, reason=("MANUAL" if p in _man else "FRENZY"), mid=m.get("mid"), **{k: m.get(k) for k in OB_FIELDS}))
                    try:
                        await locked_commit(db)
                    except Exception as _ce:   # e.g. the same minute written twice across a restart (unique pair + minute)
                        await db.rollback()
                        (logger.debug if "UNIQUE" in str(_ce).upper() else logger.warning)(f"[ORDERBOOK_LOOP] minute not stored: {_ce}")
                if time.time() - _last_prune > 3600:   # lock FIRST, then the delete (deep review: execute-then-lock inverts SQLite's write lock)
                    await locked_execute_commit(db, delete(OrderbookSnap).where(OrderbookSnap.at < datetime.utcnow() - timedelta(days=14)))
                    _last_prune = time.time()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"[ORDERBOOK_LOOP] error: {e}")
            await asyncio.sleep(30)


ALT_CORR_OFFSET_S = 1.0          # 📈 (383 review) the refresh starts 1 s after the 5m close (the closed bar is final on the REST klines by then)

ALT_CORR_REPAIR_EVERY_S = 3600   # 🩹 (DECISION_LOG 443) stamp repair: hourly (and once at boot) — fills of the last 48 h with a NULL alt stamp
ALT_CORR_REPAIR_WINDOW_H = 48    # the stamp-gap banner's window (DECISION_LOG 405)
ALT_CORR_REPAIR_GRACE_MIN = 10   # a fill this fresh may still be inside its own bar's refresh race — left for the next pass
ALT_CORR_REPAIR_MAX = 5          # fills per pass (≤ 5 × 3 bars × 21 reads × weight 2 = 630 weight, only when something is NULL)
ALT_CORR_REPAIR_TRIES = 3        # passes per fill before it is left NULL for good (a fill whose stamp no bar reproduces)
ALT_CORR_REPAIR_BOOT_S = 600     # (review) the first pass ≥ 10 min after boot — never during the boot's heaviest reads
ALT_CORR_REPAIR_DELAY_S = 120    # (review) a pass starts mid-bar (close + ≈ 2 min), away from the refresh / FRENZY / scan burst
ALT_CORR_REPAIR_MAX_WEIGHT = 800 # (review) a pass stops while the IP's used weight (last regime read) is above this …
ALT_CORR_REPAIR_CLOSE_GAP_S = 60 # … or when the next 5m close is this close (the live refresh keeps the room)
_alt_repair_tries: Dict[tuple, int] = {}   # (order id, opened_at) → tries (ids reset on a paper reset)


def _alt_repair_room(tracker) -> bool:
    lim = getattr(tracker, "_limited", None)
    if lim is not None and lim():
        return False
    w = getattr(binance_service, "regime_used_weight", None)
    if w is not None and int(w) > ALT_CORR_REPAIR_MAX_WEIGHT:
        return False
    return 300 - (time.time() % 300) > ALT_CORR_REPAIR_CLOSE_GAP_S


async def alt_corr_repair_pass(tracker=None, now=None, delay_s=0.0) -> int:
    """🩹 (DECISION_LOG 443, operator 11-03: "build the self-repair") recompute the alt-correlation stamp of recent bot fills that
    carry a NULL entry_alt_corr24 / entry_alt_beta24 (a failed price read at entry) from the historical 5m klines, the study's own
    way, and fill ONLY the NULL column(s). A stamped corr must be reproduced exactly first (tracker.repair). Observe-only columns —
    no trading path reads them. → the number of fills repaired. Never raises (except cancellation)."""
    from services.trading_engine import alt_corr_tracker
    from services.origin_view import order_origin
    tracker = tracker or alt_corr_tracker
    fixed = 0
    try:
        if delay_s:
            await asyncio.sleep(delay_s)
        now = now or datetime.utcnow()
        async with AsyncSessionLocal() as db:
            rows = (await db.execute(select(Order.id, Order.pair, Order.opened_at, Order.entry_strategy, Order.confidence,
                                            Order.entry_alt_corr24, Order.entry_alt_beta24).where(and_(
                Order.status.in_(("OPEN", "CLOSED")),
                Order.opened_at >= now - timedelta(hours=ALT_CORR_REPAIR_WINDOW_H),
                Order.opened_at <= now - timedelta(minutes=ALT_CORR_REPAIR_GRACE_MIN),
                or_(Order.entry_alt_corr24.is_(None), Order.entry_alt_beta24.is_(None)))).order_by(Order.opened_at))).all()
        # (review) bot fills only — the banner's origin rule: MANUAL / imported / RECOVERED rows are the operator's, never repaired
        rows = [r for r in rows if order_origin(str(r.entry_strategy or ""), r.confidence) == "BOT"]
        todo = [r for r in rows if _alt_repair_tries.get((r.id, r.opened_at), 0) < ALT_CORR_REPAIR_TRIES][:ALT_CORR_REPAIR_MAX]
        for r in todo:
            if not _alt_repair_room(tracker):   # limited / heavy IP weight / a close is near → stop, no try is spent
                logger.info(f"[ALT_CORR_REPAIR] pass paused before {r.pair} #{r.id} (limited, weight or the next close) — next pass")
                break
            key = (r.id, r.opened_at)
            opened_ms = int(r.opened_at.replace(tzinfo=timezone.utc).timestamp() * 1000)
            res, why = await tracker.repair(opened_ms, r.entry_alt_corr24)
            if res is None:
                lim = getattr(tracker, "_limited", None)
                if lim is not None and lim():   # a back-off mid-repair is not the fill's fault → the try is not spent
                    break
                _alt_repair_tries[key] = _alt_repair_tries.get(key, 0) + 1
                logger.info(f"[ALT_CORR_REPAIR] {r.pair} #{r.id}: not repaired (try {_alt_repair_tries[key]}/{ALT_CORR_REPAIR_TRIES}) — {why}")
                continue
            _alt_repair_tries[key] = _alt_repair_tries.get(key, 0) + 1
            vals = {}
            if r.entry_alt_corr24 is None and res["corr"] is not None:
                vals["entry_alt_corr24"] = res["corr"]
            if r.entry_alt_beta24 is None and res["beta"] is not None:
                vals["entry_alt_beta24"] = res["beta"]
            if not vals:
                logger.info(f"[ALT_CORR_REPAIR] {r.pair} #{r.id}: recomputed, but the NULL value is NULL again (try {_alt_repair_tries[key]})")
                continue
            async with AsyncSessionLocal() as db:   # only a column that is still NULL is written (a concurrent stamp is never overwritten)
                for col, v in vals.items():
                    await locked_execute_commit(db, update(Order).where(and_(Order.id == r.id, getattr(Order, col).is_(None))).values({col: v}))
            fixed += 1
            logger.info(f"[ALT_CORR_REPAIR] {r.pair} #{r.id}: filled {', '.join(f'{k[6:]}={v}' for k, v in vals.items())} "
                        f"(bar {time.strftime('%H:%M', time.gmtime(res['bar_close_ms'] / 1000))} UTC)")
        for k in [k for k in _alt_repair_tries if k[1] is None or k[1] < now - timedelta(hours=ALT_CORR_REPAIR_WINDOW_H)]:
            _alt_repair_tries.pop(k, None)      # outside the window: never selected again
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.warning(f"[ALT_CORR_REPAIR] pass failed (observe-only, trading unaffected): {str(e)[:160]}")
    return fixed
ML_REFUSAL_RETENTION_DAYS = 90   # 🧷 (DECISION_LOG 383) ml_matched_refusals kept 90 days (≤ 1 row / pair / 5 min; live ≈ 10–50 / day)


async def alt_corr_loop():
    """📈 (DECISION_LOG 383) OBSERVE-ONLY: ~1 s after every 5-minute close (383 review: done ≈ close + 3–4 s, before FRENZY's close + 4 s pass
    in the normal case — a fill before it finishes carries the previous bar's value), the alt-correlation regime stamp (services.alt_corr; OBS-R1 / R1b) is
    recomputed for the bar that just closed — its own task and its own public client, so the scan / FRENZY / order paths never wait on it.
    Runs whether the bot is running or stopped and in both modes (the stamp is mode-agnostic: paper = live). Hourly (first ≥ 10 min after boot) it
    starts the 🩹 stamp repair (DECISION_LOG 443) as its own task, mid-bar. Hourly it also prunes the
    🧷 ml_matched_refusals table to ML_REFUSAL_RETENTION_DAYS. Never stops on an error."""
    from services.trading_engine import alt_corr_tracker
    await asyncio.sleep(5)
    _last_prune = _last_uni_prune = _last_bl_prune = 0.0   # 🧱 (527) _last_bl_prune: the blocked-signal prune's own hourly timer
    _last_repair = time.time() - ALT_CORR_REPAIR_EVERY_S + ALT_CORR_REPAIR_BOOT_S   # 🩹 the first repair pass ≥ 10 min after boot
    _repair_task = None
    try:
        while not should_stop:
            try:
                await alt_corr_tracker.refresh()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"[ALT_CORR] loop error: {str(e)[:120]}")
            if time.time() - _last_repair > ALT_CORR_REPAIR_EVERY_S and (_repair_task is None or _repair_task.done()):
                _last_repair = time.time()   # 🩹 (DECISION_LOG 443) its own task, starting mid-bar: never delays or crowds the next bar
                _repair_task = asyncio.create_task(alt_corr_repair_pass(alt_corr_tracker, delay_s=ALT_CORR_REPAIR_DELAY_S))
            try:
                if time.time() - _last_prune > 3600:
                    _last_prune = time.time()
                    async with AsyncSessionLocal() as db:   # lock FIRST, then the delete (locked_execute_commit)
                        await locked_execute_commit(db, delete(MatchedLongRefusal).where(
                            MatchedLongRefusal.at < datetime.utcnow() - timedelta(days=ML_REFUSAL_RETENTION_DAYS)))
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"[ML_MATCHED_REFUSAL] prune skipped: {str(e)[:120]}")
            try:
                if time.time() - _last_bl_prune > 3600:   # 🧱 (527) its own hourly timer
                    _last_bl_prune = time.time()
                    async with AsyncSessionLocal() as db:
                        await locked_execute_commit(db, delete(BlockedSignal).where(   # 🧱 (527) blocked signals kept 180 days
                            BlockedSignal.at < datetime.utcnow() - timedelta(days=180)))
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"[BLOCKED_SIGNAL] prune skipped: {str(e)[:120]}")
            try:
                if time.time() - _last_uni_prune > 3600:
                    _last_uni_prune = time.time()
                    async with AsyncSessionLocal() as db:   # 🔒 (DECISION_LOG 445) frozen day lists: 30 days kept (the repair reaches 48 h back)
                        await locked_execute_commit(db, delete(AltCorrUniverse).where(
                            AltCorrUniverse.day_ms < int((time.time() - 30 * 86400) * 1000)))
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"[ALT_CORR] day-list prune skipped: {str(e)[:120]}")
            _now = time.time()
            await asyncio.sleep(max(1.0, (int(_now // 300) + 1) * 300 + ALT_CORR_OFFSET_S - _now))
    finally:
        if _repair_task is not None and not _repair_task.done():   # (review) shutdown: the pass stops with its parent loop
            _repair_task.cancel()


MKT_UP4H_OFFSET_S = 90.0       # 🌡 (DECISION_LOG 489, safety review) the hourly refresh starts at HH:01:30 — off the HH:00 5m-close scan burst (fills before it: NULL → repaired); was HH:00:05 (the closed 1h bar is final on REST klines by then) …
MKT_UP4H_DAY_OFFSET_S = 30.0   # … and at 00:00:30 UTC at the day turn (the new day's list: the 24 h ticker = the previous UTC day)
MKT_UP4H_BOOT_S = 90.0            # 🔒 the first pass 90 s after start — never in front of the boot's first scan / reads
MKT_UP4H_RETRY_S = 60.0        # a failed hour is retried every minute …
MKT_UP4H_RETRY_UNTIL_S = 900   # … for its first 15 min (fills meanwhile stamp NULL → the 🩹 repair)
MKT_UP4H_REPAIR_WINDOW_H = 48  # 🩹 bot fills of the last 48 h with a NULL Market-hot stamp (the stamp-gap banner's window)
MKT_UP4H_REPAIR_GRACE_MIN = 10
MKT_UP4H_REPAIR_MAX_HOURS = 3  # distinct entry hours per pass (≤ 3 × 100 reads × weight 1, only when something is NULL)
MKT_UP4H_REPAIR_TRIES = 3
MKT_UP4H_REPAIR_DELAY_S = 1500 # a pass starts at ≈ HH:25, away from the hourly refresh and the 5m closes' bursts
_mb_repair_tries: Dict[int, int] = {}   # entry-hour bar close ms → tries


async def mkt_up4h_repair_pass(tracker=None, now=None, delay_s=0.0) -> int:
    """🩹 (DECISION_LOG 489) recompute the Market-hot (top-100 up over 4 h) stamp of recent BOT fills that carry NULL (entry_mkt_up4h_pct AND
    entry_mkt_up4h_n both NULL = never computed — a NULL share WITH an n is a real < 30 reading and stays) from the day's stored list +
    historical 1h klines — services.mkt_up4h's same functions. Fills ONLY the NULL columns. Pre-deploy fills have no stored list and stay
    NULL. → fills repaired. Never raises (except cancellation)."""
    from services.trading_engine import mkt_up4h_tracker
    from services.origin_view import order_origin
    from services.mkt_up4h import last_closed_bar_ms
    tracker = tracker or mkt_up4h_tracker
    fixed = 0
    try:
        if delay_s:
            await asyncio.sleep(delay_s)
        now = now or datetime.utcnow()
        async with AsyncSessionLocal() as db:
            rows = (await db.execute(select(Order.id, Order.pair, Order.opened_at, Order.entry_strategy, Order.confidence).where(and_(
                Order.status.in_(("OPEN", "CLOSED")),
                Order.opened_at >= now - timedelta(hours=MKT_UP4H_REPAIR_WINDOW_H),
                Order.opened_at <= now - timedelta(minutes=MKT_UP4H_REPAIR_GRACE_MIN),
                Order.entry_mkt_up4h_pct.is_(None), Order.entry_mkt_up4h_n.is_(None))).order_by(Order.opened_at))).all()
        rows = [r for r in rows if order_origin(str(r.entry_strategy or ""), r.confidence) == "BOT"]   # the operator's rows are never repaired
        by_hour = {}
        for r in rows:
            ms = int(r.opened_at.replace(tzinfo=timezone.utc).timestamp() * 1000)
            by_hour.setdefault(last_closed_bar_ms(ms), []).append((r, ms))
        todo = [h for h in sorted(by_hour) if _mb_repair_tries.get(h, 0) < MKT_UP4H_REPAIR_TRIES][:MKT_UP4H_REPAIR_MAX_HOURS]
        for h in todo:
            if not _alt_repair_room(tracker):   # limited / heavy IP weight / a 5m close is near → stop, no try spent
                logger.info("[MKT_UP4H_REPAIR] pass paused (limited, weight or the next close) — next pass")
                break
            _mb_repair_tries[h] = _mb_repair_tries.get(h, 0) + 1
            r0, ms0 = by_hour[h][0]             # ONE read set per entry hour: same last closed bar + same day list → the same value for every fill in it
            res, why = await tracker.repair(ms0)
            if res is None:
                logger.info(f"[MKT_UP4H_REPAIR] {len(by_hour[h])} fill(s) of the {time.strftime('%Y-%m-%d %H:%M', time.gmtime(h / 1000))} UTC hour "
                            f"(first {r0.pair} #{r0.id}): not repaired (try {_mb_repair_tries[h]}/{MKT_UP4H_REPAIR_TRIES}) — {why}")
                continue
            ids = [r.id for r, _ms in by_hour[h]]
            async with AsyncSessionLocal() as db:   # ONE tiny write per entry hour, after the reads (no lock across network I/O); only while still NULL
                await locked_execute_commit(db, update(Order).where(and_(Order.id.in_(ids), Order.entry_mkt_up4h_pct.is_(None),
                                                                         Order.entry_mkt_up4h_n.is_(None)))
                                            .values(entry_mkt_up4h_pct=res['pct'], entry_mkt_up4h_n=res['n']))
            fixed += len(ids)
            logger.info(f"[MKT_UP4H_REPAIR] {len(ids)} fill(s) of the {time.strftime('%Y-%m-%d %H:%M', time.gmtime(h / 1000))} UTC hour: "
                        f"up4h={res['pct']} n={res['n']} (bar {time.strftime('%H:%M', time.gmtime(res['bar_close_ms'] / 1000))} UTC)")
        lo = int((now - timedelta(hours=MKT_UP4H_REPAIR_WINDOW_H + 2)).replace(tzinfo=timezone.utc).timestamp() * 1000)
        for k in [k for k in _mb_repair_tries if k < lo]:
            _mb_repair_tries.pop(k, None)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.warning(f"[MKT_UP4H_REPAIR] pass failed (observe-only, trading unaffected): {str(e)[:160]}")
    return fixed


def _mkt_up4h_next_wake(now_s: float) -> float:
    """seconds until the next hourly refresh: HH:01:30, or 00:00:30 UTC at the day turn. Pure."""
    nxt = (int(now_s // 3600) + 1) * 3600
    return max(1.0, nxt + (MKT_UP4H_DAY_OFFSET_S if nxt % 86400 == 0 else MKT_UP4H_OFFSET_S) - now_s)


def _mkt_up4h_on() -> bool:
    """the mkt_up4h_enabled kill switch (DECISION_LOG 489). Never raises (an unreadable config = off)."""
    try:
        return bool(getattr(config.trading_config, 'mkt_up4h_enabled', True))
    except Exception:
        return False


from services.mkt_up4h import last_closed_bar_ms as _mkt_last_closed_bar_ms   # (491 review)


async def mkt_up4h_loop():
    """🌡 (DECISION_LOG 489) OBSERVE-ONLY, ZERO-RISK: once per hour (HH:01:30; 00:00:30 UTC at the day turn, when the day's rolling top-100 list
    is built) the Market-hot share (% of the rolling top-100 up over 4 h, services.mkt_up4h) is computed for the 1h bar that just closed — its
    own task on the regime public client (≈ 100 weight / hour + 41 / day, 3 reads in flight), so the scan / FRENZY / order paths never wait on
    it; no read starts while banned / rate-limited, while the IP's used weight is above WEIGHT_CEILING (services/mkt_up4h.py) or while `mkt_up4h_enabled` is off (then the loop
    only sleeps and every stamp is NULL). First pass MKT_UP4H_BOOT_S after start (never in front of the boot's first scan). A failed hour is
    retried each minute for 15 min. Hourly (≈ HH:25) the 🩹 repair runs as its own task; once a day the stored day lists are pruned to 30
    days. Every iteration is wrapped: an error is logged, never propagated."""
    from services.trading_engine import mkt_up4h_tracker
    from models import MktUp4hUniverse
    await asyncio.sleep(MKT_UP4H_BOOT_S)
    _last_prune = 0.0
    _repair_task = None
    try:
        while not should_stop:
            ok = None
            try:
                if not _mkt_up4h_on():
                    await asyncio.sleep(_mkt_up4h_next_wake(time.time()))
                    continue
                ok = await mkt_up4h_tracker.refresh()
                if ok is not None and ok.get("bar_close_ms") != _mkt_last_closed_bar_ms(int(time.time() * 1000)):
                    ok = None                                # (491 review) the pass ended on an older hour → retry this one in 60 s
                if _repair_task is None or _repair_task.done():
                    _repair_task = asyncio.create_task(mkt_up4h_repair_pass(mkt_up4h_tracker, delay_s=MKT_UP4H_REPAIR_DELAY_S))
                if time.time() - _last_prune > 86400:
                    _last_prune = time.time()
                    async with AsyncSessionLocal() as db:
                        await locked_execute_commit(db, delete(MktUp4hUniverse).where(
                            MktUp4hUniverse.day_ms < int((time.time() - 30 * 86400) * 1000)))
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"[MKT_UP4H] loop error (observe-only, trading unaffected): {str(e)[:120]}")
            try:
                _now = time.time()
                if ok is None and _mkt_up4h_on() and (_now % 3600) < MKT_UP4H_RETRY_UNTIL_S:
                    await asyncio.sleep(MKT_UP4H_RETRY_S)
                else:
                    await asyncio.sleep(_mkt_up4h_next_wake(_now))
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(60)
    finally:
        if _repair_task is not None and not _repair_task.done():
            _repair_task.cancel()


async def bnb_swap_loop():
    """Periodic loop to check BNB balance and auto-swap USDT to BNB for fee coverage."""
    global should_stop
    # Aug-26: wake every 15 min — the ACTION stays gated to bnb_check_interval_hours inside
    # bnb_scheduled_check; frequent wakes exist so the live emergency bypass can actually
    # notice a threshold breach between the 6h routine swaps (B5 gap: BNB $11 for hours unseen).
    interval = 900
    logger.info(f"[BNB_LOOP] BNB swap loop started (wake 15min; routine action gated {config.trading_config.bnb_check_interval_hours}h; live emergency bypass below 25% of threshold)")
    await asyncio.sleep(60)
    while not should_stop:
        try:
            await trading_engine._sync_fee_rates()  # Sep-3 review I2: fee auto-sync must survive bnb_swap_enabled=false (24h self-throttle, fail-open)
            if config.trading_config.bnb_swap_enabled:
                async with AsyncSessionLocal() as db:
                    await trading_engine.initialize(db)
                    await trading_engine.bnb_scheduled_check(db)
        except Exception as e:
            logger.error(f"[BNB_LOOP] Error in BNB swap loop: {e}")
            import traceback
            traceback.print_exc()
        await asyncio.sleep(interval)


async def _nav_start_value(db: AsyncSession, nav: float, now_utc: datetime):
    """⚪ (DECISION_LOG 813) the epoch's starting NAV / share, still to be recorded → (BotState row, value) or None: its earliest snapshot,
    else the one being written now. READS ONLY — the caller assigns it right before its locked_commit (a dirty row here would autoflush at
    the next SELECT and take the SQLite file lock outside the write queue). A write stamped before the epoch began (the 337 race) records
    nothing. Display only: never raises."""
    try:
        st = (await db.execute(select(BotState).limit(1))).scalar_one_or_none()
        if st is None or st.nav_epoch_start_nav is not None:
            return None
        if st.nav_epoch_started_at is not None and now_utc < st.nav_epoch_started_at:
            return None
        q = select(NavSnapshot.nav_per_share)
        clause = _nav_epoch_clause(st.nav_epoch_start, st.nav_epoch_started_at)
        if clause is not None:
            q = q.where(clause)
        first = (await db.execute(q.order_by(NavSnapshot.date).limit(1))).scalar()
        return st, round(float(first or nav), 6)
    except Exception as e:
        logger.warning(f"[NAV_EPOCH] starting NAV / share not recorded ({str(e)[:80]}) — retried next hour")
        return None


async def _nav_snapshot_once(db: AsyncSession, now_utc: datetime = None) -> bool:
    """One hourly NAV upsert (body of nav_snapshot_loop; split out so the epoch race is testable). Returns True if a row
    was written. 📈 (DECISION_LOG 337, review I1) the write time is taken FIRST — before the shares / equity reads — so
    a row built from reads that pre-date a concurrent epoch (last investor deleted between the read and the write) is
    stamped BEFORE nav_epoch_started_at and stays excluded from the new history. Explicit (not func.now(): 1-s
    resolution, and skipped on a no-change upsert)."""
    _now_utc = now_utc or datetime.utcnow()
    total_shares = await _get_total_shares(db)
    if total_shares <= _NAV_SHARES_EPS:          # (337 I3) dust is "no shares" — NAV undefined
        return False
    # _get_portfolio_value raises on a failed live balance fetch (C1) — caught by the loop, snapshot skipped,
    # retried next hour. The <=0 guard is a second line of defense: never persist a zero/negative-equity NAV.
    portfolio = await _get_portfolio_value(db)
    if portfolio <= 0:
        logger.warning(f"[NAV_LOOP] Skipping snapshot: non-positive portfolio value {portfolio}")
        return False
    await _nav_unbooked_check(db, portfolio)   # (422) flag only until it has been seen on real live data
    nav = portfolio / total_shares
    today = _nav_day_utc3(_now_utc)
    _start = await _nav_start_value(db, nav, _now_utc)   # ⚪ (813) read before the day row below is overwritten
    snap = (await db.execute(select(NavSnapshot).where(NavSnapshot.date == today))).scalar_one_or_none()
    if snap:
        _ep_day, _ep_at = await _get_nav_epoch(db)
        if _ep_day == today and _ep_at is not None and (snap.updated_at is None or snap.updated_at < _ep_at) \
                and _now_utc >= _ep_at:
            logger.info(f"[NAV_EPOCH] {today}: the epoch day's pre-epoch row (NAV {snap.nav_per_share}, "
                        f"portfolio {snap.portfolio_value}, shares {snap.total_shares}) is superseded by the new fund's first write")
        snap.portfolio_value = round(portfolio, 2)
        snap.total_shares = round(total_shares, 6)
        snap.nav_per_share = round(nav, 6)
        snap.updated_at = _now_utc
    else:
        db.add(NavSnapshot(date=today, portfolio_value=round(portfolio, 2), total_shares=round(total_shares, 6),
                           nav_per_share=round(nav, 6), updated_at=_now_utc))
    if _start is not None:
        _start[0].nav_epoch_start_nav = _start[1]
    await locked_commit(db)
    if _start is not None:
        logger.info(f"[NAV_EPOCH] starting NAV / share recorded: {_start[1]}")
    return True


async def nav_snapshot_loop():
    """Hourly NAV/share snapshot (Jul 2, 2026). Upserts one row per UTC-3 calendar
    day, so today's row tracks live equity and yesterday's last write becomes the
    end-of-day close. Skips while no shares exist (NAV undefined). Runs on the
    server, not the browser — history accrues even with the dashboard closed."""
    global should_stop
    await asyncio.sleep(120)  # let engine/WS warm up so current_price is populated
    logger.info("[NAV_LOOP] NAV snapshot loop started (hourly)")
    while not should_stop:
        try:
            async with _investor_lock:   # (422) shares and equity read together, never inside a top-up
                async with AsyncSessionLocal() as db:
                    await _nav_snapshot_once(db)
        except Exception as e:
            logger.error(f"[NAV_LOOP] Error in NAV snapshot loop: {e}")
        await asyncio.sleep(3600)


async def start_background_tasks():
    """Start background trading tasks"""
    global _scan_task, _monitor_task, _bnb_swap_task, _nav_task, _frenzy_task, _encore_task, _orderbook_task, _app_trade_task, _alt_corr_task, _mkt_up4h_task, should_stop
    should_stop = False
    
    # Start WebSocket tracker for real-time price tracking
    await websocket_tracker.start()
    logger.info("[STARTUP] WebSocket price tracker started")
    
    # Register real-time stop loss callback
    websocket_tracker.set_price_callback(realtime_stop_loss_callback)
    logger.info("[STARTUP] Real-time stop loss callback registered")

    async def has_open_orders() -> bool:
        async with AsyncSessionLocal() as db:
            result = await db.execute(select(func.count(Order.id)).where(Order.status == "OPEN"))
            return (result.scalar() or 0) > 0

    websocket_tracker.set_open_orders_callback(has_open_orders)
    logger.info("[STARTUP] Open-orders callback registered for WS staleness check")
    
    _monitor_task = asyncio.create_task(monitor_loop())
    _scan_task = asyncio.create_task(scan_loop())
    _bnb_swap_task = asyncio.create_task(bnb_swap_loop())
    _nav_task = asyncio.create_task(nav_snapshot_loop())
    _frenzy_task = asyncio.create_task(frenzy_loop())   # 🔥 Oct-3: FRENZY at the bar close, not after the scan
    _encore_task = asyncio.create_task(encore_loop())   # 🔁💰 (677) ENCORE_LONG, its own 5m pass
    _orderbook_task = asyncio.create_task(orderbook_loop())   # 📖 Oct-3: order-book snapshots (research)
    _alt_corr_task = asyncio.create_task(alt_corr_loop())   # 📈 (DECISION_LOG 383) alt-correlation stamp, once per 5m close (observe-only)
    _mkt_up4h_task = asyncio.create_task(mkt_up4h_loop())   # 🌡 (DECISION_LOG 489) Market-hot (top-100 up over 4 h) stamp, once per hour (observe-only)
    # 🧾 (DECISION_LOG 329) Binance-app trade recorder: own task + own sessions, LIVE only and app_trade_record_enabled checked every pass
    # (the task idles in paper / switched off); runs while the bot is stopped too — the operator's app trades happen then as well
    from services.app_trades import app_trade_loop as _app_trade_loop
    _app_trade_task = asyncio.create_task(_app_trade_loop(lambda: should_stop))
    # 🗄 (DECISION_LOG 436) track record: daily DB backup (S3) + the daily Binance record — own task, own sessions, never the trading loops
    global _track_task
    from services.track_record import track_record_loop as _track_record_loop, code_version as _code_version_boot
    logger.info(f"[TRACK_RECORD] code version {_code_version_boot()}")   # fixed at boot: each process records the code it started with
    _track_task = asyncio.create_task(_track_record_loop(lambda: should_stop))
    # 📒 (DECISION_LOG 457) monthly accounting statements: the previous Argentina month, built on day 2 from Binance, stored for good
    global _acct_task
    from services.accounting_export import statement_loop as _statement_loop
    _acct_task = asyncio.create_task(_statement_loop(lambda: should_stop, _ACCOUNTING_LOCK))
    # 💸 (DECISION_LOG 539) open-trade funding accrual (paper AND live): own task + own sessions, bookkeeping only (no exit reads it)
    global _funding_task
    from services.funding_accrual import funding_accrual_loop as _funding_accrual_loop
    _funding_task = asyncio.create_task(_funding_accrual_loop(lambda: should_stop))
    logger.info("[STARTUP] Monitor, scan, BNB swap, NAV snapshot and FRENZY loops started independently")


async def stop_background_tasks():
    """Stop background trading tasks"""
    global _scan_task, _monitor_task, _bnb_swap_task, _nav_task, _frenzy_task, _encore_task, _orderbook_task, _app_trade_task, _alt_corr_task, _mkt_up4h_task, should_stop
    should_stop = True

    # Stop WebSocket tracker
    await websocket_tracker.stop()
    logger.info("[SHUTDOWN] WebSocket price tracker stopped")

    _fdt = globals().get('_funding_task')   # 💸 (DECISION_LOG 539) open-trade funding accrual: cancelled (the next start re-reads from the marker)
    if _fdt is not None and not _fdt.done():
        _fdt.cancel()
        try:
            await _fdt
        except (asyncio.CancelledError, Exception):
            pass
    _at = globals().get('_acct_task')   # 📒 (DECISION_LOG 457) the monthly statement loop: cancelled (a half-built month is retried next start)
    if _at is not None and not _at.done():
        _at.cancel()
        try:
            await _at
        except (asyncio.CancelledError, Exception):
            pass
    _tt = globals().get('_track_task')   # 🗄 (DECISION_LOG 436) the track-record loop: cancelled and awaited (a backup already in its
    if _tt is not None and not _tt.done():   # worker thread finishes on its own; the next pass re-runs anything left undone)
        _tt.cancel()
        try:
            await _tt
        except (asyncio.CancelledError, Exception):
            pass
    for task in (_monitor_task, _scan_task, _bnb_swap_task, _nav_task, _frenzy_task, _encore_task, _orderbook_task):
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
    await trading_engine.stop_ht_burst_loop()   # 💥 (DECISION_LOG 619 review) the WILLY_HT burst 1m buffer loop: cancelled + awaited before the clients close
    _sg_task = trading_engine.__dict__.get('_stamp_gap_task')   # 🚨 (DECISION_LOG 405) a read-only sweep in flight at shutdown
    if _sg_task is not None and not _sg_task.done():
        _sg_task.cancel()
    if _alt_corr_task:   # 📈 (DECISION_LOG 383) the alt-correlation stamp refresher (observe-only)
        _alt_corr_task.cancel()
        try:
            await _alt_corr_task
        except (asyncio.CancelledError, Exception):
            pass
    if _mkt_up4h_task:   # 🌡 (DECISION_LOG 489) the Market-hot (top-100 up over 4 h) refresher (observe-only)
        _mkt_up4h_task.cancel()
        try:
            await _mkt_up4h_task
        except (asyncio.CancelledError, Exception):
            pass
    if _app_trade_task:   # 🧾 (DECISION_LOG 329) the Binance-app trade recorder (cancelled mid-pass: rows already written stay; cursor kept)
        _app_trade_task.cancel()
        try:
            await _app_trade_task
        except (asyncio.CancelledError, Exception):
            pass

    # Aug-24 (33): cancel in-flight fire-and-forget funding stamps so a deploy doesn't log
    # "Task was destroyed but it is pending" (fail-open metric — a lost stamp stays NULL).
    for _bt in list(getattr(trading_engine, "_bg_tasks", ())):
        _bt.cancel()
    await asyncio.gather(*list(getattr(trading_engine, "_bg_tasks", ())), return_exceptions=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    # Startup
    logger.info("[STARTUP] Initializing database...")
    await init_db()
    # 🎯 (DECISION_LOG 296, checklist #1) protective_tp_order_id was the retired April protective-stops column: a legacy id on an OPEN row with no
    # resting_tp_price is cleared ([RESTING_TP_LEGACY_CLEARED]) so it can never be read as a resting TP / block a close. Never raises.
    await trading_engine.resting_tp_legacy_clear()

    # Jun 1, 2026 — one-time opening-balance seed for the investor ledger.
    # Existing investors predate the ledger (no dated history). Seed ONE OPENING
    # row per investor who has none yet, so their history isn't empty. Guarded by
    # "has zero ledger rows" so it never double-seeds across restarts.
    try:
        async with AsyncSessionLocal() as _seed_db:
            _existing = (await _seed_db.execute(select(Investor))).scalars().all()
            for _inv in _existing:
                _has = (await _seed_db.execute(
                    select(func.count(InvestorLedger.id)).where(InvestorLedger.investor_id == _inv.id)
                )).scalar()
                if not _has:
                    _seed_db.add(InvestorLedger(
                        investor_id=_inv.id, type="OPENING",
                        amount=round(_inv.total_deposited or 0.0, 2),
                        nav_at_time=None, shares_delta=round(_inv.shares or 0.0, 6),
                        note=f"Opening balance — pre-ledger (deposited ${_inv.total_deposited:.2f}, withdrawn ${_inv.total_withdrawn:.2f})",
                        created_at=_inv.created_at,
                    ))
            await locked_commit(_seed_db)
    except Exception as _e:
        logger.warning(f"[INVESTOR_LEDGER] opening-balance seed skipped: {_e}")

    # Clear any stale ban state from DB on startup (fresh deploy = fresh IP)
    async with AsyncSessionLocal() as db:
        ban_row = await db.execute(select(BotState).limit(1))
        bot_state = ban_row.scalar_one_or_none()
        if bot_state and bot_state.ban_until and bot_state.ban_until > 0:
            bot_state.ban_until = 0
            await locked_commit(db)
            logger.info("[STARTUP] Cleared stale ban state from DB (fresh deploy)")
    
    # Register callback to persist ban state to DB when detected
    def _persist_ban(ban_epoch: float):
        import asyncio as _aio
        async def _save():
            async with AsyncSessionLocal() as _db:
                result = await _db.execute(select(BotState).limit(1))
                state = result.scalar_one_or_none()
                if state:
                    state.ban_until = ban_epoch
                    await locked_commit(_db)
                    logger.info(f"[BINANCE] Ban state persisted to DB: expires at {ban_epoch:.0f}")
        try:
            loop = _aio.get_running_loop()
            _t = loop.create_task(_save())
            trading_engine._bg_tasks.add(_t)  # Sep-7 hygiene: unreferenced task could be GC'd before running (ban persistence dropped)
            _t.add_done_callback(trading_engine._bg_tasks.discard)
        except RuntimeError:
            pass
    set_ban_persist_callback(_persist_ban)
    
    try:   # 🗄 Oct-8: the market-cap cache survives restarts / deploys (staleness rule applied on load) — before the first scan
        from services import mcap_service as _mcs_boot
        _mcs_boot.load_persisted()
    except Exception as _mce:
        logger.warning(f"[MCAP] persisted cache load skipped: {_mce}")

    logger.info("[STARTUP] Starting background tasks...")
    await start_background_tasks()
    
    # Subscribe to WebSocket for any existing open orders and restore bot state
    async with AsyncSessionLocal() as db:
        # Initialize trading engine state from database
        await trading_engine.initialize(db)
        
        # If bot was running before shutdown, set fresh started_at for accurate timing
        if trading_engine.is_running and trading_engine.started_at is None:
            trading_engine.started_at = datetime.utcnow()
            await trading_engine.save_state(db)
            logger.info(f"[STARTUP] Resumed running bot with saved runtime: {trading_engine.total_runtime_seconds}s")
        
        result = await db.execute(
            select(Order).where(Order.status == "OPEN")
        )
        open_orders = result.scalars().all()
        for order in open_orders:
            # Subscribe without resetting - preserve any existing tracking data
            # The order's low_price_since_entry/high_price_since_entry are stored in DB
            # We don't want to reset WebSocket tracker on server restart
            await websocket_tracker.subscribe_pair(order.pair)  # No initial_price = no reset
        if open_orders:
            logger.info(f"[STARTUP] Subscribed to {len(open_orders)} open order pairs for WebSocket tracking (preserved existing tracking)")
    
    # 📈 (DECISION_LOG 337) a fund that emptied before the epoch code existed gets its NAV-history start once (logged; no data touched)
    try:
        async with AsyncSessionLocal() as _ep_db:
            if await _nav_epoch_startup_backfill(_ep_db):
                await locked_commit(_ep_db)
    except Exception as _epe:
        logger.warning(f"[NAV_EPOCH] startup backfill skipped: {_epe}")
    # 📈 (DECISION_LOG 422) one-time restatement of a paper fund whose top-up read as profit
    try:
        async with _investor_lock:
            async with AsyncSessionLocal() as _nr_db:
                if await _nav_rebuild_once(_nr_db):
                    await locked_commit(_nr_db)
    except Exception as _nre:
        logger.error(f"[NAV_REBUILD] failed, nothing changed: {_nre}")

    # Live Terminal — start background heartbeat task once event loop is up
    _start_terminal_heartbeat()

    logger.info("[STARTUP] SCALPARS Trading Platform started")
    yield
    # Shutdown
    logger.info("[SHUTDOWN] Stopping background tasks...")
    _stop_terminal_heartbeat()
    try:
        await stop_background_tasks()
    finally:
        try:   # 📓 Sep-30: write the decision journal's buffer (a deploy restart used to drop up to one scan of lines)
            from services import decision_journal as _djs
            _djs.flush()
        except Exception:
            pass
    
    # Save runtime before shutdown (so it persists across server restarts)
    async with AsyncSessionLocal() as db:
        if trading_engine.is_running and trading_engine.started_at:
            # Add elapsed time to total and clear started_at
            elapsed = (datetime.utcnow() - trading_engine.started_at).total_seconds()
            trading_engine.total_runtime_seconds += int(elapsed)
            trading_engine.started_at = None
            await trading_engine.save_state(db)
            logger.info(f"[SHUTDOWN] Saved runtime: {trading_engine.total_runtime_seconds}s")
    
    await binance_service.close()
    logger.info("[SHUTDOWN] SCALPARS Trading Platform stopped")


# Create FastAPI app
app = FastAPI(
    title="SCALPARS Trading Platform",
    description="Automated crypto futures trading bot",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Sep-7 full-review: the repo previously shipped KNOWN fallbacks for both secrets. EB has both
# env vars set (verified); if they ever go missing, fall back to unguessable per-boot randoms —
# auth stays closed instead of open, and the CRITICAL log says exactly what to fix.
import secrets as _secrets
import hmac as _hmac
LOGIN_PASSWORD = os.environ.get("LOGIN_PASSWORD")
if not LOGIN_PASSWORD:
    logging.getLogger("scalpars").critical("[AUTH] LOGIN_PASSWORD env var missing — login DISABLED with a random password until it is set (EB: environment properties)")
    LOGIN_PASSWORD = _secrets.token_urlsafe(24)

class AuthMiddleware(BaseHTTPMiddleware):
    OPEN_PATHS = {"/login", "/static", "/favicon.ico"}

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if any(path == p or path.startswith(p + "/") for p in self.OPEN_PATHS):
            return await call_next(request)
        if not request.session.get("authenticated"):
            if path.startswith("/api/"):
                return JSONResponse({"detail": "Not authenticated"}, status_code=401)
            return RedirectResponse(url="/login", status_code=302)
        return await call_next(request)

app.add_middleware(AuthMiddleware)
app.add_middleware(
    SessionMiddleware,
    secret_key=os.environ.get("SESSION_SECRET") or _secrets.token_hex(32),  # Sep-7: missing env → per-boot random (sessions reset, forgery impossible) instead of a repo-known constant
    max_age=60 * 60 * 24 * 30,
)
# 🗜 (DECISION_LOG 475, operator 11-05 "why reload in mobile takes so long?") — the 2.6 MB dashboard and every JSON payload went out
# uncompressed (nginx on EB does not gzip proxied responses): ≈ 3–6 s of download per phone reload. Gzip → ≈ 450 KB. Added LAST so it is
# the OUTERMOST layer (compresses the login redirect / page / API output alike). Starlette's GZip never compresses text/event-stream
# (the 🖥 live terminal feed stays a live stream — test-pinned) and skips bodies under 1 KB. The stream path is ALSO skipped by name, so
# the feed never depends on which Starlette version EB installs (requirements pin fastapi only).
# Already-compressed files (images, Excel = zip) are skipped by path too: gzip would only burn CPU (deep review 475).
class _GZipExceptStreams(GZipMiddleware):
    STREAM_PATHS = ("/api/terminal/stream", "/")   # "/" = the dashboard, served pre-compressed by root() (never encoded twice on any Starlette)
    COMPRESSED_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".xlsx", ".zip", ".gz", ".pdf", "/file")   # /file = accounting xlsx job · .pdf = investor statements (476)

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope.get("type") == "http" and (path in self.STREAM_PATHS or path.lower().endswith(self.COMPRESSED_SUFFIXES)):
            await self.app(scope, receive, send)
            return
        await super().__call__(scope, receive, send)


app.add_middleware(_GZipExceptStreams, minimum_size=1000, compresslevel=6)

# Create directories if they don't exist
os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)

# Static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


# ============== Pydantic Models ==============

class ConfigUpdate(BaseModel):
    trading_fee: Optional[float] = None
    maker_fee: Optional[float] = None
    taker_fee: Optional[float] = None
    fee_auto_fetch: Optional[bool] = None
    maker_entry_enabled: Optional[bool] = None
    maker_timeout_seconds: Optional[int] = None
    maker_offset_ticks: Optional[int] = None
    revalidate_on_taker_fallback: Optional[bool] = None
    maker_exit_enabled: Optional[bool] = None
    maker_exit_timeout_seconds: Optional[int] = None
    maker_exit_offset_ticks: Optional[int] = None
    paper_trading: Optional[bool] = None
    paper_balance: Optional[float] = None
    # Top-level fields previously missing from this schema — the UI was
    # sending them in save payloads but Pydantic was silently dropping them
    # (Pydantic v2 default: extras ignored).  Adding them here makes UI
    # updates to these fields actually persist.  Backfilled Apr 17.
    pair_blacklist: Optional[str] = None
    no_trade_pairs: Optional[str] = None
    trading_pairs_limit: Optional[int] = None
    new_listing_filter_days: Optional[int] = None
    alpha_subtype_filter_enabled: Optional[bool] = None
    alpha_filter_momentum: Optional[bool] = None   # 🅰️ (DECISION_LOG 464) per-sleeve-group Alpha block
    alpha_filter_frenzy: Optional[bool] = None
    alpha_filter_spike: Optional[bool] = None
    coin_underlying_only: Optional[bool] = None
    mcap_fetch_enabled: Optional[bool] = None      # 💰 Sep-28 (DECISION_LOG 124)
    mcap_refresh_minutes: Optional[float] = None
    entry_zone_stamps_enabled: Optional[bool] = None   # 🧭 Sep-29 zone stamps kill switch
    app_trade_record_enabled: Optional[bool] = None    # 🧾 (DECISION_LOG 329) Binance-app trade recorder kill switch
    mkt_up4h_enabled: Optional[bool] = None         # 🌡 (DECISION_LOG 489) Market-hot (top-100 up over 4 h) stamp kill switch
    backup_enabled: Optional[bool] = None              # 🗄 (DECISION_LOG 436) daily DB backup
    backup_s3_bucket: Optional[str] = None
    exchange_record_enabled: Optional[bool] = None     # 🏦 (DECISION_LOG 436) daily Binance record
    bnb_swap_enabled: Optional[bool] = None
    bnb_check_interval_hours: Optional[int] = None
    bnb_runway_hours: Optional[int] = None
    bnb_min_balance_usd: Optional[float] = None
    bnb_max_reserve_pct_of_equity: Optional[float] = Field(default=None, ge=0, le=50)   # ⛽ Sep-29 reserve ceiling (% of equity; 0 = no cap)
    paper_bnb_initial_usd: Optional[float] = None
    bnb_auto_sell_enabled: Optional[bool] = None
    bnb_sell_runway_hours: Optional[float] = None
    bnb_sell_target_hours: Optional[float] = None
    bnb_min_sell_usd: Optional[float] = None
    investment: Optional[Dict] = None
    thresholds: Optional[Dict] = None
    confidence_levels: Optional[Dict] = None


class ManualCloseRequest(BaseModel):
    order_id: int


class ManualOpenRequest(BaseModel):   # 🖐 Sep-29 MANUAL sleeve
    pair: str
    direction: str
    investment: float
    leverage: float = 20.0
    exit_mode: str = "FIXED"          # FIXED | MOMENTUM | FLOOR | FRENZY | BULLRUN | BULLRUN_SL | NOSTOP (343)
    sl_pct: Optional[float] = None    # price-move %, FIXED mode (sign ignored)
    tp_pct: Optional[float] = None    # price-move %, FIXED / FLOOR / NOSTOP mode, optional
    note: Optional[str] = None
    emergency_stop: bool = True               # 🖐 (343) NOSTOP: the one exchange stop at entry × (1 ∓ pct %); False = a true no stop
    emergency_stop_pct: Optional[float] = None   # price-move %; None = thresholds.manual_emergency_stop_pct (15)
    block_bot: bool = False                   # ⛔ (343) no bot sleeve opens while this row is open


# ============== Auth Routes ==============

@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    """Serve login page"""
    if request.session.get("authenticated"):
        return RedirectResponse(url="/", status_code=302)
    with open("templates/login.html", "r") as f:
        return HTMLResponse(content=f.read())


@app.post("/login")
async def login(request: Request, password: str = Form(...)):
    """Validate password and create session"""
    if _hmac.compare_digest(str(password).encode("utf-8"), str(LOGIN_PASSWORD).encode("utf-8")):  # Sep-7: constant-time compare (bytes — non-ASCII input must not 500)
        request.session["authenticated"] = True
        return RedirectResponse(url="/", status_code=302)
    return RedirectResponse(url="/login?error=1", status_code=302)


@app.get("/logout")
async def logout(request: Request):
    """Clear session and redirect to login"""
    request.session.clear()
    return RedirectResponse(url="/login", status_code=302)


# ============== API Routes ==============

_PAGE_GZ = {"mtime": None, "raw": b"", "gz": b""}   # 🗜 (475) the dashboard, compressed once per file version


def _page_bytes():
    """→ (raw, gz) of templates/index.html, re-read and re-compressed only when the file changes (a deploy). Compressing the
    2.6 MB page on every reload would stall the event loop the trading engine shares for ~50–100 ms (deep review 475)."""
    import gzip
    m = os.path.getmtime("templates/index.html")
    if _PAGE_GZ["mtime"] != m:
        with open("templates/index.html", "rb") as f:
            raw = f.read()
        _PAGE_GZ.update(mtime=m, raw=raw, gz=gzip.compress(raw, compresslevel=6))
    return _PAGE_GZ["raw"], _PAGE_GZ["gz"]


@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    """Serve main page (gzip from the cache when the browser accepts it; the middleware passes an encoded body through untouched)"""
    raw, gz = _page_bytes()
    if "gzip" in request.headers.get("accept-encoding", "").lower():
        return HTMLResponse(content=gz, headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
    return HTMLResponse(content=raw)


# ----- Live Terminal (UI-only observability) -----

@app.get("/api/terminal/stream")
async def terminal_event_stream(request: Request):
    """Server-Sent Events stream for the Live Terminal view.

    Replays the current ring buffer on connect, then streams new log
    events as they arrive. See live_terminal/stream.py for details.
    Purely additive — does not touch trading logic.
    """
    return StreamingResponse(
        _terminal_event_stream(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",  # disable nginx/proxy buffering
            "Connection": "keep-alive",
        },
    )


@app.get("/api/terminal/history")
async def terminal_history(hours: float = 24.0, db: AsyncSession = Depends(get_db)):
    """🧾 (DECISION_LOG 707) the decision tape's PRE-FILL: the last `hours` (1–72) of decisions from the bot's own decision tables
    (EXH / DIST signals, Flatbase episodes, guard refusals, bot fills and closes) as Live Terminal events — so the tape never opens empty
    after a restart. Read-only; current paper / live mode. See live_terminal/history.py."""
    from live_terminal.history import history_events
    try:
        return await history_events(db, bool(trading_engine.is_paper_mode), hours)
    except Exception as e:
        logger.warning(f"[TERMINAL_HISTORY] read failed (display only): {str(e)[:120]}")
        return []


_ENCORE_PX_CACHE: dict = {}   # pair → (monotonic s, last price) — WATCHING NOW's ENCORE price, display only


async def _terminal_px(pair):
    """💲 (DECISION_LOG 800 → 805) WATCHING NOW's last price of a coin ('ABCUSDT'): one public ticker read, cached 20 s across browsers in
    _ENCORE_PX_CACHE (a failed read is cached too — no retries / log spam during a ban), capped at 2.5 s. → float or None. Display only."""
    import time as _t
    now = _t.monotonic()
    c = _ENCORE_PX_CACHE.get(pair)
    if c and now - c[0] < 20:
        return c[1]
    try:
        p = float(await asyncio.wait_for(binance_service.get_current_price(f"{pair[:-4]}/USDT:USDT"), 2.5)) or None
    except Exception:
        p = None
    if len(_ENCORE_PX_CACHE) > 200:   # (805 review) bounded: drop entries older than 60 s (a symbol nobody shows any more)
        for k in [k for k, v in _ENCORE_PX_CACHE.items() if now - v[0] > 60]:
            _ENCORE_PX_CACHE.pop(k, None)
    _ENCORE_PX_CACHE[pair] = (now, p)
    return p


_TERMINAL_PX_RE = re.compile(r"^[A-Z0-9]{1,20}USDT$")
TERMINAL_PX_MAX = 12


@app.get("/api/terminal/prices")
async def terminal_prices(pairs: str = ""):
    """💲 (DECISION_LOG 805, operator 12-22: "In flatbase can we add the now price, same we did in encore?") last prices for the Flatbase
    signal chips: ?pairs=ABCUSDT,XYZUSDT (≤ TERMINAL_PX_MAX valid USDT symbols; others ignored) → {pair: price}; an unreadable coin is left
    out. Same cached reader as the ENCORE chips. Read-only, display only; never raises."""
    try:
        want = []
        for p in (pairs or "").upper().split(","):
            p = p.strip()
            if _TERMINAL_PX_RE.match(p) and p not in want:
                want.append(p)
        want = want[:TERMINAL_PX_MAX]
        got = await asyncio.gather(*[_terminal_px(p) for p in want]) if want else []
        return {p: v for p, v in zip(want, got) if v}
    except Exception as e:
        logger.warning(f"[TERMINAL_PRICES] read failed (display only): {str(e)[:120]}")
        return {}


@app.get("/api/terminal/encore")
async def terminal_encore(db: AsyncSession = Depends(get_db)):
    """🔁💰 (DECISION_LOG 708) WATCHING NOW's ENCORE chips: ENCORE_LONG setups that can buy now (WAIT_UP: HT's +6 proven, waiting for a 5m
    close ≥ +10 % over HT's entry) with their level and deadline. Read-only, current mode; the Live Terminal reads it every 30 s while open."""
    import time as _t
    from live_terminal.watching import encore_armed
    try:
        rows = await encore_armed(db, bool(trading_engine.is_paper_mode), config.trading_config.thresholds, int(_t.time() * 1000))
        # 💲 (operator 12-20: "add current price if possible") the coin's last price beside its level — one public ticker read per armed coin
        # (≤ MAX_ROWS), cached 20 s across browsers, 2.5 s cap; a failed / banned read just leaves the price out. Display only.
        prices = await asyncio.gather(*[_terminal_px(r["pair"]) for r in rows]) if rows else []
        for r, p in zip(rows, prices):
            if p and r.get("level"):
                r["price"] = p
                r["price_vs_level_pct"] = (p / float(r["level"]) - 1) * 100
        return rows
    except Exception as e:
        logger.warning(f"[TERMINAL_ENCORE] read failed (display only): {str(e)[:120]}")
        return []


# ----- Bot Status -----

@app.get("/api/status")
async def get_status(db: AsyncSession = Depends(get_db)):
    """Get bot status"""
    await trading_engine.initialize(db)
    # May 22: refresh BNB burn rate every status poll (cheap SQL aggregate).
    # Previously the metric only recomputed every bnb_check_interval_hours (6h),
    # leaving Runway/Burn empty for hours after a reset until the swap loop fired.
    # See CLAUDE.md May 11 — burn-rate recompute was already decoupled from swap
    # gate; this just makes it UI-poll-driven so the runway stays current.
    try:
        await trading_engine._recompute_bnb_burn_rate(db)
    except Exception as e:
        logger.debug(f"[STATUS] burn rate recompute skipped: {e}")
    _status = trading_engine.get_status()
    # Jun 2: live gross-notional gauge (observability). gross_open = Σ notional of
    # OPEN orders; gross_budget = balance × max_gross_leverage (same balance basis
    # the engine's ② gross cap uses: available + open margin). pct guards div0.
    try:
        _gl = float(getattr(config.trading_config.investment, 'max_gross_leverage', 0.0) or 0.0)
        _avail = (await _paper_book(db))[0] if trading_engine.is_paper_mode else await trading_engine.get_available_balance(db)   # ⚡ Oct-5 shared copy
        _open_margin_r = await db.execute(
            select(func.coalesce(func.sum(Order.investment), 0.0)).where(
                and_(Order.status == "OPEN", Order.is_paper == trading_engine.is_paper_mode)
            )
        )
        _open_notional_r = await db.execute(
            select(func.coalesce(func.sum(Order.notional_value), 0.0)).where(
                and_(Order.status == "OPEN", Order.is_paper == trading_engine.is_paper_mode)
            )
        )
        _bal_basis = float(_avail or 0.0) + float(_open_margin_r.scalar() or 0.0)
        _gross_open = float(_open_notional_r.scalar() or 0.0)
        _gross_budget = _bal_basis * _gl if _gl > 0 else 0.0
        _status["gross_open"] = _gross_open
        _status["gross_budget"] = _gross_budget
        _status["gross_pct"] = (_gross_open / _gross_budget * 100.0) if _gross_budget > 0 else 0.0
        _status["gross_enabled"] = _gl > 0
        # Aug-22 (operator): Binance-style MARGIN RATIO = maintenance margin ÷ margin balance (cross
        # wallet liquidates at 100%). Live: straight from the account payload. Paper: estimate with a
        # flat 0.5% maintenance rate (Binance tier-1 MMR for alts; BTC is 0.4%) on open notional, over
        # USDT wallet + open unrealized (BNB excluded — not collateral without Multi-Assets mode).
        # liq_move_pct = uniform adverse price move across the book that would reach 100%.
        try:
            _mr_src = 'paper_est'; _maint = 0.0; _mbal = 0.0
            if trading_engine.is_paper_mode:
                _pc = await _portfolio_components(db, fresh=False)
                _maint = _gross_open * 0.005
                _mbal = float(_pc['free']) + float(_pc['margin']) + float(_pc['unrealized'])
            else:
                # Review (Aug-22): reuse the account payload the gross block's get_available_balance already
                # fetched this poll when the service caches it; otherwise one extra fetch per 10s poll.
                _lb = getattr(binance_service, '_last_balance_payload', None) or await binance_service.get_balance()
                if _lb.get('ok') and float(_lb.get('margin_balance') or 0) > 0:
                    _maint = float(_lb.get('maint_margin') or 0); _mbal = float(_lb.get('margin_balance') or 0); _mr_src = 'binance'
                else:
                    _mr_src = 'unavailable'
            _status["margin_ratio_pct"] = None if _mr_src == 'unavailable' else ((_maint / _mbal * 100.0) if _mbal > 0 else 0.0)
            _status["margin_maint"] = _maint
            _status["margin_balance"] = _mbal
            _status["margin_ratio_source"] = _mr_src
            _status["margin_liq_move_pct"] = ((_mbal - _maint) / _gross_open * 100.0) if _gross_open > 0 else None
        except Exception as _mre:
            logger.debug(f"[STATUS] margin ratio skipped: {_mre}")
        try:   # 🪜 Oct-1: 0 = bracket table not loaded (no API keys / fetch failed) → no bracket cap is being applied
            _status["leverage_brackets_pairs"] = len(await binance_service.get_leverage_brackets())
        except Exception:
            _status["leverage_brackets_pairs"] = 0
    except Exception as e:
        logger.debug(f"[STATUS] gross gauge skipped: {e}")
        _status["gross_enabled"] = False
    # 🌊 Aug 21 gate 57: Bull-Run Monitor state for the header chip (in-memory engine global).
    try:
        from services.trading_engine import _bullrun_monitor as _brm
        try:  # review polish: even a tripwire exception must not blank the chip payload
            if _brm.get("state") == "GREEN" and not _brm.get("green"):  # Aug-24 tripwire (chip incident)
                logger.critical(f"[BULLRUN_PAYLOAD] INCONSISTENT: state=GREEN but green flag False — {dict(_brm)}")
        except Exception:
            pass
        _status["bullrun"] = {
            "state": _brm.get("state"), "green_since": _brm.get("green_since"),
            "rearm": _brm.get("rearm"), "rearm_since": _brm.get("rearm_since"), "rearm_alt_med": _brm.get("rearm_alt_med"), "rearm_alt_above": _brm.get("rearm_alt_above"),
            "r72": _brm.get("r72"), "above": _brm.get("above"), "eff": _brm.get("eff"),
            "r6": _brm.get("r6"), "latch": _brm.get("latch"), "off24h": _brm.get("off24h"),
            "enabled": bool(getattr(config.trading_config.thresholds, 'bullrun_sleeve_enabled', False)),
        }
    except Exception as e:
        logger.debug(f"[STATUS] bullrun chip skipped: {e}")
    # 🐻 Sep 15 gate 60: Bear-Run Monitor state for the header chip
    try:
        from services.trading_engine import _bearrun_monitor as _bem
        _th_b = config.trading_config.thresholds
        _status["bearrun"] = {
            "state": _bem.get("state"), "on_since": _bem.get("on_since"),
            "r24": _bem.get("r24"), "below24": _bem.get("below24"), "eff24": _bem.get("eff24"),
            "r6": _bem.get("r6"), "latch": _bem.get("latch"), "off24lo": _bem.get("off24lo"),
            "enabled": bool(getattr(_th_b, 'bearrun_sleeve_enabled', False)),
            "lev_mult": float(getattr(_th_b, 'bearrun_lev_mult', 0.05) or 0.05),
            "off24lo_max": float(getattr(_th_b, 'bearrun_btc_off24lo_max', 2.0) or 0),
        }
    except Exception as e:
        logger.debug(f"[STATUS] bearrun chip skipped: {e}")
    # ⚡ Sep-30 SURGE sleeves chip (both sides)
    _status["surge"] = _surge_monitor_payload()
    # ⛔ (DECISION_LOG 343 review #4) the bot-block flag could not be read on the last open attempt (fail-closed: bot opens refused) — the
    # dashboard says so; cleared by the next successful read
    try:
        _mbf = trading_engine.__dict__.get('_manual_block_read_failed_at')
        _status["manual_block_unreadable"] = (_mbf.isoformat() if _mbf is not None else None)
    except Exception:
        _status["manual_block_unreadable"] = None
    return _status


@app.post("/api/start")
async def start_bot(db: AsyncSession = Depends(get_db)):
    """Start the trading bot (409 while a paper / live mode switch is running)"""
    from services.trading_engine import ModeSwitchRefused
    try:
        result = await trading_engine.start(db)
    except ModeSwitchRefused as e:
        raise HTTPException(status_code=e.status, detail=str(e))
    ban = get_ban_status()
    if ban["banned"]:
        result["ban_warning"] = f"Binance IP ban active, {ban['remaining_seconds']}s remaining. Bot will wait before scanning."
    return result


@app.post("/api/stamp-gaps/accept")
async def accept_stamp_gap(order_id: int):
    """🚨✅ (DECISION_LOG 446) the operator marks a fill on the stamp-gap banner as a KNOWN gap, accepted: its CURRENTLY missing columns are
    stored for that exact fill (id + opened_at) and the banner hides it from the next sweep; the server log keeps listing it. Only a fill the
    banner shows right now can be accepted. Alert-only surface — trading unaffected."""
    from models import StampGapAck
    g = next((x for x in (trading_engine.__dict__.get('_stamp_gaps') or []) if x.get("id") == order_id), None)
    if g is None:
        raise HTTPException(status_code=404, detail=f"#{order_id} is not on the missing-data banner")
    from sqlalchemy.exc import IntegrityError
    opened = datetime.fromisoformat(str(g["opened_at"])[:19])
    for attempt in (1, 2):   # (review) two accepts racing on the same fill: the loser re-reads the winner's row and merges into it
        try:
            async with AsyncSessionLocal() as db:
                old = (await db.execute(select(StampGapAck).where(and_(StampGapAck.order_id == order_id,
                                                                        StampGapAck.opened_at == opened)))).scalar_one_or_none()
                cols = sorted(set(json.loads(old.columns_json) if old else []) | set(g.get("missing") or []))
                if old:
                    old.columns_json, old.accepted_at = json.dumps(cols), datetime.utcnow()
                else:
                    db.add(StampGapAck(order_id=order_id, opened_at=opened, columns_json=json.dumps(cols), accepted_at=datetime.utcnow()))
                await locked_commit(db)
            break
        except IntegrityError:
            if attempt == 2:
                raise
    logger.info(f"[STAMP_GAP] {g.get('pair')} #{order_id}: operator accepted the known gap ({', '.join(cols)}) — hidden from the banner")
    trading_engine.__dict__['_stamp_gaps'] = [x for x in (trading_engine.__dict__.get('_stamp_gaps') or []) if x.get("id") != order_id]
    return {"ok": True, "order_id": order_id, "accepted": cols}


@app.post("/api/pause")
async def pause_bot(db: AsyncSession = Depends(get_db)):
    """Pause the trading bot"""
    result = await trading_engine.pause(db)
    return result


@app.post("/api/paper-mode")
async def set_paper_mode(enabled: bool, db: AsyncSession = Depends(get_db), ack_untracked: str = ""):
    """Toggle paper trading mode — 🛡 (DECISION_LOG 292 ④) refused with a 4xx + the reason when unsafe: PAPER → LIVE while the bot runs,
    while a paper position is OPEN, or when the read-only live pre-flight fails (412); LIVE → PAPER while a live position is OPEN (409).
    🧾 (DECISION_LOG 361) LIVE → PAPER with untracked Binance (app) positions → 409 with detail {"reason", "untracked": [...]} so the dashboard
    can ask the operator; ack_untracked = the comma-separated pairs they confirmed (they stay open on Binance, unwatched in paper)."""
    from services.trading_engine import ModeSwitchRefused
    await trading_engine.initialize(db)
    _ack = [x for x in str(ack_untracked or "").split(",") if x.strip()]
    try:
        result = await (trading_engine.set_paper_mode(enabled, db, ack_untracked=_ack) if _ack else trading_engine.set_paper_mode(enabled, db))
    except ModeSwitchRefused as e:
        logger.warning(f"[MODE_SWITCH_REFUSED] → {'PAPER' if enabled else 'LIVE'}: {e}")
        _ut = next((c.get("untracked") for c in (getattr(e, "checks", None) or []) if isinstance(c, dict) and c.get("untracked")), None)
        if _ut:
            raise HTTPException(status_code=e.status, detail={"reason": str(e), "untracked": list(_ut)})
        raise HTTPException(status_code=e.status, detail=str(e))
    return result


def _adopt_vol_mcap(pair):
    """🔄 (251) the turnover stamp for an ADOPTED live position: the scan's cached 24 h volume ÷ the cached market cap (None when either is
    unknown). Memory only — never the network, never raises."""
    try:
        from services import mcap_service as _mcs
        from services.frenzy import vol_mcap_ratio as _vmr
        _meta = (getattr(trading_engine, '_scan_pair_meta', None) or {}).get(pair)
        return _vmr(_meta[0] if _meta else None, _mcs.get(pair)[0])
    except Exception:
        return None


async def _willy_drain_hold_writes():
    """🔒 (251) let in-flight WILLY hold-event writes finish (≤ 10 s), cancel the rest — called BEFORE the reset takes any write lock."""
    try:
        _wht = [t for t in list(getattr(trading_engine, '_wh_tasks', None) or ()) if not t.done()]
        if _wht:
            await asyncio.wait(_wht, timeout=10.0)
            for t in _wht:
                if not t.done():
                    t.cancel()
    except Exception:
        pass


async def _flatbase_reset_state(db, is_paper):
    """🩳 (DECISION_LOG 348) FLATBASE_SHORT is SHORT-only (ALL / SHORT resets only). Like WILLY's seen-episode map, a reset must never let
    an episode decided before it be traded again: rows of episodes whose S4 window may still be open (spike ≤ max hours + 6 h ago) are KEPT
    — decided ones stay decided (OPENED / SHADOW / MISSED …, their order may be gone), TRACKING ones keep tracking; only older rows are
    deleted (the batch archive's decisions export already carries them). The engine's in-memory map is kept for the same reason."""
    from services.flatbase import flatbase_params, CONFIRM_H_MAX
    _p = flatbase_params(config.trading_config.thresholds)
    _keep = datetime.utcnow() - timedelta(hours=_p['max_h'] + CONFIRM_H_MAX + 6)   # ✅ (428) + the longest FB_CONFIRM wait (a 0 never drops a running one)
    await db.execute(delete(FlatbaseEpisode).where(and_(FlatbaseEpisode.is_paper == is_paper, FlatbaseEpisode.spike_at < _keep)))


async def _exhaustion_reset_state(db, is_paper):
    """🪫 (DECISION_LOG 578) EXHAUSTION_SHORT is SHORT-only (ALL / SHORT resets only). Tracking rows whose 72 h window may still be open are
    KEPT (an episode keeps its window across the reset); older tracking rows and the journal rows older than that go (the batch archive's
    decisions export already carries them)."""
    from services.exhaustion import exhaustion_params
    _keep = datetime.utcnow() - timedelta(hours=exhaustion_params(config.trading_config.thresholds)['max_h'] + 6)
    await db.execute(delete(ExhaustionEpisode).where(and_(ExhaustionEpisode.is_paper == is_paper, ExhaustionEpisode.spike_at < _keep)))
    await db.execute(delete(ExhaustionSignal).where(and_(ExhaustionSignal.is_paper == is_paper, ExhaustionSignal.signal_at < _keep)))
    await db.execute(delete(DistributionSignal).where(and_(DistributionSignal.is_paper == is_paper, DistributionSignal.signal_at < _keep)))   # 📉 (586) its journal (SHORT-only too)
    from models import NospotSignal   # 🚫🔭 (DECISION_LOG 727) NOSPOT_SHORT's journal (SHORT-only, rides EXH's signal)
    await db.execute(delete(NospotSignal).where(and_(NospotSignal.is_paper == is_paper, NospotSignal.signal_at < _keep)))


async def _encore_reset_state(db, is_paper):
    """🔁💰 (DECISION_LOG 677) ENCORE is LONG-only (ALL / LONG resets). Setups younger than the 49 h look-back are KEPT (a decided one stays decided, a waiting one
    keeps waiting); older rows go (the batch archive's decisions export already carries them)."""
    from models import EncoreSetup
    await db.execute(delete(EncoreSetup).where(and_(EncoreSetup.is_paper == is_paper, EncoreSetup.setup_at < datetime.utcnow() - timedelta(hours=55))))
    for _k in ('_encore_mem', '_encore_cur'):   # order ids restart — never an old position's memory on a new row (setup rows < 55 h and their pending writes stay)
        trading_engine.__dict__.pop(_k, None)


async def _willy_reset_state(db, is_paper):
    """🔒 Oct-8 (DECISION_LOG 251): the WILLY hold's refusal rows of this mode go with the orders they refer to; the engine's pending red-candle
    entries, B one-shots, in-memory hold events, event tally and LITE hold deferrals are cleared. The SEEN-episode map is KEPT on purpose: a
    reset must not let entry A fire on episodes already flagged before it (they are not new flags)."""
    await db.execute(delete(WillyHoldBlock).where(WillyHoldBlock.is_paper == is_paper))
    for _wk in ('_fz_willy_pending', '_fz_willy_b_used', '_wh_events', '_willy_event_counts', '_fz_lite_hold_first', '_fz_lite_retry'):   # 🔁 (316) + pending LITE retries
        try:
            (getattr(trading_engine, _wk, None) or {}).clear()
        except Exception:
            pass


@app.post("/api/reset")
async def reset_trading(direction: str = "ALL", db: AsyncSession = Depends(get_db)):
    """Reset trading data. direction=ALL|LONG|SHORT"""
    import config

    is_paper = trading_engine.is_paper_mode
    mode_label = "Paper" if is_paper else "Live"
    direction = direction.upper()

    if direction in ("ALL", "LONG"):   # 🔒 (251, round-3 deep review I2) FIRST — before pause() and any DML: the background WILLY hold-event
        await _willy_drain_hold_writes()   # writes finish (≤ 10 s) while no write lock is held by this handler

    # Sep-7 full-review: refuse ANY reset while OPEN orders exist in this mode — a live reset
    # previously deleted the DB rows while the REAL Binance positions kept running invisibly
    # (no stop management, no monitoring). Close everything first, then reset.
    _open_ct = (await db.execute(select(func.count(Order.id)).where(
        and_(Order.is_paper == is_paper, Order.status == "OPEN")))).scalar() or 0
    if _open_ct > 0:
        raise HTTPException(409, f"{_open_ct} OPEN {mode_label.lower()} position(s) — close them before resetting (a reset would orphan real exchange positions)")

    if direction == "ALL":
        # Full reset — original behavior
        if trading_engine.is_running:
            await trading_engine.pause(db)

        await db.execute(
            delete(Order).where(Order.is_paper == is_paper)
        )
        await db.execute(
            delete(Transaction).where(Transaction.is_paper == is_paper)
        )
        await db.execute(
            delete(BnbSwapLog).where(BnbSwapLog.is_paper == is_paper)
        )
        # Phantom Flip Tracker — clear its persisted rows so a fresh batch starts with
        # matching tracking (else the 🔄 tracker shows stale cross-reset fades). Also wipe
        # the in-memory open-fade + cooldown state so no virtual position survives the reset.
        await db.execute(
            delete(PhantomFlip).where(PhantomFlip.is_paper == is_paper)
        )
        # Sep-7 full-review: NavSnapshot deletion REMOVED. NAV/share is the deposit- AND
        # reset-proof performance record — a reset changes neither equity nor shares, so the
        # history must survive (the old unscoped delete let a PAPER reset erase the LIVE
        # fund's record, and even a live reset needlessly destroyed investor history).
        # Known quirk (review): in PAPER mode with shares outstanding, a paper reset re-seeds
        # paper_balance so the surviving history shows a NAV cliff — honest, and live-unaffected.
        await _willy_reset_state(db, is_paper)   # 🔒 (251) WILLY hold rows + pending / one-shot state (the in-flight writes were drained above)
        await _flatbase_reset_state(db, is_paper)   # 🩳 (348) the FLATBASE episode ledger
        await _exhaustion_reset_state(db, is_paper)   # 🪫 (578) the EXHAUSTION tracking ledger + journal
        await _encore_reset_state(db, is_paper)   # 🔁💰 (677)
        import services.trading_engine as _te
        _te.reset_phantom_flip_state()

        if is_paper:
            trading_engine.paper_balance = config.trading_config.paper_balance
            trading_engine.paper_bnb_balance_usd = config.trading_config.paper_bnb_initial_usd
            try:   # 🧾 (486 review) paid fund expenses stay paid across a reset: the paper balance = config − Σ paper expenses
                _pexp = float((await db.execute(select(func.coalesce(func.sum(FundExpense.amount), 0)).where(
                    FundExpense.is_paper == True))).scalar() or 0)
                if _pexp > 0:
                    trading_engine.paper_balance = config.trading_config.paper_balance - _pexp
                    logger.info(f"[RESET] paper balance {config.trading_config.paper_balance:,.2f} − fund expenses paid {_pexp:,.2f}")
            except Exception as _e:
                logger.warning(f"[RESET] fund-expense read failed ({str(_e)[:80]}) — the next balance sync applies it")
        else:
            # 🏦 Oct-1: a LIVE full reset starts a new era — drop the fixed baseline; the next balance read snapshots a fresh one
            _bs = (await db.execute(select(BotState).limit(1))).scalar_one_or_none()
            if _bs is not None:
                _bs.live_initial_total_usd = None; _bs.live_baseline_at = None
                _bs.live_net_flows_usd = None; _bs.live_flows_cursor_ms = None
            _LIVE_FLOW_MEMO.clear()

        trading_engine.total_runtime_seconds = 0
        trading_engine.started_at = None
        trading_engine.is_running = False
        trading_engine._bnb_emergency_threshold = 0.0
        trading_engine._bnb_projected_need = 0.0
        trading_engine._bnb_burn_rate = 0.0
        trading_engine._bnb_burn_rate_bot = 0.0
        trading_engine._last_bnb_check = None
        trading_engine._bnb_usd_last = None  # Sep-11 (review M-1): reset clears the live BNB cache like every other BNB field
        trading_engine.rtp_clear_all()   # 🎯 (296) a reset (order ids restart) never inherits resting-TP realtime state
        _clear_open_funding()   # 💸 (607 review) …nor the FLATBASE funding-stop view

        # Reset Filter Block counters (in-memory + persisted)
        trading_engine._filter_block_counts = {}

        set_ban_until(0)
        await trading_engine.save_state(db)

        result_state = await db.execute(select(BotState).limit(1))
        state_row = result_state.scalar_one_or_none()
        if state_row:
            state_row.ban_until = 0
            state_row.filter_block_counts_json = None

        await locked_commit(db)
        _paper_book_invalidate()

        balance = trading_engine.paper_balance if is_paper else 0
        logger.info(f"[RESET] {mode_label} ALL trading reset. {'Balance: $' + str(balance) + ', ' if is_paper else ''}Timer: 00:00:00")

        return {
            "success": True,
            "message": f"{mode_label} trading reset successfully (ALL)",
            "paper_balance": trading_engine.paper_balance if is_paper else None,
            "mode": "paper" if is_paper else "live",
            "runtime": "00:00:00",
            "direction": "ALL"
        }

    elif direction in ("LONG", "SHORT"):
        # Partial reset — only delete orders/transactions for the specified direction
        # Get order IDs to delete matching transactions
        order_ids_result = await db.execute(
            select(Order.id).where(
                and_(Order.is_paper == is_paper, Order.direction == direction)
            )
        )
        order_ids = [row[0] for row in order_ids_result.fetchall()]

        if order_ids:
            await db.execute(
                delete(Transaction).where(Transaction.order_id.in_(order_ids))
            )
            await db.execute(
                delete(Order).where(Order.id.in_(order_ids))
            )
        if direction == "LONG":   # 🔒 (251) FRENZY_WILLY is LONG-only: its hold rows + pending / one-shot state go with a LONG reset
            await _willy_reset_state(db, is_paper)
            await _encore_reset_state(db, is_paper)   # 🔁💰 (677) LONG-only
        if direction == "SHORT":   # 🩳 (348) FLATBASE_SHORT is SHORT-only: its ledger goes with a SHORT reset
            await _flatbase_reset_state(db, is_paper)
            await _exhaustion_reset_state(db, is_paper)   # 🪫 (578) SHORT-only too
        trading_engine.rtp_clear_all()   # 🎯 (296) deleted rows never leave resting-TP realtime state behind
        _clear_open_funding()   # 💸 (607 review) …nor the FLATBASE funding-stop view

        await locked_commit(db)

        # Recalculate paper balance from remaining trades
        if is_paper:
            await trading_engine._recalculate_paper_balance(db)
            await trading_engine.save_state(db)
            _paper_book_invalidate()

        logger.info(f"[RESET] {mode_label} {direction} trades reset. Deleted {len(order_ids)} orders.")

        return {
            "success": True,
            "message": f"{mode_label} {direction} trades reset ({len(order_ids)} orders deleted)",
            "paper_balance": trading_engine.paper_balance if is_paper else None,
            "mode": "paper" if is_paper else "live",
            "direction": direction,
            "deleted_count": len(order_ids)
        }

    else:
        return {"success": False, "message": f"Invalid direction: {direction}. Use ALL, LONG, or SHORT."}


# ----- Balance -----

def _fee_reserve_burn_leg() -> float:
    """⛽ The fee reserve's burn leg (hours × live bot BNB burn/hr − BNB already held) — mirror of calculate_position_size.
    0 when the leg is off or the burn data is not mature yet. Shared by _reserve_split and the ⚖️ Sleeve Sizing preview."""
    _inv = config.trading_config.investment
    _fee_hrs = max(0.0, float(getattr(_inv, 'fee_reserve_hours', 0.0) or 0.0))
    _burn = float(getattr(trading_engine, '_bnb_burn_rate_bot', 0.0) or 0.0)   # ⛽ Sep-29c: engine mirror (bot fees only)
    # Aug-26: burn leg gated on data maturity — mirror of calculate_position_size (B5 reset artifact)
    if _fee_hrs > 0 and _burn > 0 and getattr(trading_engine, '_bnb_data_mature', False):
        # Sep-11: runway-aware — mirror of calculate_position_size (reserve only what BNB doesn't cover)
        _need = _fee_hrs * _burn
        _have = trading_engine._bnb_held_usd()
        return _need if _have is None else max(0.0, _need - _have)
    return 0.0


def _reserve_split(free_balance: float, deployed_margin: float = 0.0):
    """Reserve / tradeable split for the balance card (Jul 2, 2026) — MUST mirror the engine's
    safe-reserve formula (trading_engine.calculate_position_size) so the display never drifts from
    what sizing actually does. Schedule mode keys tiers on TOTAL EQUITY (free+margin, like the
    engine); the displayed reserve is capped at free balance (it's the withdrawable pool)."""
    _inv = config.trading_config.investment
    _sched_tgt_active = None  # mirror of the engine's schedule-aware fee pct-leg base (Aug-28)
    if _inv.reserve_mode == "schedule":
        from services.trading_engine import _reserve_schedule_target as _sched_lookup
        _equity = free_balance + max(0.0, deployed_margin or 0.0)
        _tgt = _sched_lookup(getattr(_inv, 'reserve_schedule', ''), _equity)
        reserve = min(free_balance, max(0.0, _equity - _tgt)) if (_tgt is not None and _tgt > 0) else 0.0
        _sched_tgt_active = _tgt if (_tgt is not None and _tgt > 0) else None
    elif _inv.reserve_mode == "working_capital":
        _wct = float(getattr(_inv, 'working_capital_target', 0.0) or 0.0)
        reserve = max(0.0, free_balance - _wct) if _wct > 0 else 0.0
    elif _inv.reserve_mode == "percentage":
        reserve = free_balance * (_inv.reserve_percentage / 100)
    else:
        reserve = _inv.reserve_fixed
    # Aug 21: fee-reserve FLOOR mirrors calculate_position_size (display must never overstate tradeable)
    _fee_res = max(0.0, float(getattr(_inv, 'fee_reserve_usd', 0.0) or 0.0))
    # Aug-25: three-leg mirror of calculate_position_size — max(min, pct x equity, hours x burn)
    _fee_pct = max(0.0, float(getattr(_inv, 'fee_reserve_pct', 0.0) or 0.0))
    _fee_eq = free_balance + max(0.0, deployed_margin or 0.0)
    if _sched_tgt_active is not None:  # Aug-28: pct leg keys on the tier's tradeable target (engine mirror)
        _fee_eq = min(_fee_eq, _sched_tgt_active)
    if _fee_pct > 0 and _fee_eq:
        _fee_res = max(_fee_res, _fee_eq * _fee_pct / 100.0)
    _fee_res = max(_fee_res, _fee_reserve_burn_leg())
    reserve = max(reserve, _fee_res) if _sched_tgt_active is not None else reserve + _fee_res   # (424) engine mirror: the larger of the two with an active tier
    reserve = min(reserve, max(0.0, free_balance))
    return round(reserve, 2), round(max(0.0, free_balance - reserve), 2), _inv.reserve_mode


@app.get("/api/balance")
async def get_balance(db: AsyncSession = Depends(get_db)):
    """Get account balance"""
    await trading_engine.initialize(db)

    if trading_engine.is_paper_mode:
        balance, bnb_usd, used_margin = await _paper_book(db)   # ⚡ Oct-5: shared ≤ 4 s snapshot (dashboard read)
        result = await db.execute(
            select(Order).where(
                and_(Order.status == "OPEN", Order.is_paper == True)
            )
        )
        open_orders = result.scalars().all()

        # Starting balance (seed) = current total portfolio − realized P&L. Paper accounting
        # guarantees total_portfolio (free + margin + BNB) = seed + closed_pnl, so subtracting the
        # realized P&L recovers the TRUE seed — self-consistent and immune to config edits or a
        # stale reset baseline (the old runtime_initial_total_usd wasn't re-anchored on reset). By
        # construction the equity curve (seed + cumulative_pnl) ends exactly on total_portfolio.
        _closed_pnl = (await db.execute(
            select(func.coalesce(func.sum(Order.pnl), 0)).where(
                and_(Order.status == "CLOSED", Order.is_paper == True)))).scalar() or 0
        # Jul 2 review I1: card total = TRUE equity (incl. open unrealized), matching the
        # Portfolio panel's NAV base. The SEED stays derived from realized components only —
        # the equity curve accumulates CLOSED P&L, so its anchor must not wobble intraday.
        _realized_total = balance + used_margin + bnb_usd
        total_portfolio = _realized_total + _open_unrealized_pnl(open_orders)
        starting_balance = _realized_total - _closed_pnl

        _reserve, _tradeable, _rmode = _reserve_split(balance, used_margin)

        # Jul 31 (operator): batch trade tally for the Total Portfolio card —
        # closed + open (paper reset wipes orders, so this = the current batch).
        _total_trades = (await db.execute(
            select(func.count(Order.id)).where(Order.is_paper == True))).scalar() or 0

        return {
            "usdt_balance": balance,
            "bnb_balance": round(bnb_usd, 2),
            "bnb_balance_is_usd": True,
            "usdt_in_orders": used_margin,
            "open_orders_count": len([o for o in open_orders if (getattr(o, 'entry_strategy', None) or '') not in (('MANUAL',) if _fb_shares_slots() else ('MANUAL', 'FLATBASE_SHORT'))]),   # bot SLOT lane (🖐 Sep-29 · 🧺 515: FLATBASE holds a slot unless the 348 lane is on)
            "flatbase_shares_slots": _fb_shares_slots(),   # 🧺 (515) the dashboard folds FLATBASE into "Bot slots"
            "flatbase_open_count": len([o for o in open_orders if (getattr(o, 'entry_strategy', None) or '') == 'FLATBASE_SHORT']),   # 🩳 (348) · 🧺 (515) inside open_orders_count when shared; own lane line only when not
            "manual_open_count": len([o for o in open_orders if (getattr(o, 'entry_strategy', None) or '') == 'MANUAL']),
            "flatbase_max_open": int(getattr(config.trading_config.thresholds, 'flatbase_max_open', 0) or 0),   # 🩳 (362) the FLATBASE lane cap shown next to the slots
            "max_open_positions_redeploy": (int(getattr(config.trading_config.investment, 'max_open_positions_hard', 0) or 0)
                                            if getattr(config.trading_config.investment, 'redeploy_leftover_enabled', False) else None),   # 🩳 (362 review) the redeploy band's hard cap
            "open_by_sleeve": _open_by_sleeve(open_orders),
            "manual_max_open_positions": getattr(config.trading_config.investment, 'manual_max_open_positions', 8),
            "total_trades_count": _total_trades,
            "max_open_positions": config.trading_config.investment.max_open_positions,
            "total_portfolio": round(total_portfolio, 2),
            "starting_balance": round(starting_balance, 2),
            # Oct-1: total_portfolio − the TRUE seed (starting_balance above nets the open entry fees) → the card colour
            "pnl_vs_start": round(float(_closed_pnl) + _open_unrealized_pnl(open_orders) - sum(float(getattr(o, "entry_fee", 0) or 0.0) for o in open_orders), 2),
            "initial_balance": round(_realized_total - float(_closed_pnl) + sum(float(getattr(o, "entry_fee", 0) or 0.0) for o in open_orders), 2),   # the seed: USDT + BNB fee reserve
            "reserve": _reserve,
            "tradeable": _tradeable,
            "reserve_mode": _rmode,
            "sizing_equity": round(balance + used_margin, 2),               # ⚖️ engine sizing base (USDT free + open margin = open_position's total_portfolio)
            "fee_reserve_burn_usd": round(_fee_reserve_burn_leg(), 2),       # ⚖️ the burn leg the Sleeve Sizing preview cannot compute client-side
            "capital_use": await _capital_use_now(db, balance + used_margin, _tradeable, True),   # 💧 (DECISION_LOG 507) idle capital (caps)
            "is_paper": True
        }
    else:
        balance = await binance_service.get_balance_shared()   # 🌡 (814) fresh, but one read for the cards that ask at the same instant
        bnb_price = await binance_service.get_bnb_price()
        bnb_usd = balance['bnb_total'] * bnb_price if bnb_price > 0 else 0
        if bnb_price > 0 and balance.get('ok', True):
            trading_engine._bnb_usd_last = bnb_usd  # Sep-11: every dashboard poll refreshes the reserve leg's BNB cache
        usdt_free = balance['usdt_free']
        spot = await binance_service.get_spot_balance_usd()  # 60s-cached; None on API failure
        _live_open = (await db.execute(
            select(Order).where(
                and_(Order.status == "OPEN", Order.is_paper == False)))).scalars().all()
        # 🏦 (344, operator bug report) equity = Binance's USDT marginBalance (walletBalance + unrealized over EVERY position — an
        # untracked / not-imported app trade included) + the BNB leg. The DB-row unrealized is NOT added on top (no double count).
        _usdt_eq, _usdt_unrl, _usdt_im = live_equity_parts(balance, _live_open)
        total = _usdt_eq + bnb_usd
        _reserve, _tradeable, _rmode = _reserve_split(usdt_free, _usdt_im)
        _live_open_count = len(_live_open)
        # 🏦 Oct-1 (operator: "there will be an initial balance, and also deposits"): the card's Initial Balance / P&L in LIVE.
        # FIXED baseline (BotState.live_initial_total_usd, set once — see _live_baseline): P&L = equity − baseline − net external
        # flows since the baseline, so the Initial Balance never moves and funding / BNB revaluation / fee drift land in P&L.
        # Fail-soft: a failed balance or transfer read → None → the card hides the two lines.
        _live_pnl = _live_flows = _live_initial = _live_invested = _live_pnl_pct = None
        if balance.get('ok', True) and bnb_price > 0:                  # a failed balance read is zeros — never derive from it
            try:
                _base, _base_at = await _live_baseline(db, total, _live_open, open_unrealized=_usdt_unrl)
                if _base is not None:
                    _now_m = time.monotonic(); _key = _base_at.isoformat()
                    if _LIVE_FLOW_MEMO.get("until", 0) > _now_m and _LIVE_FLOW_MEMO.get("key") == _key:   # LIVE_FLOW_MEMO_S memo, failures included
                        _live_flows = _LIVE_FLOW_MEMO.get("value")
                    else:
                        try:
                            _live_flows = await _live_net_flows(db, _base_at)
                        except Exception as _fe:
                            logger.warning(f"[BALANCE] live deposit/withdrawal read failed ({str(_fe)[:60]}) — card lines hidden for {LIVE_FLOW_MEMO_S} s")
                            _live_flows = None
                        if _live_flows is not None:           # 🏦 (347) pre-trade deposits = the start (fresh reads only — ≤ 1 try per memo period)
                            try:
                                _base, _base_at, _live_flows = await _live_pretrade_fold(db, _base, _base_at, _live_flows)
                                _key = _base_at.isoformat()   # a fold moves the baseline: the memo follows it (no re-read next poll)
                            except Exception as _fe2:
                                try:                          # never leave the request's session in a failed transaction …
                                    await db.rollback()
                                    _live_open = (await db.execute(select(Order).where(   # … and re-load the rows the rollback expired
                                        and_(Order.status == "OPEN", Order.is_paper == False)))).scalars().all()
                                except Exception:
                                    pass
                                logger.warning(f"[BALANCE] pre-trade deposit fold skipped ({str(_fe2)[:60]}) — card shows them as deposits")
                        _LIVE_FLOW_MEMO.update(until=_now_m + LIVE_FLOW_MEMO_S, key=_key, value=_live_flows)
                    _live_initial, _live_pnl = live_card_numbers(total, _base, _live_flows)
                    _live_invested, _live_pnl_pct = live_invested_numbers(_base, _live_flows, _live_pnl)
            except Exception as _pe:
                logger.warning(f"[BALANCE] live P&L unavailable ({str(_pe)[:60]}) — card lines hidden")
                _live_pnl = _live_flows = _live_initial = _live_invested = _live_pnl_pct = None
        return {
            "usdt_balance": usdt_free,
            "bnb_balance": balance['bnb_total'],
            "bnb_balance_usd": round(bnb_usd, 2),
            "bnb_balance_is_usd": False,
            "usdt_in_orders": round(_usdt_im, 2),   # 🏦 (344) the margin actually locked (USDT initialMargin = position + open-order IM), not total − free
            "usdt_unrealized": round(_usdt_unrl, 2) if balance.get('ok', True) else None,   # 🏦 (344) Binance open P&L over ALL positions — inside total_portfolio ("incl. open P&L"); None on a failed read (sub-line hidden)
            "open_orders_count": len([o for o in _live_open if (getattr(o, 'entry_strategy', None) or '') not in (('MANUAL',) if _fb_shares_slots() else ('MANUAL', 'FLATBASE_SHORT'))]),   # bot SLOT lane (🖐 Sep-29, parity with paper · 🧺 515)
            "flatbase_shares_slots": _fb_shares_slots(),   # 🧺 (515)
            "flatbase_open_count": len([o for o in _live_open if (getattr(o, 'entry_strategy', None) or '') == 'FLATBASE_SHORT']),   # 🩳 (348)
            "manual_open_count": len([o for o in _live_open if (getattr(o, 'entry_strategy', None) or '') == 'MANUAL']),
            "flatbase_max_open": int(getattr(config.trading_config.thresholds, 'flatbase_max_open', 0) or 0),   # 🩳 (362)
            "max_open_positions_redeploy": (int(getattr(config.trading_config.investment, 'max_open_positions_hard', 0) or 0)
                                            if getattr(config.trading_config.investment, 'redeploy_leftover_enabled', False) else None),   # 🩳 (362 review) the redeploy band's hard cap
            "open_by_sleeve": _open_by_sleeve(_live_open),
            "manual_max_open_positions": getattr(config.trading_config.investment, 'manual_max_open_positions', 8),
            "total_trades_count": (await db.execute(
                select(func.count(Order.id)).where(Order.is_paper == False))).scalar() or 0,
            "max_open_positions": config.trading_config.investment.max_open_positions,
            "total_portfolio": round(total, 2),
            "starting_balance": None,  # live: no paper seed; chart falls back to reverse-derivation
            "pnl_vs_start": _live_pnl,          # Oct-1: equity − fixed baseline − net flows (card colour + P&L line)
            "net_flows": _live_flows,           # external deposits (+) / withdrawals (−) since the baseline
            "initial_balance": _live_initial,   # FIXED live baseline (USDT + BNB at the snapshot)
            "invested": _live_invested,         # 🏦 (318) capital put in = baseline + net deposits (the P&L / % basis)
            "pnl_pct": _live_pnl_pct,           # 🏦 (318) P&L % on the invested capital
            "reserve": _reserve,
            "tradeable": _tradeable,
            "reserve_mode": _rmode,
            "spot_usdt": spot['usdt'] if spot else None,
            "spot_bnb_usd": spot['bnb_usd'] if spot else None,
            "spot_total": spot['total'] if spot else None,
            "sizing_equity": round(float(usdt_free or 0.0) + sum(float(o.investment or 0.0) for o in _live_open), 2),   # ⚖️ engine sizing base (USDT free + DB open margin = open_position's total_portfolio)
            "fee_reserve_burn_usd": round(_fee_reserve_burn_leg(), 2),
            "capital_use": await _capital_use_now(db, float(usdt_free or 0.0) + sum(float(o.investment or 0.0) for o in _live_open), _tradeable, False),   # 💧 (DL 507)
            "is_paper": False
        }


@app.get("/api/income-history")
async def get_income_history(hours: int = 12):
    """Aug-25 (36): READ-ONLY Binance income mirror (REALIZED_PNL / COMMISSION / FUNDING_FEE)
    for book-vs-wallet reconciliation — added during the ghost-PROM incident (a fill whose DB
    insert died left an unbooked position; its later closes hit the wallet invisibly)."""
    if trading_engine.is_paper_mode:
        return {"error": "paper mode — no exchange income"}
    try:
        import time as _t
        _end = int(_t.time() * 1000)
        _start = _end - int(hours) * 3600 * 1000
        rows = await binance_service.exchange.fapiPrivateGetIncome({
            "startTime": _start, "endTime": _end, "limit": 1000})
        out = []
        for r in rows or []:
            out.append({"time": int(r.get("time") or 0), "symbol": r.get("symbol"),
                        "type": r.get("incomeType"), "income": float(r.get("income") or 0),
                        "asset": r.get("asset"), "info": r.get("info")})
        _tot = {}
        for r in out:
            _tot[r["type"]] = round(_tot.get(r["type"], 0.0) + (r["income"] if r["asset"] == "USDT" else 0.0), 4)
        return {"rows": out, "totals_usdt": _tot, "hours": hours}
    except Exception as e:
        return {"error": str(e)[:200]}


@app.get("/api/bnb-swaps")
async def get_bnb_swaps(db: AsyncSession = Depends(get_db)):
    """Get BNB swap history and current status"""
    result = await db.execute(
        select(BnbSwapLog).order_by(desc(BnbSwapLog.timestamp)).limit(50)
    )
    swaps = result.scalars().all()
    return {
        "swaps": [
            {
                "timestamp": s.timestamp.isoformat() if s.timestamp else None,
                "swap_type": s.swap_type,
                "amount_usdt": s.amount_usdt,
                "bnb_price": s.bnb_price,
                "amount_bnb": s.amount_bnb,
                "pre_bnb_usd": s.pre_bnb_usd,
                "post_bnb_usd": s.post_bnb_usd,
                "burn_rate": s.burn_rate,
                "is_paper": s.is_paper,
            }
            for s in swaps
        ],
        "status": {
            "bnb_swap_enabled": config.trading_config.bnb_swap_enabled,
            "burn_rate_per_hour": round(trading_engine._bnb_burn_rate, 2),
            "burn_rate_bot_per_hour": round(float(getattr(trading_engine, '_bnb_burn_rate_bot', 0.0) or 0.0), 2),   # ⛽ bot fills only → sizing fee leg
            "projected_need": round(trading_engine._bnb_projected_need, 2),
            "emergency_threshold": round(trading_engine._bnb_emergency_threshold, 2),
            "data_mature": getattr(trading_engine, '_bnb_data_mature', False),
            # May 7 — emit timezone-aware ISO so JS interprets as UTC unambiguously
            # (datetime.utcnow() produces naive datetime; without TZ info, JS Date()
            # parsing varies by browser and the displayed time can be off by hours).
            "last_check": (trading_engine._last_bnb_check.replace(tzinfo=timezone.utc).isoformat()
                           if trading_engine._last_bnb_check else None),
            "check_interval_hours": config.trading_config.bnb_check_interval_hours,
            "runway_hours": config.trading_config.bnb_runway_hours,
        }
    }


@app.post("/api/bnb-swaps/manual")
async def manual_bnb_buy(data: dict, db: AsyncSession = Depends(get_db)):
    """Manually buy BNB with a specified USDT amount"""
    amount = data.get("amount", 0)
    if amount <= 0:
        raise HTTPException(400, "Amount must be positive")

    await trading_engine.initialize(db)

    if trading_engine.is_paper_mode:
        bnb_price = await binance_service.get_bnb_price()
        if bnb_price <= 0:
            bnb_price = 600.0
        # ⛽ Sep-29: same ledger path as the automatic swap (settles fees already paid in USDT, DB-derived balances)
        await trading_engine._paper_bnb_credit(db, amount, "manual", bnb_price)
        await trading_engine.save_state(db)
        _paper_book_invalidate()
        return {"ok": True, "bnb_amount": round(amount / bnb_price, 6), "bnb_price": round(bnb_price, 2), "cost_usdt": round(amount, 2)}
    else:
        pre_balance = await binance_service.get_balance()
        pre_bnb_price = await binance_service.get_bnb_price()
        pre_bnb_usd = pre_balance['bnb_total'] * pre_bnb_price if pre_bnb_price > 0 else 0
        pre_usdt = pre_balance['usdt_free']

        result = await binance_service.buy_bnb(amount)
        if not result:
            raise HTTPException(500, "BNB purchase failed — check Binance API logs")
        new_balance = await binance_service.get_balance()
        bnb_price = result['price']
        swap_log = BnbSwapLog(
            swap_type="manual",
            amount_usdt=result['cost_usdt'],
            bnb_price=bnb_price,
            amount_bnb=result['bnb_amount'],
            pre_bnb_usd=pre_bnb_usd,
            post_bnb_usd=new_balance['bnb_total'] * bnb_price,
            pre_usdt=pre_usdt,
            post_usdt=new_balance['usdt_free'],
            burn_rate=trading_engine._bnb_burn_rate,
            is_paper=False
        )
        db.add(swap_log)
        await locked_commit(db)
        return {"ok": True, "bnb_amount": result['bnb_amount'], "bnb_price": round(bnb_price, 2), "cost_usdt": round(result['cost_usdt'], 2)}


@app.post("/api/bnb-swaps/manual-sell")
async def manual_bnb_sell(data: dict, db: AsyncSession = Depends(get_db)):
    """Manually sell BNB for a specified USDT amount equivalent. May 25 — mirror of manual_bnb_buy."""
    amount = data.get("amount", 0)
    if amount <= 0:
        raise HTTPException(400, "Amount must be positive")

    await trading_engine.initialize(db)

    if trading_engine.is_paper_mode:
        # Validate sufficient BNB balance
        available_bnb = trading_engine.paper_bnb_balance_usd or 0
        if available_bnb < amount:
            raise HTTPException(400, f"Insufficient BNB balance: available ${available_bnb:.2f}, requested ${amount:.2f}")

        bnb_price = await binance_service.get_bnb_price()
        if bnb_price <= 0:
            bnb_price = 600.0
        pre_bnb = trading_engine.paper_bnb_balance_usd
        pre_usdt = trading_engine.paper_balance
        trading_engine.paper_bnb_balance_usd -= amount
        if trading_engine.paper_bnb_balance_usd < 0:
            trading_engine.paper_bnb_balance_usd = 0
        # Note: paper_balance is reverse-derived from DB via _recalculate_paper_balance
        # which subtracts total_bnb_swaps. We log this as a NEGATIVE swap (amount_usdt
        # negative) so the reverse-derived balance increases by `amount`.
        swap_log = BnbSwapLog(
            swap_type="manual_sell",
            amount_usdt=-amount,  # negative = USDT inflow (BNB → USDT)
            bnb_price=bnb_price,
            amount_bnb=round(amount / bnb_price, 6),
            pre_bnb_usd=pre_bnb,
            post_bnb_usd=trading_engine.paper_bnb_balance_usd,
            pre_usdt=pre_usdt,
            post_usdt=pre_usdt + amount,
            burn_rate=trading_engine._bnb_burn_rate,
            is_paper=True
        )
        db.add(swap_log)
        await locked_commit(db)
        await trading_engine._recalculate_paper_balance(db)
        await trading_engine.save_state(db)
        _paper_book_invalidate()
        return {"ok": True, "bnb_amount": round(amount / bnb_price, 6), "bnb_price": round(bnb_price, 2), "proceeds_usdt": round(amount, 2)}
    else:
        pre_balance = await binance_service.get_balance()
        pre_bnb_price = await binance_service.get_bnb_price()
        pre_bnb_usd = pre_balance['bnb_total'] * pre_bnb_price if pre_bnb_price > 0 else 0
        pre_usdt = pre_balance['usdt_free']

        if pre_bnb_usd < amount:
            raise HTTPException(400, f"Insufficient BNB balance: available ${pre_bnb_usd:.2f}, requested ${amount:.2f}")

        result = await binance_service.sell_bnb(amount)
        if not result:
            raise HTTPException(500, "BNB sell failed — check Binance API logs")
        new_balance = await binance_service.get_balance()
        bnb_price = result['price']
        swap_log = BnbSwapLog(
            swap_type="manual_sell",
            amount_usdt=-result['proceeds_usdt'],  # negative = USDT inflow
            bnb_price=bnb_price,
            amount_bnb=result['bnb_amount'],
            pre_bnb_usd=pre_bnb_usd,
            post_bnb_usd=new_balance['bnb_total'] * bnb_price,
            pre_usdt=pre_usdt,
            post_usdt=new_balance['usdt_free'],
            burn_rate=trading_engine._bnb_burn_rate,
            is_paper=False
        )
        db.add(swap_log)
        await locked_commit(db)
        return {"ok": True, "bnb_amount": result['bnb_amount'], "bnb_price": round(bnb_price, 2), "proceeds_usdt": round(result['proceeds_usdt'], 2)}


# ----- Market Data -----

def _ema_px(v):
    """An EMA for the Top Pairs table, rounded like a PRICE: 2 decimals from $100 up, else 6 significant digits. (A flat 2 decimals
    turned every EMA of a sub-$1 pair into the same number — SAND 0.06000 ×4, Oct-2; the page then shows 4 significant digits.)"""
    try:
        if not v:
            return None
        v = float(v)
        if v != v or v in (float("inf"), float("-inf")):   # NaN / inf would fail the JSON encoding of the whole response
            return None
        return round(v, 2) if abs(v) >= 100 else float(f"{v:.6g}")
    except (TypeError, ValueError):
        return None


# 💹 Oct-7 (DECISION_LOG 245, operator: Top-pairs prices "stuck"): rows without a WebSocket tracker showed the last scan's 5m close,
# minutes old for pinned FRENZY rows. One public all-symbols price call (fapi /ticker/price, weight 2) cached LIVE_PX_TTL_S — display
# only, never read by any trading path; its own ccxt client (BinanceService.fetch_all_prices), so it never queues ahead of trading reads.
# Concurrent dashboard refreshes share one in-flight read; a failed / banned read keeps the last map and a map older than
# LIVE_PX_MAX_AGE_S is not shown (falls back to the scan close).
LIVE_PX_TTL_S = 4.0
LIVE_PX_MAX_AGE_S = 30.0
_live_px = {"t": 0.0, "try": 0.0, "px": {}}   # t = last successful read · try = last attempt
_live_px_lock = asyncio.Lock()


async def _live_prices() -> dict:
    """{symbol: last price} from one public all-symbols call, at most every LIVE_PX_TTL_S; {} when unavailable. Never raises."""
    try:
        def _cached():
            return _live_px["px"] if time.time() - _live_px["t"] <= LIVE_PX_MAX_AGE_S else {}
        if time.time() - _live_px["try"] < LIVE_PX_TTL_S:
            return _cached()
        async with _live_px_lock:
            if time.time() - _live_px["try"] < LIVE_PX_TTL_S:   # another refresh read (or tried) while we waited
                return _cached()
            _live_px["try"] = time.time()
            try:
                px = await asyncio.wait_for(binance_service.fetch_all_prices(), 3.0)   # own client; ban-aware; None on failure
            except Exception:   # timeout
                px = None
            if px:
                _live_px["px"] = px
                _live_px["t"] = time.time()
                return px
            return _cached()   # failed / banned: the last map while fresh enough; the next attempt waits LIVE_PX_TTL_S
    except Exception:
        return {}


@app.get("/api/pairs")
async def get_pairs(db: AsyncSession = Depends(get_db), limit: int = 50):
    """Get top pairs with indicators.

    May 8 fix: filter by `updated_at` recency. PairData rows accumulate over
    time — pairs that were once in the top-50 but have since dropped out
    keep their stale volume_24h value forever (the bot's update path only
    touches pairs currently in the scan list, never deletes old rows).
    Without this filter the dashboard's "Top Pairs by Volume" table was
    showing historical pumps (e.g., HIGHUSDT at $1.35B from a past
    launchpad spike, when current real volume was $38M). The actual
    trading list is unaffected — `scan_and_trade` always pulls fresh data
    from CCXT — but the UI display was misleading.
    """
    # Validate limit
    limit = min(max(limit, 5), 100)
    _lpx = await _live_prices()   # 💹 Oct-7: live display price for rows without a WebSocket tracker (read before the DB queries)

    # Only show pairs updated in the last 10 minutes — covers normal scan
    # cadence (~60s per cycle) with comfortable margin for slow scans.
    _stale_cutoff = datetime.utcnow() - timedelta(minutes=10)

    # Get pairs from cache, filtered to recently-scanned only.
    result = await db.execute(
        select(PairData)
        .where(PairData.updated_at >= _stale_cutoff)
        .order_by(desc(PairData.volume_24h))
        .limit(limit)
    )
    pairs = result.scalars().all()
    try:   # 🔥 a flagged pair that IS scanned but ranks beyond `limit` keeps its real row (signal, confidence, gate) — pinned below
        from services.trading_engine import _frenzy_flags as _fzf0
        _fz_miss = [k for k in list(_fzf0) if k not in {p.pair for p in pairs}]
        if _fz_miss:
            pairs = list(pairs) + list((await db.execute(select(PairData).where(and_(
                PairData.updated_at >= _stale_cutoff, PairData.pair.in_(_fz_miss))))).scalars().all())
    except Exception:
        pass
    
    # Get open position counts per pair
    positions_result = await db.execute(
        select(Order.pair, Order.direction, func.count(Order.id))
        .where(and_(Order.status == "OPEN", Order.is_paper == trading_engine.is_paper_mode))
        .group_by(Order.pair, Order.direction)
    )
    positions = {(row[0], row[1]): row[2] for row in positions_result}
    
    try:
        from services.mcap_service import get as _mcap_get
    except Exception:
        _mcap_get = lambda _p: (None, None)
    # 🔥 Oct-2 FRENZY: flagged pairs carry a mark and are PINNED to the top — also when they rank outside the Top-N (those rows are
    # built from the sleeve's own 5-minute reading: they are followed by FRENZY only, never by the momentum ladder).
    try:
        from services.trading_engine import _frenzy_flags as _fzf
        _fz_now = {k: _frenzy_flag_view(v) for k, v in list(_fzf.items())}
        _fz_raw = dict(_fzf)
    except Exception:
        _fz_now, _fz_raw = {}, {}
    _ss_map = await _sleeve_status_map(db, [p.pair for p in pairs])   # 🧭 (operator 11-18) the BLOCK REASON column's per-sleeve lines
    pairs_data = []
    for p in pairs:
        long_count = positions.get((p.pair, "LONG"), 0)
        short_count = positions.get((p.pair, "SHORT"), 0)
        _mc = _mcap_get(p.pair)

        # Real-time WebSocket price first; else the cached all-symbols price (💹 Oct-7); else the last scan's OHLCV close
        ws_tracker = websocket_tracker.trackers.get(p.pair)
        if ws_tracker and ws_tracker.last_price and ws_tracker.last_price > 0:
            display_price = ws_tracker.last_price
        elif _lpx.get(p.pair):
            display_price = _lpx[p.pair]
        else:
            display_price = p.price
        
        # Calculate gap using OHLCV price (matches indicator logic)
        gap = None
        if p.ema5 and p.ema20 and p.price and p.price > 0:
            gap = round(((p.ema5 - p.ema20) / p.price) * 100, 4)

        # Calculate EMA5-EMA8 gap — SIGNED like Gap 5-20 (Sep-30, operator: an absolute value always looked positive, so
        # "EMA5 above EMA8" could not be read on the table; + = EMA5 above EMA8, − = below). Gate colouring uses the magnitude.
        gap_5_8 = None
        if p.ema5 and p.ema8 and p.ema8 > 0:
            gap_5_8 = round(((p.ema5 - p.ema8) / p.ema8) * 100, 4)

        # Determine block reason for NO_TRADE / NOTHING signals
        # Block reason: read from engine's per-pair stash (May 26).
        # Single source of truth — every filter that fires _record_filter_block
        # also stamps _last_pair_block_reason[pair] = tag. No UI enumeration drift.
        block_reason = None
        import services.trading_engine as _te
        engine = getattr(_te, 'trading_engine', None)
        _stash = getattr(engine, '_last_pair_block_reason', None) if engine else None
        if p.signal in (None, "NOTHING", "NO_TRADE"):
            if _stash is not None:
                block_reason = _stash.get(p.pair)
            if not block_reason:
                block_reason = _te.PAIR_REASON_AWAITING
        elif _stash is not None and hasattr(_stash, 'reason_for_verdict'):
            # Sep-29: a gate that runs AFTER the PairData write (quality score, heat block, unmatched-only, pattern cell,
            # cooldown, …) refused this rated setup in the same scan — the row is rated but NOT enterable.
            block_reason = _stash.reason_for_verdict(p.pair)

        pairs_data.append({
            "pair": p.pair,
            "price": display_price,
            "ema5": _ema_px(p.ema5), "ema8": _ema_px(p.ema8), "ema13": _ema_px(p.ema13), "ema20": _ema_px(p.ema20),
            "gap": gap,
            "gap_5_8": gap_5_8,
            # Sep-30: the EMA stack judged on the RAW EMAs (the ema5..ema20 fields above are rounded for display, so on pairs
            # priced under ~$1 a real stack could tie and read as unstacked in the table)
            "ema_stack": ("BULL" if (p.ema5 and p.ema8 and p.ema13 and p.ema20 and p.ema5 > p.ema8 > p.ema13 > p.ema20)
                          else "BEAR" if (p.ema5 and p.ema8 and p.ema13 and p.ema20 and p.ema5 < p.ema8 < p.ema13 < p.ema20)
                          else None),
            "rsi": round(p.rsi, 2) if p.rsi else None,
            "adx": round(p.adx, 2) if p.adx else None,
            "atr_pct": round(p.atr_pct, 2) if getattr(p, 'atr_pct', None) is not None else None,   # ⚡ 5m ATR % (SURGE floor)
            "signal": p.signal,
            "confidence": p.confidence,
            # Sep-29: confidence is the RAW setup rating from get_signal; any later gate can still refuse the entry. True only
            # when the scan left the signal LONG/SHORT and recorded no refusal for this verdict.
            "entry_ready": (p.signal in ("LONG", "SHORT")) and not block_reason,
            "setup_side": ("LONG" if (p.ema5 and p.ema8 and p.ema5 > p.ema8) else ("SHORT" if (p.ema5 and p.ema8 and p.ema5 < p.ema8) else None)),   # raw EMAs (the rounded ones tie on sub-$1 pairs)
            "macro_regime": p.macro_regime,
            "volume_24h": p.volume_24h,
            "mcap_usd": _mc[0],     # 💰 Sep-28: cached market cap (None → '–')
            "cmc_rank": _mc[1],
            "block_reason": block_reason,
            "frenzy": _fz_now.get(p.pair),
            "sleeve_status": _ss_map.get(p.pair) or [],   # 🧭 (operator 11-18) one line per active sleeve — the BLOCK REASON column
            "open_positions": {
                "long": long_count,
                "short": short_count
            }
        })

    _have = {r["pair"] for r in pairs_data}
    for _k, _v in _fz_now.items():   # flagged pairs outside the Top-N: a row from the sleeve's own reading
        if _k in _have:
            continue
        _f = _fz_raw.get(_k) or {}
        _px = _lpx.get(_k) or _f.get('live_price') or _f.get('price')   # 💹 Oct-7: the live display price first (pinned FRENZY rows)
        _wt = websocket_tracker.trackers.get(_k)
        if _wt and _wt.last_price and _wt.last_price > 0:
            _px = _wt.last_price
        _e5, _e8, _e13, _e20 = (_f.get('ema5'), _f.get('ema8'), _f.get('ema13'), _f.get('ema20'))
        _mc = _mcap_get(_k)
        pairs_data.append({
            "pair": _k, "price": _px,
            "ema5": _ema_px(_e5), "ema8": _ema_px(_e8), "ema13": _ema_px(_e13), "ema20": _ema_px(_e20),
            "gap": (round((_e5 - _e20) / _f['price'] * 100, 4) if (_e5 and _e20 and _f.get('price')) else None),
            "gap_5_8": (round((_e5 - _e8) / _e8 * 100, 4) if (_e5 and _e8) else None),
            "ema_stack": ("BULL" if (_e5 and _e8 and _e13 and _e20 and _e5 > _e8 > _e13 > _e20)
                          else "BEAR" if (_e5 and _e8 and _e13 and _e20 and _e5 < _e8 < _e13 < _e20) else None),
            "rsi": round(_f['rsi'], 2) if _f.get('rsi') else None, "adx": round(_f['adx'], 2) if _f.get('adx') else None,
            "atr_pct": _v.get("atr_pct"), "signal": None, "confidence": None, "entry_ready": False, "setup_side": None,
            "macro_regime": None, "volume_24h": _f.get('volume_24h'), "mcap_usd": _mc[0], "cmc_rank": _mc[1],
            "block_reason": None, "frenzy": _v, "frenzy_only": True, "sleeve_status": _ss_map.get(_k) or [],
            "open_positions": {"long": positions.get((_k, "LONG"), 0), "short": positions.get((_k, "SHORT"), 0)},
        })
    if _fz_now:
        # stable sort: flagged first, NEWEST spike on top (operator, Oct-2); the non-flagged rows keep their volume order
        pairs_data.sort(key=lambda r: (0, -float((r["frenzy"] or {}).get("spike_ms") or 0)) if r.get("frenzy") else (1, 0.0))

    return pairs_data


@app.post("/api/pairs/refresh")
async def refresh_pairs(db: AsyncSession = Depends(get_db)):
    """Force refresh pair data. Skips Binance calls if data is already fresh."""
    from services.trading_engine import OHLCV_BATCH_SIZE, OHLCV_BATCH_DELAY

    freshness = await db.execute(
        select(func.max(PairData.updated_at))
    )
    latest_update = freshness.scalar_one_or_none()
    if latest_update and (datetime.utcnow() - latest_update).total_seconds() < 30:
        count_result = await db.execute(select(func.count(PairData.pair)))
        cached_count = count_result.scalar() or 0
        logger.info(f"[REFRESH] Data is fresh ({(datetime.utcnow() - latest_update).total_seconds():.0f}s old), skipping Binance API calls")
        return {"status": "cached", "count": cached_count}

    if _scan_lock.locked():
        logger.info("[REFRESH] Scan already in progress, skipping duplicate API calls")
        return {"status": "scan_in_progress", "count": 0}

    async with _scan_lock:
        top_pairs = await binance_service.get_top_futures_pairs(config.trading_config.trading_pairs_limit)

        for batch_start in range(0, len(top_pairs), OHLCV_BATCH_SIZE):
            batch = top_pairs[batch_start:batch_start + OHLCV_BATCH_SIZE]

            for pair_info in batch:
                symbol = pair_info['symbol']
                pair = pair_info['pair']
                volume_24h = pair_info['volume_24h']

                ohlcv = await binance_service.get_ohlcv(symbol, '5m', 100)
                if not ohlcv:
                    continue

                indicators = calculate_indicators(ohlcv)
                try:   # ⚡ keep the Top Pairs ATR 5m column on a manual refresh (review: it was nulled until the next scan)
                    from services.surge import wilder_atr_pct as _wap
                    if indicators:
                        indicators['atr_pct_5m'] = _wap(ohlcv[:-1])
                except Exception:
                    pass
                if not indicators:
                    continue

                signal, confidence = get_signal(
                    ema5=indicators.get('ema5'),
                    ema8=indicators.get('ema8'),
                    ema13=indicators.get('ema13'),
                    ema20=indicators.get('ema20'),
                    rsi=indicators.get('rsi'),
                    adx=indicators.get('adx'),
                    volume=indicators.get('volume'),
                    avg_volume=indicators.get('avg_volume'),
                    price=indicators.get('close'),
                    adx_prev1=indicators.get('adx_prev1'),
                )

                await trading_engine.update_pair_data(db, pair, indicators, signal, confidence, volume_24h)

            if batch_start + OHLCV_BATCH_SIZE < len(top_pairs):
                await asyncio.sleep(OHLCV_BATCH_DELAY)

    return {"status": "refreshed", "count": len(top_pairs)}


def _compute_be_level(order) -> dict:
    """Determine which BE protection tier is active based on peak P&L and confidence config."""
    tc = config.trading_config
    conf = order.confidence or "LOW"
    conf_config = tc.confidence_levels.get(conf, tc.confidence_levels.get("LOW"))

    peak = order.peak_pnl or 0
    l5_trigger = getattr(conf_config, 'be_level5_trigger', 999)
    l4_trigger = getattr(conf_config, 'be_level4_trigger', 999)
    l3_trigger = getattr(conf_config, 'be_level3_trigger', 999)
    l2_trigger = getattr(conf_config, 'be_level2_trigger', 999)
    l1_trigger = getattr(conf_config, 'be_level1_trigger', 999)

    if peak >= l5_trigger:
        return {"be_level": 5, "be_stop": getattr(conf_config, 'be_level5_offset', 0)}
    elif peak >= l4_trigger:
        return {"be_level": 4, "be_stop": getattr(conf_config, 'be_level4_offset', 0)}
    elif peak >= l3_trigger:
        return {"be_level": 3, "be_stop": getattr(conf_config, 'be_level3_offset', 0)}
    elif peak >= l2_trigger:
        return {"be_level": 2, "be_stop": getattr(conf_config, 'be_level2_offset', 0)}
    elif peak >= l1_trigger:
        return {"be_level": 1, "be_stop": getattr(conf_config, 'be_level1_offset', 0)}
    return {"be_level": 0, "be_stop": 0}


# ----- Orders -----

@app.get("/api/orders/open")
async def get_open_orders(db: AsyncSession = Depends(get_db)):
    """Get all open orders"""
    await trading_engine.initialize(db)
    
    result = await db.execute(
        select(Order)
        .where(and_(Order.status == "OPEN", Order.is_paper == trading_engine.is_paper_mode))
        .order_by(desc(Order.opened_at))
    )
    orders = result.scalars().all()
    
    orders_data = []
    for o in orders:
        # Use real-time WebSocket price instead of stale DB value
        ws_tracker = websocket_tracker.trackers.get(o.pair)
        if ws_tracker and ws_tracker.last_price and ws_tracker.last_price > 0:
            current_price = ws_tracker.last_price
        else:
            current_price = o.current_price

        cached_flagged = False
        cached_fl2_flagged = False
        cached_fl1_origin = None
        cached_rh_at = getattr(o, 'rh_triggered_at', None)   # 🩹 Oct-2 recovery hold badge
        # Cache peak/trough are updated by _realtime_callback on every WS tick,
        # while DB peak/trough only get updated on monitor-loop polls. The cache
        # is therefore fresher — use it preferentially for the open-orders display.
        cached_peak_pnl = None
        cached_fade_late_armed = None
        cached_trough_pnl = None
        for ci in _open_orders_cache.get(o.pair, []):
            if ci['id'] == o.id:
                cached_flagged = ci.get('signal_lost_flagged', False)
                cached_fl2_flagged = ci.get('fl2_flagged', False)
                cached_fl1_origin = ci.get('fl1_origin')
                cached_rh_at = cached_rh_at or ci.get('rh_triggered_at')
                cached_peak_pnl = ci.get('peak_pnl')
                cached_fade_late_armed = ci.get('fade_late_armed_at')
                cached_trough_pnl = ci.get('trough_pnl')
                break
        # Fall back to DB values if cache missing (rare — cache can lag briefly)
        if not cached_flagged and getattr(o, 'signal_lost_flagged', False):
            cached_flagged = True
        if not cached_fl2_flagged and getattr(o, 'fl2_flagged', False):
            cached_fl2_flagged = True
        if cached_fl1_origin is None:
            cached_fl1_origin = getattr(o, 'fl1_origin', None)
        
        # Calculate current P&L (including both entry and estimated exit fees)
        if current_price and o.entry_price:
            # Estimate exit fee based on current notional value
            current_notional = current_price * o.quantity
            entry_notional = o.entry_price * o.quantity
            estimated_exit_fee = current_notional * getattr(config.trading_config, 'taker_fee', config.trading_config.trading_fee)
            total_fees = o.entry_fee + estimated_exit_fee
            
            if o.direction == "LONG":
                pnl = (current_price - o.entry_price) * o.quantity - total_fees
                # P&L percentage as % of notional (not investment)
                pnl_pct = (pnl / entry_notional) * 100
            else:
                pnl = (o.entry_price - current_price) * o.quantity - total_fees
                # P&L percentage as % of notional (not investment)
                pnl_pct = (pnl / entry_notional) * 100
        else:
            pnl = 0
            pnl_pct = 0
            estimated_exit_fee = 0
        # 💸 (2026-11-21, KERNEL #25) what the stop reads: price-level sleeves = the gross move (FLATBASE − the funding paid when DL 607 is on),
        # the rest = price + fees (no funding); None without a price
        _stop_read_pct, _stop_read_basis = None, None
        if current_price and o.entry_price:
            if (getattr(o, 'entry_strategy', None) or "") in _PRICE_LEVEL_STOP_CLASS:
                _gm = (current_price / o.entry_price - 1.0) * 100.0
                _stop_read_pct, _stop_read_basis = round(_gm if o.direction == "LONG" else -_gm, 2), "price"
                if ((getattr(o, 'entry_strategy', None) or "") in _FB_CLS
                        and bool(getattr(config.trading_config.thresholds, 'flatbase_stop_counts_funding', False))):
                    # 💸 (DECISION_LOG 607) the FLATBASE stop reads the move MINUS the funding paid (the engine's own helper)
                    _stop_read_pct = round(_stop_read_pct - _fb_paid_funding_pct(getattr(o, 'funding_fee_usd', None), o.entry_price, o.quantity), 2)
                    _stop_read_basis = "price_funding"
            else:
                _stop_read_pct, _stop_read_basis = round(pnl_pct, 2), "net"
        # 🪧 (DECISION_LOG 610 / 617) the stop LEVEL the P&L hover names ("closes the trade when that number reaches −X %"), on the same basis as the number it reads: FLATBASE the config
        # stop · EXHAUSTION / DISTRIBUTION the row's own level (row_levels: the stamp, clamped to today's cap) · WILLY / WILLY_HT the net stop ·
        # anything else None (the line shows no level)
        _stop_at_pct = None
        _exit_lv = (None, None)   # 🎯 (DECISION_LOG 615) EXH / DIST: the (TP %, SL %) the engine runs (row_levels) — the badge reads these
        try:
            _es_sa = getattr(o, 'entry_strategy', None) or ""
            _th_sa = config.trading_config.thresholds
            if _es_sa in _FB_CLS:
                _stop_at_pct = float(getattr(_th_sa, 'flatbase_stop_pct', 0) or 0) or None
            elif _es_sa in _EXH_CLS:
                from services.exhaustion import row_levels as _exh_rl
                _exit_lv = _exh_rl(o, _th_sa)
                _stop_at_pct = _exit_lv[1]
            elif _es_sa in _DIST_CLS:
                from services.distribution import row_levels as _dist_rl
                _exit_lv = _dist_rl(o, _th_sa)
                _stop_at_pct = _exit_lv[1]
            elif _es_sa == "ENCORE_LONG":   # 🔁💰 (677) the net stop
                from services.encore import encore_params as _enc_p
                _stop_at_pct = _enc_p(_th_sa)['stop']
            elif _es_sa in ("FRENZY_WILLY", "FRENZY_WILLY_HT"):
                _stop_at_pct = float(getattr(_th_sa, 'frenzy_willy_stop_pct', 0) or 0) or None
            _stop_at_pct = round(float(_stop_at_pct), 2) if _stop_at_pct else None
        except Exception:
            _stop_at_pct = None
        # 💸 (DECISION_LOG 539) the shown current % includes the funding accrued so far (best / worst = price + fees only (DL 800), not clamped to it)
        _pct_shown = pnl_pct + (float(getattr(o, 'funding_fee_usd', None) or 0.0) / (o.entry_price * o.quantity) * 100
                                if o.entry_price and o.quantity else 0.0)
        
        # Calculate duration
        duration_seconds = (datetime.utcnow() - o.opened_at).total_seconds()
        hours = int(duration_seconds // 3600)
        minutes = int((duration_seconds % 3600) // 60)
        seconds = int(duration_seconds % 60)
        
        # Calculate PRICE drop from peak (this is what triggers the pullback/trailing stop)
        if o.direction == "LONG" and o.high_price_since_entry and o.high_price_since_entry > 0:
            drop_from_peak = ((o.high_price_since_entry - (current_price or o.entry_price)) / 
                            o.high_price_since_entry * 100)
        elif o.direction == "SHORT" and o.low_price_since_entry and o.low_price_since_entry > 0:
            drop_from_peak = (((current_price or o.entry_price) - o.low_price_since_entry) / 
                            o.low_price_since_entry * 100)
        else:
            drop_from_peak = 0
        
        orders_data.append({
            "id": o.id,
            "pair": o.pair,
            "entry_pair_alpha": getattr(o, 'entry_pair_alpha', None),   # 🅰️ (DECISION_LOG 466) α mark: Binance Alpha tag AT ENTRY
            "direction": o.direction,
            "confidence": o.confidence,
            "investment": round(o.investment, 2),
            "leverage": o.leverage,
            "notional_value": round(o.notional_value, 2),
            "cell_multiplier": getattr(o, 'cell_multiplier', None),
            "cell_lev_multiplier": getattr(o, 'cell_lev_multiplier', None),
            "cell_multiplier_source": getattr(o, 'cell_multiplier_source', None),
            "adx_surge_open": bool(getattr(o, 'adx_surge_open', False) or False),   # ⚡ Sep-28 badge source
            "entry_btc_ema50_100_gap_pct": getattr(o, 'entry_btc_ema50_100_gap_pct', None), "entry_eth_5m_ret1_pct": getattr(o, 'entry_eth_5m_ret1_pct', None),   # 🧭 Sep-29 zone stamps
            "entry_btc_1d_ret_pct": getattr(o, 'entry_btc_1d_ret_pct', None), "entry_pair_1h_ema20_200_gap_pct": getattr(o, 'entry_pair_1h_ema20_200_gap_pct', None),
            "entry_pair_1d_ndi": getattr(o, 'entry_pair_1d_ndi', None), "entry_btc_4h_ema50_200_gap_pct": getattr(o, 'entry_btc_4h_ema50_200_gap_pct', None),   # 🪤 Sep-29 fade laggard readings
            "manual_exit_mode": getattr(o, 'manual_exit_mode', None), "manual_note": getattr(o, 'manual_note', None),   # 🖐 Sep-29 MANUAL sleeve
            "manual_emergency_stop_pct": getattr(o, 'manual_emergency_stop_pct', None), "manual_block_bot": bool(getattr(o, 'manual_block_bot', False) or False),   # 🖐 / ⛔ (343)
            "entry_frenzy_willy_trigger": getattr(o, 'entry_frenzy_willy_trigger', None),   # 🎲 Oct-8 (251): FRENZY_WILLY entry A / B (open-order badge)
            "frenzy_lite_tp_used": getattr(o, 'frenzy_lite_tp_used', None), "lite_c_zone": getattr(o, 'lite_c_zone', None),   # 🎯 (301) LITE C stored TP / zone
            "entry_frenzy_willy_wait_bars": getattr(o, 'entry_frenzy_willy_wait_bars', None), "entry_vol_mcap_ratio": getattr(o, 'entry_vol_mcap_ratio', None),   # 🟥🔄 (251)
            "entry_frenzy_willy_nomiss": getattr(o, 'entry_frenzy_willy_nomiss', None),   # 🧭 (350) R_NOMISS entry A
            "frenzy_willy_tp_target_pct": getattr(o, 'frenzy_willy_tp_target_pct', None), "entry_frenzy_willy_spike_high": getattr(o, 'entry_frenzy_willy_spike_high', None), "frenzy_willy_runner_k": getattr(o, 'frenzy_willy_runner_k', None), "distribution_trail_k": getattr(o, 'distribution_trail_k', None),   # 🎲² (356) WILLY exit V2: the row's own TP / spike high · 🪢 (792) DIST trail k
            "flip_fan_tp_pct": getattr(o, 'flip_fan_tp_pct', None),   # 🎯 (563) FAN flip fixed TP (NULL = the trail)
            # 🎯 (DECISION_LOG 615) the row's OWN TP / SL stamps — the EXH / DIST badge reads them but they were never sent, so the badge showed
            # today's caps (ENSO 11-21: badge −6 while the engine's stop and the "stop at" line were −5.21)
            "entry_exh_tp_pct": getattr(o, 'entry_exh_tp_pct', None), "entry_exh_sl_pct": getattr(o, 'entry_exh_sl_pct', None),
            "encore_atr1h": getattr(o, 'encore_atr1h', None), "encore_ema1h": trading_engine.encore_ema(o.id), "encore_ema_armed": trading_engine.encore_ema_armed(o.id), "entry_enc_kind": getattr(o, 'entry_enc_kind', None),   # 🔁💰 (677) the badge
            "entry_dist_tp_pct": getattr(o, 'entry_dist_tp_pct', None), "entry_dist_sl_pct": getattr(o, 'entry_dist_sl_pct', None), "entry_dist_floor24": getattr(o, 'entry_dist_floor24', None),
            **{_k: getattr(o, _k, None) for _k in DEPTH_CAP_ORDER_FIELDS},   # 📖📊 (584) capacity at entry (the 📖 badge)
            "size_adopted_at": (o.size_adopted_at.isoformat() if getattr(o, 'size_adopted_at', None) else None),   # 📐 (572) size from Binance
            "size_adopted_from_qty": getattr(o, 'size_adopted_from_qty', None),
            "partial_realized_pnl_usd": getattr(o, 'partial_realized_pnl_usd', None), "partial_fee_usd": getattr(o, 'partial_fee_usd', None),   # 💥 (574)
            "partial_closed_qty": getattr(o, 'partial_closed_qty', None), "liquidated_qty": getattr(o, 'liquidated_qty', None),
            "partial_unpriced_qty": getattr(o, 'partial_unpriced_qty', None), "partial_close_note": getattr(o, 'partial_close_note', None),
            "willy_floor_armed_at": (o.willy_floor_armed_at.isoformat() if getattr(o, 'willy_floor_armed_at', None) else None),   # historical (V2 floor, removed DL 358)
            "exit_override_at": (o.exit_override_at.isoformat() if getattr(o, 'exit_override_at', None) else None),   # ✎ Oct-2 operator exit override
            # ➕ (DECISION_LOG 324) add to position: the badge (count / Σ margin / last add) + whether the ➕ button is enabled (a fixed-level exit
            # only; add_block = the reason shown on a disabled button — the engine re-checks everything at the click)
            "manual_add_count": getattr(o, 'manual_add_count', None), "manual_add_investment": getattr(o, 'manual_add_investment', None),
            "manual_added_at": (o.manual_added_at.isoformat() if getattr(o, 'manual_added_at', None) else None),
            "imported_at": (o.imported_at.isoformat() if getattr(o, 'imported_at', None) else None), "import_source": getattr(o, 'import_source', None),   # 📥 (328) badge
            "add_block": _add_exit_refusal(getattr(o, 'entry_strategy', None), getattr(o, 'manual_exit_mode', None), getattr(o, 'exit_override_at', None))
                         or (None if getattr(o, 'pattern_fixed_sl_pct', None) is not None else "this trade has no fixed stop on record — set one first, then add")
                         or ("this position is being closed right now" if getattr(o, 'closing_in_progress', False) else None),
            "manual_block_reason": getattr(o, 'manual_block_reason', None), "manual_setup_rating": getattr(o, 'manual_setup_rating', None), "manual_setup_side": getattr(o, 'manual_setup_side', None),
            "manual_pair_rsi": getattr(o, 'manual_pair_rsi', None), "manual_pair_adx": getattr(o, 'manual_pair_adx', None),
            "pattern_cell_source": getattr(o, 'pattern_cell_source', None),
            "pattern_fixed_tp_pct": getattr(o, 'pattern_fixed_tp_pct', None),
            "pattern_fixed_sl_pct": getattr(o, 'pattern_fixed_sl_pct', None),
            "quantity": o.quantity,
            "entry_price": o.entry_price,
            "current_price": current_price,
            "entry_fee": round(o.entry_fee, 4),
            "estimated_exit_fee": round(estimated_exit_fee, 4),
            "total_fees": round(o.entry_fee + estimated_exit_fee, 4),
            "high_since_entry": o.high_price_since_entry,
            "low_since_entry": o.low_price_since_entry,
            "entry_quality_score": getattr(o, 'entry_quality_score', None),  # Q column (parity with Closed Orders)
            "drop_from_peak": round(drop_from_peak, 2),
            # Display peak P&L: prefer cache (fresher than DB by up to one monitor-loop
            # interval), then enforce invariant peak >= current. Without the clamp the UI
            # can briefly show peak < current when WS price moves between monitor polls.
            # Apr 29 — display-only fix; DB state unchanged, monitor loop still owns
            # persistence. See CLAUDE.md "Peak/Trough P&L Invariant Bug + Option A Fix".
            "peak_pnl": round(max(
                cached_peak_pnl if cached_peak_pnl is not None else (o.peak_pnl or 0),
                pnl_pct,   # 📈 (DL 800, operator 12-20: "the peak P&L column is not showing the actual peak, it kept changing") price + fees only = the
            ), 2),         # number the exits read; the funding-in shown % was mixed in here (DL 539 review) and made the best tick up/down with funding + price
            # 📉 Worst P&L % (operator 2026-10-24) — the trough, same source order + invariant as the peak: cache, then DB, never above current
            "trough_pnl": round(min(
                cached_trough_pnl if cached_trough_pnl is not None else (o.trough_pnl or 0),
                pnl_pct,   # 📈 (DL 800) price + fees only, as the peak
            ), 2),
            # 💸 (DECISION_LOG 539) the open P&L shown includes the funding accrued so far (best / worst above stay price-only)
            "pnl": round(pnl + float(getattr(o, 'funding_fee_usd', None) or 0.0), 2),
            "pnl_percentage": round(_pct_shown, 2),
            "funding_usd": round(float(getattr(o, 'funding_fee_usd', None) or 0.0), 4),
            # 💸 (2026-11-21, KERNEL #25) the % the stop reads (the shown % above adds fees + the accrued funding): FLATBASE / EXH / DIST stop on
            # the GROSS price move (*_exit_for; FLATBASE minus the funding paid under DL 607), every other sleeve on price + fees
            "pnl_price_pct": _stop_read_pct,
            "stop_read_basis": _stop_read_basis,
            "stop_at_pct": _stop_at_pct,   # 🪧 (DECISION_LOG 610) the stop level the Open Orders line names
            "exit_tp_pct": (round(float(_exit_lv[0]), 2) if _exit_lv[0] else None),   # 🎯 (615) EXH / DIST TP the engine runs
            "exit_sl_pct": (round(float(_exit_lv[1]), 2) if _exit_lv[1] else None),   # 🎯 (615) EXH / DIST SL the engine runs
            "duration": f"{hours:02d}:{minutes:02d}:{seconds:02d}",
            "duration_seconds": duration_seconds,
            "opened_at": o.opened_at.isoformat(),
            "tp_level": o.current_tp_level or 1,
            "tp_target": o.dynamic_tp_target or 0,
            "entry_atr_pct": getattr(o, 'entry_atr_pct', None),  # Jun 1: runner-trail badge check
            "entry_strategy": getattr(o, 'entry_strategy', None),  # Jun 16: FAN-flip strpk runner badge check
            # ⏱ Sep-24 fade late-arm: badge shows the runner armed at the LATE level (cache first, DB fallback)
            "fade_late_armed": bool(cached_fade_late_armed or getattr(o, 'fade_late_armed_at', None)),
            # Jul 29: door-membership badge fields (display-only — RSICEIL band / DB-UP band / PVR tier)
            "entry_rsi": getattr(o, 'entry_rsi', None),
            "entry_btc_1h_slope": getattr(o, 'entry_btc_1h_slope', None),
            "entry_pair_volume_ratio": getattr(o, 'entry_pair_volume_ratio', None),
            "entry_btc_rsi": getattr(o, 'entry_btc_rsi', None),  # Aug-18: G51 band badges
            "entry_btc_adx": getattr(o, 'entry_btc_adx', None),
            **_compute_be_level(o),
            "entry_order_type": getattr(o, 'entry_order_type', None) or "TAKER",
            "exit_order_type": getattr(o, 'exit_order_type', None) or "TAKER",
            "signal_lost_flagged": cached_flagged,
            "fl2_flagged": cached_fl2_flagged,
            "fl1_origin": cached_fl1_origin,
            "rh_triggered_at": cached_rh_at.isoformat() if cached_rh_at else None,   # 🩹 held at its stop (recovery hold)
            "rh_hard_stop_pct": getattr(o, 'rh_hard_stop_pct', None),
        })

    return orders_data


_FLOW_RECON_SEEN: set = set()
# 🔇 (DECISION_LOG 823) _FLOW_RECON_SEEN is empty after a restart: an unmatched transfer older than the start by more than this was
# normally already warned about by the run before (hourly NAV read, dashboard polls) → logged once as INFO, not as a warning again
_FLOW_RECON_START_MS = int(time.time() * 1000)
FLOW_RECON_KNOWN_AFTER_MS = 2 * 3_600_000


def live_card_numbers(total, baseline, net_flows):
    """🏦 Pure: (initial, pnl) for the LIVE portfolio card. pnl = equity − fixed baseline − net external flows (deposits +,
    withdrawals −), so a deposit never reads as profit and a withdrawal never as a loss. (None, None) when any input is missing."""
    if total is None or baseline is None or net_flows is None:
        return None, None
    return round(float(baseline), 2), round(float(total) - float(baseline) - float(net_flows), 2)


def live_invested_numbers(baseline, net_flows, pnl):
    """🏦 (318, operator) Pure: (invested, pnl_pct) for the LIVE card — invested = fixed baseline + net deposits (withdrawals
    reduce it), the capital actually put in; P&L % is on that, so a deposit never inflates (or dilutes) the return.
    (None, None) when any input is missing; pct None when invested ≤ 0."""
    if baseline is None or net_flows is None or pnl is None:
        return None, None
    inv = round(float(baseline) + float(net_flows), 2)
    return inv, (round(float(pnl) / inv * 100.0, 2) if inv > 0 else None)


# A transfer is stored only once it is this old: its BNB-swap log row (written seconds after a swap) exists by then, and the lag
# must stay ABOVE every cache age the cursor path reads with (binance_service.LIVE_CARD_TRANSFER_CACHE_S = 60 s; default 600 s) or the cursor could pass an unseen row.
# Stored rows are final: a swap leg whose log row was never written stays counted as a flow (fix = edit live_net_flows_usd).
LIVE_FLOW_SETTLE_MS = 15 * 60 * 1000
# 🏦 (318) /api/balance memo of the live net flows. With the card's 60 s transfer-rows cache (binance_service.LIVE_CARD_TRANSFER_CACHE_S)
# a new transfer is on the card ≤ ~2 min after Binance books it (was ≤ 10 min + 90 s: the Oct-20 +$1,045.08 deposit read as P&L ~10 min). [FLOW_READ] logs only on a change or every 10 min (review).
LIVE_FLOW_MEMO_S = 60


def split_flow_rows(rows, cursor_ms, cutoff_ms):
    """🏦 Pure: external transfer rows [(ts_ms, amount)] → (settled_sum, new_cursor_ms, pending_sum). Rows at or before the cursor
    are already stored (ignored); rows newer than the cursor and no newer than the cutoff are SETTLED (stored once, the cursor
    moves to the newest of them); rows newer than the cutoff are PENDING (counted live, stored on a later read)."""
    cur = int(cursor_ms or 0); settled = pending = 0.0; new_cur = cur
    for ts, amt in rows or []:
        ts = int(ts)
        if ts <= cur:
            continue
        if ts <= cutoff_ms:
            settled += float(amt); new_cur = max(new_cur, ts)
        else:
            pending += float(amt)
    return round(settled, 8), new_cur, round(pending, 8)


async def _live_net_flows(db: AsyncSession, base_at) -> float:
    """🏦 Net deposits (+) / withdrawals (−) since the live baseline = the stored settled sum + the still-pending newest rows.
    Only rows after the cursor are read from Binance (never further back than 89 days — its history limit), so an old deposit
    never falls out of the exchange's window. The store is a compare-and-swap on (baseline, cursor): a read that raced a live
    reset or another poll writes nothing. Raises when the transfer read fails or loses that race (the caller hides the lines)."""
    st = (await db.execute(select(BotState).limit(1))).scalar_one_or_none()
    base_ms = int(base_at.replace(tzinfo=timezone.utc).timestamp() * 1000)
    old = st.live_flows_cursor_ms if st is not None else None
    cursor = int(old) if old else base_ms - 1                        # −1: a transfer at the baseline millisecond still counts
    now_ms = int(time.time() * 1000)
    rows = await _external_flow_rows(db, max(cursor, now_ms - 89 * 86_400_000), max_age_s=LIVE_CARD_TRANSFER_CACHE_S)
    settled, new_cur, pending = split_flow_rows(rows, cursor, now_ms - LIVE_FLOW_SETTLE_MS)
    stored = float(st.live_net_flows_usd or 0.0) if st is not None else 0.0
    if st is not None and new_cur > cursor:
        res = await db.execute(update(BotState).where(
            BotState.id == st.id, BotState.live_baseline_at == base_at,
            BotState.live_flows_cursor_ms.is_(None) if old is None else BotState.live_flows_cursor_ms == old)
            .values(live_net_flows_usd=round(stored + settled, 8), live_flows_cursor_ms=new_cur)
            .execution_options(synchronize_session=False))
        await locked_commit(db)
        if res.rowcount != 1:
            raise RuntimeError("live flows changed under this read — retried next poll")
        stored = round(stored + settled, 8)
        logger.info(f"[BALANCE] 🏦 live flows stored: {settled:+,.2f} → total {stored:+,.2f} (cursor {new_cur})")
    elif st is None:
        stored = settled
    return round(stored + pending, 2)


async def _live_baseline(db: AsyncSession, total_now: float, live_open, open_unrealized=None):
    """🏦 The live account's FIXED starting balance → (usd, taken_at) or (None, None). Read from BotState; when absent it is set
    ONCE here (only when the equity is above $1 — fund the futures wallet first): with no live order yet = today's equity, now; with live orders already on file (a live era that predates this
    column) = back-derived at the first order (equity − closed P&L − open unrealized + open entry fees − flows since then), so
    the card continues that era instead of restarting it. Cleared only by a LIVE full reset (reset_trading).
    🏦 (344) open_unrealized = Binance's unrealized over ALL positions (the same leg total_now carries since 344) — used in the
    back-derivation instead of the DB rows' unrealized so an untracked position's open P&L never lands in the baseline. An
    EXISTING baseline is returned untouched (this only matters for the one-time set)."""
    st = (await db.execute(select(BotState).limit(1))).scalar_one_or_none()
    if st is None:
        return None, None
    if st.live_initial_total_usd is not None and st.live_baseline_at is not None:
        return float(st.live_initial_total_usd), st.live_baseline_at
    era0 = (await db.execute(select(func.min(Order.opened_at)).where(Order.is_paper == False))).scalar()
    if era0 is None:
        base, at = float(total_now), datetime.utcnow()
    else:
        try:
            binance_service.invalidate_flow_caches()                  # one-time derivation: never bake a stale transfer cache in
        except Exception:
            pass
        closed = float((await db.execute(select(func.coalesce(func.sum(Order.pnl), 0)).where(
            and_(Order.status == "CLOSED", Order.is_paper == False)))).scalar() or 0)
        _unrl = float(open_unrealized) if open_unrealized is not None else _open_unrealized_pnl(live_open)
        pnl = closed + _unrl - sum(float(getattr(o, "entry_fee", 0) or 0.0) for o in live_open)
        flows = sum(a2 for _, a2 in await _external_flow_rows(db, int(era0.replace(tzinfo=timezone.utc).timestamp() * 1000)))
        base, at = float(total_now) - pnl - flows, era0
    if not (base > 1.0):                                              # an empty / unfunded wallet is never a baseline — retried next poll
        return None, None
    st.live_initial_total_usd = round(base, 2); st.live_baseline_at = at
    st.live_net_flows_usd = 0.0; st.live_flows_cursor_ms = None       # flows restart at the new baseline
    await locked_commit(db)                                           # the fair write queue, like every other commit here
    logger.info(f"[BALANCE] 🏦 live baseline set: ${base:,.2f} at {at.isoformat()} ({'first live order' if era0 else 'no live orders yet'})")
    return float(st.live_initial_total_usd), at


_LIVE_FLOW_MEMO = {}   # Oct-1: /api/balance live net-flows memo {until: monotonic s, key: baseline iso, value: float | None}

# 🏦 (347) a transfer row is folded into the pre-trade start only once it is this old: above the card's 60 s transfer-rows cache (a row
# the cached read could not see yet never sits below the moved cursor) and above the seconds a BNB-swap log row takes to be written.
LIVE_PRETRADE_FOLD_MIN_AGE_MS = 2 * LIVE_CARD_TRANSFER_CACHE_S * 1000


async def _live_bot_order_exists(db: AsyncSession) -> bool:
    """🏦 (347) True once the BOT has made a live trade. Same split as services/origin_view.order_origin: entry_strategy 'MANUAL'
    (🖐 pop-up, 📥 imports, 📱 auto-recorded app trades) or confidence 'RECOVERED' (an adopted app position) is the operator's, not the
    bot's — those never end the pre-trade window ("the bot started" = its first own fill)."""
    q = select(Order.id).where(and_(
        Order.is_paper == False,
        Order.status.in_(("OPEN", "CLOSED")),                       # a SIGNAL_EXPIRED / aborted maker row never filled — not a trade
        func.upper(func.trim(func.coalesce(Order.entry_strategy, ''))) != 'MANUAL',
        func.upper(func.trim(func.coalesce(Order.confidence, ''))) != 'RECOVERED')).limit(1)
    return (await db.execute(q)).scalar() is not None


async def _live_pretrade_fold(db: AsyncSession, base, base_at, flows):
    """🏦 (347, operator) Until the bot's first live trade every deposit / withdrawal IS the starting balance: net flows since the baseline
    are folded into live_initial_total_usd (P&L and invested are unchanged — base + flows is the same sum, only the split moves).
    → (base, base_at, flows) after the fold; the inputs unchanged when there is nothing to fold (flows None / |flows| < $0.01 / a bot
    trade on file / every row still younger than LIVE_PRETRADE_FOLD_MIN_AGE_MS / lost a race). Reads the transfer rows with the same
    start + max age as _live_net_flows (a cache hit — no extra Binance read). Folded rows are fenced by the cursor (set to the newest
    folded row), so a younger row stays a flow and folds on a later read; a compare-and-swap on (baseline_at, cursor) makes two
    concurrent polls fold once. Writes only when a deposit/withdrawal actually landed before the first bot trade."""
    if flows is None or base is None or base_at is None or abs(float(flows)) < 0.01:
        return base, base_at, flows
    if await _live_bot_order_exists(db):
        return base, base_at, flows
    # populate_existing: _live_net_flows' compare-and-swap (synchronize_session=False) may just have moved the stored flows / cursor in this
    # same session — never fold off the identity map's stale copy
    st = (await db.execute(select(BotState).limit(1).execution_options(populate_existing=True))).scalar_one_or_none()
    if st is None or st.live_baseline_at != base_at:
        return base, base_at, flows
    base_ms = int(base_at.replace(tzinfo=timezone.utc).timestamp() * 1000)
    old = st.live_flows_cursor_ms
    cursor = int(old) if old else base_ms - 1                        # the same cursor _live_net_flows reads from
    now_ms = int(time.time() * 1000)
    rows = await _external_flow_rows(db, max(cursor, now_ms - 89 * 86_400_000), max_age_s=LIVE_CARD_TRANSFER_CACHE_S)
    ripe = [(int(ts), float(a)) for ts, a in rows or [] if cursor < int(ts) <= now_ms - LIVE_PRETRADE_FOLD_MIN_AGE_MS]
    fold = round(float(st.live_net_flows_usd or 0.0) + sum(a for _, a in ripe), 8)     # stored (already ≤ cursor) + ripe rows
    if abs(fold) < 0.01:
        return base, base_at, flows
    new_base = round(float(base) + fold, 2)
    if not (new_base > 1.0):                                          # same floor as _live_baseline: an emptied wallet is never a start
        return base, base_at, flows
    new_at = datetime.utcnow()
    new_cur = max([cursor] + [ts for ts, _ in ripe])                  # never None: a None cursor would restart at new_at and drop young rows
    res = await db.execute(update(BotState).where(
        BotState.id == st.id, BotState.live_baseline_at == base_at,
        BotState.live_flows_cursor_ms.is_(None) if old is None else BotState.live_flows_cursor_ms == old)
        .values(live_initial_total_usd=new_base, live_baseline_at=new_at, live_net_flows_usd=0.0, live_flows_cursor_ms=new_cur)
        .execution_options(synchronize_session=False))
    await locked_commit(db)
    if res.rowcount != 1:                                             # another poll folded / stored first — its numbers win next read
        return base, base_at, flows
    await db.refresh(st)
    logger.info(f"[BALANCE] 🏦 pre-trade deposits folded into the start: ${float(base):,.2f} → ${new_base:,.2f} "
                f"({fold:+,.2f}; no bot trade yet; cursor {new_cur})")
    return new_base, new_at, round(float(flows) - fold, 2)


async def _external_flow_rows(db: AsyncSession, start_ms: int, max_age_s=None):
    """Aug-27 review C1: TRANSFER income includes the bot's OWN BNB-swap legs (USDT leg to
    spot shows as an outflow; the BNB return is another asset, invisible to a USDT filter).
    External flows = TRANSFER rows MINUS rows matching a logged BnbSwapLog within +/-3 min
    (outbound leg ~ swap amount, or the small leftover-USDT return leg). Live only."""
    # 🏦 (318) max_age_s: the live card reads the transfer rows with a 60 s cache (default 10 min for every other caller)
    rows = await (binance_service.get_transfer_rows(start_ms) if max_age_s is None
                  else binance_service.get_transfer_rows(start_ms, max_age_s=max_age_s))
    if not rows:
        return []
    _sw = (await db.execute(
        select(BnbSwapLog.timestamp, BnbSwapLog.amount_usdt, BnbSwapLog.swap_type)
        .where(BnbSwapLog.is_paper == False)
    )).all()
    out = []
    for ts, amt in rows:
        _is_swap_leg = False
        for _st, _samt, _stype in _sw:
            if _st is None or _samt is None:
                continue
            _sms = int(_st.replace(tzinfo=timezone.utc).timestamp() * 1000)
            if abs(ts - _sms) <= 180000:
                _tol = max(2.0, 0.02 * abs(_samt))
                _expected = abs(_samt) if 'sell' in str(_stype).lower() else -abs(_samt)
                if abs(amt - _expected) <= _tol or (0 < amt <= _tol):
                    _is_swap_leg = True
                    break
        if not _is_swap_leg:
            out.append((ts, amt))
    # Aug-27 RECONCILIATION ALARM (operator: "what if we have a bug?") — cross-check every
    # identified external flow against the TRUE external record (capital deposit/withdraw
    # endpoints). A flow matching neither a capital event (amount within $2/2%, time within
    # 48h — spot-side external events precede the futures transfer by minutes to hours) nor
    # the swap log gets a loud [FLOW_UNRECONCILED] warning. LOG-ONLY: classification is
    # unchanged — accounting mistakes must SHOUT, never guess. Fail-open on API error.
    global _FLOW_RECON_SEEN
    try:
        _cap = await binance_service.get_capital_flows(start_ms - 48 * 3600000)
        _FLOW_RECON_SEEN.discard('_recon_fail_warned')  # Sep-7 hygiene: endpoint recovered — re-arm the one-shot failure warning
        if len(_FLOW_RECON_SEEN) > 4000:  # Sep-7 review: arbitrary-order trims re-emit warnings — clear wholesale at a bound never reached in practice (log-only alarm, repeats harmless)
            _FLOW_RECON_SEEN = set()
        for ts, amt in out:
            _matched = False
            for _cts, _camt, _coin in _cap:
                if str(_coin).upper() not in ('USDT', 'USDC', 'BUSD'):
                    continue
                if (amt >= 0) == (_camt >= 0) and abs(abs(amt) - abs(_camt)) <= max(2.0, 0.02 * abs(amt)) and abs(ts - _cts) <= 48 * 3600000:
                    _matched = True
                    break
            if not _matched:
                _key = (ts, round(amt, 2))
                if _key not in _FLOW_RECON_SEEN:  # review: warn ONCE per row, not per dashboard poll
                    _FLOW_RECON_SEEN.add(_key)
                    _known = ts < _FLOW_RECON_START_MS - FLOW_RECON_KNOWN_AFTER_MS
                    logger.log(logging.INFO if _known else logging.WARNING,
                               f"[{'FLOW_KNOWN_TRANSFER' if _known else 'FLOW_UNRECONCILED'}] TRANSFER {amt:+.2f} USDT at {datetime.utcfromtimestamp(ts/1000).isoformat()}Z matches neither a capital deposit/withdrawal nor a logged swap — "
                               + ("older than this start, counted as before (nothing to do)" if _known else
                                  "verify manually (manual swap? internal/P2P funding — those never appear in the capital record — or an unlogged action)"))
    except Exception as _rc_err:
        if '_recon_fail_warned' not in _FLOW_RECON_SEEN:  # review: a permanently-dead alarm must announce itself once
            _FLOW_RECON_SEEN.add('_recon_fail_warned')
            logger.warning(f"[FLOW_RECON] capital cross-check unavailable ({str(_rc_err)[:80]}) — reconciliation alarm inactive")
        logger.debug(f"[FLOW_RECON] capital cross-check unavailable ({str(_rc_err)[:60]})")
    return out


@app.get("/api/track-record")
async def get_track_record(db: AsyncSession = Depends(get_db)):
    """🗄 (DECISION_LOG 436) the track-record status: code version, the last backups, the last daily Binance records (Settings panel + both
    text exports)."""
    from services.track_record import status as _tr_status
    try:
        return await _tr_status(db)
    except Exception as e:
        logger.warning(f"[TRACK_RECORD] status failed: {e}")
        return {"error": str(e)[:200]}


@app.get("/api/pnl-calendar")
async def get_pnl_calendar(tz_offset_min: int = 0, origin: str = None, db: AsyncSession = Depends(get_db)):
    """Daily P&L Calendar (Jun 11, 2026 — Option A: computed live from CLOSED orders;
    paper resets clear it together with the orders table by design — each reset is a
    new rule-regime experiment. In live mode orders are never deleted, so this gives
    full lifetime history natively.

    tz_offset_min: minutes to ADD to UTC to get the operator's local day boundary
    (e.g. UTC-3 -> -180). Day-return % baseline = portfolio value back-walked from the
    current value minus subsequent days' P&L (deposits/withdrawals not modeled).

    origin (🤖 DECISION_LOG 323): ALL · BOT · MANUAL — the calendar of the account as if only that side had traded: the other side's
    P&L is taken out of the realized equity, so every day %, compounded %, balance walk and projection is that side's own."""
    from services.origin_view import norm_origin, origin_keep
    _origin = norm_origin(origin)
    await trading_engine.initialize(db)

    result = await db.execute(
        select(Order.closed_at, Order.pnl, Order.pnl_percentage, Order.entry_strategy, Order.confidence,
               Order.direction, Order.import_source)
        .where(and_(
            Order.status == "CLOSED",
            Order.is_paper == trading_engine.is_paper_mode,
            Order.closed_at.isnot(None),
        ))
    )
    rows = result.all()
    offset = timedelta(minutes=tz_offset_min)
    days: Dict[str, dict] = {}
    pcts_by_day: Dict[str, list] = {}
    # 🎨 (DECISION_LOG 386) realized P&L per UTC hour for the last 8 days — the Total Portfolio Value sparkline's 7D view (hourly points)
    hours: Dict[int, dict] = {}
    trades_by_day: Dict[str, list] = {}   # (386) local close time + pnl — the exact time-weighted day return on a day with a flow
    _hours_from = (datetime.utcnow() - timedelta(days=8)).replace(minute=0, second=0, microsecond=0)   # the client's window starts on this hour
    _origin_out_pnl = 0.0   # (323) realized P&L of the side the view leaves out — removed from the equity below
    for closed_at, pnl, pnl_pct, _es, _conf, _dir, _isrc in rows:
        if not origin_keep(_es, _conf, _origin):
            _origin_out_pnl += (pnl or 0.0)
            continue
        if closed_at >= _hours_from:
            _hk = int(closed_at.replace(minute=0, second=0, microsecond=0, tzinfo=timezone.utc).timestamp() * 1000)
            _he = hours.setdefault(_hk, {"pnl": 0.0, "trades": 0})
            _he["pnl"] += (pnl or 0.0)
            _he["trades"] += 1
        d = (closed_at + offset).date().isoformat()
        trades_by_day.setdefault(d, []).append((closed_at + offset, pnl or 0.0))
        e = days.setdefault(d, {"pnl": 0.0, "trades": 0, "wins": 0})
        _sl = e.setdefault("sleeves", {})                      # 📈 (493) the day's realized P&L per sleeve — the chart's sleeve view
        _sk = _sleeve_label(_es, _dir, _isrc)
        _sl[_sk] = _sl.get(_sk, 0.0) + (pnl or 0.0)
        e["pnl"] += (pnl or 0.0)
        e["trades"] += 1
        if (pnl or 0.0) > 0:
            e["wins"] += 1
        if pnl_pct is not None:
            pcts_by_day.setdefault(d, []).append(pnl_pct)

    portfolio_now = None; total_equity_now = None
    try:
        # REALIZED equity only (review I2): the day-return back-walk pairs closed-P&L
        # deltas with a closed-P&L baseline — including live unrealized here would make
        # every HISTORICAL day's % drift intraday while positions are open.
        _pc = await _portfolio_components(db, fresh=False)
        portfolio_now = _pc["realized_equity"]; total_equity_now = _pc["total_equity"]
    except Exception:
        pass
    portfolio_real = portfolio_now   # (323) the real account — the "Portfolio now" line always shows this
    if _origin != 'ALL':
        if portfolio_now is not None:
            portfolio_now = portfolio_now - _origin_out_pnl
        # review: the live equity also carries the OTHER side's open unrealized P&L — a filtered view projects from its realized
        # equity only (never another side's open trades)
        total_equity_now = portfolio_now
    # Aug-27 PHASE 2 (operator: deposits/withdrawals polluted the day-%): Modified-Dietz
    # day returns. External transfers (Binance income, live only) are bucketed per LOCAL day;
    # each flow joins that day's return base weighted by the fraction of the day it was
    # actually present (deposit at 18:00 -> 25% weight). The equity walks strip net flows so
    # day-start balances stay true. Paper: no flows -> identical to the legacy math.
    flows_by_day = {}
    flow_local_by_day = {}   # (386) local day → [(local time, amount)] — splits a flow day into exact time-weighted segments
    flow_events = []   # (386) [(ts_ms, amount)] — the sparkline's return % strips them and marks them on the line
    if days and trading_engine.is_paper_mode:
        # 🎨 (DECISION_LOG 386) PAPER top-ups: a mid-run Settings edit of paper_balance / paper_bnb_initial_usd moves the paper equity
        # (the seed) without any order — the 10-26 13:50 UTC 2,900 → 10,000 top-up back-walked $7,100 of fake capital into every
        # earlier day. ConfigChangeLog keeps each edit with its time; edits before the first paper order are the starting capital.
        try:
            _p_first = (await db.execute(select(func.min(Order.opened_at)).where(Order.is_paper == True))).scalar()
            if _p_first is not None:
                _cl = (await db.execute(
                    select(ConfigChangeLog.changed_at, ConfigChangeLog.old_value, ConfigChangeLog.new_value)
                    .where(and_(ConfigChangeLog.field.in_(("paper_balance", "paper_bnb_initial_usd")),
                                ConfigChangeLog.changed_at > _p_first))
                    .order_by(ConfigChangeLog.changed_at))).all()
                for _ct, _ov, _nv in _cl:
                    try:
                        _famt = float(_nv) - float(_ov)
                    except (TypeError, ValueError):
                        continue
                    if abs(_famt) < 0.005:
                        continue
                    _fts = int(_ct.replace(tzinfo=timezone.utc).timestamp() * 1000)
                    flow_events.append((_fts, _famt))
                    _flocal = _ct + offset
                    flow_local_by_day.setdefault(_flocal.date().isoformat(), []).append((_flocal, _famt))
                    _day_end = datetime.combine(_flocal.date(), datetime.max.time())
                    _frac = max(0.0, min(1.0, (_day_end - _flocal).total_seconds() / 86400.0))
                    flows_by_day.setdefault(_flocal.date().isoformat(), []).append((_famt, _frac))
            # 🧾 (486 review) a paper FUND EXPENSE lowers the paper equity without an order: a flow out (as a top-up is a flow in),
            # else every earlier day's start-of-day equity is back-walked $X short and its day % reads inflated
            for _ct, _famt in (await db.execute(select(FundExpense.created_at, FundExpense.amount).where(
                    FundExpense.is_paper == True).order_by(FundExpense.created_at))).all():
                if _ct is None or not _famt:
                    continue
                _famt = -abs(float(_famt))
                flow_events.append((int(_ct.replace(tzinfo=timezone.utc).timestamp() * 1000), _famt))
                _flocal = _ct + offset
                flow_local_by_day.setdefault(_flocal.date().isoformat(), []).append((_flocal, _famt))
                _day_end = datetime.combine(_flocal.date(), datetime.max.time())
                _frac = max(0.0, min(1.0, (_day_end - _flocal).total_seconds() / 86400.0))
                flows_by_day.setdefault(_flocal.date().isoformat(), []).append((_famt, _frac))
        except Exception as _pf_err:
            logger.warning(f"[PNL_CAL] paper top-up read failed ({str(_pf_err)[:60]}) - paper day percentages stay flow-blind")
            flows_by_day = {}; flow_events = []; flow_local_by_day = {}
    if days and not trading_engine.is_paper_mode:
        try:
            _fd_start = int((datetime.fromisoformat(sorted(days.keys())[0]) - offset - timedelta(days=1)).replace(tzinfo=timezone.utc).timestamp() * 1000)
            # Aug-27 (operator-caught): same era rule as the headline — pre-first-order funding
            # is initial capital, not a day flow (it inflated the Aug-26 Dietz base otherwise).
            _era_row_c = (await db.execute(
                select(func.min(Order.opened_at)).where(Order.is_paper == trading_engine.is_paper_mode)
            )).scalar()
            if _era_row_c is not None:
                _fd_start = max(_fd_start, int(_era_row_c.replace(tzinfo=timezone.utc).timestamp() * 1000))
            for _fts, _famt in await _external_flow_rows(db, _fd_start):
                flow_events.append((int(_fts), float(_famt)))
                _flocal = datetime.utcfromtimestamp(_fts / 1000) + offset
                flow_local_by_day.setdefault(_flocal.date().isoformat(), []).append((_flocal, float(_famt)))
                _fday = _flocal.date().isoformat()
                _day_end = datetime.combine(_flocal.date(), datetime.max.time())
                _frac = max(0.0, min(1.0, (_day_end - _flocal).total_seconds() / 86400.0))
                flows_by_day.setdefault(_fday, []).append((_famt, _frac))
        except Exception as _fl_err:
            logger.warning(f"[PNL_CAL] transfer fetch failed ({str(_fl_err)[:60]}) - day percentages fall back to flow-blind")
            flows_by_day = {}; flow_events = []; flow_local_by_day = {}
    day_growth = {}   # (386) unrounded day growth factor (flows stripped) — the EOM month rate chains these
    if portfolio_now is not None:
        running = portfolio_now
        _all_iso = sorted(set(list(days.keys()) + list(flows_by_day.keys())), reverse=True)
        for d in _all_iso:
            e = days.get(d)
            _dflows = flows_by_day.get(d, [])
            _dnet = sum(a_ for a_, _ in _dflows)
            _pnl = e["pnl"] if e else 0.0
            start = running - _pnl - _dnet
            if e:
                _base = start + sum(a_ * f_ for a_, f_ in _dflows)
                _g = (1.0 + _pnl / _base) if _base > 0 else None
                _fl_t = flow_local_by_day.get(d)
                if _fl_t and _g is not None:
                    # 🎨 (386) a day WITH a flow: exact time-weighted return — split at each flow time (a top-up after the day's losses
                    # must not dilute them; Modified-Dietz only approximates that). Same-instant ties: the trade first.
                    _ev = sorted([(t_, 1, a_) for t_, a_ in _fl_t] + [(t_, 0, p_) for t_, p_ in trades_by_day.get(d, [])],
                                 key=lambda z: (z[0], z[1]))
                    _eq = start; _sb = start; _g = 1.0
                    for _t, _kind, _a in _ev:
                        if _kind == 1:
                            if _sb > 0:
                                _g *= _eq / _sb
                            _eq += _a; _sb = _eq
                        else:
                            _eq += _a
                    _g = (_g * _eq / _sb) if _sb > 0 else None
                day_growth[d] = _g if (_g is not None and _g > 0) else None   # a wiped-out day never flips the month chain's sign
                e["day_return_pct"] = round((_g - 1.0) * 100.0, 2) if _g is not None else None
                # 📈 (DECISION_LOG 493) the daily-compound chart chains the UNROUNDED growth (a 2-decimal % drifts over a batch) and
                # reads a sleeve's day return as its day P&L ÷ this start-of-day base (Modified-Dietz: flows weighted by time present)
                e["g"] = round(_g, 10) if _g is not None else None
                e["base"] = round(_base, 2) if _base > 0 else None
            running = start

    for e in days.values():
        e["pnl"] = round(e["pnl"], 2)
        e["wr"] = round(100.0 * e["wins"] / e["trades"], 0) if e["trades"] else 0.0
        if "sleeves" in e:
            e["sleeves"] = {k: round(v, 4) for k, v in e["sleeves"].items()}
    # 📈 (DECISION_LOG 493) the daily-compound chart's frame: the batch's first local day (first order of this mode — every
    # calendar day from it counts, 0 % on a day with no close) and the settings changes in the batch, per local day (markers)
    batch_start_day = None; config_marks = []
    try:
        _era0 = (await db.execute(select(func.min(Order.opened_at)).where(Order.is_paper == trading_engine.is_paper_mode))).scalar()
        if _era0 is not None:
            batch_start_day = (_era0 + offset).date().isoformat()
            _cm = {}
            for _ct, _fld in (await db.execute(select(ConfigChangeLog.changed_at, ConfigChangeLog.field)
                                               .where(ConfigChangeLog.changed_at >= _era0)
                                               .order_by(ConfigChangeLog.changed_at))).all():
                if _ct is None or not _fld or _fld in ("paper_balance", "paper_bnb_initial_usd"):   # top-ups are flows, not settings (review)
                    continue
                _lst = _cm.setdefault((_ct + offset).date().isoformat(), [])
                if _fld not in _lst:
                    _lst.append(_fld)
            config_marks = [{"day": k, "fields": v} for k, v in sorted(_cm.items())]
    except Exception as _dcm_err:
        logger.warning(f"[PNL_CAL] daily-compound frame read failed ({str(_dcm_err)[:60]})")

    # ── EOM Projection Revisions (Aug-4, operator design): back-compute, for every day of
    # the CURRENT month, what the fixed-date EOM projection said at that day's close —
    # balance_at_day × (1 + month-to-that-day DCR)^(days left). The revision SERIES (not the
    # level) is the improvement signal: rising = beating the model's own expectations.
    # Fully derived from closed orders — no snapshots, retroactive from day one. avg7 =
    # rolling 7-day avg P&L%/trade (the leverage-invariant house ruler) as the honesty twin:
    # projections rising while avg7 falls = sizing/streak illusion. SHIP_MARKS: append a
    # (date,label) on each major mechanism ship — era ticks on the sparkline.
    revisions = []; avg7 = []
    revisions_by_month = {}; avg7_by_month = {}; month_final = {}
    _SHIP_MARKS = [("2026-08-03", "lock+LIQ2+chase2.5"), ("2026-08-04", "gates+floor $2M")]
    if portfolio_now is not None and days:
        from calendar import monthrange as _mr
        _today_l = (datetime.utcnow() + offset).date()
        _all_keys = sorted(days.keys())
        _first_day = datetime.fromisoformat(min(_all_keys + sorted(flows_by_day.keys()))).date()  # review M1: pad-day flows must be re-added by the walk
        # walk chronologically from the balance BEFORE all recorded trades (realized equity
        # incl. BNB — same ruler as the operator's $3,000 start; operator-required Aug-4)
        _cur = portfolio_now - sum(days[k]["pnl"] for k in _all_keys) - sum(a_ for fl in flows_by_day.values() for a_, _ in fl)
        _d = _first_day.replace(day=1)
        _m_active = 0; _m_key = None; _m_total = 0.0
        while _d <= _today_l:
            _iso = _d.isoformat()
            _mk = _iso[:7]
            if _mk != _m_key:
                _m_key = _mk; _m_active = 0; _m_total = 0.0; _m_g = 1.0
                _m_bal0 = _cur
                _m_first = _d.replace(day=1)
                _m_ld = _mr(_d.year, _d.month)[1]
                revisions_by_month.setdefault(_mk, []); avg7_by_month.setdefault(_mk, [])
            _e = days.get(_iso)
            _cur += sum(a_ for a_, _ in flows_by_day.get(_iso, []))  # Aug-27: flows move balances, not P&L
            if _e:
                _cur += _e["pnl"]; _m_total += _e["pnl"]
                if day_growth.get(_iso) is not None:
                    _m_g *= day_growth[_iso]   # (386) flow-stripped growth: a deposit / top-up is never "return"
                if _e.get("trades", 0) > 0:
                    _m_active += 1
            # same >=4-active-days noise floor as the MTD row, applied per month
            if _m_active >= 4:
                _elapsed = (_d - max(_m_first, _first_day)).days + 1   # from the batch start: days before it never ran (a mid-month start read a diluted rate, operator 11-01)
                # (386) the month's rate from the chained flow-stripped day growth — identical to (_cur / _m_bal0) on a month with
                # no flows; with a deposit / paper top-up the old ratio read the new capital as compound return (deep review: a
                # 2,900 → 10,000 top-up showed 4.72 %/day)
                _dcr = (_m_g ** (1.0 / _elapsed) - 1.0) if _m_g > 0 else 0.0
                _left = _m_ld - _d.day
                revisions_by_month[_mk].append({"date": _iso, "proj": round(_cur * ((1.0 + _dcr) ** _left), 2),
                                                "bal": round(_cur, 2), "dcr": round(_dcr * 100, 4), "days_left": _left,
                                                "_dcr_raw": _dcr})
                _w = []
                for _b in range(7):
                    _w += pcts_by_day.get((_d - timedelta(days=_b)).isoformat(), [])
                avg7_by_month[_mk].append({"date": _iso, "avg_pct": round(sum(_w) / len(_w), 4) if _w else None, "n": len(_w)})
            # month closes on its last calendar day → freeze the settlement record
            if _d.day == _m_ld:
                month_final[_mk] = {"total": round(_m_total, 2), "closing_bal": round(_cur, 2),
                                    "active_days": _m_active,
                                    "label": _d.strftime("%b ") + str(_m_ld)}
            _d += timedelta(days=1)
        # legacy aliases = CURRENT month (the MTD row + exports read these; unchanged contract)
        _cur_mk = _today_l.isoformat()[:7]
        revisions = revisions_by_month.get(_cur_mk, [])
        avg7 = avg7_by_month.get(_cur_mk, [])
    return {"days": days, "portfolio_now": round(portfolio_now, 2) if portfolio_now is not None else None,
            "batch_start_day": batch_start_day, "config_marks": config_marks,   # 📈 (493) the daily-compound chart
            # ⏱ (831) the bot's running time, the exponent of the performance table's Daily Compound Return: every %/day on the page divides by it
            "runtime_days": trading_engine.get_runtime_seconds() / 86400.0, "runtime_as_of_ms": int(datetime.utcnow().replace(tzinfo=timezone.utc).timestamp() * 1000),
            "portfolio_real": round(portfolio_real, 2) if portfolio_real is not None else None,
            "origin": _origin, "origin_out_pnl": round(_origin_out_pnl, 2),
            # 🎨 (386) sparkline inputs: hourly realized P&L (UTC hour start ms, last 8 days), external flows / paper top-ups, and the
            # equity incl. open P&L (= portfolio_now on a filtered origin view) for the hollow "now" dot
            "hours": [{"t": k, "pnl": round(v["pnl"], 2), "trades": v["trades"]} for k, v in sorted(hours.items())],
            "flows": [{"t": t, "amount": round(a, 2)} for t, a in sorted(flow_events)],
            "total_now": round(float(total_equity_now), 2) if total_equity_now is not None else None,
            "revisions": revisions, "avg7": avg7, "ship_marks": _SHIP_MARKS,
            # Aug-22 (operator caught MTD→EOM $2,790/$3,462 vs $4k+ on every other row): the other period rows
            # compound from LIVE TOTAL equity (incl. open unrealized); this cell compounded the month's rate from
            # REALIZED equity, so a few hundred $ of open sleeve P&L made the row read as broken. Rate stays the
            # month's realized DCR (history untouched); the headline projection now uses the same base as the table.
            "eom_now": ({"dcr": revisions[-1]["dcr"], "days_left": revisions[-1]["days_left"],
                         "proj_total": round(float(total_equity_now) * ((1.0 + revisions[-1]["_dcr_raw"]) ** revisions[-1]["days_left"]), 2),
                         "proj_realized": revisions[-1]["proj"], "total_equity": round(float(total_equity_now), 2)}
                        if (revisions and total_equity_now is not None) else None),
            "revisions_by_month": revisions_by_month, "avg7_by_month": avg7_by_month,
            "month_final": month_final,
            "eom_label": (datetime.utcnow() + offset).strftime("%b ") + str(__import__("calendar").monthrange((datetime.utcnow()+offset).year,(datetime.utcnow()+offset).month)[1])}


@app.get("/api/orders/closed/sig")
async def get_closed_orders_sig(db: AsyncSession = Depends(get_db)):
    """⚡ Oct-5 refresh fix 2 (DECISION_LOG 212): a two-number "has anything closed?" probe for the dashboard's 10-s tick —
    the full closed list (100 rows × ~40 fields) + the analytics refresh now load only when this changes."""
    await trading_engine.initialize(db)
    _w = and_(Order.status == "CLOSED", Order.is_paper == trading_engine.is_paper_mode)
    n = (await db.execute(select(func.count(Order.id)).where(_w))).scalar() or 0
    last = (await db.execute(select(Order.id, Order.closed_at).where(_w).order_by(desc(Order.closed_at)).limit(1))).first()
    return {"sig": f"{trading_engine.is_paper_mode}|{n}|{last[0] if last else ''}|{last[1].isoformat() if last and last[1] else ''}"}


@app.get("/api/orders/closed")
async def get_closed_orders(db: AsyncSession = Depends(get_db)):
    """Get all closed orders"""
    await trading_engine.initialize(db)

    result = await db.execute(
        select(Order)
        .where(and_(Order.status == "CLOSED", Order.is_paper == trading_engine.is_paper_mode))
        .order_by(desc(Order.closed_at))
        .limit(100)
    )
    orders = result.scalars().all()
    
    orders_data = []
    for o in orders:
        duration_seconds = (o.closed_at - o.opened_at).total_seconds() if o.closed_at else 0
        hours = int(duration_seconds // 3600)
        minutes = int((duration_seconds % 3600) // 60)
        seconds = int(duration_seconds % 60)
        
        orders_data.append({
            "id": o.id,
            "pair": o.pair,
            "entry_pair_alpha": getattr(o, 'entry_pair_alpha', None),   # 🅰️ (DECISION_LOG 466) α mark: Binance Alpha tag AT ENTRY
            "direction": o.direction,
            "confidence": o.confidence,
            "investment": round(o.investment, 2),
            "leverage": o.leverage,
            "notional_value": round(o.notional_value, 2),
            "cell_multiplier": getattr(o, 'cell_multiplier', None),
            "cell_lev_multiplier": getattr(o, 'cell_lev_multiplier', None),
            "cell_multiplier_source": getattr(o, 'cell_multiplier_source', None),
            "adx_surge_open": bool(getattr(o, 'adx_surge_open', False) or False),   # ⚡ Sep-28 badge source
            "entry_btc_ema50_100_gap_pct": getattr(o, 'entry_btc_ema50_100_gap_pct', None), "entry_eth_5m_ret1_pct": getattr(o, 'entry_eth_5m_ret1_pct', None),   # 🧭 Sep-29 zone stamps
            "entry_btc_1d_ret_pct": getattr(o, 'entry_btc_1d_ret_pct', None), "entry_pair_1h_ema20_200_gap_pct": getattr(o, 'entry_pair_1h_ema20_200_gap_pct', None),
            "entry_pair_1d_ndi": getattr(o, 'entry_pair_1d_ndi', None), "entry_btc_4h_ema50_200_gap_pct": getattr(o, 'entry_btc_4h_ema50_200_gap_pct', None),   # 🪤 Sep-29 fade laggard readings
            "manual_exit_mode": getattr(o, 'manual_exit_mode', None), "manual_note": getattr(o, 'manual_note', None),   # 🖐 Sep-29 MANUAL sleeve
            "manual_emergency_stop_pct": getattr(o, 'manual_emergency_stop_pct', None), "manual_block_bot": bool(getattr(o, 'manual_block_bot', False) or False),   # 🖐 / ⛔ (343)
            "entry_frenzy_willy_trigger": getattr(o, 'entry_frenzy_willy_trigger', None),   # 🎲 Oct-8 (251): FRENZY_WILLY entry A / B (closed orders: the A / B split)
            "frenzy_lite_tp_used": getattr(o, 'frenzy_lite_tp_used', None), "lite_c_zone": getattr(o, 'lite_c_zone', None),   # 🎯 (301) LITE C stored TP / zone
            "entry_frenzy_willy_wait_bars": getattr(o, 'entry_frenzy_willy_wait_bars', None), "entry_vol_mcap_ratio": getattr(o, 'entry_vol_mcap_ratio', None),   # 🟥🔄 (251)
            "entry_frenzy_willy_nomiss": getattr(o, 'entry_frenzy_willy_nomiss', None),   # 🧭 (350) R_NOMISS entry A
            "frenzy_willy_tp_target_pct": getattr(o, 'frenzy_willy_tp_target_pct', None), "entry_frenzy_willy_spike_high": getattr(o, 'entry_frenzy_willy_spike_high', None), "frenzy_willy_runner_k": getattr(o, 'frenzy_willy_runner_k', None), "distribution_trail_k": getattr(o, 'distribution_trail_k', None),   # 🎲² (356) WILLY exit V2: the row's own TP / spike high · 🪢 (792) DIST trail k
            "flip_fan_tp_pct": getattr(o, 'flip_fan_tp_pct', None),   # 🎯 (563) FAN flip fixed TP (NULL = the trail)
            **{_k: getattr(o, _k, None) for _k in DEPTH_CAP_ORDER_FIELDS},   # 📖📊 (584) capacity at entry (the 📖 badge)
            "size_adopted_at": (o.size_adopted_at.isoformat() if getattr(o, 'size_adopted_at', None) else None),   # 📐 (572) size from Binance
            "size_adopted_from_qty": getattr(o, 'size_adopted_from_qty', None),
            "partial_realized_pnl_usd": getattr(o, 'partial_realized_pnl_usd', None), "partial_fee_usd": getattr(o, 'partial_fee_usd', None),   # 💥 (574)
            "partial_closed_qty": getattr(o, 'partial_closed_qty', None), "liquidated_qty": getattr(o, 'liquidated_qty', None),
            "partial_unpriced_qty": getattr(o, 'partial_unpriced_qty', None), "partial_close_note": getattr(o, 'partial_close_note', None),
            "willy_floor_armed_at": (o.willy_floor_armed_at.isoformat() if getattr(o, 'willy_floor_armed_at', None) else None),   # historical (V2 floor, removed DL 358)
            "exit_override_at": (o.exit_override_at.isoformat() if getattr(o, 'exit_override_at', None) else None),   # ✎ Oct-2 operator exit override
            # ➕ (DECISION_LOG 324) size added by the operator (the row's qty / avg entry / invested already include it)
            "manual_add_count": getattr(o, 'manual_add_count', None), "manual_add_investment": getattr(o, 'manual_add_investment', None),
            "manual_added_at": (o.manual_added_at.isoformat() if getattr(o, 'manual_added_at', None) else None),
            "imported_at": (o.imported_at.isoformat() if getattr(o, 'imported_at', None) else None), "import_source": getattr(o, 'import_source', None),   # 📥 (328) badge
            "manual_block_reason": getattr(o, 'manual_block_reason', None), "manual_setup_rating": getattr(o, 'manual_setup_rating', None), "manual_setup_side": getattr(o, 'manual_setup_side', None),
            "manual_pair_rsi": getattr(o, 'manual_pair_rsi', None), "manual_pair_adx": getattr(o, 'manual_pair_adx', None),
            "pattern_cell_source": getattr(o, 'pattern_cell_source', None),
            "pattern_fixed_tp_pct": getattr(o, 'pattern_fixed_tp_pct', None),
            "pattern_fixed_sl_pct": getattr(o, 'pattern_fixed_sl_pct', None),
            "quantity": o.quantity,
            "entry_price": o.entry_price,
            "exit_price": o.exit_price,
            "entry_fee": round(o.entry_fee, 4),
            "exit_fee": round(o.exit_fee or 0, 4),
            "total_fee": round(o.total_fee or 0, 4),
            # 💸 (2026-11-21) funding paid (−) / received (+) while open; funding_in_pnl True = already inside pnl (NULL on rows before DL 539)
            "funding_usd": (round(float(o.funding_fee_usd), 4) if getattr(o, 'funding_fee_usd', None) is not None else None),
            "funding_in_pnl": getattr(o, 'funding_in_pnl', None),
            # 💸 (613) funding as % of the SAME base as pnl_percentage (entry × (quantity + partial_closed_qty)) → the two % add up
            # only where the funding is INSIDE pnl_percentage (rows from DL 539) — older rows keep the $ alone
            "funding_pct": (_funding_pct_of(getattr(o, 'funding_fee_usd', None), o.entry_price, o.quantity, getattr(o, 'partial_closed_qty', None))
                            if getattr(o, 'funding_in_pnl', None) else None),
            "pnl": round(o.pnl or 0, 2),
            "pnl_percentage": round(o.pnl_percentage or 0, 2),
            "peak_pnl": round(o.peak_pnl or 0, 2),
            # 📉 Worst P&L % (operator 2026-10-24) — never above the booked close (a reconcile / external close can skip the trough update)
            "trough_pnl": (round(min(o.trough_pnl, o.pnl_percentage if o.pnl_percentage is not None else o.trough_pnl), 2)
                           if o.trough_pnl is not None else None),
            "close_reason": o.close_reason,
            "duration": f"{hours:02d}:{minutes:02d}:{seconds:02d}",
            "opened_at": o.opened_at.isoformat(),
            "closed_at": o.closed_at.isoformat() if o.closed_at else None,
            "tp_level": o.current_tp_level or 1,
            **_compute_be_level(o),
            "entry_order_type": getattr(o, 'entry_order_type', None) or "TAKER",
            "exit_order_type": getattr(o, 'exit_order_type', None) or "TAKER",
            "exit_slippage_pct": o.exit_slippage_pct,
            "post_exit_peak_minutes": o.post_exit_peak_minutes,
            "post_exit_trough_minutes": o.post_exit_trough_minutes,
            "post_exit_final_pnl": o.post_exit_final_pnl,
            "post_exit_signal_lost_minutes": o.post_exit_signal_lost_minutes,
            "entry_quality_score": o.entry_quality_score,
            "entry_btc_regime": o.entry_btc_regime,
            "exit_btc_regime": o.exit_btc_regime,
            "entry_strategy": getattr(o, 'entry_strategy', None),  # Jun 22: Strategy column in Closed Orders table
            "encore_atr1h": getattr(o, 'encore_atr1h', None),      # 🔁💰 (797) the ENC-L badge hover's "ATR(1h) last read" on closed rows
            # Jul 29: door-membership badge fields (display-only — RSICEIL band / DB-UP band / PVR tier)
            "entry_rsi": getattr(o, 'entry_rsi', None),
            "entry_btc_1h_slope": getattr(o, 'entry_btc_1h_slope', None),
            "entry_pair_volume_ratio": getattr(o, 'entry_pair_volume_ratio', None),
            "entry_btc_rsi": getattr(o, 'entry_btc_rsi', None),  # Aug-18: G51 band badges
            "entry_btc_adx": getattr(o, 'entry_btc_adx', None),
        })

    return orders_data


@app.get("/api/orders/export.csv")
async def export_orders_csv(db: AsyncSession = Depends(get_db)):
    """Export ALL orders (CLOSED + SIGNAL_EXPIRED) for current paper/live mode as CSV.

    No row limit. Includes every column on the Order model so downstream analysis
    (Winner Exit / BE Layer counterfactuals, cross-sample re-binning, Aborted
    distribution analysis) can run from a single download.
    """
    import csv
    import io

    await trading_engine.initialize(db)

    # May 7: invalidate any session-cached state so we read the latest committed
    # rows from disk. Without this, the export was occasionally missing trades
    # closed in the brief window between trading_engine.initialize() and this
    # query — the session's transaction snapshot pre-dated those commits.
    await locked_commit(db)
    db.expunge_all()

    result = await db.execute(
        select(Order)
        .where(and_(
            Order.status.in_(["CLOSED", "SIGNAL_EXPIRED"]),
            Order.is_paper == trading_engine.is_paper_mode,
        ))
        .order_by(desc(Order.opened_at))
    )
    orders = result.scalars().all()

    # Use Order's table column order as the canonical schema — futureproof against
    # new columns being added (no need to update this endpoint).
    column_names = [c.name for c in Order.__table__.columns]

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(column_names)

    for o in orders:
        row = []
        for col in column_names:
            val = getattr(o, col, None)
            if isinstance(val, datetime):
                row.append(val.isoformat())
            elif val is None:
                row.append("")
            else:
                row.append(val)
        writer.writerow(row)

    buffer.seek(0)
    mode = "paper" if trading_engine.is_paper_mode else "live"
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"scalpars_orders_{mode}_{timestamp}.csv"

    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            # May 7: prevent browser/proxy from serving cached CSV when
            # operator clicks Export multiple times in a session.
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


# 📒 (DECISION_LOG 455 / 456 / 457) accountant export — LIVE: rebuilt from Binance's own fills / fees / funding (services.accounting_export.
# build_live, read-only, a background job: reading every fill can take longer than a request may) · PAPER: the paper rows, a check marked NOT
# for accounting. Dates are Argentina days (UTC-3), ?start= / ?end= YYYY-MM-DD, end inclusive. + the monthly statements (built on day 2 of
# the next month, stored for good): list + download.
_ACCOUNTING_LOCK = asyncio.Lock()   # one Binance-reading export at a time (manual job or the monthly statement — never stacked on the IP budget)
_ACCOUNTING_JOBS: Dict[str, dict] = {}
_ACCOUNTING_TASKS: set = set()      # strong references: a running export task is never garbage-collected mid-run
_XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _art_day_utc(day: str, end: bool = False) -> datetime:
    """'YYYY-MM-DD' (Argentina day) → its first (or last) instant as naive UTC."""
    from services.accounting_export import ART
    d = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=ART)
    if end:
        d = d + timedelta(days=1) - timedelta(microseconds=1)
    return d.astimezone(timezone.utc).replace(tzinfo=None)


async def _accounting_period(db: AsyncSession, start: Optional[str], end: Optional[str], paper: bool):
    from services.accounting_export import ART, INCOME_HORIZON_MS
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    try:
        if start:
            lo = _art_day_utc(start)
        elif paper:
            first = (await db.execute(select(func.min(Order.opened_at)).where(and_(Order.is_paper == True, Order.status == "CLOSED")))).scalar()  # noqa: E712
            if first is None:
                raise HTTPException(status_code=404, detail="No closed paper trades yet — nothing to export.")
            a = first.replace(tzinfo=timezone.utc).astimezone(ART)
            lo = _art_day_utc(f"{a:%Y-%m}-01")
        else:   # live: the first whole Argentina month Binance still holds (~3 months)
            h = (now - timedelta(milliseconds=INCOME_HORIZON_MS)).replace(tzinfo=timezone.utc).astimezone(ART)
            nxt = (h.replace(day=1) + timedelta(days=32)).replace(day=1)
            lo = _art_day_utc(f"{nxt:%Y-%m-%d}")
        hi = _art_day_utc(end, end=True) if end else now
    except ValueError:
        raise HTTPException(status_code=400, detail="start / end must be YYYY-MM-DD")
    if not paper and lo < now - timedelta(milliseconds=INCOME_HORIZON_MS):
        raise HTTPException(status_code=400, detail="Binance keeps about 3 months of futures history — for older months use the "
                                                    "Monthly statements list (each month is stored when it closes).")
    if hi < lo:
        raise HTTPException(status_code=400, detail="the To date is before the From date")
    to_ms = lambda d: int(d.replace(tzinfo=timezone.utc).timestamp() * 1000)   # noqa: E731
    return to_ms(lo), to_ms(hi)


def _accounting_headers(name: str) -> dict:
    return {"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"}


def _accounting_job_gc():
    cut = time.time() - 3600
    for k in [k for k, v in _ACCOUNTING_JOBS.items() if v["t"] < cut]:
        _ACCOUNTING_JOBS.pop(k, None)


@app.post("/api/accounting/prepare")
async def accounting_prepare(start: Optional[str] = None, end: Optional[str] = None, mode: Optional[str] = None, db: AsyncSession = Depends(get_db)):
    """→ {job}: poll /api/accounting/job/{job}, then download /api/accounting/job/{job}/file. mode omitted = the bot's current mode
    (DECISION_LOG 458, operator: "in live we should download live and in paper paper"); ?mode=live|paper still forces one (scripts)."""
    from services import accounting_export as _AE
    _m = (mode or "").strip().lower()
    if _m not in ("", "live", "paper"):
        raise HTTPException(status_code=400, detail="mode must be live or paper")
    paper = (_m == "paper") if _m else bool(trading_engine.is_paper_mode)
    lo_ms, hi_ms = await _accounting_period(db, start, end, paper)
    _accounting_job_gc()
    job = _secrets.token_hex(8)
    f = lambda ms: _AE.fmt_dt(ms)[:10]   # noqa: E731
    if paper:
        lo, hi = (datetime.fromtimestamp(x / 1000, tz=timezone.utc).replace(tzinfo=None) for x in (lo_ms, hi_ms))
        rows = (await db.execute(select(Order).where(and_(Order.is_paper == True, Order.status == "CLOSED",  # noqa: E712
                                                          Order.closed_at >= lo, Order.closed_at <= hi)).order_by(Order.closed_at))).scalars().all()
        _ACCOUNTING_JOBS[job] = dict(t=time.time(), state="ready", detail="", data=_AE.build_paper(rows, lo_ms, hi_ms),
                                     name=f"scalpars_PAPER_check_{f(lo_ms)}_{f(hi_ms)}.xlsx")
        return {"job": job}
    if get_ban_status().get("banned"):
        raise HTTPException(status_code=503, detail="Binance rate limit active — try again in a few minutes")
    if _ACCOUNTING_LOCK.locked():
        raise HTTPException(status_code=503, detail="An accounting file is already being prepared — try again in a minute.")
    look = await _AE.leverage_lookup_for(db, lo_ms, hi_ms)
    _ACCOUNTING_JOBS[job] = dict(t=time.time(), state="running", detail="Reading Binance…", data=None,
                                 name=f"scalpars_accounting_{f(lo_ms)}_{f(hi_ms)}.xlsx")

    async def _run():
        async with _ACCOUNTING_LOCK:
            try:
                data, _st = await _AE.build_live(lo_ms, hi_ms, look)
                _ACCOUNTING_JOBS.get(job, {}).update(state="ready", data=data, detail="")
            except Exception as e:
                binance_service._detect_ban(e)          # a 418 from these reads sets the shared ban like every other Binance error
                logger.warning(f"[ACCOUNTING_EXPORT] failed: {e}")
                _ACCOUNTING_JOBS.get(job, {}).update(state="error", detail=f"{str(e)[:200]} — try again in a few minutes.")
    _t = asyncio.create_task(_run())
    _ACCOUNTING_TASKS.add(_t)
    _t.add_done_callback(_ACCOUNTING_TASKS.discard)
    return {"job": job}


@app.get("/api/accounting/job/{job}")
async def accounting_job(job: str):
    j = _ACCOUNTING_JOBS.get(job)
    if j is None:
        raise HTTPException(status_code=404, detail="This export expired — click again.")
    return {"state": j["state"], "detail": j["detail"], "name": j["name"]}


@app.get("/api/accounting/job/{job}/file")
async def accounting_job_file(job: str):
    j = _ACCOUNTING_JOBS.get(job)
    if j is None or j["state"] != "ready":
        raise HTTPException(status_code=404, detail="This export is not ready (or expired) — click again.")
    return StreamingResponse(iter([j["data"]]), media_type=_XLSX, headers=_accounting_headers(j["name"]))


@app.get("/api/accounting/statements")
async def accounting_statements(db: AsyncSession = Depends(get_db)):
    """the stored monthly statements, newest first (no file bytes)."""
    from models import AccountingStatement
    from services.accounting_export import statement_name
    rows = (await db.execute(select(AccountingStatement.month, AccountingStatement.status, AccountingStatement.trades,
                                    AccountingStatement.net_pnl, AccountingStatement.size, AccountingStatement.built_at,
                                    AccountingStatement.error, AccountingStatement.attempts)
                             .order_by(AccountingStatement.month.desc()))).all()
    from services.accounting_export import due_months
    due = set(due_months(datetime.now(timezone.utc).replace(tzinfo=None)))
    return {"statements": [dict(month=m, status=st, trades=tr, net=nt, size=sz, built_at=(b.isoformat() if b else None), error=er,
                                attempts=at, name=statement_name(m), retrying=(st == "ERROR" and m in due))
                           for m, st, tr, nt, sz, b, er, at in rows]}


@app.get("/api/accounting/statements/{month}.xlsx")
async def accounting_statement_file(month: str, db: AsyncSession = Depends(get_db)):
    from models import AccountingStatement
    from services.accounting_export import statement_name
    if not re.fullmatch(r"\d{4}-\d{2}", month):
        raise HTTPException(status_code=400, detail="month must be YYYY-MM")
    row = (await db.execute(select(AccountingStatement).where(AccountingStatement.month == month))).scalars().first()
    if row is None or not row.xlsx:
        raise HTTPException(status_code=404, detail=f"No stored statement for {month}.")
    return StreamingResponse(iter([row.xlsx]), media_type=_XLSX, headers=_accounting_headers(statement_name(month)))



# 🧷 (DECISION_LOG 383) the ML_MATCHED rows of the Decisions CSV (one per ml_matched_refusals row): t = the refusal (ms), price / conf in the shared
# columns, everything else in mr_* columns (mr_entry_fields = the JSON entry_* snapshot). Read by scripts/scout_ml_matched_refusals.py.
ML_MATCHED_EXPORT_DAYS = 30
# 🏦 (DECISION_LOG 436) EXCHANGE_DAY rows (xd_ + the ExchangeDay column name) and BACKUP rows (bk_*) in the decisions export
TRACK_RECORD_EXPORT_COLS = ["xd_day", "xd_snap_at_ms", "xd_wallet_usdt", "xd_margin_balance_usdt", "xd_unrealized_usdt", "xd_bnb_total",
                            "xd_inc_realized", "xd_inc_commission", "xd_inc_funding", "xd_inc_transfer", "xd_inc_other", "xd_inc_rows",
                            "xd_inc_est_rows", "xd_bot_gross", "xd_bot_fees", "xd_bot_funding", "xd_bot_closed", "xd_bot_opened",
                            "xd_diff_realized", "xd_diff_fees", "xd_wallet_check_diff", "xd_tolerance", "xd_code_version",
                            "bk_day", "bk_bytes", "bk_s3_key", "bk_code_version"]
ML_MATCHED_EXPORT_COLS = ["mr_bar_at", "mr_labels", "mr_family", "mr_c_any", "mr_w_any", "mr_btc_regime", "mr_open_count", "mr_max_positions",
                          "mr_room", "mr_post_gate", "mr_btc_off30d_pct", "mr_alt_corr24", "mr_alt_beta24", "mr_is_paper", "mr_entry_fields"]


# 🧱 (DECISION_LOG 527) BLOCKED rows of the Decisions CSV (one per blocked_signals row — an armed watch-line refusal): t = the refusal, pair /
# dir / price / gate (= the refusing lines) in the shared columns, the rest in bl_* columns (bl_entry_fields = the JSON entry_* snapshot the fill
# would have carried). Read and priced by scripts/scout_blocked_filters.py (the per-line revert gates).
BLOCKED_EXPORT_DAYS = 60
BLOCKED_EXPORT_COLS = ["bl_sleeve", "bl_bar_at", "bl_lines", "bl_sole", "bl_is_paper", "bl_entry_fields"]


def blocked_export_row(b, fmt) -> dict:
    return dict(t=fmt(b.at), e="BLOCKED", pair=b.pair, dir=b.direction, gate=b.lines, strategy=b.sleeve, price=b.price,
                bl_sleeve=b.sleeve, bl_bar_at=fmt(b.bar_at), bl_lines=b.lines, bl_sole=b.sole, bl_is_paper=b.is_paper,
                bl_entry_fields=b.entry_fields_json)


def ml_matched_export_row(b, fmt) -> dict:
    return dict(t=fmt(b.at), e="ML_MATCHED", pair=b.pair, dir="LONG", gate="LONG_UNMATCHED_ONLY", strategy="MOMENTUM", price=b.price,
                conf=b.confidence, room=b.room, mr_bar_at=fmt(b.bar_at), mr_labels=b.labels, mr_family=b.family, mr_c_any=b.c_any,
                mr_w_any=b.w_any, mr_btc_regime=b.btc_regime, mr_open_count=b.open_count, mr_max_positions=b.max_positions, mr_room=b.room,
                mr_post_gate=(b.post_gate or ""), mr_btc_off30d_pct=b.btc_off30d_pct, mr_alt_corr24=b.alt_corr24, mr_alt_beta24=b.alt_beta24,
                mr_is_paper=b.is_paper, mr_entry_fields=b.entry_fields_json)


@app.get("/api/decisions/export.csv")
async def export_decisions_csv(days: Optional[int] = None, db: AsyncSession = Depends(get_db)):
    """🔭 Sep-30 — "Download Decisions CSV": what the bot DECIDED, for the opportunity scout (scripts/opportunity_scout.py).
    Rows: every fill (OPEN, with strategy), waiver (ADMIT) and lapsed maker entry (EXPIRED) from the decision journal, every
    refusal (BLOCK) aggregated per 5 min × pair × direction × gate, plus one POSITION_OPEN row per position open RIGHT NOW (the
    orders export carries closed trades only). 🗂 (DECISION_LOG 392) no `days` (the dashboard button) = the whole CURRENT PAPER BATCH: from
    the UTC day of this paper batch's first bot order (a paper reset clears the rows; MANUAL out) to today, ≤ 7 days (was a fixed 3 — a
    4+-day batch lost its first days' OPEN / BLOCK rows); LIVE (never reset) → 3. `days` (1–7) overrides — the auto-download and the
    pre-reset save pass 3 (twice-daily overlapping files; the scouts read them all). Every section starts at the same UTC midnight.
    Read-only; the orders export is unchanged.
    Rows: OPEN/ADMIT/EXPIRED (journal lines) · BLOCK (per 5 min × pair × dir × gate; pair-less = MARKET) · SCAN (5-min heartbeat =
    journal coverage) · FAILS (per 5 min × pair × dir × FULL gate set "A+B+…" × source — which gates must ALL be loosened to free a
    trade) · POSITION (every bot + MANUAL position overlapping the window, open or closed, with `closed`) · FRENZY_LIST (📋 Nov-19: a pair
    entering / leaving FRENZY's followed list — gate FRENZY_FOLLOW / FRENZY_UNFOLLOW, reason, fl_* 24 h numbers; transitions only).
    🔇 Nov-19: while BOTH momentum entry switches are off the momentum ladder's BLOCK / FAILS / ADMIT lines are not journaled."""
    import asyncio as _aio
    import csv
    import io
    from services import decision_journal as _dj
    try:
        _dj.flush()                                                    # the current scan's buffered events (same thread as note())
    except Exception:
        pass
    if days is None:   # the current PAPER batch: its first bot order → today (UTC days, both ends counted); live has no batch → 3
        days = 3
        if trading_engine.is_paper_mode:
            try:
                _first = (await db.execute(select(func.min(Order.opened_at)).where(and_(
                    Order.is_paper == True, Order.status.in_(["OPEN", "CLOSED"]),
                    or_(Order.entry_strategy.is_(None), Order.entry_strategy != "MANUAL"))))).scalar()
                if _first:
                    days = (datetime.utcnow().date() - _first.date()).days + 1
            except Exception:
                days = 3
    days = max(1, min(_dj.EXPORT_MAX_DAYS, int(days or 3)))
    _day0 = datetime.combine(datetime.utcnow().date() - timedelta(days=days - 1), datetime.min.time())   # the journal's first UTC day
    rows = await _aio.to_thread(_dj.export_rows, days)                 # file reads off the event loop
    try:   # every position (bot + MANUAL) that overlapped the window, with its close time — the journal has no CLOSE event
        await trading_engine.initialize(db)
        _since = _day0 - timedelta(hours=24)
        _pos = (await db.execute(select(Order).where(and_(
            Order.status.in_(["OPEN", "CLOSED"]), Order.is_paper == trading_engine.is_paper_mode,
            or_(Order.status == "OPEN", Order.closed_at >= _since))).order_by(Order.opened_at))).scalars().all()
        for o in _pos:
            rows.append(dict(t=o.opened_at.strftime('%Y-%m-%dT%H:%M:%S') if o.opened_at else None, e="POSITION", pair=o.pair,
                             dir=o.direction, strategy=o.entry_strategy or "MOMENTUM", price=o.entry_price,
                             closed=(o.closed_at.strftime('%Y-%m-%dT%H:%M:%S') if (o.status == "CLOSED" and o.closed_at) else None)))
    except Exception as _e:
        logger.warning(f"[DECISIONS_EXPORT] positions skipped: {_e}")
    # 📖 Oct-3 (DECISION_LOG 192): the minute order-book snapshots ride this file as BOOK rows (t, pair, src = FRENZY / MANUAL, ob_* columns) —
    # no separate download (operator). Readers that filter on `e` (the scout) ignore them.
    from services.orderbook_stats import OB_FIELDS as _OBF
    _ob_cols = ["ob_mid"] + [f"ob_{k}" for k in _OBF]
    try:
        _since_ob = _day0
        _sel = [OrderbookSnap.at, OrderbookSnap.pair, OrderbookSnap.reason, OrderbookSnap.mid] + [getattr(OrderbookSnap, k) for k in _OBF]
        for s in (await db.execute(select(*_sel).where(OrderbookSnap.at >= _since_ob).order_by(OrderbookSnap.at))).all():   # plain rows, no ORM objects (review)
            rows.append(dict(t=s[0].strftime('%Y-%m-%dT%H:%M:%S'), e="BOOK", pair=s[1], src=s[2], ob_mid=s[3],
                             **{f"ob_{k}": s[4 + i] for i, k in enumerate(_OBF)}))
    except Exception as _e:
        logger.warning(f"[DECISIONS_EXPORT] order-book rows skipped: {_e}")
    # 🔒 Oct-8 (DECISION_LOG 251): the FRENZY_WILLY global hold's refusals (willy_hold_blocks) ride this file as WILLY_HOLD rows — one per
    # (open WILLY, pair, direction, sleeve) with its repeats — so scripts/scout_willy_hold.py can price the "cost of the hold".
    # 🧹 (Nov-19) the hold is OFF since DL 340 (frenzy_willy_global_hold=false → no row is written): the 8 wh_* columns ride the file only
    # when at least one WILLY_HOLD row exists (scout_willy_hold.py already skips a file without wh_willy_id)
    _wh_cols = ["wh_signal_at", "wh_last_at", "wh_repeats", "wh_invest_mult", "wh_lev_mult", "wh_willy_id", "wh_willy_pair", "wh_reason"]
    try:
        _since_wh = _day0
        for b in (await db.execute(select(WillyHoldBlock).where(and_(WillyHoldBlock.is_paper == trading_engine.is_paper_mode,
                                                                     WillyHoldBlock.first_at >= _since_wh)).order_by(WillyHoldBlock.first_at))).scalars().all():
            rows.append(dict(t=b.first_at.strftime('%Y-%m-%dT%H:%M:%S'), e="WILLY_HOLD", pair=b.pair, dir=b.direction, strategy=b.sleeve,
                             price=b.price, gate="FRENZY_WILLY_HOLD", n=b.repeats,
                             wh_signal_at=(b.signal_at.strftime('%Y-%m-%dT%H:%M:%S') if b.signal_at else None),
                             wh_last_at=(b.last_at.strftime('%Y-%m-%dT%H:%M:%S') if b.last_at else None), wh_repeats=b.repeats,
                             wh_invest_mult=b.invest_mult, wh_lev_mult=b.lev_mult, wh_willy_id=b.willy_order_id, wh_willy_pair=b.willy_pair, wh_reason=(b.reason or "OPEN")))
    except Exception as _e:
        logger.warning(f"[DECISIONS_EXPORT] WILLY hold rows skipped: {_e}")
    # 🩳 (DECISION_LOG 348) the FLATBASE_SHORT episode ledger rides this file as FLATBASE rows (one per episode followed in the window, any
    # status — SHADOW rows are the observe-only cohort scripts/scout_flatbase_short.py prices from klines).
    _fb_cols = ["fb_spike_at", "fb_status", "fb_reason", "fb_first_seen_at", "fb_flat14_pct", "fb_flat_cov_pct", "fb_entry_bar_at", "fb_vwap",
                "fb_vs_vwap_pct", "fb_peak", "fb_off_peak_pct", "fb_peak_age_h", "fb_base_vol_pct", "fb_hours", "fb_vol24_usd", "fb_mcap_usd", "fb_turnover", "fb_funding_rate", "fb_order_id"] + ["fb_" + _k for _k in TradingEngine.DEPTH_CAP_JOURNAL_KEYS]   # 📖📊 (584)
    try:
        _since_fb = _day0
        _fmt = lambda d: d.strftime('%Y-%m-%dT%H:%M:%S') if d else None
        for b in (await db.execute(select(FlatbaseEpisode).where(and_(FlatbaseEpisode.is_paper == trading_engine.is_paper_mode,
                                                                      or_(FlatbaseEpisode.spike_at >= _since_fb, FlatbaseEpisode.decided_at >= _since_fb)))
                                   .order_by(FlatbaseEpisode.spike_at))).scalars().all():
            rows.append(dict(t=_fmt(b.decided_at or b.created_at or b.spike_at), e="FLATBASE", pair=b.pair, dir="SHORT", strategy="FLATBASE_SHORT",
                             price=b.entry_price, gate=b.status, fb_spike_at=_fmt(b.spike_at), fb_status=b.status, fb_reason=b.reason,
                             fb_first_seen_at=_fmt(b.first_seen_at), fb_flat14_pct=b.flat14_pct, fb_flat_cov_pct=b.flat_cov_pct,
                             fb_entry_bar_at=_fmt(b.entry_bar_at), fb_vwap=b.vwap, fb_vs_vwap_pct=b.vs_vwap_pct, fb_peak=b.peak,
                             fb_off_peak_pct=b.off_peak_pct, fb_peak_age_h=b.peak_age_h, fb_base_vol_pct=getattr(b, 'base_vol_pct', None),   # 🤫 (654)
                             fb_hours=b.hours, fb_vol24_usd=b.vol24_usd, fb_mcap_usd=b.mcap_usd,
                             fb_turnover=b.turnover, fb_funding_rate=b.funding_rate, fb_order_id=b.order_id,
                             **{"fb_" + _k: getattr(b, _k, None) for _k in TradingEngine.DEPTH_CAP_JOURNAL_KEYS}))   # 📖📊 (584) the guard's capacity read
    except Exception as _e:
        logger.warning(f"[DECISIONS_EXPORT] FLATBASE rows skipped: {_e}")
    # 🪫 (DECISION_LOG 578) the EXHAUSTION_SHORT decision journal rides this file as EXHAUSTION rows — one per evaluated signal (OPENED /
    # BLOCKED / REFUSED + every feature): scripts/scout_exhaustion_short.py prices the skipped ones and reads the revert gate.
    _exh_cols = ["exh_signal_at", "exh_spike_at", "exh_hours_after_spike", "exh_status", "exh_block", "exh_reason", "exh_decision_price",
                 "exh_rsi_prev", "exh_rsi", "exh_vol_decay", "exh_spot_share_chg", "exh_has_spot", "exh_atr_pct", "exh_tp_pct", "exh_sl_pct",
                 "exh_vol24_usd", "exh_q5_usd", "exh_funding_rate", "exh_order_id",
                 "exh_oi_usd", "exh_oi_vol", "exh_model_slip_pct", "exh_shadow_notional_usd", "exh_universe", "exh_ret_1h_pct", "exh_runup3h_pct", "exh_high_age_h"] + ["exh_" + _k for _k in TradingEngine.DEPTH_CAP_JOURNAL_KEYS]   # 📖📊 (584)   # 🧯 (DECISION_LOG 582) EXH_SSC_OIVOL inputs + shadow pricing
    try:
        _fmt = lambda d: d.strftime('%Y-%m-%dT%H:%M:%S') if d else None
        for b in (await db.execute(select(ExhaustionSignal).where(and_(ExhaustionSignal.is_paper == trading_engine.is_paper_mode,
                                                                       ExhaustionSignal.signal_at >= _day0))
                                   .order_by(ExhaustionSignal.signal_at))).scalars().all():
            rows.append(dict(t=_fmt(b.signal_at), e="EXHAUSTION", pair=b.pair, dir="SHORT", strategy="EXHAUSTION_SHORT", price=b.decision_price,
                             gate=(b.block or b.status), exh_signal_at=_fmt(b.signal_at), exh_spike_at=_fmt(b.spike_at),
                             exh_hours_after_spike=b.hours_after_spike, exh_status=b.status, exh_block=b.block, exh_reason=b.reason,
                             exh_decision_price=b.decision_price, exh_rsi_prev=b.rsi_prev, exh_rsi=b.rsi, exh_vol_decay=b.vol_decay,
                             exh_spot_share_chg=b.spot_share_chg, exh_has_spot=b.has_spot, exh_atr_pct=b.atr_pct, exh_tp_pct=b.tp_pct,
                             exh_sl_pct=b.sl_pct, exh_vol24_usd=b.vol24_usd, exh_q5_usd=b.q5_usd, exh_funding_rate=b.funding_rate,
                             exh_order_id=b.order_id, exh_oi_usd=getattr(b, 'oi_usd', None), exh_oi_vol=getattr(b, 'oi_vol', None),
                             exh_model_slip_pct=getattr(b, 'model_slip_pct', None), exh_shadow_notional_usd=getattr(b, 'shadow_notional_usd', None),
                             exh_universe=(getattr(b, 'universe', None) or 'FRENZY'),   # 🌐 (585)
                             exh_ret_1h_pct=getattr(b, 'ret_1h_pct', None),   # 📉 (596) EXH_AFTER_DROP's input
                             exh_runup3h_pct=getattr(b, 'runup3h_pct', None), exh_high_age_h=getattr(b, 'high_age_h', None),   # 🕯 (747) EXH_E2's inputs
                             **{"exh_" + _k: getattr(b, _k, None) for _k in TradingEngine.DEPTH_CAP_JOURNAL_KEYS}))   # 📖📊 (584) the guard's capacity read
    except Exception as _e:
        logger.warning(f"[DECISIONS_EXPORT] EXHAUSTION rows skipped: {_e}")
    # 🚫🔭 (DECISION_LOG 727) the NOSPOT_SHORT decision journal rides this file as NOSPOT rows (its own e — every EXHAUSTION reader stays untouched):
    # one per EXH_NO_SPOT signal NOSPOT judged (OPENED / BLOCKED / REFUSED + every reading incl. the crowd read) — scripts/scout_nospot_short_727.py
    _nsp_cols = ["nsp_signal_at", "nsp_spike_at", "nsp_hours_after_spike", "nsp_universe", "nsp_status", "nsp_block", "nsp_reason", "nsp_decision_price",
                 "nsp_rsi_prev", "nsp_rsi", "nsp_vol_decay", "nsp_atr_pct", "nsp_tp_pct", "nsp_sl_pct", "nsp_vol24_usd", "nsp_q5_usd", "nsp_ret_1h_pct",
                 "nsp_gla", "nsp_gla_chg1h", "nsp_gla_ts_lag_s", "nsp_funding_rate", "nsp_oi_usd", "nsp_oi_vol", "nsp_model_slip_pct", "nsp_shadow_notional_usd", "nsp_order_id"] + ["nsp_" + _k for _k in TradingEngine.DEPTH_CAP_JOURNAL_KEYS]
    try:
        from models import NospotSignal
        _fmt = lambda d: d.strftime('%Y-%m-%dT%H:%M:%S') if d else None
        for b in (await db.execute(select(NospotSignal).where(and_(NospotSignal.is_paper == trading_engine.is_paper_mode, NospotSignal.signal_at >= _day0))
                                   .order_by(NospotSignal.signal_at))).scalars().all():
            rows.append(dict(t=_fmt(b.signal_at), e="NOSPOT", pair=b.pair, dir="SHORT", strategy="NOSPOT_SHORT", price=b.decision_price,
                             gate=(b.block or b.status), nsp_signal_at=_fmt(b.signal_at), nsp_spike_at=_fmt(b.spike_at), nsp_hours_after_spike=b.hours_after_spike,
                             nsp_universe=(b.universe or 'FRENZY'), nsp_status=b.status, nsp_block=b.block, nsp_reason=b.reason, nsp_decision_price=b.decision_price,
                             nsp_rsi_prev=b.rsi_prev, nsp_rsi=b.rsi, nsp_vol_decay=b.vol_decay, nsp_atr_pct=b.atr_pct, nsp_tp_pct=b.tp_pct, nsp_sl_pct=b.sl_pct,
                             nsp_vol24_usd=b.vol24_usd, nsp_q5_usd=b.q5_usd, nsp_ret_1h_pct=b.ret_1h_pct, nsp_gla=b.gla, nsp_gla_chg1h=b.gla_chg1h, nsp_gla_ts_lag_s=b.gla_ts_lag_s,
                             nsp_funding_rate=b.funding_rate, nsp_oi_usd=b.oi_usd, nsp_oi_vol=b.oi_vol, nsp_model_slip_pct=b.model_slip_pct,
                             nsp_shadow_notional_usd=b.shadow_notional_usd, nsp_order_id=b.order_id,
                             **{"nsp_" + _k: getattr(b, _k, None) for _k in TradingEngine.DEPTH_CAP_JOURNAL_KEYS}))
    except Exception as _e:
        logger.warning(f"[DECISIONS_EXPORT] NOSPOT rows skipped: {_e}")
    # 🔁💰 (DECISION_LOG 677) the ENCORE_LONG setups ride this file as ENCORE rows — one per HT setup, whatever happened
    _enc_cols = ["enc_kind", "enc_setup_at", "enc_status", "enc_block", "enc_reason", "enc_ht_price", "enc_ht_lines", "enc_touch_at", "enc_up_at", "enc_decision_price",
                 "enc_vol24", "enc_taker24", "enc_vol24_7d", "enc_atr1h", "enc_order_id"] + ["enc_" + _k for _k in TradingEngine.DEPTH_CAP_JOURNAL_KEYS]
    try:
        from models import EncoreSetup
        _fmt = lambda d: d.strftime('%Y-%m-%dT%H:%M:%S') if d else None
        for b in (await db.execute(select(EncoreSetup).where(and_(EncoreSetup.is_paper == trading_engine.is_paper_mode, EncoreSetup.setup_at >= _day0))
                                   .order_by(EncoreSetup.setup_at))).scalars().all():
            rows.append(dict(t=_fmt(b.up_at or b.updated_at or b.setup_at), e="ENCORE", pair=b.pair, dir="LONG", strategy="ENCORE_LONG", price=b.decision_price,
                             gate=(b.block or b.status), enc_kind=b.kind, enc_setup_at=_fmt(b.setup_at), enc_status=b.status, enc_block=b.block, enc_reason=b.reason,
                             enc_ht_price=b.entry_price, enc_ht_lines=b.ht_lines, enc_touch_at=_fmt(b.touch_at), enc_up_at=_fmt(b.up_at),
                             enc_decision_price=b.decision_price, enc_vol24=b.vol24, enc_taker24=b.taker24, enc_vol24_7d=b.vol24_7d, enc_atr1h=b.atr1h,
                             enc_order_id=b.order_id, **{"enc_" + _k: getattr(b, _k, None) for _k in TradingEngine.DEPTH_CAP_JOURNAL_KEYS}))
    except Exception as _e:
        logger.warning(f"[DECISIONS_EXPORT] ENCORE rows skipped: {_e}")
    # 📉 (DECISION_LOG 586) the DISTRIBUTION_SHORT decision journal rides this file as DISTRIBUTION rows — one per evaluated signal (a red VSW
    # candle on a tracked FRENZY coin: OPENED / BLOCKED / REFUSED + every reading): scripts/scout_distribution_586.py reads the revert gate.
    _dist_cols = ["dist_signal_at", "dist_spike_at", "dist_hours_after_spike", "dist_status", "dist_block", "dist_reason", "dist_decision_price",
                  "dist_bar_ret_pct", "dist_vsw_mult", "dist_vol24_usd", "dist_rsi1h", "dist_di_diff1h", "dist_gap15", "dist_pos_ratio", "dist_pos_lag_min", "dist_pos_span_min", "dist_pos_chg_4h", "dist_atr_pct", "dist_tp_pct",
                  "dist_sl_pct", "dist_q5_usd", "dist_funding_rate", "dist_order_id"] + ["dist_" + _k for _k in TradingEngine.DEPTH_CAP_JOURNAL_KEYS]
    try:
        _fmt = lambda d: d.strftime('%Y-%m-%dT%H:%M:%S') if d else None
        for b in (await db.execute(select(DistributionSignal).where(and_(DistributionSignal.is_paper == trading_engine.is_paper_mode,
                                                                         DistributionSignal.signal_at >= _day0))
                                   .order_by(DistributionSignal.signal_at))).scalars().all():
            rows.append(dict(t=_fmt(b.signal_at), e="DISTRIBUTION", pair=b.pair, dir="SHORT", strategy="DISTRIBUTION_SHORT", price=b.decision_price,
                             gate=(b.block or b.status), dist_signal_at=_fmt(b.signal_at), dist_spike_at=_fmt(b.spike_at),
                             dist_hours_after_spike=b.hours_after_spike, dist_status=b.status, dist_block=b.block, dist_reason=b.reason,
                             dist_decision_price=b.decision_price, dist_bar_ret_pct=b.bar_ret_pct, dist_vsw_mult=b.vsw_mult, dist_vol24_usd=b.vol24_usd,
                             dist_rsi1h=getattr(b, 'rsi1h', None), dist_di_diff1h=getattr(b, 'di_diff1h', None), dist_gap15=getattr(b, 'gap15', None),
                             dist_pos_lag_min=getattr(b, 'pos_lag_min', None), dist_pos_span_min=getattr(b, 'pos_span_min', None),
                             dist_pos_ratio=b.pos_ratio, dist_pos_chg_4h=b.pos_chg_4h, dist_atr_pct=b.atr_pct, dist_tp_pct=b.tp_pct, dist_sl_pct=b.sl_pct,
                             dist_q5_usd=b.q5_usd, dist_funding_rate=b.funding_rate, dist_order_id=b.order_id,
                             **{"dist_" + _k: getattr(b, _k, None) for _k in TradingEngine.DEPTH_CAP_JOURNAL_KEYS}))
    except Exception as _e:
        logger.warning(f"[DECISIONS_EXPORT] DISTRIBUTION rows skipped: {_e}")
    # 🧷 (DECISION_LOG 383) the matched momentum-long refusals (ml_matched_refusals) ride this file as ML_MATCHED rows — the last
    # max(days, ML_MATCHED_EXPORT_DAYS) days of this mode, not only the `days` window: the EB log bundle is broken, so this file is their only
    # exit (a download gap < 30 days loses nothing; the table keeps 90) and scripts/scout_ml_matched_refusals.py merges every download.
    _mr_cols = ML_MATCHED_EXPORT_COLS
    try:
        _fmt_mr = lambda d: d.strftime('%Y-%m-%dT%H:%M:%S.%f')[:23] if d else None
        _since_mr = datetime.utcnow() - timedelta(days=max(days, ML_MATCHED_EXPORT_DAYS))
        for b in (await db.execute(select(MatchedLongRefusal).where(and_(MatchedLongRefusal.is_paper == trading_engine.is_paper_mode,
                                                                         MatchedLongRefusal.at >= _since_mr))
                                   .order_by(MatchedLongRefusal.at.desc()).limit(20000))).scalars().all()[::-1]:   # bounded: the newest 20,000 (383 review)
            rows.append(ml_matched_export_row(b, _fmt_mr))
    except Exception as _e:
        logger.warning(f"[DECISIONS_EXPORT] ML_MATCHED rows skipped: {_e}")
    _bl_cols = BLOCKED_EXPORT_COLS   # 🧱 (527) the armed filters' blocked signals
    try:
        _since_bl = datetime.utcnow() - timedelta(days=max(days, BLOCKED_EXPORT_DAYS))
        for b in (await db.execute(select(BlockedSignal).where(and_(BlockedSignal.is_paper == trading_engine.is_paper_mode,
                                                                    BlockedSignal.at >= _since_bl))
                                   .order_by(BlockedSignal.at.desc()).limit(20000))).scalars().all()[::-1]:
            rows.append(blocked_export_row(b, _fmt_mr))
    except Exception as _e:
        logger.warning(f"[DECISIONS_EXPORT] BLOCKED rows skipped: {_e}")
    # 🏦 (DECISION_LOG 436) the daily Binance record rides this file as EXCHANGE_DAY rows (every recorded day, both modes — it is the
    # live ACCOUNT's record) and every backup attempt as BACKUP rows: the CSV carries the track record like the dashboard does (D12)
    _xd_cols = TRACK_RECORD_EXPORT_COLS
    try:
        for _x in (await db.execute(select(ExchangeDay).order_by(ExchangeDay.day))).scalars().all():
            rows.append(dict(t=_x.day + "T23:59:59", e="EXCHANGE_DAY", gate=_x.status, reason=_x.note,
                             **{c: getattr(_x, c[3:], None) for c in _xd_cols if c.startswith("xd_")}))
        for _b in (await db.execute(select(BackupRun).order_by(BackupRun.id))).scalars().all():
            rows.append(dict(t=_b.started_at.strftime('%Y-%m-%dT%H:%M:%S') if _b.started_at else None, e="BACKUP", gate=_b.status,
                             reason=_b.error, bk_day=_b.day, bk_bytes=_b.bytes, bk_s3_key=_b.s3_key, bk_code_version=_b.code_version))
    except Exception as _e:
        logger.warning(f"[DECISIONS_EXPORT] track-record rows skipped: {_e}")
    _wh_cols = _dj.cols_if_event(rows, "WILLY_HOLD", _wh_cols)   # 🧹 (Nov-19) the dead hold's wh_* only when a WILLY_HOLD row exists
    _cols = list(_dj.EXPORT_COLS) + _ob_cols + _wh_cols + list(_dj.FRENZY_LIST_COLS) + _fb_cols + _exh_cols + _dist_cols + _enc_cols + _nsp_cols + _mr_cols + _bl_cols + _xd_cols

    def _write_csv():   # off the event loop: up to ~50k BOOK rows (deep review)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(_cols)
        for r in rows:
            w.writerow(["" if r.get(c) is None else r.get(c) for c in _cols])
        return buf.getvalue()
    _csv_text = await _aio.to_thread(_write_csv)
    mode = "paper" if trading_engine.is_paper_mode else "live"
    filename = f"scalpars_decisions_{mode}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.csv"
    return StreamingResponse(iter([_csv_text]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{filename}"',
                                      "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0", "Pragma": "no-cache", "Expires": "0"})

# Jul 30 — /api/phantom-flips/export.csv REMOVED (phantom tracker retired; last report
# archived in reports/). The phantom_flips table itself is untouched (frozen history).


@app.get("/api/transactions")
async def get_transactions(db: AsyncSession = Depends(get_db)):
    """Get all transactions"""
    await trading_engine.initialize(db)
    
    # Join with Order to get confidence + cell_multiplier (for UI coloring)
    result = await db.execute(
        select(Transaction, Order.confidence, Order.cell_multiplier, Order.cell_multiplier_source, Order.entry_pair_alpha)
        .outerjoin(Order, Transaction.order_id == Order.id)
        .where(Transaction.is_paper == trading_engine.is_paper_mode)
        .order_by(desc(Transaction.timestamp))
        .limit(200)
    )
    rows = result.all()

    return [{
        "id": t.id,
        "order_id": t.order_id,
        "binance_order_id": t.binance_order_id,
        "pair": t.pair,
        "action": t.action,
        "price": t.price,
        "quantity": t.quantity,
        "investment": round(t.investment, 2),
        "leverage": t.leverage,
        "notional_value": round(t.notional_value, 2),
        "cell_multiplier": cell_multiplier,
        "cell_multiplier_source": cell_multiplier_source,
        "fee": round(t.fee, 4),
        "order_type": getattr(t, 'order_type', None) or "TAKER",
        "timestamp": t.timestamp.isoformat(),
        "confidence": confidence,
        "entry_pair_alpha": entry_pair_alpha,   # 🅰️ (DECISION_LOG 467) the order's Alpha-at-entry stamp → the α mark on both of its rows
    } for t, confidence, cell_multiplier, cell_multiplier_source, entry_pair_alpha in rows]


@app.post("/api/orders/close")
async def close_order(request: ManualCloseRequest, db: AsyncSession = Depends(get_db)):
    """Manually close an order"""
    result = await db.execute(
        select(Order).where(Order.id == request.order_id)
    )
    order = result.scalar_one_or_none()
    
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    
    if order.status != "OPEN":
        raise HTTPException(status_code=400, detail="Order is not open")
    
    # Get current price
    symbol = order.pair.replace('USDT', '/USDT:USDT')
    current_price = await binance_service.get_current_price(symbol)
    
    if current_price <= 0:
        raise HTTPException(status_code=500, detail="Could not fetch current price")
    
    closed_order = await trading_engine.close_position(db, order, current_price, "MANUAL")
    
    if not closed_order:
        if getattr(order, '_close_aborted_size_changed', False):   # ➕ (DECISION_LOG 324 C1) an add committed between the read above and the close
            raise HTTPException(status_code=409, detail="the position just changed size (an add or a partial close) — nothing was closed; press Close again")
        raise HTTPException(status_code=500, detail="Failed to close order")
    
    return {"status": "closed", "pnl": closed_order.pnl}


class ClosePartRequest(BaseModel):   # ✂ (DECISION_LOG 827)
    order_id: int
    pct: float                          # % of the open size to close, 1–95
    quantity: float                     # the size the page showed: a changed size is refused (a double click never closes twice)


@app.post("/api/orders/close_part")
async def close_part(request: ClosePartRequest, db: AsyncSession = Depends(get_db)):
    """✂ Close a part of an open manual / imported live trade at market. 400 = refused, nothing sent; 500 = sent, booked from Binance shortly."""
    try:
        return {"status": "ok", **(await trading_engine.close_part(db, request.order_id, request.pct, request.quantity))}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[PART_CLOSE] failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


class ExitOverrideRequest(BaseModel):
    order_id: int
    sl_pct: Optional[float] = None     # SIGNED stop P&L % net of fees (−1.5 = stop below break-even, +0.5 = lock a profit)
    tp_pct: Optional[float] = None     # target P&L % net of fees


@app.post("/api/orders/exit_override")
async def exit_override(request: ExitOverrideRequest, db: AsyncSession = Depends(get_db)):
    """✎ Oct-2: replace an open position's exit with the operator's own stop / target (manual AND bot trades)."""
    try:
        order = await trading_engine.set_exit_override(db, request.order_id, sl_pct=request.sl_pct, tp_pct=request.tp_pct)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[EXIT_OVERRIDE] failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"exit override failed: {e}")
    return {"status": "ok", "order_id": order.id, "pair": order.pair, "direction": order.direction,
            "sl_pct": order.pattern_fixed_sl_pct, "tp_pct": order.pattern_fixed_tp_pct, "strategy": order.entry_strategy}


class ManualAddRequest(BaseModel):   # ➕ (DECISION_LOG 324)
    order_id: int
    add_investment: float             # USD margin to add, at the position's own leverage


@app.post("/api/manual/add")
async def manual_add(request: ManualAddRequest, db: AsyncSession = Depends(get_db)):
    """➕ (DECISION_LOG 324): add size to an OPEN position with a fixed-level exit, inside its own row (never a second position). 400 =
    the readable refusal (nothing sent / nothing changed); 500 = an order whose outcome needs the operator (the text says what to check)."""
    try:
        order = await trading_engine.add_to_position(db, request.order_id, request.add_investment)
    except ManualLimitError as e:
        return JSONResponse(status_code=400, content={"detail": str(e), "fixes": e.fixes})
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[MANUAL_ADD] failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"add to position failed: {e}")
    return {"ok": True, "status": "added", "order_id": order.id, "pair": order.pair, "direction": order.direction, "quantity": order.quantity,
            "entry_price": order.entry_price, "investment": round(float(order.investment or 0), 2), "leverage": order.leverage,
            "notional_value": round(float(order.notional_value or 0), 2), "sl_pct": order.pattern_fixed_sl_pct, "tp_pct": order.pattern_fixed_tp_pct,
            "manual_add_count": order.manual_add_count, "manual_add_investment": order.manual_add_investment,
            "manual_added_at": (order.manual_added_at.isoformat() if order.manual_added_at else None),
            "warning": getattr(order, '_add_warning', None)}   # (324 round-2 R6) booked, but a follow-up step (stop / TP) failed


@app.get("/api/manual/add_preview")
async def manual_add_preview(order_id: int, add_investment: float = 0.0, db: AsyncSession = Depends(get_db)):
    """➕ (DECISION_LOG 324): what an add would make of the position at the live price (new average entry, size, invested, stop / TP prices
    on the new average, the loss at the stop, the most that can be added) and the refusal the add would raise now (null = would go). No
    order is sent; the live Binance position check runs only at the click."""
    try:
        return await trading_engine.manual_add_preview(db, order_id, add_investment)
    except Exception as e:
        logger.error(f"[MANUAL_ADD] preview failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"add preview failed: {e}")


class ManualImportRequest(BaseModel):   # 📥 (DECISION_LOG 328)
    pair: str
    direction: str
    exit_mode: str = "FLOOR"
    sl_pct: Optional[float] = None            # P&L % net of fees, typed positive (the engine makes it negative) — FIXED / BULLRUN_SL
    tp_pct: Optional[float] = None            # P&L % net of fees — FIXED / FLOOR / NOSTOP (optional)
    keep_app_tp: bool = True                  # 📥 (343) adopt the app's TP (the bot cancels it and places its own at the same price)
    app_tp_price: Optional[float] = None      # the app TP price the pop-up showed (a different one at the click → refused)
    emergency_stop: bool = True               # NOSTOP: the one exchange stop; False = a true no stop
    emergency_stop_pct: Optional[float] = None   # price-move %; None = thresholds.manual_emergency_stop_pct (15)
    block_bot: bool = False                   # ⛔ no bot sleeve opens while this row is open
    app_orders_seen: Optional[List[str]] = None   # (343 review #3) "kind:id" of the app orders the pop-up showed — an unseen one → refused


@app.get("/api/app_trades/reconcile")
async def app_trades_reconcile(db: AsyncSession = Depends(get_db)):
    """🧾 (DECISION_LOG 329) acceptance check of the Binance-app trade recorder — NO exchange read here: the Binance side is the per-UTC-day
    income sums the recorder stores after every pass (Σ REALIZED_PNL gross + Σ COMMISSION in USDT + Σ FUNDING_FEE since the first live
    order); the DB side is read now (Σ pnl — net of fees — and Σ funding_fee_usd of every live CLOSED row closed since then: bot + 🖐 + 📥 +
    📱). gap = Binance − DB, split trading / funding, with what is known to sit in it (services.app_trades.reconcile_report)."""
    if trading_engine.is_paper_mode:
        return {"mode": "paper", "note": "the app-trade recorder runs in live mode only"}
    from services.app_trades import reconcile_from_db, load_state, IMPORT_SOURCE_APP_HISTORY
    bs = (await db.execute(select(BotState).limit(1))).scalar_one_or_none()
    state = load_state(bs.app_trades_state_json if bs else None)
    era = (await db.execute(select(func.min(Order.opened_at)).where(and_(
        Order.is_paper == False, or_(Order.import_source.is_(None), Order.import_source != IMPORT_SOURCE_APP_HISTORY))))).scalar()  # noqa: E712
    out = await reconcile_from_db(db, state, era)
    out["recorder_enabled"] = bool(getattr(config.trading_config, 'app_trade_record_enabled', True))
    from services.app_trades import ms_to_dt as _ms_dt
    out["cursor"] = (_ms_dt(bs.app_trades_cursor_ms).isoformat() if bs and bs.app_trades_cursor_ms else None)
    return out


@app.get("/api/manual/import_candidates")
async def manual_import_candidates():
    """📥 (DECISION_LOG 328): the Binance positions the bot does NOT track (confirmed UNTRACKED NO_ROW, from the reconciler's state + its
    last positions snapshot — no exchange read here; snapshot_age_s says how old the figures are). Live only ([] in paper)."""
    try:
        return {"candidates": trading_engine.import_candidates(), "is_paper": bool(trading_engine.is_paper_mode)}
    except Exception as e:
        logger.error(f"[MANUAL_IMPORT] candidates failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"import candidates failed: {e}")


@app.post("/api/manual/import")
async def manual_import(request: ManualImportRequest, db: AsyncSession = Depends(get_db)):
    """📥 (DECISION_LOG 328): book ONE app-opened Binance position as a 🖐 MANUAL row (exit mode + resting exchange safety stop). 400 = the
    readable refusal (nothing written, nothing left on the exchange); 500 = a booking failure (the text says what is on Binance)."""
    try:
        order = await trading_engine.import_binance_position(db, pair=request.pair, direction=request.direction, exit_mode=request.exit_mode,
                                                             sl_pct=request.sl_pct, tp_pct=request.tp_pct, keep_app_tp=request.keep_app_tp,
                                                             app_tp_price=request.app_tp_price, emergency_stop=request.emergency_stop,
                                                             emergency_stop_pct=request.emergency_stop_pct, block_bot=request.block_bot,
                                                             app_orders_seen=request.app_orders_seen)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[MANUAL_IMPORT] failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"import failed: {e}")
    return {"ok": True, "status": "imported", "order_id": order.id, "pair": order.pair, "direction": order.direction, "quantity": order.quantity,
            "entry_price": order.entry_price, "leverage": order.leverage, "investment": round(float(order.investment or 0), 2),
            "notional_value": round(float(order.notional_value or 0), 2), "entry_fee": order.entry_fee, "exit_mode": order.manual_exit_mode,
            "sl_pct": order.pattern_fixed_sl_pct, "tp_pct": order.pattern_fixed_tp_pct, "backstop_pct": order.backstop_pct,
            "backstop_trigger_price": order.backstop_trigger_price, "resting_tp_price": getattr(order, 'resting_tp_price', None),
            "imported_at": (order.imported_at.isoformat() if order.imported_at else None), "import_source": order.import_source,
            # 📥 (343) the app's orders taken over / cancelled · No-stop emergency · ⛔ block
            "adopted_tp_price": getattr(order, '_import_adopted_tp_price', None), "app_orders_cancelled": getattr(order, '_import_cancelled', []),
            "tp_partial": bool(getattr(order, '_import_tp_partial', False)), "emergency_stop_pct": order.manual_emergency_stop_pct,
            "block_bot": bool(order.manual_block_bot)}


@app.get("/api/manual/import_orders")
async def manual_import_orders(pair: str, direction: str):
    """📥 (DECISION_LOG 343): the import pop-up's read of ONE untracked position — re-read from Binance with its liquidation price, and the
    symbol's open orders classified TP / SL / other (the app TP's price and its net % on this entry; a partial-coverage flag; the refusal an
    "other" order raises). Read-only; {'error': …} when a read failed. Live only."""
    try:
        return await trading_engine.import_preview(pair, direction)
    except Exception as e:
        logger.error(f"[MANUAL_IMPORT] import_orders failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"import orders read failed: {e}")


@app.get("/api/manual/exit_options")
async def manual_exit_options(direction: str, leverage: float, pair: str = "", entry: Optional[float] = None):
    """🎯 (DECISION_LOG 817): the active sleeves' exits for this side, each with its take profit / stop / time limit on this coin, or why it
    cannot be used. entry = the position's entry price (blank = the price now). Read-only."""
    if not (math.isfinite(leverage) and 1 <= leverage <= 125) or (entry is not None and not (math.isfinite(entry) and entry > 0)):
        raise HTTPException(status_code=400, detail="leverage must be 1-125 and the entry a price")
    return {"options": await trading_engine.exit_options(pair, direction, leverage, entry)}


class ExitModeRequest(BaseModel):   # 🎯 (DECISION_LOG 817)
    order_id: int
    exit_mode: str
    emergency_on: bool = True                   # 🚫 (DECISION_LOG 825) NOSTOP only: one emergency stop on Binance, % of price (blank = the setting)
    emergency_pct: Optional[float] = None
    tp_pct: Optional[float] = None              # NOSTOP only: a new target (P&L % net); blank keeps the one the trade has


@app.post("/api/orders/exit_mode")
async def exit_mode_switch(request: ExitModeRequest, db: AsyncSession = Depends(get_db)):
    """🎯 (DECISION_LOG 817): an open manual / imported trade switches to an active sleeve's exit. 400 = the readable refusal."""
    try:
        if request.exit_mode.upper().strip() == "NOSTOP":
            o = await trading_engine.set_manual_nostop(db, request.order_id, request.emergency_on, request.emergency_pct, request.tp_pct)
        else:
            o = await trading_engine.set_manual_exit_mode(db, request.order_id, request.exit_mode)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[SLEEVE_EXIT] switch failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"exit switch failed: {e}")
    return {"status": "ok", "order_id": o.id, "pair": o.pair, "direction": o.direction, "exit_mode": o.manual_exit_mode,
            "emergency_pct": o.manual_emergency_stop_pct, "tp_pct": o.pattern_fixed_tp_pct}


class LiftBlockRequest(BaseModel):   # ⛔ (DECISION_LOG 343)
    order_id: int


@app.post("/api/manual/lift_block")
async def manual_lift_block(request: LiftBlockRequest, db: AsyncSession = Depends(get_db)):
    """⛔ (DECISION_LOG 343): "Lift block" — the bot may open trades again although this manual position stays open (manual_block_bot =
    False on that row). 400 = a readable refusal (not open / not blocking)."""
    try:
        o = await trading_engine.lift_manual_block(db, request.order_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[MANUAL_BLOCK] lift failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"lift block failed: {e}")
    return {"ok": True, "order_id": o.id, "pair": o.pair, "manual_block_bot": bool(o.manual_block_bot)}


@app.get("/api/manual/limits")
async def manual_limits(pair: str = ""):
    """🪜 Oct-2: the exchange's position limits for one pair, for the manual-entry panel's "max size" line. Reads the bracket
    table (cached 6 h; the call that finds it expired refreshes it, bounded at 6 s, never during a ban) — no order, no price.
    tiers = [[position_limit_usd, max_leverage], …]; [] = no table right now (the panel asks again shortly)."""
    _pair = normalize_manual_pair(pair)
    _on = bool(getattr(config.trading_config.investment, 'leverage_bracket_cap_enabled', True))
    tiers = []
    if _on and len(_pair) > 4:
        try:
            from services.trading_engine import bracket_tiers_with_headroom as _bth   # (319) the panel shows the SAME 5 % headroom the order path applies
            tiers = [[float(c), float(l)] for c, l in (_bth((await binance_service.get_leverage_brackets()).get(_pair)) or [])]
        except Exception:
            tiers = []
    return {"pair": _pair, "enabled": _on, "tiers": tiers}


@app.post("/api/orders/manual_open")
async def manual_open(request: ManualOpenRequest, db: AsyncSession = Depends(get_db)):
    """🖐 Sep-29 MANUAL sleeve: open a position from the dashboard (bypasses every entry gate; own label; own exit mode)."""
    try:
        order = await trading_engine.open_manual_position(
            db, pair=request.pair, direction=request.direction, investment=request.investment, leverage=request.leverage,
            exit_mode=request.exit_mode, sl_pct=request.sl_pct, tp_pct=request.tp_pct, note=request.note,
            emergency_stop=request.emergency_stop, emergency_stop_pct=request.emergency_stop_pct, block_bot=request.block_bot)
    except ManualLimitError as e:                # 🪜 over the exchange's position limit: same 400 + the one-click corrections
        return JSONResponse(status_code=400, content={"detail": str(e), "fixes": e.fixes})
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[MANUAL_OPEN] failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"manual open failed: {e}")
    return {"status": "open", "order_id": order.id, "pair": order.pair, "direction": order.direction, "entry_price": order.entry_price,
            "exit_mode": order.manual_exit_mode, "sl_pct": order.pattern_fixed_sl_pct, "tp_pct": order.pattern_fixed_tp_pct,
            "block_reason": order.manual_block_reason, "setup_rating": order.manual_setup_rating, "setup_side": order.manual_setup_side,
            "emergency_stop_pct": order.manual_emergency_stop_pct, "block_bot": bool(order.manual_block_bot),   # 🖐 (343)
            "backstop_trigger_price": order.backstop_trigger_price, "warning": getattr(order, '_open_warning', None)}


@app.post("/api/recover-positions")
async def recover_positions(db: AsyncSession = Depends(get_db)):
    """Import orphan Binance positions that have no matching Order in the database."""
    await trading_engine.initialize(db)
    if trading_engine.is_paper_mode:
        raise HTTPException(400, "Position recovery only works in live mode")

    positions = await binance_service.get_open_positions()
    if positions is None:
        raise HTTPException(503, "Could not fetch Binance positions — API error")
    if not positions:
        return {"recovered": 0, "positions": []}

    # 🔒 Sep-30: each candidate is checked and imported under the pair's open lock (the bot's open holds it from its duplicate
    # check to its insert — a position the bot is placing right now is NOT an orphan), DB first, then a FRESH exchange read
    # (the list above can be stale: a position closed since then must not be imported). One commit per pair.
    recovered, skipped = [], []
    for pos in positions:
        pair = pos['symbol'].replace('/USDT:USDT', 'USDT')
        try:
            async with trading_engine._pair_open_guard(pair, 20.0):
                existing = await db.execute(
                    select(func.count(Order.id)).where(
                        and_(Order.pair == pair, Order.status == "OPEN", Order.is_paper == False)
                    )
                )
                if (existing.scalar() or 0) > 0:
                    continue
                fresh = await binance_service.get_open_positions()
                if fresh is None:
                    skipped.append({"pair": pair, "reason": "exchange read failed"}); continue
                live = next((p for p in fresh if p.get('symbol') == pos['symbol'] and p.get('side') == pos['side']   # hedge mode: same leg
                             and abs(float(p.get('contracts') or 0)) > 0), None)
                if live is None:
                    skipped.append({"pair": pair, "reason": "no longer open on the exchange"}); continue
                investment = live['margin']
                leverage = live['leverage']
                notional = live['notional']
                quantity = live['contracts']
                entry_price = live['entry_price']
                direction = live['side']

                order = Order(
                    pair=pair,
                    direction=direction,
                    status="OPEN",
                    entry_price=entry_price,
                    current_price=live['mark_price'],
                    investment=abs(investment),
                    leverage=leverage,
                    notional_value=abs(notional),
                    quantity=quantity,
                    confidence="RECOVERED",
                    entry_fee=0.0,
                    entry_order_type="TAKER",
                    peak_pnl=0.0,
                    trough_pnl=0.0,
                    high_price_since_entry=entry_price if direction == "LONG" else None,
                    low_price_since_entry=entry_price if direction == "SHORT" else None,
                    is_paper=False,
                    current_tp_level=1,
                    dynamic_tp_target=0.0,
                    entry_vol_mcap_ratio=_adopt_vol_mcap(pair),   # 🔄 (251, round-3 M8) every order carries the turnover stamp (never raises)
                )
                db.add(order)
                await db.flush()
                db.add(Transaction(
                    order_id=order.id,
                    pair=pair,
                    action=f"OPEN_{direction}",
                    price=entry_price,
                    quantity=quantity,
                    investment=abs(investment),
                    leverage=leverage,
                    notional_value=abs(notional),
                    fee=0.0,
                    order_type="TAKER",
                    is_paper=False
                ))
                await locked_commit(db)
                recovered.append({"pair": pair, "direction": direction, "entry_price": entry_price, "quantity": quantity})
        except Exception as e:   # lock wait (the bot is opening it), a failed commit, a bad row: skip THIS pair, keep going
            try:
                await db.rollback()   # never let a half-built row ride into the next pair's commit
            except Exception:
                pass
            skipped.append({"pair": pair, "reason": f"{type(e).__name__}: {e}"})

    return {"recovered": len(recovered), "positions": recovered, "skipped": skipped}


async def _get_actual_fill_price(order, exclude_ids=(), rest_qty=None, retry=True) -> float:
    """The real exit of an externally closed position, from Binance trade history: the qty-weighted average of the NEWEST close-side
    trades of this row's lifetime, up to the quantity still open (quantity − recorded resting-TP fill, or rest_qty) (🔎 DECISION_LOG 321 —
    the old read took the newest of 10 trades with no time bound and matched nothing on the 2026-10-20 BR/A app closes). The row's
    resting TP fills (protective_tp_order_id + exclude_ids) are left out — the reconciler blends them in via blend_exit. Trades not yet
    indexed (< 98 % covered) → one re-read after 2 s (retry). Falls back to the last WebSocket price, then the entry price."""
    from services.golive_guards import close_fill_vwap, fill_trades_since_ms, utc_ms
    symbol = order.pair.replace('USDT', '/USDT:USDT')
    try:
        _op_ms = utc_ms(order.opened_at)
        _want = float(rest_qty) if rest_qty is not None else (float(order.quantity or 0) - float(getattr(order, 'resting_tp_filled_qty', None) or 0))
        _excl = [getattr(order, 'protective_tp_order_id', None), *(exclude_ids or ())]
        got, trades, since = None, None, None
        for _try in range(2 if retry else 1):
            if _try:
                await asyncio.sleep(2.0)
            since = fill_trades_since_ms(_op_ms, int(time.time() * 1000))
            trades = await binance_service.fetch_my_trades(symbol, limit=1000, since=since)
            got = close_fill_vwap(trades, order.direction, since, _excl, _op_ms, _want if _want > 0 else None) if trades else None
            if got and (_want <= 0 or got[1] >= _want * 0.98):
                break
        if got:
            px, qty, n = got
            if _want > 0 and qty < _want * 0.98:
                logger.warning(f"[FILL_PRICE] {order.pair} #{getattr(order, 'id', '?')}: close trades cover only {qty:g} of {_want:g} — booked on what was found")
            logger.info(f"[FILL_PRICE] {order.pair}: actual fill @ {px:.8g} (VWAP of {n} close trade(s), qty {qty:g} of {_want:g})")
            return px
        _sides = sorted({str(t.get('side')) for t in (trades or [])})
        logger.warning(f"[FILL_PRICE] {order.pair}: trade history since {since} returned "
                       f"{'an error' if trades is None else f'{len(trades)} trade(s), sides {_sides}'} — no close trade")
    except Exception as e:
        logger.warning(f"[FILL_PRICE] {order.pair}: Could not fetch trade history: {e}")

    fallback = order.current_price or order.entry_price
    logger.warning(f"[FILL_PRICE] {order.pair}: Using fallback price {fallback} (no trade history match)")
    return fallback


_reconcile_skip_counter = 0

# Reconciler race guard (Apr 16 — SUIUSDT incident).
# The bot sets Order.closing_in_progress=True + close_initiated_at=NOW() before
# sending a close to Binance.  Reconciler skips such rows if the intent is
# younger than CLOSE_INTENT_STALE_SECONDS, so the bot's own close path can
# commit the real exit reason (TRAILING_STOP, BREAKEVEN_EXIT, FL_*, ...) without
# being overwritten by EXTERNAL_CLOSE.  Older intents are treated as stale
# (close path likely crashed) so the row is still reconciled eventually.
#
# Sizing: worst-case bot close flow =
#   3 exit retries x 2s sleep                     = 6s
#   3 exit retries x 5s DB busy_timeout           = 15s
#   1s post-close verify sleep + API call         = ~1.5s
#   5 DB commit retries x up to 5s each           = ~25s
# Total realistic ceiling ~45-50s.  120s chosen as safety margin; beyond
# that we assume the close path crashed and let the reconciler recover.
CLOSE_INTENT_STALE_SECONDS = 120

async def _reconcile_open_orders(db: AsyncSession) -> list:
    """Shared reconciliation: close DB orders that are OPEN but gone from Binance.

    Returns list of dicts describing each closed order, or empty list.
    When the bulk get_open_positions() fails, falls back to per-symbol checks
    after 5 consecutive failures.
    """
    global _reconcile_skip_counter

    binance_positions = await binance_service.get_open_positions()

    if binance_positions is None:
        _reconcile_skip_counter += 1
        # (321) ≈5 min of failed reads at the 15 s cadence, as before; then the per-symbol fallback runs every 4th pass (≈60 s, the old pace —
        # one read per open row must not run 4× faster during a ban)
        if (_reconcile_skip_counter >= RECONCILE_FALLBACK_AFTER_SKIPS
                and (_reconcile_skip_counter - RECONCILE_FALLBACK_AFTER_SKIPS) % RECONCILE_FALLBACK_EVERY == 0):
            logger.critical(
                f"[RECONCILE] get_open_positions() failed {_reconcile_skip_counter} consecutive times — "
                f"falling back to per-symbol position checks"
            )
            return await _reconcile_per_symbol(db)
        logger.warning(f"[RECONCILE] Skipped — Binance API error (consecutive skips: {_reconcile_skip_counter})")
        return []

    _reconcile_skip_counter = 0

    binance_pairs = set()
    for pos in binance_positions:
        pair = pos['symbol'].replace('/USDT:USDT', 'USDT')
        binance_pairs.add(pair)

    closed = await _close_orphan_orders(db, binance_pairs)
    # 🛡 (DECISION_LOG 292 ②) the INVERSE direction: a Binance position with no OPEN DB row (never on a failed read — this branch has a
    # real positions snapshot). Never breaks the reconcile.
    try:
        await trading_engine.check_untracked_positions(db, binance_positions)
    except Exception as _ut_err:
        logger.error(f"[UNTRACKED_POSITION] check failed: {_ut_err}")
    # 📐 (DECISION_LOG 572) a TRACKED position whose size was changed in the Binance app → the row adopts it (same snapshot, no extra read)
    try:
        await trading_engine.adopt_position_sizes(db, binance_positions)
    except Exception as _sz_err:
        logger.error(f"[POSITION_SIZE_ADOPT] check failed: {_sz_err}")
    # 🎯 (DECISION_LOG 296) a regular reduce-only order on a symbol with no OPEN live row (a stale resting TP) is cancelled — throttled 60 s
    try:
        await trading_engine.resting_tp_orphan_clean(db, positions=binance_positions)   # S6: symbols with a Binance position and no row are never touched
    except Exception as _rtp_oc_err:
        logger.error(f"[RESTING_TP_ORPHAN] clean failed: {_rtp_oc_err}")
    return closed


async def _reconcile_per_symbol(db: AsyncSession) -> list:
    """Fallback reconciliation: check each DB open order individually against Binance."""
    result = await db.execute(
        select(Order).where(and_(Order.status == "OPEN", Order.is_paper == False))
    )
    open_orders = result.scalars().all()
    if not open_orders:
        return []

    still_open_pairs = set()
    for order in open_orders:
        symbol = order.pair.replace('USDT', '/USDT:USDT')
        try:
            pos = await binance_service.get_position_for_symbol(symbol)
            if pos is not None:
                still_open_pairs.add(order.pair)
            else:
                logger.info(f"[RECONCILE_FALLBACK] {order.pair}: no position found on Binance")
        except Exception as e:
            logger.error(f"[RECONCILE_FALLBACK] {order.pair}: per-symbol check failed: {e}, keeping as OPEN")
            still_open_pairs.add(order.pair)

    return await _close_orphan_orders(db, still_open_pairs)


RECONCILE_MIN_ORDER_AGE_SECONDS = 60   # a just-opened row is never closed as EXTERNAL on a snapshot that may predate its fill


async def _close_orphan_orders(db: AsyncSession, binance_pairs: set) -> list:
    """Close DB orders whose pair is not in binance_pairs (not open on Binance).

    Each order is wrapped in its own try/except so a failure on one
    order never prevents the others from being reconciled.
    """
    result = await db.execute(
        select(Order).where(and_(Order.status == "OPEN", Order.is_paper == False))
    )
    open_orders = result.scalars().all()

    closed = []
    from sqlalchemy import inspect as _sa_inspect
    for order in open_orders:
        try:   # 🎯 (296, round 2 #12) a rollback after a failed booking expired every row of this session — re-read before use
            if _sa_inspect(order).expired_attributes:
                await db.refresh(order)
        except Exception as _rf_err:
            logger.error(f"[RECONCILE] order re-read failed ({_rf_err}) — skipped this pass")
            continue
        if order.pair not in binance_pairs:
            # Oct-2 (review of the live manual entry): the positions snapshot can predate a fill whose row is already committed —
            # closing that row as EXTERNAL and cancelling its safety stop would leave a real position naked and unknown. A row
            # younger than a minute is never judged; a genuine external close is picked up on the next pass.
            try:
                if order.opened_at is not None and 0 <= (datetime.utcnow() - order.opened_at.replace(tzinfo=None)).total_seconds() < RECONCILE_MIN_ORDER_AGE_SECONDS:
                    logger.info(f"[RECONCILE_SKIP] {order.pair} {order.direction}: opened < {RECONCILE_MIN_ORDER_AGE_SECONDS}s ago — not judged against an older snapshot")
                    continue
            except Exception:
                pass
            # Reconciler race guard: the bot publishes closing_in_progress=True
            # + close_initiated_at=NOW() before calling Binance.  If the flag is
            # fresh, skip — the bot's own close path is in flight and will
            # write the real exit reason.  Stale flags (>CLOSE_INTENT_STALE_SECONDS)
            # are ignored so a crashed close path can still be reconciled.
            if order.closing_in_progress and order.close_initiated_at is not None:
                _age = (datetime.utcnow() - order.close_initiated_at).total_seconds()
                if _age < CLOSE_INTENT_STALE_SECONDS:
                    logger.info(
                        f"[RECONCILE_SKIP] {order.pair} {order.direction}: bot close in progress "
                        f"(age={_age:.1f}s < {CLOSE_INTENT_STALE_SECONDS}s) — skipping EXTERNAL_CLOSE"
                    )
                    continue
                else:
                    logger.warning(
                        f"[RECONCILE_STALE_INTENT] {order.pair} {order.direction}: "
                        f"close-intent stale (age={_age:.1f}s > {CLOSE_INTENT_STALE_SECONDS}s) — "
                        f"proceeding as EXTERNAL_CLOSE (close path likely crashed)"
                    )
            # 🎯 (DECISION_LOG 296) a row that may carry a resting TP is settled + booked under the engine's close lock with the row RE-READ
            # (a resting-TP fill removes the position BEFORE any closing intent is published, so the gate's own close can be in flight right
            # now): already CLOSED / being closed → skipped ([RECONCILE_RACE_SKIPPED]); the booking commits inside the lock — one booking only.
            # Round 2: the slow reads (fill price, backstop status — the position is already gone) run BEFORE the lock, bounded at 3 s; under
            # the lock only the re-read, the settle, the backstop cancel and the commit. Rows with nothing recorded and the switch OFF never
            # take the lock (exactly as before this ship).
            _rtp_lock, _rtp_pre_px, _rtp_pre_bk, _rtp_pre_id = None, None, "unread", None
            if trading_engine.rtp_row_active(order):
                _rtp_pre_id = getattr(order, 'protective_tp_order_id', None)   # (321) the settle clears it — its fills stay out of the VWAP
                import services.trading_engine as _rtp_T
                _rtp_pre_px = await _get_actual_fill_price(order)
                if getattr(order, 'backstop_algo_id', None):
                    _rtp_pre_bk = await trading_engine._rtp_io(binance_service.query_backstop_stop(order.backstop_algo_id), f"{order.pair} backstop query")
                    if _rtp_pre_bk is None:   # 🛡 (816 review) one slow answer must not book a fired stop as EXTERNAL_CLOSE: read once more
                        _rtp_pre_bk = await trading_engine._rtp_io(binance_service.query_backstop_stop(order.backstop_algo_id), f"{order.pair} backstop query (2nd)")
                try:
                    await locked_commit(db)   # earlier rows' bookings are committed first: a rollback below only ever undoes THIS row
                except Exception as _pc_err:
                    logger.error(f"[RECONCILE] pre-lock commit failed: {_pc_err}")
                _rtp_lock = _rtp_T._close_lock
                await _rtp_lock.acquire()
                try:
                    await db.refresh(order)
                    _skip = order.status != "OPEN" or (order.closing_in_progress and order.close_initiated_at is not None and
                                                       (datetime.utcnow() - order.close_initiated_at).total_seconds() < CLOSE_INTENT_STALE_SECONDS)
                except Exception as _rr_err:
                    logger.error(f"[RECONCILE] {order.pair} #{order.id}: re-read failed ({_rr_err}) — skipped this pass")
                    _skip = True
                except BaseException:   # round-3: a cancelled task (shutdown) must never leak the global close lock
                    _rtp_lock.release()
                    raise
                if _skip:
                    _rtp_lock.release()
                    logger.warning(f"[RECONCILE_RACE_SKIPPED] {order.pair} #{order.id}: {getattr(order, 'status', '?')} / closing — the bot's own close "
                                   f"books it (resting-TP fill race)")
                    continue
            _rtp_tx = None
            try:
                exit_price = _rtp_pre_px if _rtp_pre_px is not None else await _get_actual_fill_price(order)

                # Reconciler simply marks orphan orders as EXTERNAL_CLOSE.
                # BROKER_SL / BROKER_TP labels were removed Apr 17 with the
                # protective-stops feature (the feature was never functional
                # for this account — see CLAUDE.md).
                order.status = "CLOSED"
                order.close_reason = "EXTERNAL_CLOSE"
                # Aug-11 🛡: if this order carried a resting broker backstop, ask Binance
                # whether it TRIGGERED — that close is the dead-man's brake firing while the
                # bot was down/blind. Recorded as BACKSTOP_STOP (own close_reason: rides the
                # CSV, close-reason tables and post-exit regret whitelists). STANDING RULE:
                # ANY live BACKSTOP_STOP = check for an OUTAGE first (deploy/crash/WS/ban); a fast
                # spike through both stops can also fire it (816).
                if getattr(order, 'backstop_algo_id', None):
                    try:
                        _bk_st = (_rtp_pre_bk if _rtp_pre_bk != "unread" else await binance_service.query_backstop_stop(order.backstop_algo_id))
                        _bk_seen = "Binance answer: " + (str({k: _bk_st.get(k) for k in ('algoStatus', 'actualOrderId', 'actualPrice', 'triggerTime', 'workingType')})
                                                         if isinstance(_bk_st, dict) else "unreadable")   # 🛡 (816) the evidence, either way
                        if algo_order_fired(_bk_st):
                            order.close_reason = "BACKSTOP_STOP"
                            logger.critical(f"[BACKSTOP_FIRED] {order.pair}: the resting exchange stop fired before the bot closed — recorded BACKSTOP_STOP "
                                            f"(algoId={order.backstop_algo_id} · {_bk_seen})")
                            # backstop fires get the 45min post-exit tracking: registered below, once the row is fully booked (DECISION_LOG 419)
                        else:
                            # review fix: NOT triggered (or unknown) → the resting stop is an
                            # orphan; cancel best-effort so it can never flatten a FUTURE
                            # position on the same pair at a stale trigger.
                            if _rtp_lock is not None:   # under the close lock: bounded (3 s)
                                await trading_engine._rtp_io(binance_service.cancel_backstop_stop(order.pair, order.backstop_algo_id), f"{order.pair} backstop cancel")
                            else:
                                await binance_service.cancel_backstop_stop(order.pair, order.backstop_algo_id)
                            logger.warning(f"[BACKSTOP_ORPHAN_CANCELED] {order.pair}: external close, backstop {'not triggered' if isinstance(_bk_st, dict) else 'status UNKNOWN (no answer)'} — canceled algoId={order.backstop_algo_id} · {_bk_seen}")
                    except Exception as _bk_q_err:
                        logger.error(f"[BACKSTOP_QUERY_FAILED] {order.pair}: {_bk_q_err}")
                # 🎯 (DECISION_LOG 296) a resting TP on the row: cancel + read it FIRST — a filled TP is the reason the position is gone
                _rtp_x = None
                if _rtp_lock is not None:   # every resting-TP row (an unrecorded placement included — the settle cancels the symbol's reduce-only orders)
                    try:
                        _rtp_x = await trading_engine._rtp_settle(order)
                    except Exception as _rtp_err:
                        logger.error(f"[RESTING_TP] {order.pair} #{order.id}: reconcile settle raised {_rtp_err!r}")
                        _rtp_x = None
                    if _rtp_x and _rtp_x.get('blocked'):
                        logger.critical(f"[RESTING_TP_CANCEL_FAILED] {order.pair} #{order.id}: position gone, resting TP unreadable — booked as "
                                        f"{order.close_reason}, notes RTP_SETTLE_BLOCKED; the orphan sweep cancels any leftover — reconcile vs Binance")
                        order.notes = ((order.notes + ' · ') if order.notes else '') + 'RTP_SETTLE_BLOCKED'   # the revert gate's accounting check finds it
                        trading_engine._rtp_mark_dirty(order.pair)   # the next open on this pair clears its reduce-only orders first
                        _rtp_x = None
                    # S7: an UNKNOWN placement (price recorded · id NULL · fill NULL) whose position vanished at ≈ the limit price → likely filled
                    try:
                        if (_rtp_x is None and getattr(order, 'protective_tp_order_id', None) is None and getattr(order, 'resting_tp_price', None)
                                and getattr(order, 'resting_tp_filled_qty', None) is None and exit_price
                                and abs(float(exit_price) / float(order.resting_tp_price) - 1) <= 0.001):
                            order.notes = ((order.notes + ' · ') if order.notes else '') + 'RTP_UNRECORDED_FILL?'
                            logger.critical(f"[RESTING_TP] {order.pair} #{order.id}: EXTERNAL_CLOSE at {exit_price} ≈ the unknown placement's limit "
                                            f"{order.resting_tp_price} — likely its fill (notes RTP_UNRECORDED_FILL?)")
                    except Exception:
                        pass
                # 🔎 (321, review) the settle cancelled TP ids the pre-lock read did not leave out (an unrecorded placement / a cleared id):
                # their fills are blended below via blend_exit — re-read the remainder's price without them (bounded; else the pre-lock price)
                _rtp_extra = [i for i in ((_rtp_x or {}).get('ids') or []) if str(i) != str(_rtp_pre_id or '')]
                _rtp_rest = float(order.quantity or 0) - float((_rtp_x or {}).get('filled') or 0)
                if _rtp_extra and float((_rtp_x or {}).get('filled') or 0) > 0 and _rtp_rest > 0:
                    _px2 = await trading_engine._rtp_io(_get_actual_fill_price(order, [_rtp_pre_id, *_rtp_extra], rest_qty=_rtp_rest, retry=False),
                                                        f"{order.pair} fill re-read")
                    if _px2:
                        exit_price = _px2
                trading_engine.rtp_forget(order.id)
                order.closed_at = datetime.utcnow()
                order.exit_price = exit_price
                _rtp_taker = getattr(config.trading_config, 'taker_fee', config.trading_config.trading_fee)
                _exit_fee_usd = order.exit_price * order.quantity * _rtp_taker
                if _rtp_x and float(_rtp_x.get('filled') or 0) > 0:
                    from services.resting_tp import blend_exit as _rtp_blend, rtp_row_reason as _rtp_reason_for   # 🎯 (310) MANUAL_TP / OVERRIDE_TP
                    _rtp_b = _rtp_blend(order.quantity, _rtp_x['filled'], _rtp_x.get('avg') or _rtp_x.get('lim'), exit_price,
                                        float(getattr(config.trading_config, 'maker_fee', 0.00018)), _rtp_taker)
                    order.resting_tp_filled_qty = float(_rtp_x['filled'])
                    if _rtp_b:
                        order.exit_price, _exit_fee_usd, order.exit_order_type = _rtp_b['price'], _rtp_b['fee'], _rtp_b['order_type']
                        if _rtp_x.get('full'):
                            order.close_reason = _rtp_reason_for(config.trading_config.thresholds, order, _rtp_x.get('lim') or _rtp_b['price'],
                                                                 float(getattr(config.trading_config, 'maker_fee', 0.00018)),
                                                                 trading_engine._rtp_entry_fee_pct(order))
                        logger.warning(f"[RESTING_TP_FILLED] {order.pair} #{order.id}: reconcile — {_rtp_b['filled_qty']}/{order.quantity} filled by the "
                                       f"resting TP → exit {order.exit_price:.8g} ({_rtp_b['order_type']}), reason {order.close_reason}")
                if order.direction == "LONG":
                    raw = (order.exit_price - order.entry_price) * order.quantity
                else:
                    raw = (order.entry_price - order.exit_price) * order.quantity
                fee = (order.entry_fee or 0) + _exit_fee_usd
                order.pnl = round(raw - fee, 4)
                notional = order.entry_price * order.quantity if order.quantity else 1
                order.pnl_percentage = round(((raw - fee) / notional) * 100, 4)
                order.exit_fee = round(_exit_fee_usd, 4)
                order.total_fee = round((order.entry_fee or 0) + order.exit_fee, 4)
                _pct_price_rc = order.pnl_percentage   # 💸 (DECISION_LOG 539 review) price-only, for the touch read below
                try:   # 💸 (539 review) reconciled closes (backstop / external / resting TP) carry funding inside pnl too: the accrued part now,
                    from services.paper_costs import fold_funding as _fold_fund   # the authoritative read in the post-close reconcile below
                    _fu_rc = float(order.funding_fee_usd or 0.0)
                    if _fu_rc:
                        order.pnl, order.pnl_percentage = _fold_fund(order.pnl, order.pnl_percentage, notional, _fu_rc)
                    order.funding_fee_usd, order.funding_in_pnl = round(_fu_rc, 6), True
                    _rc_ft = asyncio.create_task(trading_engine._funding_reconcile_async(order.id, order.pair, order.opened_at, order.closed_at, False))
                    trading_engine._bg_tasks.add(_rc_ft)
                    _rc_ft.add_done_callback(trading_engine._bg_tasks.discard)
                except Exception as _rc_fe:
                    logger.warning(f"[FUNDING] {order.pair} #{order.id}: reconciled-close funding fold skipped ({str(_rc_fe)[:80]})")
                await trading_engine._fresh_partials(order)   # 💥 (574 review I1) the partial_* columns as committed now
                order.pnl, order.pnl_percentage = trading_engine._fold_partial_close(order, order.pnl, order.pnl_percentage)   # 💥 (574) earlier liquidation / partial closes
                order.total_fee = round(float(order.total_fee or 0) + float(getattr(order, 'partial_fee_usd', None) or 0), 4)
                try:
                    trading_engine._register_post_exit_tracking(order, order.close_reason)   # (DECISION_LOG 419) every reconciled close (backstop, external, resting TP), once fully booked
                except Exception as _pe_reg_err:
                    logger.error(f"[POST_EXIT_REG_FAILED] {order.pair}: {_pe_reg_err}")
                trading_engine._touch_finalize(order, _pct_price_rc, order.close_reason)   # 🛑👁 (317, dual review) observe-only touch outcome (💸 539: price-only)

                tx = Transaction(
                    order_id=order.id, pair=order.pair,
                    action=f"CLOSE_{order.direction}", price=order.exit_price,
                    quantity=order.quantity, investment=order.investment,
                    leverage=order.leverage, notional_value=order.notional_value,
                    fee=order.exit_fee, order_type="EXTERNAL", is_paper=False
                )
                db.add(tx)
                _rtp_tx = tx
                if _rtp_lock is not None:
                    await locked_commit(db)   # 🎯 (296) committed INSIDE the close lock — the gate's close re-reads CLOSED and skips
                closed.append({"pair": order.pair, "direction": order.direction, "pnl": order.pnl, "id": order.id, "strategy": order.entry_strategy})
                logger.warning(f"[RECONCILE] {order.pair} {order.direction}: closed as {order.close_reason} @ {order.exit_price} (not found on Binance)")
            except Exception as e:
                logger.error(f"[RECONCILE] {order.pair} {order.direction}: failed to close orphan order {order.id}: {e}")
                # #12: a half-booked row must never ride the next row's commit — drop its Transaction and its pending changes
                try:
                    if _rtp_tx is not None and _rtp_tx in db:
                        db.expunge(_rtp_tx)
                    if _rtp_lock is not None:
                        await db.rollback()   # earlier rows were committed before the lock: this undoes only THIS row
                    else:
                        db.expire(order)
                except Exception as _ex_err:
                    logger.error(f"[RECONCILE] {order.pair}: cleanup after the failed booking: {_ex_err}")
            finally:
                if _rtp_lock is not None:
                    _rtp_lock.release()

    if closed:
        await locked_commit(db)
        async with _cache_lock:
            for info in closed:
                pair = info["pair"]
                _open_orders_cache[pair] = [
                    o for o in _open_orders_cache.get(pair, [])
                    if not (o.get('direction') == info["direction"])
                ]
        for info in closed:   # 🔒 (251, round-3 M6) an orphan FRENZY_WILLY closed here ends its hold: flush its block counts, forget its keys
            if (info.get("strategy") or "") == "FRENZY_WILLY" and info.get("id") is not None:
                try:
                    trading_engine._wh_spawn(trading_engine._willy_hold_flush(drop_wid=info["id"]))
                except Exception:
                    pass
    return closed


@app.post("/api/reconcile-positions")
async def reconcile_positions(db: AsyncSession = Depends(get_db)):
    """Close DB orders that are OPEN but no longer exist on Binance (orphan detection)."""
    await trading_engine.initialize(db)
    if trading_engine.is_paper_mode:
        raise HTTPException(400, "Reconciliation only works in live mode")

    closed = await _reconcile_open_orders(db)
    return {"closed": len(closed), "orders": closed}


# ----- Performance Metrics -----

@app.get("/api/performance")
async def get_performance(regime: str = None, window_hours: int = None,
                          from_date: str = None, to_date: str = None,
                          flip_source: str = None, direction: str = None, cell_source: str = None,
                          origin: str = None, alpha: str = None, db: AsyncSession = Depends(get_db)):
    """Get closed orders performance metrics, optionally filtered by macro trend regime and/or time window.

    origin: str (Oct-20, DECISION_LOG 323) — ALL (default) · BOT (the bot's own entries; trades the operator edited / closed by hand
                  stay in, counted in origin_touched) · MANUAL (🖐 pop-up entries + positions adopted from Binance). A filtered view's
                  return multiple / daily compound keep the REAL starting capital and drop only the other side's P&L.

    window_hours: int — restrict to trades closed within the last N hours (e.g., 24=last day, 168=last week).
                  None / 0 / negative = no time filter (default).
    from_date / to_date: str (ISO YYYY-MM-DD) — restrict to trades closed within [from_date 00:00 UTC,
                  to_date 23:59:59 UTC]. Both required for the date range to apply; takes precedence
                  over window_hours when both provided.
    flip_source: str (Jun 16) — restrict the pool by entry-strategy source so every table re-slices
                  for one flip sleeve in isolation. Values: a source name (FAN_RATIO_GATE /
                  LONG_UNMATCHED_ONLY / PAIR_RSI_OB → entry_strategy startswith "FLIP:<name>"),
                  "FLIP" (all flips), "MOMENTUM" (non-flip only). None / "" / "ALL" = no filter.
    cell_source: str (Jul 30) — slice by cell_multiplier_source (the orthogonal doors/multipliers
                  axis; composes with flip_source). Values: "FULLSIZE" (exclude every *_PROBE /
                  FGP_* ticket = the de-noised real-money book), "PLAIN" (no cell tag = the
                  un-multiplied base book), or an exact cell tag (NONEXP_CALM3D / UNMATCHED / W2 ...).
                  None / "" / "ALL" = no filter.
    alpha: str (Nov-4, DECISION_LOG 466) — ALPHA = trades stamped Binance-Alpha at entry (entry_pair_alpha True) · NON_ALPHA = every other
                  trade (stamped False or unstamped). None / "" = no filter.
    """
    await trading_engine.initialize(db)

    try:
        out = await _compute_performance(db, regime=regime, window_hours=window_hours,
                                         from_date=from_date, to_date=to_date, flip_source=flip_source,
                                         direction=direction, cell_source=cell_source, origin=origin, alpha=alpha)
    except Exception as e:
        logger.error(f"[PERF] Unhandled error in get_performance: {e}\n{traceback.format_exc()}")
        out = {
            "total_trades": 0, "total_longs": 0, "total_shorts": 0,
            "total_wins": 0, "total_losses": 0,
            "win_rate": 0, "win_rate_longs": 0, "win_rate_shorts": 0,
            "avg_win": 0, "avg_win_long": 0, "avg_win_short": 0,
            "avg_loss": 0, "avg_loss_long": 0, "avg_loss_short": 0,
            "expectancy": 0, "expectancy_pct": 0,
            "best_win_long": 0, "best_win_short": 0,
            "worst_loss_long": 0, "worst_loss_short": 0,
            "total_pnl": 0, "total_pnl_percentage": 0,
            "total_pnl_notional_percentage": 0,
            "total_investment_notional": 0, "total_investment_value": 0,
            "total_investment_long_notional": 0, "total_investment_long_value": 0,
            "total_investment_short_notional": 0, "total_investment_short_value": 0,
            "total_fees": 0,
            "avg_duration": "00:00:00", "avg_duration_long": "00:00:00", "avg_duration_short": "00:00:00",
            "avg_leverage": 0, "return_multiple": 0, "daily_compound_return": 0,
            "runtime_days": 0,
            "by_confidence": {}, "by_macro_trend": {}, "outcome_distribution": [],
            "gap_performance": [], "ema58_gap_performance": [],
            "ema813_gap_performance": [], "ema_fan_accel_performance": [], "rsi_performance": [], "range_position_performance": [], "adx_delta_performance": [], "neg_di_performance": [], "pos_di_performance": [], "adx_performance": [], "adx_direction_performance": [], "rsi_direction_performance": [], "stretch_performance": [],
            "pair_slope_performance": [], "btc_slope_performance": [], "pair_ema20_ema50_gap_performance": [], "btc_ema20_ema50_gap_performance": [], "btc_adx_performance": [], "btc_adx_direction_performance": [], "btc_rsi_direction_performance": [], "btc_rsi_direction_30m_performance": [], "btc_volatility_performance": [], "btc_rsi_1h_direction_performance": [], "btc_vol_adx_crosstab": [], "btc_rsi_1h_5m_crosstab": [], "adx_dir_crosstab": [], "rsi_dir_crosstab": [], "btc_rsi_30m_5m_crosstab": [], "range_pos_btc_rsi_dir_crosstab": [], "range_pos_pair_rsi_dir_crosstab": [], "pair_slope_adx_crosstab": [], "btc_slope_adx_crosstab": [], "adx_delta_btc_adx_crosstab": [], "btc_gap_btc_adx_crosstab": [], "pair_gap_pair_adx_crosstab": [],
            "btc_rsi_performance": [], "btc_rsi_adx_crosstab": [], "quality_score_performance": [],
            "regime_performance": [], "regime_transition_performance": [],
            "by_close_reason": {},
            "stop_loss_deep_dive": {"total_sl_trades": 0, "be_was_active": {"count": 0}, "positive_no_be": {"count": 0}, "never_positive": {"count": 0}, "avg_peak_all_sl": 0},
            "winning_trades_drawdown": [], "trough_recovery": [],
            "never_positive_deep_dive": [],
            "performance_over_time": [],
            "recovery_hold": {"n": 0, "better": 0, "worse": 0, "delta_pct": 0.0, "delta_usd": 0.0, "by_reason": [], "trades": []},
            "hold_time_expectancy": [],
            "entry_conditions_by_reason": [],
            "entry_conditions_by_outcome": [],
            "entry_conditions_by_strategy": [],
            "entry_conditions_by_strategy_outcome": [],
            "spike_fires": [],
            "spike_summary": [],
            "bullrun_rows": [],
            "bullrun_monitor": None,
            "bullrun_periods": [],
            "bearrun_rows": [],
            "bearrun_monitor": None,
            "bearrun_periods": [],
            "surge_rows": [],
            "surge_triggers": [],
            "surge_monitor": None,
            "frenzy_rows": [],
            "lite_c_rows": [],
            "depth_capacity_rows": [],
            "frenzy_flags": [],
            "post_exit_regret_deep_dive": [], "post_exit_untracked": [],
            "frenzy_monitor": None,
            "multiplier_cell_performance": {"longs": [], "shorts": [], "summary": {}},
            "pattern_cell_performance": {"rules": [], "summary": {}},
            "pattern_4cohort_coverage": {"cohorts": [], "total": {}},
            "pattern_c_combo_tracker": {"rows": [], "tracker": "C"},
            "pattern_w_combo_tracker": {"rows": [], "tracker": "W"},
            "pattern_cw_combo_tracker": {"rows": [], "tracker": "CW"},
            "period_performance": [],
            "equity_curve": [],
            "pnl_distribution": [],
            "pnl_distribution_stats": None,
            "mae_mfe": [],
            "sleeve_performance": [],
            "sleeve_curve_base": None,
            "strategy_performance": [],
            "hourly_performance": [],
            "daily_performance": [],
            "day_time_heatmap": [],
            "_error": str(e)
        }
    # 🧹 (DL 346, review) the all-zeros fallback still paints the Sleeve "(off)" marks (config-only; whole-book counts unknown → 0)
    if isinstance(out, dict) and "sleeve_filter_status" not in out:
        out.setdefault("cell_source_options", [])
        try:
            out["sleeve_filter_status"] = _sleeve_filter_status(getattr(getattr(config, 'trading_config', None), 'thresholds', None), [])
        except Exception as _sfe:
            logger.warning(f"[PERF] fallback sleeve_filter_status failed: {_sfe}")
            out["sleeve_filter_status"] = {}
    # ⛔ (DECISION_LOG 343) the active "block bot trades" state, printed by BOTH text exports (D12). Its own guard: a failure here never
    # zeroes the performance payload; None = unreadable (the exports say so), [] = no block.
    try:
        if isinstance(out, dict):
            out["manual_block"] = await trading_engine.manual_block_state(db)
    except Exception as _mb_err:
        logger.error(f"[PERF] manual block state failed: {_mb_err}")
        try:
            out["manual_block"] = None
        except Exception:
            pass
    return out


def _compute_entry_type_stats(orders, signal_expired_orders=None):
    """Compute performance breakdown by entry order type (MAKER / TAKER / TAKER_FALLBACK).

    Amendment #7 (Apr 18): if signal_expired_orders is provided, include a
    SIGNAL_EXPIRED row showing aborted-entry count by confidence. These trades
    have pnl=0 by definition (never entered), so WR/PnL fields stay at 0.
    """
    taker_fee_rate = getattr(config.trading_config, 'taker_fee', config.trading_config.trading_fee)
    groups = {}
    for o in orders:
        etype = getattr(o, 'entry_order_type', None) or "TAKER"
        if etype not in groups:
            groups[etype] = {"trades": [], "pnl_sum": 0, "fee_sum": 0, "wins": 0, "by_confidence": {}}
        groups[etype]["trades"].append(o)
        groups[etype]["pnl_sum"] += (o.pnl or 0)
        groups[etype]["fee_sum"] += (o.total_fee or 0)
        if (o.pnl or 0) > 0:
            groups[etype]["wins"] += 1
        conf = getattr(o, 'confidence', 'UNKNOWN') or 'UNKNOWN'
        groups[etype]["by_confidence"][conf] = groups[etype]["by_confidence"].get(conf, 0) + 1

    # Include SIGNAL_EXPIRED (aborted entries) as a synthetic row
    if signal_expired_orders:
        groups["SIGNAL_EXPIRED"] = {"trades": [], "pnl_sum": 0, "fee_sum": 0, "wins": 0, "by_confidence": {}}
        for o in signal_expired_orders:
            groups["SIGNAL_EXPIRED"]["trades"].append(o)
            conf = getattr(o, 'confidence', 'UNKNOWN') or 'UNKNOWN'
            groups["SIGNAL_EXPIRED"]["by_confidence"][conf] = groups["SIGNAL_EXPIRED"]["by_confidence"].get(conf, 0) + 1

    # Total used as denominator for pct_of_total. SIGNAL_EXPIRED rows aren't in
    # `orders` (synthetic row), so include their count in the denom — otherwise
    # SIGNAL_EXPIRED count / closed-only total can exceed 100% in regime slices
    # where aborts > closes (the historical 315.4% bug from May 1). Including
    # them keeps all pct values internally consistent and bounded ≤100%.
    total_trades = len(orders) + (len(signal_expired_orders) if signal_expired_orders else 0)
    result = {}
    for etype, data in groups.items():
        count = len(data["trades"])
        avg_entry_fee = sum(o.entry_fee or 0 for o in data["trades"]) / count if count else 0
        # Fee savings: difference vs what fees would be if entry was also taker
        if etype == "MAKER":
            hypothetical_taker_entry_fees = sum(
                (o.entry_price * o.quantity * taker_fee_rate) for o in data["trades"]
            )
            actual_entry_fees = sum(o.entry_fee or 0 for o in data["trades"])
            fee_savings = hypothetical_taker_entry_fees - actual_entry_fees
        else:
            fee_savings = 0

        result[etype] = {
            "trades": count,
            "pct_of_total": round(count / total_trades * 100, 1) if total_trades else 0,
            "win_rate": round(data["wins"] / count * 100, 1) if count else 0,
            "avg_pnl_pct": round(sum(o.pnl_percentage or 0 for o in data["trades"]) / count, 2) if count else 0,
            "avg_pnl_usd": round(data["pnl_sum"] / count, 2) if count else 0,
            "total_pnl": round(data["pnl_sum"], 2),
            "avg_entry_fee": round(avg_entry_fee, 4),
            "total_fees": round(data["fee_sum"], 2),
            "fee_savings": round(fee_savings, 2),
            "by_confidence": data["by_confidence"],
        }
    return result


def _compute_signal_expired_breakdown(signal_expired_orders):
    """Aggregate SIGNAL_EXPIRED rows by reason category.

    Amendment #7 (Apr 18) persists each aborted entry as an Order with
    close_reason='SIGNAL_EXPIRED:<reason>'. This function buckets those
    by reason category (signal_flipped / confidence_lost / btc_adx_direction
    / btc_adx_out_of_range / btc_rsi_out_of_range / other) and includes
    direction + confidence breakdowns per category.

    Returns list of dicts sorted by count descending, with each row:
      { category, count, pct_of_total, longs, shorts, by_confidence,
        sample_reasons (top 3 specific reason strings in this category) }

    Used at the 200-trade analysis to identify the dominant cause of
    signal expirations and decide which filter or timeout to adjust.
    """
    if not signal_expired_orders:
        return []

    def _categorize(raw_reason: str) -> str:
        # raw_reason example: "signal_flipped_LONG_to_NO_TRADE", "btc_adx_out_of_range_27.3"
        if not raw_reason:
            return "Other"
        if raw_reason.startswith("signal_flipped_"):
            return "Signal Flipped"
        if raw_reason == "confidence_lost":
            return "Confidence Lost"
        if raw_reason.startswith("btc_adx_direction_"):
            return "BTC ADX Direction Flipped"
        if raw_reason.startswith("btc_adx_out_of_range"):
            return "BTC ADX Out of Range"
        if raw_reason.startswith("btc_rsi_out_of_range"):
            return "BTC RSI Out of Range"
        return "Other"

    total = len(signal_expired_orders)
    buckets = {}

    for o in signal_expired_orders:
        # close_reason = "SIGNAL_EXPIRED:<actual_reason>"
        cr = o.close_reason or ""
        raw_reason = cr.split(":", 1)[1] if ":" in cr else cr
        category = _categorize(raw_reason)

        if category not in buckets:
            buckets[category] = {
                "count": 0,
                "longs": 0,
                "shorts": 0,
                "by_confidence": {},
                "reason_counts": {},
                "wait_seconds": [],  # May 2: per-row wait time before re-validation killed entry
            }
        b = buckets[category]
        b["count"] += 1
        if (o.direction or "LONG") == "LONG":
            b["longs"] += 1
        else:
            b["shorts"] += 1
        conf = o.confidence or "UNKNOWN"
        b["by_confidence"][conf] = b["by_confidence"].get(conf, 0) + 1
        b["reason_counts"][raw_reason] = b["reason_counts"].get(raw_reason, 0) + 1
        # May 2: capture wait_seconds = closed_at - opened_at. Pre-enrichment rows
        # have opened_at == closed_at (wait=0); skip them so historical zeros don't
        # pollute the median.
        if o.opened_at and o.closed_at:
            wait_s = (o.closed_at - o.opened_at).total_seconds()
            if wait_s > 0:
                b["wait_seconds"].append(wait_s)

    rows = []
    for category, b in buckets.items():
        # Numeric-suffixed reasons (btc_rsi_out_of_range_X.X, btc_adx_out_of_range_X.X)
        # have a unique value embedded per trade — top-3 only captures the rare
        # repeats. Detect those, parse the numeric, show count + range + avg
        # for the whole prefix instead of cherry-picking 3 values out of 18.
        # Discrete reasons (signal_flipped_*, confidence_lost, btc_adx_direction_*)
        # repeat exactly, so top-3 captures their distribution well.
        numeric_groups = {}  # prefix -> list of values
        discrete_counts = {}
        for raw_reason, n in b["reason_counts"].items():
            # Try to detect "<prefix>_<float>" pattern
            parts = raw_reason.rsplit("_", 1)
            if len(parts) == 2:
                try:
                    val = float(parts[1])
                    prefix = parts[0]
                    numeric_groups.setdefault(prefix, []).extend([val] * n)
                    continue
                except ValueError:
                    pass
            discrete_counts[raw_reason] = discrete_counts.get(raw_reason, 0) + n

        sample_reasons = []
        # Numeric groups: show prefix with N + range + avg
        for prefix, vals in numeric_groups.items():
            n = len(vals)
            vmin = min(vals)
            vmax = max(vals)
            vavg = sum(vals) / n
            sample_reasons.append(f"{prefix} (N={n}, range {vmin:.1f}-{vmax:.1f}, avg {vavg:.1f})")
        # Discrete reasons: top 3 by count
        top_discrete = sorted(discrete_counts.items(), key=lambda x: x[1], reverse=True)[:3]
        for r, n in top_discrete:
            sample_reasons.append(f"{r} ({n})")

        # May 2: wait-time distribution (median / p90 / max) — None when no
        # post-enrichment rows in this bucket yet.
        waits = sorted(b.get("wait_seconds", []))
        if waits:
            n = len(waits)
            median_wait = waits[n // 2] if n % 2 == 1 else (waits[n // 2 - 1] + waits[n // 2]) / 2
            p90_idx = max(0, min(n - 1, int(round(0.9 * (n - 1)))))
            p90_wait = waits[p90_idx]
            max_wait = waits[-1]
            wait_n = n
        else:
            median_wait = p90_wait = max_wait = None
            wait_n = 0

        rows.append({
            "category": category,
            "count": b["count"],
            "pct_of_total": round(b["count"] / total * 100, 1) if total else 0,
            "longs": b["longs"],
            "shorts": b["shorts"],
            "by_confidence": b["by_confidence"],
            "sample_reasons": sample_reasons,
            "wait_n": wait_n,
            "median_wait": round(median_wait, 1) if median_wait is not None else None,
            "p90_wait": round(p90_wait, 1) if p90_wait is not None else None,
            "max_wait": round(max_wait, 1) if max_wait is not None else None,
        })

    rows.sort(key=lambda r: r["count"], reverse=True)
    return rows


def _compute_exit_type_stats(orders):
    """Compute performance breakdown by exit order type (MAKER / TAKER / TAKER_FALLBACK) with close reason."""
    taker_fee_rate = getattr(config.trading_config, 'taker_fee', config.trading_config.trading_fee)
    groups = {}
    for o in orders:
        etype = getattr(o, 'exit_order_type', None) or "TAKER"
        if etype not in groups:
            groups[etype] = {"trades": [], "pnl_sum": 0, "fee_sum": 0, "wins": 0, "close_reasons": {}, "by_confidence": {}}
        groups[etype]["trades"].append(o)
        groups[etype]["pnl_sum"] += (o.pnl or 0)
        groups[etype]["fee_sum"] += (o.total_fee or 0)
        if (o.pnl or 0) > 0:
            groups[etype]["wins"] += 1
        cr = (o.close_reason or "UNKNOWN").split(" ")[0]
        groups[etype]["close_reasons"][cr] = groups[etype]["close_reasons"].get(cr, 0) + 1
        conf = getattr(o, 'confidence', 'UNKNOWN') or 'UNKNOWN'
        groups[etype]["by_confidence"][conf] = groups[etype]["by_confidence"].get(conf, 0) + 1

    total_trades = len(orders)
    result = {}
    for etype, data in groups.items():
        count = len(data["trades"])
        avg_exit_fee = sum(o.exit_fee or 0 for o in data["trades"]) / count if count else 0
        if etype in ("MAKER", "MAKER+TAKER"):   # 🎯 (296) a blended row: Q·p_blend·taker − its fee = exactly the maker part's saving
            hypothetical_taker_exit_fees = sum(
                ((o.exit_price or o.entry_price) * o.quantity * taker_fee_rate) for o in data["trades"]
            )
            actual_exit_fees = sum(o.exit_fee or 0 for o in data["trades"])
            fee_savings = hypothetical_taker_exit_fees - actual_exit_fees
        else:
            fee_savings = 0

        result[etype] = {
            "trades": count,
            "pct_of_total": round(count / total_trades * 100, 1) if total_trades else 0,
            "win_rate": round(data["wins"] / count * 100, 1) if count else 0,
            "avg_pnl_pct": round(sum(o.pnl_percentage or 0 for o in data["trades"]) / count, 2) if count else 0,
            "avg_pnl_usd": round(data["pnl_sum"] / count, 2) if count else 0,
            "total_pnl": round(data["pnl_sum"], 2),
            "avg_exit_fee": round(avg_exit_fee, 4),
            "total_fees": round(data["fee_sum"], 2),
            "fee_savings": round(fee_savings, 2),
            "by_close_reason": data["close_reasons"],
            "by_confidence": data["by_confidence"],
        }
    return result


def _compute_period_performance(orders):
    """Compute performance summary for rolling time periods."""
    from datetime import timezone
    now = datetime.utcnow().replace(tzinfo=timezone.utc)

    periods = [
        ("Last 6h", timedelta(hours=6)),
        ("Last 12h", timedelta(hours=12)),
        ("1 Day", timedelta(days=1)),
        ("2 Days", timedelta(days=2)),
        ("3 Days", timedelta(days=3)),
        ("5 Days", timedelta(days=5)),
        ("7 Days", timedelta(days=7)),
        ("15 Days", timedelta(days=15)),
        ("30 Days", timedelta(days=30)),
    ]

    timed = []
    for o in orders:
        if o.closed_at:
            ca = o.closed_at.replace(tzinfo=timezone.utc) if o.closed_at.tzinfo is None else o.closed_at
            timed.append((o, ca))

    result = []
    for label, delta in periods:
        cutoff = now - delta
        bucket = [o for o, ca in timed if ca >= cutoff]
        result.append(_period_stats(label, bucket))

    # ── MTD → EOM row (Aug-4, operator design): calendar-month window between "30 Days"
    # and "Total". Normal columns = month-to-date stats (UTC-3 day convention, matching the
    # daily tables; the orders table only holds the current experiment, so paper resets clip
    # the window naturally). The `eom` sub-dict powers the FIXED-DATE Projected Balance cell
    # client-side: balance × (1 + MTD-DCR)^days_left — same question every day, converging
    # to the actual balance on the last day of the month. Client shows "—" until >=4 active
    # trading days (early-month compounding is noise).
    from datetime import timezone as _tz_eom
    import calendar as _cal_eom
    _UTC3 = _tz_eom(timedelta(hours=-3))
    _now_l = now.astimezone(_UTC3)
    _m_start = _now_l.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    _last_day = _cal_eom.monthrange(_now_l.year, _now_l.month)[1]
    _m_end = _now_l.replace(day=_last_day, hour=23, minute=59, second=59)
    _mtd = [o for o, ca in timed if ca.astimezone(_UTC3) >= _m_start]
    _mtd_row = _period_stats(f"MTD→{_now_l.strftime('%b')}{_last_day}", _mtd)
    _mtd_row["eom"] = {
        "active_days": len({ca.astimezone(_UTC3).date().isoformat() for o, ca in timed if ca.astimezone(_UTC3) >= _m_start}),
        "days_elapsed": round(max((_now_l - _m_start).total_seconds() / 86400.0, 1e-6), 3),
        "days_left": round(max((_m_end - _now_l).total_seconds() / 86400.0, 0.0), 2),
        "mtd_pnl": _mtd_row["total_pnl"],
    }
    result.append(_mtd_row)
    result.append(_period_stats("Total", [o for o, _ in timed]))
    return result


def _period_stats(label, trades):
    count = len(trades)
    if count == 0:
        return {"period": label, "count": 0, "longs": 0, "shorts": 0,
                "win_rate": 0, "avg_pnl_pct": 0, "total_pnl": 0, "profit_factor": 0,
                "total_fees": 0, "total_investment": 0, "total_notional": 0,
                "pnl_over_inv": 0, "pnl_over_not": 0, "total_funding": 0}
    longs = sum(1 for o in trades if o.direction == "LONG")
    shorts = count - longs
    wins = [o for o in trades if (o.pnl or 0) > 0]
    win_rate = round(len(wins) / count * 100, 1)
    avg_pnl_pct = round(sum(o.pnl_percentage or 0 for o in trades) / count, 4)
    total_pnl = round(sum(o.pnl or 0 for o in trades), 2)
    total_fees = round(sum(o.total_fee or 0 for o in trades), 2)
    # 💸 (DECISION_LOG 539) funding already inside the P&L of these rows (negative = paid) — shown on its own, never added again
    total_funding = round(sum((getattr(o, 'funding_fee_usd', None) or 0) for o in trades if getattr(o, 'funding_in_pnl', None)), 2)
    total_investment = round(sum(o.investment or 0 for o in trades), 2)
    total_notional = round(sum(o.notional_value or 0 for o in trades), 2)
    pnl_over_inv = round(total_pnl / total_investment * 100, 2) if total_investment > 0 else 0
    pnl_over_not = round(total_pnl / total_notional * 100, 4) if total_notional > 0 else 0
    total_wins_usd = sum(o.pnl for o in trades if (o.pnl or 0) > 0)
    total_losses_usd = abs(sum(o.pnl for o in trades if (o.pnl or 0) < 0))
    profit_factor = round(total_wins_usd / total_losses_usd, 2) if total_losses_usd > 0 else (999 if total_wins_usd > 0 else 0)
    # Slippage stats — COMBINED entry+exit per trade (operator Aug-27: % and $ must share one calculation).
    # Per-trade combined % = entry_slippage_pct + exit_slippage_pct (each signed vs decision price, missing leg = 0);
    # Slip $ = Σ combined% × notional (slippage is measured on price ⇒ scales with notional, like fees).
    slippage_trades = [o for o in trades if o.exit_slippage_pct is not None or o.entry_slippage_pct is not None]
    _slip_comb = [((o.entry_slippage_pct or 0.0) + (o.exit_slippage_pct or 0.0)) for o in slippage_trades]
    avg_slippage_pct = round(sum(_slip_comb) / len(_slip_comb), 4) if slippage_trades else None
    total_slippage_usd = round(sum(((o.entry_slippage_pct or 0.0) + (o.exit_slippage_pct or 0.0)) / 100.0 * (o.notional_value or 0.0)
                                   for o in slippage_trades), 2) if slippage_trades else None
    return {
        "period": label, "count": count, "longs": longs, "shorts": shorts,
        "win_rate": win_rate, "avg_pnl_pct": avg_pnl_pct, "total_pnl": total_pnl,
        "profit_factor": profit_factor, "total_fees": total_fees,
        "total_investment": total_investment, "total_notional": total_notional,
        "pnl_over_inv": pnl_over_inv, "pnl_over_not": pnl_over_not,
        "avg_slippage_pct": avg_slippage_pct, "total_slippage_usd": total_slippage_usd, "slippage_count": len(slippage_trades),
        "total_funding": total_funding,
    }


def _compute_equity_curve(orders):
    """Compute cumulative P&L curve trade by trade."""
    from datetime import timezone
    UTC_MINUS_3 = timezone(timedelta(hours=-3))
    timed = [(o, o.closed_at.replace(tzinfo=timezone.utc) if o.closed_at.tzinfo is None else o.closed_at)
             for o in orders if o.closed_at is not None]
    if not timed:
        return []
    timed.sort(key=lambda x: x[1])
    result = []
    cum_all = 0
    cum_long = 0
    cum_short = 0
    for i, (o, ct) in enumerate(timed):
        pnl = o.pnl or 0
        cum_all += pnl
        if o.direction == "LONG":
            cum_long += pnl
        else:
            cum_short += pnl
        local_time = ct.astimezone(UTC_MINUS_3)
        result.append({
            "trade_num": i + 1,
            "pnl": round(pnl, 2),
            "cumulative": round(cum_all, 2),
            "cum_long": round(cum_long, 2),
            "cum_short": round(cum_short, 2),
            "direction": o.direction,
            "sleeve": _sleeve_label(getattr(o, 'entry_strategy', None), o.direction, getattr(o, 'import_source', None)),   # 📐 (869) the per-sleeve chart
            "timestamp": local_time.strftime("%m/%d %H:%M"),
            "ts": int(ct.timestamp() * 1000),   # 📊 (DECISION_LOG 494) the chart's real-time x axis
        })
    return result


def _equity_curve_stats(curve, start_balance=None):
    """📊 (DECISION_LOG 494) the Equity Curve strip, one source for the UI and BOTH exports: peak / max drawdown / final in $
    (the run starts at 0, so an opening loss is drawdown too) and max drawdown as % of the account at that peak = start balance +
    peak realised P&L. `start_balance` None (a filtered view: window / regime / direction / origin …) → no %, the base is unknown."""
    if not curve:
        return None
    peak = 0.0; dd = 0.0; dd_pct = None
    for p in curve:
        v = float(p.get("cumulative") or 0.0)
        peak = max(peak, v)
        dd = min(dd, v - peak)
        if start_balance is not None and (start_balance + peak) > 0:
            x = (v - peak) / (start_balance + peak) * 100.0
            dd_pct = x if dd_pct is None else min(dd_pct, x)
    return {"peak": round(peak, 2), "max_dd": round(dd, 2), "max_dd_pct": (round(dd_pct, 2) if dd_pct is not None else None),
            "final": round(float(curve[-1].get("cumulative") or 0.0), 2), "trades": len(curve)}


# 📊 (DECISION_LOG 765) sleeve keys for the P&L histogram — FIXED order (the UI colours follow the key, never the rank); anything else → OTHER
PNL_DIST_SLEEVES = ("EXHAUSTION_SHORT", "DISTRIBUTION_SHORT", "FLATBASE_SHORT", "NOSPOT_SHORT",
                    "FRENZY_WILLY_HT", "FRENZY_WILLY", "ENCORE_LONG")


def _compute_pnl_distribution(orders):
    """Histogram of trade P&L%.

    Dec 15, 2026 (DECISION_LOG 765, operator: "any ideas to improve this chart?"): UNIFORM 1 % bins over a FIXED −12 … +12 % frame
    (was 0.5 % over −5 … +8, DL 494): today's stops sit at −4 … −6 (ATR-capped) and −10 (Flatbase / Encore), the TPs at +5 … +10 — the old
    frame put 57 of B30's 169 trades in the "< −5" bar. Each bucket also carries `by_sleeve` {sleeve: count} (PNL_DIST_SLEEVES, else OTHER)
    so the UI stacks by sleeve; count_long / count_short stay for older readers.
      • Overflow bins ALWAYS present at both ends (< −12 / ≥ +12) so the frame never changes width; their counts are printed on top.
      • Each bucket carries BOTH a compact lower-edge `label` (axis) and a full `label_range` (tooltip).
      • Bins are [lo, hi); a NaN % counts as 0.
    """
    closed = [o for o in orders if o.pnl_percentage is not None]
    if not closed:
        return []
    lo_edge, hi_edge, width = -12.0, 12.0, 1.0
    n_bins = int(round((hi_edge - lo_edge) / width))
    edges = [round(lo_edge + i * width, 2) for i in range(n_bins + 1)]

    def _pct(o):
        v = float(o.pnl_percentage or 0.0)
        return 0.0 if v != v else v

    def _sleeve(o):
        s = str(getattr(o, "entry_strategy", "") or "")
        return s if s in PNL_DIST_SLEEVES else "OTHER"

    def _row(rows, lo, hi, label, label_range, overflow):
        by = {}
        for o in rows:
            k = _sleeve(o)
            by[k] = by.get(k, 0) + 1
        return {"label": label, "label_range": label_range, "lo": lo, "hi": hi, "count": len(rows),
                "count_long": sum(1 for o in rows if o.direction == "LONG"),
                "count_short": sum(1 for o in rows if o.direction == "SHORT"),
                "by_sleeve": by, "overflow": overflow}

    buckets = [_row([o for o in closed if _pct(o) < lo_edge], -999, lo_edge, f"<{lo_edge:+.0f}", f"< {lo_edge:+.2f}%", True)]
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        buckets.append(_row([o for o in closed if lo <= _pct(o) < hi], lo, hi, f"{lo:+.0f}", f"{lo:+.2f}% to {hi:+.2f}%", False))
    buckets.append(_row([o for o in closed if _pct(o) >= hi_edge], hi_edge, 999, f"≥{hi_edge:+.0f}", f"≥ {hi_edge:+.2f}%", True))
    return buckets


def _compute_pnl_distribution_stats(orders):
    """Summary stats that SUBSTANTIATE the 'asymmetric payoff' caption (Jul 1, 2026): N, win-rate,
    mean/expectancy (per-trade E[P&L%] == mean), median, avg win, avg loss, and the payoff ratio
    (avg win / |avg loss|). Computed from RAW pnl_percentage (not the binned counts, which lose
    precision). Returns None when there are no closed trades."""
    import statistics as _st
    vals = [o.pnl_percentage for o in orders if o.pnl_percentage is not None]
    vals = [0.0 if v != v else v for v in vals]   # (DL 765) NaN % → 0, as the histogram (a NaN would poison the JSON)
    n = len(vals)
    if n == 0:
        return None
    wins = [v for v in vals if v > 0]
    losses = [v for v in vals if v < 0]
    mean = sum(vals) / n
    avg_win = (sum(wins) / len(wins)) if wins else None
    avg_loss = (sum(losses) / len(losses)) if losses else None  # negative
    payoff = (avg_win / abs(avg_loss)) if (avg_win is not None and avg_loss) else None
    return {
        "n": n,
        "wr": round(100.0 * len(wins) / n, 1),
        "mean": round(mean, 3),          # == per-trade expectancy in %
        "median": round(_st.median(vals), 3),
        "avg_win": round(avg_win, 3) if avg_win is not None else None,
        "avg_loss": round(avg_loss, 3) if avg_loss is not None else None,
        "payoff": round(payoff, 2) if payoff is not None else None,
        # 📊 (DECISION_LOG 494) the WR this payoff needs to break even = |avg loss| / (avg win + |avg loss|)
        "breakeven_wr": (round(100.0 * abs(avg_loss) / (avg_win + abs(avg_loss)), 1)
                         if (avg_win is not None and avg_loss is not None and (avg_win + abs(avg_loss)) > 0) else None),
    }


# 🌊 Aug-21 gate 57 v2 cohort floor (operator): every sleeve stat and BOTH kill bars count only fills opened at/after
# the off-24h gate deploy (835f389). One constant — referenced by the sleeve scoreboard AND the periods builder.
G57V2_TS = datetime(2026, 8, 21, 19, 16, 0)
G57V3_TS = datetime(2026, 8, 22, 21, 53, 0)  # Aug-22 (15): BTC-leader gate deploy (EB Ready 21:53:18 UTC) — post-gate cohort floor


def _bullrun_monitor_payload():
    """🌊 Aug 21 gate 57: monitor state + flip history for the Bull-Run table header (in-memory
    engine global — flips reset on redeploy, but every flip is also logger.critical'd so the
    log stream is the durable record; sleeve P&L rows come from the DB and persist)."""
    try:
        from services.trading_engine import _bullrun_monitor as _brm
        # Aug-24 tripwire: the operator saw a GREEN-format chip at the 12:55 REARM transition (unreproduced).
        # If the payload is about to claim GREEN while the engine flag disagrees, scream with the full dict.
        try:
            if _brm.get("state") == "GREEN" and not _brm.get("green"):
                logger.critical(f"[BULLRUN_PAYLOAD] INCONSISTENT: state=GREEN but green flag False — {dict(_brm)}")
        except Exception:
            pass
        return {
            "state": _brm.get("state"), "green_since": _brm.get("green_since"),
            "rearm": _brm.get("rearm"), "rearm_since": _brm.get("rearm_since"), "rearm_alt_med": _brm.get("rearm_alt_med"), "rearm_alt_above": _brm.get("rearm_alt_above"),
            "r72": _brm.get("r72"), "above": _brm.get("above"), "eff": _brm.get("eff"),
            "r6": _brm.get("r6"), "latch": _brm.get("latch"), "off24h": _brm.get("off24h"),
            "flips": list(_brm.get("flips") or [])[-12:],
            "enabled": bool(getattr(config.trading_config.thresholds, 'bullrun_sleeve_enabled', False)),
        }
    except Exception:
        return None


async def _bullrun_periods_rows(db, limit=50):
    """🌊 Aug 21 gate 57 — Monitor PERIODS table (episode ledger): one row per contiguous
    GREEN/AMBER/DARK stretch from the persisted monitor_periods table, with BULLRUN_LONG
    fills joined per period (opened_at within the period), readings at start/end, peaks,
    closest latch approach, breadth at start, AMBER lead time, per-rule blocked counts and
    a running kill-bar tally (lifetime first-10). Newest first. Fail-silent → []."""
    try:
        _ps = (await db.execute(
            select(MonitorPeriod).order_by(MonitorPeriod.started_at.desc()).limit(limit)
        )).scalars().all()
        if not _ps:
            return []
        _fills = (await db.execute(
            select(Order).where(and_(Order.entry_strategy == 'BULLRUN_LONG', Order.is_paper == trading_engine.is_paper_mode))
            .order_by(Order.opened_at.asc())
        )).scalars().all()
        _now = datetime.utcnow()
        # running kill bar (review I3): the locked bar is the lifetime FIRST 10 FILLS by open
        # time — slice ALL fills first, then score the closed subset (shown as closed/10).
        _first10_all = [o for o in _fills if o.opened_at and o.opened_at >= G57V2_TS][:10]  # v2 cohort floor (operator)
        rows = []
        for p in _ps:
            _end = p.ended_at or _now
            g = [o for o in _fills if o.opened_at and p.started_at <= o.opened_at < _end]
            gc = [o for o in g if o.status == 'CLOSED' and o.pnl_percentage is not None]  # review: pnl_percentage defaults 0.0, so status is the only honest closed test
            _wins = sum(1 for o in gc if (o.pnl_percentage or 0) > 0)
            _kb = [o for o in _first10_all if o.opened_at < _end and o.status == 'CLOSED' and o.pnl_percentage is not None]
            _kb_wr = (100.0 * sum(1 for o in _kb if (o.pnl_percentage or 0) > 0) / len(_kb)) if _kb else None
            rows.append({
                'state': p.state,
                'start': p.started_at.isoformat() if p.started_at else None,
                'end': p.ended_at.isoformat() if p.ended_at else None,
                'dur_min': int((_end - p.started_at).total_seconds() / 60) if p.started_at else None,
                'r72_s': p.r72_start, 'above_s': p.above_start, 'eff_s': p.eff_start,
                'r72_e': p.r72_end, 'above_e': p.above_end, 'eff_e': p.eff_end,
                'eff_peak': p.eff_peak, 'r6_min': p.r6_min,
                'btc_pct': (round((p.btc_end / p.btc_start - 1) * 100, 2) if p.btc_start and p.btc_end else None),
                'bull_s': p.bull_pct_start, 'bear_s': p.bear_pct_start,
                'amber_lead': p.amber_lead_min,
                'fills': len(g), 'open_fills': len(g) - len(gc),
                'wr': (round(100.0 * _wins / len(gc), 1) if gc else None),
                'net': round(sum(o.pnl or 0 for o in gc), 2),
                'blk_sp': p.blocked_spacing or 0, 'blk_sl': p.blocked_slots or 0, 'blk_ema': p.blocked_ema50 or 0, 'blk_24h': getattr(p, 'blocked_off24h', 0), 'blk_e13': getattr(p, 'blocked_ema13', 0) or 0, 'blk_pvr': getattr(p, 'blocked_pvr', 0) or 0, 'blk_1h': getattr(p, 'blocked_1h', 0) or 0, 'blk_br': getattr(p, 'blocked_breadth', 0) or 0, 'blk_age': getattr(p, 'blocked_age', 0) or 0,
                'kb_n': len(_kb), 'kb_wr': (round(_kb_wr, 0) if _kb_wr is not None else None),
                'kb_usd': round(sum(o.pnl or 0 for o in _kb), 2),
                'ended_by': p.ended_by or ('open' if p.ended_at is None else ''),
            })
        return rows
    except Exception as _e:
        logger.debug(f"[PERF] bullrun periods skipped: {_e}")
        return []


_SLEEVE_LABELS = {   # 🧭 Oct-5 (operator): open positions per sleeve under the "USDT in Open Orders" card
    ("MOMENTUM", "LONG"): "Momentum Long", ("MOMENTUM", "SHORT"): "Momentum Short", ("SPIKE_FADE", "SHORT"): "Spike Fade Short",
    ("SPIKE_CHASE", "LONG"): "Spike Chase Long", ("SPIKE_BOUNCE", "LONG"): "Spike Bounce Long", ("BULLRUN_LONG", "LONG"): "Bull-Run Long",
    ("BEARRUN_SHORT", "SHORT"): "Bear-Run Short", ("SURGE_LONG", "LONG"): "SURGE Long", ("SURGE_SHORT", "SHORT"): "SURGE Short",
    ("FRENZY_LONG", "LONG"): "FRENZY Long", ("FRENZY_WIDE", "LONG"): "FRENZY WIDE Long", ("FRENZY_LITE", "LONG"): "FRENZY LITE Long", ("FRENZY_LITE_RETRY", "LONG"): "FRENZY LITE RETRY Long", ("FRENZY_WILLY", "LONG"): "FRENZY WILLY Long", ("FRENZY_WILLY_HT", "LONG"): "FRENZY WILLY HT Long (¼)",
    ("FLATBASE_SHORT", "SHORT"): "FLATBASE Short",   # 🩳 (DECISION_LOG 348)
    ("EXHAUSTION_SHORT", "SHORT"): "EXHAUSTION Short",   # 🪫 (DECISION_LOG 578)
    ("NOSPOT_SHORT", "SHORT"): "NOSPOT Short",   # 🚫🔭 (DECISION_LOG 727)
    ("ENCORE_LONG", "LONG"): "ENCORE Long",   # 🔁💰 (DECISION_LOG 677)
    ("DISTRIBUTION_SHORT", "SHORT"): "DISTRIBUTION Short",   # 📉 (DECISION_LOG 586)
    ("BULL_LONG", "LONG"): "Bull Long", ("BOUNCE_LONG", "LONG"): "Bounce Long",
}


def _fb_shares_slots() -> bool:
    """🧺 (DECISION_LOG 515) FLATBASE_SHORT holds a bot slot (default True) — the dashboard slot count follows the engine's _bot_slot_filter."""
    return bool(getattr(config.trading_config.thresholds, 'flatbase_shares_bot_slots', True))


def _open_by_sleeve(orders):
    """[[label, count], …] of OPEN positions by sleeve (FLIP:* sources fold into "Flip <dir>", MANUAL kept apart), most first.
    Never raises (a bad row only drops out of the breakdown)."""
    out = {}
    for o in orders or []:
        try:
            st = (getattr(o, 'entry_strategy', None) or 'MOMENTUM'); d = (getattr(o, 'direction', None) or '').upper().strip()
            if st.startswith('FLIP'):
                lab = f"Flip {d.title()}".strip()
            elif st == 'MANUAL':
                lab = f"Manual {d.title()}".strip()
            else:
                lab = _SLEEVE_LABELS.get((st, d)) or f"{st.replace('_', ' ').title()} {d.title()}"
            out[lab] = out.get(lab, 0) + 1
        except Exception:
            continue
    return sorted(([k, v] for k, v in out.items()), key=lambda kv: (-kv[1], kv[0]))


def _surge_monitor_payload():
    """⚡ Sep-30 SURGE sleeves: per-side trigger state for the header chip and the sleeve table header (in-memory engine globals;
    the trigger is recomputed every scan, so an empty state after a deploy only means no trigger since the restart)."""
    try:
        from services.trading_engine import _surge_state as _sgs, _surge_status as _sgt, _surge_live as _sgl
        from datetime import datetime as _dt
        _th_s = config.trading_config.thresholds
        out = {}
        for side in ("LONG", "SHORT"):
            st = _sgs.get(side) or {}; stt = _sgt.get(side) or {}
            _lt = stt.get('last_trigger_close_ts')
            _ls = stt.get('last_fill_trigger_ts') if bool(getattr(_th_s, 'surge_spacing_after_fill', False)) else _lt   # the spacing clock
            _d = float(getattr(_th_s, f'surge_{side.lower()}_entry_delay_min', 0) or 0)
            _w = float(getattr(_th_s, 'surge_entry_window_min', 5.0) or 5.0)
            out[side.lower()] = {
                "enabled": bool(getattr(_th_s, f'surge_{side.lower()}_enabled', False)),
                "last_trigger": (_dt.utcfromtimestamp(_lt / 1000).strftime('%Y-%m-%d %H:%M') if _lt else None),
                "btc_move_pct": stt.get('last_btc_move_pct'),
                "window_opens": (_dt.utcfromtimestamp(_lt / 1000 + _d * 60).strftime('%H:%M') if _lt else None),
                "window_closes": (_dt.utcfromtimestamp(_lt / 1000 + (_d + _w) * 60).strftime('%H:%M') if _lt else None),
                "window_close_ms": (int(_lt + (_d + _w) * 60_000) if _lt else None),   # numeric: the chip compares epochs (midnight-safe)
                "window_open_ms": (int(_lt + _d * 60_000) if _lt else None),           # epochs → the browser shows the operator's local time
                "last_trigger_ms": (int(_lt) if _lt else None),
                "kill_verdict": str(getattr(_th_s, f'surge_{side.lower()}_kill_verdict', '') or ''),
                "picks": list(stt.get('picks') or []), "opened": int(stt.get('opened') or 0),
                # 🌊 Oct-4: market-volume leg (LONG) — the gate value and the last trigger's reading / refusal
                "gvol_min": (float(getattr(_th_s, 'surge_long_gvol_min', 0) or 0) if side == "LONG" else 0.0),
                "last_gvol": stt.get('last_gvol'), "last_refused": stt.get('last_refused'),
                "last_refused_ms": (int(stt['last_refused_ms']) if stt.get('last_refused_ms') else None),
                "last_refused_at": (_dt.utcfromtimestamp(stt['last_refused_ms'] / 1000).strftime('%Y-%m-%d %H:%M') if stt.get('last_refused_ms') else None),
                "last_refused_gvol": stt.get('last_refused_gvol'), "last_refused_move": stt.get('last_refused_move'),
                "refused": len(st.get('refused') or ()),
                "invest_mult": float(getattr(_th_s, f'surge_{side.lower()}_invest_mult', 1.0) or 1.0),
                "lev_mult": float(getattr(_th_s, f'surge_{side.lower()}_lev_mult', 1.0) or 1.0),
                # next trigger allowed from (4 h spacing after the last recorded trigger — or, with surge_spacing_after_fill, after the last
                # trigger that OPENED a position; unknown in memory after a restart → the engine still enforces it from the DB)
                "spacing_after_fill": bool(getattr(_th_s, 'surge_spacing_after_fill', False)),
                "next_allowed": (_dt.utcfromtimestamp(_ls / 1000 + max(0.0, float(getattr(_th_s, 'surge_trigger_spacing_hours', 4.0) or 0)) * 3600).strftime('%H:%M') if _ls else None),
                "next_allowed_ms": (int(_ls + max(0.0, float(getattr(_th_s, 'surge_trigger_spacing_hours', 4.0) or 0)) * 3_600_000) if _ls else None),
            }
        # live trigger legs on the last closed BTC 5m bar (flags judged in services.surge on unrounded values, same defaults as the
        # trigger). Freshness on the engine's own epoch clock (review: naive utcnow().timestamp() is host-timezone dependent).
        _fresh = bool(_sgl) and (time.time() * 1000 - float(_sgl.get('at') or 0)) <= 900_000
        out["live"] = (dict({k: _sgl.get(k) for k in ('move_pct', 'vol_mult', 'off_hi_pct', 'off_lo_pct', 'need_move', 'need_vol',
                                                        'long_need_high', 'short_need_low', 'ok_long_move', 'ok_short_move',
                                                        'ok_vol', 'ok_high', 'ok_low')},
                            bar_close=_dt.utcfromtimestamp(_sgl['bar_close_ts'] / 1000).strftime('%H:%M'), bar_close_ms=int(_sgl['bar_close_ts']))
                       if _fresh and _sgl.get('bar_close_ts') else None)
        return out
    except Exception:
        return None


def _bearrun_monitor_payload():
    """🐻 Sep 15 gate 60: Bear-Run monitor state + flip history for the sleeve table header."""
    try:
        from services.trading_engine import _bearrun_monitor as _bem
        _th_b = config.trading_config.thresholds
        return {
            "state": _bem.get("state"), "on_since": _bem.get("on_since"),
            "r24": _bem.get("r24"), "below24": _bem.get("below24"), "eff24": _bem.get("eff24"),
            "r6": _bem.get("r6"), "latch": _bem.get("latch"), "off24lo": _bem.get("off24lo"),
            "flips": list(_bem.get("flips") or [])[-12:],
            "bypasses": int(_bem.get("bypasses") or 0), "blk_off24lo": int(_bem.get("blk_off24lo") or 0), "blk_breadth": int(_bem.get("blk_breadth") or 0),
            "blk_blacklist": int(_bem.get("blk_blacklist") or 0), "blk_spacing": int(_bem.get("blk_spacing") or 0),
            "enabled": bool(getattr(_th_b, 'bearrun_sleeve_enabled', False)),
            "lev_mult": float(getattr(_th_b, 'bearrun_lev_mult', 0.05) or 0.05),
            "bypass_gates": str(getattr(_th_b, 'bearrun_bypass_gates', '') or ''),
        }
    except Exception:
        return None


def _frenzy_monitor_payload():
    """🔥 Oct-2 FRENZY: the sleeve's switches, sizes and last scan (in-memory engine globals; None on any error)."""
    try:
        from services.trading_engine import _frenzy_status as _fzs, _frenzy_flags as _fzf
        from services.frenzy import frenzy_lite_need as _fz_lite_need, frenzy_lite_hmax as _fz_lite_hmax, frenzy_willy_levels as _fz_willy_levels, frenzy_willy_wait_ms as _fz_willy_wait
        from services.frenzy import frenzy_lite_retry_wait_ms as _fz_lr_wait, frenzy_stop_for as _fz_stop_for   # 🔁 (316) · 🛑 (317)
        from services.frenzy import frenzy_willy_ht_frac as _fz_ht_frac   # 🎲¼ (341)
        from services.frenzy import frenzy_willy_ht_lev as _fz_ht_lev   # 🎚 (717) HT's own leverage (0 = WILLY's)
        from services.frenzy import frenzy_willy_ht_invest as _fz_ht_inv   # 💰 (718) HT's own invest mult (0 = WILLY's × the size fraction)
        from services.flatbase import flatbase_params as _fb_params   # 🩳 (348)
        from datetime import datetime as _dt
        _th = config.trading_config.thresholds
        _ca = _fzs.get('checked_at')
        _fz_willy_lv = _fz_willy_levels(_th)   # 🎲 (251) (tp, −stop or None = no stop, max hold) as the exit uses them
        return {"long_enabled": bool(getattr(_th, 'frenzy_long_enabled', False)), "short_observe": bool(getattr(_th, 'frenzy_short_observe', False)),
                "invest_mult": float(1.0 if getattr(_th, 'frenzy_long_invest_mult', 1.0) is None else getattr(_th, 'frenzy_long_invest_mult', 1.0)), "lev_mult": float(1.0 if getattr(_th, 'frenzy_long_lev_mult', 1.0) is None else getattr(_th, 'frenzy_long_lev_mult', 1.0)),
                "wide_enabled": bool(getattr(_th, 'frenzy_wide_enabled', False)), "wide_invest_mult": float(1.0 if getattr(_th, 'frenzy_wide_invest_mult', 1.0) is None else getattr(_th, 'frenzy_wide_invest_mult', 1.0)),
                "gvol_max": float(getattr(_th, 'frenzy_gvol_max', 0) or 0), "gvol": (_fzs.get('gvol') or {}).get('value'),
                "bearish_block": bool(getattr(_th, 'frenzy_bearish_day_block', False)),   # 🐻 Oct-8 (250): FRENZY / WIDE / LITE refuse on a bearish day
                "gvol_bar": ((_dt.utcfromtimestamp(((_fzs.get('gvol') or {})['bar'] + 300_000) / 1000).strftime('%H:%M')) if (_fzs.get('gvol') or {}).get('bar') else None),
                "lev_mult_strong": float(getattr(_th, 'frenzy_long_lev_mult_strong', 0) or 0),
                "wide_lev_mult": float(1.0 if getattr(_th, 'frenzy_wide_lev_mult', 0.2) is None else getattr(_th, 'frenzy_wide_lev_mult', 0.2)), "wide_max_slots": max(1, int(getattr(_th, 'frenzy_wide_max_slots', 10) or 10)),
                # 🪶 Oct-7 (243) FRENZY_LITE: switch, size, slots, window, closes-above
                "lite_enabled": bool(getattr(_th, 'frenzy_lite_enabled', False)),
                "lite_invest_mult": float(1.0 if getattr(_th, 'frenzy_lite_invest_mult', 1.0) is None else getattr(_th, 'frenzy_lite_invest_mult', 1.0)),
                "lite_lev_mult": float(1.0 if getattr(_th, 'frenzy_lite_lev_mult', 0.2) is None else getattr(_th, 'frenzy_lite_lev_mult', 0.2)),
                "lite_max_slots": max(1, int(getattr(_th, 'frenzy_lite_max_slots', 10) or 10)),
                "lite_max_hours": _fz_lite_hmax(_th), "lite_min_above": _fz_lite_need(_th),   # the values the engine USES (≤ 0 / bad → defaults)
                # 🔁 (316) FRENZY_LITE_RETRY: switch, window (the value the engine USES), size, pending retries (no sleeve slot limit)
                "lite_retry_enabled": getattr(_th, 'frenzy_lite_retry_enabled', False) is True,
                "lite_retry_wait": round(_fz_lr_wait(_th) / 60_000.0, 2),
                "lite_retry_invest_mult": float(1.0 if getattr(_th, 'frenzy_lite_retry_invest_mult', 1.0) is None else getattr(_th, 'frenzy_lite_retry_invest_mult', 1.0)),
                "lite_retry_lev_mult": float(1.0 if getattr(_th, 'frenzy_lite_retry_lev_mult', 0.2) is None else getattr(_th, 'frenzy_lite_retry_lev_mult', 0.2)),
                "lite_retry_pending": [dict(pair=k, green_ms=v.get('green'), exp_ms=v.get('exp'), green_ret=v.get('ret'))
                                       for k, v in sorted((getattr(trading_engine, '_fz_lite_retry', None) or {}).items())],
                # 🎲 Oct-8 (251) FRENZY_WILLY (declared exception): switch, entries, size, own exit (the values the engine USES), slots
                "willy_enabled": bool(getattr(_th, 'frenzy_willy_enabled', False)),
                "willy_entry_a": bool(getattr(_th, 'frenzy_willy_entry_a', True)), "willy_entry_b": bool(getattr(_th, 'frenzy_willy_entry_b', True)),
                "willy_invest_mult": float(1.0 if getattr(_th, 'frenzy_willy_invest_mult', 1.0) is None else getattr(_th, 'frenzy_willy_invest_mult', 1.0)),
                "willy_lev_mult": float(1.0 if getattr(_th, 'frenzy_willy_lev_mult', 1.0) is None else getattr(_th, 'frenzy_willy_lev_mult', 1.0)),
                "willy_tp": _fz_willy_lv[0], "willy_stop": (abs(_fz_willy_lv[1]) if _fz_willy_lv[1] is not None else None),   # None = NO stop
                "willy_max_hold": _fz_willy_lv[2], "willy_max_slots": max(1, int(getattr(_th, 'frenzy_willy_max_slots', 10) or 10)),
                "willy_global_hold": bool(getattr(_th, 'frenzy_willy_global_hold', True)),   # 🔓 (340) the switch the engine USES (OFF since 2026-10-21)
                # 🎲¼ (341) FRENZY_WILLY_HT: switch, the size fraction the engine USES, own slot
                "willy_ht_enabled": bool(getattr(_th, 'frenzy_willy_ht_enabled', True)),
                "willy_plain_enabled": getattr(_th, 'frenzy_willy_plain_entries_enabled', True) is not False,   # 🎲 (587) plain WILLY entries
                "willy_ht_size_frac": _fz_ht_frac(_th), "willy_ht_max_slots": max(1, int(getattr(_th, 'frenzy_willy_ht_max_slots', 10) or 10)),
                "willy_ht_invest_mult": _fz_ht_inv(_th),   # 💰 (718) the HT invest mult the engine USES — 0 = WILLY's × willy_ht_size_frac
                "willy_ht_lev_mult": _fz_ht_lev(_th),   # 🎚 (717) the HT lev mult the engine USES — 0 = WILLY's (willy_lev_mult)
                "willy_red_wait": int(_fz_willy_wait(_th) // 60_000),   # 🟥 the red-candle wait the engine USES (minutes)
                # 🩳 (348) FLATBASE_SHORT: switch, the values the engine USES, the episodes it is tracking now
                "flatbase_enabled": getattr(_th, 'flatbase_short_enabled', False) is True,
                "flatbase": _fb_params(_th),
                # 🪫 (578) EXHAUSTION_SHORT: switch, the values the engine USES, the episodes it is tracking now
                "exhaustion_enabled": getattr(_th, 'exhaustion_short_enabled', False) is True,
                "exhaustion_ssc_oivol_enabled": getattr(_th, 'exhaustion_ssc_oivol_block_enabled', False) is True,   # 🧯 (582)
                "exhaustion_bear80_enabled": getattr(_th, 'exhaustion_bear80_block_enabled', False) is True,   # 🌡 (650)
                "exhaustion_early_spike_enabled": getattr(_th, 'exhaustion_early_spike_block_enabled', False) is True,   # ⏱ (650)
                "exhaustion": __import__('services.exhaustion', fromlist=['exhaustion_params']).exhaustion_params(_th),
                "exhaustion_wide_enabled": getattr(_th, 'exhaustion_wide_enabled', False) is True,   # 🌐 (585)
                "nospot_enabled": getattr(_th, 'nospot_short_enabled', False) is True,   # 🚫🔭 (727) rides EXH's signal (runs only while EXH is on)
                "nospot": __import__('services.nospot', fromlist=['nospot_params']).nospot_params(_th),
                # 📉 (586) DISTRIBUTION_SHORT: switch + the values the engine USES (it reads EXHAUSTION's tracked FRENZY episodes)
                "encore_enabled": getattr(_th, 'encore_long_enabled', False) is True,   # 🔁💰 (677)
                "encore_refused_on": getattr(_th, 'encore_include_refused', True) is True,
                "encore": __import__('services.encore', fromlist=['encore_params']).encore_params(_th),
                "distribution_enabled": getattr(_th, 'distribution_short_enabled', False) is True,
                "distribution_crash_funding_enabled": getattr(_th, 'distribution_crash_funding_block_enabled', False) is True,   # 📉🌡 (651)
                "distribution": dict(__import__('services.distribution', fromlist=['distribution_params']).distribution_params(_th),
                                     floor_on=__import__('services.distribution', fromlist=['tp_floor_enabled']).tp_floor_enabled(_th)),   # 🧱 (829)
                "exhaustion_tracking": [dict(pair=k[0], spike_ms=k[1], first_seen_ms=v.get('first_seen_ms'), universe=v.get('universe') or 'FRENZY')
                                        for k, v in sorted((getattr(trading_engine, '_exh_eps', None) or {}).items()) if v.get('status') == 'TRACKING'],
                "momentum_long_entries_enabled": getattr(_th, 'momentum_long_entries_enabled', True) is not False,   # ⛔ (578)
                "momentum_short_entries_enabled": getattr(_th, 'momentum_short_entries_enabled', True) is not False,
                "flatbase_tracking": [dict(pair=k[0], spike_ms=k[1], flat_pct=(round(v['flat'] * 100, 1) if v.get('flat') is not None else None),
                                           first_seen_ms=v.get('first_seen_ms'),
                                           confirm_px=((v.get('confirm') or {}).get('px')),   # ✅ (428) in its FB_CONFIRM wait: the S4 close
                                           confirm_end_ms=(int(v['confirm']['close_ms'] + v['confirm']['hours'] * 3_600_000) if v.get('confirm') else None))
                                      for k, v in sorted((getattr(trading_engine, '_fbs_eps', None) or {}).items()) if v.get('status') == 'TRACKING'],
                "willy_turnover_max": float(getattr(_th, 'frenzy_willy_max_vol_mcap_ratio', 0) or 0),   # 🔄 0 = off
                "willy_mcap_fetch": bool(getattr(config.trading_config, 'mcap_fetch_enabled', True)),   # OFF + the filter on → WILLY can't enter
                "willy_backstop_live": None,   # DECISION_LOG 271: no hidden floor — WILLY's stop is frenzy_willy_stop_pct, paper = live (key kept for old UIs)
                "willy_events": dict(sorted((getattr(trading_engine, '_willy_event_counts', None) or {}).items())),   # arms / expiries / turnover
                "willy_pending": [dict(pair=k, trig=v.get('trig'), armed_ms=v.get('armed'), exp_ms=v.get('exp'), blocked=bool(v.get('blocked')))
                                  for k, v in sorted((getattr(trading_engine, '_fz_willy_pending', None) or {}).items())],   # 🟥 armed, waiting red
                "max_atr": float(getattr(_th, 'frenzy_max_atr_pct', 2.5) or 0), "stop": float(getattr(_th, 'frenzy_stop_pct', 3.0) or 0),
                "long_stop": _fz_stop_for(_th, "FRENZY_LONG"),   # 🛑 (317) the stop FRENZY_LONG actually runs
                "tp": float(getattr(_th, 'frenzy_tp_pct', 0) or 0),
                "lite_tp": float(getattr(_th, 'frenzy_lite_tp_pct', 0) or 0),   # 🎯 DECISION_LOG 284: LITE's own TP (0 = the shared tp)
                "lite_c_enabled": getattr(_th, 'frenzy_lite_c_enabled', False) is True,   # 🎯 DECISION_LOG 301 LITE C
                "lite_c_vol_mult": float(getattr(_th, 'frenzy_lite_c_vol_mult', 20.0) if getattr(_th, 'frenzy_lite_c_vol_mult', None) is not None else 20.0),
                "lite_c_btc_slope_min": float(getattr(_th, 'frenzy_lite_c_btc_slope_min', 0.0) if getattr(_th, 'frenzy_lite_c_btc_slope_min', None) is not None else 0.0),
                "lite_c_tp": float(getattr(_th, 'frenzy_lite_c_tp_pct', 2.0) if getattr(_th, 'frenzy_lite_c_tp_pct', None) is not None else 2.0),
                "lock_arm": float(getattr(_th, 'frenzy_lock_arm_pct', 0) or 0), "lock_floor": float(getattr(_th, 'frenzy_lock_floor_pct', 2.0) or 0),
                "lock_trail": float(getattr(_th, 'frenzy_lock_trail_pct', 2.0) or 0),
                "trail_arm": float(getattr(_th, 'frenzy_trail_arm_pct', 5.0) or 0), "trail_give": float(getattr(_th, 'frenzy_trail_giveback_pct', 1.5) or 0),
                "max_slots": max(1, int(getattr(_th, 'frenzy_max_slots', 10) or 10)),
                "max_pair_day": int(getattr(_th, 'frenzy_max_entries_per_pair_day', 3) or 0),
                "checked": (_dt.utcfromtimestamp(_ca / 1000).strftime('%H:%M') if _ca else None), "checked_ms": (int(_ca) if _ca else None),
                "shortlisted": _fzs.get('shortlisted'), "unreadable": _fzs.get('unreadable'), "flagged": len(_fzf), "error": _fzs.get('error'),
                "took_s": _fzs.get('took_s')}
    except Exception:
        return None


def _pair_is_alpha_now(pair):
    """🅰️ (DECISION_LOG 466) Binance's current "Alpha" tag of a pair (markets as loaded by the process) → True / False / None. Never raises."""
    try:
        from services.trading_engine import binance_alpha_flag
        sym = str(pair or '')[:-4] + '/USDT:USDT' if str(pair or '').endswith('USDT') else None
        info = (((binance_service.public_exchange.markets or {}).get(sym) or {}).get('info') or {}) if sym else {}
        return binance_alpha_flag(info.get('underlyingSubType'))
    except Exception:
        return None


def _willy_pending_view(pair):
    """⏳ (DECISION_LOG 684 review) a WILLY / HT entry armed on this pair NOW — read from the engine's own pending map (authoritative: an entry that
    opened, was refused or expired on this bar is already gone from it, while the flag's copy lingers one pass) → {trig, armed_ms, exp_ms, blocked} | None."""
    try:
        v = (getattr(trading_engine, '_fz_willy_pending', None) or {}).get(pair)
        if not v or v.get('exp') is None:
            return None
        return dict(trig=v.get('trig'), armed_ms=int(v.get('armed') or 0), exp_ms=int(v['exp']), blocked=bool(v.get('blocked')))
    except Exception:
        return None


def _frenzy_flag_view(f):
    """One flagged pair for the dashboard / exports (rounded; the badge marks: ★ long setup ON, ⏳ still flagged ≥ 32 h)."""
    from datetime import datetime as _dt
    _r = lambda v, n=2: (round(float(v), n) if v is not None else None)
    return {"pair": f.get('pair'), "spike": _dt.utcfromtimestamp(f['spike_ts'] / 1000).strftime('%m-%d %H:%M'), "spike_ms": int(f['spike_ts']),
            "hours": _r(f.get('hours'), 1), "gain_pct": _r(f.get('gain_pct'), 1), "run_pct": _r(f.get('run_pct'), 1), "off_peak_pct": _r(f.get('off_peak_pct'), 1),
            "vs_vwap_pct": _r(f.get('vs_vwap_pct'), 2), "vwap": f.get('vwap'), "vol_mult": _r(f.get('vol_mult'), 0), "atr_pct": _r(f.get('atr_pct'), 2),
            "volume_24h": f.get('volume_24h'), "in_state": bool(f.get('in_state')), "ready": bool(f.get('ready')), "late": bool((f.get('hours') or 0) >= 32),
            "alpha": _pair_is_alpha_now(f.get('pair')),   # 🅰️ (466) α mark: Binance's tag NOW (a flagged pair is not a trade yet)
            "code": f.get('code'), "text": f.get('text'), "last_fire": f.get('last_fire'), "stale": bool(f.get('misses')),
            "lite_code": f.get('lite_code'), "lite_ready": bool(f.get('lite_ready')),   # 🪶 Oct-7 (243): FRENZY_LITE's read on the last bar
            "lite_retry_last": f.get('lite_retry_last'), "lite_retry_pending": f.get('lite_retry_pending'),   # 🔁 (316) the retry's own outcome / armed window
            "willy_last": f.get('willy_last'), "willy_ht_last": f.get('willy_ht_last'), "willy_pending": _willy_pending_view(f.get('pair')),   # 🎲¼ (341) HT's own outcome   # 🟥 {trig, armed_ms, exp_ms} while armed (UI: the operator's clock)   # 🎲 Oct-8 (251): FRENZY_WILLY's own last outcome on this pair (never mixed into last_fire)
            "lite_judged_ms": f.get('lite_judged_ms'),   # 🕒 Oct-7: when LITE judged the current stretch (UTC ms) — the UI shows it in the operator's clock
            # ⏪ Oct-6: CLOSE time (UTC ms) of the bar the current setup turned ON (on_bar_ts + 5 min) — the UI shows "ON since HH:MM" in the
            # viewer's local time; None when the setup is not ON (the server text stays the fallback)
            "on_ms": (int(f['on_bar_ts']) + 300_000 if (f.get('in_state') and f.get('on_bar_ts') is not None) else None)}


_SLEEVE_STATUS_WARN_AT = [0.0]   # 🧭 the last WARNING (rate limit: one per 10 min)


async def _sleeve_status_map(db=None, pairs=None) -> dict:
    """🧭 (operator 11-18, the BLOCK REASON column) {pair: [lines]} — services.sleeve_status.build per pair. Pairs in PRIORITY order before
    the 300 cut: open positions → tracked by a side sleeve (EXHAUSTION / FLATBASE episodes, WILLY pending) → FRENZY-flagged → the shortlist
    (pairs). Memory state + ONE newest-row query per journal (last 96 h) in its OWN session (a failure never aborts the caller's transaction;
    `db` is unused, kept for the call sites) — never an exchange read. Never raises (→ {}; a failure is logged at WARNING, rate-limited)."""
    try:
        from services import sleeve_status as _SS
        from models import EncoreSetup   # 🔁 (686)
        import services.trading_engine as _te
        from services.trading_engine import _frenzy_flags as _fzf
        eng = getattr(_te, 'trading_engine', None) or trading_engine
        th = config.trading_config.thresholds
        now_ms = int(time.time() * 1000)
        exh_eps = {}
        for (p_, sp_), r_ in list((getattr(eng, '_exh_eps', None) or {}).items()):
            if r_.get('status') == "TRACKING":
                exh_eps.setdefault(p_, []).append((sp_, r_.get('universe') or "FRENZY"))
        fb = {}
        for (p_, sp_), r_ in list((getattr(eng, '_fbs_eps', None) or {}).items()):
            if r_.get('status') == "TRACKING":
                fb[p_] = r_
        pend = dict(getattr(eng, '_fz_willy_pending', None) or {})
        paper = trading_engine.is_paper_mode
        since = datetime.utcnow() - timedelta(hours=96)
        async with AsyncSessionLocal() as _s:
            open_rows = (await _s.execute(select(Order.pair, Order.entry_strategy).where(and_(
                Order.status == "OPEN", Order.is_paper == paper)))).all()
            open_es = {}
            for p_, es_ in open_rows:   # (review 6) two OPEN rows on a pair → the BOT row wins over a MANUAL one
                if p_ not in open_es or str(open_es[p_] or '').upper() == "MANUAL":
                    open_es[p_] = es_ or "MOMENTUM"   # (re-review 9) a NULL entry_strategy is a bot momentum row, never "no position"
            enc = {}   # 🔁 (DECISION_LOG 686) ENCORE setups of the last 49 h (the engine's look-back) — a small ledger, read whole
            if getattr(th, 'encore_long_enabled', False) is True:
                for r_ in (await _s.execute(select(EncoreSetup).where(and_(EncoreSetup.is_paper == paper,
                                                                           EncoreSetup.setup_at >= datetime.utcnow() - timedelta(hours=49))))).scalars().all():
                    enc.setdefault(r_.pair, []).append(r_)
            _d24 = datetime.utcnow() - timedelta(hours=24)   # (686 deep review) a decision of the last 24 h keeps its pair listed (the export passes no pairs)
            enc_act = {p_ for p_, rs_ in enc.items() if any(r_.status in ("WAIT_TOUCH", "WAIT_UP") or (r_.status in ("OPENED", "BLOCKED", "REFUSED")
                                                                                                         and (r_.up_at or r_.updated_at or _d24) > _d24) for r_ in rs_)}
            order, seen = [], set()
            for grp in (sorted(open_es), sorted(set(exh_eps) | set(fb) | set(pend) | enc_act), sorted(_fzf), list(pairs or ())):
                for p_ in grp:
                    if p_ not in seen:
                        seen.add(p_); order.append(p_)
            want = set(order[:300])
            if not want:
                return {}

            async def newest(model, tcol):
                out = {}
                rows = (await _s.execute(select(model).where(and_(model.is_paper == paper, model.pair.in_(want), tcol >= since))
                                         .order_by(tcol.desc()))).scalars().all()
                for r in rows:
                    out.setdefault(r.pair, r)
                return out
            ex_last = await newest(ExhaustionSignal, ExhaustionSignal.signal_at)
            from models import NospotSignal   # 🚫🔭 (727)
            ns_last = await newest(NospotSignal, NospotSignal.signal_at)
            ds_last = await newest(DistributionSignal, DistributionSignal.signal_at)
            fb_last = await newest(FlatbaseEpisode, FlatbaseEpisode.spike_at)
        ms = lambda d: int(d.replace(tzinfo=timezone.utc).timestamp() * 1000) if d else None
        rsi_last = dict(getattr(eng, '_exh_rsi_last', None) or {})
        res = {}
        for p_ in want:
            e_, d_, f_ = ex_last.get(p_), ds_last.get(p_), fb_last.get(p_)
            lines = _SS.build(p_, now_ms, th, open_es=open_es.get(p_), flag=_fzf.get(p_), exh_eps=exh_eps.get(p_, ()), exh_rsi=rsi_last.get(p_),
                              exh_last=(dict(at_ms=ms(e_.signal_at), status=e_.status, block=e_.block, reason=e_.reason, spike_ms=ms(e_.spike_at),
                                             universe=(getattr(e_, 'universe', None) or "FRENZY")) if e_ else None),
                              dist_last=(dict(at_ms=ms(d_.signal_at), status=d_.status, block=d_.block, reason=d_.reason, spike_ms=ms(d_.spike_at),
                                              rsi1h=getattr(d_, 'rsi1h', None)) if d_ else None),
                              fb_rec=fb.get(p_), fb_last=(dict(at_ms=ms(getattr(f_, 'decided_at', None) or f_.spike_at), status=f_.status, reason=f_.reason) if f_ else None),
                              willy_pend=pend.get(p_),
                              enc_rows=[dict(kind=r_.kind, status=r_.status, block=r_.block, reason=r_.reason, setup_ms=ms(r_.setup_at), touch_ms=ms(r_.touch_at),
                                             up_ms=ms(r_.up_at), at_ms=ms(r_.up_at or r_.updated_at), vol24=r_.vol24, taker24=r_.taker24, vol24_7d=r_.vol24_7d)
                                        for r_ in enc.get(p_, ())],
                              nsp_last=(dict(at_ms=ms(ns_.signal_at), status=ns_.status, block=ns_.block, reason=ns_.reason, spike_ms=ms(ns_.spike_at),
                                             universe=(ns_.universe or "FRENZY")) if (ns_ := ns_last.get(p_)) else None))   # 🚫🔭 (727)
            if lines:
                res[p_] = lines
        return res
    except Exception as _e:
        if time.time() - _SLEEVE_STATUS_WARN_AT[0] > 600:
            _SLEEVE_STATUS_WARN_AT[0] = time.time()
            logger.warning(f"[SLEEVE_STATUS] the block-reason status could not be built ({str(_e)[:160]}) — the panel shows the old text")
        return {}


def _frenzy_flag_rows():
    """🔥 The pairs flagged right now — long setup ON first, then by volume multiple."""
    try:
        from services.trading_engine import _frenzy_flags as _fzf
        return sorted((_frenzy_flag_view(f) for f in list(_fzf.values())), key=lambda r: (not r["in_state"], -(r["vol_mult"] or 0)))
    except Exception as _e:
        logger.debug(f"[PERF] frenzy flags skipped: {_e}")
        return []


FLATBASE_EXIT_408_AT = datetime(2026, 10, 28, 21, 37)   # the DECISION_LOG 408 commit + 10 min (+5 / −10 live)


async def _surge_trigger_rows(db, limit=50):
    """⚡ Sep 30 — SURGE TRIGGER LEDGER table: one row per BTC trigger per side (the WINDOW unit), newest first, with that trigger's
    fills joined EXACTLY on orders.entry_surge_trigger_at == bar_close_at (same side) — zero-fill triggers stay visible (all pairs
    refused / window missed / found late). Rows opened before SURGE_COHORT_START are flagged pre_cohort (excluded from every SURGE
    read). Fail-silent → []."""
    try:
        from services.trading_engine import SURGE_COHORT_START as _T0
        _ts = (await db.execute(select(SurgeTrigger).order_by(SurgeTrigger.bar_close_at.desc()).limit(limit))).scalars().all()
        if not _ts:
            return []
        _fills = (await db.execute(select(Order).where(and_(
            Order.entry_strategy.in_(('SURGE_LONG', 'SURGE_SHORT')), Order.is_paper == trading_engine.is_paper_mode,
            Order.entry_surge_trigger_at.isnot(None))))).scalars().all()
        by = {}
        for o in _fills:
            by.setdefault(((o.entry_strategy or '')[6:], o.entry_surge_trigger_at.replace(microsecond=0)), []).append(o)
        rows = []
        for t in _ts:
            g = by.get((t.side, t.bar_close_at.replace(microsecond=0)), [])
            gc = [o for o in g if o.status == 'CLOSED' and o.pnl_percentage is not None]
            _w = sum(1 for o in gc if (o.pnl_percentage or 0) > 0)
            rows.append({
                'side': t.side, 'bar_close': t.bar_close_at.isoformat() if t.bar_close_at else None,
                'btc_move': t.btc_move_pct, 'vol_mult': t.btc_vol_mult, 'gvol': getattr(t, 'gvol', None),
                'window': (f"{t.window_opens_at:%H:%M}–{t.window_closes_at:%H:%M}" if t.window_opens_at and t.window_closes_at else None),   # UTC (text exports)
                'window_open': t.window_opens_at.isoformat() if t.window_opens_at else None,     # ISO UTC → the UI shows local time
                'window_close': t.window_closes_at.isoformat() if t.window_closes_at else None,
                'found_late_min': t.found_late_min, 'status': t.status, 'restarted': bool(t.restarted),
                'checked': t.checked or 0, 'picked': t.picked or '',
                'ref_atr': t.refused_atr or 0, 'ref_leader': t.refused_leader or 0, 'ref_data': t.refused_data or 0,
                'ref_slots': t.refused_slots or 0, 'ref_open': t.refused_open or 0,
                'ref_gap': getattr(t, 'refused_ema_gap', 0) or 0,   # 📐 Oct-13 SURGE_LONG_EMA_GAP (DECISION_LOG 287)
                'fills': len(g), 'open_fills': len(g) - len(gc),
                'wr': (round(100.0 * _w / len(gc), 1) if gc else None),
                'avg_pct': (round(sum(o.pnl_percentage or 0 for o in gc) / len(gc), 3) if gc else None),
                'net': round(sum(o.pnl or 0 for o in gc), 2),
                'pre_cohort': bool(t.bar_close_at and t.bar_close_at < _T0),
            })
        return rows
    except Exception as _e:
        logger.debug(f"[PERF] surge trigger ledger skipped: {_e}")
        return []


async def _bearrun_periods_rows(db, limit=50):
    """🐻 Sep 15 gate 60 — Bear-Run PERIODS table (WINDOW ledger): one row per contiguous ON stretch of the 24h
    bear composite with BEARRUN_SHORT fills joined per window (opened_at within the window), readings at
    start/end, extremes, refusal counters and the running arm/kill tally. Newest first. Fail-silent → []."""
    try:
        _ps = (await db.execute(
            select(BearMonitorPeriod).order_by(BearMonitorPeriod.started_at.desc()).limit(limit)
        )).scalars().all()
        if not _ps:
            return []
        _fills = (await db.execute(
            select(Order).where(and_(Order.entry_strategy == 'BEARRUN_SHORT', Order.is_paper == trading_engine.is_paper_mode))
            .order_by(Order.opened_at.asc())
        )).scalars().all()
        _now = datetime.utcnow()
        rows = []
        for p in _ps:
            _end = p.ended_at or _now
            g = [o for o in _fills if o.opened_at and p.started_at <= o.opened_at < _end]
            gc = [o for o in g if o.status == 'CLOSED' and o.pnl_percentage is not None]
            _wins = sum(1 for o in gc if (o.pnl_percentage or 0) > 0)
            rows.append({
                'start': p.started_at.isoformat() if p.started_at else None,
                'end': p.ended_at.isoformat() if p.ended_at else None,
                'dur_min': int((_end - p.started_at).total_seconds() / 60) if p.started_at else None,
                'r24_s': p.r24_start, 'below_s': p.below_start, 'eff_s': p.eff_start,
                'r24_e': p.r24_end, 'below_e': p.below_end, 'eff_e': p.eff_end,
                'r24_min': p.r24_min, 'eff_peak': p.eff_peak, 'r6_max': p.r6_max, 'off24lo_max': p.off24lo_max,
                'btc_pct': (round((p.btc_end / p.btc_start - 1) * 100, 2) if p.btc_start and p.btc_end else None),
                'bear_s': p.bear_pct_start,
                'fills': len(g), 'open_fills': len(g) - len(gc),
                'wr': (round(100.0 * _wins / len(gc), 1) if gc else None),
                'net': round(sum(o.pnl or 0 for o in gc), 2),
                'avg_pct': (round(sum(o.pnl_percentage or 0 for o in gc) / len(gc), 3) if gc else None),
                'bypasses': p.bypasses or 0, 'blk_24lo': p.blocked_off24lo or 0, 'blk_bl': p.blocked_blacklist or 0, 'blk_sp': p.blocked_spacing or 0,
                'ended_by': p.ended_by or ('open' if p.ended_at is None else ''),
            })
        return rows
    except Exception as _e:
        logger.debug(f"[PERF] bearrun periods skipped: {_e}")
        return []


def _sleeve_label(entry_strategy, direction, import_source=None) -> str:
    """The sleeve name of one trade (one rule for the sleeve table AND the daily-compound chart, DECISION_LOG 493). Pure."""
    if (entry_strategy or '') == 'MANUAL':
        if (import_source or '') == 'BINANCE_APP_HISTORY':
            return 'App'     # 🧾 (DECISION_LOG 329) trades made in the Binance app, auto-recorded — own row next to 🖐 Manual
        return 'Manual'  # 🖐 Sep-29: operator-opened positions — own row, never a systematic sleeve
    if (entry_strategy or '') == 'BULLRUN_LONG':
        return 'BullRun-Long'  # Aug 21 gate 57: own row — must NOT contaminate Mom-Long
    if (entry_strategy or '') == 'BEARRUN_SHORT':
        return 'BearRun-Short'  # Sep 15 gate 60: own row — must NOT contaminate Mom-Short (1× probe fills)
    if (entry_strategy or '') == 'SURGE_LONG':
        return 'Surge-Long'    # ⚡ Sep-30: own rows — BTC spike / dump sleeves never blend into momentum
    if (entry_strategy or '') == 'SURGE_SHORT':
        return 'Surge-Short'
    if (entry_strategy or '') == 'FRENZY_LONG':
        return 'Frenzy-Long'   # 🔥 Oct-2: own row — volume-frenzy longs never blend into momentum
    if (entry_strategy or '') == 'FRENZY_WIDE':
        return 'Frenzy-Wide'   # 🔥🌐 Oct-3: own row — FRENZY's ATR / green-candle refusals, never blended into FRENZY_LONG
    if (entry_strategy or '') == 'FRENZY_LITE_RETRY':
        return 'Frenzy-Lite-Retry'   # 🔁 (316): own row — LITE green-bar retry (declared override), never blended into Frenzy-Lite
    if (entry_strategy or '') == 'FRENZY_LITE':
        return 'Frenzy-Lite'   # 🪶 Oct-7 (243): own row — held above, volume below FRENZY's, first ~17 h
    if (entry_strategy or '') == 'FRENZY_WILLY_HT':
        return 'Frenzy-Willy-HT'   # 🎲¼ (341): own row — quarter-size, turnover-blocked WILLY setups (a reduced-size line, never blended into Frenzy-Willy)
    if (entry_strategy or '') == 'ENCORE_LONG':
        return 'Encore-Long'   # 🔁💰 (DECISION_LOG 677): own row — re-buy of an HT coin that keeps running (paper, declared override)
    if (entry_strategy or '') == 'DISTRIBUTION_SHORT':
        return 'Distribution-Short'   # 📉 (DECISION_LOG 586): own row — red VSW 15m candle + top-trader positions falling (paper, declared override)
    if (entry_strategy or '') == 'NOSPOT_SHORT':
        return 'Nospot-Short'   # 🚫🔭 (DECISION_LOG 727): own row — the EXH signal on a no-spot coin (volume at its peak + crowd adding longs), EXH's exit (paper)
    if (entry_strategy or '') == 'EXHAUSTION_SHORT':
        return 'Exhaustion-Short'   # 🪫 (DECISION_LOG 578): own row — FRENZY-coin 15m RSI cross below 70 + vol_decay + spot-share (paper, declared override)
    if (entry_strategy or '') == 'FLATBASE_SHORT':
        return 'Flatbase-Short'   # 🩳 (DECISION_LOG 348): own row — FLAT-base FRENZY episode short (S4 · −8 / +15 / 72 h · discipline override), never blended into Mom-Short
    if (entry_strategy or '') == 'FRENZY_WILLY':
        return 'Frenzy-Willy'   # 🎲 Oct-8 (251): own row — declared exception (new flag + ON not taken, red-candle entry, turnover filter, TP +1 / no SL / 120 min, global hold)
    if 'FLIP' in (entry_strategy or ''):
        return 'Flip-Short' if direction == 'SHORT' else 'Flip-Long'
    return 'Mom-Long' if direction == 'LONG' else 'Mom-Short'


SHARPE_MIN_DAYS = 30   # 📐 (DECISION_LOG 869) under 30 running days the error of an annualised Sharpe is above ±3.5 — not shown


def _account_returns(orders, base, flows=()):
    """📐 (DECISION_LOG 869) {id(order): its net $ ÷ the realised account balance just before it closed}, floor −1. Balance = base + every earlier
    close + every earlier deposit / withdrawal (`flows` [(ms, $)]). Give it the WHOLE closed book: on the 🤖 / 🖐 views the other side's P&L is
    in the account too. base None / ≤ 0 → {}. Never raises (an exception would blank the whole dashboard) → {}."""
    try:
        if not base or base <= 0:
            return {}
        ev = [(int((o.closed_at if o.closed_at.tzinfo else o.closed_at.replace(tzinfo=timezone.utc)).timestamp() * 1000), 1, o.pnl or 0.0, o)
              for o in orders if getattr(o, 'closed_at', None) is not None] + [(int(t), 0, float(a), None) for t, a in flows]
        eq, out = float(base), {}
        for _, _, usd, o in sorted(ev, key=lambda x: x[:2]):
            if o is not None:
                out[id(o)] = max(usd / eq, -1.0) if eq > 0 else 0.0
            eq += usd
        return out
    except Exception as e:
        logger.warning(f"[PERF] account returns skipped: {e!r}")
        return {}


def _row_risk(g, acct, window_days=None):
    """📐 (DECISION_LOG 869) max drawdown % + Sharpe of one sleeve / strategy row: its closed trades' account returns (_account_returns) compounded
    alone, so a loss counts against the account it was sized on — never against the smaller starting balance; the Total row = the real account.
    max_dd_pct = the deepest fall from a peak (the start counts as one). sharpe = mean ÷ st.dev of the daily returns × √365, UTC-3 days, 0 % on
    every running day without a close; None under SHARPE_MIN_DAYS of running time. No account returns → both None. Pure."""
    out = {'max_dd_pct': None, 'sharpe': None}
    t = sorted(((o.closed_at.astimezone(timezone.utc).replace(tzinfo=None) if o.closed_at.tzinfo else o.closed_at, acct[id(o)])
                for o in g if id(o) in acct), key=lambda x: x[0])
    if not t:
        return out
    eq = peak = 1.0
    dd, days = 0.0, {}
    for ts, r in t:
        d = (ts - timedelta(hours=3)).date()
        days[d] = days.get(d, 1.0) * (1 + r)
        eq *= 1 + r
        peak = max(peak, eq)
        dd = min(dd, (eq / peak - 1) * 100.0)
    out['max_dd_pct'] = round(dd, 2)
    if window_days and window_days >= SHARPE_MIN_DAYS:
        rs = [v - 1 for v in days.values()]
        n = max(math.ceil(window_days), len(rs))
        m = sum(rs) / n
        var = (sum((x - m) ** 2 for x in rs) + (n - len(rs)) * m * m) / (n - 1)
        if var > 0:
            out['sharpe'] = round(m / math.sqrt(var) * math.sqrt(365), 2)
    return out


def _compute_sleeve_performance(orders, start_balance=None, window_days=None, acct=None):
    """Per-sleeve performance rollup (Jul 1, 2026, operator-requested) — the exact split used in
    every batch analysis: MOM-long / MOM-short / FLIP-short (+ Total). Sleeve is derived from
    existing columns (entry_strategy + direction), so the orders CSV already carries the raw data.
    Columns match the analysis convention: N · WR% · Avg P&L% · Total P&L% (leverage-invariant,
    the canonical cross-batch metric) · Net $ (as-sized) · PF (gross wins/|gross losses|) ·
    Worst % (fat-tail visibility)."""
    def sleeve(o):
        return _sleeve_label(o.entry_strategy, o.direction, getattr(o, 'import_source', None))
    groups = {}
    for o in orders:
        if o.pnl_percentage is None:
            continue
        groups.setdefault(sleeve(o), []).append(o)
    def stats(name, g):
        n = len(g)
        if n == 0:
            return None
        wins = [o for o in g if (o.pnl_percentage or 0) > 0]
        tot_pct = sum(o.pnl_percentage or 0 for o in g)
        gross_w = sum(o.pnl or 0 for o in g if (o.pnl or 0) > 0)
        gross_l = abs(sum(o.pnl or 0 for o in g if (o.pnl or 0) < 0))
        _durs = [(o.closed_at - o.opened_at).total_seconds() for o in g
                 if o.closed_at is not None and o.opened_at is not None]
        _avg_s = int(sum(_durs) / len(_durs)) if _durs else 0
        return {
            'sleeve': name, 'n': n,
            'wr': round(100.0 * len(wins) / n, 1),
            'avg_pct': round(tot_pct / n, 3),
            'total_pct': round(tot_pct, 2),
            'net_usd': round(sum(o.pnl or 0 for o in g), 2),
            'pf': round(gross_w / gross_l, 2) if gross_l > 0 else (999 if gross_w > 0 else 0),
            'worst_pct': round(min((o.pnl_percentage or 0) for o in g), 2),
            'avg_dur': f"{_avg_s // 3600:02d}:{(_avg_s % 3600) // 60:02d}:{_avg_s % 60:02d}",
            # Aug-5: standalone daily compound — as if this row alone traded the batch-start
            # balance for the window. Rows do NOT sum; the Total row is the real compound.
            'pct_day': (round(((1 + sum(o.pnl or 0 for o in g) / start_balance) ** (1 / window_days) - 1) * 100, 3)
                        if start_balance and start_balance > 0 and window_days and window_days >= 0.5
                        and sum(o.pnl or 0 for o in g) / start_balance > -1 else None),
            **_row_risk(g, acct or {}, window_days),   # 📐 (869) max_dd_pct · sharpe
        }
    order = ['Mom-Long', 'Mom-Short', 'Flip-Short', 'Flip-Long', 'BullRun-Long', 'BearRun-Short', 'Surge-Long', 'Surge-Short', 'Frenzy-Long', 'Frenzy-Wide', 'Frenzy-Lite', 'Frenzy-Lite-Retry', 'Frenzy-Willy', 'Frenzy-Willy-HT', 'Flatbase-Short', 'Exhaustion-Short', 'Distribution-Short', 'Encore-Long', 'Nospot-Short', 'Manual']   # 🩳 (348) Flatbase-Short   # 🖐 Sep-29: own row · 🔁 (316) Frenzy-Lite-Retry · 🎲¼ (341) HT
    order.append('App')   # 🧾 (DECISION_LOG 329) 📱 Binance-app trades, after 🖐 Manual
    order += sorted(k for k in groups if k not in order)   # (341 review) a sleeve missing from the list above still gets its row — rows always sum to Total
    rows = [s for name in order if (s := stats(name, groups.get(name, [])))]
    all_closed = [o for o in orders if o.pnl_percentage is not None]
    total = stats('Total', all_closed)
    if total:
        rows.append(total)
    return rows


def _compute_strategy_performance(orders, start_balance=None, window_days=None, acct=None):
    """Per-strategy×direction rollup (Aug 2, 2026, operator-requested) — same columns/math as the
    sleeve table but split by entry_strategy, because the sleeve rows lump the spike species into
    Mom-Long/Mom-Short (program ② hides inside program ①'s rows). Row label = STRATEGY · L/S.
    Probe-era spike rows carry entry_strategy MOMENTUM by design, so SPIKE_* rows here are the
    full-size program record (Jul-27+); the probe tables remain the probe-era record."""
    groups = {}
    for o in orders:
        if o.pnl_percentage is None:
            continue
        _es_lbl = o.entry_strategy or 'MOMENTUM'
        if _es_lbl == 'MANUAL' and (getattr(o, 'import_source', None) or '') == 'BINANCE_APP_HISTORY':
            _es_lbl = 'APP'   # 🧾 (DECISION_LOG 329) 📱 Binance-app trades apart from the 🖐 pop-up's MANUAL rows
        label = f"{_es_lbl} · {'L' if o.direction == 'LONG' else 'S'}"
        groups.setdefault(label, []).append(o)

    def stats(name, g):
        n = len(g)
        if n == 0:
            return None
        wins = [o for o in g if (o.pnl_percentage or 0) > 0]
        tot_pct = sum(o.pnl_percentage or 0 for o in g)
        gross_w = sum(o.pnl or 0 for o in g if (o.pnl or 0) > 0)
        gross_l = abs(sum(o.pnl or 0 for o in g if (o.pnl or 0) < 0))
        _durs = [(o.closed_at - o.opened_at).total_seconds() for o in g
                 if o.closed_at is not None and o.opened_at is not None]
        _avg_s = int(sum(_durs) / len(_durs)) if _durs else 0
        return {
            'strategy': name, 'n': n,
            'wr': round(100.0 * len(wins) / n, 1),
            'avg_pct': round(tot_pct / n, 3),
            'total_pct': round(tot_pct, 2),
            'net_usd': round(sum(o.pnl or 0 for o in g), 2),
            'pf': round(gross_w / gross_l, 2) if gross_l > 0 else (999 if gross_w > 0 else 0),
            'worst_pct': round(min((o.pnl_percentage or 0) for o in g), 2),
            'avg_dur': f"{_avg_s // 3600:02d}:{(_avg_s % 3600) // 60:02d}:{_avg_s % 60:02d}",
            # Aug-5: standalone daily compound (see sleeve table note — rows do NOT sum).
            'pct_day': (round(((1 + sum(o.pnl or 0 for o in g) / start_balance) ** (1 / window_days) - 1) * 100, 3)
                        if start_balance and start_balance > 0 and window_days and window_days >= 0.5
                        and sum(o.pnl or 0 for o in g) / start_balance > -1 else None),
            **_row_risk(g, acct or {}, window_days),   # 📐 (869) max_dd_pct · sharpe
        }

    _pref = ['MOMENTUM', 'FAN_RATIO_GATE', 'BULL_LONG', 'PAIR_RSI_OB', 'BOUNCE_LONG',
             'SPIKE_CHASE', 'SPIKE_FADE', 'SPIKE_BOUNCE', 'BULLRUN_LONG', 'BEARRUN_SHORT', 'SURGE_LONG', 'SURGE_SHORT', 'FRENZY_LONG', 'FRENZY_WIDE', 'FRENZY_LITE', 'FRENZY_LITE_RETRY', 'FRENZY_WILLY'] + ['FRENZY_WILLY_HT'] + ['FLATBASE_SHORT'] + ['EXHAUSTION_SHORT'] + ['NOSPOT_SHORT'] + ['DISTRIBUTION_SHORT'] + ['ENCORE_LONG']   # 🩳 (348)   # 🔁 (316) after LITE · 🎲¼ (341) HT after WILLY

    def _rank(label):
        head = label.split(' · ')[0]
        return (_pref.index(head) if head in _pref else len(_pref), label)

    rows = [s for label in sorted(groups, key=_rank) if (s := stats(label, groups[label]))]
    all_closed = [o for o in orders if o.pnl_percentage is not None]
    total = stats('Total', all_closed)
    if total:
        rows.append(total)
    return rows


def _compute_mae_mfe(orders):
    """MAE/MFE scatter (Jul 1, 2026) — one point per closed trade for exit-optimization work.

    x = MAE (max ADVERSE excursion = trough_pnl, worst P&L% reached during the trade, ≤ 0)
    y = MFE (max FAVORABLE excursion = peak_pnl, best P&L% reached during the trade, ≥ 0)
    Both track _close_pct (percent) and are written live by the tick loop (trading_engine).
    Colored win/loss downstream. Reads: how deep winners dip (→ how much SL room is safe) and
    how much losers give back from their peak (→ where BE/TP should lock in). A point needs BOTH
    excursions to be placed on the 2D plane, so trades missing either are skipped."""
    pts = []
    for o in orders:
        if o.pnl_percentage is None:
            continue
        mae, mfe = o.trough_pnl, o.peak_pnl
        if mae is None or mfe is None:
            continue
        dur_min = None
        if o.opened_at and o.closed_at:
            dur_min = round((o.closed_at - o.opened_at).total_seconds() / 60.0, 1)
        pts.append({
            "pair": o.pair,
            "direction": o.direction,
            "mae": round(mae, 3),          # ≤ 0
            "mfe": round(mfe, 3),          # ≥ 0
            "pnl_pct": round(o.pnl_percentage, 3),
            "win": (o.pnl_percentage or 0) > 0,
            "dur_min": dur_min,
        })
    return pts


def _compute_hourly_performance(orders):
    """Compute win rate and avg P&L by hour of day (UTC-3)."""
    from datetime import timezone
    UTC_MINUS_3 = timezone(timedelta(hours=-3))
    hourly = {h: [] for h in range(24)}
    _hdays = {}   # 📊 (494) distinct local dates per hour — market-wide effects count in days, not trades
    for o in orders:
        if o.closed_at is None:
            continue
        ct = o.closed_at.replace(tzinfo=timezone.utc) if o.closed_at.tzinfo is None else o.closed_at
        hour = ct.astimezone(UTC_MINUS_3).hour
        hourly[hour].append(o)
        _hdays.setdefault(hour, set()).add(ct.astimezone(UTC_MINUS_3).date())
    result = []
    for h in range(24):
        trades = hourly[h]
        count = len(trades)
        if count == 0:
            # Jul 1, 2026: null (not 0) for no-trade hours so the chart draws a GAP instead of a
            # fabricated 0%-avg / mid-height point that reads like a real breakeven bucket.
            result.append({"hour": h, "label": f"{h:02d}:00", "trades": 0, "wins": 0, "days": 0,
                           "win_rate": None, "avg_pnl_pct": None, "longs": 0, "shorts": 0})
            continue
        wins = sum(1 for o in trades if (o.pnl or 0) > 0)
        longs = sum(1 for o in trades if o.direction == "LONG")
        avg_pnl = round(sum(o.pnl_percentage or 0 for o in trades) / count, 4)
        result.append({
            "hour": h, "label": f"{h:02d}:00", "trades": count, "wins": wins, "days": len(_hdays.get(h, ())),
            "win_rate": round(wins / count * 100, 1),
            "avg_pnl_pct": avg_pnl,
            "longs": longs, "shorts": count - longs,
        })
    return result


_DAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

def _compute_daily_performance(orders):
    """Compute win rate and avg P&L by day of week (UTC-3)."""
    from datetime import timezone
    UTC_MINUS_3 = timezone(timedelta(hours=-3))
    daily = {d: [] for d in range(7)}
    _ddays = {}   # 📊 (494) distinct local dates per weekday — a 2-week batch has 2 Saturdays, not 30 independent trades
    for o in orders:
        if o.closed_at is None:
            continue
        ct = o.closed_at.replace(tzinfo=timezone.utc) if o.closed_at.tzinfo is None else o.closed_at
        weekday = ct.astimezone(UTC_MINUS_3).weekday()
        daily[weekday].append(o)
        _ddays.setdefault(weekday, set()).add(ct.astimezone(UTC_MINUS_3).date())
    result = []
    for d in range(7):
        trades = daily[d]
        count = len(trades)
        if count == 0:
            # Jul 1, 2026: null (not 0) for no-trade days — draw a gap, not a fake breakeven point.
            result.append({"day": d, "label": _DAY_LABELS[d], "trades": 0, "wins": 0, "days": 0,
                           "win_rate": None, "avg_pnl_pct": None, "longs": 0, "shorts": 0})
            continue
        wins = sum(1 for o in trades if (o.pnl or 0) > 0)
        longs = sum(1 for o in trades if o.direction == "LONG")
        avg_pnl = round(sum(o.pnl_percentage or 0 for o in trades) / count, 4)
        result.append({
            "day": d, "label": _DAY_LABELS[d], "trades": count, "wins": wins, "days": len(_ddays.get(d, ())),
            "win_rate": round(wins / count * 100, 1),
            "avg_pnl_pct": avg_pnl,
            "longs": longs, "shorts": count - longs,
        })
    return result


_TIME_BLOCK_LABELS = ["00-04", "04-08", "08-12", "12-16", "16-20", "20-24"]

_VOL_BINS = [
    # May 12: refined 5 → 8 bins. Split "< 0.95" into three (very-low/low/edge)
    # and "> 1.25" into two (high/extreme) — both zones are where bleed lives.
    # May 19: further split "< 0.70" into "< 0.50" and "0.50-0.70" to surface
    # extreme-low-volume entries in finer detail (PROMUSDT NP today landed in <0.70).
    # Empty cells in the 2D cross-tab auto-drop.
    ("< 0.50", 0.0, 0.50),
    ("0.50-0.70", 0.50, 0.70),
    ("0.70-0.85", 0.70, 0.85),
    ("0.85-0.95", 0.85, 0.95),
    ("0.95-1.05", 0.95, 1.05),
    ("1.05-1.10", 1.05, 1.10),
    ("1.10-1.25", 1.10, 1.25),
    ("1.25-1.50", 1.25, 1.50),
    ("> 1.50", 1.50, 999.0),
]

def _compute_ttp_ratio(o):
    """Time-to-Peak Ratio (Apr 28, Trade Quality Metric).

    Where in the hold did the trade reach its peak P&L?
    - Ratio 0.0 = peaked at entry (instantaneous)
    - Ratio 0.5 = peaked at midpoint of hold
    - Ratio 1.0 = peaked at close (no give-back, but maybe just lucky on exit timing)

    Returns None for trades that:
    - Never went positive (peak_pnl <= 0)
    - Don't have peak_reached_at recorded (older trades pre-tracking)
    - Are still open (closed_at is None)
    - Closed instantaneously (zero duration)
    """
    if o.closed_at is None or o.opened_at is None:
        return None
    if o.peak_pnl is None or o.peak_pnl <= 0:
        return None
    if o.peak_reached_at is None:
        return None
    total_secs = (o.closed_at - o.opened_at).total_seconds()
    if total_secs <= 0:
        return None
    peak_secs = (o.peak_reached_at - o.opened_at).total_seconds()
    if peak_secs < 0:
        return None
    ratio = peak_secs / total_secs
    return max(0.0, min(1.0, ratio))


def _vol_bin_label(ratio):
    if ratio is None:
        return None
    for label, lo, hi in _VOL_BINS:
        if lo <= ratio < hi:
            return label
    return _VOL_BINS[-1][0]


def _btc_adx_bucket(o):
    v = getattr(o, 'entry_btc_adx', None)
    if v is None:
        return None
    if v < 18: return '<18'
    if v < 25: return '18-25'
    if v < 30: return '25-30'
    if v < 35: return '30-35'
    return '35+'


def _ema50_alignment_bucket(o):
    v = getattr(o, 'entry_ema50_slope', None)
    if v is None:
        return None
    if abs(v) < 0.04:
        return 'Flat'
    if (v > 0 and (o.direction or 'LONG') == 'LONG') or (v < 0 and (o.direction or 'LONG') == 'SHORT'):
        return 'Aligned'
    return 'Opposite'


def _pair_adx_bucket(o):
    v = getattr(o, 'entry_adx', None)
    if v is None:
        return None
    if v < 18: return '<18'
    if v < 22: return '18-22'
    if v < 25: return '22-25'
    if v < 28: return '25-28'
    if v < 30: return '28-30'
    if v < 33: return '30-33'
    return '33+'


def _di_spread_bucket(o):
    p = getattr(o, 'entry_pos_di', None)
    n = getattr(o, 'entry_neg_di', None)
    if p is None or n is None:
        return None
    spread = abs(p - n)
    if spread < 2: return '< 2'
    if spread < 5: return '2 - 5'
    if spread < 10: return '5 - 10'
    return '> 10'


def _btc_rsi_bucket(o):
    v = getattr(o, 'entry_btc_rsi', None)
    if v is None:
        return None
    if v < 20: return '<20'
    if v < 25: return '20-25'
    if v < 30: return '25-30'
    if v < 35: return '30-35'
    if v < 40: return '35-40'
    if v < 45: return '40-45'
    if v < 50: return '45-50'
    if v < 55: return '50-55'
    if v < 60: return '55-60'
    if v < 65: return '60-65'
    if v < 70: return '65-70'
    return '70+'


def _funding_rate_bucket(o):
    v = getattr(o, 'entry_funding_rate', None)
    if v is None:
        return None
    v_pct = v * 100
    if v_pct < -0.05: return '<-0.05%'
    if v_pct < -0.02: return '-0.05 to -0.02%'
    if v_pct < 0.02: return '-0.02 to +0.02%'
    if v_pct < 0.05: return '+0.02 to +0.05%'
    return '>+0.05%'


def _compute_atr_bucket_performance(orders):
    """Performance by Pair ATR(14)% (entry volatility) — May 9.

    Tests the hypothesis that high-volatility pairs systematically lose money.
    Buckets trades by entry_atr_pct and reports per-bucket WR / Avg P&L%.
    Replaces the manual blacklist approach if a clean breakpoint emerges.
    """
    closed = [o for o in orders if o.status == "CLOSED" and o.entry_atr_pct is not None and o.pnl is not None]
    if not closed:
        return []
    # May 9: finer 0.10% buckets in the discriminating zone (0.25-0.85), with
    # wider 0.85-1.00 and ≥1.00 catchalls since data is thin at high ATR.
    # May 15 PM: split ≥1.00% into 1.00-1.25 / 1.25-1.50 / 1.50-2.00 / >2.00
    # to expose the LONG-ATR-cap zone (cross-sample 1.25-1.50 LONG = killer).
    buckets = [
        ("<0.25%", 0.0, 0.25),
        ("0.25-0.35%", 0.25, 0.35),
        ("0.35-0.45%", 0.35, 0.45),
        ("0.45-0.55%", 0.45, 0.55),
        ("0.55-0.65%", 0.55, 0.65),
        ("0.65-0.75%", 0.65, 0.75),
        ("0.75-0.85%", 0.75, 0.85),
        ("0.85-1.00%", 0.85, 1.00),
        ("1.00-1.25%", 1.00, 1.25),
        ("1.25-1.50%", 1.25, 1.50),
        ("1.50-2.00%", 1.50, 2.00),
        (">2.00%", 2.00, 999),
    ]
    rows = []
    for label, lo, hi in buckets:
        bucket = [o for o in closed if lo <= o.entry_atr_pct < hi]
        if not bucket:
            continue
        n = len(bucket)
        longs = sum(1 for o in bucket if o.direction == "LONG")
        shorts = n - longs
        wins = sum(1 for o in bucket if o.pnl > 0)
        total_pnl = sum(o.pnl for o in bucket)
        avg_pnl_pct = sum(o.pnl_percentage or 0 for o in bucket) / n
        avg_atr = sum(o.entry_atr_pct for o in bucket) / n
        avg_rsi = sum(o.entry_rsi or 0 for o in bucket) / n
        avg_adx = sum(o.entry_adx or 0 for o in bucket) / n
        rows.append({
            "range": label,
            "trades": n,
            "longs": longs,
            "shorts": shorts,
            "win_rate": round(wins / n * 100, 1),
            "avg_pnl": round(total_pnl / n, 2),
            "avg_pnl_pct": round(avg_pnl_pct, 4),
            "total_pnl": round(total_pnl, 2),
            "avg_atr_pct": round(avg_atr, 3),
            "avg_rsi": round(avg_rsi, 1),
            "avg_adx": round(avg_adx, 1),
        })
    return rows


def _regime_family(r):
    """Collapse fine BTC-regime labels to DIRECTION families (Jun 21).

    BULL = STRONG/HEALTHY_BULL · BEAR = STRONG/HEALTHY_BEAR · TRANSITION =
    *_EXHAUSTED (a trend ENDING — its own bucket, NOT folded into parent, so an
    exhausting trend reads as a real shift) · CHOP = CHOPPY_* . Used by the
    regime-drift tables + Regime Transition so "shift" means the market
    DIRECTION turned, not an intensity wobble (HEALTHY↔STRONG = same family).
    """
    if r in ("STRONG_BULL", "HEALTHY_BULL"):
        return "BULL"
    if r in ("STRONG_BEAR", "HEALTHY_BEAR"):
        return "BEAR"
    if r in ("BULL_EXHAUSTED", "BEAR_EXHAUSTED"):
        return "TRANSITION"
    if r in ("CHOPPY_FLAT", "CHOPPY_WEAK"):
        return "CHOP"
    return r or "UNKNOWN"


def _compute_atr_holdtime_crosstab(orders):
    """ATR × Hold-Time Cross-Tab, split by direction (Jun 21).

    Tests the theory: high-ATR trades resolve FAST (hit the fixed ±% stops
    quickly, while the entry thesis still holds); low-ATR trades grind SLOWLY,
    and in the "meanwhile" BTC conditions drift from entry → random outcome.
    Rows = ATR bands × duration cols; per-ATR marginals = median hold-time +
    regime-change% (entry_btc_regime != exit_btc_regime — the drift mechanism).
    SPLIT BY DIRECTION because ATR correlates with sleeve (high-ATR ~ FAN
    shorts w/ runner edge, low-ATR ~ bull-longs) — un-split it reads as an ATR
    edge that is really a sleeve edge. All inputs are existing Order columns.
    """
    def _dv(o):
        return o.direction.value if hasattr(o.direction, "value") else o.direction
    closed = [o for o in orders if o.status == "CLOSED" and o.entry_atr_pct is not None
              and o.pnl is not None and o.opened_at and o.closed_at]
    atr_buckets = [("<0.5", 0.0, 0.5), ("0.5-1.0", 0.5, 1.0), ("1.0-1.5", 1.0, 1.5),
                   ("1.5-2.5", 1.5, 2.5), (">2.5", 2.5, 999.0)]
    dur_buckets = [("<10m", 0, 10), ("10-20m", 10, 20), ("20-40m", 20, 40),
                   ("40-90m", 40, 90), (">90m", 90, 1e12)]

    def _dur(o):
        return (o.closed_at - o.opened_at).total_seconds() / 60.0

    rows = []
    for D in ("LONG", "SHORT"):
        d_orders = [o for o in closed if _dv(o) == D]
        for albl, alo, ahi in atr_buckets:
            band = [o for o in d_orders if alo <= o.entry_atr_pct < ahi]
            if not band:
                continue
            n = len(band)
            wins = sum(1 for o in band if o.pnl > 0)
            durs = sorted(_dur(o) for o in band)
            med = durs[len(durs) // 2]
            reg = sum(1 for o in band if o.exit_btc_regime is not None
                      and _regime_family(o.entry_btc_regime) != _regime_family(o.exit_btc_regime))
            cells = []
            for dlbl, dlo, dhi in dur_buckets:
                c = [o for o in band if dlo <= _dur(o) < dhi]
                if c:
                    cw = sum(1 for o in c if o.pnl > 0)
                    cells.append({
                        "n": len(c),
                        "wr": round(100 * cw / len(c)),
                        "avg": round(sum(o.pnl_percentage or 0 for o in c) / len(c), 2),
                    })
                else:
                    cells.append(None)
            rows.append({
                "direction": D,
                "atr": albl,
                "n": n,
                "wr": round(100 * wins / n),
                "avg": round(sum(o.pnl_percentage or 0 for o in band) / n, 3),
                "med_dur": round(med),
                "reg_chg": round(100 * reg / n),
                "cells": cells,
            })
    return {"dur_labels": [b[0] for b in dur_buckets], "rows": rows}


def _compute_holdtime_atr_table(orders):
    """Hold-Time-primary companion to the ATR cross-tab (Jun 21).

    Rows = duration bands; cols = N / L/S / WR / Avg% / RegChg% / avg-ATR.
    Tests the EFFECT side of the ATR theory: as hold-time grows, does the edge
    decay, does BTC-regime drift climb, and does avg ATR FALL (the inverse of
    the ATR→speed relation)? All inputs are existing Order columns.
    """
    def _dv(o):
        return o.direction.value if hasattr(o.direction, "value") else o.direction
    closed = [o for o in orders if o.status == "CLOSED" and o.pnl is not None
              and o.opened_at and o.closed_at]
    dur_buckets = [("<10m", 0, 10), ("10-20m", 10, 20), ("20-40m", 20, 40),
                   ("40-90m", 40, 90), (">90m", 90, 1e12)]

    def _dur(o):
        return (o.closed_at - o.opened_at).total_seconds() / 60.0
    rows = []
    for dlbl, dlo, dhi in dur_buckets:
        b = [o for o in closed if dlo <= _dur(o) < dhi]
        if not b:
            continue
        n = len(b)
        longs = sum(1 for o in b if _dv(o) == "LONG")
        wins = sum(1 for o in b if o.pnl > 0)
        reg = sum(1 for o in b if o.exit_btc_regime is not None
                  and _regime_family(o.entry_btc_regime) != _regime_family(o.exit_btc_regime))
        atrs = [o.entry_atr_pct for o in b if o.entry_atr_pct is not None]
        rows.append({
            "duration": dlbl, "n": n, "longs": longs, "shorts": n - longs,
            "win_rate": round(100 * wins / n, 1),
            "avg_pnl_pct": round(sum(o.pnl_percentage or 0 for o in b) / n, 3),
            "reg_chg": round(100 * reg / n),
            "avg_atr": round(sum(atrs) / len(atrs), 3) if atrs else None,
        })
    return rows


def _compute_volume_intersection_crosstab(orders):
    """May 10 evening: 2D cross-tab of Global Vol Ratio (rows) × Pair Vol USD (cols).

    Validates the intersection-style rescue clause (Global<0.95 AND Pair Vol $
    <$100M → block; otherwise allow). Per-direction so future asymmetric tuning
    can be data-driven.

    Bucket boundaries match existing 1D tables for cross-reference consistency:
    - Global Vol Ratio rows: matches existing Volume Cross-Tab (Global x Pair) Global axis
    - Pair Vol USD cols: matches Performance by Pair 24h Volume table

    Empty cells (N=0) are dropped from output to keep the table readable.

    Pre-deploy trades have NULL entry_pair_volume_24h_usd and are excluded.
    """
    M = 1_000_000.0
    B = 1_000_000_000.0

    # Bucket boundaries — match existing individual tables.
    # May 18: Global Vol rows use the same _VOL_BINS as Volume Cross-Tab (8-bucket
    # granular scheme) so the two tables align side-by-side. Empty cells still drop.
    global_buckets = list(_VOL_BINS)
    pair_buckets = [
        ("<$30M", 0, 30 * M),
        ("$30-50M", 30 * M, 50 * M),
        ("$50-80M", 50 * M, 80 * M),
        ("$80-100M", 80 * M, 100 * M),
        ("$100-150M", 100 * M, 150 * M),
        ("$150-250M", 150 * M, 250 * M),
        ("$250-500M", 250 * M, 500 * M),
        ("$500M-1B", 500 * M, 1 * B),
        (">$1B", 1 * B, 1e15),
    ]

    def _bucket(value, buckets):
        for name, lo, hi in buckets:
            if lo <= value < hi:
                return name
        return None

    def _direction_rows(direction):
        rows = []
        for r in orders:
            if r.status != "CLOSED" or r.pnl is None:
                continue
            d = (r.direction.value if hasattr(r.direction, 'value') else r.direction) or ""
            if d != direction:
                continue
            gv = r.entry_global_volume_ratio
            pvu = getattr(r, 'entry_pair_volume_24h_usd', None)
            if gv is None or pvu is None:
                continue
            gb = _bucket(gv, global_buckets)
            pb = _bucket(pvu, pair_buckets)
            if gb is None or pb is None:
                continue
            rows.append({'gb': gb, 'pb': pb, 'pnl': r.pnl, 'pnl_pct': r.pnl_percentage or 0.0})

        from collections import defaultdict
        cells = defaultdict(list)
        for rec in rows:
            cells[(rec['gb'], rec['pb'])].append(rec)

        out = []
        for gname, _, _ in global_buckets:
            for pname, _, _ in pair_buckets:
                key = (gname, pname)
                cell = cells.get(key, [])
                if not cell:
                    continue
                n = len(cell)
                wins = sum(1 for c in cell if c['pnl'] > 0)
                total_pnl = sum(c['pnl'] for c in cell)
                avg_pct = sum(c['pnl_pct'] for c in cell) / n
                out.append({
                    'global_bucket': gname,
                    'pair_bucket': pname,
                    'n': n,
                    'win_rate': round(100 * wins / n, 1),
                    'avg_pct': round(avg_pct, 3),
                    'total_pnl': round(total_pnl, 2),
                })
        return out

    return {
        'long': _direction_rows('LONG'),
        'short': _direction_rows('SHORT'),
        'global_buckets': [b[0] for b in global_buckets],
        'pair_buckets': [b[0] for b in pair_buckets],
    }


def _compute_pair_rank_performance(orders):
    """Jun 12: Bucket trades by the pair's volume rank at entry (entry_pair_rank,
    1 = highest 24h volume in the eligible universe, stamped pre-blacklist).

    Read gate for the 50->75 universe expansion: at N>=20 closed trades on
    rank>50 pairs, compare WR / Avg P&L% vs the rank<=50 cohort — revert the
    limit to 50 if materially worse. Also reveals rank structure inside the
    old universe (1-20 vs 21-50) for the first time. Pre-deploy trades have
    NULL entry_pair_rank and are excluded.
    """
    buckets = [
        ("1-10", 1, 10), ("11-20", 11, 20), ("21-30", 21, 30),
        ("31-40", 31, 40), ("41-50", 41, 50),
        (">50", 51, 10_000),
    ]
    closed = [o for o in orders if o.status == "CLOSED" and o.pnl is not None]
    rows = []
    for name, lo, hi in buckets:
        b = [o for o in closed
             if getattr(o, 'entry_pair_rank', None) is not None
             and lo <= o.entry_pair_rank <= hi]
        if not b:
            continue
        n = len(b)
        wins = sum(1 for o in b if o.pnl > 0)
        n_long = sum(1 for o in b if (o.direction.value if hasattr(o.direction, 'value') else o.direction) == "LONG")
        vols = [o.entry_pair_volume_24h_usd for o in b if getattr(o, 'entry_pair_volume_24h_usd', None)]
        rows.append({
            "bucket": name,
            "n": n,
            "n_long": n_long,
            "n_short": n - n_long,
            "win_rate": round(100 * wins / n, 1),
            "avg_pnl": round(sum(o.pnl for o in b) / n, 2),
            "avg_pct": round(sum(o.pnl_percentage or 0 for o in b) / n, 3),
            "total_pnl": round(sum(o.pnl for o in b), 2),
            "avg_volume_usd": round(sum(vols) / len(vols), 0) if vols else None,
        })
    return rows


def _compute_pair_age_performance(orders):
    """Jul 13: Bucket trades by the pair's listing age (entry_pair_age_days, days since
    Binance onboardDate, stamped at entry). Read gate for the new-listing filter
    180->90-day step-down: at N>=10 closed trades on age 90-180d pairs, compare WR /
    Avg P&L% vs the >=180d cohorts — revert the filter to 180 if the young cohort runs
    <=40% WR AND net-negative (watch SHORTS on young pairs especially — squeeze tail).
    Pre-deploy trades have NULL age and are excluded."""
    buckets = [
        ("90-180d ✦", 90, 180), ("180-365d", 180, 365),
        ("1-2y", 365, 730), (">2y", 730, 100_000), ("<90d ⚠", 0, 90),
    ]
    closed = [o for o in orders if o.status == "CLOSED" and o.pnl is not None]
    rows = []
    for name, lo, hi in buckets:
        b = [o for o in closed
             if getattr(o, 'entry_pair_age_days', None) is not None
             and lo <= o.entry_pair_age_days < hi]
        if not b:
            continue
        n = len(b)
        wins = sum(1 for o in b if o.pnl > 0)
        n_long = sum(1 for o in b if (o.direction.value if hasattr(o.direction, 'value') else o.direction) == "LONG")
        pairs = len({o.pair for o in b})
        rows.append({
            "bucket": name,
            "n": n,
            "n_long": n_long,
            "n_short": n - n_long,
            "n_pairs": pairs,
            "win_rate": round(100 * wins / n, 1),
            "avg_pnl": round(sum(o.pnl for o in b) / n, 2),
            "avg_pct": round(sum(o.pnl_percentage or 0 for o in b) / n, 3),
            "total_pnl": round(sum(o.pnl for o in b), 2),
        })
    return rows


def _compute_pair_volume_bucket_performance(orders):
    """May 10: Bucket trades by absolute pair 24h USD volume at entry.

    Goal: find the structural threshold below which pairs systematically
    underperform — instead of blacklisting pairs one-by-one. Once 2-sample
    evidence shows a clean breakpoint, can promote to a min_pair_volume
    filter.

    Buckets (in USD): <30M, 30-50M, 50-80M, 80-100M, 100-150M, 150-250M,
    250-500M, 500M-1B, >1B. Granular at low end (kill-zone hypothesis),
    wider at high end (liquid mid-large caps).

    Pre-deploy trades have NULL entry_pair_volume_24h_usd and are excluded.
    """
    M = 1_000_000.0
    B = 1_000_000_000.0
    buckets = [
        ("<$30M",      0,        30 * M),
        ("$30-50M",    30 * M,   50 * M),
        ("$50-80M",    50 * M,   80 * M),
        ("$80-100M",   80 * M,   100 * M),
        ("$100-150M",  100 * M,  150 * M),
        ("$150-250M",  150 * M,  250 * M),
        ("$250-500M",  250 * M,  500 * M),
        ("$500M-1B",   500 * M,  1 * B),
        (">$1B",       1 * B,    1e15),
    ]
    closed = [o for o in orders if o.status == "CLOSED" and o.pnl is not None]
    rows = []
    for name, lo, hi in buckets:
        b = [o for o in closed
             if getattr(o, 'entry_pair_volume_24h_usd', None) is not None
             and lo <= o.entry_pair_volume_24h_usd < hi]
        if not b:
            continue
        n = len(b)
        wins = sum(1 for o in b if o.pnl > 0)
        total_pnl = sum(o.pnl for o in b)
        avg_pct = sum(o.pnl_percentage or 0 for o in b) / n
        avg_vol_usd = sum(o.entry_pair_volume_24h_usd for o in b) / n
        # direction split
        n_long = sum(1 for o in b if (o.direction.value if hasattr(o.direction, 'value') else o.direction) == "LONG")
        n_short = n - n_long
        # average RSI/ADX for context
        rsis = [o.entry_rsi for o in b if o.entry_rsi is not None]
        adxs = [o.entry_adx for o in b if o.entry_adx is not None]
        rows.append({
            "bucket": name,
            "n": n,
            "n_long": n_long,
            "n_short": n_short,
            "win_rate": round(100 * wins / n, 1),
            "total_pnl": round(total_pnl, 2),
            "avg_pnl": round(total_pnl / n, 2),
            "avg_pct": round(avg_pct, 3),
            "avg_volume_usd": round(avg_vol_usd, 0),
            "avg_rsi": round(sum(rsis) / len(rsis), 1) if rsis else None,
            "avg_adx": round(sum(adxs) / len(adxs), 2) if adxs else None,
        })
    return rows


def _compute_pair_performance(orders):
    """Per-pair performance: one row per pair with L/S breakdown"""
    closed = [o for o in orders if o.status == "CLOSED" and o.pnl is not None]
    from collections import defaultdict
    buckets = defaultdict(list)
    for o in closed:
        buckets[o.pair].append(o)
    rows = []
    for pair, trades in buckets.items():
        n = len(trades)
        longs = sum(1 for o in trades if o.direction == "LONG")
        shorts = n - longs
        wins = sum(1 for o in trades if o.pnl > 0)
        total_pnl = sum(o.pnl for o in trades)
        hold_hours = []
        for o in trades:
            if o.closed_at and o.opened_at:
                delta = (o.closed_at - o.opened_at).total_seconds() / 3600
                hold_hours.append(delta)
        avg_hold = sum(hold_hours) / len(hold_hours) if hold_hours else 0
        pnl_pct_sum = sum(o.pnl_percentage or 0 for o in trades)
        slippage_trades = [o for o in trades if o.exit_slippage_pct is not None]
        avg_slippage = round(sum(o.exit_slippage_pct for o in slippage_trades) / len(slippage_trades), 4) if slippage_trades else None
        # May 9: AvgATR% per pair — testing hypothesis "high volatility pairs drive losses"
        atr_trades = [o.entry_atr_pct for o in trades if o.entry_atr_pct is not None
                      and (getattr(o, 'entry_strategy', None) or "") != "MANUAL"]   # 📐 bot entries only (manual stamps since 138)
        avg_atr = round(sum(atr_trades) / len(atr_trades), 3) if atr_trades else None
        rows.append({
            "pair": pair,
            "longs": longs,
            "shorts": shorts,
            "trades": n,
            "win_rate": round(wins / n * 100, 1),
            "avg_pnl": round(total_pnl / n, 2),
            "avg_pnl_pct": round(pnl_pct_sum / n, 4),
            "total_pnl": round(total_pnl, 2),
            "avg_hold_hours": avg_hold,
            "avg_slippage_pct": avg_slippage,
            "avg_atr_pct": avg_atr,
        })
    rows.sort(key=lambda r: r["total_pnl"], reverse=True)
    return rows


def _compute_volume_crosstab(orders):
    """Cross-tab: Direction x GlobalVolBin x PairVolBin -> #Trades, WinRate, AvgP&L, TotalP&L"""
    rows = []
    closed = [o for o in orders if o.status == "CLOSED" and o.pnl is not None]
    for direction in ("LONG", "SHORT"):
        dir_orders = [o for o in closed if o.direction == direction]
        for g_label, g_lo, g_hi in _VOL_BINS:
            for p_label, p_lo, p_hi in _VOL_BINS:
                bucket = [
                    o for o in dir_orders
                    if o.entry_global_volume_ratio is not None
                    and o.entry_pair_volume_ratio is not None
                    and g_lo <= o.entry_global_volume_ratio < g_hi
                    and p_lo <= o.entry_pair_volume_ratio < p_hi
                ]
                if not bucket:
                    continue
                n = len(bucket)
                wins = sum(1 for o in bucket if o.pnl > 0)
                total_pnl = sum(o.pnl for o in bucket)
                hold_hours = []
                for o in bucket:
                    if o.closed_at and o.opened_at:
                        hold_hours.append((o.closed_at - o.opened_at).total_seconds() / 3600)
                avg_hold = sum(hold_hours) / len(hold_hours) if hold_hours else 0
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in bucket)
                rows.append({
                    "direction": direction,
                    "global_vol": g_label,
                    "pair_vol": p_label,
                    "trades": n,
                    "win_rate": round(wins / n * 100, 1),
                    "avg_pnl": round(total_pnl / n, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / n, 4),
                    "total_pnl": round(total_pnl, 2),
                    "avg_hold_hours": avg_hold,
                })
    return rows


# May 25 — refactored from 11 narrow 5% bins to 7 wider purpose-built bins.
# OLD: <25 / 25-30 / 30-35 / 35-40 / 40-45 / 45-50 / 50-55 / 55-60 / 60-65 / 65-70 / 70%+
# NEW: <30 / 30-50 / 50-60 / 60-70 / 70-80 / 80-85 / 85%+
# Rationale: old layout lumped everything ≥70% into one bucket, masking the
# SHORT 85%+ capitulation cliff (-$764 cross-batch). New layout collapses
# rarely-populated low end (25-50% was 89 trades across 5 narrow bins) into
# 30-50 single bucket, and SPLITS the formerly-lumped tail into 70-80, 80-85,
# 85%+ so the cliff is visible. LONG worst zone (60-70%, -$1,428 cross-batch)
# gets its own row. Same boundaries for both directions (LONG uses Bull%,
# SHORT uses Bear%, same bin definitions).
_BREADTH_BINS = [
    ("< 30%", 0, 30),
    ("30-50%", 30, 50),
    ("50-60%", 50, 60),
    ("60-70%", 60, 70),
    ("70-80%", 70, 80),
    ("80-85%", 80, 85),
    ("85%+", 85, 101),
]


def _compute_breadth_crosstab(orders):
    """Cross-tab: Direction x Breadth% bin -> #Trades, WinRate, AvgP&L, TotalP&L
    For LONGs: binned by entry_bull_pct; for SHORTs: binned by entry_bear_pct."""
    rows = []
    closed = [o for o in orders if o.status == "CLOSED" and o.pnl is not None]
    for direction in ("LONG", "SHORT"):
        dir_orders = [o for o in closed if o.direction == direction]
        for b_label, b_lo, b_hi in _BREADTH_BINS:
            if direction == "LONG":
                bucket = [o for o in dir_orders if o.entry_bull_pct is not None and b_lo <= o.entry_bull_pct < b_hi]
            else:
                bucket = [o for o in dir_orders if o.entry_bear_pct is not None and b_lo <= o.entry_bear_pct < b_hi]
            if not bucket:
                continue
            n = len(bucket)
            wins = sum(1 for o in bucket if o.pnl > 0)
            total_pnl = sum(o.pnl for o in bucket)
            hold_hours = []
            for o in bucket:
                if o.closed_at and o.opened_at:
                    hold_hours.append((o.closed_at - o.opened_at).total_seconds() / 3600)
            avg_hold = sum(hold_hours) / len(hold_hours) if hold_hours else 0
            pnl_pct_sum = sum(o.pnl_percentage or 0 for o in bucket)
            rows.append({
                "direction": direction,
                "breadth_bin": b_label,
                "trades": n,
                "win_rate": round(wins / n * 100, 1),
                "avg_pnl": round(total_pnl / n, 2),
                "avg_pnl_pct": round(pnl_pct_sum / n, 4),
                "total_pnl": round(total_pnl, 2),
                "avg_hold_hours": avg_hold,
            })
    return rows


def _compute_day_time_heatmap(orders):
    """Compute win rate and avg P&L by day-of-week x 4-hour block (UTC-3)."""
    from datetime import timezone
    UTC_MINUS_3 = timezone(timedelta(hours=-3))
    grid = {}
    for d in range(7):
        for b in range(6):
            grid[(d, b)] = []
    for o in orders:
        if o.closed_at is None:
            continue
        ct = o.closed_at.replace(tzinfo=timezone.utc) if o.closed_at.tzinfo is None else o.closed_at
        local = ct.astimezone(UTC_MINUS_3)
        weekday = local.weekday()
        block = local.hour // 4
        grid[(weekday, block)].append(o)
    result = []
    for d in range(7):
        for b in range(6):
            trades = grid[(d, b)]
            count = len(trades)
            if count == 0:
                result.append({"day": d, "day_label": _DAY_LABELS[d],
                               "block": b, "block_label": _TIME_BLOCK_LABELS[b],
                               "trades": 0, "wins": 0, "win_rate": 0, "avg_pnl_pct": 0, "pnl": 0.0})
                continue
            wins = sum(1 for o in trades if (o.pnl or 0) > 0)
            avg_pnl = round(sum(o.pnl_percentage or 0 for o in trades) / count, 4)
            result.append({
                "day": d, "day_label": _DAY_LABELS[d],
                "block": b, "block_label": _TIME_BLOCK_LABELS[b],
                "trades": count, "wins": wins,
                "win_rate": round(wins / count * 100, 1),
                "avg_pnl_pct": avg_pnl,
                "pnl": round(sum(o.pnl or 0 for o in trades), 2),   # 📊 (494) the cell's realised $
            })
    return result


def _compute_time_buckets(orders, bucket_minutes=None):
    """Group closed trades into CLOCK-ALIGNED time buckets and compute per-bucket stats.

    Jul 1, 2026 rewrite (chart review): buckets are floored to clock quarters (:00/:15/:30/:45)
    instead of the first-trade minute, and EMPTY interior windows are FILLED so the x-axis is
    real linear time — a 3h gap between two active windows now renders as 3h of empty buckets,
    not one step (the old collapsed axis made "when did conditions shift?" unreadable). Filling is
    capped at MAX_BUCKETS (48h @15min); a longer span (rare — usually a multi-day 'Total') falls
    back to active-only so the payload can't explode. Empty filled buckets keep numeric 0 (not
    null) on purpose: the Portfolio-Value line SHOULD span them flat (no trades = no equity move).
    """
    from datetime import timezone
    UTC_MINUS_3 = timezone(timedelta(hours=-3))
    MAX_BUCKETS = 192  # the fill cap: 15 min ≤ 1 day (97) · 1 h ≤ 3 days (73) · 4 h ≤ 30 days (181) · 1 day ≤ 192 days; beyond → active-only
    try:
        timed = [(o, o.closed_at.replace(tzinfo=timezone.utc) if o.closed_at and o.closed_at.tzinfo is None else o.closed_at)
                 for o in orders if o.closed_at is not None]
        if not timed:
            return []
        timed.sort(key=lambda x: x[1])
        if bucket_minutes is None:
            # 📊 (DECISION_LOG 494) bucket size follows the span: 15 min ≤ 1 day · 1 h ≤ 3 days · 4 h ≤ 30 days · 1 day beyond — a
            # 2-week batch at 15 min was ~1,300 slots (past MAX_BUCKETS → the active-only fallback, so the axis was NOT linear time)
            _span_h = (timed[-1][1] - timed[0][1]).total_seconds() / 3600.0
            bucket_minutes = 15 if _span_h <= 24 else (60 if _span_h <= 72 else (240 if _span_h <= 720 else 1440))

        def _floor(ct):
            # clock-align in LOCAL time (UTC-3, the chart's clock): 15-min → :00/:15/:30/:45, 4 h → 00/04/08…, 1 day → midnight
            lt = ct.astimezone(UTC_MINUS_3)
            _m = ((lt.hour * 60 + lt.minute) // bucket_minutes) * bucket_minutes
            return lt.replace(hour=_m // 60, minute=_m % 60, second=0, microsecond=0)

        buckets = {}
        for o, ct in timed:
            buckets.setdefault(_floor(ct), []).append(o)

        start_bk, end_bk = _floor(timed[0][1]), _floor(timed[-1][1])
        span = int((end_bk - start_bk).total_seconds() // (bucket_minutes * 60)) + 1
        if span <= MAX_BUCKETS:
            keys = [start_bk + timedelta(minutes=bucket_minutes * i) for i in range(span)]
        else:
            keys = sorted(buckets.keys())  # too long to fill — active-only fallback
        # cross-day labels when the span exceeds a day, else compact HH:MM
        _fmt = "%m/%d" if bucket_minutes >= 1440 else ("%m/%d %H:%M" if span > (24 * 60 // bucket_minutes) else "%H:%M")

        result = []
        cumulative_pnl = 0
        for bk in keys:
            bucket_orders = buckets.get(bk, [])
            count = len(bucket_orders)
            pnl_sum = sum(o.pnl or 0 for o in bucket_orders)
            cumulative_pnl += pnl_sum
            wins = sum(1 for o in bucket_orders if (o.pnl or 0) > 0)
            longs = sum(1 for o in bucket_orders if o.direction == "LONG")
            shorts = count - longs
            # 📐 Sep-30: P&L and counts are account-level (MANUAL included); the entry-indicator averages describe the
            # BOT's entries only — manual fills carry the same stamps since DECISION_LOG 138 and must not move them
            _sys = [o for o in bucket_orders if (getattr(o, 'entry_strategy', None) or "") != "MANUAL"]
            rsis = [o.entry_rsi for o in _sys if o.entry_rsi is not None]
            gaps = [o.entry_gap for o in _sys if o.entry_gap is not None]
            adxs = [o.entry_adx for o in _sys if o.entry_adx is not None]
            gaps58 = [o.entry_ema_gap_5_8 for o in _sys if o.entry_ema_gap_5_8 is not None]
            gaps813 = [getattr(o, 'entry_ema_gap_8_13', None) for o in _sys if getattr(o, 'entry_ema_gap_8_13', None) is not None]
            local_time = bk.astimezone(UTC_MINUS_3)
            result.append({
                "time": local_time.strftime(_fmt),
                "trades": count,
                "bucket_min": bucket_minutes,   # 📊 (494) the chart caption names the bucket size
                "t_end_ms": int((bk + timedelta(minutes=bucket_minutes)).timestamp() * 1000),   # 📊 (495) window END — the balance walk
                "longs": longs,
                "shorts": shorts,
                "wins": wins,
                "win_rate": round(wins / count * 100, 1) if count > 0 else 0,
                "pnl": round(pnl_sum, 2),
                "avg_pnl": round(pnl_sum / count, 2) if count > 0 else 0,
                "cumulative_pnl": round(cumulative_pnl, 2),
                "avg_rsi": round(sum(rsis) / len(rsis), 1) if rsis else None,
                "avg_gap": round(sum(gaps) / len(gaps), 4) if gaps else None,
                "avg_gap58": round(sum(gaps58) / len(gaps58), 4) if gaps58 else None,
                "avg_gap813": round(sum(gaps813) / len(gaps813), 4) if gaps813 else None,
                "avg_adx": round(sum(adxs) / len(adxs), 1) if adxs else None
            })
        return result
    except Exception as e:
        logger.error(f"[PERF] Error computing time buckets: {e}\n{traceback.format_exc()}")
        return []


_CAPUSE_CACHE = {"at": 0.0, "key": None, "val": None}


def _capuse_tradeable_fn():
    """💧 (DL 507) balance → tradeable on TOTAL equity, the engine's reserve line (calculate_position_size mirror incl. the fee-reserve usd
    and pct legs, the activity-dependent burn leg left out) — continuous and non-decreasing, so no tier makes a withdrawal look free."""
    from services.trading_engine import _reserve_schedule_target as _sched
    _inv = config.trading_config.investment
    mode = _inv.reserve_mode
    fee_usd = max(0.0, float(getattr(_inv, 'fee_reserve_usd', 0.0) or 0.0))
    fee_pct = max(0.0, float(getattr(_inv, 'fee_reserve_pct', 0.0) or 0.0))

    def tf(e):
        e = max(0.0, float(e or 0.0))
        tgt = None
        if mode == "schedule":
            t = _sched(getattr(_inv, 'reserve_schedule', ''), e)
            tgt = t if (t is not None and t > 0) else None
        fee = max(fee_usd, fee_pct / 100.0 * (min(e, tgt) if tgt is not None else e))
        if tgt is not None:
            res = max(e - tgt, fee)                                   # (424) the larger of the two with an active tier
        elif mode == "working_capital":
            w = float(getattr(_inv, 'working_capital_target', 0.0) or 0.0)
            res = (max(0.0, e - w) if w > 0 else 0.0) + fee
        elif mode == "percentage":
            res = e * float(_inv.reserve_percentage or 0.0) / 100.0 + fee
        elif mode == "schedule":
            res = fee
        else:
            res = float(_inv.reserve_fixed or 0.0) + fee
        return max(0.0, e - res)
    return tf


async def _capital_use_now(db: AsyncSession, equity_now, tradeable, paper: bool) -> dict:
    """💧 (DECISION_LOG 507) Withdrawable (caps) — services.capital_use: the most that can leave the account while the bot's traded size
    falls ≤ 1 %, on the CLOSED fills opened in the last 7 days, every wanted size re-priced at TODAY's balance on the reserve line
    (equity at open = equity now − realised $ closed since − net flows since: paper = paper_balance edits, live = the real Binance
    transfers the card reads, BNB-swap legs out; paper fund expenses −). Inputs cached 60 s (paper: per equity to $1, so a paper edit refetches at once; live:
    per mode — its equity moves with unrealised P&L); the math runs on every call. Live equity = the engine's sizing base. Never raises — an error → None (the card hides the line)."""
    try:
        from services import capital_use as _CU
        # paper equity moves only on closes / paper edits → key on it (a paper withdrawal refetches at once); live equity moves with
        # unrealised P&L every poll → key on the mode only (60 s)
        key = (bool(paper), round(float(equity_now or 0.0), 0) if paper else None)
        if _CAPUSE_CACHE["key"] == key and time.time() - _CAPUSE_CACHE["at"] < 60:
            rows, closed, flows, now = _CAPUSE_CACHE["val"]
        else:
            now = datetime.utcnow()
            since = now - timedelta(days=_CU.WINDOW_DAYS)
            _cols = ("status", "entry_strategy", "direction", "confidence", "cell_multiplier_source", "opened_at", "closed_at", "pnl",
                     "entry_desired_notional", "entry_liquidity_cap_notional")
            res = (await db.execute(select(*[getattr(Order, c) for c in _cols]).where(and_(Order.status == "CLOSED", Order.is_paper == bool(paper),
                                                                                         or_(Order.opened_at >= since, Order.closed_at >= since))))).all()
            from types import SimpleNamespace as _NS
            rows = [_NS(**dict(zip(_cols, r))) for r in res]          # plain values — safe to cache across requests
            closed = [(o.closed_at, o.pnl) for o in rows if o.closed_at is not None]
            if paper:
                cl = (await db.execute(select(ConfigChangeLog.changed_at, ConfigChangeLog.old_value, ConfigChangeLog.new_value).where(and_(
                    ConfigChangeLog.field == "paper_balance", ConfigChangeLog.changed_at >= since)))).all()
                flows = []
                for t, o_, n_ in cl:
                    try:
                        flows.append((t, float(n_) - float(o_)))
                    except (TypeError, ValueError):
                        continue
                fx = (await db.execute(select(FundExpense.created_at, FundExpense.amount).where(and_(
                    FundExpense.is_paper == True, FundExpense.created_at >= since)))).all()
                flows += [(t, -abs(float(a or 0.0))) for t, a in fx]          # a paper fund expense leaves the paper balance
            else:
                # the REAL external transfers the live card already reads (Binance TRANSFER rows minus the bot's own BNB-swap legs) —
                # a withdrawal shows without any ledger booking
                _since_ms = int(since.replace(tzinfo=timezone.utc).timestamp() * 1000)
                flows = [(datetime.utcfromtimestamp(ts / 1000.0), float(a or 0.0))
                         for ts, a in await _external_flow_rows(db, _since_ms, max_age_s=LIVE_CARD_TRANSFER_CACHE_S)]
            _CAPUSE_CACHE.update(at=time.time(), key=key, val=(rows, closed, flows, now))
        cu = _CU.compute(rows, now=now, equity_now=equity_now, equity_at=_CU.equity_at_fn(equity_now, closed, flows),
                         tradeable_fn=_capuse_tradeable_fn())
        cu["tradeable"] = round(float(tradeable or 0.0), 2)
        return cu
    except Exception as e:
        logger.warning(f"[CAPITAL_USE] compute failed: {e}")
        return None


def _compute_liquidity_sizing(orders):
    """Liquidity Sizing table (Jun 2, observation-only) — CLOSED trades whose notional
    was throttled by the ① per-pair liquidity cap and/or ② gross-notional cap.
    Reason is reconstructed from columns (no reason column stored):
      desired = entry_desired_notional, final = notional_value, liq_cap = entry_liquidity_cap_notional.
      LIQ bound   ⇔ liq_cap < desired (① reduced the order)
      GROSS bound ⇔ final < (liq_cap or desired)   (② reduced it further/instead)
    """
    total = len(orders)
    rows = []
    throttles = []
    liq_n = 0
    gross_n = 0
    for o in orders:
        if not getattr(o, 'liquidity_capped', False):
            continue
        desired = getattr(o, 'entry_desired_notional', None)
        final = getattr(o, 'notional_value', None)
        liq_cap = getattr(o, 'entry_liquidity_cap_notional', None)
        if not desired or desired <= 0 or final is None:
            continue
        throttle = 1.0 - (final / desired)
        eps = max(1.0, abs(desired) * 1e-6)
        liq_bound = (liq_cap is not None) and (liq_cap < desired - eps)
        ref = liq_cap if liq_cap is not None else desired
        gross_bound = (final < ref - eps) and not getattr(o, 'bracket_capped', False)   # 🪜 Oct-1: a later exchange-bracket resize is not the gross cap
        # Aug-3: LIQ2 = the spike low-vol raised cap (0.2%) — derived from the persisted
        # cap-to-volume ratio (>0.11% means the raised pct set the cap, not the global 0.1%).
        _lv_vol = getattr(o, 'entry_pair_volume_24h_usd', None)
        _liq_tag = 'LIQ2' if (liq_bound and _lv_vol and liq_cap and (liq_cap / _lv_vol * 100.0) > 0.11) else 'LIQ'
        if liq_bound and gross_bound:
            reason = f'{_liq_tag}+GROSS'
        elif gross_bound:
            reason = 'GROSS'
        else:
            reason = _liq_tag  # liq_bound (or fallback when flag set but unclassifiable)
        if 'LIQ' in reason:
            liq_n += 1
        if 'GROSS' in reason:
            gross_n += 1
        throttles.append(throttle)
        # Jul 30 (operator): sleeve · cell label — which book the throttled order belongs to
        # (the table was 7/7 spike fades and nothing said so). entry_strategy + cell tag when
        # one exists and differs from the strategy (SPIKE_FADE strategy + SPIKE_FADE cell = one label).
        _strat = (getattr(o, 'entry_strategy', None) or 'MOMENTUM')
        _cell = (getattr(o, 'cell_multiplier_source', None) or '')
        rows.append({
            'pair': o.pair,
            'direction': o.direction,
            'sleeve': _strat if (not _cell or _cell == _strat) else f"{_strat} · {_cell}",
            'desired': round(desired, 2),
            'final': round(final, 2),
            'throttle_pct': round(throttle * 100, 1),
            'reason': reason,
        })
    rows.sort(key=lambda r: r['throttle_pct'], reverse=True)
    n = len(rows)
    # ① live verdict (Jun 2): entry-fill slippage, capped vs uncapped cohort. ~0 in paper;
    # only meaningful live. Confound noted in CLAUDE.md — capped orders skew to thin pairs / big
    # desired size, which carry more slippage anyway, so read the gap directionally, not absolutely.
    _cap_slips = [o.entry_slippage_pct for o in orders
                  if getattr(o, 'liquidity_capped', False) and getattr(o, 'entry_slippage_pct', None) is not None]
    _unc_slips = [o.entry_slippage_pct for o in orders
                  if not getattr(o, 'liquidity_capped', False) and getattr(o, 'entry_slippage_pct', None) is not None]
    summary = {
        'capped': n,
        'total': total,
        'capped_pct': round(n / total * 100, 1) if total else 0.0,
        'avg_throttle_pct': round(sum(throttles) / len(throttles) * 100, 1) if throttles else 0.0,
        'liq_n': liq_n,
        'gross_n': gross_n,
        'capped_slip_avg': round(sum(_cap_slips) / len(_cap_slips), 4) if _cap_slips else None,
        'capped_slip_n': len(_cap_slips),
        'uncapped_slip_avg': round(sum(_unc_slips) / len(_unc_slips), 4) if _unc_slips else None,
        'uncapped_slip_n': len(_unc_slips),
    }
    return {'rows': rows, 'summary': summary}


# 🧹 (DL 346, review) the regime sleeves have NO Sleeve-select option — their cell tags are the only UI way to slice them, so they
# count as momentum-family here (entry_strategy values as stamped by trading_engine's open path).
_CELL_FILTER_MOMENTUM_FAMILY = ('', 'MOMENTUM', 'BULLRUN_LONG', 'BEARRUN_SHORT')


def _is_momentum_or_flip_strategy(entry_strategy) -> bool:
    """🧹 (DL 346) MOMENTUM (incl. legacy NULL/'' rows), the Bull-Run / Bear-Run regime sleeves, or any FLIP:* source — the books
    whose cell tags are sub-groups the Sleeve filter cannot separate. Every other entry_strategy (FRENZY_*, SPIKE_*, SURGE_*, MANUAL,
    BULL_LONG, …) is its own sleeve."""
    es = (entry_strategy or '').strip().upper()
    return es in _CELL_FILTER_MOMENTUM_FAMILY or es.startswith('FLIP:')


def _flip_source_match(entry_strategy, fs) -> bool:
    """The flip_source filter's per-sleeve match (one predicate for the server filter and the Sleeve-select counts):
    FLIP:<fs> prefix (incl. ×N mult variants) or a bare entry_strategy == fs. `fs` is already stripped + upper-cased."""
    es = (entry_strategy or '').upper()
    return es.startswith(f'FLIP:{fs}') or es == fs


def _cell_source_options(orders) -> list:
    """🧹 (DL 346) Options for the dashboard "Filter by Momentum cell" select: every distinct cell_multiplier_source
    carried by a MOMENTUM / FLIP row. Sleeve-identity tags (FRENZY_WILLY on FRENZY_WILLY rows, SURGE_LONG, SPIKE_FADE, …)
    never appear, because they live only on their own sleeve's rows — decided by entry_strategy, no sleeve-name list to go
    stale. Probe tickets (*_PROBE / FGP_*) stay excluded (they have their own 🪟 table). The filter's values and the
    server-side slicing are unchanged."""
    out = set()
    for o in orders:
        s = getattr(o, 'cell_multiplier_source', None) or ''
        if not s or '_PROBE' in s or 'FGP_' in s:
            continue
        if _is_momentum_or_flip_strategy(getattr(o, 'entry_strategy', None)):
            out.add(s)
    return sorted(out)


# 🧹 (DL 346) "Filter by Sleeve" option value → the config switches the ENGINE reads to open that sleeve (all must be on).
# A value missing here (MOMENTUM, legacy BULL_LONG …) or a switch missing from the config = unknown → shown as active (never hidden wrongly).
SLEEVE_FILTER_SWITCHES = {
    'FAN_RATIO_GATE': ('flip_entry_enabled',),                                  # FLIP:FAN_RATIO_GATE — the flip sleeve's master kill-switch
    'SPIKE_CHASE': ('spike_chase_probe_enabled', 'spike_chase_enabled'),       # probe flag = the chase/fade program's master trigger
    'SPIKE_FADE': ('spike_chase_probe_enabled', 'spike_fade_enabled'),
    'SPIKE_BOUNCE': ('spike_bounce_enabled',),
    'SURGE_LONG': ('surge_long_enabled',),
    'SURGE_SHORT': ('surge_short_enabled',),
    'FRENZY_LONG': ('frenzy_long_enabled',),
    'FRENZY_WIDE': ('frenzy_wide_enabled',),
    'FRENZY_LITE': ('frenzy_lite_enabled',),
    'FRENZY_LITE_RETRY': ('frenzy_lite_enabled', 'frenzy_lite_retry_enabled'),  # the retry runs only while LITE is on
    'FRENZY_WILLY': ('frenzy_willy_enabled', 'frenzy_willy_plain_entries_enabled'),   # 🎲 (587) plain entries can be off while HT runs
    'FRENZY_WILLY_HT': ('frenzy_willy_enabled', 'frenzy_willy_ht_enabled'),    # HT tries only WILLY's refused red bars
    'FLATBASE_SHORT': ('flatbase_short_enabled',),                             # 🩳 (DECISION_LOG 348) its own master switch
    'EXHAUSTION_SHORT': ('exhaustion_short_enabled',),                         # 🪫 (DECISION_LOG 578) its own master switch
    'NOSPOT_SHORT': ('exhaustion_short_enabled', 'nospot_short_enabled'),      # 🚫🔭 (DECISION_LOG 727) judges EXH's no-spot refusals → both switches
    'ENCORE_LONG': ('encore_long_enabled',),                     # 🔁💰 (DECISION_LOG 677)
    'DISTRIBUTION_SHORT': ('distribution_short_enabled',),                     # 📉 (DECISION_LOG 586) its own master switch
}
_SLEEVE_SWITCH_MISSING = object()


def _sleeve_enabled(th, value):
    """True / False from the live config, None = unknown (no mapping, or a switch the config does not carry)."""
    fields = SLEEVE_FILTER_SWITCHES.get((value or '').strip().upper())
    if not fields or th is None:
        return None
    vals = [getattr(th, f, _SLEEVE_SWITCH_MISSING) for f in fields]
    if any(v is _SLEEVE_SWITCH_MISSING for v in vals):
        return None
    if not all(bool(v) for v in vals):
        return False
    if (value or '').strip().upper() == 'FAN_RATIO_GATE':
        # mirror trading_engine._flip_registry: a flip source opens only while it is listed in flip_entry_sources
        src = getattr(th, 'flip_entry_sources', _SLEEVE_SWITCH_MISSING)
        if not isinstance(src, str):
            return None                                   # missing / unreadable → unknown → active
        names = {(part.strip().split(':')[0] or '').strip().upper() for part in src.split(',') if part.strip()}
        return 'FAN_RATIO_GATE' in names
    return True


def _sleeve_filter_status(th, orders) -> dict:
    """🧹 (DL 346) {sleeve_value: {"enabled": True|False|None, "n": closed trades}} for the dashboard's Sleeve select.
    `n` counts with the same matching the server-side flip_source filter uses (FAN = FLIP:FAN_RATIO_GATE* prefix, the
    others = exact entry_strategy); the UI greys an OFF sleeve and disables it only when it is OFF with n == 0."""
    counts = {k: 0 for k in SLEEVE_FILTER_SWITCHES}
    for o in orders:
        es = getattr(o, 'entry_strategy', None)
        for k in counts:
            if _flip_source_match(es, k):
                counts[k] += 1
    return {k: {"enabled": _sleeve_enabled(th, k), "n": counts[k]} for k in SLEEVE_FILTER_SWITCHES}


async def _depth_capacity_rows(db, orders, since, is_paper) -> list:
    """📖📊 (DECISION_LOG 584) the Capacity at Entry rows: guarded bot fills of the view (entry_cap_planned_usd stamped, MANUAL out) →
    services.entry_depth.capacity_rows, with skips = DEPTH_GUARD blocked records of this mode at / after `since` (None = every record).
    Skips are a LOWER BOUND (blocked_signals keeps one row per pair / sleeve / 5m bar — the first refusal of the bar). Never raises."""
    try:
        from services.entry_depth import capacity_rows as _dc_rows
        _g = [o for o in orders if getattr(o, 'entry_cap_planned_usd', None) is not None and (o.entry_strategy or '').upper() != 'MANUAL']
        fills = [dict(sleeve=(o.entry_strategy or '?'), planned=o.entry_cap_planned_usd, final=getattr(o, 'entry_cap_final_usd', None),
                      binding=getattr(o, 'entry_cap_binding_side', None), walk=getattr(o, 'entry_depth_walk_pct', None),
                      slip=getattr(o, 'entry_slippage_pct', None)) for o in _g]
        skips = {}
        conds = [BlockedSignal.is_paper == bool(is_paper), BlockedSignal.lines.like('%DEPTH_GUARD%')]
        if since is not None:
            conds.append(BlockedSignal.at >= since)
        for _sl, _n in (await db.execute(select(BlockedSignal.sleeve, func.count(BlockedSignal.id)).where(and_(*conds))
                                         .group_by(BlockedSignal.sleeve))).all():
            skips[str(_sl)] = int(_n or 0)
        return _dc_rows(fills, skips)
    except Exception as e:
        logger.warning(f"[PERF] depth capacity table skipped: {e!r}")
        return []


async def _compute_performance(db: AsyncSession, regime: str = None, window_hours: int = None,
                                from_date: str = None, to_date: str = None, flip_source: str = None,
                                direction: str = None, cell_source: str = None, origin: str = None, alpha: str = None):
    from services.origin_view import norm_origin, origin_keep, touched_summary
    _origin = norm_origin(origin)
    # 📊 (494) captured HERE: `regime` / `direction` are re-used as loop variables further down, so the request's filters must be read now
    _unfiltered_view = (not any((regime, window_hours, from_date, to_date, flip_source, direction, cell_source, alpha))) and _origin == 'ALL'
    _whole_batch = not any((regime, window_hours, from_date, to_date, flip_source, direction, cell_source, alpha))   # 📐 (869) All / 🤖 / 🖐, no other filter
    result = await db.execute(
        select(Order)
        .where(and_(Order.status == "CLOSED", Order.is_paper == trading_engine.is_paper_mode))
    )
    all_orders = result.scalars().all()
    _book_all = all_orders   # 🧹 (DL 346) the whole closed book (pre-view) — the filter dropdowns' options never depend on a filter
    # 🤖 (DECISION_LOG 323) All · Bot · Manual: filter the WHOLE book first (every table — regime / funnel / flip logs included — reads
    # one side only). The P&L of the side left out (all time) is kept aside: it sits in the real balance, so the initial-balance
    # derivations below remove it and the return multiple / daily compound start from the real capital.
    _origin_out_pnl = 0.0
    if _origin != 'ALL':
        _keep_ids = {id(o) for o in all_orders if origin_keep(getattr(o, 'entry_strategy', None), getattr(o, 'confidence', None), _origin)}
        _origin_out_pnl = sum((o.pnl or 0) for o in all_orders if id(o) not in _keep_ids)
        all_orders = [o for o in all_orders if id(o) in _keep_ids]
    # Jun 14: Flip Entry sleeve — flips stay IN all_orders so they appear in every
    # momentum/diagnostic table (Closing Reason Summary etc.) labeled by their FLIP_*
    # close reason (operator choice: full visibility over KPI purity — note this blends
    # flip P&L into Overall Performance / Daily Compound). Still split out separately
    # for the dedicated Flip Entry Sleeve section below.
    _flip_orders = [o for o in all_orders if (getattr(o, 'entry_strategy', None) or '').startswith('FLIP:')]
    # Amendment #7 (Apr 18): also fetch SIGNAL_EXPIRED rows for Entry Type Performance.
    # These are aborted entry attempts where the signal went stale during the maker wait.
    # They are NOT real trades (no PnL, no fill) so they are excluded from every
    # aggregation except the entry-type breakdown.
    #
    # Split-report fix (May 3, supersedes May 1):
    # SIGNAL_EXPIRED rows don't capture entry_macro_trend (no fill = no regime
    # context). Earlier code zeroed them out entirely for regime sections,
    # which fixed the 315.4% bug (SIGNAL_EXPIRED count / closed-shorts) but
    # also dropped the Aborted row from Entry Conditions by Outcome AND the
    # entire Signal Expired Breakdown table from split reports.
    #
    # Fix: always load all SIGNAL_EXPIRED orders. For regime-filtered calls,
    # filter by DIRECTION so BULLISH section sees LONG aborts only and
    # BEARISH section sees SHORT aborts only. This is correct because the
    # split report itself is direction-segregated (BULLISH = LONG-only,
    # BEARISH = SHORT-only). The 315.4% bug is fixed separately in
    # _compute_entry_type_stats by computing pct_of_total against an
    # aborts-inclusive denominator.
    signal_expired_result = await db.execute(
        select(Order)
        .where(and_(Order.status == "SIGNAL_EXPIRED", Order.is_paper == trading_engine.is_paper_mode))
    )
    _all_signal_expired = signal_expired_result.scalars().all()
    if regime is None:
        signal_expired_orders = _all_signal_expired
    elif regime == 'BULLISH':
        signal_expired_orders = [o for o in _all_signal_expired if (o.direction or 'LONG') == 'LONG']
    elif regime == 'BEARISH':
        signal_expired_orders = [o for o in _all_signal_expired if (o.direction or 'LONG') == 'SHORT']
    else:
        # NEUTRAL or any other regime — no clean direction mapping
        signal_expired_orders = []
    
    # Compute by_macro_trend summary from ALL orders (before filtering)
    macro_trend_performance = {}
    for trend in ['BULLISH', 'BEARISH', 'NEUTRAL']:
        trend_orders = [o for o in all_orders if (o.entry_macro_trend or 'NEUTRAL') == trend
                        and (getattr(o, 'entry_strategy', None) or '').upper() != 'MANUAL']   # 🖐 Sep-29: a read of the systematic book
        trend_longs = [o for o in trend_orders if o.direction == "LONG"]
        trend_shorts = [o for o in trend_orders if o.direction == "SHORT"]
        trend_long_pnl = sum(o.pnl or 0 for o in trend_longs)
        trend_short_pnl = sum(o.pnl or 0 for o in trend_shorts)
        trend_long_inv = sum(o.investment for o in trend_longs)
        trend_short_inv = sum(o.investment for o in trend_shorts)
        trend_long_wins = len([o for o in trend_longs if (o.pnl or 0) > 0])
        trend_short_wins = len([o for o in trend_shorts if (o.pnl or 0) > 0])
        trend_total_pnl = trend_long_pnl + trend_short_pnl
        trend_total_wins = trend_long_wins + trend_short_wins
        trend_total_wr = round(trend_total_wins / len(trend_orders) * 100, 2) if trend_orders else 0
        t_wins_list = [o for o in trend_orders if (o.pnl or 0) > 0]
        t_losses_list = [o for o in trend_orders if (o.pnl or 0) <= 0]
        t_avg_win = sum(o.pnl for o in t_wins_list) / len(t_wins_list) if t_wins_list else 0
        t_avg_loss = sum(o.pnl for o in t_losses_list) / len(t_losses_list) if t_losses_list else 0
        t_rr = round(t_avg_win / abs(t_avg_loss), 2) if t_avg_loss != 0 else 0
        trend_avg_pnl_pct = round(sum(o.pnl_percentage or 0 for o in trend_orders) / len(trend_orders), 4) if trend_orders else 0
        macro_trend_performance[trend] = {
            "total_trades": len(trend_orders),
            "long_trades": len(trend_longs),
            "short_trades": len(trend_shorts),
            "total_pnl": round(trend_total_pnl, 2),
            "total_win_rate": trend_total_wr,
            "avg_pnl_pct": trend_avg_pnl_pct,
            "risk_reward": t_rr,
            "long_pnl": round(trend_long_pnl, 2),
            "short_pnl": round(trend_short_pnl, 2),
            "long_pnl_pct": round(trend_long_pnl / trend_long_inv * 100, 2) if trend_long_inv > 0 else 0,
            "short_pnl_pct": round(trend_short_pnl / trend_short_inv * 100, 2) if trend_short_inv > 0 else 0,
            "long_win_rate": round(trend_long_wins / len(trend_longs) * 100, 2) if trend_longs else 0,
            "short_win_rate": round(trend_short_wins / len(trend_shorts) * 100, 2) if trend_shorts else 0,
        }
    
    # Apply regime filter if requested
    if regime and regime in ('BULLISH', 'BEARISH', 'NEUTRAL'):
        orders = [o for o in all_orders if (o.entry_macro_trend or 'NEUTRAL') == regime]
    else:
        orders = all_orders

    # Apply time-window filter if requested (May 15 PM).
    # window_hours = N restricts to trades closed within the last N hours.
    # from_date / to_date (ISO YYYY-MM-DD, May 18) restrict to a date range and
    # take precedence over window_hours when both provided.
    # Applied AFTER the regime filter so the two compose. Same window applied
    # to signal_expired_orders so SIGNAL_EXPIRED rows in Entry Conditions by
    # Outcome / Signal Expired Breakdown reflect the same recency cut.
    if from_date and to_date:
        try:
            _start = datetime.strptime(from_date, "%Y-%m-%d")
            _end = datetime.strptime(to_date, "%Y-%m-%d") + timedelta(days=1)  # inclusive end of day
            orders = [o for o in orders if o.closed_at and _start <= o.closed_at < _end]
            signal_expired_orders = [o for o in signal_expired_orders if o.closed_at and _start <= o.closed_at < _end]
        except ValueError:
            logger.warning(f"[PERF] Invalid date range from_date={from_date} to_date={to_date}, skipping filter")
    elif window_hours and window_hours > 0:
        _cutoff = datetime.utcnow() - timedelta(hours=window_hours)
        orders = [o for o in orders if o.closed_at and o.closed_at >= _cutoff]
        signal_expired_orders = [o for o in signal_expired_orders if o.closed_at and o.closed_at >= _cutoff]

    if _origin == 'MANUAL':
        signal_expired_orders = []   # (323) aborted maker entries are the bot's
    _origin_touched = touched_summary(orders) if _origin != 'MANUAL' else {"n": 0, "pnl": 0.0}
    # 🧾 (DECISION_LOG 329) 📱 Binance-app trades in this slice (regime / window / view) + ambiguous episodes the recorder skipped (all-time,
    # live only) — both text exports print it. Never raises (a bad state read → 0 skipped).
    try:
        from services.app_trades import app_trades_summary as _ats, load_state as _ats_state
        _amb_n = 0
        if not trading_engine.is_paper_mode:
            _bs_raw = (await db.execute(select(BotState.app_trades_state_json).limit(1))).scalar()
            _amb_n = len((_ats_state(_bs_raw).get("ambiguous") or {}))
        _app_trades = _ats(orders, _amb_n)
    except Exception as _ate:
        logger.debug(f"[PERF] app trades summary skipped: {_ate}")
        _app_trades = {"n": 0, "wins": 0, "wr": None, "pnl": 0.0, "avg_pct": None, "ambiguous_skipped": 0}

    # Apply flip-source filter if requested (Jun 16). Slices the pool by entry_strategy so every
    # downstream table re-computes for ONE flip sleeve in isolation — the per-source evaluation
    # surface for tuning LONG_UNMATCHED_ONLY / PAIR_RSI_OB / FAN_RATIO_GATE independently.
    # Composes AFTER regime + window. Prefix match catches mult variants (FLIP:FAN_RATIO_GATE×2).
    _fs = (flip_source or '').strip().upper()
    if _fs and _fs != 'ALL':
        def _es(o):
            return (getattr(o, 'entry_strategy', None) or '')
        _mom_dir = {'MOMENTUM_LONG': 'LONG', 'MOMENTUM_SHORT': 'SHORT'}.get(_fs)   # 📈📉 (DECISION_LOG 456) the Sleeve select splits momentum by side
        if _fs == 'FLIP':
            orders = [o for o in orders if _es(o).startswith('FLIP:')]
        elif _fs == 'MOMENTUM' or _mom_dir:
            # Non-flip (momentum) = PURE momentum only. Exclude flips (FLIP:*) AND the
            # build-side sleeves (BULL_LONG / BOUNCE_LONG) — they're their own strategies
            # with their own dropdown filters, not pure momentum (Jun 22).
            # Jul 27 (review I3): SPIKE species excluded from pure-momentum too — they
            # are their own program; blending full-size spikes would contaminate the
            # sleeve stats the locked gates read. (Probe-era spike rows carry MOMENTUM
            # labels and stay — cohort key for those = cell_multiplier_source.)
            _SLEEVES = ('BULL_LONG', 'BOUNCE_LONG', 'SPIKE_CHASE', 'SPIKE_FADE', 'SPIKE_BOUNCE', 'BULLRUN_LONG', 'BEARRUN_SHORT', 'SURGE_LONG', 'SURGE_SHORT', 'FRENZY_LONG', 'FRENZY_WIDE', 'FRENZY_LITE', 'FRENZY_LITE_RETRY', 'FRENZY_WILLY', 'MANUAL') + ('FRENZY_WILLY_HT', 'FLATBASE_SHORT', 'EXHAUSTION_SHORT', 'NOSPOT_SHORT', 'DISTRIBUTION_SHORT', 'ENCORE_LONG')   # 🖐 Sep-29: manual fills are never pure momentum  # Sep 15 (deep review): both regime sleeves excluded from pure momentum too
            orders = [o for o in orders if not _es(o).startswith('FLIP:') and _es(o).upper() not in _SLEEVES]
            if _mom_dir:
                orders = [o for o in orders if (getattr(o, 'direction', None) or '').upper() == _mom_dir]
                signal_expired_orders = [o for o in signal_expired_orders if (getattr(o, 'direction', None) or '').upper() == _mom_dir]
        else:
            # FLIP sources match FLIP:<name> (incl. ×N mult variants). Non-flip build-side
            # sleeves (BULL_LONG / BOUNCE_LONG) carry a BARE entry_strategy, so accept an
            # exact match too — lets the filter isolate those long sleeves the same way.
            orders = [o for o in orders if _flip_source_match(_es(o), _fs)]   # 🧹 (DL 346) shared with the Sleeve-select counts
        # SIGNAL_EXPIRED rows are aborted maker entries (never flips) → keep only for MOMENTUM/ALL
        if _fs != 'MOMENTUM' and not _mom_dir:
            signal_expired_orders = []

    # Jul 30: Cell/Door filter (UI: "Filter by Momentum cell" since DL 346) (cell_multiplier_source axis — orthogonal to flip_source: a
    # CALM3D door trade is still MOMENTUM sleeve). FULLSIZE = strip every probe ticket
    # (*_PROBE / FGP_*) so the headline tables show the real-money book; PLAIN = no cell tag
    # (the un-multiplied base book — a view that otherwise exists nowhere); exact tag = that
    # cell in isolation. Composes AFTER regime + window + flip_source, BEFORE direction.
    _cs = (cell_source or '').strip()
    if _cs and _cs.upper() != 'ALL':
        def _cms(o):
            return (getattr(o, 'cell_multiplier_source', None) or '')
        def _is_probe_row(o):
            s = _cms(o)
            return ('_PROBE' in s) or ('FGP_' in s)
        if _cs.upper() == 'FULLSIZE':
            orders = [o for o in orders if not _is_probe_row(o)]
        elif _cs.upper() == 'PLAIN':
            orders = [o for o in orders if not _cms(o)]
        else:
            orders = [o for o in orders if _cms(o) == _cs]
            # aborted maker entries never carry a cell tag → drop for a specific-cell slice
            signal_expired_orders = []

    # Jun 19: Direction filter (LONG / SHORT). Composes AFTER regime + window + flip_source.
    # Now that flip-shorts and bull-longs coexist in the same BTC regime, a per-regime table
    # blends both books — this isolates one side so WR / avg% reflect a single direction.
    _dir = (direction or '').strip().upper()
    if _dir in ('LONG', 'SHORT'):
        orders = [o for o in orders if (getattr(o, 'direction', None) or '').upper() == _dir]
        signal_expired_orders = [o for o in signal_expired_orders
                                 if (getattr(o, 'direction', None) or '').upper() == _dir]
    # 🅰️ (DECISION_LOG 466) Alpha filter: ALPHA = trades stamped Binance-Alpha AT ENTRY · NON_ALPHA = every other trade (stamped False AND
    # the unstamped ones from before 2026-11-04, when no traded coin was Alpha-visible to the bot's universes). Composes after direction.
    _alpha_f = (alpha or '').strip().upper()
    if _alpha_f in ('ALPHA', 'NON_ALPHA'):
        _want = _alpha_f == 'ALPHA'
        orders = [o for o in orders if (getattr(o, 'entry_pair_alpha', None) is True) == _want]
        signal_expired_orders = [o for o in signal_expired_orders if (getattr(o, 'entry_pair_alpha', None) is True) == _want]
    # 🖐 Sep-29: every ENTRY-INDICATOR table below is a read of the systematic book — MANUAL fills (which now carry the pair/BTC
    # readings at the click) must never enter those buckets. Totals, balances and the sleeve table keep using `orders`.
    _ind_orders = [o for o in orders if (getattr(o, 'entry_strategy', None) or '').upper() != 'MANUAL']

    # 🧹 (DL 346, review) the filter-dropdown helpers can never blank /api/performance — each fails alone to an empty list / map; computed BEFORE the empty-view early return so an empty book still shows the (off) marks
    try:
        _cell_source_options_safe = _cell_source_options(_book_all)
    except Exception as e:
        logger.warning(f"[PERF] cell_source_options failed: {e}")
        _cell_source_options_safe = []
    try:
        _sleeve_filter_status_safe = _sleeve_filter_status(getattr(getattr(config, 'trading_config', None), 'thresholds', None), _book_all)
    except Exception as e:
        logger.warning(f"[PERF] sleeve_filter_status failed: {e}")
        _sleeve_filter_status_safe = {}

    if not orders:
        logger.info("[PERF] No closed orders found for is_paper=%s (regime=%s), returning empty performance",
                       trading_engine.is_paper_mode, regime)
        early_open_result = await db.execute(
            select(Order).where(
                and_(Order.status == "OPEN", Order.is_paper == trading_engine.is_paper_mode)
            )
        )
        early_used_margin = sum(o.investment for o in early_open_result.scalars().all())
        if trading_engine.is_paper_mode:
            # Same reverse-derive approach as the main calc (CLAUDE.md May 5).
            # No closed orders here → total_pnl is 0 → return_multiple is 1.0x by construction.
            _early_bnb = (trading_engine.paper_bnb_balance_usd or 0)
            early_return_multiple = 1.0  # No realized P&L exists in this branch
        else:
            early_return_multiple = 1.0
        return {
            "total_trades": 0,
            "total_longs": 0,
            "total_shorts": 0,
            "total_wins": 0,
            "total_losses": 0,
            "win_rate": 0,
            "win_rate_longs": 0,
            "win_rate_shorts": 0,
            "avg_win": 0,
            "avg_win_long": 0,
            "avg_win_short": 0,
            "avg_loss": 0,
            "avg_loss_long": 0,
            "avg_loss_short": 0,
            "best_win_long": 0,
            "best_win_short": 0,
            "worst_loss_long": 0,
            "worst_loss_short": 0,
            "total_pnl": 0,
            "total_pnl_percentage": 0,
            "total_pnl_notional_percentage": 0,
            "total_investment_notional": 0,
            "total_investment_value": 0,
            "total_investment_long_notional": 0,
            "total_investment_long_value": 0,
            "total_investment_short_notional": 0,
            "total_investment_short_value": 0,
            "total_fees": 0,
            "avg_duration": "00:00:00",
            "avg_duration_long": "00:00:00",
            "avg_duration_short": "00:00:00",
            "avg_leverage": 0,
            "return_multiple": early_return_multiple,
            "daily_compound_return": 0,
            "origin": _origin, "origin_touched": {"n": 0, "pnl": 0.0}, "origin_out_pnl": round(_origin_out_pnl, 2),   # (323) an empty view still says which view it is
            "app_trades": _app_trades,   # 🧾 (DECISION_LOG 329)
            "runtime_days": round(trading_engine.get_runtime_seconds() / 86400.0, 2),
            "by_confidence": {},
            "by_macro_trend": macro_trend_performance,
            "outcome_distribution": [],
            "gap_performance": [],
            "ema58_gap_performance": [],
            "ema813_gap_performance": [],
            "ema_fan_accel_performance": [],
            "rsi_performance": [],
            "range_position_performance": [],
            "adx_delta_performance": [],
            "neg_di_performance": [],
            "pos_di_performance": [],
            "adx_performance": [],
            "stretch_performance": [],
            "pair_slope_performance": [],
            "btc_slope_performance": [],
            "pair_ema20_ema50_gap_performance": [],
            "btc_ema20_ema50_gap_performance": [],
            "btc_adx_performance": [], "btc_adx_direction_performance": [], "btc_rsi_direction_performance": [], "btc_rsi_direction_30m_performance": [], "btc_volatility_performance": [], "btc_rsi_1h_direction_performance": [], "btc_vol_adx_crosstab": [], "btc_rsi_1h_5m_crosstab": [], "adx_dir_crosstab": [], "rsi_dir_crosstab": [], "btc_rsi_30m_5m_crosstab": [], "range_pos_btc_rsi_dir_crosstab": [], "range_pos_pair_rsi_dir_crosstab": [], "pair_slope_adx_crosstab": [], "btc_slope_adx_crosstab": [], "adx_delta_btc_adx_crosstab": [], "btc_gap_btc_adx_crosstab": [], "pair_gap_pair_adx_crosstab": [], "rsi_direction_performance": [],
            "btc_rsi_performance": [], "btc_rsi_adx_crosstab": [], "quality_score_performance": [],
            "regime_performance": [], "regime_transition_performance": [],
            "by_close_reason": {},
            "stop_loss_deep_dive": {"total_sl_trades": 0, "be_was_active": {"count": 0}, "positive_no_be": {"count": 0}, "never_positive": {"count": 0}, "avg_peak_all_sl": 0},
            "winning_trades_drawdown": [], "trough_recovery": [],
            "never_positive_deep_dive": [],
            "performance_over_time": [],
            "recovery_hold": {"n": 0, "better": 0, "worse": 0, "delta_pct": 0.0, "delta_usd": 0.0, "by_reason": [], "trades": []},
            "hold_time_expectancy": [],
            "entry_conditions_by_reason": [],
            "entry_conditions_by_outcome": [],
            "entry_conditions_by_strategy": [],
            "entry_conditions_by_strategy_outcome": [],
            "spike_fires": [],
            "spike_summary": [],
            "bullrun_rows": [],
            "bullrun_monitor": _bullrun_monitor_payload(),  # Sep-15: monitors are live state, shown even with no closed trades
            "bullrun_periods": [],
            "bearrun_rows": [],
            "bearrun_monitor": _bearrun_monitor_payload(),
            "bearrun_periods": [],
            "surge_rows": [],
            "surge_triggers": [],
            "surge_monitor": None,
            "frenzy_rows": [],
            "lite_c_rows": [],
            "depth_capacity_rows": [],
            "frenzy_flags": [],
            "post_exit_regret_deep_dive": [], "post_exit_untracked": [],
            "frenzy_monitor": None,
            "multiplier_cell_performance": {"longs": [], "shorts": [], "summary": {}},
            "pattern_cell_performance": {"rules": [], "summary": {}},
            "pattern_4cohort_coverage": {"cohorts": [], "total": {}},
            "pattern_c_combo_tracker": {"rows": [], "tracker": "C"},
            "pattern_w_combo_tracker": {"rows": [], "tracker": "W"},
            "pattern_cw_combo_tracker": {"rows": [], "tracker": "CW"},
            "period_performance": [],
            "equity_curve": [],
            "pnl_distribution": [],
            "pnl_distribution_stats": None,
            "mae_mfe": [],
            "sleeve_performance": [],
            "sleeve_curve_base": None,
            "strategy_performance": [],
            "hourly_performance": [],
            "daily_performance": [],
            "day_time_heatmap": [],
            "cell_source_options": _cell_source_options_safe,   # 🧹 (DL 346) the dropdowns stay painted on an empty view
            "sleeve_filter_status": _sleeve_filter_status_safe,
        }

    # Separate longs and shorts
    longs = [o for o in orders if o.direction == "LONG"]
    shorts = [o for o in orders if o.direction == "SHORT"]
    
    # Winning trades (use all_ prefix to avoid shadowing by inner loops)
    all_wins = [o for o in orders if (o.pnl or 0) > 0]
    all_losses = [o for o in orders if (o.pnl or 0) <= 0]
    
    long_wins = [o for o in longs if (o.pnl or 0) > 0]
    short_wins = [o for o in shorts if (o.pnl or 0) > 0]
    
    # Calculate metrics
    total_trades = len(orders)
    total_longs = len(longs)
    total_shorts = len(shorts)
    
    win_rate = (len(all_wins) / total_trades * 100) if total_trades > 0 else 0
    win_rate_longs = (len(long_wins) / total_longs * 100) if total_longs > 0 else 0
    win_rate_shorts = (len(short_wins) / total_shorts * 100) if total_shorts > 0 else 0
    
    # Average wins
    avg_win = sum(o.pnl for o in all_wins) / len(all_wins) if all_wins else 0
    avg_win_long = sum(o.pnl for o in long_wins) / len(long_wins) if long_wins else 0
    avg_win_short = sum(o.pnl for o in short_wins) / len(short_wins) if short_wins else 0
    avg_loss = sum(o.pnl for o in all_losses) / len(all_losses) if all_losses else 0
    long_losses = [o for o in longs if (o.pnl or 0) <= 0]
    short_losses = [o for o in shorts if (o.pnl or 0) <= 0]
    avg_loss_long = sum(o.pnl for o in long_losses) / len(long_losses) if long_losses else 0
    avg_loss_short = sum(o.pnl for o in short_losses) / len(short_losses) if short_losses else 0
    
    # Expectancy per trade: E = WR * AvgWin - (1 - WR) * |AvgLoss|
    wr = win_rate / 100
    expectancy = (wr * avg_win) - ((1 - wr) * abs(avg_loss)) if total_trades > 0 else 0

    # Expectancy in % (leverage-/invest-invariant — preferred for cross-batch comparison)
    avg_win_pct = sum(o.pnl_percentage or 0 for o in all_wins) / len(all_wins) if all_wins else 0
    avg_loss_pct = sum(o.pnl_percentage or 0 for o in all_losses) / len(all_losses) if all_losses else 0
    avg_win_long_pct = sum(o.pnl_percentage or 0 for o in long_wins) / len(long_wins) if long_wins else 0
    avg_win_short_pct = sum(o.pnl_percentage or 0 for o in short_wins) / len(short_wins) if short_wins else 0
    avg_loss_long_pct = sum(o.pnl_percentage or 0 for o in long_losses) / len(long_losses) if long_losses else 0
    avg_loss_short_pct = sum(o.pnl_percentage or 0 for o in short_losses) / len(short_losses) if short_losses else 0
    expectancy_pct = (wr * avg_win_pct) - ((1 - wr) * abs(avg_loss_pct)) if total_trades > 0 else 0

    # Best/worst - Best win should only count winning trades (pnl > 0)
    long_wins_pnls = [o.pnl for o in longs if (o.pnl or 0) > 0]
    short_wins_pnls = [o.pnl for o in shorts if (o.pnl or 0) > 0]
    long_loss_pnls = [o.pnl for o in longs if (o.pnl or 0) <= 0]
    short_loss_pnls = [o.pnl for o in shorts if (o.pnl or 0) <= 0]

    best_win_long = max(long_wins_pnls) if long_wins_pnls else 0
    best_win_short = max(short_wins_pnls) if short_wins_pnls else 0
    worst_loss_long = min(long_loss_pnls) if long_loss_pnls else 0
    worst_loss_short = min(short_loss_pnls) if short_loss_pnls else 0

    # Best/worst as % — pick the % corresponding to the best/worst $ trade.
    # Using the same trade's pnl_percentage (not max-of-percentages) because
    # operator's mental model is "this best $ trade returned Y %".
    def _pct_of(orders_pnl_list, target_pnl):
        for o in orders_pnl_list:
            if (o.pnl or 0) == target_pnl:
                return o.pnl_percentage or 0
        return 0

    best_win_long_pct = _pct_of([o for o in longs if (o.pnl or 0) > 0], best_win_long) if long_wins_pnls else 0
    best_win_short_pct = _pct_of([o for o in shorts if (o.pnl or 0) > 0], best_win_short) if short_wins_pnls else 0
    worst_loss_long_pct = _pct_of([o for o in longs if (o.pnl or 0) <= 0], worst_loss_long) if long_loss_pnls else 0
    worst_loss_short_pct = _pct_of([o for o in shorts if (o.pnl or 0) <= 0], worst_loss_short) if short_loss_pnls else 0
    
    # Totals
    total_pnl = sum(o.pnl or 0 for o in orders)
    total_investment_value = sum(o.investment for o in orders)
    total_investment_notional = sum(o.notional_value for o in orders)
    total_pnl_percentage = (total_pnl / total_investment_value * 100) if total_investment_value > 0 else 0
    
    total_investment_long_value = sum(o.investment for o in longs)
    total_investment_long_notional = sum(o.notional_value for o in longs)
    total_investment_short_value = sum(o.investment for o in shorts)
    total_investment_short_notional = sum(o.notional_value for o in shorts)
    
    total_fees = sum(o.total_fee or 0 for o in orders)
    avg_leverage = sum(o.leverage for o in orders) / total_trades if total_trades > 0 else 0
    
    # Return Multiple & Daily Compound Return
    open_result = await db.execute(
        select(Order).where(
            and_(Order.status == "OPEN", Order.is_paper == trading_engine.is_paper_mode)
        )
    )
    open_orders_for_balance = open_result.scalars().all()
    used_margin = sum(o.investment for o in open_orders_for_balance)
    runtime_days = trading_engine.get_runtime_seconds() / 86400.0

    if trading_engine.is_paper_mode:
        # Paper mode: reverse-derive initial_balance the same way live mode does.
        # current_balance = free USDT + locked margin + BNB equivalent.
        # initial_balance = current_balance - total_realized_pnl.
        # By construction: return_multiple = 1 + total_pnl/initial. Always
        # internally consistent with the displayed P&L. Doesn't drift when
        # config paper_balance is edited. Same approach as live (line below).
        # See CLAUDE.md May 5 — Return Multiple fix.
        _bnb_now = (trading_engine.paper_bnb_balance_usd or 0)
        current_balance = trading_engine.paper_balance + used_margin + _bnb_now
        initial_balance = current_balance - total_pnl - _origin_out_pnl   # (323) the left-out side's P&L is in the balance too
    else:
        balance = await binance_service.get_balance()
        bnb_price = await binance_service.get_bnb_price()
        bnb_usd = balance['bnb_total'] * bnb_price if bnb_price > 0 else 0
        current_balance = balance['usdt_total'] + bnb_usd
        initial_balance = current_balance - total_pnl - _origin_out_pnl   # (323)

    _flow_rows = []   # 📐 (869)
    # Aug-27 (operator-caught): the reverse-derived initial (current − pnl) assumes NO external
    # flows — a live withdrawal shrinks 'initial' and fabricates return (observed: $3k out →
    # 1.42× / +48.2%/day / $116M projection on +$256 of real P&L). Flow-aware: subtract net
    # external transfers over the SAME window the exponent uses. Fail-open to legacy on error.
    if not trading_engine.is_paper_mode and runtime_days > 0:
        try:
            # review I1: anchor the flows window to the ERA wall-clock start (earliest live
            # order) — runtime pauses would silently shrink the window. Hour-quantized so
            # the transfer-rows cache can hit (review I2). Swap legs excluded (review C1).
            _era_row = (await db.execute(
                select(func.min(Order.opened_at)).where(Order.is_paper == False)
            )).scalar()
            # Aug-27 (operator-caught): flows count only AFTER the era's first order — the
            # B5 funding transfer landed 18 min BEFORE the first trade and the padded window
            # swallowed it, deriving initial=$64 instead of $2,689. Pre-first-order transfers
            # ARE the initial capital by definition. Anchor is exact and era-stable (cacheable).
            _era_start = _era_row or (datetime.utcnow() - timedelta(days=runtime_days))
            _flow_start_ms = int(_era_start.replace(tzinfo=timezone.utc).timestamp() * 1000)
            _flow_rows = await _external_flow_rows(db, _flow_start_ms)
            _net_flows = sum(a2 for _, a2 in _flow_rows)
            initial_balance = current_balance - total_pnl - _origin_out_pnl - _net_flows
        except Exception as _fl_err:
            logger.warning(f"[PERF] net-transfer fetch failed ({str(_fl_err)[:60]}) — return multiple uses legacy (flow-blind) derivation")
    # multiple = 1 + pnl/initial — algebraically identical to current/initial when flows are
    # zero, and the only correct form when they are not (current embeds the flows themselves).
    return_multiple = (1.0 + total_pnl / initial_balance) if initial_balance > 0 else 0
    if runtime_days >= 0.5 and return_multiple > 0:
        daily_compound_return = (return_multiple ** (1 / runtime_days) - 1) * 100
    else:
        daily_compound_return = 0
    
    # Durations
    def calc_avg_duration(order_list):
        if not order_list:
            return "00:00:00"
        total_seconds = sum(
            (o.closed_at - o.opened_at).total_seconds() 
            for o in order_list if o.closed_at
        )
        avg_seconds = total_seconds / len(order_list)
        hours = int(avg_seconds // 3600)
        minutes = int((avg_seconds % 3600) // 60)
        seconds = int(avg_seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    
    # 🖐 Sep-29 (verification review): from here on `orders` IS the systematic book. Everything above (headline totals, fees,
    # balances) read the full list; every analytic below — indicator buckets, crosstabs, patterns, multiplier cells, entry
    # conditions, deep dives — is a read of the bot and must never see a MANUAL fill (they carry BTC/breadth stamps and the
    # STRONG_BUY label). The account-level tables at the end read `_all_orders` explicitly. Default-safe: a table added
    # later is systematic-only unless it opts in.
    _all_orders = orders
    orders = _ind_orders

    # Performance by confidence level
    confidence_performance = {}
    for conf in ['VERY_STRONG', 'STRONG_BUY', 'LOW', 'MEDIUM', 'HIGH', 'EXTREME']:
        conf_orders = [o for o in orders if o.confidence == conf]
        conf_longs = [o for o in conf_orders if o.direction == "LONG"]
        conf_shorts = [o for o in conf_orders if o.direction == "SHORT"]
        
        conf_long_pnl = sum(o.pnl or 0 for o in conf_longs)
        conf_short_pnl = sum(o.pnl or 0 for o in conf_shorts)
        conf_long_investment = sum(o.investment for o in conf_longs)
        conf_short_investment = sum(o.investment for o in conf_shorts)
        
        conf_long_wins = len([o for o in conf_longs if (o.pnl or 0) > 0])
        conf_short_wins = len([o for o in conf_shorts if (o.pnl or 0) > 0])
        
        # Total P&L, Win Rate, and Risk/Reward
        conf_total_pnl = conf_long_pnl + conf_short_pnl
        conf_total_wins = conf_long_wins + conf_short_wins
        conf_total_win_rate = round(conf_total_wins / len(conf_orders) * 100, 2) if conf_orders else 0
        
        conf_wins_list = [o for o in conf_orders if (o.pnl or 0) > 0]
        conf_losses_list = [o for o in conf_orders if (o.pnl or 0) <= 0]
        conf_avg_win = sum(o.pnl for o in conf_wins_list) / len(conf_wins_list) if conf_wins_list else 0
        conf_avg_loss = sum(o.pnl for o in conf_losses_list) / len(conf_losses_list) if conf_losses_list else 0
        conf_risk_reward = round(conf_avg_win / abs(conf_avg_loss), 2) if conf_avg_loss != 0 else 0
        
        # Average entry gap
        conf_gaps = [o.entry_gap for o in conf_orders if o.entry_gap is not None]
        conf_avg_gap = round(sum(conf_gaps) / len(conf_gaps), 4) if conf_gaps else None
        
        conf_avg_pnl_pct = round(sum(o.pnl_percentage or 0 for o in conf_orders) / len(conf_orders), 4) if conf_orders else 0
        confidence_performance[conf] = {
            "total_trades": len(conf_orders),
            "long_trades": len(conf_longs),
            "short_trades": len(conf_shorts),
            "total_pnl": round(conf_total_pnl, 2),
            "total_win_rate": conf_total_win_rate,
            "avg_pnl_pct": conf_avg_pnl_pct,
            "risk_reward": conf_risk_reward,
            "long_pnl": round(conf_long_pnl, 2),
            "short_pnl": round(conf_short_pnl, 2),
            "long_pnl_pct": round(conf_long_pnl / conf_long_investment * 100, 2) if conf_long_investment > 0 else 0,
            "short_pnl_pct": round(conf_short_pnl / conf_short_investment * 100, 2) if conf_short_investment > 0 else 0,
            "long_win_rate": round(conf_long_wins / len(conf_longs) * 100, 2) if conf_longs else 0,
            "short_win_rate": round(conf_short_wins / len(conf_shorts) * 100, 2) if conf_shorts else 0,
            "avg_entry_gap": conf_avg_gap
        }
    
    # Outcome Distribution - trades grouped by P&L percentage ranges (services/outcome_distribution.py — ranges set 2026-12-15)
    from services.outcome_distribution import build as _outcome_build
    outcome_distribution = _outcome_build((o.pnl_percentage, o.pnl) for o in orders)

    # Performance by Entry Gap / RSI / ADX (split by direction)
    gap_performance = []
    ema58_gap_performance = []
    ema813_gap_performance = []
    ema_fan_accel_performance = []
    rsi_performance = []
    range_position_performance = []
    adx_delta_performance = []
    neg_di_performance = []  # Jul 10: pair −DI buckets (DMI; NEGDI15 cell surface)
    pos_di_performance = []  # Jul 10: pair +DI buckets (DMI mirror)
    adx_performance = []
    adx_direction_performance = []
    rsi_direction_performance = []  # May 15: pair RSI direction at entry
    stretch_performance = []
    pair_slope_performance = []
    btc_slope_performance = []
    pair_ema20_ema50_gap_performance = []
    btc_ema20_ema50_gap_performance = []
    btc_adx_performance = []
    btc_adx_direction_performance = []
    btc_rsi_direction_performance = []  # May 15: BTC RSI direction at entry
    btc_rsi_direction_30m_performance = []  # May 15: BTC RSI direction over 30min (sustained-momentum)
    btc_volatility_performance = []  # May 15 PM: BTC Volatility Regime (ATR%)
    btc_rsi_1h_direction_performance = []  # May 15 PM: BTC 1h RSI Direction (1h timeframe momentum)
    btc_vol_adx_crosstab = []  # May 15 PM: BTC Volatility × BTC ADX cross-tab (catches "violent chop" cell)
    btc_rsi_1h_5m_crosstab = []  # May 15 PM: BTC 1h RSI Dir × BTC 5m RSI Dir cross-tab (multi-TF alignment)
    adx_dir_crosstab = []
    rsi_dir_crosstab = []  # May 15: Pair RSI Dir × BTC RSI Dir cross-tab
    btc_rsi_30m_5m_crosstab = []  # May 15: BTC RSI 30m × BTC RSI 5m cross-tab
    range_pos_btc_rsi_dir_crosstab = []  # May 15: Range Position × BTC RSI Direction (5m)
    range_pos_pair_rsi_dir_crosstab = []  # May 15: Range Position × Pair RSI Direction (vs prev2)
    btc_slope_adx_crosstab = []
    pair_slope_adx_crosstab = []
    btc_rsi_performance = []
    btc_rsi_adx_crosstab = []
    quality_score_performance = []
    regime_performance = []
    regime_transition_performance = []
    try:
        gap_ranges = [
            ("0.00 - 0.05%", 0.00, 0.05),
            ("0.05 - 0.08%", 0.05, 0.08),
            ("0.08 - 0.10%", 0.08, 0.10),
            ("0.10 - 0.12%", 0.10, 0.12),
            ("0.12 - 0.15%", 0.12, 0.15),
            ("0.15 - 0.20%", 0.15, 0.20),
            ("0.20 - 0.25%", 0.20, 0.25),
            ("0.25 - 0.30%", 0.25, 0.30),
            ("0.30 - 0.35%", 0.30, 0.35),
            ("0.35 - 0.40%", 0.35, 0.40),
            ("0.40 - 0.50%", 0.40, 0.50),
            ("0.50 - 0.60%", 0.50, 0.60),
            ("0.60 - 0.70%", 0.60, 0.70),
            ("0.70 - 0.80%", 0.70, 0.80),
            ("0.80 - 1.00%", 0.80, 1.00),
            ("1.00 - 1.25%", 1.00, 1.25),
            ("1.25 - 1.50%", 1.25, 1.50),
            ("> 1.50%", 1.50, 999),
        ]
        gap_orders = [o for o in _ind_orders if o.entry_gap is not None]
        for range_name, gap_min, gap_max in gap_ranges:
            range_orders = [o for o in gap_orders if gap_min <= o.entry_gap < gap_max]
            if not range_orders:
                continue
            for direction in ["LONG", "SHORT"]:
                dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                count = len(dir_orders)
                if count == 0:
                    continue
                dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                conf_breakdown = {}
                for o in dir_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                gap_performance.append({
                    "range": range_name,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(dir_wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "by_confidence": conf_breakdown
                })

        # Performance by Entry Gap EMA5-EMA8 (momentum gap)
        # May 2: split low-end buckets (0.02-0.06) into 0.01-wide sub-buckets
        # to match the granularity already done on the slope tables. Most data
        # clusters in the 0.02-0.06 range so finer resolution there is high-EV.
        ema58_ranges = [
            ("0.00 - 0.02%", 0.00, 0.02),
            ("0.02 - 0.03%", 0.02, 0.03),
            ("0.03 - 0.04%", 0.03, 0.04),
            ("0.04 - 0.05%", 0.04, 0.05),
            ("0.05 - 0.06%", 0.05, 0.06),
            ("0.06 - 0.08%", 0.06, 0.08),
            ("0.08 - 0.10%", 0.08, 0.10),
            ("0.10 - 0.12%", 0.10, 0.12),
            ("0.12 - 0.14%", 0.12, 0.14),
            ("0.14 - 0.16%", 0.14, 0.16),
            ("0.16 - 0.18%", 0.16, 0.18),
            ("0.18 - 0.20%", 0.18, 0.20),
            ("> 0.20%", 0.20, 999),
        ]
        ema58_gap_orders = [o for o in _ind_orders if o.entry_ema_gap_5_8 is not None]
        for range_name, gap_min, gap_max in ema58_ranges:
            range_orders = [o for o in ema58_gap_orders if gap_min <= o.entry_ema_gap_5_8 < gap_max]
            if not range_orders:
                continue
            for direction in ["LONG", "SHORT"]:
                dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                count = len(dir_orders)
                if count == 0:
                    continue
                dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                conf_breakdown = {}
                for o in dir_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                never_positive = sum(1 for o in dir_orders if (o.peak_pnl or 0) <= 0)
                ema58_gap_performance.append({
                    "range": range_name,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(dir_wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "by_confidence": conf_breakdown,
                    "never_positive": never_positive,
                    "never_positive_pct": round(never_positive / count * 100, 1) if count else 0,
                })

        # Performance by Entry Gap EMA8-EMA13 (May 27 — momentum stretch vs trend ref).
        # Complement to EMA5-EMA8 — measures distance from EMA8 to bot's key trend reference
        # (EMA13 is what EMA13_CROSS_EXIT fires against). Larger 8-13 gap = smoothed momentum
        # farther past trend ref. Same bucket structure as EMA5-EMA8 for direct visual
        # comparison. Pre-deploy trades have NULL on entry_ema_gap_8_13 — excluded silently.
        ema813_ranges = [
            ("0.00 - 0.02%", 0.00, 0.02),
            ("0.02 - 0.03%", 0.02, 0.03),
            ("0.03 - 0.04%", 0.03, 0.04),
            ("0.04 - 0.05%", 0.04, 0.05),
            ("0.05 - 0.06%", 0.05, 0.06),
            ("0.06 - 0.08%", 0.06, 0.08),
            ("0.08 - 0.10%", 0.08, 0.10),
            ("0.10 - 0.12%", 0.10, 0.12),
            ("0.12 - 0.14%", 0.12, 0.14),
            ("0.14 - 0.16%", 0.14, 0.16),
            ("0.16 - 0.18%", 0.16, 0.18),
            ("0.18 - 0.20%", 0.18, 0.20),
            ("> 0.20%", 0.20, 999),
        ]
        ema813_gap_orders = [o for o in _ind_orders if getattr(o, 'entry_ema_gap_8_13', None) is not None]
        for range_name, gap_min, gap_max in ema813_ranges:
            range_orders = [o for o in ema813_gap_orders if gap_min <= o.entry_ema_gap_8_13 < gap_max]
            if not range_orders:
                continue
            for direction in ["LONG", "SHORT"]:
                dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                count = len(dir_orders)
                if count == 0:
                    continue
                dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                conf_breakdown = {}
                for o in dir_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                never_positive = sum(1 for o in dir_orders if (o.peak_pnl or 0) <= 0)
                ema813_gap_performance.append({
                    "range": range_name,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(dir_wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "by_confidence": conf_breakdown,
                    "never_positive": never_positive,
                    "never_positive_pct": round(never_positive / count * 100, 1) if count else 0,
                })

        # EMA Fan Acceleration (May 28) — observation-only, no schema change.
        # fan_ratio = (EMA5-EMA8 gap) / (EMA8-EMA13 gap). Spatial proxy for whether the
        # EMA fan is accelerating at entry: >1 = fast EMAs pulling away from trend ref
        # (momentum accelerating); <1 = front of fan compressing (momentum decelerating /
        # trend maturing). Uses existing entry_ema_gap_5_8 + entry_ema_gap_8_13 — both are
        # post-May-27 only (entry_ema_gap_8_13 capture date), so this inherits that window.
        # Requires gap_8_13 > 0 to avoid divide-by-zero (near-zero 8-13 gaps skipped).
        # Buckets re-bucketed May 29 to ALIGN with the shipped fan_ratio dead-zone filter
        # (SHORT block [1.02,1.65) active, LONG block [0.85,1.70) observation-only). The
        # MID-fan band is a clean loser dead-zone in BOTH directions (mature/late trend = no
        # edge); the tails win (pullback entry <0.85 / fresh burst >1.65). Boundaries are kept
        # ROUND (not snapped to the exact 1.02/1.65/0.85/1.70 edges) so the table stays an
        # at-a-glance DRIFT DETECTOR — if losers migrate into <0.85 or >1.65, the band needs to
        # move. Precise band validation is done from the raw CSV each checkpoint, not this table.
        #   <0.85       = LONG keep-low winner tail (pullback)
        #   0.85-1.00   = LONG dead-zone start (SHORT keep-below)
        #   1.00-1.35   = shared dead-zone lower half (loser)
        #   1.35-1.65   = shared dead-zone upper half (loser; DOT/PEPE capitulation sat ~1.46)
        #   1.65-2.00   = keep-high winner tail start
        #   >2.00       = strong acceleration (winner)
        # May 29: split the >2.00 tail into 2-3 / 3-5 / >5 — the LONG keep-high tail
        # (fan>1.70, kept by the filter) is losing in the extreme (avg ratio 5.2, 25% WR)
        # while 1.65-2.00 wins. Splitting locates where the upper edge should be tightened.
        ema_fan_ranges = [
            ("<0.85", -999, 0.85),
            ("0.85-1.00", 0.85, 1.00),
            ("1.00-1.35", 1.00, 1.35),
            ("1.35-1.65", 1.35, 1.65),
            ("1.65-2.00", 1.65, 2.00),
            ("2.00-3.00", 2.00, 3.00),
            ("3.00-5.00", 3.00, 5.00),
            (">5.00", 5.00, 999),
        ]
        ema_fan_orders = [
            o for o in _ind_orders
            if getattr(o, 'entry_ema_gap_5_8', None) is not None
            and getattr(o, 'entry_ema_gap_8_13', None) is not None
            and (o.entry_ema_gap_8_13 or 0) > 0
        ]
        for range_name, r_min, r_max in ema_fan_ranges:
            range_orders = [
                o for o in ema_fan_orders
                if r_min <= (o.entry_ema_gap_5_8 / o.entry_ema_gap_8_13) < r_max
            ]
            if not range_orders:
                continue
            for direction in ["LONG", "SHORT"]:
                dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                count = len(dir_orders)
                if count == 0:
                    continue
                dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                ratio_sum = sum((o.entry_ema_gap_5_8 / o.entry_ema_gap_8_13) for o in dir_orders)
                never_positive = sum(1 for o in dir_orders if (o.peak_pnl or 0) <= 0)
                conf_breakdown = {}
                for o in dir_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                ema_fan_accel_performance.append({
                    "range": range_name,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(dir_wins / count * 100, 1),
                    "avg_ratio": round(ratio_sum / count, 2),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "by_confidence": conf_breakdown,
                    "never_positive": never_positive,
                    "never_positive_pct": round(never_positive / count * 100, 1) if count else 0,
                })

        rsi_ranges = [
            ("20 - 30", 20, 30),
            ("30 - 35", 30, 35),
            ("35 - 40", 35, 40),
            ("40 - 45", 40, 45),
            ("45 - 50", 45, 50),
            ("50 - 55", 50, 55),
            ("55 - 60", 55, 60),
            ("60 - 65", 60, 65),
            ("65 - 70", 65, 70),
            ("70 - 80", 70, 80),
        ]
        rsi_orders = [o for o in _ind_orders if o.entry_rsi is not None]
        for range_name, rsi_min, rsi_max in rsi_ranges:
            range_orders = [o for o in rsi_orders if rsi_min <= o.entry_rsi < rsi_max]
            if not range_orders:
                continue
            for direction in ["LONG", "SHORT"]:
                dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                count = len(dir_orders)
                if count == 0:
                    continue
                dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                conf_breakdown = {}
                for o in dir_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                rsi_performance.append({
                    "range": range_name,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(dir_wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "by_confidence": conf_breakdown
                })

        adx_ranges = [
            ("15-18", 15, 18), ("18-22", 18, 22), ("22-25", 22, 25),
            ("25-28", 25, 28), ("28-30", 28, 30), ("30-33", 30, 33), ("33-35", 33, 35), ("35+", 35, 999),
        ]
        adx_orders = [o for o in _ind_orders if o.entry_adx is not None]
        for range_name, adx_min, adx_max in adx_ranges:
            range_orders = [o for o in adx_orders if adx_min <= o.entry_adx < adx_max]
            if not range_orders:
                continue
            for direction in ["LONG", "SHORT"]:
                dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                count = len(dir_orders)
                if count == 0:
                    continue
                dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                conf_breakdown = {}
                for o in dir_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                adx_performance.append({
                    "range": range_name,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(dir_wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "by_confidence": conf_breakdown
                })
        # Performance by ADX Direction (Rising vs Falling at entry)
        adx_dir_orders = [o for o in _ind_orders if o.entry_adx is not None and o.entry_adx_prev is not None]
        for adx_dir_label in ["Rising", "Falling"]:
            if adx_dir_label == "Rising":
                dir_pool = [o for o in adx_dir_orders if o.entry_adx > o.entry_adx_prev]
            else:
                dir_pool = [o for o in adx_dir_orders if o.entry_adx <= o.entry_adx_prev]
            if not dir_pool:
                continue
            for direction in ["LONG", "SHORT"]:
                d_orders = [o for o in dir_pool if (o.direction or "LONG") == direction]
                count = len(d_orders)
                if count == 0:
                    continue
                d_wins = len([o for o in d_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in d_orders)
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in d_orders)
                avg_dur_secs = sum((o.closed_at - o.opened_at).total_seconds() for o in d_orders if o.closed_at) / count if count > 0 else 0
                dur_h, dur_m, dur_s = int(avg_dur_secs // 3600), int((avg_dur_secs % 3600) // 60), int(avg_dur_secs % 60)
                conf_breakdown = {}
                for o in d_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                adx_direction_performance.append({
                    "adx_direction": adx_dir_label,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(d_wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "avg_duration": f"{dur_h:02d}:{dur_m:02d}:{dur_s:02d}",
                    "by_confidence": conf_breakdown
                })
        # Performance by RSI Direction (Rising vs Falling at entry) — May 15
        rsi_dir_orders = [o for o in _ind_orders if o.entry_rsi is not None and getattr(o, 'entry_rsi_prev', None) is not None]
        for rsi_dir_label in ["Rising", "Falling"]:
            if rsi_dir_label == "Rising":
                r_dir_pool = [o for o in rsi_dir_orders if o.entry_rsi > o.entry_rsi_prev]
            else:
                r_dir_pool = [o for o in rsi_dir_orders if o.entry_rsi <= o.entry_rsi_prev]
            if not r_dir_pool:
                continue
            for direction in ["LONG", "SHORT"]:
                rd_orders = [o for o in r_dir_pool if (o.direction or "LONG") == direction]
                rd_count = len(rd_orders)
                if rd_count == 0:
                    continue
                rd_wins = len([o for o in rd_orders if (o.pnl or 0) > 0])
                rd_pnl_sum = sum(o.pnl or 0 for o in rd_orders)
                rd_pnl_pct_sum = sum(o.pnl_percentage or 0 for o in rd_orders)
                rd_avg_dur = sum((o.closed_at - o.opened_at).total_seconds() for o in rd_orders if o.closed_at) / rd_count if rd_count > 0 else 0
                rd_h, rd_m, rd_s = int(rd_avg_dur // 3600), int((rd_avg_dur % 3600) // 60), int(rd_avg_dur % 60)
                rd_conf = {}
                for o in rd_orders:
                    c = o.confidence or "UNKNOWN"
                    rd_conf[c] = rd_conf.get(c, 0) + 1
                rsi_direction_performance.append({
                    "rsi_direction": rsi_dir_label,
                    "direction": direction,
                    "count": rd_count,
                    "win_rate": round(rd_wins / rd_count * 100, 1),
                    "avg_pnl_usd": round(rd_pnl_sum / rd_count, 2),
                    "avg_pnl_pct": round(rd_pnl_pct_sum / rd_count, 4),
                    "total_pnl_usd": round(rd_pnl_sum, 2),
                    "avg_duration": f"{rd_h:02d}:{rd_m:02d}:{rd_s:02d}",
                    "by_confidence": rd_conf
                })

        # Performance by Entry EMA5 Stretch
        stretch_ranges = [
            ("0.00 - 0.04%", 0.00, 0.04),
            ("0.04 - 0.08%", 0.04, 0.08),
            ("0.08 - 0.12%", 0.08, 0.12),
            ("0.12 - 0.16%", 0.12, 0.16),
            ("0.16 - 0.20%", 0.16, 0.20),
            ("0.20 - 0.25%", 0.20, 0.25),
            ("0.25 - 0.30%", 0.25, 0.30),
            ("> 0.30%", 0.30, 999),
        ]
        stretch_orders = [o for o in _ind_orders if o.entry_ema5_stretch is not None]
        for range_name, s_min, s_max in stretch_ranges:
            range_orders = [o for o in stretch_orders if s_min <= o.entry_ema5_stretch < s_max]
            if not range_orders:
                continue
            for direction in ["LONG", "SHORT"]:
                dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                count = len(dir_orders)
                if count == 0:
                    continue
                dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                conf_breakdown = {}
                for o in dir_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                stretch_performance.append({
                    "range": range_name,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(dir_wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "by_confidence": conf_breakdown
                })

        # Performance by Entry Range Position (price position in 20-candle high-low range)
        range_pos_ranges = [
            ("0-2%", 0, 2), ("2-5%", 2, 5), ("5-10%", 5, 10),
            ("10-15%", 10, 15), ("15-25%", 15, 25),
            ("25-50%", 25, 50), ("50-75%", 50, 75),
            ("75-85%", 75, 85), ("85-90%", 85, 90),
            ("90-95%", 90, 95), ("95-98%", 95, 98), ("98-100%", 98, 100.1),
        ]
        range_pos_orders = [o for o in _ind_orders if o.entry_range_position is not None]
        for range_name, rp_min, rp_max in range_pos_ranges:
            range_orders = [o for o in range_pos_orders if rp_min <= o.entry_range_position < rp_max]
            if not range_orders:
                continue
            for direction in ["LONG", "SHORT"]:
                dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                count = len(dir_orders)
                if count == 0:
                    continue
                dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                conf_breakdown = {}
                for o in dir_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                # May 15: avg duration column — tests "low-range losers ride longer" hypothesis
                avg_dur_secs = sum((o.closed_at - o.opened_at).total_seconds() for o in dir_orders if o.closed_at) / count if count > 0 else 0
                dh, dm, ds = int(avg_dur_secs // 3600), int((avg_dur_secs % 3600) // 60), int(avg_dur_secs % 60)
                range_position_performance.append({
                    "range": range_name,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(dir_wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "avg_duration": f"{dh:02d}:{dm:02d}:{ds:02d}",
                    "by_confidence": conf_breakdown
                })

        # Range Position × BTC RSI Direction Cross-Tab (May 15)
        # Tests: does macro RSI direction discriminate within Range Position buckets?
        # Specifically: low-range SHORTs (chasing) — do they fail more when BTC RSI Rising?
        rp_btcrsi_orders = [o for o in _ind_orders if o.entry_range_position is not None
                            and o.entry_btc_rsi is not None and o.entry_btc_rsi_prev is not None]
        for rp_name, rp_min, rp_max in range_pos_ranges:
            for btc_rsi_dir in ["Rising", "Falling"]:
                if btc_rsi_dir == "Rising":
                    pool = [o for o in rp_btcrsi_orders
                            if rp_min <= o.entry_range_position < rp_max
                            and o.entry_btc_rsi > o.entry_btc_rsi_prev]
                else:
                    pool = [o for o in rp_btcrsi_orders
                            if rp_min <= o.entry_range_position < rp_max
                            and o.entry_btc_rsi <= o.entry_btc_rsi_prev]
                if not pool:
                    continue
                for direction in ["LONG", "SHORT"]:
                    cell = [o for o in pool if (o.direction or "LONG") == direction]
                    c_count = len(cell)
                    if c_count == 0:
                        continue
                    c_wins = len([o for o in cell if (o.pnl or 0) > 0])
                    c_pnl = sum(o.pnl or 0 for o in cell)
                    c_pnl_pct_sum = sum(o.pnl_percentage or 0 for o in cell)
                    c_conf = {}
                    for o in cell:
                        c = o.confidence or "UNKNOWN"
                        c_conf[c] = c_conf.get(c, 0) + 1
                    range_pos_btc_rsi_dir_crosstab.append({
                        "range_position": rp_name,
                        "btc_rsi_dir": btc_rsi_dir,
                        "direction": direction,
                        "trades": c_count,
                        "win_rate": round(c_wins / c_count * 100, 1),
                        "avg_pnl": round(c_pnl / c_count, 2),
                        "avg_pnl_pct": round(c_pnl_pct_sum / c_count, 4),
                        "total_pnl": round(c_pnl, 2),
                        "by_confidence": c_conf,
                    })

        # Range Position × Pair RSI Direction Cross-Tab (May 15)
        # Tests: does pair-level RSI direction discriminate within Range Position buckets?
        # Pair RSI direction uses rsi_prev2 (~10min, matches RSI Momentum Filter logic).
        # Post-deploy trades only — entry_rsi_prev is NULL for historical orders.
        rp_pairrsi_orders = [o for o in _ind_orders if o.entry_range_position is not None
                             and o.entry_rsi is not None and getattr(o, 'entry_rsi_prev', None) is not None]
        for rp_name, rp_min, rp_max in range_pos_ranges:
            for pair_rsi_dir in ["Rising", "Falling"]:
                if pair_rsi_dir == "Rising":
                    pool = [o for o in rp_pairrsi_orders
                            if rp_min <= o.entry_range_position < rp_max
                            and o.entry_rsi > o.entry_rsi_prev]
                else:
                    pool = [o for o in rp_pairrsi_orders
                            if rp_min <= o.entry_range_position < rp_max
                            and o.entry_rsi <= o.entry_rsi_prev]
                if not pool:
                    continue
                for direction in ["LONG", "SHORT"]:
                    cell = [o for o in pool if (o.direction or "LONG") == direction]
                    c_count = len(cell)
                    if c_count == 0:
                        continue
                    c_wins = len([o for o in cell if (o.pnl or 0) > 0])
                    c_pnl = sum(o.pnl or 0 for o in cell)
                    c_pnl_pct_sum = sum(o.pnl_percentage or 0 for o in cell)
                    c_conf = {}
                    for o in cell:
                        c = o.confidence or "UNKNOWN"
                        c_conf[c] = c_conf.get(c, 0) + 1
                    range_pos_pair_rsi_dir_crosstab.append({
                        "range_position": rp_name,
                        "pair_rsi_dir": pair_rsi_dir,
                        "direction": direction,
                        "trades": c_count,
                        "win_rate": round(c_wins / c_count * 100, 1),
                        "avg_pnl": round(c_pnl / c_count, 2),
                        "avg_pnl_pct": round(c_pnl_pct_sum / c_count, 4),
                        "total_pnl": round(c_pnl, 2),
                        "by_confidence": c_conf,
                    })

        # Performance by ADX Delta (adx - adx_prev at entry)
        adx_delta_ranges = [
            ("< -2.0", -999, -2.0), ("-2.0 to -1.0", -2.0, -1.0), ("-1.0 to -0.5", -1.0, -0.5),
            ("-0.5 to -0.3", -0.5, -0.3), ("-0.3 to -0.1", -0.3, -0.1), ("-0.1 to 0.0", -0.1, 0.0),
            ("0.0 to 0.05", 0.0, 0.05), ("0.05 to 0.1", 0.05, 0.1), ("0.1 to 0.3", 0.1, 0.3),
            ("0.3 to 0.5", 0.3, 0.5), ("0.5 to 1.0", 0.5, 1.0), ("1.0 to 2.0", 1.0, 2.0), ("> 2.0", 2.0, 999),
        ]
        adx_delta_orders = [o for o in _ind_orders if o.entry_adx_delta is not None]
        for range_name, d_min, d_max in adx_delta_ranges:
            range_orders = [o for o in adx_delta_orders if d_min <= o.entry_adx_delta < d_max]
            if not range_orders:
                continue
            for direction in ["LONG", "SHORT"]:
                dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                count = len(dir_orders)
                if count == 0:
                    continue
                dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                conf_breakdown = {}
                for o in dir_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                adx_delta_performance.append({
                    "range": range_name,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(dir_wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "by_confidence": conf_breakdown
                })

        # Performance by Pair −DI / +DI (Jul 10 — DMI directional components; stored on every
        # order since the DMI work, never surfaced. The NEGDI15 flip cell consumes −DI≥15).
        # −DI = downward directional movement strength (sellers active); +DI = upward (buyers).
        di_ranges = [
            ("< 10", -999, 10), ("10 - 12", 10, 12), ("12 - 15", 12, 15),
            ("15 - 18", 15, 18), ("18 - 22", 18, 22), ("22 - 28", 22, 28), ("> 28", 28, 999),
        ]
        for _di_attr, _di_list in (("entry_neg_di", neg_di_performance), ("entry_pos_di", pos_di_performance)):
            _di_orders = [o for o in orders if getattr(o, _di_attr, None) is not None]
            for range_name, d_min, d_max in di_ranges:
                range_orders = [o for o in _di_orders if d_min <= getattr(o, _di_attr) < d_max]
                if not range_orders:
                    continue
                for direction in ["LONG", "SHORT"]:
                    dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                    count = len(dir_orders)
                    if count == 0:
                        continue
                    dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                    pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                    pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                    conf_breakdown = {}
                    for o in dir_orders:
                        conf = o.confidence or "UNKNOWN"
                        conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                    _di_list.append({
                        "range": range_name,
                        "direction": direction,
                        "count": count,
                        "win_rate": round(dir_wins / count * 100, 1),
                        "avg_pnl_usd": round(pnl_sum / count, 2),
                        "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                        "total_pnl_usd": round(pnl_sum, 2),
                        "by_confidence": conf_breakdown
                    })

        # Performance by Pair EMA20 Slope — SIGNED buckets (May 12).
        # Previously absolute-value bucketing collapsed downtrend and uptrend slopes
        # into the same row. Splitting by sign exposes direction-specific patterns
        # (e.g., a deep negative pair slope behaves differently for LONG vs SHORT
        # entries than a deep positive slope of the same magnitude).
        slope_ranges = [
            ("< -0.60%", -999, -0.60),
            ("-0.60 to -0.40%", -0.60, -0.40),
            ("-0.40 to -0.30%", -0.40, -0.30),
            ("-0.30 to -0.25%", -0.30, -0.25),
            ("-0.25 to -0.20%", -0.25, -0.20),
            ("-0.20 to -0.18%", -0.20, -0.18),
            ("-0.18 to -0.16%", -0.18, -0.16),
            ("-0.16 to -0.14%", -0.16, -0.14),
            ("-0.14 to -0.12%", -0.14, -0.12),
            ("-0.12 to -0.10%", -0.12, -0.10),
            ("-0.10 to -0.08%", -0.10, -0.08),
            ("-0.08 to -0.06%", -0.08, -0.06),
            ("-0.06 to -0.04%", -0.06, -0.04),
            ("-0.04 to -0.03%", -0.04, -0.03),
            ("-0.03 to -0.02%", -0.03, -0.02),
            ("-0.02 to -0.01%", -0.02, -0.01),
            ("-0.01 to 0%", -0.01, 0.0),
            ("0 to +0.01%", 0.0, 0.01),
            ("+0.01 to +0.02%", 0.01, 0.02),
            ("+0.02 to +0.03%", 0.02, 0.03),
            ("+0.03 to +0.04%", 0.03, 0.04),
            ("+0.04 to +0.06%", 0.04, 0.06),
            ("+0.06 to +0.08%", 0.06, 0.08),
            ("+0.08 to +0.10%", 0.08, 0.10),
            ("+0.10 to +0.12%", 0.10, 0.12),
            ("+0.12 to +0.14%", 0.12, 0.14),
            ("+0.14 to +0.16%", 0.14, 0.16),
            ("+0.16 to +0.18%", 0.16, 0.18),
            ("+0.18 to +0.20%", 0.18, 0.20),
            ("+0.20 to +0.25%", 0.20, 0.25),
            ("+0.25 to +0.30%", 0.25, 0.30),
            ("+0.30 to +0.40%", 0.30, 0.40),
            ("+0.40 to +0.60%", 0.40, 0.60),
            ("> +0.60%", 0.60, 999),
        ]
        pair_slope_orders = [o for o in _ind_orders if o.entry_ema20_slope is not None]
        for range_name, s_min, s_max in slope_ranges:
            range_orders = [o for o in pair_slope_orders if s_min <= o.entry_ema20_slope < s_max]
            if not range_orders:
                continue
            for direction in ["LONG", "SHORT"]:
                dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                count = len(dir_orders)
                if count == 0:
                    continue
                dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                conf_breakdown = {}
                for o in dir_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                avg_rsi = round(sum(o.entry_rsi or 0 for o in dir_orders) / count, 1) if any(o.entry_rsi for o in dir_orders) else None
                avg_adx = round(sum(o.entry_adx or 0 for o in dir_orders) / count, 1) if any(o.entry_adx for o in dir_orders) else None
                avg_gap = round(sum(o.entry_gap or 0 for o in dir_orders) / count, 4) if any(o.entry_gap for o in dir_orders) else None
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                never_positive = sum(1 for o in dir_orders if (o.peak_pnl or 0) <= 0)
                pair_slope_performance.append({
                    "range": range_name,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(dir_wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "by_confidence": conf_breakdown,
                    "avg_rsi": avg_rsi,
                    "avg_adx": avg_adx,
                    "avg_gap": avg_gap,
                    "never_positive": never_positive,
                    "never_positive_pct": round(never_positive / count * 100, 1) if count else 0,
                })

        # Performance by BTC EMA20 Slope (absolute value, 0.02% buckets)
        btc_slope_orders = [o for o in _ind_orders if o.entry_btc_ema20_slope is not None]
        for range_name, s_min, s_max in slope_ranges:
            range_orders = [o for o in btc_slope_orders if s_min <= o.entry_btc_ema20_slope < s_max]
            if not range_orders:
                continue
            for direction in ["LONG", "SHORT"]:
                dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                count = len(dir_orders)
                if count == 0:
                    continue
                dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                conf_breakdown = {}
                for o in dir_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                avg_rsi = round(sum(o.entry_rsi or 0 for o in dir_orders) / count, 1) if any(o.entry_rsi for o in dir_orders) else None
                avg_adx = round(sum(o.entry_adx or 0 for o in dir_orders) / count, 1) if any(o.entry_adx for o in dir_orders) else None
                avg_gap = round(sum(o.entry_gap or 0 for o in dir_orders) / count, 4) if any(o.entry_gap for o in dir_orders) else None
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                never_positive = sum(1 for o in dir_orders if (o.peak_pnl or 0) <= 0)
                btc_slope_performance.append({
                    "range": range_name,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(dir_wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "by_confidence": conf_breakdown,
                    "avg_rsi": avg_rsi,
                    "avg_adx": avg_adx,
                    "avg_gap": avg_gap,
                    "never_positive": never_positive,
                    "never_positive_pct": round(never_positive / count * 100, 1) if count else 0,
                })

        # Performance by Pair EMA13-EMA50 Gap at entry (May 5, observation-only).
        # May 12: refined to 24 signed buckets — fine 0.05% granularity in the
        # ±0.50% activity zone, coarser tails. Empty rows auto-drop. Same scheme
        # used by BTC version + NP Deep Dive gap dimension for apples-to-apples
        # cross-table comparison.
        pair_ema_gap_ranges = [
            ("< -1.00%", -999, -1.00),
            ("-1.00 to -0.80%", -1.00, -0.80),
            ("-0.80 to -0.60%", -0.80, -0.60),
            ("-0.60 to -0.50%", -0.60, -0.50),
            ("-0.50 to -0.40%", -0.50, -0.40),
            ("-0.40 to -0.30%", -0.40, -0.30),
            ("-0.30 to -0.25%", -0.30, -0.25),
            ("-0.25 to -0.20%", -0.25, -0.20),
            ("-0.20 to -0.15%", -0.20, -0.15),
            ("-0.15 to -0.10%", -0.15, -0.10),
            ("-0.10 to -0.05%", -0.10, -0.05),
            ("-0.05 to 0%", -0.05, 0.0),
            ("0 to +0.05%", 0.0, 0.05),
            ("+0.05 to +0.10%", 0.05, 0.10),
            ("+0.10 to +0.15%", 0.10, 0.15),
            ("+0.15 to +0.20%", 0.15, 0.20),
            ("+0.20 to +0.25%", 0.20, 0.25),
            ("+0.25 to +0.30%", 0.25, 0.30),
            ("+0.30 to +0.40%", 0.30, 0.40),
            ("+0.40 to +0.50%", 0.40, 0.50),
            ("+0.50 to +0.60%", 0.50, 0.60),
            ("+0.60 to +0.80%", 0.60, 0.80),
            ("+0.80 to +1.00%", 0.80, 1.00),
            ("> +1.00%", 1.00, 999),
        ]
        pair_ema20_ema50_gap_performance = []
        pair_ema_gap_orders = [o for o in _ind_orders if getattr(o, 'entry_pair_ema20_ema50_gap_pct', None) is not None]
        for range_name, g_min, g_max in pair_ema_gap_ranges:
            range_orders = [o for o in pair_ema_gap_orders if g_min <= o.entry_pair_ema20_ema50_gap_pct < g_max]
            if not range_orders:
                continue
            for direction in ["LONG", "SHORT"]:
                dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                count = len(dir_orders)
                if count == 0:
                    continue
                dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                conf_breakdown = {}
                for o in dir_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                avg_rsi = round(sum(o.entry_rsi or 0 for o in dir_orders) / count, 1) if any(o.entry_rsi for o in dir_orders) else None
                avg_adx = round(sum(o.entry_adx or 0 for o in dir_orders) / count, 1) if any(o.entry_adx for o in dir_orders) else None
                avg_gap = round(sum(o.entry_gap or 0 for o in dir_orders) / count, 4) if any(o.entry_gap for o in dir_orders) else None
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                never_positive = sum(1 for o in dir_orders if (o.peak_pnl or 0) <= 0)
                pair_ema20_ema50_gap_performance.append({
                    "range": range_name,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(dir_wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "by_confidence": conf_breakdown,
                    "avg_rsi": avg_rsi,
                    "avg_adx": avg_adx,
                    "avg_gap": avg_gap,
                    "never_positive": never_positive,
                    "never_positive_pct": round(never_positive / count * 100, 1) if count else 0,
                    "avg_duration": calc_avg_duration(dir_orders),
                })

        # Performance by BTC EMA20-EMA50 Gap at entry (May 6, observation-only)
        # Mirrors pair version. Uses entry_btc_trend_gap_pct (BTC EMA20 vs EMA50, ~4hr context).
        btc_ema20_ema50_gap_performance = []
        btc_ema_gap_orders = [o for o in _ind_orders if getattr(o, 'entry_btc_trend_gap_pct', None) is not None]
        for range_name, g_min, g_max in pair_ema_gap_ranges:
            range_orders = [o for o in btc_ema_gap_orders if g_min <= o.entry_btc_trend_gap_pct < g_max]
            if not range_orders:
                continue
            for direction in ["LONG", "SHORT"]:
                dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                count = len(dir_orders)
                if count == 0:
                    continue
                dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                conf_breakdown = {}
                for o in dir_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                avg_rsi = round(sum(o.entry_rsi or 0 for o in dir_orders) / count, 1) if any(o.entry_rsi for o in dir_orders) else None
                avg_adx = round(sum(o.entry_adx or 0 for o in dir_orders) / count, 1) if any(o.entry_adx for o in dir_orders) else None
                avg_gap = round(sum(o.entry_gap or 0 for o in dir_orders) / count, 4) if any(o.entry_gap for o in dir_orders) else None
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                never_positive = sum(1 for o in dir_orders if (o.peak_pnl or 0) <= 0)
                btc_ema20_ema50_gap_performance.append({
                    "range": range_name,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(dir_wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "by_confidence": conf_breakdown,
                    "avg_rsi": avg_rsi,
                    "avg_adx": avg_adx,
                    "avg_gap": avg_gap,
                    "never_positive": never_positive,
                    "never_positive_pct": round(never_positive / count * 100, 1) if count else 0,
                    "avg_duration": calc_avg_duration(dir_orders),
                })

        # Performance by BTC ADX at entry
        btc_adx_ranges = [
            ("10-15", 10, 15), ("15-20", 15, 20), ("20-25", 20, 25),
            ("25-30", 25, 30), ("30-35", 30, 35), ("35-40", 35, 40), ("40+", 40, 999),
        ]
        btc_adx_orders = [o for o in _ind_orders if o.entry_btc_adx is not None]
        for range_name, a_min, a_max in btc_adx_ranges:
            range_orders = [o for o in btc_adx_orders if a_min <= o.entry_btc_adx < a_max]
            if not range_orders:
                continue
            for direction in ["LONG", "SHORT"]:
                dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                count = len(dir_orders)
                if count == 0:
                    continue
                dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                conf_breakdown = {}
                for o in dir_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                avg_rsi = round(sum(o.entry_rsi or 0 for o in dir_orders) / count, 1) if any(o.entry_rsi for o in dir_orders) else None
                avg_adx = round(sum(o.entry_adx or 0 for o in dir_orders) / count, 1) if any(o.entry_adx for o in dir_orders) else None
                avg_gap = round(sum(o.entry_gap or 0 for o in dir_orders) / count, 4) if any(o.entry_gap for o in dir_orders) else None
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                btc_adx_performance.append({
                    "range": range_name,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(dir_wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "by_confidence": conf_breakdown,
                    "avg_rsi": avg_rsi,
                    "avg_adx": avg_adx,
                    "avg_gap": avg_gap
                })

        # Performance by BTC ADX Direction (Rising vs Falling at entry)
        btc_adx_dir_orders = [o for o in _ind_orders if o.entry_btc_adx is not None and o.entry_btc_adx_prev is not None]
        for btc_dir_label in ["Rising", "Falling"]:
            if btc_dir_label == "Rising":
                btc_dir_pool = [o for o in btc_adx_dir_orders if o.entry_btc_adx > o.entry_btc_adx_prev]
            else:
                btc_dir_pool = [o for o in btc_adx_dir_orders if o.entry_btc_adx <= o.entry_btc_adx_prev]
            if not btc_dir_pool:
                continue
            for direction in ["LONG", "SHORT"]:
                bd_orders = [o for o in btc_dir_pool if (o.direction or "LONG") == direction]
                bd_count = len(bd_orders)
                if bd_count == 0:
                    continue
                bd_wins = len([o for o in bd_orders if (o.pnl or 0) > 0])
                bd_pnl_sum = sum(o.pnl or 0 for o in bd_orders)
                bd_pnl_pct_sum = sum(o.pnl_percentage or 0 for o in bd_orders)
                bd_avg_dur = sum((o.closed_at - o.opened_at).total_seconds() for o in bd_orders if o.closed_at) / bd_count if bd_count > 0 else 0
                bd_h, bd_m, bd_s = int(bd_avg_dur // 3600), int((bd_avg_dur % 3600) // 60), int(bd_avg_dur % 60)
                bd_conf = {}
                for o in bd_orders:
                    c = o.confidence or "UNKNOWN"
                    bd_conf[c] = bd_conf.get(c, 0) + 1
                btc_adx_direction_performance.append({
                    "btc_adx_direction": btc_dir_label,
                    "direction": direction,
                    "count": bd_count,
                    "win_rate": round(bd_wins / bd_count * 100, 1),
                    "avg_pnl_usd": round(bd_pnl_sum / bd_count, 2),
                    "avg_pnl_pct": round(bd_pnl_pct_sum / bd_count, 4),
                    "total_pnl_usd": round(bd_pnl_sum, 2),
                    "avg_duration": f"{bd_h:02d}:{bd_m:02d}:{bd_s:02d}",
                    "by_confidence": bd_conf
                })

        # Performance by BTC RSI Direction (Rising vs Falling at entry) — May 15
        btc_rsi_dir_orders = [o for o in _ind_orders if o.entry_btc_rsi is not None and o.entry_btc_rsi_prev is not None]
        for brsi_dir_label in ["Rising", "Falling"]:
            if brsi_dir_label == "Rising":
                br_dir_pool = [o for o in btc_rsi_dir_orders if o.entry_btc_rsi > o.entry_btc_rsi_prev]
            else:
                br_dir_pool = [o for o in btc_rsi_dir_orders if o.entry_btc_rsi <= o.entry_btc_rsi_prev]
            if not br_dir_pool:
                continue
            for direction in ["LONG", "SHORT"]:
                brd_orders = [o for o in br_dir_pool if (o.direction or "LONG") == direction]
                brd_count = len(brd_orders)
                if brd_count == 0:
                    continue
                brd_wins = len([o for o in brd_orders if (o.pnl or 0) > 0])
                brd_pnl_sum = sum(o.pnl or 0 for o in brd_orders)
                brd_pnl_pct_sum = sum(o.pnl_percentage or 0 for o in brd_orders)
                brd_avg_dur = sum((o.closed_at - o.opened_at).total_seconds() for o in brd_orders if o.closed_at) / brd_count if brd_count > 0 else 0
                brd_h, brd_m, brd_s = int(brd_avg_dur // 3600), int((brd_avg_dur % 3600) // 60), int(brd_avg_dur % 60)
                brd_conf = {}
                for o in brd_orders:
                    c = o.confidence or "UNKNOWN"
                    brd_conf[c] = brd_conf.get(c, 0) + 1
                btc_rsi_direction_performance.append({
                    "btc_rsi_direction": brsi_dir_label,
                    "direction": direction,
                    "count": brd_count,
                    "win_rate": round(brd_wins / brd_count * 100, 1),
                    "avg_pnl_usd": round(brd_pnl_sum / brd_count, 2),
                    "avg_pnl_pct": round(brd_pnl_pct_sum / brd_count, 4),
                    "total_pnl_usd": round(brd_pnl_sum, 2),
                    "avg_duration": f"{brd_h:02d}:{brd_m:02d}:{brd_s:02d}",
                    "by_confidence": brd_conf
                })

        # Performance by BTC RSI Direction (30min — sustained momentum) — May 15
        btc_rsi_30m_dir_orders = [o for o in _ind_orders if o.entry_btc_rsi is not None and getattr(o, 'entry_btc_rsi_prev6', None) is not None]
        for brsi30_dir_label in ["Rising", "Falling"]:
            if brsi30_dir_label == "Rising":
                br30_dir_pool = [o for o in btc_rsi_30m_dir_orders if o.entry_btc_rsi > o.entry_btc_rsi_prev6]
            else:
                br30_dir_pool = [o for o in btc_rsi_30m_dir_orders if o.entry_btc_rsi <= o.entry_btc_rsi_prev6]
            if not br30_dir_pool:
                continue
            for direction in ["LONG", "SHORT"]:
                br30d_orders = [o for o in br30_dir_pool if (o.direction or "LONG") == direction]
                br30d_count = len(br30d_orders)
                if br30d_count == 0:
                    continue
                br30d_wins = len([o for o in br30d_orders if (o.pnl or 0) > 0])
                br30d_pnl_sum = sum(o.pnl or 0 for o in br30d_orders)
                br30d_pnl_pct_sum = sum(o.pnl_percentage or 0 for o in br30d_orders)
                br30d_avg_dur = sum((o.closed_at - o.opened_at).total_seconds() for o in br30d_orders if o.closed_at) / br30d_count if br30d_count > 0 else 0
                br30d_h, br30d_m, br30d_s = int(br30d_avg_dur // 3600), int((br30d_avg_dur % 3600) // 60), int(br30d_avg_dur % 60)
                br30d_conf = {}
                for o in br30d_orders:
                    c = o.confidence or "UNKNOWN"
                    br30d_conf[c] = br30d_conf.get(c, 0) + 1
                btc_rsi_direction_30m_performance.append({
                    "btc_rsi_direction_30m": brsi30_dir_label,
                    "direction": direction,
                    "count": br30d_count,
                    "win_rate": round(br30d_wins / br30d_count * 100, 1),
                    "avg_pnl_usd": round(br30d_pnl_sum / br30d_count, 2),
                    "avg_pnl_pct": round(br30d_pnl_pct_sum / br30d_count, 4),
                    "total_pnl_usd": round(br30d_pnl_sum, 2),
                    "avg_duration": f"{br30d_h:02d}:{br30d_m:02d}:{br30d_s:02d}",
                    "by_confidence": br30d_conf
                })

        # BTC RSI 30m × BTC RSI 5m Cross-Tab — May 15
        # Diagnoses sustained-momentum vs flicker. Both Falling = clean bear; mixed = transition zones.
        btc_rsi_ct_orders = [o for o in _ind_orders if o.entry_btc_rsi is not None
                             and o.entry_btc_rsi_prev is not None
                             and getattr(o, 'entry_btc_rsi_prev6', None) is not None]
        for rsi30_dir in ["Rising", "Falling"]:
            for rsi5_dir in ["Rising", "Falling"]:
                pool = [o for o in btc_rsi_ct_orders
                        if (o.entry_btc_rsi > o.entry_btc_rsi_prev6) == (rsi30_dir == "Rising")
                        and (o.entry_btc_rsi > o.entry_btc_rsi_prev) == (rsi5_dir == "Rising")]
                if not pool:
                    continue
                for direction in ["LONG", "SHORT"]:
                    p_orders = [o for o in pool if (o.direction or "LONG") == direction]
                    p_count = len(p_orders)
                    if p_count == 0:
                        continue
                    p_wins = len([o for o in p_orders if (o.pnl or 0) > 0])
                    p_pnl = sum(o.pnl or 0 for o in p_orders)
                    p_pnl_pct_sum = sum(o.pnl_percentage or 0 for o in p_orders)
                    p_conf = {}
                    for o in p_orders:
                        c = o.confidence or "UNKNOWN"
                        p_conf[c] = p_conf.get(c, 0) + 1
                    btc_rsi_30m_5m_crosstab.append({
                        "btc_rsi_30m_dir": rsi30_dir,
                        "btc_rsi_5m_dir": rsi5_dir,
                        "direction": direction,
                        "trades": p_count,
                        "win_rate": round(p_wins / p_count * 100, 1),
                        "avg_pnl": round(p_pnl / p_count, 2),
                        "avg_pnl_pct": round(p_pnl_pct_sum / p_count, 4),
                        "total_pnl": round(p_pnl, 2),
                        "by_confidence": p_conf,
                    })

        # Performance by BTC Volatility Regime — May 15 PM
        # ATR/price × 100. Distinguishes "violent chop" (high ATR + low ADX) from
        # "clean trend" (mid ATR + high ADX) — a class of regime ADX alone can't see.
        # NOTE: pre-deploy trades have entry_btc_atr_pct = NULL (excluded automatically).
        btc_vol_buckets = [
            ("< 0.10%", 0.0, 0.10),
            ("0.10 - 0.15%", 0.10, 0.15),
            ("0.15 - 0.20%", 0.15, 0.20),
            ("0.20 - 0.30%", 0.20, 0.30),
            ("0.30 - 0.45%", 0.30, 0.45),
            ("> 0.45%", 0.45, 999.0),
        ]
        btc_vol_orders = [o for o in _ind_orders if getattr(o, 'entry_btc_atr_pct', None) is not None]
        for bv_label, bv_lo, bv_hi in btc_vol_buckets:
            bv_pool = [o for o in btc_vol_orders if bv_lo <= o.entry_btc_atr_pct < bv_hi]
            if not bv_pool:
                continue
            for direction in ["LONG", "SHORT"]:
                bvd_orders = [o for o in bv_pool if (o.direction or "LONG") == direction]
                bvd_count = len(bvd_orders)
                if bvd_count == 0:
                    continue
                bvd_wins = len([o for o in bvd_orders if (o.pnl or 0) > 0])
                bvd_pnl_sum = sum(o.pnl or 0 for o in bvd_orders)
                bvd_pnl_pct_sum = sum(o.pnl_percentage or 0 for o in bvd_orders)
                bvd_avg_dur = sum((o.closed_at - o.opened_at).total_seconds() for o in bvd_orders if o.closed_at) / bvd_count if bvd_count > 0 else 0
                bvd_h, bvd_m, bvd_s = int(bvd_avg_dur // 3600), int((bvd_avg_dur % 3600) // 60), int(bvd_avg_dur % 60)
                bvd_conf = {}
                for o in bvd_orders:
                    c = o.confidence or "UNKNOWN"
                    bvd_conf[c] = bvd_conf.get(c, 0) + 1
                btc_volatility_performance.append({
                    "btc_volatility": bv_label,
                    "direction": direction,
                    "count": bvd_count,
                    "win_rate": round(bvd_wins / bvd_count * 100, 1),
                    "avg_pnl_usd": round(bvd_pnl_sum / bvd_count, 2),
                    "avg_pnl_pct": round(bvd_pnl_pct_sum / bvd_count, 4),
                    "total_pnl_usd": round(bvd_pnl_sum, 2),
                    "avg_duration": f"{bvd_h:02d}:{bvd_m:02d}:{bvd_s:02d}",
                    "by_confidence": bvd_conf
                })

        # Performance by BTC 1h RSI Direction — May 15 PM
        # 1h timeframe momentum slice. Adds to 5m (vs prev1) and 30m (vs prev6) family.
        # Direction = sign of (entry_btc_rsi_1h - entry_btc_rsi_1h_prev).
        # Flat treated as Rising (>=) for parity with other RSI Direction tables.
        btc_rsi_1h_dir_orders = [o for o in _ind_orders if getattr(o, 'entry_btc_rsi_1h', None) is not None
                                  and getattr(o, 'entry_btc_rsi_1h_prev', None) is not None]
        for brsi1h_dir_label in ["Rising", "Falling"]:
            if brsi1h_dir_label == "Rising":
                br1h_pool = [o for o in btc_rsi_1h_dir_orders if o.entry_btc_rsi_1h > o.entry_btc_rsi_1h_prev]
            else:
                br1h_pool = [o for o in btc_rsi_1h_dir_orders if o.entry_btc_rsi_1h <= o.entry_btc_rsi_1h_prev]
            if not br1h_pool:
                continue
            for direction in ["LONG", "SHORT"]:
                br1h_orders = [o for o in br1h_pool if (o.direction or "LONG") == direction]
                br1h_count = len(br1h_orders)
                if br1h_count == 0:
                    continue
                br1h_wins = len([o for o in br1h_orders if (o.pnl or 0) > 0])
                br1h_pnl_sum = sum(o.pnl or 0 for o in br1h_orders)
                br1h_pnl_pct_sum = sum(o.pnl_percentage or 0 for o in br1h_orders)
                br1h_avg_dur = sum((o.closed_at - o.opened_at).total_seconds() for o in br1h_orders if o.closed_at) / br1h_count if br1h_count > 0 else 0
                br1h_h, br1h_m, br1h_s = int(br1h_avg_dur // 3600), int((br1h_avg_dur % 3600) // 60), int(br1h_avg_dur % 60)
                br1h_conf = {}
                for o in br1h_orders:
                    c = o.confidence or "UNKNOWN"
                    br1h_conf[c] = br1h_conf.get(c, 0) + 1
                btc_rsi_1h_direction_performance.append({
                    "btc_rsi_1h_direction": brsi1h_dir_label,
                    "direction": direction,
                    "count": br1h_count,
                    "win_rate": round(br1h_wins / br1h_count * 100, 1),
                    "avg_pnl_usd": round(br1h_pnl_sum / br1h_count, 2),
                    "avg_pnl_pct": round(br1h_pnl_pct_sum / br1h_count, 4),
                    "total_pnl_usd": round(br1h_pnl_sum, 2),
                    "avg_duration": f"{br1h_h:02d}:{br1h_m:02d}:{br1h_s:02d}",
                    "by_confidence": br1h_conf
                })

        # BTC Volatility × BTC ADX Cross-Tab — May 15 PM
        # Decomposes "violent chop" (high ATR + low ADX = big swings, no direction)
        # vs "clean trend" (mid ATR + high ADX = ride-able momentum).
        # 3 vol buckets × 3 ADX buckets × direction.
        btc_vol_adx_orders = [o for o in _ind_orders if getattr(o, 'entry_btc_atr_pct', None) is not None
                              and o.entry_btc_adx is not None]
        vol_buckets_ct = [("Low <0.15%", 0.0, 0.15), ("Mid 0.15-0.30%", 0.15, 0.30), ("High >0.30%", 0.30, 999.0)]
        adx_buckets_ct = [("Low <20", 0.0, 20.0), ("Mid 20-30", 20.0, 30.0), ("High >30", 30.0, 999.0)]
        for v_lbl, v_lo, v_hi in vol_buckets_ct:
            for a_lbl, a_lo, a_hi in adx_buckets_ct:
                ct_pool = [o for o in btc_vol_adx_orders
                           if v_lo <= o.entry_btc_atr_pct < v_hi
                           and a_lo <= o.entry_btc_adx < a_hi]
                if not ct_pool:
                    continue
                for direction in ["LONG", "SHORT"]:
                    ct_orders = [o for o in ct_pool if (o.direction or "LONG") == direction]
                    ct_count = len(ct_orders)
                    if ct_count == 0:
                        continue
                    ct_wins = len([o for o in ct_orders if (o.pnl or 0) > 0])
                    ct_pnl = sum(o.pnl or 0 for o in ct_orders)
                    ct_pnl_pct_sum = sum(o.pnl_percentage or 0 for o in ct_orders)
                    ct_conf = {}
                    for o in ct_orders:
                        c = o.confidence or "UNKNOWN"
                        ct_conf[c] = ct_conf.get(c, 0) + 1
                    btc_vol_adx_crosstab.append({
                        "btc_volatility": v_lbl,
                        "btc_adx": a_lbl,
                        "direction": direction,
                        "trades": ct_count,
                        "win_rate": round(ct_wins / ct_count * 100, 1),
                        "avg_pnl": round(ct_pnl / ct_count, 2),
                        "avg_pnl_pct": round(ct_pnl_pct_sum / ct_count, 4),
                        "total_pnl": round(ct_pnl, 2),
                        "by_confidence": ct_conf,
                    })

        # BTC 1h RSI × BTC 5m RSI Cross-Tab — May 15 PM
        # Multi-timeframe alignment: both Rising = clean uptrend, both Falling = clean
        # downtrend, mixed = transition zones (5m blip during 1h trend, or 1h reversal
        # showing first on 5m). Aligned cells should outperform mixed cells if the
        # multi-TF hypothesis is right.
        btc_rsi_mtf_orders = [o for o in _ind_orders if getattr(o, 'entry_btc_rsi_1h', None) is not None
                              and getattr(o, 'entry_btc_rsi_1h_prev', None) is not None
                              and o.entry_btc_rsi is not None and o.entry_btc_rsi_prev is not None]
        for r1h_dir in ["Rising", "Falling"]:
            for r5m_dir in ["Rising", "Falling"]:
                mtf_pool = [o for o in btc_rsi_mtf_orders
                            if (o.entry_btc_rsi_1h > o.entry_btc_rsi_1h_prev) == (r1h_dir == "Rising")
                            and (o.entry_btc_rsi > o.entry_btc_rsi_prev) == (r5m_dir == "Rising")]
                if not mtf_pool:
                    continue
                for direction in ["LONG", "SHORT"]:
                    mtf_orders = [o for o in mtf_pool if (o.direction or "LONG") == direction]
                    mtf_count = len(mtf_orders)
                    if mtf_count == 0:
                        continue
                    mtf_wins = len([o for o in mtf_orders if (o.pnl or 0) > 0])
                    mtf_pnl = sum(o.pnl or 0 for o in mtf_orders)
                    mtf_pnl_pct_sum = sum(o.pnl_percentage or 0 for o in mtf_orders)
                    mtf_conf = {}
                    for o in mtf_orders:
                        c = o.confidence or "UNKNOWN"
                        mtf_conf[c] = mtf_conf.get(c, 0) + 1
                    btc_rsi_1h_5m_crosstab.append({
                        "btc_rsi_1h_dir": r1h_dir,
                        "btc_rsi_5m_dir": r5m_dir,
                        "direction": direction,
                        "trades": mtf_count,
                        "win_rate": round(mtf_wins / mtf_count * 100, 1),
                        "avg_pnl": round(mtf_pnl / mtf_count, 2),
                        "avg_pnl_pct": round(mtf_pnl_pct_sum / mtf_count, 4),
                        "total_pnl": round(mtf_pnl, 2),
                        "by_confidence": mtf_conf,
                    })

        # Pair RSI Dir × BTC RSI Dir Cross-Tab — May 15
        rsi_ct_orders = [o for o in _ind_orders if o.entry_rsi is not None and getattr(o, 'entry_rsi_prev', None) is not None
                         and o.entry_btc_rsi is not None and o.entry_btc_rsi_prev is not None]
        for pair_rdir in ["Rising", "Falling"]:
            for btc_rdir in ["Rising", "Falling"]:
                rct_pool = [o for o in rsi_ct_orders
                            if (o.entry_rsi > o.entry_rsi_prev) == (pair_rdir == "Rising")
                            and (o.entry_btc_rsi > o.entry_btc_rsi_prev) == (btc_rdir == "Rising")]
                if not rct_pool:
                    continue
                for direction in ["LONG", "SHORT"]:
                    rct_orders = [o for o in rct_pool if (o.direction or "LONG") == direction]
                    rct_count = len(rct_orders)
                    if rct_count == 0:
                        continue
                    rct_wins = len([o for o in rct_orders if (o.pnl or 0) > 0])
                    rct_pnl = sum(o.pnl or 0 for o in rct_orders)
                    rct_pnl_pct_sum = sum(o.pnl_percentage or 0 for o in rct_orders)
                    rct_conf = {}
                    for o in rct_orders:
                        c = o.confidence or "UNKNOWN"
                        rct_conf[c] = rct_conf.get(c, 0) + 1
                    rsi_dir_crosstab.append({
                        "pair_rsi_dir": pair_rdir,
                        "btc_rsi_dir": btc_rdir,
                        "direction": direction,
                        "trades": rct_count,
                        "win_rate": round(rct_wins / rct_count * 100, 1),
                        "avg_pnl": round(rct_pnl / rct_count, 2),
                        "avg_pnl_pct": round(rct_pnl_pct_sum / rct_count, 4),
                        "total_pnl": round(rct_pnl, 2),
                        "by_confidence": rct_conf,
                    })

        # Pair ADX Dir x BTC ADX Dir Cross-Tab
        adx_ct_orders = [o for o in _ind_orders if o.entry_adx is not None and o.entry_adx_prev is not None
                         and o.entry_btc_adx is not None and o.entry_btc_adx_prev is not None]
        for pair_dir in ["Rising", "Falling"]:
            for btc_dir in ["Rising", "Falling"]:
                pool = [o for o in adx_ct_orders
                        if (o.entry_adx > o.entry_adx_prev) == (pair_dir == "Rising")
                        and (o.entry_btc_adx > o.entry_btc_adx_prev) == (btc_dir == "Rising")]
                if not pool:
                    continue
                for direction in ["LONG", "SHORT"]:
                    dc_orders = [o for o in pool if (o.direction or "LONG") == direction]
                    dc_count = len(dc_orders)
                    if dc_count == 0:
                        continue
                    dc_wins = len([o for o in dc_orders if (o.pnl or 0) > 0])
                    dc_pnl = sum(o.pnl or 0 for o in dc_orders)
                    dc_conf = {}
                    for o in dc_orders:
                        c = o.confidence or "UNKNOWN"
                        dc_conf[c] = dc_conf.get(c, 0) + 1
                    dc_pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dc_orders)
                    adx_dir_crosstab.append({
                        "pair_adx_dir": pair_dir,
                        "btc_adx_dir": btc_dir,
                        "direction": direction,
                        "trades": dc_count,
                        "win_rate": round(dc_wins / dc_count * 100, 1),
                        "avg_pnl": round(dc_pnl / dc_count, 2),
                        "avg_pnl_pct": round(dc_pnl_pct_sum / dc_count, 4),
                        "total_pnl": round(dc_pnl, 2),
                        "by_confidence": dc_conf,
                    })

        # BTC Slope x BTC ADX Cross-Tab AND Pair Slope x Pair ADX Cross-Tab
        # (May 2): both refactored to Dir-first format, matching the EMA50/DI/Funding
        # cross-tabs. BTC slope buckets split at the low end (was single <0.06% lump,
        # now <0.02 / 0.02-0.04 / 0.04-0.06) to surface activity in the dominant zone.
        ct_slope_ranges = [
            ("<0.02%", 0.00, 0.02), ("0.02-0.04%", 0.02, 0.04), ("0.04-0.06%", 0.04, 0.06),
            ("0.06-0.10%", 0.06, 0.10), ("0.10-0.16%", 0.10, 0.16),
            ("0.16-0.25%", 0.16, 0.25), ("0.25-0.40%", 0.25, 0.40), (">0.40%", 0.40, 999),
        ]
        ct_adx_ranges_bt = [
            ("10-15", 10, 15), ("15-20", 15, 20), ("20-25", 20, 25),
            ("25-30", 25, 30), ("30-35", 30, 35), ("35+", 35, 999),
        ]
        # Pair-level ADX buckets match the existing "Performance by Entry ADX" cadence
        # (15-18, 18-22, 22-25, 25-28, 28-30, 30-33, 33+) plus a <15 catch-all. Tighter
        # than the BTC bins because pair ADX clusters more narrowly under current filters.
        ct_adx_ranges_pair = [
            ("<15", 0, 15), ("15-18", 15, 18), ("18-22", 18, 22), ("22-25", 22, 25),
            ("25-28", 25, 28), ("28-30", 28, 30), ("30-33", 30, 33), ("33+", 33, 999),
        ]

        def _build_slope_adx_crosstab(orders_pool, slope_attr, adx_attr, adx_ranges):
            """Build a Dir-first cross-tab over (slope, ADX) with per-direction rows.
            Returns a list of dicts shaped like the other cross-tab tables.
            """
            rows = []
            pool = [o for o in orders_pool
                    if getattr(o, slope_attr, None) is not None
                    and getattr(o, adx_attr, None) is not None]
            for direction in ["LONG", "SHORT"]:
                for sr_name, sr_min, sr_max in ct_slope_ranges:
                    for ar_name, ar_min, ar_max in adx_ranges:
                        bucket = [
                            o for o in pool
                            if (o.direction or "LONG") == direction
                            and sr_min <= abs(getattr(o, slope_attr)) < sr_max
                            and ar_min <= getattr(o, adx_attr) < ar_max
                        ]
                        if not bucket:
                            continue
                        b_count = len(bucket)
                        b_wins = len([o for o in bucket if (o.pnl or 0) > 0])
                        b_pnl = sum(o.pnl or 0 for o in bucket)
                        b_pnl_pct = sum(o.pnl_percentage or 0 for o in bucket)
                        # Never Positive count per cell — same definition as Performance by RSI x ADX
                        b_never_positive = sum(1 for o in bucket if (o.peak_pnl or 0) <= 0)
                        b_conf = {}
                        for o in bucket:
                            c = o.confidence or "UNKNOWN"
                            b_conf[c] = b_conf.get(c, 0) + 1
                        rows.append({
                            "direction": direction,
                            "slope_range": sr_name,
                            "adx_range": ar_name,
                            "trades": b_count,
                            "win_rate": round(b_wins / b_count * 100, 1),
                            "avg_pnl": round(b_pnl / b_count, 2),
                            "avg_pnl_pct": round(b_pnl_pct / b_count, 4),
                            "total_pnl": round(b_pnl, 2),
                            "never_positive": b_never_positive,
                            "never_positive_pct": round(b_never_positive / b_count * 100, 1) if b_count else 0,
                            "by_confidence": b_conf,
                        })
            return rows

        # Pair Slope × Pair ADX (NEW, May 2) — placed before the BTC version in render
        pair_slope_adx_crosstab = _build_slope_adx_crosstab(
            orders, 'entry_ema20_slope', 'entry_adx', ct_adx_ranges_pair
        )
        # BTC Slope × BTC ADX (refactored)
        btc_slope_adx_crosstab = _build_slope_adx_crosstab(
            orders, 'entry_btc_ema20_slope', 'entry_btc_adx', ct_adx_ranges_bt
        )

        # ADX Delta × BTC ADX Cross-Tab (May 11 — pooled-data finding, see CLAUDE.md
        # May 11 deep review).  Tracks the regime-conditional ADX Delta pattern:
        # pair-level ADX spike (delta 1.0-2.0) is catastrophic when BTC ADX is in the
        # mid-strength 18-25 zone, but profitable when BTC ADX is 25-35.  Same dimension,
        # opposite outcomes by macro context.  Cell breakdown enables data-driven
        # 2D filter rules (block specific delta×BTC-ADX combos).
        adx_delta_ranges = [
            ("<0", -999, 0),
            ("0.0-0.1", 0, 0.1),
            ("0.1-0.3", 0.1, 0.3),
            ("0.3-0.5", 0.3, 0.5),
            ("0.5-1.0", 0.5, 1.0),
            ("1.0-2.0", 1.0, 2.0),
            (">2.0", 2.0, 999),
        ]
        btc_adx_ranges_for_delta = [
            ("<18", 0, 18),
            ("18-25", 18, 25),
            ("25-30", 25, 30),
            ("30-35", 30, 35),
            ("≥35", 35, 999),
        ]
        adx_delta_btc_adx_crosstab = []
        _adx_delta_pool = [o for o in _ind_orders
                           if getattr(o, 'entry_adx_delta', None) is not None
                           and getattr(o, 'entry_btc_adx', None) is not None]
        for direction in ["LONG", "SHORT"]:
            for dr_name, dr_min, dr_max in adx_delta_ranges:
                for ar_name, ar_min, ar_max in btc_adx_ranges_for_delta:
                    bucket = [
                        o for o in _adx_delta_pool
                        if (o.direction or "LONG") == direction
                        and dr_min <= o.entry_adx_delta < dr_max
                        and ar_min <= o.entry_btc_adx < ar_max
                    ]
                    if not bucket:
                        continue
                    b_count = len(bucket)
                    b_wins = len([o for o in bucket if (o.pnl or 0) > 0])
                    b_pnl = sum(o.pnl or 0 for o in bucket)
                    b_pnl_pct = sum(o.pnl_percentage or 0 for o in bucket)
                    b_never_positive = sum(1 for o in bucket if (o.peak_pnl or 0) <= 0)
                    b_conf = {}
                    for o in bucket:
                        c = o.confidence or "UNKNOWN"
                        b_conf[c] = b_conf.get(c, 0) + 1
                    adx_delta_btc_adx_crosstab.append({
                        "direction": direction,
                        "delta_range": dr_name,
                        "btc_adx_range": ar_name,
                        "trades": b_count,
                        "win_rate": round(b_wins / b_count * 100, 1),
                        "avg_pnl": round(b_pnl / b_count, 2),
                        "avg_pnl_pct": round(b_pnl_pct / b_count, 4),
                        "total_pnl": round(b_pnl, 2),
                        "never_positive": b_never_positive,
                        "never_positive_pct": round(b_never_positive / b_count * 100, 1) if b_count else 0,
                        "by_confidence": b_conf,
                    })

        # BTC EMA13-EMA50 Gap × BTC ADX Cross-Tab (May 11 UTC-3 — see CLAUDE.md).
        # Surfaces whether BTC over-extension (gap > +0.10%) is uniformly bad across
        # BTC ADX magnitudes, or concentrated in a specific BTC ADX × gap intersection.
        # May 19: re-bucketed to use the same 24-bucket fine grid as the 1D BTC Gap
        # table (pair_ema_gap_ranges) so 1D and 2D views are directly comparable.
        # Surfaces the +0.10-0.20% loser sub-zone with finer resolution (+0.10-0.15
        # vs +0.15-0.20) — critical for tuning the May 19 cross-filter rules.
        btc_gap_btc_adx_crosstab = []
        _btc_gap_pool = [o for o in _ind_orders
                         if getattr(o, 'entry_btc_trend_gap_pct', None) is not None
                         and getattr(o, 'entry_btc_adx', None) is not None]
        for direction in ["LONG", "SHORT"]:
            for gr_name, gr_min, gr_max in pair_ema_gap_ranges:
                for ar_name, ar_min, ar_max in btc_adx_ranges_for_delta:
                    bucket = [
                        o for o in _btc_gap_pool
                        if (o.direction or "LONG") == direction
                        and gr_min <= o.entry_btc_trend_gap_pct < gr_max
                        and ar_min <= o.entry_btc_adx < ar_max
                    ]
                    if not bucket:
                        continue
                    b_count = len(bucket)
                    b_wins = len([o for o in bucket if (o.pnl or 0) > 0])
                    b_pnl = sum(o.pnl or 0 for o in bucket)
                    b_pnl_pct = sum(o.pnl_percentage or 0 for o in bucket)
                    b_never_positive = sum(1 for o in bucket if (o.peak_pnl or 0) <= 0)
                    b_conf = {}
                    for o in bucket:
                        c = o.confidence or "UNKNOWN"
                        b_conf[c] = b_conf.get(c, 0) + 1
                    btc_gap_btc_adx_crosstab.append({
                        "direction": direction,
                        "gap_range": gr_name,
                        "btc_adx_range": ar_name,
                        "trades": b_count,
                        "win_rate": round(b_wins / b_count * 100, 1),
                        "avg_pnl": round(b_pnl / b_count, 2),
                        "avg_pnl_pct": round(b_pnl_pct / b_count, 4),
                        "total_pnl": round(b_pnl, 2),
                        "never_positive": b_never_positive,
                        "never_positive_pct": round(b_never_positive / b_count * 100, 1) if b_count else 0,
                        "by_confidence": b_conf,
                    })

        # Pair EMA13-EMA50 Gap × Pair ADX Cross-Tab (May 24 — pair-level counterpart of BTC version).
        # Reuses pair_ema_gap_ranges (24 fine buckets) for direct 1D/2D comparison and
        # ct_adx_ranges_pair for finer pair-ADX resolution. Tests whether pair over-extension
        # (gap > +0.10%) at a given pair ADX is uniformly bad, or concentrated in cells.
        # Mirror of the BTC version per CLAUDE.md May 19 design — surfaces sub-cell structure
        # in the pair's own multi-hour trend.
        pair_gap_pair_adx_crosstab = []
        _pair_gap_pool = [o for o in _ind_orders
                          if getattr(o, 'entry_pair_ema20_ema50_gap_pct', None) is not None
                          and getattr(o, 'entry_adx', None) is not None]
        for direction in ["LONG", "SHORT"]:
            for gr_name, gr_min, gr_max in pair_ema_gap_ranges:
                for ar_name, ar_min, ar_max in ct_adx_ranges_pair:
                    bucket = [
                        o for o in _pair_gap_pool
                        if (o.direction or "LONG") == direction
                        and gr_min <= o.entry_pair_ema20_ema50_gap_pct < gr_max
                        and ar_min <= o.entry_adx < ar_max
                    ]
                    if not bucket:
                        continue
                    b_count = len(bucket)
                    b_wins = len([o for o in bucket if (o.pnl or 0) > 0])
                    b_pnl = sum(o.pnl or 0 for o in bucket)
                    b_pnl_pct = sum(o.pnl_percentage or 0 for o in bucket)
                    b_never_positive = sum(1 for o in bucket if (o.peak_pnl or 0) <= 0)
                    b_conf = {}
                    for o in bucket:
                        c = o.confidence or "UNKNOWN"
                        b_conf[c] = b_conf.get(c, 0) + 1
                    pair_gap_pair_adx_crosstab.append({
                        "direction": direction,
                        "gap_range": gr_name,
                        "pair_adx_range": ar_name,
                        "trades": b_count,
                        "win_rate": round(b_wins / b_count * 100, 1),
                        "avg_pnl": round(b_pnl / b_count, 2),
                        "avg_pnl_pct": round(b_pnl_pct / b_count, 4),
                        "total_pnl": round(b_pnl, 2),
                        "never_positive": b_never_positive,
                        "never_positive_pct": round(b_never_positive / b_count * 100, 1) if b_count else 0,
                        "by_confidence": b_conf,
                    })

        # Performance by BTC Entry RSI
        btc_rsi_ranges = [
            ("<20", 0, 20), ("20-25", 20, 25), ("25-30", 25, 30),
            ("30-35", 30, 35), ("35-40", 35, 40), ("40-45", 40, 45), ("45-50", 45, 50),
            ("50-55", 50, 55), ("55-60", 55, 60), ("60-65", 60, 65), ("65-70", 65, 70), ("70+", 70, 999),
        ]
        btc_rsi_orders = [o for o in _ind_orders if o.entry_btc_rsi is not None]
        for range_name, r_min, r_max in btc_rsi_ranges:
            range_orders = [o for o in btc_rsi_orders if r_min <= o.entry_btc_rsi < r_max]
            if not range_orders:
                continue
            for direction in ["LONG", "SHORT"]:
                dir_orders = [o for o in range_orders if (o.direction or "LONG") == direction]
                count = len(dir_orders)
                if count == 0:
                    continue
                dir_wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                conf_breakdown = {}
                for o in dir_orders:
                    conf = o.confidence or "UNKNOWN"
                    conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                avg_rsi = round(sum(o.entry_rsi or 0 for o in dir_orders) / count, 1) if any(o.entry_rsi for o in dir_orders) else None
                avg_adx = round(sum(o.entry_adx or 0 for o in dir_orders) / count, 1) if any(o.entry_adx for o in dir_orders) else None
                avg_gap = round(sum(o.entry_gap or 0 for o in dir_orders) / count, 4) if any(o.entry_gap for o in dir_orders) else None
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                btc_rsi_performance.append({
                    "range": range_name,
                    "direction": direction,
                    "count": count,
                    "win_rate": round(dir_wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "by_confidence": conf_breakdown,
                    "avg_rsi": avg_rsi,
                    "avg_adx": avg_adx,
                    "avg_gap": avg_gap
                })

        # BTC RSI x BTC ADX Cross-Tab
        ct_btc_rsi_ranges = [
            ("<20", 0, 20), ("20-25", 20, 25), ("25-30", 25, 30),
            ("30-35", 30, 35), ("35-40", 35, 40), ("40-45", 40, 45), ("45-50", 45, 50),
            ("50-55", 50, 55), ("55-60", 55, 60), ("60-65", 60, 65), ("65-70", 65, 70), ("70+", 70, 999),
        ]
        ct_btc_adx_ranges = [
            ("10-15", 10, 15), ("15-20", 15, 20), ("20-25", 20, 25),
            ("25-30", 25, 30), ("30-35", 30, 35), ("35+", 35, 999),
        ]
        ct_btc_rsi_orders = [o for o in _ind_orders if o.entry_btc_rsi is not None and o.entry_btc_adx is not None]
        for direction in ["LONG", "SHORT"]:
            dir_ct = [o for o in ct_btc_rsi_orders if (o.direction or "LONG") == direction]
            for rsi_name, rsi_lo, rsi_hi in ct_btc_rsi_ranges:
                for adx_name, adx_lo, adx_hi in ct_btc_adx_ranges:
                    bucket = [o for o in dir_ct if rsi_lo <= o.entry_btc_rsi < rsi_hi and adx_lo <= o.entry_btc_adx < adx_hi]
                    if not bucket:
                        continue
                    ct_wins = len([o for o in bucket if (o.pnl or 0) > 0])
                    ct_pnl_sum = sum(o.pnl or 0 for o in bucket)
                    ct_count = len(bucket)
                    ct_pnl_pct_sum = sum(o.pnl_percentage or 0 for o in bucket)
                    # May 2: Never Positive count per cell — see Performance by RSI x ADX
                    ct_never_positive = sum(1 for o in bucket if (o.peak_pnl or 0) <= 0)
                    btc_rsi_adx_crosstab.append({
                        "direction": direction,
                        "btc_rsi_range": rsi_name,
                        "btc_adx_range": adx_name,
                        "trades": ct_count,
                        "win_rate": round(ct_wins / ct_count * 100, 1),
                        "avg_pnl": round(ct_pnl_sum / ct_count, 2),
                        "avg_pnl_pct": round(ct_pnl_pct_sum / ct_count, 4),
                        "total_pnl": round(ct_pnl_sum, 2),
                        "never_positive": ct_never_positive,
                        "never_positive_pct": round(ct_never_positive / ct_count * 100, 1) if ct_count else 0,
                    })

        # Quality Score Performance
        try:
            qs_orders = [o for o in _ind_orders if o.entry_quality_score is not None]
            for score_val in range(7):  # 0-6
                score_orders = [o for o in qs_orders if int(o.entry_quality_score) == score_val]
                if not score_orders:
                    continue
                for direction in ["LONG", "SHORT"]:
                    dir_orders = [o for o in score_orders if (o.direction or "LONG") == direction]
                    if not dir_orders:
                        continue
                    count = len(dir_orders)
                    wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                    pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                    pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                    conf_breakdown = {}
                    for o in dir_orders:
                        conf = o.confidence or "UNKNOWN"
                        conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                    quality_score_performance.append({
                        "range": str(score_val),
                        "direction": direction,
                        "count": count,
                        "win_rate": round(wins / count * 100, 1),
                        "avg_pnl_usd": round(pnl_sum / count, 2),
                        "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                        "total_pnl_usd": round(pnl_sum, 2),
                        "by_confidence": conf_breakdown
                    })
        except Exception as e:
            logger.error(f"[PERF] Error computing quality score performance: {e}")

        # BTC Regime Performance — group by entry_btc_regime
        try:
            regime_orders = [o for o in _ind_orders if o.entry_btc_regime is not None]
            # CHOPPY is the legacy single-bucket label (pre-split historical rows).
            # CHOPPY_WEAK / CHOPPY_FLAT are the new split labels used by
            # classify_btc_regime for all new trades.
            regime_labels = ["CHOPPY", "CHOPPY_WEAK", "CHOPPY_FLAT",
                             "HEALTHY_BULL", "STRONG_BULL", "BULL_EXHAUSTED",
                             "HEALTHY_BEAR", "STRONG_BEAR", "BEAR_EXHAUSTED", "UNKNOWN"]
            for regime in regime_labels:
                bucket = [o for o in regime_orders if o.entry_btc_regime == regime]
                if not bucket:
                    continue
                for direction in ["LONG", "SHORT"]:
                    dir_orders = [o for o in bucket if (o.direction or "LONG") == direction]
                    if not dir_orders:
                        continue
                    count = len(dir_orders)
                    wins = len([o for o in dir_orders if (o.pnl or 0) > 0])
                    pnl_sum = sum(o.pnl or 0 for o in dir_orders)
                    pnl_pct_sum = sum(o.pnl_percentage or 0 for o in dir_orders)
                    peaks = [o.peak_pnl or 0 for o in dir_orders]
                    avg_peak = round(sum(peaks) / count, 4) if peaks else 0
                    conf_breakdown = {}
                    for o in dir_orders:
                        conf = o.confidence or "UNKNOWN"
                        conf_breakdown[conf] = conf_breakdown.get(conf, 0) + 1
                    regime_performance.append({
                        "range": regime,
                        "direction": direction,
                        "count": count,
                        "win_rate": round(wins / count * 100, 1),
                        "avg_pnl_usd": round(pnl_sum / count, 2),
                        "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                        "total_pnl_usd": round(pnl_sum, 2),
                        "avg_peak_pct": avg_peak,
                        "by_confidence": conf_breakdown
                    })

            # Regime Transition Performance — entry vs exit regime
            transition_orders = [o for o in regime_orders if o.exit_btc_regime is not None]
            # Jun 21: family-level — a HEALTHY↔STRONG intensity wobble is NOT a shift;
            # only a DIRECTION change (BULL/BEAR/TRANSITION/CHOP) counts. Shared helper.
            same_regime = [o for o in transition_orders if _regime_family(o.entry_btc_regime) == _regime_family(o.exit_btc_regime)]
            shifted_regime = [o for o in transition_orders if _regime_family(o.entry_btc_regime) != _regime_family(o.exit_btc_regime)]
            for label, group in [("SAME_FAMILY", same_regime), ("DIRECTION_SHIFT", shifted_regime)]:
                if not group:
                    continue
                count = len(group)
                wins = len([o for o in group if (o.pnl or 0) > 0])
                pnl_sum = sum(o.pnl or 0 for o in group)
                pnl_pct_sum = sum(o.pnl_percentage or 0 for o in group)
                regime_transition_performance.append({
                    "range": label,
                    "direction": "ALL",
                    "count": count,
                    "win_rate": round(wins / count * 100, 1),
                    "avg_pnl_usd": round(pnl_sum / count, 2),
                    "avg_pnl_pct": round(pnl_pct_sum / count, 4),
                    "total_pnl_usd": round(pnl_sum, 2),
                    "by_confidence": {}
                })
        except Exception as e:
            logger.error(f"[PERF] Error computing regime performance: {e}")

    except Exception as e:
        logger.error(f"[PERF] Error computing gap/rsi/adx/stretch performance: {e}\n{traceback.format_exc()}")
        gap_performance = []
        ema58_gap_performance = []
        rsi_performance = []
        range_position_performance = []
        adx_delta_performance = []
        adx_performance = []
        adx_direction_performance = []
        rsi_direction_performance = []  # May 15
        stretch_performance = []
        pair_slope_performance = []
        btc_slope_performance = []
        pair_ema20_ema50_gap_performance = []
        btc_ema20_ema50_gap_performance = []
        btc_adx_performance = []
        btc_adx_direction_performance = []
        btc_rsi_direction_performance = []  # May 15
        btc_rsi_direction_30m_performance = []  # May 15
        btc_volatility_performance = []  # May 15 PM
        btc_rsi_1h_direction_performance = []  # May 15 PM
        btc_vol_adx_crosstab = []  # May 15 PM
        btc_rsi_1h_5m_crosstab = []  # May 15 PM
        adx_dir_crosstab = []
        rsi_dir_crosstab = []  # May 15
        btc_rsi_30m_5m_crosstab = []  # May 15
        range_pos_btc_rsi_dir_crosstab = []  # May 15
        range_pos_pair_rsi_dir_crosstab = []  # May 15
        btc_slope_adx_crosstab = []
        pair_slope_adx_crosstab = []
        btc_rsi_performance = []
        btc_rsi_adx_crosstab = []
        quality_score_performance = []
        regime_performance = []
        regime_transition_performance = []
    
    # By Close Reason - group by reason with L4+ aggregation
    by_close_reason = {}
    try:
        close_reason_stats = {}
        for o in orders:
            reason = o.close_reason or "UNKNOWN"
            
            if " L" in reason:
                parts = reason.split(" L")
                base_reason = parts[0]
                try:
                    level = int(parts[1].replace("+", ""))
                    if level >= 6:
                        reason = f"{base_reason} L6+"
                except ValueError:
                    pass
            
            if reason not in close_reason_stats:
                close_reason_stats[reason] = {"trades": [], "pnl_sum": 0, "pnl_pct_sum": 0, "by_confidence": {}, "by_direction": {"LONG": 0, "SHORT": 0}}
            
            close_reason_stats[reason]["trades"].append(o)
            close_reason_stats[reason]["pnl_sum"] += o.pnl or 0
            close_reason_stats[reason]["pnl_pct_sum"] += o.pnl_percentage or 0
            
            direction = o.direction or "UNKNOWN"
            if direction in close_reason_stats[reason]["by_direction"]:
                close_reason_stats[reason]["by_direction"][direction] += 1
            
            conf = o.confidence or "UNKNOWN"
            close_reason_stats[reason]["by_confidence"][conf] = close_reason_stats[reason]["by_confidence"].get(conf, 0) + 1
        
        def _price_drop_pct(o):
            if o.direction == "LONG" and o.high_price_since_entry and o.exit_price and o.high_price_since_entry > 0:
                return (o.high_price_since_entry - o.exit_price) / o.high_price_since_entry * 100
            elif o.direction == "SHORT" and o.low_price_since_entry and o.exit_price and o.low_price_since_entry > 0:
                return (o.exit_price - o.low_price_since_entry) / o.low_price_since_entry * 100
            return 0

        for reason, data in close_reason_stats.items():
            count = len(data["trades"])
            drops = [_price_drop_pct(o) for o in data["trades"]]
            avg_drop = sum(drops) / count if count > 0 else 0
            peaks = [o.peak_pnl or 0 for o in data["trades"]]
            avg_peak = sum(peaks) / count if count > 0 else 0
            # Trough tracking (May 6 — added at user request). trough_pnl is signed
            # (negative for trades that went under water, 0 for trades that never went red).
            troughs = [o.trough_pnl or 0 for o in data["trades"]]
            avg_trough = sum(troughs) / count if count > 0 else 0
            worst_trough = min(troughs) if troughs else 0  # Most negative = worst
            sig_active = sum(1 for o in data["trades"] if o.signal_active_at_close is True)
            sig_inactive = sum(1 for o in data["trades"] if o.signal_active_at_close is False)
            gaps = [o.entry_gap for o in data["trades"] if o.entry_gap is not None]
            rsis = [o.entry_rsi for o in data["trades"] if o.entry_rsi is not None]
            post_exit_peaks = [o.post_exit_peak_pnl for o in data["trades"] if o.post_exit_peak_pnl is not None]
            post_exit_troughs = [o.post_exit_trough_pnl for o in data["trades"] if o.post_exit_trough_pnl is not None]
            # May 17: post-arm minimum (BE-floor counterfactual support)
            post_arm_mins = [getattr(o, 'post_arm_min_pnl_pct', None) for o in data["trades"] if getattr(o, 'post_arm_min_pnl_pct', None) is not None]

            rsi2_fired = [o for o in data["trades"] if o.first_rsi2_pnl is not None]
            ema5_dists = [o.exit_price_vs_ema5_pct for o in data["trades"] if o.exit_price_vs_ema5_pct is not None]
            # Exit-time BTC trend gap (May 6, pair-side dropped May 7)
            exit_btc_trend_gaps = [getattr(o, 'exit_btc_trend_gap_pct', None) for o in data["trades"] if getattr(o, 'exit_btc_trend_gap_pct', None) is not None]

            by_close_reason[reason] = {
                "trades": count,
                "avg_pnl_pct": round(data["pnl_pct_sum"] / count, 2) if count > 0 else 0,
                "avg_pnl_usd": round(data["pnl_sum"] / count, 2) if count > 0 else 0,
                "total_pnl_usd": round(data["pnl_sum"], 2),
                "by_confidence": data["by_confidence"],
                "by_direction": data["by_direction"],
                "avg_price_drop": round(avg_drop, 4),
                "avg_peak_pnl_pct": round(avg_peak, 4),
                "avg_trough_pnl_pct": round(avg_trough, 4),
                "worst_trough_pnl_pct": round(worst_trough, 4),
                "avg_post_exit_peak_pnl": round(sum(post_exit_peaks) / len(post_exit_peaks), 4) if post_exit_peaks else None,
                "avg_post_exit_trough_pnl": round(sum(post_exit_troughs) / len(post_exit_troughs), 4) if post_exit_troughs else None,
                "avg_post_arm_min_pct": round(sum(post_arm_mins) / len(post_arm_mins), 4) if post_arm_mins else None,
                "post_arm_min_n": len(post_arm_mins),
                "signal_active": sig_active,
                "signal_inactive": sig_inactive,
                "avg_entry_gap": round(sum(gaps) / len(gaps), 4) if gaps else None,
                "avg_entry_rsi": round(sum(rsis) / len(rsis), 1) if rsis else None,
                "avg_duration": calc_avg_duration(data["trades"]),
                "rsi2_fire_pct": round(len(rsi2_fired) / count * 100, 1) if count > 0 else 0,
                "avg_rsi2_pnl": round(sum(o.first_rsi2_pnl for o in rsi2_fired) / len(rsi2_fired), 4) if rsi2_fired else None,
                "avg_rsi2_min": round(sum(o.first_rsi2_minutes for o in rsi2_fired) / len(rsi2_fired), 1) if rsi2_fired else None,
                "avg_exit_ema5_pct": round(sum(ema5_dists) / len(ema5_dists), 4) if ema5_dists else None,
                "avg_exit_btc_trend_gap": round(sum(exit_btc_trend_gaps) / len(exit_btc_trend_gaps), 4) if exit_btc_trend_gaps else None,
            }
    except Exception as e:
        logger.error(f"[PERF] Error computing close reason stats: {e}\n{traceback.format_exc()}")
        by_close_reason = {}
    
    # Entry Conditions by Close Reason
    # EMA Fan Acceleration helper (May 28) — avg of per-trade fan_ratio (5-8 gap / 8-13 gap)
    # for a group. Shared by Entry Conditions by Close Reason + by Outcome. gap_8_13 > 0 guard.
    def _avg_fan(grp):
        fr = [o.entry_ema_gap_5_8 / o.entry_ema_gap_8_13 for o in grp
              if o.entry_ema_gap_5_8 is not None
              and getattr(o, 'entry_ema_gap_8_13', None) and o.entry_ema_gap_8_13 > 0]
        return round(sum(fr) / len(fr), 2) if fr else None

    entry_conditions_by_reason = []
    try:
        # Same trigger lookup used by Stop Loss Deep Dive (line ~3870) so the
        # SL Profile column is consistent with that table's classification.
        _ecr_tc = config.trading_config
        ecr_groups = {}
        for o in orders:
            reason = o.close_reason or "UNKNOWN"
            if " L" in reason:
                parts = reason.split(" L")
                base_reason = parts[0]
                try:
                    level = int(parts[1].replace("+", ""))
                    if level >= 6:
                        reason = f"{base_reason} L6+"
                except ValueError:
                    pass
            direction = o.direction or "UNKNOWN"
            ecr_groups.setdefault((reason, direction), []).append(o)

        for (reason, direction) in sorted(ecr_groups.keys()):
            group = ecr_groups[(reason, direction)]
            count = len(group)
            if count == 0:
                continue

            ec_conf = {}
            for o in group:
                c = o.confidence or "UNKNOWN"
                ec_conf[c] = ec_conf.get(c, 0) + 1

            rsis = [o.entry_rsi for o in group if o.entry_rsi is not None]
            adxs = [o.entry_adx for o in group if o.entry_adx is not None]
            gaps = [o.entry_gap for o in group if o.entry_gap is not None]
            gaps58 = [o.entry_ema_gap_5_8 for o in group if o.entry_ema_gap_5_8 is not None]
            gaps813 = [getattr(o, 'entry_ema_gap_8_13', None) for o in group if getattr(o, 'entry_ema_gap_8_13', None) is not None]
            stretches = [o.entry_ema5_stretch for o in group if o.entry_ema5_stretch is not None]
            slopes = [abs(o.entry_ema20_slope) for o in group if o.entry_ema20_slope is not None]
            btc_slopes = [abs(o.entry_btc_ema20_slope) for o in group if o.entry_btc_ema20_slope is not None]
            btc_adxs = [o.entry_btc_adx for o in group if o.entry_btc_adx is not None]
            btc_rsis = [o.entry_btc_rsi for o in group if o.entry_btc_rsi is not None]

            adx_rising = sum(1 for o in group if o.entry_adx is not None and o.entry_adx_prev is not None and o.entry_adx > o.entry_adx_prev)
            adx_falling = sum(1 for o in group if o.entry_adx is not None and o.entry_adx_prev is not None and o.entry_adx <= o.entry_adx_prev)
            btc_adx_rising = sum(1 for o in group if o.entry_btc_adx is not None and o.entry_btc_adx_prev is not None and o.entry_btc_adx > o.entry_btc_adx_prev)
            btc_adx_falling = sum(1 for o in group if o.entry_btc_adx is not None and o.entry_btc_adx_prev is not None and o.entry_btc_adx <= o.entry_btc_adx_prev)
            btc_rsi_rising = sum(1 for o in group if o.entry_btc_rsi is not None and o.entry_btc_rsi_prev is not None and o.entry_btc_rsi > o.entry_btc_rsi_prev)
            btc_rsi_falling = sum(1 for o in group if o.entry_btc_rsi is not None and o.entry_btc_rsi_prev is not None and o.entry_btc_rsi <= o.entry_btc_rsi_prev)
            # May 15: Pair RSI direction (matches RSI Momentum Filter — rsi vs rsi_prev2)
            rsi_rising = sum(1 for o in group if o.entry_rsi is not None and getattr(o, 'entry_rsi_prev', None) is not None and o.entry_rsi > o.entry_rsi_prev)
            rsi_falling = sum(1 for o in group if o.entry_rsi is not None and getattr(o, 'entry_rsi_prev', None) is not None and o.entry_rsi <= o.entry_rsi_prev)
            # May 15: BTC RSI 30min sustained-momentum direction
            btc_rsi_30m_rising = sum(1 for o in group if o.entry_btc_rsi is not None and getattr(o, 'entry_btc_rsi_prev6', None) is not None and o.entry_btc_rsi > o.entry_btc_rsi_prev6)
            btc_rsi_30m_falling = sum(1 for o in group if o.entry_btc_rsi is not None and getattr(o, 'entry_btc_rsi_prev6', None) is not None and o.entry_btc_rsi <= o.entry_btc_rsi_prev6)
            # May 15 PM: BTC Volatility (ATR%) — avg over the group
            btc_atrs = [getattr(o, 'entry_btc_atr_pct', None) for o in group if getattr(o, 'entry_btc_atr_pct', None) is not None]
            # May 15 PM: BTC 1h RSI Direction (rsi_1h vs rsi_1h_prev)
            btc_rsi_1h_rising = sum(1 for o in group if getattr(o, 'entry_btc_rsi_1h', None) is not None and getattr(o, 'entry_btc_rsi_1h_prev', None) is not None and o.entry_btc_rsi_1h > o.entry_btc_rsi_1h_prev)
            btc_rsi_1h_falling = sum(1 for o in group if getattr(o, 'entry_btc_rsi_1h', None) is not None and getattr(o, 'entry_btc_rsi_1h_prev', None) is not None and o.entry_btc_rsi_1h <= o.entry_btc_rsi_1h_prev)
            ema5_dists = [o.entry_price_vs_ema5_pct for o in group if o.entry_price_vs_ema5_pct is not None]
            adx_deltas = [o.entry_adx_delta for o in group if o.entry_adx_delta is not None]
            range_positions = [o.entry_range_position for o in group if o.entry_range_position is not None]
            # Exploration Analytics fields (Apr 28) — observation-only
            pos_dis = [o.entry_pos_di for o in group if getattr(o, 'entry_pos_di', None) is not None]
            neg_dis = [o.entry_neg_di for o in group if getattr(o, 'entry_neg_di', None) is not None]
            atr_pcts = [o.entry_atr_pct for o in group if getattr(o, 'entry_atr_pct', None) is not None]
            ema50_slopes = [o.entry_ema50_slope for o in group if getattr(o, 'entry_ema50_slope', None) is not None]
            funding_rates = [o.entry_funding_rate for o in group if getattr(o, 'entry_funding_rate', None) is not None]
            # Derived: DI Spread (|+DI - -DI|) per trade, then averaged
            di_spreads = [
                abs(o.entry_pos_di - o.entry_neg_di)
                for o in group
                if getattr(o, 'entry_pos_di', None) is not None and getattr(o, 'entry_neg_di', None) is not None
            ]
            # Derived: EMA50 Alignment counts (Aligned / Opposite / Flat) — flat threshold |slope| < 0.04%
            ema50_aligned = 0
            ema50_opposite = 0
            ema50_flat = 0
            for o in group:
                v = getattr(o, 'entry_ema50_slope', None)
                if v is None:
                    continue
                if abs(v) < 0.04:
                    ema50_flat += 1
                elif (v > 0 and (o.direction or 'LONG') == 'LONG') or (v < 0 and (o.direction or 'LONG') == 'SHORT'):
                    ema50_aligned += 1
                else:
                    ema50_opposite += 1
            # Trade Quality (Apr 28): Time-to-Peak Ratio per group
            ttp_ratios = []
            for o in group:
                r = _compute_ttp_ratio(o)
                if r is not None:
                    ttp_ratios.append(r)
            # BTC Trend Filter gap at entry (May 5) — diagnostic for rollback validation
            btc_trend_gaps = [o.entry_btc_trend_gap_pct for o in group if getattr(o, 'entry_btc_trend_gap_pct', None) is not None]
            # Pair EMA20 vs EMA50 gap at entry (May 5, observation-only)
            pair_ema20_ema50_gaps = [getattr(o, 'entry_pair_ema20_ema50_gap_pct', None) for o in group if getattr(o, 'entry_pair_ema20_ema50_gap_pct', None) is not None]
            # Exit-time BTC trend gap (May 6, pair-side dropped May 7)
            exit_btc_trend_gaps_e = [getattr(o, 'exit_btc_trend_gap_pct', None) for o in group if getattr(o, 'exit_btc_trend_gap_pct', None) is not None]
            # Volume context (May 10 evening) — Global Vol Ratio + Pair 24h $ Volume at entry
            global_vol_ratios = [o.entry_global_volume_ratio for o in group if getattr(o, 'entry_global_volume_ratio', None) is not None]
            pair_vol_usds = [getattr(o, 'entry_pair_volume_24h_usd', None) for o in group if getattr(o, 'entry_pair_volume_24h_usd', None) is not None]
            # Entry Extension / Late Entry Risk (May 13 PM) — direction-aware (positive = late within move)
            ext_vals_ecr = []
            for _o in group:
                _d = getattr(_o, 'entry_dist_from_ema13_pct', None)
                if _d is None:
                    continue
                ext_vals_ecr.append(_d if direction == 'LONG' else -_d)
            # BTC Market Extension / BTC Late Regime Risk (May 14) — same direction-flip rule
            btc_ext_vals_ecr = []
            for _o in group:
                _d = getattr(_o, 'entry_btc_dist_from_ema13_pct', None)
                if _d is None:
                    continue
                btc_ext_vals_ecr.append(_d if direction == 'LONG' else -_d)
            # BTC 1h Slope (May 14) — higher-TF context, raw signed value
            btc_1h_slopes_ecr = [getattr(o, 'entry_btc_1h_slope', None) for o in group if getattr(o, 'entry_btc_1h_slope', None) is not None]
            # Breadth: LONGs use Bull%, SHORTs use Bear%
            if direction == "LONG":
                breadths = [o.entry_bull_pct for o in group if o.entry_bull_pct is not None]
            else:
                breadths = [o.entry_bear_pct for o in group if o.entry_bear_pct is not None]

            peaks = [o.peak_pnl or 0 for o in group]
            troughs = [o.trough_pnl for o in group if o.trough_pnl is not None]
            pnls = [o.pnl_percentage or 0 for o in group]
            total_pnl_usd = sum(o.pnl or 0 for o in group)

            # SL Profile classification — same logic as Stop Loss Deep Dive (line ~3879).
            # For losing trades only (pnl <= 0), classify by peak P&L vs the confidence's
            # be_level1_trigger:
            #   P (positive_no_be)  : 0 < peak < trigger — went green but never armed BE
            #   N (never_positive)  : peak <= 0          — never went green at all
            #   BE (be_was_active)  : peak >= trigger    — BE armed but trade still lost
            # Winners (pnl > 0) are excluded — they're positive by definition.
            # Caveat: classification depends on the configured be_level1_trigger AT REPORT
            # TIME. If triggers are changed across a sample, historical row classifications
            # shift. Currently both VERY_STRONG and STRONG_BUY use the same trigger so this
            # is uniform.
            sl_p_count = 0  # Positive, No BE
            sl_n_count = 0  # Never Positive
            sl_be_count = 0  # BE Was Active (rare under current config)
            for _o in group:
                if (_o.pnl or 0) > 0:
                    continue
                _conf_cfg = _ecr_tc.confidence_levels.get(
                    _o.confidence or "LOW",
                    _ecr_tc.confidence_levels.get("LOW")
                )
                _trigger = _conf_cfg.be_level1_trigger if _conf_cfg else 0.15
                _peak = _o.peak_pnl or 0
                if _peak >= _trigger:
                    sl_be_count += 1
                elif _peak > 0:
                    sl_p_count += 1
                else:
                    sl_n_count += 1

            avg_dur_secs = sum((o.closed_at - o.opened_at).total_seconds() for o in group if o.closed_at and o.opened_at) / count
            hours, remainder = divmod(int(avg_dur_secs), 3600)
            minutes, seconds = divmod(remainder, 60)
            avg_dur_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

            entry_conditions_by_reason.append({
                "reason": reason,
                "direction": direction,
                "trades": count,
                "avg_fan_ratio": _avg_fan(group),
                "by_confidence": ec_conf,
                "avg_rsi": round(sum(rsis) / len(rsis), 1) if rsis else None,
                "avg_adx": round(sum(adxs) / len(adxs), 1) if adxs else None,
                "adx_rising": adx_rising,
                "adx_falling": adx_falling,
                "avg_gap": round(sum(gaps) / len(gaps), 4) if gaps else None,
                "avg_gap58": round(sum(gaps58) / len(gaps58), 4) if gaps58 else None,
                "avg_gap813": round(sum(gaps813) / len(gaps813), 4) if gaps813 else None,
                "avg_stretch": round(sum(stretches) / len(stretches), 4) if stretches else None,
                "avg_ema20_slope": round(sum(slopes) / len(slopes), 4) if slopes else None,
                "avg_btc_slope": round(sum(btc_slopes) / len(btc_slopes), 4) if btc_slopes else None,
                "avg_btc_rsi": round(sum(btc_rsis) / len(btc_rsis), 1) if btc_rsis else None,
                "avg_btc_adx": round(sum(btc_adxs) / len(btc_adxs), 1) if btc_adxs else None,
                "btc_adx_rising": btc_adx_rising,
                "btc_adx_falling": btc_adx_falling,
                "btc_rsi_rising": btc_rsi_rising,
                "btc_rsi_falling": btc_rsi_falling,
                "rsi_rising": rsi_rising,
                "rsi_falling": rsi_falling,
                "btc_rsi_30m_rising": btc_rsi_30m_rising,
                "btc_rsi_30m_falling": btc_rsi_30m_falling,
                "avg_btc_atr_pct": round(sum(btc_atrs) / len(btc_atrs), 4) if btc_atrs else None,
                "btc_rsi_1h_rising": btc_rsi_1h_rising,
                "btc_rsi_1h_falling": btc_rsi_1h_falling,
                "avg_ema5_dist": round(sum(ema5_dists) / len(ema5_dists), 4) if ema5_dists else None,
                "avg_adx_delta": round(sum(adx_deltas) / len(adx_deltas), 4) if adx_deltas else None,
                "avg_range_position": round(sum(range_positions) / len(range_positions), 1) if range_positions else None,
                "avg_breadth": round(sum(breadths) / len(breadths), 1) if breadths else None,
                # Exploration Analytics (Apr 28)
                "avg_pos_di": round(sum(pos_dis) / len(pos_dis), 1) if pos_dis else None,
                "avg_neg_di": round(sum(neg_dis) / len(neg_dis), 1) if neg_dis else None,
                "avg_di_spread": round(sum(di_spreads) / len(di_spreads), 1) if di_spreads else None,
                "avg_atr_pct": round(sum(atr_pcts) / len(atr_pcts), 4) if atr_pcts else None,
                "avg_ema50_slope": round(sum(ema50_slopes) / len(ema50_slopes), 4) if ema50_slopes else None,
                "ema50_aligned": ema50_aligned,
                "ema50_opposite": ema50_opposite,
                "ema50_flat": ema50_flat,
                "avg_funding_rate": round(sum(funding_rates) / len(funding_rates), 6) if funding_rates else None,
                "avg_ttp_ratio": round(sum(ttp_ratios) / len(ttp_ratios), 2) if ttp_ratios else None,
                # BTC Trend Filter gap at entry (May 5)
                "avg_btc_trend_gap": round(sum(btc_trend_gaps) / len(btc_trend_gaps), 4) if btc_trend_gaps else None,
                # Pair EMA20 vs EMA50 gap at entry (May 5, observation-only)
                "avg_pair_ema20_ema50_gap": round(sum(pair_ema20_ema50_gaps) / len(pair_ema20_ema50_gaps), 4) if pair_ema20_ema50_gaps else None,
                # Exit-time BTC trend gap (May 6, pair-side dropped May 7)
                "avg_exit_btc_trend_gap": round(sum(exit_btc_trend_gaps_e) / len(exit_btc_trend_gaps_e), 4) if exit_btc_trend_gaps_e else None,
                # Volume context (May 10 evening)
                "avg_global_vol_ratio": round(sum(global_vol_ratios) / len(global_vol_ratios), 3) if global_vol_ratios else None,
                "avg_pair_vol_usd": round(sum(pair_vol_usds) / len(pair_vol_usds), 0) if pair_vol_usds else None,
                # Entry Extension / Late Entry Risk (May 13 PM) — direction-aware: positive = late
                "avg_ext_pct": round(sum(ext_vals_ecr) / len(ext_vals_ecr), 4) if ext_vals_ecr else None,
                # BTC Market Extension / BTC Late Regime Risk (May 14)
                "avg_btc_ext_pct": round(sum(btc_ext_vals_ecr) / len(btc_ext_vals_ecr), 4) if btc_ext_vals_ecr else None,
                # BTC 1h EMA20 slope (May 14) — higher-TF context, raw signed
                "avg_btc_1h_slope": round(sum(btc_1h_slopes_ecr) / len(btc_1h_slopes_ecr), 4) if btc_1h_slopes_ecr else None,
                "avg_peak_pct": round(sum(peaks) / count, 4),
                "avg_trough_pct": round(sum(troughs) / len(troughs), 4) if troughs else None,
                "worst_trough_pct": round(min(troughs), 4) if troughs else None,
                "avg_pnl_pct": round(sum(pnls) / count, 4),
                "total_pnl_usd": round(total_pnl_usd, 2),
                "avg_duration": avg_dur_str,
                # SL Profile counts for losing trades — render as "P:n N:n" (BE column
                # included for completeness but typically zero under current config).
                "sl_positive_no_be": sl_p_count,
                "sl_never_positive": sl_n_count,
                "sl_be_was_active": sl_be_count,
            })
    except Exception as e:
        logger.error(f"[PERF] Error computing entry conditions by reason: {e}\n{traceback.format_exc()}")

    # Entry Conditions by Outcome (May 2 — Winner-vs-Loser comparison view).
    # Same column set as Entry Conditions by Close Reason but collapsed to 4 buckets:
    # Winners L, Losers L, Winners S, Losers S. Purpose: enforce the Apr 17
    # methodological rule — when a pattern shows up in losers, compare against
    # winners on the same dimensions before treating it as discriminative.
    # Higher N per row makes cell-level statistics meaningful.
    # "Winner" = pnl > 0 after fees; "Loser" = pnl <= 0.
    entry_conditions_by_outcome = []
    try:
        _eco_tc = config.trading_config
        # Outcome buckets: 'Winners' (closed pnl>0), 'Losers' (closed pnl<=0),
        # 'Aborted' (SIGNAL_EXPIRED rows from Amendment #7 — entries killed at
        # re-validation, never opened). May 2: aborted rows now carry full
        # entry-indicator data so they can be compared against winners/losers
        # on the same dimensions.
        eco_groups = {
            ('LONG', 'Winners'): [],
            ('LONG', 'Losers'): [],
            ('LONG', 'Aborted'): [],
            ('SHORT', 'Winners'): [],
            ('SHORT', 'Losers'): [],
            ('SHORT', 'Aborted'): [],
        }
        for o in orders:
            direction = o.direction or 'LONG'
            if direction not in ('LONG', 'SHORT'):
                continue
            outcome_label = 'Winners' if (o.pnl or 0) > 0 else 'Losers'
            eco_groups[(direction, outcome_label)].append(o)
        # Aborted bucket — signal_expired_orders is loaded earlier in this
        # function (line ~2580) when regime is None. Empty list when
        # per-regime computation is requested.
        for o in (signal_expired_orders or []):
            direction = o.direction or 'LONG'
            if direction not in ('LONG', 'SHORT'):
                continue
            eco_groups[(direction, 'Aborted')].append(o)

        # Order rows: Winners L, Losers L, Aborted L, Winners S, Losers S, Aborted S
        ordered_keys = [
            ('LONG', 'Winners'), ('LONG', 'Losers'), ('LONG', 'Aborted'),
            ('SHORT', 'Winners'), ('SHORT', 'Losers'), ('SHORT', 'Aborted'),
        ]
        for key in ordered_keys:
            group = eco_groups[key]
            count = len(group)
            if count == 0:
                continue
            direction, outcome = key
            is_winner = outcome == 'Winners'

            ec_conf = {}
            for o in group:
                c = o.confidence or "UNKNOWN"
                ec_conf[c] = ec_conf.get(c, 0) + 1

            rsis = [o.entry_rsi for o in group if o.entry_rsi is not None]
            adxs = [o.entry_adx for o in group if o.entry_adx is not None]
            gaps = [o.entry_gap for o in group if o.entry_gap is not None]
            gaps58 = [o.entry_ema_gap_5_8 for o in group if o.entry_ema_gap_5_8 is not None]
            gaps813 = [getattr(o, 'entry_ema_gap_8_13', None) for o in group if getattr(o, 'entry_ema_gap_8_13', None) is not None]
            stretches = [o.entry_ema5_stretch for o in group if o.entry_ema5_stretch is not None]
            slopes = [abs(o.entry_ema20_slope) for o in group if o.entry_ema20_slope is not None]
            btc_slopes = [abs(o.entry_btc_ema20_slope) for o in group if o.entry_btc_ema20_slope is not None]
            btc_adxs = [o.entry_btc_adx for o in group if o.entry_btc_adx is not None]
            btc_rsis = [o.entry_btc_rsi for o in group if o.entry_btc_rsi is not None]

            adx_rising = sum(1 for o in group if o.entry_adx is not None and o.entry_adx_prev is not None and o.entry_adx > o.entry_adx_prev)
            adx_falling = sum(1 for o in group if o.entry_adx is not None and o.entry_adx_prev is not None and o.entry_adx <= o.entry_adx_prev)
            btc_adx_rising = sum(1 for o in group if o.entry_btc_adx is not None and o.entry_btc_adx_prev is not None and o.entry_btc_adx > o.entry_btc_adx_prev)
            btc_adx_falling = sum(1 for o in group if o.entry_btc_adx is not None and o.entry_btc_adx_prev is not None and o.entry_btc_adx <= o.entry_btc_adx_prev)
            btc_rsi_rising = sum(1 for o in group if o.entry_btc_rsi is not None and o.entry_btc_rsi_prev is not None and o.entry_btc_rsi > o.entry_btc_rsi_prev)
            btc_rsi_falling = sum(1 for o in group if o.entry_btc_rsi is not None and o.entry_btc_rsi_prev is not None and o.entry_btc_rsi <= o.entry_btc_rsi_prev)
            # May 15: Pair RSI direction (matches RSI Momentum Filter — rsi vs rsi_prev2)
            rsi_rising = sum(1 for o in group if o.entry_rsi is not None and getattr(o, 'entry_rsi_prev', None) is not None and o.entry_rsi > o.entry_rsi_prev)
            rsi_falling = sum(1 for o in group if o.entry_rsi is not None and getattr(o, 'entry_rsi_prev', None) is not None and o.entry_rsi <= o.entry_rsi_prev)
            # May 15: BTC RSI 30min sustained-momentum direction
            btc_rsi_30m_rising = sum(1 for o in group if o.entry_btc_rsi is not None and getattr(o, 'entry_btc_rsi_prev6', None) is not None and o.entry_btc_rsi > o.entry_btc_rsi_prev6)
            btc_rsi_30m_falling = sum(1 for o in group if o.entry_btc_rsi is not None and getattr(o, 'entry_btc_rsi_prev6', None) is not None and o.entry_btc_rsi <= o.entry_btc_rsi_prev6)
            # May 15 PM: BTC Volatility (ATR%) — avg over the group
            btc_atrs = [getattr(o, 'entry_btc_atr_pct', None) for o in group if getattr(o, 'entry_btc_atr_pct', None) is not None]
            # May 15 PM: BTC 1h RSI Direction (rsi_1h vs rsi_1h_prev)
            btc_rsi_1h_rising = sum(1 for o in group if getattr(o, 'entry_btc_rsi_1h', None) is not None and getattr(o, 'entry_btc_rsi_1h_prev', None) is not None and o.entry_btc_rsi_1h > o.entry_btc_rsi_1h_prev)
            btc_rsi_1h_falling = sum(1 for o in group if getattr(o, 'entry_btc_rsi_1h', None) is not None and getattr(o, 'entry_btc_rsi_1h_prev', None) is not None and o.entry_btc_rsi_1h <= o.entry_btc_rsi_1h_prev)
            ema5_dists = [o.entry_price_vs_ema5_pct for o in group if o.entry_price_vs_ema5_pct is not None]
            adx_deltas = [o.entry_adx_delta for o in group if o.entry_adx_delta is not None]
            range_positions = [o.entry_range_position for o in group if o.entry_range_position is not None]
            pos_dis = [o.entry_pos_di for o in group if getattr(o, 'entry_pos_di', None) is not None]
            neg_dis = [o.entry_neg_di for o in group if getattr(o, 'entry_neg_di', None) is not None]
            atr_pcts = [o.entry_atr_pct for o in group if getattr(o, 'entry_atr_pct', None) is not None]
            ema50_slopes = [o.entry_ema50_slope for o in group if getattr(o, 'entry_ema50_slope', None) is not None]
            funding_rates = [o.entry_funding_rate for o in group if getattr(o, 'entry_funding_rate', None) is not None]
            di_spreads = [
                abs(o.entry_pos_di - o.entry_neg_di)
                for o in group
                if getattr(o, 'entry_pos_di', None) is not None and getattr(o, 'entry_neg_di', None) is not None
            ]
            ema50_aligned = 0
            ema50_opposite = 0
            ema50_flat = 0
            for o in group:
                v = getattr(o, 'entry_ema50_slope', None)
                if v is None:
                    continue
                if abs(v) < 0.04:
                    ema50_flat += 1
                elif (v > 0 and direction == 'LONG') or (v < 0 and direction == 'SHORT'):
                    ema50_aligned += 1
                else:
                    ema50_opposite += 1
            ttp_ratios = []
            for o in group:
                r = _compute_ttp_ratio(o)
                if r is not None:
                    ttp_ratios.append(r)
            # BTC Trend Filter gap at entry (May 5) — diagnostic for rollback validation
            btc_trend_gaps = [o.entry_btc_trend_gap_pct for o in group if getattr(o, 'entry_btc_trend_gap_pct', None) is not None]
            # Pair EMA20 vs EMA50 gap at entry (May 5, observation-only)
            pair_ema20_ema50_gaps = [getattr(o, 'entry_pair_ema20_ema50_gap_pct', None) for o in group if getattr(o, 'entry_pair_ema20_ema50_gap_pct', None) is not None]
            # Exit-time BTC trend gap (May 6, pair-side dropped May 7)
            exit_btc_trend_gaps_e = [getattr(o, 'exit_btc_trend_gap_pct', None) for o in group if getattr(o, 'exit_btc_trend_gap_pct', None) is not None]
            # Volume context (May 10 evening)
            global_vol_ratios = [o.entry_global_volume_ratio for o in group if getattr(o, 'entry_global_volume_ratio', None) is not None]
            pair_vol_usds = [getattr(o, 'entry_pair_volume_24h_usd', None) for o in group if getattr(o, 'entry_pair_volume_24h_usd', None) is not None]
            # Entry Extension / Late Entry Risk (May 13 PM) — direction-aware (positive = late within move)
            ext_vals_eco = []
            for _o in group:
                _d = getattr(_o, 'entry_dist_from_ema13_pct', None)
                if _d is None:
                    continue
                ext_vals_eco.append(_d if direction == 'LONG' else -_d)
            # BTC Market Extension / BTC Late Regime Risk (May 14)
            btc_ext_vals_eco = []
            for _o in group:
                _d = getattr(_o, 'entry_btc_dist_from_ema13_pct', None)
                if _d is None:
                    continue
                btc_ext_vals_eco.append(_d if direction == 'LONG' else -_d)
            # BTC 1h Slope (May 14)
            btc_1h_slopes_eco = [getattr(o, 'entry_btc_1h_slope', None) for o in group if getattr(o, 'entry_btc_1h_slope', None) is not None]
            alt_corrs_eco = [o.entry_alt_corr24 for o in group if getattr(o, 'entry_alt_corr24', None) is not None]   # 📈 (DECISION_LOG 383)
            alt_betas_eco = [o.entry_alt_beta24 for o in group if getattr(o, 'entry_alt_beta24', None) is not None]
            mkt_up_eco = [o.entry_mkt_up4h_pct for o in group if getattr(o, 'entry_mkt_up4h_pct', None) is not None]   # 🌡 (DECISION_LOG 489)
            if direction == "LONG":
                breadths = [o.entry_bull_pct for o in group if o.entry_bull_pct is not None]
            else:
                breadths = [o.entry_bear_pct for o in group if o.entry_bear_pct is not None]

            peaks = [o.peak_pnl or 0 for o in group]
            troughs = [o.trough_pnl for o in group if o.trough_pnl is not None]
            pnls = [o.pnl_percentage or 0 for o in group]
            total_pnl_usd = sum(o.pnl or 0 for o in group)

            # SL Profile only meaningful for losers — same classification rule as
            # Stop Loss Deep Dive / Entry Conditions by Close Reason.
            sl_p_count = 0
            sl_n_count = 0
            sl_be_count = 0
            # SL Profile only meaningful for Losers (closed at a loss).
            # Aborted rows never opened — peak/trough are always 0, classification
            # would be misleading. Winners are positive by definition.
            if outcome == 'Losers':
                for _o in group:
                    if (_o.pnl or 0) > 0:
                        continue
                    _conf_cfg = _eco_tc.confidence_levels.get(
                        _o.confidence or "LOW",
                        _eco_tc.confidence_levels.get("LOW")
                    )
                    _trigger = _conf_cfg.be_level1_trigger if _conf_cfg else 0.15
                    _peak = _o.peak_pnl or 0
                    if _peak >= _trigger:
                        sl_be_count += 1
                    elif _peak > 0:
                        sl_p_count += 1
                    else:
                        sl_n_count += 1

            avg_dur_secs = sum((o.closed_at - o.opened_at).total_seconds() for o in group if o.closed_at and o.opened_at) / count
            hours, remainder = divmod(int(avg_dur_secs), 3600)
            minutes, seconds = divmod(remainder, 60)
            avg_dur_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

            entry_conditions_by_outcome.append({
                "outcome": outcome,
                "direction": direction,
                "trades": count,
                "avg_fan_ratio": _avg_fan(group),
                "by_confidence": ec_conf,
                "avg_rsi": round(sum(rsis) / len(rsis), 1) if rsis else None,
                "avg_adx": round(sum(adxs) / len(adxs), 1) if adxs else None,
                "adx_rising": adx_rising,
                "adx_falling": adx_falling,
                "avg_gap": round(sum(gaps) / len(gaps), 4) if gaps else None,
                "avg_gap58": round(sum(gaps58) / len(gaps58), 4) if gaps58 else None,
                "avg_gap813": round(sum(gaps813) / len(gaps813), 4) if gaps813 else None,
                "avg_stretch": round(sum(stretches) / len(stretches), 4) if stretches else None,
                "avg_ema20_slope": round(sum(slopes) / len(slopes), 4) if slopes else None,
                "avg_btc_slope": round(sum(btc_slopes) / len(btc_slopes), 4) if btc_slopes else None,
                "avg_btc_rsi": round(sum(btc_rsis) / len(btc_rsis), 1) if btc_rsis else None,
                "avg_btc_adx": round(sum(btc_adxs) / len(btc_adxs), 1) if btc_adxs else None,
                "btc_adx_rising": btc_adx_rising,
                "btc_adx_falling": btc_adx_falling,
                "btc_rsi_rising": btc_rsi_rising,
                "btc_rsi_falling": btc_rsi_falling,
                "rsi_rising": rsi_rising,
                "rsi_falling": rsi_falling,
                "btc_rsi_30m_rising": btc_rsi_30m_rising,
                "btc_rsi_30m_falling": btc_rsi_30m_falling,
                "avg_btc_atr_pct": round(sum(btc_atrs) / len(btc_atrs), 4) if btc_atrs else None,
                "btc_rsi_1h_rising": btc_rsi_1h_rising,
                "btc_rsi_1h_falling": btc_rsi_1h_falling,
                "avg_ema5_dist": round(sum(ema5_dists) / len(ema5_dists), 4) if ema5_dists else None,
                "avg_adx_delta": round(sum(adx_deltas) / len(adx_deltas), 4) if adx_deltas else None,
                "avg_range_position": round(sum(range_positions) / len(range_positions), 1) if range_positions else None,
                "avg_breadth": round(sum(breadths) / len(breadths), 1) if breadths else None,
                "avg_pos_di": round(sum(pos_dis) / len(pos_dis), 1) if pos_dis else None,
                "avg_neg_di": round(sum(neg_dis) / len(neg_dis), 1) if neg_dis else None,
                "avg_di_spread": round(sum(di_spreads) / len(di_spreads), 1) if di_spreads else None,
                "avg_atr_pct": round(sum(atr_pcts) / len(atr_pcts), 4) if atr_pcts else None,
                "avg_ema50_slope": round(sum(ema50_slopes) / len(ema50_slopes), 4) if ema50_slopes else None,
                "ema50_aligned": ema50_aligned,
                "ema50_opposite": ema50_opposite,
                "ema50_flat": ema50_flat,
                "avg_funding_rate": round(sum(funding_rates) / len(funding_rates), 6) if funding_rates else None,
                "avg_ttp_ratio": round(sum(ttp_ratios) / len(ttp_ratios), 2) if ttp_ratios else None,
                # BTC Trend Filter gap at entry (May 5)
                "avg_btc_trend_gap": round(sum(btc_trend_gaps) / len(btc_trend_gaps), 4) if btc_trend_gaps else None,
                # Pair EMA20 vs EMA50 gap at entry (May 5, observation-only)
                "avg_pair_ema20_ema50_gap": round(sum(pair_ema20_ema50_gaps) / len(pair_ema20_ema50_gaps), 4) if pair_ema20_ema50_gaps else None,
                # Exit-time BTC trend gap (May 6, pair-side dropped May 7)
                "avg_exit_btc_trend_gap": round(sum(exit_btc_trend_gaps_e) / len(exit_btc_trend_gaps_e), 4) if exit_btc_trend_gaps_e else None,
                # Volume context (May 10 evening)
                "avg_global_vol_ratio": round(sum(global_vol_ratios) / len(global_vol_ratios), 3) if global_vol_ratios else None,
                "avg_pair_vol_usd": round(sum(pair_vol_usds) / len(pair_vol_usds), 0) if pair_vol_usds else None,
                # Entry Extension / Late Entry Risk (May 13 PM) — direction-aware: positive = late
                "avg_ext_pct": round(sum(ext_vals_eco) / len(ext_vals_eco), 4) if ext_vals_eco else None,
                # BTC Market Extension / BTC Late Regime Risk (May 14)
                "avg_btc_ext_pct": round(sum(btc_ext_vals_eco) / len(btc_ext_vals_eco), 4) if btc_ext_vals_eco else None,
                # BTC 1h EMA20 slope (May 14) — higher-TF context, raw signed
                "avg_btc_1h_slope": round(sum(btc_1h_slopes_eco) / len(btc_1h_slopes_eco), 4) if btc_1h_slopes_eco else None,
                # 📈 (DECISION_LOG 383) alt-correlation regime stamp (OBS-R1 corr > 0.3164 / R1b beta > 1.372 = the frozen loser-regime line)
                "avg_alt_corr24": round(sum(alt_corrs_eco) / len(alt_corrs_eco), 4) if alt_corrs_eco else None,
                "avg_alt_beta24": round(sum(alt_betas_eco) / len(alt_betas_eco), 4) if alt_betas_eco else None,
                "avg_mkt_up4h_pct": round(sum(mkt_up_eco) / len(mkt_up_eco), 4) if mkt_up_eco else None,   # 🌡 (489) Market-hot (top-100 up over 4 h)
                "avg_peak_pct": round(sum(peaks) / count, 4),
                "avg_trough_pct": round(sum(troughs) / len(troughs), 4) if troughs else None,
                "worst_trough_pct": round(min(troughs), 4) if troughs else None,
                "avg_pnl_pct": round(sum(pnls) / count, 4),
                "total_pnl_usd": round(total_pnl_usd, 2),
                "avg_duration": avg_dur_str,
                "sl_positive_no_be": sl_p_count,
                "sl_never_positive": sl_n_count,
                "sl_be_was_active": sl_be_count,
            })
    except Exception as e:
        logger.error(f"[PERF] Error computing entry conditions by outcome: {e}\n{traceback.format_exc()}")
        entry_conditions_by_outcome = []

    # Entry Conditions by Strategy (Jun 23 — operator) — the same wide entry-condition
    # column set as "by Close Reason" / "by Outcome", but grouped by entry_strategy SLEEVE
    # (FAN_RATIO_GATE / BULL_LONG / MOMENTUM / PAIR_RSI_OB / BOUNCE_LONG). Operationalises the
    # per-sleeve winner-vs-loser separator analysis we kept doing by hand from the CSV.
    # Two tables: (1) one row per sleeve×direction; (2) Winners/Losers within each sleeve.
    # Self-contained nested row-builder so the existing two tables stay untouched. Read-only.
    def _ec_row(group, direction):
        """Full entry-condition column set for a group of orders (no label fields)."""
        count = len(group)
        ec_conf = {}
        for o in group:
            c = o.confidence or "UNKNOWN"
            ec_conf[c] = ec_conf.get(c, 0) + 1
        def _avg(vals, nd):
            return round(sum(vals) / len(vals), nd) if vals else None
        rsis = [o.entry_rsi for o in group if o.entry_rsi is not None]
        adxs = [o.entry_adx for o in group if o.entry_adx is not None]
        gaps = [o.entry_gap for o in group if o.entry_gap is not None]
        gaps58 = [o.entry_ema_gap_5_8 for o in group if o.entry_ema_gap_5_8 is not None]
        gaps813 = [getattr(o, 'entry_ema_gap_8_13', None) for o in group if getattr(o, 'entry_ema_gap_8_13', None) is not None]
        stretches = [o.entry_ema5_stretch for o in group if o.entry_ema5_stretch is not None]
        slopes = [abs(o.entry_ema20_slope) for o in group if o.entry_ema20_slope is not None]
        btc_slopes = [abs(o.entry_btc_ema20_slope) for o in group if o.entry_btc_ema20_slope is not None]
        btc_adxs = [o.entry_btc_adx for o in group if o.entry_btc_adx is not None]
        btc_rsis = [o.entry_btc_rsi for o in group if o.entry_btc_rsi is not None]
        adx_rising = sum(1 for o in group if o.entry_adx is not None and o.entry_adx_prev is not None and o.entry_adx > o.entry_adx_prev)
        adx_falling = sum(1 for o in group if o.entry_adx is not None and o.entry_adx_prev is not None and o.entry_adx <= o.entry_adx_prev)
        btc_adx_rising = sum(1 for o in group if o.entry_btc_adx is not None and o.entry_btc_adx_prev is not None and o.entry_btc_adx > o.entry_btc_adx_prev)
        btc_adx_falling = sum(1 for o in group if o.entry_btc_adx is not None and o.entry_btc_adx_prev is not None and o.entry_btc_adx <= o.entry_btc_adx_prev)
        btc_rsi_rising = sum(1 for o in group if o.entry_btc_rsi is not None and o.entry_btc_rsi_prev is not None and o.entry_btc_rsi > o.entry_btc_rsi_prev)
        btc_rsi_falling = sum(1 for o in group if o.entry_btc_rsi is not None and o.entry_btc_rsi_prev is not None and o.entry_btc_rsi <= o.entry_btc_rsi_prev)
        rsi_rising = sum(1 for o in group if o.entry_rsi is not None and getattr(o, 'entry_rsi_prev', None) is not None and o.entry_rsi > o.entry_rsi_prev)
        rsi_falling = sum(1 for o in group if o.entry_rsi is not None and getattr(o, 'entry_rsi_prev', None) is not None and o.entry_rsi <= o.entry_rsi_prev)
        btc_rsi_30m_rising = sum(1 for o in group if o.entry_btc_rsi is not None and getattr(o, 'entry_btc_rsi_prev6', None) is not None and o.entry_btc_rsi > o.entry_btc_rsi_prev6)
        btc_rsi_30m_falling = sum(1 for o in group if o.entry_btc_rsi is not None and getattr(o, 'entry_btc_rsi_prev6', None) is not None and o.entry_btc_rsi <= o.entry_btc_rsi_prev6)
        btc_atrs = [getattr(o, 'entry_btc_atr_pct', None) for o in group if getattr(o, 'entry_btc_atr_pct', None) is not None]
        ema5_dists = [o.entry_price_vs_ema5_pct for o in group if o.entry_price_vs_ema5_pct is not None]
        adx_deltas = [o.entry_adx_delta for o in group if o.entry_adx_delta is not None]
        range_positions = [o.entry_range_position for o in group if o.entry_range_position is not None]
        atr_pcts = [o.entry_atr_pct for o in group if getattr(o, 'entry_atr_pct', None) is not None]
        global_vol_ratios = [o.entry_global_volume_ratio for o in group if getattr(o, 'entry_global_volume_ratio', None) is not None]
        btc_trend_gaps = [o.entry_btc_trend_gap_pct for o in group if getattr(o, 'entry_btc_trend_gap_pct', None) is not None]
        pair_ema20_ema50_gaps = [getattr(o, 'entry_pair_ema20_ema50_gap_pct', None) for o in group if getattr(o, 'entry_pair_ema20_ema50_gap_pct', None) is not None]
        exit_btc_trend_gaps = [getattr(o, 'exit_btc_trend_gap_pct', None) for o in group if getattr(o, 'exit_btc_trend_gap_pct', None) is not None]
        pair_vol_usds = [getattr(o, 'entry_pair_volume_24h_usd', None) for o in group if getattr(o, 'entry_pair_volume_24h_usd', None) is not None]
        ext_vals = [(getattr(o, 'entry_dist_from_ema13_pct', None) if direction == 'LONG' else -getattr(o, 'entry_dist_from_ema13_pct', None)) for o in group if getattr(o, 'entry_dist_from_ema13_pct', None) is not None]
        btc_ext_vals = [(getattr(o, 'entry_btc_dist_from_ema13_pct', None) if direction == 'LONG' else -getattr(o, 'entry_btc_dist_from_ema13_pct', None)) for o in group if getattr(o, 'entry_btc_dist_from_ema13_pct', None) is not None]
        btc_1h_slopes = [getattr(o, 'entry_btc_1h_slope', None) for o in group if getattr(o, 'entry_btc_1h_slope', None) is not None]
        alt_corrs = [o.entry_alt_corr24 for o in group if getattr(o, 'entry_alt_corr24', None) is not None]   # 📈 (DECISION_LOG 383)
        alt_betas = [o.entry_alt_beta24 for o in group if getattr(o, 'entry_alt_beta24', None) is not None]
        mkt_ups = [o.entry_mkt_up4h_pct for o in group if getattr(o, 'entry_mkt_up4h_pct', None) is not None]   # 🌡 (DECISION_LOG 489)
        breadths = [o.entry_bull_pct for o in group if o.entry_bull_pct is not None] if direction == 'LONG' else [o.entry_bear_pct for o in group if o.entry_bear_pct is not None]
        peaks = [o.peak_pnl or 0 for o in group]
        troughs = [o.trough_pnl for o in group if o.trough_pnl is not None]
        pnls = [o.pnl_percentage or 0 for o in group]
        # SL profile — count among the LOSERS in this group (works for mixed/pure groups).
        sl_p = sl_n = sl_be = 0
        for o in group:
            if (o.pnl or 0) > 0:
                continue
            _cfg = config.trading_config.confidence_levels.get(o.confidence or "LOW", config.trading_config.confidence_levels.get("LOW"))
            _trig = _cfg.be_level1_trigger if _cfg else 0.15
            _pk = o.peak_pnl or 0
            if _pk >= _trig: sl_be += 1
            elif _pk > 0: sl_p += 1
            else: sl_n += 1
        _durs = [(o.closed_at - o.opened_at).total_seconds() for o in group if o.closed_at and o.opened_at]
        _avgd = sum(_durs) / len(_durs) if _durs else 0
        _h, _r = divmod(int(_avgd), 3600); _m, _s = divmod(_r, 60)
        return {
            "trades": count, "by_confidence": ec_conf, "avg_fan_ratio": _avg_fan(group),
            "avg_rsi": _avg(rsis, 1), "avg_adx": _avg(adxs, 1), "adx_rising": adx_rising, "adx_falling": adx_falling,
            "avg_gap": _avg(gaps, 4), "avg_gap58": _avg(gaps58, 4), "avg_gap813": _avg(gaps813, 4),
            "avg_stretch": _avg(stretches, 4), "avg_ema20_slope": _avg(slopes, 4), "avg_btc_slope": _avg(btc_slopes, 4),
            "avg_btc_rsi": _avg(btc_rsis, 1), "avg_btc_adx": _avg(btc_adxs, 1), "btc_adx_rising": btc_adx_rising, "btc_adx_falling": btc_adx_falling,
            "btc_rsi_rising": btc_rsi_rising, "btc_rsi_falling": btc_rsi_falling, "rsi_rising": rsi_rising, "rsi_falling": rsi_falling,
            "btc_rsi_30m_rising": btc_rsi_30m_rising, "btc_rsi_30m_falling": btc_rsi_30m_falling, "avg_btc_atr_pct": _avg(btc_atrs, 4),
            "avg_ema5_dist": _avg(ema5_dists, 4), "avg_adx_delta": _avg(adx_deltas, 4), "avg_range_position": _avg(range_positions, 1),
            "avg_breadth": _avg(breadths, 1), "avg_atr_pct": _avg(atr_pcts, 4), "avg_global_vol_ratio": _avg(global_vol_ratios, 3),
            "avg_btc_trend_gap": _avg(btc_trend_gaps, 4), "avg_pair_ema20_ema50_gap": _avg(pair_ema20_ema50_gaps, 4),
            "avg_exit_btc_trend_gap": _avg(exit_btc_trend_gaps, 4), "avg_pair_vol_usd": (round(sum(pair_vol_usds) / len(pair_vol_usds), 0) if pair_vol_usds else None),
            "avg_ext_pct": _avg(ext_vals, 4), "avg_btc_ext_pct": _avg(btc_ext_vals, 4), "avg_btc_1h_slope": _avg(btc_1h_slopes, 4),
            "avg_alt_corr24": _avg(alt_corrs, 4), "avg_alt_beta24": _avg(alt_betas, 4),   # 📈 (DECISION_LOG 383) OBS-R1 / R1b
            "avg_mkt_up4h_pct": _avg(mkt_ups, 4),   # 🌡 (DECISION_LOG 489) Market-hot (top-100 up over 4 h), rolling top-100
            "avg_peak_pct": round(sum(peaks) / count, 4) if count else None, "avg_trough_pct": _avg(troughs, 4),
            "worst_trough_pct": round(min(troughs), 4) if troughs else None,
            "avg_pnl_pct": round(sum(pnls) / count, 4) if count else None, "total_pnl_usd": round(sum(o.pnl or 0 for o in group), 2),
            "avg_duration": f"{_h:02d}:{_m:02d}:{_s:02d}",
            "sl_positive_no_be": sl_p, "sl_never_positive": sl_n, "sl_be_was_active": sl_be,
        }
    def _strat_label(o):
        s = (getattr(o, 'entry_strategy', None) or 'MOMENTUM')
        return s[5:] if s.startswith('FLIP:') else s
    entry_conditions_by_strategy = []
    entry_conditions_by_strategy_outcome = []
    try:
        _strat_groups = {}        # (strategy, direction) -> [orders]
        _strat_out_groups = {}    # (strategy, direction, outcome) -> [orders]
        for o in orders:
            d = o.direction if o.direction in ('LONG', 'SHORT') else 'LONG'
            sl = _strat_label(o)
            _strat_groups.setdefault((sl, d), []).append(o)
            oc = 'Winners' if (o.pnl or 0) > 0 else 'Losers'
            _strat_out_groups.setdefault((sl, d, oc), []).append(o)
        for (sl, d), grp in sorted(_strat_groups.items(), key=lambda kv: (-sum(x.pnl or 0 for x in kv[1]))):
            entry_conditions_by_strategy.append({"strategy": sl, "direction": d, **_ec_row(grp, d)})
        for (sl, d, oc), grp in sorted(_strat_out_groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] != 'Winners')):
            entry_conditions_by_strategy_outcome.append({"strategy": sl, "direction": d, "outcome": oc, **_ec_row(grp, d)})
    except Exception as e:
        logger.error(f"[PERF] Error computing entry conditions by strategy: {e}\n{traceback.format_exc()}")
        entry_conditions_by_strategy = []
        entry_conditions_by_strategy_outcome = []

    # 🚀 Jul 27 — Spike per-fire table (full-ship read instrument): one row per fire,
    # both eras (probe-era rows join via cell_multiplier_source; full-size rows via
    # strategy stamp). Every fire is individually load-bearing in a ~1/day tail-weighted
    # cohort — aggregates hide exactly what the N>=30 verdicts need (ADX/ATR/regime
    # separator columns + which option-D layer closed it).
    spike_fires = []
    try:
        _sp_rows = [o for o in orders
                    if (getattr(o, 'entry_strategy', None) in ("SPIKE_CHASE", "SPIKE_FADE", "SPIKE_BOUNCE")
                        or (getattr(o, 'cell_multiplier_source', None) or '') == 'SPIKE_CHASE_PROBE')]
        for o in sorted(_sp_rows, key=lambda x: x.opened_at or datetime.min):
            spike_fires.append({
                "pair": o.pair,
                "direction": o.direction,
                "species": (o.entry_strategy if o.entry_strategy in ("SPIKE_CHASE", "SPIKE_FADE", "SPIKE_BOUNCE") else "PROBE-era"),
                "opened_at": o.opened_at.isoformat() if o.opened_at else None,
                "adx": getattr(o, 'entry_adx', None),
                "atr_pct": getattr(o, 'entry_atr_pct', None),
                "rngpos": getattr(o, 'entry_range_position', None),
                "btc_regime": getattr(o, 'entry_btc_regime', None),
                "peak_pnl": getattr(o, 'peak_pnl', None),
                "spike_rsi_max": getattr(o, 'spike_rsi_max', None),
                "mcap_usd": getattr(o, 'entry_mcap_usd', None),   # 🏷 (311) entry market cap (fades: post-fill backfill when the cache missed)
                "armed": bool(getattr(o, 'spike_armed', False)),
                "close_reason": o.close_reason,
                "pnl_pct": o.pnl_percentage,
                "pnl_usd": o.pnl,
            })
    except Exception as e:
        logger.error(f"[PERF] Error computing spike fires table: {e}\n{traceback.format_exc()}")
        spike_fires = []

    # 🚀🎓 Jul 27 PM — Program scoreboards (operator-requested): compact summaries with the
    # LOCKED gates self-reporting. Deploy floors (naive UTC, matching opened_at): spike
    # full-size era from the 6048098 deploy. (Oct-5: the Graduation Doors rows were retired — DECISION_LOG 211.)
    _SPIKE_ERA_TS = datetime(2026, 7, 27, 15, 40, 0)
    spike_summary = []
    try:
        def _cohort_stats(g):
            n = len(g)
            if n == 0:
                return {"n": 0, "wr": None, "avg_pct": None, "total_usd": 0.0, "avg_peak": None,
                        "armed_rate": None, "dates": 0, "worst_pct": None}
            pns = [o.pnl_percentage or 0.0 for o in g]
            peaks = [o.peak_pnl for o in g if o.peak_pnl is not None]
            armed = [1 for o in g if getattr(o, 'spike_armed', False)]
            return {
                "n": n, "wr": round(100 * sum(1 for p in pns if p > 0) / n, 1),
                "avg_pct": round(sum(pns) / n, 4), "total_usd": round(sum(o.pnl or 0 for o in g), 2),
                "avg_peak": round(sum(peaks) / len(peaks), 4) if peaks else None,
                "armed_rate": round(100 * len(armed) / n, 0) if n else None,
                "dates": len({o.opened_at.strftime('%Y-%m-%d') for o in g if o.opened_at}),
                "worst_pct": round(min(pns), 4),
            }
        _es2 = lambda o: (getattr(o, 'entry_strategy', None) or '')
        _chase = [o for o in orders if _es2(o) == 'SPIKE_CHASE']
        _fadeg = [o for o in orders if _es2(o) == 'SPIKE_FADE']
        _probe_era = [o for o in orders if (getattr(o, 'cell_multiplier_source', None) or '') == 'SPIKE_CHASE_PROBE']
        _cs = _cohort_stats(_chase)
        # gate: revert to probe sizing at N>=8 net-negative; INSTANT on any fire < -1.5%
        if _cs["n"] and _cs["worst_pct"] is not None and _cs["worst_pct"] <= -1.5:
            _cg = f"✗ GATE TRIPPED: fire {_cs['worst_pct']:+.2f}% <= -1.5 — revert sizing to probe NOW"
        elif _cs["n"] >= 8 and _cs["total_usd"] < 0:
            _cg = f"✗ GATE TRIPPED: N={_cs['n']}>=8 net ${_cs['total_usd']:+.0f} — revert sizing to probe"
        else:
            _cg = f"⏳ {_cs['n']}/8 · Σ${_cs['total_usd']:+.0f} · worst {(_cs['worst_pct'] if _cs['worst_pct'] is not None else 0):+.2f}%"
        spike_summary.append({"row": "SPIKE_CHASE (full size)", **_cs, "gate": _cg})
        _fs = _cohort_stats(_fadeg)
        _fade_on = bool(getattr(trading_config.thresholds, 'spike_fade_enabled', False))
        if not _fade_on:
            _fg = "🛑 FADE DISABLED (manual or TRIPWIRE fired — check logs before re-enabling)"
        elif _fs["n"] >= 8 and (_fs["wr"] is not None and _fs["wr"] <= 50 or _fs["total_usd"] < 0):
            _fg = f"✗ GATE TRIPPED: N={_fs['n']}>=8 WR {_fs['wr']}% / Σ${_fs['total_usd']:+.0f} — turn fade OFF"
        else:
            _fg = f"⏳ {_fs['n']}/8 · tripwire ARMED (-1.5)"
        spike_summary.append({"row": "SPIKE_FADE (full size)", **_fs, "gate": _fg})
        # 🏀 Jul 31 SPIKE_BOUNCE: NO auto kill gate BY DESIGN (operator: manual review
        # only) — this row IS the tally reported every read. Locked read at N>=10 ·
        # >=4 dates → WR>=55% ∧ Σ>0. Tripwire (−1.5 gap-through) is the only automation.
        _bncg = [o for o in orders if _es2(o) == 'SPIKE_BOUNCE']
        _bs = _cohort_stats(_bncg)
        _bnc_on = bool(getattr(trading_config.thresholds, 'spike_bounce_enabled', False))
        if not _bnc_on:
            _bg = "🛑 BOUNCE DISABLED (manual or TRIPWIRE fired — check logs before re-enabling)"
        elif _bs["n"] >= 10 and _bs["dates"] >= 4:
            _bg = f"📖 READ DUE: N={_bs['n']}>=10 · {_bs['dates']} dates — verdict WR>=55% ∧ Σ>0 (manual)"
        else:
            _bg = f"⏳ {_bs['n']}/10 · {_bs['dates']}/4 dates · tripwire ARMED (-1.5) · manual review only"
        spike_summary.append({"row": "SPIKE_BOUNCE (full size)", **_bs, "gate": _bg})
        spike_summary.append({"row": "PROBE-era (frozen)", **_cohort_stats(_probe_era), "gate": "🚀 graduated Jul-27 — reference only"})

        # Sep-15: the gate-51 band/cell tables and the gate-53 quiet-SL table were RETIRED from the dashboard —
        # all three bands are total blocks again and the quiet threshold is 0, so the rows could never fill; history
        # lives in the master pool (stamped columns), scripts/gate51_cross.py and DECISION_LOG 53/56/59/61/62.
    except Exception as e:
        logger.error(f"[PERF] Error computing program scoreboards: {e}\n{traceback.format_exc()}")
        spike_summary = []

    # 🌊 Aug 21 gate 57: Bull-Run sleeve scoreboard — ALL row + per-exit-reason rows, with the
    # locked kill bar tracked live on the first 10 fills (manual toggle-off; no auto-revert).
    bullrun_rows = []
    # Aug-21 (operator): v2 cohort floor — the off-24h gate deployed 2026-08-21 19:16 UTC (835f389). v1's
    # six pre-gate fills (0 wins, −$763) are EXCLUDED from every sleeve stat and from the kill bar (else v2's
    # bar is pre-decided by v1); they remain in the pool as the v1 record (reference row).
    _G57V2_TS = G57V2_TS  # module constant (review: was duplicated)
    try:
        _br_all = [o for o in orders if (o.entry_strategy or '') == 'BULLRUN_LONG' and o.pnl_percentage is not None]
        _br_v1 = [o for o in _br_all if o.opened_at and o.opened_at < _G57V2_TS]
        _br_orders = [o for o in _br_all if o.opened_at and o.opened_at >= _G57V2_TS]
        if _br_orders or _br_v1:
            def _br_stats(g):
                _n = len(g)
                if _n == 0:
                    return {"n": 0, "wr": None, "avg_pct": None, "total_usd": 0.0, "avg_peak": None, "dates": 0}
                _pks = [o.peak_pnl for o in g if o.peak_pnl is not None]
                return {
                    "n": _n,
                    "wr": round(100.0 * sum(1 for o in g if (o.pnl_percentage or 0) > 0) / _n, 1) if _n else 0,
                    "avg_pct": round(sum(o.pnl_percentage or 0 for o in g) / _n, 3) if _n else 0,
                    "total_usd": round(sum(o.pnl or 0 for o in g), 2),
                    "avg_peak": round(sum(_pks) / len(_pks), 3) if _pks else None,
                    "dates": len({o.opened_at.date() for o in g if o.opened_at}),
                }
            # Kill bar reads the LIFETIME first 10 (unfiltered query — the dashboard's
            # regime/window filters must never fake or hide the bar; resets still censor,
            # per the standing tally rule: adjudication N = master pool + live).
            try:
                _br_life = (await db.execute(
                    select(Order).where(and_(
                        Order.entry_strategy == 'BULLRUN_LONG', Order.status == 'CLOSED',
                        Order.is_paper == trading_engine.is_paper_mode,
                        Order.opened_at >= _G57V2_TS,
                    )).order_by(Order.opened_at.asc()).limit(10)
                )).scalars().all()
            except Exception:
                _br_life = []
            _br_first10 = _br_life if _br_life else sorted(_br_orders, key=lambda o: (o.opened_at or datetime.min))[:10]
            _f_n = len(_br_first10)
            _f_wr = 100.0 * sum(1 for o in _br_first10 if (o.pnl_percentage or 0) > 0) / _f_n if _f_n else 0
            _f_usd = sum(o.pnl or 0 for o in _br_first10)
            if _f_n >= 10 and (_f_wr <= 45.0 or _f_usd < 0):
                _br_gate = f"🔴 KILL BAR HIT — first 10: WR {_f_wr:.0f}% · ${_f_usd:+.0f} (bar: ≤45% ∨ Σ<0) → toggle OFF (manual)"
            else:
                _br_gate = f"kill bar: first {_f_n}/10 WR {_f_wr:.0f}% · ${_f_usd:+.0f} (trip: ≤45% ∨ Σ<0 at 10)"
            if _br_orders:
                bullrun_rows.append({"row": "ALL v2 fills (post-gate, ≥ Aug-21 19:16 UTC)", **_br_stats(_br_orders), "gate": _br_gate})
            else:
                bullrun_rows.append({"row": "ALL v2 fills (post-gate, ≥ Aug-21 19:16 UTC)", "n": 0, "wr": None, "avg_pct": None, "total_usd": 0.0, "avg_peak": None, "dates": 0, "gate": "kill bar: 0/10 — no v2 fills yet"})
            # Aug-22 (15): the comparable read after the BTC-leader gate — current config (blacklist honoured by
            # construction) with pre-gate fills the gate WOULD have blocked removed (entry column < 0) + all post-gate fills.
            try:
                _bl_now = {x.strip().upper() for x in str(getattr(config.trading_config.thresholds, 'bullrun_pair_blacklist', '') or '').split(',') if x.strip()}
                _cc = [o for o in _br_orders if (o.pair or '').upper() not in _bl_now and getattr(o, 'entry_br_door', None) != 'REARM'
                       and not (o.opened_at < G57V3_TS and (getattr(o, 'entry_btc_dist_from_ema13_pct', None) is not None) and float(o.entry_btc_dist_from_ema13_pct) < 0)]
                bullrun_rows.append({"row": "  CURRENT-CONFIG cohort (ex-blacklist; pre-gate fills BTC<EMA13 removed) — the read baseline", **_br_stats(_cc), "gate": ""})
                _v3 = [o for o in _br_orders if o.opened_at >= G57V3_TS and getattr(o, 'entry_br_door', None) != 'REARM']
                bullrun_rows.append({"row": "  post-gate fills only (v3, ≥ Aug-22 21:53 UTC)", **_br_stats(_v3), "gate": ""})
                _rd = [o for o in _br_orders if getattr(o, "entry_br_door", None) == "REARM"]
                bullrun_rows.append({"row": "  RE-ARM door fills (composite OFF; revert ≤1 winning window of first 3)", **_br_stats(_rd), "gate": ""})
            except Exception as _cce:
                logger.debug(f"[BULLRUN_ROWS] current-config cohort skipped: {_cce}")
            if _br_v1:
                _v1c = [o for o in _br_v1 if o.status == 'CLOSED']
                bullrun_rows.append({"row": "  v1 reference in this window (pre-gate; lifetime 7 fills 1W/6L −$623)", **_br_stats(_v1c), "gate": "EXCLUDED from v2 stats/kill bar"})
            _br_by_reason = {}
            for o in _br_orders:
                _br_by_reason.setdefault(o.close_reason or "?", []).append(o)
            for _r in sorted(_br_by_reason.keys()):
                bullrun_rows.append({"row": f"  {_r}", **_br_stats(_br_by_reason[_r]), "gate": ""})
            # by-range breakdowns (operator-requested, Aug-21): fills bucketed by the Monitor
            # readings stamped at entry (entry_br_* columns) — the episode-review optimization
            # surface for GREEN-threshold recalibration. Rows appear once fills carry the columns.
            _br_ranges = [
                ("by r72 @entry", 'entry_br_r72', [(-99, 8, "≤+8%"), (8, 12, "+8–12%"), (12, 999, ">+12%")]),
                ("by above% @entry", 'entry_br_above', [(0, 60, "56–60"), (60, 65, "60–65"), (65, 101, ">65")]),
                ("by eff @entry", 'entry_br_eff', [(0, 0.14, "0.10–0.14"), (0.14, 0.18, "0.14–0.18"), (0.18, 9, ">0.18")]),
                ("by BTC off-24h-high @entry", 'entry_br_off24h', [(-99, -2.0, "< −2.0%"), (-2.0, -0.8, "−2.0..−0.8"), (-0.8, 1, "within 0.8%")]),
            ]
            for _lbl, _col, _bks in _br_ranges:
                _vals = [o for o in _br_orders if getattr(o, _col, None) is not None]
                if not _vals:
                    continue
                for _lo, _hi, _bl in _bks:
                    _g = [o for o in _vals if _lo <= getattr(o, _col) < _hi]
                    if _g:
                        bullrun_rows.append({"row": f"  {_lbl} {_bl}", **_br_stats(_g), "gate": ""})
    except Exception as _br_tbl_err:
        logger.debug(f"[PERF] bullrun table skipped: {_br_tbl_err}")
    bullrun_periods = await _bullrun_periods_rows(db)

    # 🐻 Sep 15 gate 60: Bear-Run sleeve scoreboard — ALL fills + per-exit-reason + by-reading rows, with the
    # locked ARM bar (probe phase) / KILL bar (armed phase) tracked live. Manual toggles; no auto-flip.
    bearrun_rows = []
    bearrun_periods = await _bearrun_periods_rows(db)
    surge_triggers = await _surge_trigger_rows(db)
    try:
        _th_bear = config.trading_config.thresholds
        _bear_lev = float(getattr(_th_bear, 'bearrun_lev_mult', 0.05) or 0.05)
        _bear_all = [o for o in orders if (o.entry_strategy or '') == 'BEARRUN_SHORT' and o.pnl_percentage is not None]
        def _bear_stats(g):
            _n = len(g)
            if _n == 0:
                return {"n": 0, "wr": None, "avg_pct": None, "total_usd": 0.0, "avg_peak": None, "dates": 0}
            _pks = [o.peak_pnl for o in g if o.peak_pnl is not None]
            return {"n": _n,
                    "wr": round(100.0 * sum(1 for o in g if (o.pnl_percentage or 0) > 0) / _n, 1),
                    "avg_pct": round(sum(o.pnl_percentage or 0 for o in g) / _n, 3),
                    "total_usd": round(sum(o.pnl or 0 for o in g), 2),
                    "avg_peak": round(sum(_pks) / len(_pks), 3) if _pks else None,
                    "dates": len({o.opened_at.date() for o in g if o.opened_at})}
        # window tally from the ledger (closed windows with ≥1 closed fill, oldest first)
        _closed_w = [w for w in reversed(bearrun_periods) if w.get('end') and (w.get('fills', 0) - w.get('open_fills', 0)) > 0]
        _w_signs = [(w['net'] or 0) > 0 for w in _closed_w]
        _arm_txt = _kill_txt = None
        if _bear_lev <= 0.05:
            # ⏬ DL 545 (2026-11-13, operator): 1× = a DISABLE CANDIDATE, not a probe — the arm bar (→ 20×) is retired; the kill bar below keeps reading.
            _arm_txt = "⏬ 1× — disable candidate (DECISION_LOG 545) · arm bar retired"
        elif _bear_lev < 1.0:
            # 🐻 Oct-4 (DECISION_LOG 200): RE-PROBE — the arm bar counts ONLY windows that started after the re-probe (2026-10-04 22:00 UTC;
            # the Sep windows already failed it in the replays) — ≥ 5 closed windows with fills, ≥ 3 positive ∧ Σ > 0 → bearrun_lev_mult 1.0 (manual).
            _fresh = [w for w in _closed_w if str(w.get('start') or '') >= '2026-10-04T22:00']
            # 252 review: in window-mean pnl % (the scout (200) row's ruler) — from 252 the windows mix 1× and 5× fills, so $ is not comparable
            _pos = sum(1 for w in _fresh if (w.get('avg_pct') or 0) > 0); _sumf = sum((w.get('avg_pct') or 0) for w in _fresh)
            if len(_fresh) >= 5:
                _ok = (_pos >= 3 and _sumf > 0)
                _arm_txt = (f"🟢 ARM BAR MET — {len(_fresh)} probe windows since the 10-04 re-probe, {_pos} positive · Σ {_sumf:+.2f} %/window → set bearrun_lev_mult 1.0 (manual)" if _ok
                              else f"⚪ arm bar NOT met — {len(_fresh)} probe windows, {_pos} positive · Σ {_sumf:+.2f} %/window (bar: ≥3 positive ∧ Σ>0) → stays at lev ×{_bear_lev:g}")
            else:
                _arm_txt = f"{'1× PROBE' if _bear_lev <= 0.05 else f'PARTIAL ~{max(1, int(round(20 * _bear_lev)))}× (252)'} (lev ×{_bear_lev:g}) since the 10-04 re-probe · arm bar: {len(_fresh)}/5 windows, {_pos} positive · Σ {_sumf:+.2f} %/window (bar: ≥3 of ≥5 ∧ Σ>0, window-mean pnl %)"
        if True:
            # 252 review: the kill bar applies from fill 1 at ANY live size (DL 545: the 1× disable candidate too — it is the disable read).
            # Kill bar reads the LIFETIME first 10 closed fills (unfiltered query — the dashboard's regime/window
            # filters must never fake or hide the bar; same rule as the bull-run twin). Falls back to the view on error.
            try:
                _life = (await db.execute(
                    select(Order).where(and_(
                        Order.entry_strategy == 'BEARRUN_SHORT', Order.status == 'CLOSED',
                        Order.is_paper == trading_engine.is_paper_mode,
                    )).order_by(Order.opened_at.asc()).limit(10)
                )).scalars().all()
            except Exception:
                _life = sorted(_bear_all, key=lambda o: (o.opened_at or datetime.min))[:10]
            _f_n = len(_life); _f_wr = (100.0 * sum(1 for o in _life if (o.pnl_percentage or 0) > 0) / _f_n) if _f_n else 0
            _f_usd = sum(o.pnl or 0 for o in _life)
            _two_neg = any((not _w_signs[i]) and (not _w_signs[i + 1]) for i in range(len(_w_signs) - 1))
            if (_f_n >= 10 and (_f_wr <= 45.0 or _f_usd < 0)) or _two_neg:
                _kill_txt = f"🔴 KILL BAR HIT — first {_f_n}/10: WR {_f_wr:.0f}% · ${_f_usd:+.0f}{' · 2 consecutive net-negative windows' if _two_neg else ''} → toggle OFF (manual)"
            else:
                _kill_txt = f"{'ARMED' if _bear_lev >= 1.0 else ('1× disable candidate' if _bear_lev <= 0.05 else 'PARTIAL ~' + str(max(1, int(round(20 * _bear_lev)))) + '×')} (lev ×{_bear_lev:g}) · kill bar: first {_f_n}/10 WR {_f_wr:.0f}% · ${_f_usd:+.0f} (trip: ≤45% ∨ Σ<0 at 10, or 2 consecutive negative windows)"
        _bear_gate = " · ".join(t for t in (_kill_txt, _arm_txt) if t) or "–"
        bearrun_rows.append({"row": "ALL sleeve fills (BTC-gate bypass while the 24h bear monitor is ON)", **_bear_stats(_bear_all), "gate": _bear_gate})
        if _bear_all:
            _by_reason = {}
            for o in _bear_all:
                _by_reason.setdefault(o.close_reason or "?", []).append(o)
            for _r in sorted(_by_reason.keys()):
                bearrun_rows.append({"row": f"  {_r}", **_bear_stats(_by_reason[_r]), "gate": ""})
            _by_gate = {}
            for o in _bear_all:
                for _g in str(getattr(o, 'entry_bear_bypass', '') or '').split(','):
                    if _g.strip():
                        _by_gate.setdefault(_g.strip(), []).append(o)
            for _g in sorted(_by_gate.keys()):
                bearrun_rows.append({"row": f"  bypassed {_g}", **_bear_stats(_by_gate[_g]), "gate": "(a fill can bypass several gates — rows overlap)"})
            _ranges = [
                ("by r24 @entry", 'entry_bear_r24', [(-99, -8, "≤ −8%"), (-8, -5, "−8..−5%"), (-5, 1, "> −5%")]),
                ("by eff24 @entry", 'entry_bear_eff24', [(0, 0.20, "0.15–0.20"), (0.20, 0.30, "0.20–0.30"), (0.30, 9, "> 0.30")]),
                ("by BTC off-24h-low @entry", 'entry_bear_off24lo', [(-99, 0.5, "≤ 0.5%"), (0.5, 1.0, "0.5–1.0%"), (1.0, 2.0, "1.0–2.0%"), (2.0, 99, "> 2.0%")]),
            ]
            for _lbl, _col, _bks in _ranges:
                _vals = [o for o in _bear_all if getattr(o, _col, None) is not None]
                for _lo, _hi, _bl in _bks:
                    _g = [o for o in _vals if _lo <= getattr(o, _col) < _hi]
                    if _g:
                        bearrun_rows.append({"row": f"  {_lbl} {_bl}", **_bear_stats(_g), "gate": ""})
    except Exception as _bear_tbl_err:
        logger.debug(f"[PERF] bearrun table skipped: {_bear_tbl_err}")

    # ⚡ Sep-30 SURGE sleeves (DECISION_LOG 146–148): per side — ALL fills, the pre-registered KILL / KEEP bar on the LIFETIME
    # first 10 closed fills since the ship (unfiltered query: the dashboard filters must never fake or hide the bar), then
    # by exit reason and per trigger window (window units — a trigger is ONE observation).
    surge_rows = []
    try:
        from services.trading_engine import SURGE_COHORT_START as _SG_T0
        from services.surge import surge_tripwire as _sg_trip
        def _sg_stats(g):
            _n = len(g)
            if _n == 0:
                return {"n": 0, "wr": None, "avg_pct": None, "total_usd": 0.0, "avg_peak": None, "windows": 0}
            _pks = [o.peak_pnl for o in g if o.peak_pnl is not None]
            return {"n": _n,
                    "wr": round(100.0 * sum(1 for o in g if (o.pnl_percentage or 0) > 0) / _n, 1),
                    "avg_pct": round(sum(o.pnl_percentage or 0 for o in g) / _n, 3),
                    "total_usd": round(sum(o.pnl or 0 for o in g), 2),
                    "avg_peak": round(sum(_pks) / len(_pks), 3) if _pks else None,
                    "windows": len({getattr(o, 'entry_surge_trigger_at', None) or o.opened_at.replace(second=0, microsecond=0)
                                    for o in g if o.opened_at})}
        for _side, _lbl in (("LONG", "SURGE_LONG (BTC spike → top alts, Bull-Run exit 1×ATR trail)"),
                            ("SHORT", "SURGE_SHORT (BTC dump → top alts +20 min, Bear-Run exit)")):
            _all = [o for o in orders if (o.entry_strategy or '') == f'SURGE_{_side}' and o.pnl_percentage is not None]
            try:
                _life = (await db.execute(select(Order).where(and_(
                    Order.entry_strategy == f'SURGE_{_side}', Order.status == 'CLOSED',
                    Order.is_paper == trading_engine.is_paper_mode, Order.opened_at >= _SG_T0,
                )).order_by(Order.opened_at.asc()).limit(10))).scalars().all()
            except Exception:
                _life = sorted([o for o in _all if o.opened_at and o.opened_at >= _SG_T0], key=lambda o: o.opened_at)[:10]
            _lp = [o.pnl_percentage for o in _life]
            _why = _sg_trip(_lp, _side)
            _kw, _km = (3, -0.30) if _side == "LONG" else (4, -0.20)
            _mean = (sum(_lp) / len(_lp)) if _lp else 0.0
            _eng_v = str(getattr(config.trading_config.thresholds, f'surge_{_side.lower()}_kill_verdict', '') or '').strip()
            if _eng_v:
                _gate = (f"🔴 {_eng_v} (engine verdict)" if _eng_v.startswith('KILLED') else f"🟢 {_eng_v} (engine verdict; keep bar: N≥30 cross-window read)")
            elif len(_lp) < 10:
                _gate = (f"first {len(_lp)}/10 scored · {sum(1 for p in _lp if p > 0)} winners · mean {_mean:+.3f}% "
                         f"(auto KILL at 10: ≤{_kw} winners ∨ mean ≤{_km:+.2f}%)")
            elif _why:
                _gate = f"🔴 KILL BAR HIT — {_why} (engine verdict pending: recorded at the next close)"
            else:
                _gate = f"🟢 kill bar passed — first 10: {sum(1 for p in _lp if p > 0)} winners · mean {_mean:+.3f}% (keep bar: N≥30 cross-window read)"
            surge_rows.append({"row": _lbl, **_sg_stats(_all), "gate": _gate})
            if _all:
                _by_r = {}
                for o in _all:
                    _by_r.setdefault(o.close_reason or "?", []).append(o)
                for _r in sorted(_by_r):
                    surge_rows.append({"row": f"  {_side[0]} · {_r}", **_sg_stats(_by_r[_r]), "gate": ""})
                _by_w = {}
                for o in _all:
                    _k = getattr(o, 'entry_surge_trigger_at', None)
                    _by_w.setdefault(_k.strftime('%m-%d %H:%M') if _k else '?', []).append(o)
                for _w in sorted(_by_w, reverse=True)[:12]:
                    _g = _by_w[_w]; _bm = next((o.entry_surge_btc_move_pct for o in _g if getattr(o, 'entry_surge_btc_move_pct', None) is not None), None)
                    surge_rows.append({"row": f"  {_side[0]} · trigger {_w} UTC" + (f" (BTC {_bm:+.2f}%)" if _bm is not None else ""),
                                       **_sg_stats(_g), "gate": ", ".join(sorted({o.pair for o in _g}))})
    except Exception as _sg_tbl_err:
        logger.debug(f"[PERF] surge table skipped: {_sg_tbl_err}")

    # 🔥 Oct-2 FRENZY sleeve (DECISION_LOG 176): FRENZY_LONG fills (all · by exit · by spike episode) with the review count read on
    # the LIFETIME closed fills (unfiltered — a dashboard filter must never move it), and the recorded short observations.
    frenzy_rows = []
    def _fz_exit_label(es):
        """(DECISION_LOG 419) the sleeve's exit values, read from the live config (fixed-TP exits; a trail mode is not described)."""
        _t = config.trading_config.thresholds
        _g = lambda k, d: getattr(_t, k, d)
        _st, _tp, _hr = _g('frenzy_stop_pct', 3.0), _g('frenzy_tp_pct', 1.5), _g('frenzy_max_hold_minutes', 720) / 60
        if es == "FRENZY_LONG":
            return f" · TP +{_tp:g} / SL −{(_g('frenzy_long_stop_pct', 0) or _st):g} / {_hr:g} h"
        if es == "FRENZY_WIDE":
            return f" · TP +{_tp:g} / SL −{_st:g} / {_hr:g} h"
        if es in ("FRENZY_LITE", "FRENZY_LITE_RETRY"):
            return f" · TP +{_g('frenzy_lite_tp_pct', 3.0):g}" + (f" or +{_g('frenzy_lite_c_tp_pct', 2.0):g} (LITE C)" if _g('frenzy_lite_c_enabled', False) else "") + f" / SL −{_st:g} / {_hr:g} h"
        if es == "FRENZY_WILLY_HT":   # 🎲 (DECISION_LOG 587) HT's own exit (flat TP / no late TP / own hold when switched)
            from services.frenzy import frenzy_willy_ht_high_target_on as _hh, frenzy_willy_ht_late_tp_on as _hl, frenzy_willy_levels as _wlv
            _tht = config.trading_config.thresholds
            _htp = _g('frenzy_willy_ht_tp_pct', 0.0) or _wlv(_tht)[0]   # 0 = HT follows WILLY's base TP → show that, never "+0"
            _tpx = (f"TP +{_htp:g} flat" if not _hh(_tht) else f"TP max(+{_htp:g}, the spike high ≤ +{_g('frenzy_willy_high_tp_max_pct', 8.0):g})")
            return (f" · {_tpx} / SL −{_g('frenzy_willy_stop_pct', 4.0):g} / {_wlv(_tht, 'FRENZY_WILLY_HT')[2]:g} min"
                    + (f" · late +{_g('frenzy_willy_late_tp_pct', 0.25):g} after {_g('frenzy_willy_late_tp_minutes', 30.0):g} min" if _hl(_tht) else " · no late TP"))
        if es in ("FRENZY_WILLY", "FRENZY_WILLY_HT"):
            return (f" · target at the spike high, up to +{_g('frenzy_willy_high_tp_max_pct', 8.0):g} / SL −{_g('frenzy_willy_stop_pct', 4.0):g} / "
                    f"{_g('frenzy_willy_max_hold_minutes', 90):g} min · late +{_g('frenzy_willy_late_tp_pct', 0.25):g} after {_g('frenzy_willy_late_tp_minutes', 30.0):g} min")
        if es == "FLATBASE_SHORT":
            return (f" · TP +{_g('flatbase_tp_pct', 5.0):g}{' + funding paid' if _g('flatbase_tp_counts_funding', False) is True else ''} / "
                    f"SL −{_g('flatbase_stop_pct', 10.0):g}{' incl. funding paid' if _g('flatbase_stop_counts_funding', False) is True else ''} / "
                    f"{_g('flatbase_max_hold_hours', 72.0):g} h")   # 💸 (607 / 653)
        if es in ("EXHAUSTION_SHORT", "NOSPOT_SHORT"):   # 🚫🔭 (727) NOSPOT runs EXACTLY the EXH exit
            return (f" · TP min({_g('exhaustion_tp_atr_mult', 3.0):g}×ATR, {_g('exhaustion_tp_cap_pct', 5.0):g} %) / SL min({_g('exhaustion_sl_atr_mult', 1.5):g}×ATR, "
                    f"{_g('exhaustion_sl_cap_pct', 5.0):g} %) / {_g('exhaustion_max_hold_hours', 24.0):g} h")
        if es == "ENCORE_LONG":
            return (f" · SL −{_g('encore_stop_pct', 10.0):g} net / trail {_g('encore_atr_trail_mult', 5.0):g} × ATR(1h) / "
                    f"{('OI −%g %% after +%g %% / ' % (_g('encore_oi_exit_drop_pct', 0.0), _g('encore_oi_exit_min_gain_pct', 100.0))) if _g('encore_oi_exit_drop_pct', 0.0) > 0 else ''}{('fade from +%g %% / ' % _g('encore_fade_exit_min_gain_pct', 30.0)) if _g('encore_fade_exit_min_gain_pct', 30.0) > 0 else ''}{('1h close < EMA%g while losing / ' % _g('encore_ema_exit_hours', 20.0)) if _g('encore_ema_exit_hours', 20.0) > 0 else ''}{_g('encore_max_hold_hours', 120.0):g} h")
        if es == "DISTRIBUTION_SHORT":
            return (f" · TP min({_g('distribution_tp_atr_mult', 20.0):g}×ATR, {_g('distribution_tp_cap_pct', 10.0):g} %{(', 24 h low + %g %%' % _g('distribution_tp_floor_margin_pct', 5.0)) if _g('distribution_tp_floor_enabled', False) is True else ''}) / SL min({_g('distribution_sl_atr_mult', 1.5):g}×ATR, "
                    f"{_g('distribution_sl_cap_pct', 6.0):g} %) / {_g('distribution_max_hold_hours', 24.0):g} h")
        return ""
    lite_c_rows = []   # 🎯 (DECISION_LOG 301) LITE C tally (zone vs outside vs pre-301) — filled below, never raises
    try:
        def _fz_stats(g):
            _n = len(g)
            if _n == 0:
                return {"n": 0, "wr": None, "avg_pct": None, "total_usd": 0.0, "avg_peak": None, "episodes": 0}
            _pks = [o.peak_pnl for o in g if o.peak_pnl is not None]
            return {"n": _n, "wr": round(100.0 * sum(1 for o in g if (o.pnl_percentage or 0) > 0) / _n, 1),
                    "avg_pct": round(sum(o.pnl_percentage or 0 for o in g) / _n, 3), "total_usd": round(sum(o.pnl or 0 for o in g), 2),
                    "avg_peak": round(sum(_pks) / len(_pks), 3) if _pks else None,
                    "episodes": len({(o.pair, getattr(o, 'entry_frenzy_spike_at', None)) for o in g})}
        for _fz_es, _fz_lbl in (("FRENZY_LONG", "FRENZY_LONG (flagged pair, long setup ON, ATR gate"),
                                ("FRENZY_WIDE", "FRENZY_WIDE (FRENZY's ATR / green-candle refusals"),
                                ("FRENZY_LITE", "FRENZY_LITE (held above, volume < FRENZY's, ≤ ~17 h · no ATR cap"),
                                ("FRENZY_LITE_RETRY", "FRENZY_LITE_RETRY (LITE green refusal → first red / flat READY bar ≤ 15 min · 4× · no slot limit · declared override"),
                                ("FRENZY_WILLY", "FRENZY_WILLY (new flag + ON not taken · red-candle entry · turnover < 1× mcap · declared exception"),
                                ("FRENZY_WILLY_HT", "FRENZY_WILLY_HT (¼ size · WILLY setups refused ONLY by turnover ≥ 1× mcap · own slot · alert-only gates"),
                                ("FLATBASE_SHORT", "🩳 FLATBASE_SHORT (FLAT 14-d base · S4 4-h close < spike VWAP ≥ 4 h · turnover > 1 · shares the bot slots (DL 515) · discipline override"),
                                ("EXHAUSTION_SHORT", "🪫 EXHAUSTION_SHORT (FRENZY coin ≤ 72 h · 15m RSI 70 → ≤ 70 · vol_decay ≥ 0.6366 · spot share falling · shares the bot slots · paper, declared override"),
                                ("NOSPOT_SHORT", "🚫🔭 NOSPOT_SHORT (EXH signal on a NO-SPOT coin · vol_decay ≥ 0.9685 · crowd adding longs (glA 1 h ≥ 0) · EXH's exit · shares the bot slots · paper"),
                                ("ENCORE_LONG", "🔁💰 ENCORE_LONG (HT setup that ran to +10 % · 24 h volume ≥ $130M · CHURN skipped · shares the bot slots · paper, declared override"),
                                ("DISTRIBUTION_SHORT", "📉 DISTRIBUTION_SHORT (tracked FRENZY coin ≤ 72 h · red 15m candle ≥ 5× volume · top-trader positions −0.011 over 4 h · shares the bot slots · paper, declared override")):
            _fz_all = [o for o in orders if (o.entry_strategy or '') == _fz_es and o.pnl_percentage is not None]
            if _fz_es == "FRENZY_WIDE" and not _fz_all:   # OFF since DL 291: a row only if a fill is in view
                continue
            _fz_life = [float(p) for (p,) in (await db.execute(select(Order.pnl_percentage).where(and_(
                Order.entry_strategy == _fz_es, Order.status == 'CLOSED', Order.is_paper == trading_engine.is_paper_mode,
                Order.pnl_percentage.isnot(None))).order_by(Order.closed_at.asc()))).all()]
            _fz_n = len(_fz_life)
            _fz_gate = (f"⏳ {_fz_n}/40 closed — review at 40 (no automatic off; operator switch only)" if _fz_n < 40 else
                        f"📋 REVIEW DUE — first 40: {sum(1 for p in _fz_life[:40] if p > 0)} winners · mean {sum(_fz_life[:40]) / 40:+.3f}% "
                        f"(keep read: mean > 0 after costs ∧ ≥ 12 winners)")
            if _fz_es == "FRENZY_LITE":   # 🪶 Oct-7 (243) declared exception: review at ≥ 40 fills on ≥ 15 days; avg < 0 at ≥ 20 → operator review (never auto-off)
                _lt_days = len({d.date() for (d,) in (await db.execute(select(Order.opened_at).where(and_(
                    Order.entry_strategy == _fz_es, Order.status == 'CLOSED', Order.is_paper == trading_engine.is_paper_mode,
                    Order.pnl_percentage.isnot(None))))).all() if d is not None})
                _lt_avg = (sum(_fz_life) / _fz_n) if _fz_n else None
                _fz_gate = (f"{'📋 REVIEW DUE' if (_fz_n >= 40 and _lt_days >= 15) else '⏳'} {_fz_n}/40 closed on {_lt_days}/15 days"
                            + (f" · avg {_lt_avg:+.3f}%" if _lt_avg is not None else "")
                            + (" · ⚠ avg < 0 at ≥ 20 fills → operator review" if (_fz_n >= 20 and _lt_avg is not None and _lt_avg < 0) else "")
                            + " (declared exception · no automatic off)")
            if _fz_es == "FRENZY_LONG":   # 🛑 (317) LONG −4 live: the frozen revert gate + the re-sizing read (display; operator acts)
                from services.frenzy import frenzy_long_stop4_gate as _l4g
                _l4r = (await db.execute(select(Order.opened_at, Order.pair, Order.pnl_percentage, Order.entry_frenzy_stop_pct, Order.touch3_at,
                                                Order.touch3_recovered_tp).where(and_(Order.entry_strategy == "FRENZY_LONG", Order.status == 'CLOSED',
                                                                                      Order.is_paper == trading_engine.is_paper_mode,
                                                                                      Order.pnl_percentage.isnot(None))))).all()
                _fz_gate += " · " + _l4g(_l4r)[1]
            if _fz_es == "FRENZY_LITE_RETRY":   # 🔁 (316) declared override: the frozen kill / first-read / main-read gates (display; operator switches)
                from services.frenzy import frenzy_lite_retry_gate as _lrg
                _lr_q = lambda _s: select(Order.opened_at, Order.pnl_percentage).where(and_(
                    Order.entry_strategy == _s, Order.status == 'CLOSED', Order.is_paper == trading_engine.is_paper_mode, Order.pnl_percentage.isnot(None)))
                _fz_gate = _lrg((await db.execute(_lr_q("FRENZY_LITE_RETRY"))).all(), (await db.execute(_lr_q("FRENZY_LITE"))).all())[1]
                _lrw = [getattr(o, 'entry_frenzy_retry_wait_min', None) for o in _fz_all if getattr(o, 'entry_frenzy_retry_wait_min', None) is not None]
                if _lrw:
                    _fz_gate += f" · avg wait {sum(_lrw) / len(_lrw):.1f} min after the green bar"
            if _fz_es == "FRENZY_WILLY_HT":   # 🎲¼ (341) alert-only gates: kill · first read · main read vs full-size WILLY (operator-closed fills out)
                from services.frenzy import frenzy_willy_ht_gate as _htg
                _ht_q = lambda _s: select(Order.opened_at, Order.pnl_percentage, Order.close_reason).where(and_(
                    Order.entry_strategy == _s, Order.status == 'CLOSED', Order.is_paper == trading_engine.is_paper_mode, Order.pnl_percentage.isnot(None)))
                _ht_bot = lambda rows: [(a, p) for a, p, r in rows if not str(r or '').upper().split(' ')[0] in ('MANUAL', 'EXTERNAL_CLOSE')
                                        and not str(r or '').upper().startswith('MANUAL_')]
                _fz_gate = _htg(_ht_bot((await db.execute(_ht_q("FRENZY_WILLY_HT"))).all()), _ht_bot((await db.execute(_ht_q("FRENZY_WILLY"))).all()))[1]
            if _fz_es == "FLATBASE_SHORT":   # 🩳 (348) alert-only gates (operator-closed fills out) + the observe-only shadow cohort (ledger)
                from services.flatbase import flatbase_gate as _fbg
                from services.flatbase import net_of_funding_pct as _fbn
                _fb_q = select(Order.opened_at, Order.pnl_percentage, Order.close_reason, Order.funding_fee_usd, Order.entry_price, Order.quantity,
                               Order.funding_in_pnl).where(and_(
                    Order.entry_strategy == "FLATBASE_SHORT", Order.status == 'CLOSED', Order.is_paper == trading_engine.is_paper_mode,
                    Order.pnl_percentage.isnot(None)))
                _fb_bot, _fb_unk = [], 0
                for a, p_, r, ff, ep_, q_, fip_ in (await db.execute(_fb_q)).all():
                    if str(r or '').upper().split(' ')[0] in ('MANUAL', 'EXTERNAL_CLOSE') or str(r or '').upper().startswith('MANUAL_'):
                        continue
                    _nv, _known = _fbn(p_, ff, ep_, q_, fip_)   # the gates read the short NET of funding (💸 539: never added twice)
                    _fb_unk += 0 if _known else 1
                    _fb_bot.append((a, _nv, r))
                _fz_gate = _fbg(_fb_bot)[1] + (f" · net of funding (funding unknown on {_fb_unk} fill(s) — paper / unread: pnl % only)" if _fb_unk
                                               else " · net of funding")
                try:
                    _fb_led = (await db.execute(select(FlatbaseEpisode.status, func.count(FlatbaseEpisode.id)).where(
                        FlatbaseEpisode.is_paper == trading_engine.is_paper_mode).group_by(FlatbaseEpisode.status))).all()
                    if _fb_led:
                        _fz_gate += " · episodes: " + " · ".join(f"{k} {v}" for k, v in sorted(_fb_led, key=lambda kv: -kv[1]))
                except Exception as _fbe:
                    logger.debug(f"[PERF] flatbase ledger tally skipped: {_fbe}")
            if _fz_es == "EXHAUSTION_SHORT":   # 🪫 (578) the frozen revert gate (re-priced with the modelled slippage; operator-closed out) + the journal tally
                from services.exhaustion import exhaustion_gate as _exg, exit_era_609 as _exera, entry_leg_slip as _exels   # 🔁 (609) the TP-7 era
                _ex_q = select(Order.opened_at, Order.pnl_percentage, Order.close_reason, Order.entry_exh_model_slip_pct,
                               Order.entry_exh_tp_pct, Order.entry_exh_atr_pct, Order.entry_depth_mode, Order.entry_depth_walk_pct).where(and_(
                    Order.entry_strategy == "EXHAUSTION_SHORT", Order.status == 'CLOSED', Order.is_paper == trading_engine.is_paper_mode,
                    Order.pnl_percentage.isnot(None), or_(Order.entry_exh_universe.is_(None), Order.entry_exh_universe != "WIDE")))   # 🌐 (585 I2) WIDE out
                # 🔁 (579 → 609) re-based on each exit change: only fills of the TP-7 era count (the scout's rule, services.exhaustion.exit_era_609)
                _ex_bot = [(a, p_, r, s_, _exels(s_, dm_, wk_)) for a, p_, r, s_, tp_, at_, dm_, wk_ in (await db.execute(_ex_q)).all()   # 📖📐 (584 I2)
                           if _exera(tp_, at_, a)   # 🔁 (609) stamp + the era's date floor
                           and not (str(r or '').upper().split(' ')[0] in ('MANUAL', 'EXTERNAL_CLOSE') or str(r or '').upper().startswith('MANUAL_'))]
                _fz_gate = _exg(_ex_bot)[1] + " · counts DL 609 (TP 7) exit-era fills only"
                try:
                    _ex_led = (await db.execute(select(func.coalesce(ExhaustionSignal.block, ExhaustionSignal.status), func.count(ExhaustionSignal.id)).where(
                        ExhaustionSignal.is_paper == trading_engine.is_paper_mode).group_by(func.coalesce(ExhaustionSignal.block, ExhaustionSignal.status)))).all()
                    if _ex_led:
                        _fz_gate += " · signals: " + " · ".join(f"{k} {v}" for k, v in sorted(_ex_led, key=lambda kv: -kv[1]))
                except Exception as _exe:
                    logger.debug(f"[PERF] exhaustion journal tally skipped: {_exe}")
                try:   # 🌐 (DECISION_LOG 585) the WIDE universe's frozen gate (scripts/scout_exh_wide_585.py's rule) + WIDE vs FRENZY rows below
                    from services.distribution import upper_bound_gate as _ubg
                    _wq = select(Order.opened_at, Order.pnl_percentage, Order.close_reason, Order.entry_exh_model_slip_pct, Order.entry_depth_mode,
                                 Order.entry_depth_walk_pct, Order.entry_exh_tp_pct, Order.entry_exh_atr_pct).where(and_(Order.entry_strategy == "EXHAUSTION_SHORT", Order.entry_exh_universe == "WIDE",
                                 Order.status == 'CLOSED', Order.is_paper == trading_engine.is_paper_mode, Order.pnl_percentage.isnot(None)))
                    from services.exhaustion import gate_net_pct as _gnp
                    _wf = [(a, _gnp(p_, r, s_, _exels(s_, dm_, wk_))) for a, p_, r, s_, dm_, wk_, tp_, at_ in (await db.execute(_wq)).all()
                           if _exera(tp_, at_, a)   # 🔁 (609) the WIDE gate re-based on the TP-7 era too (scout_exh_wide_585: the same rule)
                           and not (str(r or '').upper().split(' ')[0] in ('MANUAL', 'EXTERNAL_CLOSE') or str(r or '').upper().startswith('MANUAL_'))]
                    _fz_gate += " · 🌐 WIDE gate (DL 585) — running (the scout's frozen read decides): " + _ubg(_wf, "WIDE universe", "exhaustion_wide_enabled", 585)[1]
                except Exception as _wge:
                    logger.debug(f"[PERF] WIDE gate skipped: {_wge}")
            if _fz_es == "NOSPOT_SHORT":   # 🚫🔭 (727) the pre-committed revert alert (operator-closed out) + the journal tally
                from services.nospot import revert_gate as _nrg, gate_prefix as _ngp
                from services.exhaustion import gate_net_pct as _ngnp, entry_leg_slip as _nels
                # (727 review) NET of the modelled slippage like EXH's gate; OPEN rows read too — the counted prefix ends at the first open / unpriced fill
                _nsq = select(Order.status, Order.pnl_percentage, Order.close_reason, Order.entry_exh_model_slip_pct, Order.entry_depth_mode,
                              Order.entry_depth_walk_pct).where(and_(Order.entry_strategy == "NOSPOT_SHORT", Order.status.in_(("OPEN", "CLOSED")),
                              Order.is_paper == trading_engine.is_paper_mode)).order_by(Order.opened_at.asc())
                _fz_gate = _nrg(_ngp([(st_, (_ngnp(p_, r, s_, _nels(s_, dm_, wk_)) if p_ is not None else None)) for st_, p_, r, s_, dm_, wk_ in (await db.execute(_nsq)).all()
                                      if not (str(r or '').upper().split(' ')[0] in ('MANUAL', 'EXTERNAL_CLOSE') or str(r or '').upper().startswith('MANUAL_'))]))[1] + " · net of the modelled slippage"
                try:
                    from models import NospotSignal
                    _nl = (await db.execute(select(func.coalesce(NospotSignal.block, NospotSignal.status), func.count(NospotSignal.id)).where(
                        NospotSignal.is_paper == trading_engine.is_paper_mode).group_by(func.coalesce(NospotSignal.block, NospotSignal.status)))).all()
                    if _nl:
                        _fz_gate += " · signals: " + " · ".join(f"{k} {v}" for k, v in sorted(_nl, key=lambda kv: -kv[1]))
                except Exception as _nle:
                    logger.debug(f"[PERF] nospot journal tally skipped: {_nle}")
            if _fz_es == "ENCORE_LONG":   # 🔁💰 (677) the revert alert (operator-closed out) + the setup tally
                from services.encore import revert_gate as _erg
                _enq = select(Order.opened_at, Order.pnl_percentage, Order.close_reason).where(and_(Order.entry_strategy == "ENCORE_LONG", Order.status == 'CLOSED',
                              Order.is_paper == trading_engine.is_paper_mode, Order.pnl_percentage.isnot(None)))
                _fz_gate = _erg([(a, p_) for a, p_, r in (await db.execute(_enq)).all()
                                 if not (str(r or '').upper().split(' ')[0] in ('MANUAL', 'EXTERNAL_CLOSE') or str(r or '').upper().startswith('MANUAL_'))])[1]
                try:
                    from models import EncoreSetup
                    _el = (await db.execute(select(func.coalesce(EncoreSetup.block, EncoreSetup.status), func.count(EncoreSetup.id)).where(
                        EncoreSetup.is_paper == trading_engine.is_paper_mode).group_by(func.coalesce(EncoreSetup.block, EncoreSetup.status)))).all()
                    if _el:
                        _fz_gate += " · setups: " + " · ".join(f"{k} {v}" for k, v in sorted(_el, key=lambda kv: -kv[1]))
                except Exception as _ele:
                    logger.debug(f"[PERF] encore tally skipped: {_ele}")
            if _fz_es == "DISTRIBUTION_SHORT":   # 📉 (586) the frozen revert gate (re-priced with the modelled slippage; operator-closed out) + the journal tally
                from services.distribution import upper_bound_gate as _ubg
                from services.exhaustion import gate_net_pct as _gnp, entry_leg_slip as _dels
                _dq = select(Order.opened_at, Order.pnl_percentage, Order.close_reason, Order.entry_dist_model_slip_pct, Order.entry_depth_mode,
                             Order.entry_depth_walk_pct).where(and_(Order.entry_strategy == "DISTRIBUTION_SHORT", Order.status == 'CLOSED',
                             Order.is_paper == trading_engine.is_paper_mode, Order.pnl_percentage.isnot(None)))
                _df = [(a, _gnp(p_, r, s_, _dels(s_, dm_, wk_))) for a, p_, r, s_, dm_, wk_ in (await db.execute(_dq)).all()
                       if not (str(r or '').upper().split(' ')[0] in ('MANUAL', 'EXTERNAL_CLOSE') or str(r or '').upper().startswith('MANUAL_'))]
                _fz_gate = "running (the scout's frozen read decides): " + _ubg(_df, "DISTRIBUTION_SHORT", "distribution_short_enabled", 586)[1]
                try:
                    _dl = (await db.execute(select(func.coalesce(DistributionSignal.block, DistributionSignal.status), func.count(DistributionSignal.id)).where(
                        DistributionSignal.is_paper == trading_engine.is_paper_mode).group_by(func.coalesce(DistributionSignal.block, DistributionSignal.status)))).all()
                    if _dl:
                        _fz_gate += " · signals: " + " · ".join(f"{k} {v}" for k, v in sorted(_dl, key=lambda kv: -kv[1]))
                except Exception as _dle:
                    logger.debug(f"[PERF] distribution journal tally skipped: {_dle}")
            if _fz_es == "FRENZY_WILLY":   # 🎲 Oct-8 (251) declared exception: BOTH frozen reads (operator decides — never auto-off)
                # same cohort rule as the scout (services.frenzy.frenzy_willy_reads): EVERY lifetime WILLY fill of this mode, open ones included,
                # ordered by OPEN time. Floor: no FRENZY_WILLY fill can predate the "(DECISION_LOG 251)" commit, which is the scout's floor too.
                from services.frenzy import frenzy_willy_reads as _wrd, frenzy_willy_reads_text as _wrt, frenzy_willy_levels as _wlv
                _wf = (await db.execute(select(Order.opened_at, Order.pnl_percentage, Order.close_reason, Order.status).where(and_(
                    Order.entry_strategy == _fz_es, Order.status.in_(("OPEN", "CLOSED")), Order.is_paper == trading_engine.is_paper_mode))
                    .order_by(Order.opened_at.asc()))).all()
                _fz_gate = _wrt(_wrd([((a.isoformat() if a else ''), (p if st == 'CLOSED' else None), r) for a, p, r, st in _wf]),
                                _wlv(config.trading_config.thresholds)[2])
                _wwb = [getattr(o, 'entry_frenzy_willy_wait_bars', None) for o in _fz_all if getattr(o, 'entry_frenzy_willy_wait_bars', None) is not None]
                if _wwb:
                    _fz_gate += f" · avg wait {sum(_wwb) / len(_wwb):.1f} bars to the red candle"
                _fz_gate += " · same stop in paper and live (frenzy_willy_stop_pct)"
            frenzy_rows.append({"row": _fz_lbl + _fz_exit_label(_fz_es) + ")", **_fz_stats(_fz_all), "gate": _fz_gate})
            if _fz_es == "ENCORE_LONG" and _fz_all:   # 🔁💰 (677) HT sold at +6 vs HT's filters refused — judged apart
                frenzy_rows.append({"row": "  🔁 HT sold at +6", **_fz_stats([o for o in _fz_all if getattr(o, 'entry_enc_kind', None) == 'REAL']), "gate": ""})
                frenzy_rows.append({"row": "  🔁 refused by HT's filters", **_fz_stats([o for o in _fz_all if getattr(o, 'entry_enc_kind', None) == 'REFUSED']), "gate": ""})
            if _fz_es == "EXHAUSTION_SHORT" and _fz_all:   # 🌐 (DECISION_LOG 585) one line per universe (WIDE = the 15× / $5M detector; NULL = FRENZY)
                frenzy_rows.append({"row": "  🌐 universe FRENZY (20× / $20M)", **_fz_stats([o for o in _fz_all if (getattr(o, 'entry_exh_universe', None) or 'FRENZY') != 'WIDE']), "gate": ""})
                frenzy_rows.append({"row": "  🌐 universe WIDE (15× / $5M, DL 585)", **_fz_stats([o for o in _fz_all if getattr(o, 'entry_exh_universe', None) == 'WIDE']), "gate": ""})
            if _fz_es == "FLATBASE_SHORT" and _fz_all:   # (DECISION_LOG 419) one line per exit: the totals above mix +8 / −15 with today's exit (DL 408)
                _fb_new = [o for o in _fz_all if o.opened_at and o.opened_at >= FLATBASE_EXIT_408_AT]
                _fb_old = [o for o in _fz_all if o.closed_at and o.closed_at < FLATBASE_EXIT_408_AT]
                frenzy_rows.append({"row": f"  today's exit (opened ≥ {FLATBASE_EXIT_408_AT:%m-%d %H:%M} UTC)", **_fz_stats(_fb_new), "gate": ""})
                frenzy_rows.append({"row": "  older exit (+8 / −15, closed before the change)", **_fz_stats(_fb_old), "gate": ""})
                frenzy_rows.append({"row": "  open across the change (mixed)", **_fz_stats([o for o in _fz_all if o not in _fb_new and o not in _fb_old]), "gate": ""})
            if _fz_es == "FLATBASE_SHORT":   # 🩳 (348) the observe-only cohort (turnover ≤ 1 → no order): count + setups, priced by the scout from klines
                try:
                    _sh = (await db.execute(select(FlatbaseEpisode).where(and_(FlatbaseEpisode.is_paper == trading_engine.is_paper_mode,
                                                                               FlatbaseEpisode.status == "SHADOW")).order_by(FlatbaseEpisode.decided_at.desc()))).scalars().all()
                    frenzy_rows.append({"row": "  👁 observe-only (turnover ≤ 1 · no order)", "n": len(_sh), "wr": None, "avg_pct": None, "total_usd": 0.0,
                                        "avg_peak": None, "episodes": len(_sh),
                                        "gate": ((" · ".join(f"{e.pair} {e.entry_bar_at:%m-%d %H:%M} R {e.turnover:.2f}" for e in _sh[:8] if e.entry_bar_at and e.turnover is not None)
                                                  + " · priced by scripts/scout_flatbase_short.py (same exit) · compared with real after 30 fills")
                                                 if _sh else "none yet")})
                except Exception as _she:
                    logger.debug(f"[PERF] flatbase shadow rows skipped: {_she}")
            if _fz_es == "FRENZY_WILLY" and any(getattr(o, 'entry_frenzy_willy_trigger', None) == "B" for o in _fz_all):   # 🎲 (251) entry A (new flag) vs B (ON not taken): only when B has fills
                for _wt, _wl in (("A", "  A · new flag"), ("B", "  B · fresh ON bar FRENZY / WIDE / LITE did not take")):
                    frenzy_rows.append({"row": _wl, **_fz_stats([o for o in _fz_all if getattr(o, 'entry_frenzy_willy_trigger', None) == _wt]), "gate": ""})
            if _fz_es == "FRENZY_WILLY":   # 🔒 (251) the global hold's refusals (willy_hold_blocks) — priced by the scout ("cost of the hold")
                try:
                    _hb = (await db.execute(select(WillyHoldBlock.sleeve, WillyHoldBlock.repeats, WillyHoldBlock.willy_order_id, WillyHoldBlock.first_at)
                                            .where(WillyHoldBlock.is_paper == trading_engine.is_paper_mode))).all()
                    _hs = {}
                    for _sl, _rp, _wid, _ in _hb:
                        _hs.setdefault(_sl or '?', [0, 0]); _hs[_sl or '?'][0] += 1; _hs[_sl or '?'][1] += int(_rp or 1)
                    if _hb: frenzy_rows.append({"row": "  🔒 WILLY hold (lifetime) — automated setups refused while a WILLY was open", "n": len(_hb), "wr": None,
                                        "avg_pct": None, "total_usd": 0.0, "avg_peak": None, "episodes": len({w for _, _, w, _ in _hb}),
                                        "gate": ((" · ".join(f"{k} {v[0]} ({v[1]} tries)" for k, v in sorted(_hs.items(), key=lambda kv: -kv[1][0]))
                                                  + f" · {len({f.date() for _, _, _, f in _hb if f})} days · Epis = WILLY holds · $ priced by the scout (cost of the hold)")
                                                 if _hb else "none refused yet")})
                except Exception as _hbe:
                    logger.debug(f"[PERF] willy hold rows skipped: {_hbe}")
            if _fz_es == "FRENZY_LONG" and _fz_all:   # 💪 Oct-4 (197): sized-up (ADX rising ∧ +DI above −DI) vs normal — the revert gate's two cohorts
                _fz_strong = lambda o: ((getattr(o, 'entry_frenzy_adx_delta', None) or 0) > 0 and (getattr(o, 'entry_frenzy_di_spread', None) or 0) > 0)
                _fs = [o for o in _fz_all if _fz_strong(o)]; _fn = [o for o in _fz_all if not _fz_strong(o)]
                _s10 = sorted(_fs, key=lambda o: o.opened_at)[:10]
                _sz_on = float(getattr(config.trading_config.thresholds, 'frenzy_long_lev_mult_strong', 0) or 0) > 0   # strong bump off since DL 280
                _gate197 = ("" if not _sz_on else f"⏳ {len(_s10)}/10 sized-up closed" if len(_s10) < 10 else
                            f"📋 REVERT CHECK — first 10 sized-up avg {sum(o.pnl_percentage or 0 for o in _s10) / 10:+.3f}% vs normal "
                            f"{(sum(o.pnl_percentage or 0 for o in _fn) / len(_fn)) if _fn else 0:+.3f}% (revert if below normal or below 0)")
                frenzy_rows.append({"row": "  💪 strong signal: ADX rising ∧ +DI above −DI" + (" (lev ×frenzy_long_lev_mult_strong)" if _sz_on else " (same size)"), **_fz_stats(_fs), "gate": _gate197})
                frenzy_rows.append({"row": "  normal size" if _sz_on else "  other", **_fz_stats(_fn), "gate": ""})
            for _tl in (3, 2):   # 🛑👁 (317) observe-only touch snapshots: touched −N → recovered to the TP vs went deeper (both exports via frenzy_rows)
                _tg = [o for o in _fz_all if getattr(o, f'touch{_tl}_at', None) is not None]
                if _tg:
                    _rc = [o for o in _tg if getattr(o, f'touch{_tl}_recovered_tp', None) is True]
                    _avg = lambda xs: (sum(xs) / len(xs)) if xs else None
                    _tm = _avg([getattr(o, f'touch{_tl}_min', None) for o in _tg if getattr(o, f'touch{_tl}_min', None) is not None])
                    _te = _avg([getattr(o, f'touch{_tl}_vs_ema50_pct', None) for o in _tg if getattr(o, f'touch{_tl}_vs_ema50_pct', None) is not None])
                    _tb = _avg([getattr(o, f'touch{_tl}_btc_since_entry_pct', None) for o in _tg if getattr(o, f'touch{_tl}_btc_since_entry_pct', None) is not None])
                    frenzy_rows.append({"row": f"  👁 touched −{_tl}% (first touch snapshot)", **_fz_stats(_tg),
                                        "gate": (f"recovered to TP {len(_rc)}/{len(_tg)}"
                                                 + (f" · avg {_tm:.1f} min to touch" if _tm is not None else "")
                                                 + (f" · vs EMA50 {_te:+.2f}%" if _te is not None else "")
                                                 + (f" · BTC since entry {_tb:+.2f}%" if _tb is not None else "") + " · observe only (DL 317)")})
            if _fz_all:
                _by_r = {}
                for o in _fz_all:
                    _by_r.setdefault(o.close_reason or "?", []).append(o)
                for _r in sorted(_by_r):
                    frenzy_rows.append({"row": f"  {_r}", **_fz_stats(_by_r[_r]), "gate": ""})
                _by_e = {}
                for o in _fz_all:
                    _k = getattr(o, 'entry_frenzy_spike_at', None)
                    _by_e.setdefault((o.pair, _k.strftime('%m-%d %H:%M') if _k else '?'), []).append(o)
                for _e in sorted(_by_e, key=lambda k: k[1], reverse=True)[:12]:
                    frenzy_rows.append({"row": f"  {_e[0]} · spike {_e[1]} UTC", **_fz_stats(_by_e[_e]), "gate": "", "coin": _fz_es})   # coin: collapsed on the dashboard, printed in the text reports
        # 🎯 (DECISION_LOG 301) LITE C tally: closed FRENZY_LITE fills split by Order.lite_c_zone (stamped at entry) — zone (normal LITE TP) ·
        # outside (LITE C TP, missing readings included) · no stamp (pre-301). N · WR · Σ P&L % · avg P&L % · $ · the stored TP(s) used.
        # The view follows the dashboard filter like the FRENZY rows; the "lifetime" note reads every closed LITE fill of this mode.
        try:
            _lc_th = config.trading_config.thresholds
            for _lc_es, _lc_pre in (("FRENZY_LITE", ""), ("FRENZY_LITE_RETRY", "RETRY · ")):   # 🔁 (316) the retry's own LITE C rows (same TP rule, own stamps)
                _lc_all = [o for o in orders if (o.entry_strategy or '') == _lc_es and o.pnl_percentage is not None]
                _lc_life = (await db.execute(select(Order.lite_c_zone, Order.pnl_percentage).where(and_(
                    Order.entry_strategy == _lc_es, Order.status == 'CLOSED', Order.is_paper == trading_engine.is_paper_mode,
                    Order.pnl_percentage.isnot(None), Order.lite_c_zone.isnot(None))))).all()
                for _lz, _lbl in ((True, f"ZONE · vol ≥ {getattr(_lc_th, 'frenzy_lite_c_vol_mult', 20)}× ∧ BTC 1h slope > {getattr(_lc_th, 'frenzy_lite_c_btc_slope_min', 0.0)}% → LITE TP"),
                                  (False, ("outside (missing readings included) → LITE C TP" if getattr(_lc_th, 'frenzy_lite_c_enabled', False) else "outside → LITE TP since the revert (DL 420); older fills ran the LITE C TP")),
                                  (None, "no LITE C stamp (opened before DECISION_LOG 301)")):
                    _g = [o for o in _lc_all if getattr(o, 'lite_c_zone', None) is _lz]
                    if _lz is None and not _g:
                        continue
                    if _lc_pre and not _g and not [1 for z, _ in _lc_life if z is _lz]:
                        continue   # 🔁 no retry fill in this cell yet: no empty RETRY row
                    _lbl = _lc_pre + _lbl
                    _n = len(_g)
                    _ps = [float(o.pnl_percentage or 0) for o in _g]
                    _tps = sorted({float(o.frenzy_lite_tp_used) for o in _g if getattr(o, 'frenzy_lite_tp_used', None) is not None})
                    _lf = [float(p) for z, p in _lc_life if z is _lz] if _lz is not None else []
                    lite_c_rows.append({"row": _lbl, "n": _n, "wr": (round(100.0 * sum(1 for p in _ps if p > 0) / _n, 1) if _n else None),
                                        "sum_pct": round(sum(_ps), 3), "avg_pct": (round(sum(_ps) / _n, 3) if _n else None),
                                        "total_usd": round(sum(float(o.pnl or 0) for o in _g), 2),
                                        "tp_used": (" / ".join(f"+{t:g}" for t in _tps) + (" / config" if any(getattr(o, 'frenzy_lite_tp_used', None) is None for o in _g) else "") if _tps else ("config" if _n else "")),
                                        "note": (f"lifetime {len(_lf)} closed · Σ {sum(_lf):+.2f}%" if _lz is not None else "")})
        except Exception as _lc_err:
            logger.warning(f"[PERF] LITE C tally skipped: {_lc_err!r}")
            lite_c_rows = []
        # ⏪ Oct-6 (DECISION_LOG 235): the CATCH-UP cohort — FRENZY_LONG + WIDE fills whose fresh ON bar no pass judged (entry_frenzy_catchup),
        # with the average bars-late / price move stamps; the pre-registered gate is read on the LIFETIME closed catch-up fills.
        _cu_rows = [o for o in orders if (o.entry_strategy or '') in ("FRENZY_LONG", "FRENZY_WIDE") and getattr(o, 'entry_frenzy_catchup', None)
                    and o.pnl_percentage is not None]
        _cu_life = (await db.execute(select(Order.pnl_percentage, Order.entry_frenzy_catchup_bars).where(and_(
            Order.entry_strategy.in_(("FRENZY_LONG", "FRENZY_WIDE")), Order.entry_frenzy_catchup.is_(True), Order.status == 'CLOSED',
            Order.is_paper == trading_engine.is_paper_mode, Order.pnl_percentage.isnot(None))).order_by(Order.closed_at.asc()))).all()
        _cu_avg = lambda xs: (sum(xs) / len(xs)) if xs else None
        _cu_b = _cu_avg([o.entry_frenzy_catchup_bars for o in _cu_rows if getattr(o, 'entry_frenzy_catchup_bars', None) is not None])
        _cu_m = _cu_avg([o.entry_frenzy_catchup_move_pct for o in _cu_rows if getattr(o, 'entry_frenzy_catchup_move_pct', None) is not None])
        _cu_n = len(_cu_life)
        if _cu_n < 20:
            _cu_gate = f"⏳ {_cu_n}/20 closed — review at 20"
        else:
            _cu20 = _cu_life[:20]; _k3 = [float(p) for p, b in _cu20 if b is not None and b >= 3]
            _cu_gate = (f"📋 REVIEW DUE — first 20: all {sum(float(p) for p, _ in _cu20) / 20:+.3f}% · bars ≥ 3 "
                        f"{(sum(_k3) / len(_k3)) if _k3 else 0:+.3f}% (N {len(_k3)}) — bars≥3 avg ≤ 0 → max bars 2 · all avg < 0 → 0")
        if _cu_rows or _cu_life: frenzy_rows.append({"row": "⏪ recuperados (catch-up) — fills on an ON bar no pass judged (pause / restart)", **_fz_stats(_cu_rows),
                            "gate": (f"avg bars late {_cu_b:.1f} · avg move {_cu_m:+.2f}% vs the ON close · " if _cu_rows and _cu_b is not None and _cu_m is not None else "") + _cu_gate})
    except Exception as _fz_tbl_err:
        logger.debug(f"[PERF] frenzy table skipped: {_fz_tbl_err}")

    # 📖📊 (DECISION_LOG 584, operator) CAPACITY AT ENTRY — per sleeve (UI table + both text exports, depthCapacityReportLines). Skips are
    # counted from the VIEW's window start (all records without a window), never from the first guarded fill (584 review). Never raises.
    _dc_since = None
    try:
        if from_date and to_date:
            _dc_since = datetime.strptime(from_date, "%Y-%m-%d")
        elif window_hours and window_hours > 0:
            _dc_since = datetime.utcnow() - timedelta(hours=window_hours)
    except Exception:
        _dc_since = None
    depth_capacity_rows = await _depth_capacity_rows(db, orders, _dc_since, trading_engine.is_paper_mode)

    # Stop Loss Deep Dive + Winning Trades Drawdown
    stop_loss_deep_dive = {"total_sl_trades": 0, "be_was_active": {"count": 0}, "positive_no_be": {"count": 0}, "never_positive": {"count": 0}, "avg_peak_all_sl": 0}
    winning_trades_drawdown = []
    never_positive_trades = []
    try:
        def _price_drop_pct_sl(o):
            if o.direction == "LONG" and o.high_price_since_entry and o.exit_price and o.high_price_since_entry > 0:
                return (o.high_price_since_entry - o.exit_price) / o.high_price_since_entry * 100
            elif o.direction == "SHORT" and o.low_price_since_entry and o.exit_price and o.low_price_since_entry > 0:
                return (o.exit_price - o.low_price_since_entry) / o.low_price_since_entry * 100
            return 0

        tc = config.trading_config
        # Close-reason prefixes that represent losing exits for the SL Deep Dive.
        # The outer `pnl <= 0` filter ensures only losers are counted, so adding
        # reasons that can close in profit (TRAILING_STOP, FL_RECOVERED) is safe —
        # those trades are filtered by pnl anyway. We include both the direct and
        # FL_-prefixed variants of each reason. Reasons without a non-FL variant
        # (DEEP_STOP, EMERGENCY_SL, NO_EXPANSION) are covered by the FL_ branch;
        # the direct branch is a harmless no-op for those.
        _sl_reason_prefixes = [
            "STOP_LOSS", "MOMENTUM_EXIT", "PNL_TRAILING", "SLOPE_EXIT",
            "SIGNAL_LOST", "BREAKEVEN_EXIT",
            "DEEP_STOP",          # FL_DEEP_STOP at -1% — modern stop-loss for flagged trades
            "EMERGENCY_SL",       # FL1 WIDE_SL backstop at -1.2%
            "BACKSTOP_STOP",      # Aug-11 🛡 resting exchange-side stop fired (bot was down/blind)
            "RSI_MOMENTUM_EXIT",  # RSI faded, trade cut on losing side
            "NO_EXPANSION",       # Trade timed out without profit expansion
            "REGIME_CHANGE",      # BTC regime flipped against the trade
            "MAX_HOLD_TIME",      # Hit max duration (losing side only via pnl<=0 filter)
            # May 8: added EMA13_CROSS_EXIT and EMA_STACK_CROSS_EXIT — these became
            # the dominant losing-exit mechanism but were missing from this whitelist,
            # leaving Stop Loss Deep Dive structurally blank when most losers cut via
            # EMA13 cross before hitting -0.9% SL.
            "EMA13_CROSS_EXIT",
            "EMA_STACK_CROSS_EXIT",
        ]
        _cr_match = lambda cr: cr.startswith(("RH_HARD_STOP", "RH_PREMISE_EXIT", "RH_TIME_EXIT")) or any(cr.startswith(p) or cr.startswith(f"FL_{p}") or cr.startswith(f"FLIP_{p}") or cr.startswith(f"BR_{p}") or cr.startswith(f"RH_{p}") for p in _sl_reason_prefixes)  # Aug 21 gate 57: BR_-prefixed sleeve stops ride the deep dive
        sl_orders = [o for o in orders if o.close_reason and (o.pnl or 0) <= 0 and _cr_match(o.close_reason)]
        
        be_active_trades = []
        positive_no_be_trades = []
        never_positive_trades = []
        
        for o in sl_orders:
            conf = o.confidence or "LOW"
            conf_config = tc.confidence_levels.get(conf, tc.confidence_levels.get("LOW"))
            trigger = conf_config.be_level1_trigger
            peak = o.peak_pnl or 0
            
            if peak >= trigger:
                be_active_trades.append(o)
            elif peak > 0:
                positive_no_be_trades.append(o)
            else:
                never_positive_trades.append(o)
        
        def _sl_group_stats(group_orders):
            count = len(group_orders)
            empty = {
                "count": 0, "avg_peak_pnl": 0, "avg_trough_pnl": 0, "worst_trough_pnl": 0,
                "avg_close_pnl": 0, "total_pnl_usd": 0,
                "by_confidence": {}, "by_direction": {"LONG": 0, "SHORT": 0},
                "avg_entry_gap": None, "avg_entry_rsi": None, "avg_price_drop": 0,
                "avg_duration": "00:00:00",
                "signal_active": 0, "signal_inactive": 0
            }
            if count == 0:
                return empty
            avg_peak = sum(o.peak_pnl or 0 for o in group_orders) / count
            troughs = [o.trough_pnl or 0 for o in group_orders]
            avg_trough = sum(troughs) / count
            worst_trough = min(troughs)
            avg_close = sum(o.pnl_percentage or 0 for o in group_orders) / count
            total_pnl = sum(o.pnl or 0 for o in group_orders)
            drops = [_price_drop_pct_sl(o) for o in group_orders]
            avg_drop = sum(drops) / count
            by_conf = {}
            for o in group_orders:
                c = o.confidence or "LOW"
                by_conf[c] = by_conf.get(c, 0) + 1
            by_dir = {"LONG": 0, "SHORT": 0}
            for o in group_orders:
                d = o.direction or "LONG"
                by_dir[d] = by_dir.get(d, 0) + 1
            gaps = [o.entry_gap for o in group_orders if o.entry_gap is not None]
            rsis = [o.entry_rsi for o in group_orders if o.entry_rsi is not None]
            sig_active = sum(1 for o in group_orders if o.signal_active_at_close is True)
            sig_inactive = sum(1 for o in group_orders if o.signal_active_at_close is False)
            # May 17: post-arm minimum P&L (BE-floor counterfactual)
            post_arm_mins = [getattr(o, 'post_arm_min_pnl_pct', None) for o in group_orders if getattr(o, 'post_arm_min_pnl_pct', None) is not None]
            # May 22: ATR aggregation for sl_atr_multiplier diagnostic.
            atrs_sl = [o.entry_atr_pct for o in group_orders if o.entry_atr_pct is not None and o.entry_atr_pct > 0]
            avg_atr_sl = sum(atrs_sl) / len(atrs_sl) if atrs_sl else None
            atr_sl_15x_sl = -(avg_atr_sl * 1.5) if avg_atr_sl is not None else None
            return {
                "count": count,
                "avg_peak_pnl": round(avg_peak, 4),
                "avg_trough_pnl": round(avg_trough, 4),
                "worst_trough_pnl": round(worst_trough, 4),
                "avg_close_pnl": round(avg_close, 4),
                "total_pnl_usd": round(total_pnl, 2),
                "by_confidence": by_conf,
                "by_direction": by_dir,
                "avg_entry_gap": round(sum(gaps) / len(gaps), 2) if gaps else None,
                "avg_entry_rsi": round(sum(rsis) / len(rsis), 1) if rsis else None,
                "avg_price_drop": round(avg_drop, 4),
                "avg_duration": calc_avg_duration(group_orders),
                "signal_active": sig_active,
                "signal_inactive": sig_inactive,
                "avg_post_arm_min_pct": round(sum(post_arm_mins) / len(post_arm_mins), 4) if post_arm_mins else None,
                "post_arm_min_n": len(post_arm_mins),
                "avg_atr_pct": round(avg_atr_sl, 4) if avg_atr_sl is not None else None,
                "atr_sl_15x": round(atr_sl_15x_sl, 4) if atr_sl_15x_sl is not None else None,
            }
        
        all_sl_by_conf = {}
        for o in sl_orders:
            c = o.confidence or "LOW"
            all_sl_by_conf[c] = all_sl_by_conf.get(c, 0) + 1
        all_sl_by_dir = {"LONG": 0, "SHORT": 0}
        for o in sl_orders:
            d = o.direction or "LONG"
            all_sl_by_dir[d] = all_sl_by_dir.get(d, 0) + 1
        all_sl_gaps = [o.entry_gap for o in sl_orders if o.entry_gap is not None]
        all_sl_rsis = [o.entry_rsi for o in sl_orders if o.entry_rsi is not None]
        all_sl_drops = [_price_drop_pct_sl(o) for o in sl_orders]
        all_sl_count = len(sl_orders)

        stop_loss_deep_dive = {
            "total_sl_trades": all_sl_count,
            "be_was_active": _sl_group_stats(be_active_trades),
            "positive_no_be": _sl_group_stats(positive_no_be_trades),
            "never_positive": _sl_group_stats(never_positive_trades),
            "avg_peak_all_sl": round(sum(o.peak_pnl or 0 for o in sl_orders) / all_sl_count, 4) if sl_orders else 0,
            "all_avg_trough_pnl": round(sum(o.trough_pnl or 0 for o in sl_orders) / all_sl_count, 4) if sl_orders else 0,
            "all_worst_trough_pnl": round(min((o.trough_pnl or 0) for o in sl_orders), 4) if sl_orders else 0,
            "all_avg_close_pnl": round(sum(o.pnl_percentage or 0 for o in sl_orders) / all_sl_count, 4) if sl_orders else 0,
            "all_avg_price_drop": round(sum(all_sl_drops) / all_sl_count, 4) if sl_orders else 0,
            # Aug-4 fix: the two amber ATR columns were missing from the All row's payload,
            # shifting every cell after Post-Arm two columns left in the UI table.
            "all_avg_atr_pct": (lambda _a: round(sum(_a) / len(_a), 4) if _a else None)([o.entry_atr_pct for o in sl_orders if o.entry_atr_pct is not None]),
            "all_atr_sl_15x": (lambda _a: round(-(sum(_a) / len(_a)) * 1.5, 4) if _a else None)([o.entry_atr_pct for o in sl_orders if o.entry_atr_pct is not None]),
            "all_total_pnl_usd": round(sum(o.pnl or 0 for o in sl_orders), 2),
            "all_by_confidence": all_sl_by_conf,
            "all_by_direction": all_sl_by_dir,
            "all_avg_entry_gap": round(sum(all_sl_gaps) / len(all_sl_gaps), 2) if all_sl_gaps else None,
            "all_avg_entry_rsi": round(sum(all_sl_rsis) / len(all_sl_rsis), 1) if all_sl_rsis else None,
            "all_avg_duration": calc_avg_duration(sl_orders),
            "all_signal_active": sum(1 for o in sl_orders if o.signal_active_at_close is True),
            "all_signal_inactive": sum(1 for o in sl_orders if o.signal_active_at_close is False),
            # May 18: post-arm-min aggregate for BE-floor counterfactual context
            "all_avg_post_arm_min_pct": round(sum(p for p in (getattr(o, 'post_arm_min_pnl_pct', None) for o in sl_orders) if p is not None) / max(1, sum(1 for o in sl_orders if getattr(o, 'post_arm_min_pnl_pct', None) is not None)), 4) if any(getattr(o, 'post_arm_min_pnl_pct', None) is not None for o in sl_orders) else None,
            "all_post_arm_min_n": sum(1 for o in sl_orders if getattr(o, 'post_arm_min_pnl_pct', None) is not None),
        }
        
        winning_orders = [o for o in orders if o.pnl and o.pnl > 0]
        win_by_reason = {}
        for o in winning_orders:
            reason = o.close_reason or "UNKNOWN"
            if reason not in win_by_reason:
                win_by_reason[reason] = []
            win_by_reason[reason].append(o)
        
        for reason, group in sorted(win_by_reason.items()):
            count = len(group)
            troughs = [o.trough_pnl or 0 for o in group]
            avg_trough = sum(troughs) / count
            worst_trough = min(troughs)
            peaks = [o.peak_pnl or 0 for o in group]
            avg_peak = sum(peaks) / count
            avg_close_pnl = sum(o.pnl_percentage or 0 for o in group) / count
            total_pnl_usd = sum(o.pnl or 0 for o in group)
            by_dir = {"LONG": 0, "SHORT": 0}
            for o in group:
                by_dir[o.direction or "LONG"] += 1
            by_conf = {}
            for o in group:
                c = o.confidence or "LOW"
                by_conf[c] = by_conf.get(c, 0) + 1
            drops = [_price_drop_pct_sl(o) for o in group]
            avg_drop = sum(drops) / count
            gaps = [o.entry_gap for o in group if o.entry_gap is not None]
            rsis = [o.entry_rsi for o in group if o.entry_rsi is not None]
            sig_active = sum(1 for o in group if o.signal_active_at_close is True)
            sig_inactive = sum(1 for o in group if o.signal_active_at_close is False)
            post_exit_peaks = [o.post_exit_peak_pnl for o in group if o.post_exit_peak_pnl is not None]
            post_exit_troughs = [o.post_exit_trough_pnl for o in group if o.post_exit_trough_pnl is not None]
            # May 17: post-arm minimum (BE-floor counterfactual)
            post_arm_mins = [getattr(o, 'post_arm_min_pnl_pct', None) for o in group if getattr(o, 'post_arm_min_pnl_pct', None) is not None]
            winning_trades_drawdown.append({
                "close_reason": reason,
                "count": count,
                "by_direction": by_dir,
                "by_confidence": by_conf,
                "avg_entry_gap": round(sum(gaps) / len(gaps), 2) if gaps else None,
                "avg_entry_rsi": round(sum(rsis) / len(rsis), 1) if rsis else None,
                "avg_trough_pnl": round(avg_trough, 4),
                "worst_trough_pnl": round(worst_trough, 4),
                "avg_peak_pnl": round(avg_peak, 4),
                "avg_close_pnl": round(avg_close_pnl, 4),
                "total_pnl_usd": round(total_pnl_usd, 2),
                "avg_price_drop": round(avg_drop, 4),
                "avg_duration": calc_avg_duration(group),
                "signal_active": sig_active,
                "signal_inactive": sig_inactive,
                "avg_post_exit_peak_pnl": round(sum(post_exit_peaks) / len(post_exit_peaks), 4) if post_exit_peaks else None,
                "avg_post_exit_trough_pnl": round(sum(post_exit_troughs) / len(post_exit_troughs), 4) if post_exit_troughs else None,
                "avg_post_arm_min_pct": round(sum(post_arm_mins) / len(post_arm_mins), 4) if post_arm_mins else None,
                "post_arm_min_n": len(post_arm_mins),
            })
    except Exception as e:
        logger.error(f"[PERF] Error computing SL deep dive / winning drawdown: {e}\n{traceback.format_exc()}")

    # Trough Recovery Analysis: cumulative — for each depth, how many trades dipped that far and recovered?
    trough_recovery = []
    try:
        trough_levels = [-0.05, -0.10, -0.15, -0.20, -0.25, -0.30, -0.40, -0.50]
        for level in trough_levels:
            reached = [o for o in orders if (o.trough_pnl or 0) <= level]
            count = len(reached)
            if count == 0:
                continue
            recovered = [o for o in reached if (o.pnl or 0) > 0]
            rec_count = len(recovered)
            avg_final_pct = sum(o.pnl_percentage or 0 for o in reached) / count
            avg_final_usd = sum(o.pnl or 0 for o in reached) / count
            sig_active = sum(1 for o in reached if o.signal_active_at_close is True)
            sig_inactive = sum(1 for o in reached if o.signal_active_at_close is False)
            by_dir = {"LONG": 0, "SHORT": 0}
            for o in reached:
                by_dir[o.direction or "LONG"] += 1
            reason_counts = {}
            for o in reached:
                r = (o.close_reason or "UNKNOWN").split(" L")[0]
                reason_counts[r] = reason_counts.get(r, 0) + 1
            top_reason = max(reason_counts, key=reason_counts.get) if reason_counts else "-"
            top_reason_n = reason_counts.get(top_reason, 0)
            trough_recovery.append({
                "level": level,
                "count": count,
                "recovered": rec_count,
                "recovery_pct": round(rec_count / count * 100, 1),
                "avg_final_pct": round(avg_final_pct, 4),
                "avg_final_usd": round(avg_final_usd, 2),
                "signal_active_pct": round(sig_active / count * 100, 1) if count > 0 else 0,
                "by_direction": by_dir,
                "top_reason": f"{top_reason} ({top_reason_n})",
                "avg_duration": calc_avg_duration(reached)
            })
    except Exception as e:
        logger.error(f"[PERF] Error computing trough recovery: {e}\n{traceback.format_exc()}")

    rsi_adx_crosstab = []
    try:
        ct_rsi_ranges = [
            ("20-30", 20, 30), ("30-35", 30, 35), ("35-40", 35, 40),
            ("40-45", 40, 45), ("45-50", 45, 50), ("50-55", 50, 55),
            ("55-60", 55, 60), ("60-65", 60, 65), ("65-70", 65, 70), ("70-80", 70, 80),
        ]
        ct_adx_ranges = [
            ("15-18", 15, 18), ("18-22", 18, 22), ("22-25", 22, 25),
            ("25-28", 25, 28), ("28-30", 28, 30), ("30-33", 30, 33), ("33-35", 33, 35), ("35+", 35, 999),
        ]
        ct_orders = [o for o in _ind_orders if o.entry_rsi is not None and o.entry_adx is not None]
        for direction in ["LONG", "SHORT"]:
            dir_ct = [o for o in ct_orders if (o.direction or "LONG") == direction]
            for rsi_name, rsi_lo, rsi_hi in ct_rsi_ranges:
                for adx_name, adx_lo, adx_hi in ct_adx_ranges:
                    bucket = [o for o in dir_ct if rsi_lo <= o.entry_rsi < rsi_hi and adx_lo <= o.entry_adx < adx_hi]
                    if not bucket:
                        continue
                    ct_count = len(bucket)
                    ct_wins = sum(1 for o in bucket if (o.pnl or 0) > 0)
                    ct_pnl = sum(o.pnl or 0 for o in bucket)
                    ct_pnl_pct = sum(o.pnl_percentage or 0 for o in bucket)
                    # May 2: Never Positive count per cell — distinguishes
                    # bad-entry cells (high NP%) from bad-exit cells (low NP%, lots of losers).
                    ct_never_positive = sum(1 for o in bucket if (o.peak_pnl or 0) <= 0)
                    rsi_adx_crosstab.append({
                        "direction": direction,
                        "rsi_range": rsi_name,
                        "adx_range": adx_name,
                        "trades": ct_count,
                        "win_rate": round(ct_wins / ct_count * 100, 1),
                        "total_pnl": round(ct_pnl, 2),
                        "avg_pnl": round(ct_pnl / ct_count, 2),
                        "avg_pnl_pct": round(ct_pnl_pct / ct_count, 4),
                        "never_positive": ct_never_positive,
                        "never_positive_pct": round(ct_never_positive / ct_count * 100, 1) if ct_count else 0,
                    })
    except Exception as e:
        logger.error(f"[PERF] Error computing RSI x ADX cross-tab: {e}\n{traceback.format_exc()}")

    never_positive_deep_dive = []
    try:
        np_trades = never_positive_trades
        if np_trades:
            def _np_bucket_stats(bucket_orders, label, dimension_value, direction=None, total_in_range=0):
                count = len(bucket_orders)
                if count == 0:
                    return None
                total_pnl = sum(o.pnl or 0 for o in bucket_orders)
                avg_close = sum(o.pnl_percentage or 0 for o in bucket_orders) / count
                gaps = [o.entry_gap for o in bucket_orders if o.entry_gap is not None]
                gaps58 = [o.entry_ema_gap_5_8 for o in bucket_orders if o.entry_ema_gap_5_8 is not None]
                gaps813 = [getattr(o, 'entry_ema_gap_8_13', None) for o in bucket_orders if getattr(o, 'entry_ema_gap_8_13', None) is not None]
                rsis = [o.entry_rsi for o in bucket_orders if o.entry_rsi is not None]
                adxs = [o.entry_adx for o in bucket_orders if o.entry_adx is not None]
                by_conf = {}
                for o in bucket_orders:
                    c = o.confidence or "LOW"
                    by_conf[c] = by_conf.get(c, 0) + 1
                by_reason = {}
                for o in bucket_orders:
                    r = (o.close_reason or "UNKNOWN").split(" L")[0]
                    by_reason[r] = by_reason.get(r, 0) + 1
                sig_active = sum(1 for o in bucket_orders if o.signal_active_at_close is True)
                sig_inactive = sum(1 for o in bucket_orders if o.signal_active_at_close is False)
                pct = round(count / total_in_range * 100, 1) if total_in_range > 0 else 0
                return {
                    "dimension": label,
                    "value": dimension_value,
                    "direction": direction,
                    "count": count,
                    "total_in_range": total_in_range,
                    "pct_of_total": pct,
                    "avg_close_pnl": round(avg_close, 4),
                    "total_pnl_usd": round(total_pnl, 2),
                    "avg_pnl_usd": round(total_pnl / count, 2),
                    "avg_entry_gap": round(sum(gaps) / len(gaps), 4) if gaps else None,
                    "avg_entry_gap58": round(sum(gaps58) / len(gaps58), 4) if gaps58 else None,
                    "avg_entry_gap813": round(sum(gaps813) / len(gaps813), 4) if gaps813 else None,
                    "avg_entry_rsi": round(sum(rsis) / len(rsis), 1) if rsis else None,
                    "avg_entry_adx": round(sum(adxs) / len(adxs), 1) if adxs else None,
                    "by_confidence": by_conf,
                    "by_close_reason": by_reason,
                    "signal_active": sig_active,
                    "signal_inactive": sig_inactive,
                    "avg_duration": calc_avg_duration(bucket_orders)
                }

            for direction in ["LONG", "SHORT"]:
                dir_trades = [o for o in np_trades if (o.direction or "LONG") == direction]
                all_dir = len([o for o in orders if (o.direction or "LONG") == direction])
                row = _np_bucket_stats(dir_trades, "Direction", direction, direction, all_dir)
                if row:
                    never_positive_deep_dive.append(row)

            for conf in ["VERY_STRONG", "STRONG_BUY"]:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_trades if (o.confidence or "LOW") == conf and (o.direction or "LONG") == direction]
                    all_in = len([o for o in orders if (o.confidence or "LOW") == conf and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "Confidence", conf, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            np_adx_ranges = [("15-18", 15, 18), ("18-22", 18, 22), ("22-25", 22, 25), ("25-28", 25, 28), ("28-30", 28, 30), ("30-33", 30, 33), ("33-35", 33, 35), ("35+", 35, 999)]
            np_adx_trades = [o for o in np_trades if o.entry_adx is not None]
            all_adx_trades = [o for o in _ind_orders if o.entry_adx is not None]
            for rng, lo, hi in np_adx_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_adx_trades if lo <= o.entry_adx < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_adx_trades if lo <= o.entry_adx < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "ADX", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # Entry Extension / Late Entry Risk (May 13 PM) — direction-aware buckets.
            # extension = entry_dist_from_ema13_pct for LONG, -entry_dist_from_ema13_pct for SHORT
            # so "positive extension = late within the move" for both sides.
            np_ext_ranges = [
                ("< -0.20%", -99, -0.20),
                ("-0.20 to -0.10%", -0.20, -0.10),
                ("-0.10 to 0%", -0.10, 0.0),
                ("0 to +0.10%", 0.0, 0.10),
                ("+0.10 to +0.20%", 0.10, 0.20),
                ("+0.20 to +0.40%", 0.20, 0.40),
                ("+0.40 to +0.60%", 0.40, 0.60),
                ("> +0.60%", 0.60, 99),
            ]
            np_ext_trades = [o for o in np_trades if getattr(o, 'entry_dist_from_ema13_pct', None) is not None]
            all_ext_trades = [o for o in _ind_orders if getattr(o, 'entry_dist_from_ema13_pct', None) is not None]
            for rng, lo, hi in np_ext_ranges:
                for direction in ["LONG", "SHORT"]:
                    def _ext_of(o, d=direction):
                        v = o.entry_dist_from_ema13_pct
                        return v if d == "LONG" else -v
                    bucket = [o for o in np_ext_trades if (o.direction or "LONG") == direction and lo <= _ext_of(o) < hi]
                    all_in = len([o for o in all_ext_trades if (o.direction or "LONG") == direction and lo <= _ext_of(o) < hi])
                    row = _np_bucket_stats(bucket, "Extension", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # BTC Market Extension / BTC Late Regime Risk (May 14) — same direction-aware
            # bucketing as pair extension. Positive = BTC stretched within the move.
            np_btc_ext_ranges = np_ext_ranges  # share bucket definitions
            np_btc_ext_trades = [o for o in np_trades if getattr(o, 'entry_btc_dist_from_ema13_pct', None) is not None]
            all_btc_ext_trades = [o for o in _ind_orders if getattr(o, 'entry_btc_dist_from_ema13_pct', None) is not None]
            for rng, lo, hi in np_btc_ext_ranges:
                for direction in ["LONG", "SHORT"]:
                    def _btc_ext_of(o, d=direction):
                        v = o.entry_btc_dist_from_ema13_pct
                        return v if d == "LONG" else -v
                    bucket = [o for o in np_btc_ext_trades if (o.direction or "LONG") == direction and lo <= _btc_ext_of(o) < hi]
                    all_in = len([o for o in all_btc_ext_trades if (o.direction or "LONG") == direction and lo <= _btc_ext_of(o) < hi])
                    row = _np_bucket_stats(bucket, "BTC Ext", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            np_rsi_ranges = [("20-30", 20, 30), ("30-35", 30, 35), ("35-40", 35, 40), ("40-45", 40, 45), ("45-50", 45, 50), ("50-55", 50, 55), ("55-60", 55, 60), ("60-65", 60, 65), ("65-70", 65, 70), ("70+", 70, 999)]
            np_rsi_trades = [o for o in np_trades if o.entry_rsi is not None]
            all_rsi_trades = [o for o in _ind_orders if o.entry_rsi is not None]
            for rng, lo, hi in np_rsi_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_rsi_trades if lo <= o.entry_rsi < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_rsi_trades if lo <= o.entry_rsi < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "RSI", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            np_gap58_ranges = [
                ("0.00-0.02%", 0.00, 0.02), ("0.02-0.04%", 0.02, 0.04), ("0.04-0.06%", 0.04, 0.06),
                ("0.06-0.08%", 0.06, 0.08), ("0.08-0.10%", 0.08, 0.10), ("0.10-0.12%", 0.10, 0.12),
                ("0.12-0.14%", 0.12, 0.14), ("0.14-0.16%", 0.14, 0.16), ("0.16-0.18%", 0.16, 0.18),
                ("0.18-0.20%", 0.18, 0.20), (">0.20%", 0.20, 999)
            ]
            np_gap58_trades = [o for o in np_trades if o.entry_ema_gap_5_8 is not None]
            all_gap58_trades = [o for o in _ind_orders if o.entry_ema_gap_5_8 is not None]
            for rng, lo, hi in np_gap58_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_gap58_trades if lo <= o.entry_ema_gap_5_8 < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_gap58_trades if lo <= o.entry_ema_gap_5_8 < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "EMA5-EMA8 Gap", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # EMA Fan Acceleration (May 28) — fan_ratio = 5-8 gap / 8-13 gap. Buckets match
            # the standalone Fan Acceleration table (recentered on ~0.6 steady). Post-May-27 only.
            def _np_fan_of(o):
                if o.entry_ema_gap_5_8 is None:
                    return None
                g813 = getattr(o, 'entry_ema_gap_8_13', None)
                if not g813 or g813 <= 0:
                    return None
                return o.entry_ema_gap_5_8 / g813
            # May 29: aligned with the fan_ratio filter dead-zone buckets (see main fan table);
            # >2.00 tail split into 2-3 / 3-5 / >5 to locate the upper-edge tightening point.
            np_fan_ranges = [
                ("<0.85", -999, 0.85),
                ("0.85-1.00", 0.85, 1.00),
                ("1.00-1.35", 1.00, 1.35),
                ("1.35-1.65", 1.35, 1.65),
                ("1.65-2.00", 1.65, 2.00),
                ("2.00-3.00", 2.00, 3.00),
                ("3.00-5.00", 3.00, 5.00),
                (">5.00", 5.00, 999),
            ]
            np_fan_trades = [o for o in np_trades if _np_fan_of(o) is not None]
            all_fan_trades = [o for o in orders if _np_fan_of(o) is not None]
            for rng, lo, hi in np_fan_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_fan_trades if (o.direction or "LONG") == direction and lo <= _np_fan_of(o) < hi]
                    all_in = len([o for o in all_fan_trades if (o.direction or "LONG") == direction and lo <= _np_fan_of(o) < hi])
                    row = _np_bucket_stats(bucket, "Fan Accel", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            np_gap_ranges = [("<0.15%", 0.00, 0.15), ("0.15-0.25%", 0.15, 0.25), ("0.25-0.35%", 0.25, 0.35), ("0.35-0.50%", 0.35, 0.50), ("0.50-0.80%", 0.50, 0.80), (">0.80%", 0.80, 999)]
            np_gap_trades = [o for o in np_trades if o.entry_gap is not None]
            all_gap_trades = [o for o in _ind_orders if o.entry_gap is not None]
            for rng, lo, hi in np_gap_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_gap_trades if lo <= o.entry_gap < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_gap_trades if lo <= o.entry_gap < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "Entry Gap", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            np_stretch_ranges = [("<0.04%", 0.00, 0.04), ("0.04-0.08%", 0.04, 0.08), ("0.08-0.12%", 0.08, 0.12), ("0.12-0.16%", 0.12, 0.16), ("0.16-0.20%", 0.16, 0.20), ("0.20-0.25%", 0.20, 0.25), ("0.25-0.30%", 0.25, 0.30), (">0.30%", 0.30, 999)]
            np_stretch_trades = [o for o in np_trades if o.entry_ema5_stretch is not None]
            all_stretch_trades = [o for o in _ind_orders if o.entry_ema5_stretch is not None]
            for rng, lo, hi in np_stretch_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_stretch_trades if lo <= o.entry_ema5_stretch < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_stretch_trades if lo <= o.entry_ema5_stretch < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "EMA5 Stretch", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # May 12: signed buckets, matching Performance by Pair/BTC EMA20 Slope tables.
            np_slope_ranges = [
                ("< -0.60%", -999, -0.60),
                ("-0.60 to -0.40%", -0.60, -0.40),
                ("-0.40 to -0.30%", -0.40, -0.30),
                ("-0.30 to -0.25%", -0.30, -0.25),
                ("-0.25 to -0.20%", -0.25, -0.20),
                ("-0.20 to -0.18%", -0.20, -0.18),
                ("-0.18 to -0.16%", -0.18, -0.16),
                ("-0.16 to -0.14%", -0.16, -0.14),
                ("-0.14 to -0.12%", -0.14, -0.12),
                ("-0.12 to -0.10%", -0.12, -0.10),
                ("-0.10 to -0.08%", -0.10, -0.08),
                ("-0.08 to -0.06%", -0.08, -0.06),
                ("-0.06 to -0.04%", -0.06, -0.04),
                ("-0.04 to -0.03%", -0.04, -0.03),
                ("-0.03 to -0.02%", -0.03, -0.02),
                ("-0.02 to -0.01%", -0.02, -0.01),
                ("-0.01 to 0%", -0.01, 0.0),
                ("0 to +0.01%", 0.0, 0.01),
                ("+0.01 to +0.02%", 0.01, 0.02),
                ("+0.02 to +0.03%", 0.02, 0.03),
                ("+0.03 to +0.04%", 0.03, 0.04),
                ("+0.04 to +0.06%", 0.04, 0.06),
                ("+0.06 to +0.08%", 0.06, 0.08),
                ("+0.08 to +0.10%", 0.08, 0.10),
                ("+0.10 to +0.12%", 0.10, 0.12),
                ("+0.12 to +0.14%", 0.12, 0.14),
                ("+0.14 to +0.16%", 0.14, 0.16),
                ("+0.16 to +0.18%", 0.16, 0.18),
                ("+0.18 to +0.20%", 0.18, 0.20),
                ("+0.20 to +0.25%", 0.20, 0.25),
                ("+0.25 to +0.30%", 0.25, 0.30),
                ("+0.30 to +0.40%", 0.30, 0.40),
                ("+0.40 to +0.60%", 0.40, 0.60),
                ("> +0.60%", 0.60, 999),
            ]
            np_slope_trades = [o for o in np_trades if o.entry_ema20_slope is not None]
            all_slope_trades = [o for o in _ind_orders if o.entry_ema20_slope is not None]
            for rng, lo, hi in np_slope_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_slope_trades if lo <= o.entry_ema20_slope < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_slope_trades if lo <= o.entry_ema20_slope < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "EMA20 Slope", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # May 12: BTC EMA20 Slope NP deep dive uses same signed buckets as Pair.
            np_btc_slope_ranges = np_slope_ranges
            np_btc_slope_trades = [o for o in np_trades if o.entry_btc_ema20_slope is not None]
            all_btc_slope_trades = [o for o in _ind_orders if o.entry_btc_ema20_slope is not None]
            for rng, lo, hi in np_btc_slope_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_btc_slope_trades if lo <= o.entry_btc_ema20_slope < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_btc_slope_trades if lo <= o.entry_btc_ema20_slope < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "BTC EMA20 Slope", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            np_btc_adx_ranges = [("10-15", 10, 15), ("15-20", 15, 20), ("20-25", 20, 25), ("25-30", 25, 30), ("30-35", 30, 35), ("35+", 35, 999)]
            np_btc_adx_trades = [o for o in np_trades if o.entry_btc_adx is not None]
            all_btc_adx_trades = [o for o in _ind_orders if o.entry_btc_adx is not None]
            for rng, lo, hi in np_btc_adx_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_btc_adx_trades if lo <= o.entry_btc_adx < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_btc_adx_trades if lo <= o.entry_btc_adx < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "BTC ADX", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            np_btc_rsi_ranges = [("<20", 0, 20), ("20-25", 20, 25), ("25-30", 25, 30), ("30-35", 30, 35), ("35-40", 35, 40), ("40-45", 40, 45), ("45-50", 45, 50), ("50-55", 50, 55), ("55-60", 55, 60), ("60-65", 60, 65), ("65-70", 65, 70), ("70+", 70, 999)]
            np_btc_rsi_trades = [o for o in np_trades if o.entry_btc_rsi is not None]
            all_btc_rsi_trades = [o for o in _ind_orders if o.entry_btc_rsi is not None]
            for rng, lo, hi in np_btc_rsi_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_btc_rsi_trades if lo <= o.entry_btc_rsi < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_btc_rsi_trades if lo <= o.entry_btc_rsi < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "BTC RSI", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            for np_adx_dir_label in ["Rising", "Falling"]:
                np_adx_dir_trades = [o for o in np_trades if o.entry_adx is not None and o.entry_adx_prev is not None]
                all_adx_dir_trades = [o for o in _ind_orders if o.entry_adx is not None and o.entry_adx_prev is not None]
                if np_adx_dir_label == "Rising":
                    np_adx_dir_pool = [o for o in np_adx_dir_trades if o.entry_adx > o.entry_adx_prev]
                    all_adx_dir_pool = [o for o in all_adx_dir_trades if o.entry_adx > o.entry_adx_prev]
                else:
                    np_adx_dir_pool = [o for o in np_adx_dir_trades if o.entry_adx <= o.entry_adx_prev]
                    all_adx_dir_pool = [o for o in all_adx_dir_trades if o.entry_adx <= o.entry_adx_prev]
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_adx_dir_pool if (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_adx_dir_pool if (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "ADX Direction", np_adx_dir_label, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            np_adx_delta_ranges = [
                ("< -2.0", -999, -2.0), ("-2.0 to -1.0", -2.0, -1.0), ("-1.0 to -0.5", -1.0, -0.5),
                ("-0.5 to -0.3", -0.5, -0.3), ("-0.3 to -0.1", -0.3, -0.1), ("-0.1 to 0.0", -0.1, 0.0),
                ("0.0 to 0.05", 0.0, 0.05), ("0.05 to 0.1", 0.05, 0.1), ("0.1 to 0.3", 0.1, 0.3),
                ("0.3 to 0.5", 0.3, 0.5), ("0.5 to 1.0", 0.5, 1.0), ("1.0 to 2.0", 1.0, 2.0), ("> 2.0", 2.0, 999),
            ]
            np_adx_delta_trades = [o for o in np_trades if o.entry_adx_delta is not None]
            all_adx_delta_trades = [o for o in _ind_orders if o.entry_adx_delta is not None]
            for rng, lo, hi in np_adx_delta_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_adx_delta_trades if lo <= o.entry_adx_delta < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_adx_delta_trades if lo <= o.entry_adx_delta < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "ADX Delta", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            for np_btc_dir_label in ["Rising", "Falling"]:
                np_btc_dir_trades = [o for o in np_trades if o.entry_btc_adx is not None and o.entry_btc_adx_prev is not None]
                all_btc_dir_trades = [o for o in _ind_orders if o.entry_btc_adx is not None and o.entry_btc_adx_prev is not None]
                if np_btc_dir_label == "Rising":
                    np_btc_dir_pool = [o for o in np_btc_dir_trades if o.entry_btc_adx > o.entry_btc_adx_prev]
                    all_btc_dir_pool = [o for o in all_btc_dir_trades if o.entry_btc_adx > o.entry_btc_adx_prev]
                else:
                    np_btc_dir_pool = [o for o in np_btc_dir_trades if o.entry_btc_adx <= o.entry_btc_adx_prev]
                    all_btc_dir_pool = [o for o in all_btc_dir_trades if o.entry_btc_adx <= o.entry_btc_adx_prev]
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_btc_dir_pool if (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_btc_dir_pool if (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "BTC ADX Direction", np_btc_dir_label, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # Pair RSI Direction (May 15) — matches RSI Momentum Filter comparison (rsi vs rsi_prev2)
            for np_rsi_dir_label in ["Rising", "Falling"]:
                np_rsi_dir_trades = [o for o in np_trades if o.entry_rsi is not None and getattr(o, 'entry_rsi_prev', None) is not None]
                all_rsi_dir_trades = [o for o in _ind_orders if o.entry_rsi is not None and getattr(o, 'entry_rsi_prev', None) is not None]
                if np_rsi_dir_label == "Rising":
                    np_rsi_dir_pool = [o for o in np_rsi_dir_trades if o.entry_rsi > o.entry_rsi_prev]
                    all_rsi_dir_pool = [o for o in all_rsi_dir_trades if o.entry_rsi > o.entry_rsi_prev]
                else:
                    np_rsi_dir_pool = [o for o in np_rsi_dir_trades if o.entry_rsi <= o.entry_rsi_prev]
                    all_rsi_dir_pool = [o for o in all_rsi_dir_trades if o.entry_rsi <= o.entry_rsi_prev]
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_rsi_dir_pool if (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_rsi_dir_pool if (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "RSI Direction", np_rsi_dir_label, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # BTC RSI Direction (May 15) — uses entry_btc_rsi vs entry_btc_rsi_prev (1 candle)
            for np_btc_rsi_dir_label in ["Rising", "Falling"]:
                np_btc_rsi_dir_trades = [o for o in np_trades if o.entry_btc_rsi is not None and o.entry_btc_rsi_prev is not None]
                all_btc_rsi_dir_trades = [o for o in _ind_orders if o.entry_btc_rsi is not None and o.entry_btc_rsi_prev is not None]
                if np_btc_rsi_dir_label == "Rising":
                    np_btc_rsi_dir_pool = [o for o in np_btc_rsi_dir_trades if o.entry_btc_rsi > o.entry_btc_rsi_prev]
                    all_btc_rsi_dir_pool = [o for o in all_btc_rsi_dir_trades if o.entry_btc_rsi > o.entry_btc_rsi_prev]
                else:
                    np_btc_rsi_dir_pool = [o for o in np_btc_rsi_dir_trades if o.entry_btc_rsi <= o.entry_btc_rsi_prev]
                    all_btc_rsi_dir_pool = [o for o in all_btc_rsi_dir_trades if o.entry_btc_rsi <= o.entry_btc_rsi_prev]
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_btc_rsi_dir_pool if (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_btc_rsi_dir_pool if (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "BTC RSI Direction", np_btc_rsi_dir_label, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # BTC RSI Direction 30min (May 15) — sustained-momentum window (vs btc_rsi_prev6)
            for np_btc_rsi30_dir_label in ["Rising", "Falling"]:
                np_btc_rsi30_dir_trades = [o for o in np_trades if o.entry_btc_rsi is not None and getattr(o, 'entry_btc_rsi_prev6', None) is not None]
                all_btc_rsi30_dir_trades = [o for o in _ind_orders if o.entry_btc_rsi is not None and getattr(o, 'entry_btc_rsi_prev6', None) is not None]
                if np_btc_rsi30_dir_label == "Rising":
                    np_btc_rsi30_dir_pool = [o for o in np_btc_rsi30_dir_trades if o.entry_btc_rsi > o.entry_btc_rsi_prev6]
                    all_btc_rsi30_dir_pool = [o for o in all_btc_rsi30_dir_trades if o.entry_btc_rsi > o.entry_btc_rsi_prev6]
                else:
                    np_btc_rsi30_dir_pool = [o for o in np_btc_rsi30_dir_trades if o.entry_btc_rsi <= o.entry_btc_rsi_prev6]
                    all_btc_rsi30_dir_pool = [o for o in all_btc_rsi30_dir_trades if o.entry_btc_rsi <= o.entry_btc_rsi_prev6]
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_btc_rsi30_dir_pool if (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_btc_rsi30_dir_pool if (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "BTC RSI Direction 30m", np_btc_rsi30_dir_label, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # BTC 1h RSI Direction (May 15 PM) — 1h timeframe sustained momentum
            for np_btc_rsi1h_dir_label in ["Rising", "Falling"]:
                np_b1h_dir_trades = [o for o in np_trades if getattr(o, 'entry_btc_rsi_1h', None) is not None and getattr(o, 'entry_btc_rsi_1h_prev', None) is not None]
                all_b1h_dir_trades = [o for o in _ind_orders if getattr(o, 'entry_btc_rsi_1h', None) is not None and getattr(o, 'entry_btc_rsi_1h_prev', None) is not None]
                if np_btc_rsi1h_dir_label == "Rising":
                    np_b1h_pool = [o for o in np_b1h_dir_trades if o.entry_btc_rsi_1h > o.entry_btc_rsi_1h_prev]
                    all_b1h_pool = [o for o in all_b1h_dir_trades if o.entry_btc_rsi_1h > o.entry_btc_rsi_1h_prev]
                else:
                    np_b1h_pool = [o for o in np_b1h_dir_trades if o.entry_btc_rsi_1h <= o.entry_btc_rsi_1h_prev]
                    all_b1h_pool = [o for o in all_b1h_dir_trades if o.entry_btc_rsi_1h <= o.entry_btc_rsi_1h_prev]
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_b1h_pool if (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_b1h_pool if (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "BTC 1h RSI Direction", np_btc_rsi1h_dir_label, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # BTC Volatility (May 15 PM) — ATR/price × 100 buckets
            _np_btc_vol_bins = [
                ("< 0.10%", 0.0, 0.10),
                ("0.10 - 0.15%", 0.10, 0.15),
                ("0.15 - 0.20%", 0.15, 0.20),
                ("0.20 - 0.30%", 0.20, 0.30),
                ("0.30 - 0.45%", 0.30, 0.45),
                ("> 0.45%", 0.45, 999.0),
            ]
            for direction in ["LONG", "SHORT"]:
                dir_np_vol = [o for o in np_trades if (o.direction or "LONG") == direction]
                dir_all_vol = [o for o in orders if (o.direction or "LONG") == direction]
                for v_label, v_lo, v_hi in _np_btc_vol_bins:
                    bucket = [o for o in dir_np_vol if getattr(o, 'entry_btc_atr_pct', None) is not None and v_lo <= o.entry_btc_atr_pct < v_hi]
                    all_in = len([o for o in dir_all_vol if getattr(o, 'entry_btc_atr_pct', None) is not None and v_lo <= o.entry_btc_atr_pct < v_hi])
                    row = _np_bucket_stats(bucket, "BTC Volatility", v_label, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # Market Breadth at Entry — LONGs binned by Bull%, SHORTs by Bear%
            for direction in ["LONG", "SHORT"]:
                dir_np = [o for o in np_trades if (o.direction or "LONG") == direction]
                dir_all = [o for o in orders if (o.direction or "LONG") == direction]
                for b_label, b_lo, b_hi in _BREADTH_BINS:
                    if direction == "LONG":
                        bucket = [o for o in dir_np if o.entry_bull_pct is not None and b_lo <= o.entry_bull_pct < b_hi]
                        all_in = len([o for o in dir_all if o.entry_bull_pct is not None and b_lo <= o.entry_bull_pct < b_hi])
                    else:
                        bucket = [o for o in dir_np if o.entry_bear_pct is not None and b_lo <= o.entry_bear_pct < b_hi]
                        all_in = len([o for o in dir_all if o.entry_bear_pct is not None and b_lo <= o.entry_bear_pct < b_hi])
                    row = _np_bucket_stats(bucket, "Breadth", b_label, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # Pair EMA13-EMA50 Gap (signed) — May 12: synced to 24-bucket scheme
            # matching Performance by Pair EMA13-EMA50 Gap for apples-to-apples
            # cross-table comparison.
            np_pgap_ranges = [
                ("< -1.00%", -999, -1.00),
                ("-1.00 to -0.80%", -1.00, -0.80),
                ("-0.80 to -0.60%", -0.80, -0.60),
                ("-0.60 to -0.50%", -0.60, -0.50),
                ("-0.50 to -0.40%", -0.50, -0.40),
                ("-0.40 to -0.30%", -0.40, -0.30),
                ("-0.30 to -0.25%", -0.30, -0.25),
                ("-0.25 to -0.20%", -0.25, -0.20),
                ("-0.20 to -0.15%", -0.20, -0.15),
                ("-0.15 to -0.10%", -0.15, -0.10),
                ("-0.10 to -0.05%", -0.10, -0.05),
                ("-0.05 to 0%", -0.05, 0.00),
                ("0 to +0.05%", 0.00, 0.05),
                ("+0.05 to +0.10%", 0.05, 0.10),
                ("+0.10 to +0.15%", 0.10, 0.15),
                ("+0.15 to +0.20%", 0.15, 0.20),
                ("+0.20 to +0.25%", 0.20, 0.25),
                ("+0.25 to +0.30%", 0.25, 0.30),
                ("+0.30 to +0.40%", 0.30, 0.40),
                ("+0.40 to +0.50%", 0.40, 0.50),
                ("+0.50 to +0.60%", 0.50, 0.60),
                ("+0.60 to +0.80%", 0.60, 0.80),
                ("+0.80 to +1.00%", 0.80, 1.00),
                ("> +1.00%", 1.00, 999),
            ]
            np_pgap_trades = [o for o in np_trades if o.entry_pair_ema20_ema50_gap_pct is not None]
            all_pgap_trades = [o for o in _ind_orders if o.entry_pair_ema20_ema50_gap_pct is not None]
            for rng, lo, hi in np_pgap_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_pgap_trades if lo <= o.entry_pair_ema20_ema50_gap_pct < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_pgap_trades if lo <= o.entry_pair_ema20_ema50_gap_pct < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "Pair EMA13-EMA50 Gap", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # BTC EMA13-EMA50 Gap (signed) — May 12: synced to same 24-bucket
            # scheme as Pair version for apples-to-apples cross-table comparison.
            np_btcgap_ranges = np_pgap_ranges
            np_btcgap_trades = [o for o in np_trades if o.entry_btc_trend_gap_pct is not None]
            all_btcgap_trades = [o for o in _ind_orders if o.entry_btc_trend_gap_pct is not None]
            for rng, lo, hi in np_btcgap_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_btcgap_trades if lo <= o.entry_btc_trend_gap_pct < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_btcgap_trades if lo <= o.entry_btc_trend_gap_pct < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "BTC EMA13-EMA50 Gap", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # ATR(14) % — pair volatility regime at entry
            np_atr_ranges = [
                ("<0.20%", 0.00, 0.20), ("0.20-0.25%", 0.20, 0.25), ("0.25-0.30%", 0.25, 0.30),
                ("0.30-0.40%", 0.30, 0.40), ("0.40-0.50%", 0.40, 0.50), ("0.50-0.65%", 0.50, 0.65),
                ("0.65-0.85%", 0.65, 0.85), ("0.85-1.00%", 0.85, 1.00), ("≥1.00%", 1.00, 999),
            ]
            np_atr_trades = [o for o in np_trades if o.entry_atr_pct is not None]
            all_atr_trades = [o for o in _ind_orders if o.entry_atr_pct is not None]
            for rng, lo, hi in np_atr_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_atr_trades if lo <= o.entry_atr_pct < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_atr_trades if lo <= o.entry_atr_pct < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "ATR%", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # Pair 24h Volume USD — liquidity tier at entry
            np_pvol_ranges = [
                ("<$50M", 0, 50_000_000), ("$50-80M", 50_000_000, 80_000_000),
                ("$80-100M", 80_000_000, 100_000_000), ("$100-150M", 100_000_000, 150_000_000),
                ("$150-250M", 150_000_000, 250_000_000), ("$250-500M", 250_000_000, 500_000_000),
                ("$500M-1B", 500_000_000, 1_000_000_000), (">$1B", 1_000_000_000, 9.9e18),
            ]
            np_pvol_trades = [o for o in np_trades if o.entry_pair_volume_24h_usd is not None]
            all_pvol_trades = [o for o in _ind_orders if o.entry_pair_volume_24h_usd is not None]
            for rng, lo, hi in np_pvol_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_pvol_trades if lo <= o.entry_pair_volume_24h_usd < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_pvol_trades if lo <= o.entry_pair_volume_24h_usd < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "Pair 24h Volume", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # Global Volume Ratio at Entry (May 12) — slicing dimension using shared
            # _VOL_BINS (refined to 8 buckets the same day). Surfaces NP concentration
            # in very-low / extreme gvol zones (e.g., SUI's gvol<0.70 LONG cell).
            np_gvol_trades = [o for o in np_trades if o.entry_global_volume_ratio is not None]
            all_gvol_trades = [o for o in _ind_orders if o.entry_global_volume_ratio is not None]
            for rng, lo, hi in _VOL_BINS:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_gvol_trades if lo <= o.entry_global_volume_ratio < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_gvol_trades if lo <= o.entry_global_volume_ratio < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "Global Vol Ratio", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # Range Position at Entry — same fine buckets as Performance by Range Position
            np_rp_ranges = [
                ("0-2%", 0, 2), ("2-5%", 2, 5), ("5-10%", 5, 10),
                ("10-15%", 10, 15), ("15-25%", 15, 25),
                ("25-50%", 25, 50), ("50-75%", 50, 75),
                ("75-85%", 75, 85), ("85-90%", 85, 90),
                ("90-95%", 90, 95), ("95-98%", 95, 98), ("98-100%", 98, 100.1),
            ]
            np_rp_trades = [o for o in np_trades if o.entry_range_position is not None]
            all_rp_trades = [o for o in _ind_orders if o.entry_range_position is not None]
            for rng, lo, hi in np_rp_ranges:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_rp_trades if lo <= o.entry_range_position < hi and (o.direction or "LONG") == direction]
                    all_in = len([o for o in all_rp_trades if lo <= o.entry_range_position < hi and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "Range Position", rng, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)

            # Derive the set of close-reason bases from the actual never-positive
            # trades instead of hand-picking a whitelist that always gets stale.
            # Strip any " L1"/"L2"/... level suffix so "STOP_LOSS L1" and
            # "STOP_LOSS L2" collapse into one "STOP_LOSS" bucket.
            def _np_reason_base(cr: str) -> str:
                return cr.rsplit(" L", 1)[0] if " L" in cr else cr

            np_reason_bases = sorted({
                _np_reason_base(o.close_reason)
                for o in np_trades if o.close_reason
            })

            def _matches_reason(o, base: str) -> bool:
                if not o.close_reason:
                    return False
                # Exact match OR exact base followed by a level suffix.
                # Guards against false positives like "STOP_LOSS" matching
                # "STOP_LOSS_WIDE L1" via naive startswith.
                return o.close_reason == base or o.close_reason.startswith(base + " L")

            for reason_key in np_reason_bases:
                for direction in ["LONG", "SHORT"]:
                    bucket = [o for o in np_trades if _matches_reason(o, reason_key) and (o.direction or "LONG") == direction]
                    all_in = len([o for o in orders if _matches_reason(o, reason_key) and (o.direction or "LONG") == direction])
                    row = _np_bucket_stats(bucket, "Close Reason", reason_key, direction, all_in)
                    if row:
                        never_positive_deep_dive.append(row)
    except Exception as e:
        logger.error(f"[PERF] Error computing Never Positive deep dive: {e}\n{traceback.format_exc()}")

    # 🧭 Post-Exit Regret Deep Dive (DECISION_LOG 419, restored)
    from services.post_exit_regret import post_exit_regret_rows, post_exit_untracked
    post_exit_regret_deep_dive = post_exit_regret_rows(orders)
    post_exit_untracked_rows = post_exit_untracked(orders)

    # Hold-Time Expectancy
    hold_time_expectancy = []
    try:
        ht_buckets = [
            ("<3m", 0, 3), ("3-8m", 3, 8), ("8-15m", 8, 15),
            ("15-30m", 15, 30), ("30-60m", 30, 60), ("60m+", 60, 999999),
        ]
        ht_orders = [o for o in orders if o.opened_at and o.closed_at]
        for label, lo_min, hi_min in ht_buckets:
            bucket = [o for o in ht_orders
                      if lo_min <= (o.closed_at - o.opened_at).total_seconds() / 60.0 < hi_min]
            ht_count = len(bucket)
            if ht_count == 0:
                continue
            ht_longs = sum(1 for o in bucket if o.direction == "LONG")
            ht_shorts = ht_count - ht_longs
            ht_winners = [o for o in bucket if (o.pnl or 0) > 0]
            ht_losers = [o for o in bucket if (o.pnl or 0) <= 0]
            ht_wr = len(ht_winners) / ht_count
            ht_avg_win = sum(o.pnl or 0 for o in ht_winners) / len(ht_winners) if ht_winners else 0
            ht_avg_loss = sum(o.pnl or 0 for o in ht_losers) / len(ht_losers) if ht_losers else 0
            ht_expectancy = ht_wr * ht_avg_win + (1 - ht_wr) * ht_avg_loss
            ht_peaks = [o.peak_pnl for o in bucket if o.peak_pnl is not None]
            ht_avg_peak = sum(ht_peaks) / len(ht_peaks) if ht_peaks else 0
            ht_avg_pnl_pct = sum(o.pnl_percentage or 0 for o in bucket) / ht_count
            ht_total_pnl = sum(o.pnl or 0 for o in bucket)
            ht_conf = {}
            for o in bucket:
                c = o.confidence or "UNKNOWN"
                ht_conf[c] = ht_conf.get(c, 0) + 1
            hold_time_expectancy.append({
                "duration": label,
                "trades": ht_count,
                "longs": ht_longs,
                "shorts": ht_shorts,
                "win_rate": round(ht_wr * 100, 1),
                "avg_win": round(ht_avg_win, 2),
                "avg_loss": round(ht_avg_loss, 2),
                "expectancy": round(ht_expectancy, 2),
                "avg_peak_pct": round(ht_avg_peak, 4),
                "avg_pnl_pct": round(ht_avg_pnl_pct, 4),
                "total_pnl": round(ht_total_pnl, 2),
                "by_confidence": ht_conf,
            })
    except Exception as e:
        logger.error(f"[PERF] Error computing Hold-Time Expectancy: {e}\n{traceback.format_exc()}")

    # Entry Funnel (Jun 17) — answers "why no NORMAL trades, only flips": momentum signals
    # DO fire but the filter stack rejects them; flips are the contrarian residue that opens
    # on certain blocked signals. Block side = the filter-block counters (in memory, DB-persisted across restarts,
    # cleared by /api/reset); opened side = the closed pool. blocked_by_filter_room = signals that fired WITH
    # room to trade but a filter killed them (vs blocked_at_max = only stopped by the 5-cap).
    try:
        from collections import Counter
        _fb = trading_engine._get_filter_block_summary()
        _fb_rows = _fb.get('rows', [])
        # Single pass: count opened trades by (normal/flip) × (LONG/SHORT) so NORMAL & FLIP
        # each split by direction without 4 separate scans.
        _oc = Counter()
        for o in all_orders:
            if (getattr(o, 'entry_strategy', None) or '').upper() == 'MANUAL':
                continue   # 🖐 Sep-29: operator-opened fills are not momentum signals that passed the funnel
            _kind = 'flip' if (getattr(o, 'entry_strategy', None) or '').startswith('FLIP:') else 'norm'
            _oc[(_kind, o.direction)] += 1
        _nL, _nS = _oc[('norm', 'LONG')], _oc[('norm', 'SHORT')]
        _fL, _fS = _oc[('flip', 'LONG')], _oc[('flip', 'SHORT')]
        entry_funnel = {
            "blocked_by_filter_room": _fb.get('total_room', 0),
            "blocked_at_max": _fb.get('total_full', 0),
            # Jul 15 (review): countertrend blocks vs the BTC regime (room existed but the
            # regime-aligned recorder marked them SUPP). Own headline chip — without it the
            # funnel silently under-accounts (room + full + supp = all recorded blocks).
            "blocked_supp": _fb.get('total_supp', 0),
            "cap_skip_normal": (trading_engine._cap_skip_counts or {}).get('normal', 0),
            "cap_skip_flip": (trading_engine._cap_skip_counts or {}).get('flip', 0),
            # Jul 15 hotfix (review I2): room-only per-direction totals so the L/S
            # sub-label matches the "had room" headline (SUPP excluded from both).
            "blocked_long": _fb.get('total_long_room', _fb.get('total_long', 0)),
            "blocked_short": _fb.get('total_short_room', _fb.get('total_short', 0)),
            "opened_normal": _nL + _nS, "opened_normal_long": _nL, "opened_normal_short": _nS,
            "opened_flip": _fL + _fS, "opened_flip_long": _fL, "opened_flip_short": _fS,
            "top_blockers": [{"filter": r["filter"], "room": r["total_room"],
                              "long": r["long"], "short": r["short"]} for r in _fb_rows[:5]],
        }
    except Exception as e:
        logger.error(f"[PERF] Error computing Entry Funnel: {e}")
        entry_funnel = {"blocked_by_filter_room": 0, "blocked_at_max": 0, "blocked_supp": 0, "cap_skip_normal": 0, "cap_skip_flip": 0, "blocked_long": 0,
                        "blocked_short": 0, "opened_normal": 0, "opened_normal_long": 0, "opened_normal_short": 0,
                        "opened_flip": 0, "opened_flip_long": 0, "opened_flip_short": 0, "top_blockers": []}

    _risk_base = float(initial_balance) if _whole_batch and initial_balance and initial_balance > 0 else None   # 📐 (869)
    _acct_rets = _account_returns(_book_all, _risk_base, _flow_rows)
    return {
        "total_trades": total_trades,
        "entry_funnel": entry_funnel,
        "total_longs": total_longs,
        "total_shorts": total_shorts,
        "total_wins": len(all_wins),
        "total_losses": len(all_losses),
        "win_rate": round(win_rate, 2),
        "win_rate_longs": round(win_rate_longs, 2),
        "win_rate_shorts": round(win_rate_shorts, 2),
        "avg_win": round(avg_win, 2),
        "avg_win_long": round(avg_win_long, 2),
        "avg_win_short": round(avg_win_short, 2),
        "avg_loss": round(avg_loss, 2),
        "avg_loss_long": round(avg_loss_long, 2),
        "avg_loss_short": round(avg_loss_short, 2),
        "avg_win_pct": round(avg_win_pct, 2),
        "avg_win_long_pct": round(avg_win_long_pct, 2),
        "avg_win_short_pct": round(avg_win_short_pct, 2),
        "avg_loss_pct": round(avg_loss_pct, 2),
        "avg_loss_long_pct": round(avg_loss_long_pct, 2),
        "avg_loss_short_pct": round(avg_loss_short_pct, 2),
        "expectancy": round(expectancy, 2),
        "expectancy_pct": round(expectancy_pct, 2),
        "best_win_long": round(best_win_long, 2),
        "best_win_short": round(best_win_short, 2),
        "worst_loss_long": round(worst_loss_long, 2),
        "worst_loss_short": round(worst_loss_short, 2),
        "best_win_long_pct": round(best_win_long_pct, 2),
        "best_win_short_pct": round(best_win_short_pct, 2),
        "worst_loss_long_pct": round(worst_loss_long_pct, 2),
        "worst_loss_short_pct": round(worst_loss_short_pct, 2),
        "total_pnl": round(total_pnl, 2),
        "total_pnl_percentage": round(total_pnl_percentage, 2),
        "total_pnl_notional_percentage": round(total_pnl / total_investment_notional * 100, 2) if total_investment_notional > 0 else 0,
        "total_investment_notional": round(total_investment_notional, 2),
        "total_investment_value": round(total_investment_value, 2),
        "total_investment_long_notional": round(total_investment_long_notional, 2),
        "total_investment_long_value": round(total_investment_long_value, 2),
        "total_investment_short_notional": round(total_investment_short_notional, 2),
        "total_investment_short_value": round(total_investment_short_value, 2),
        "total_fees": round(total_fees, 2),
        "avg_duration": calc_avg_duration(orders),
        "avg_duration_long": calc_avg_duration(longs),
        "avg_duration_short": calc_avg_duration(shorts),
        "avg_leverage": round(avg_leverage, 2),
        "return_multiple": round(return_multiple, 4),
        "origin": _origin, "origin_touched": _origin_touched,   # 🤖 (323) the view + bot trades the operator edited / closed by hand
        "app_trades": _app_trades,   # 🧾 (DECISION_LOG 329) 📱 Binance-app trades in this slice + ambiguous episodes skipped (both text exports)
        "origin_out_pnl": round(_origin_out_pnl, 2),             # (323) realized P&L of the side left out — the UI takes it out of the balance
        "daily_compound_return": round(daily_compound_return, 4),
        "runtime_days": round(runtime_days, 2),
        "by_confidence": confidence_performance,
        "by_macro_trend": macro_trend_performance,
        "outcome_distribution": outcome_distribution,
        "gap_performance": gap_performance,
        "ema58_gap_performance": ema58_gap_performance,
        "ema813_gap_performance": ema813_gap_performance,
        "ema_fan_accel_performance": ema_fan_accel_performance,
        "rsi_performance": rsi_performance,
        "adx_performance": adx_performance,
        "adx_direction_performance": adx_direction_performance,
        "rsi_direction_performance": rsi_direction_performance,
        "stretch_performance": stretch_performance,
        "range_position_performance": range_position_performance,
        "adx_delta_performance": adx_delta_performance,
        "neg_di_performance": neg_di_performance,
        "pos_di_performance": pos_di_performance,
        "pair_slope_performance": pair_slope_performance,
        "btc_slope_performance": btc_slope_performance,
        "pair_ema20_ema50_gap_performance": pair_ema20_ema50_gap_performance,
        "btc_ema20_ema50_gap_performance": btc_ema20_ema50_gap_performance,
        "btc_adx_performance": btc_adx_performance,
        "btc_adx_direction_performance": btc_adx_direction_performance,
        "btc_rsi_direction_performance": btc_rsi_direction_performance,
        "btc_rsi_direction_30m_performance": btc_rsi_direction_30m_performance,
        "btc_volatility_performance": btc_volatility_performance,
        "btc_rsi_1h_direction_performance": btc_rsi_1h_direction_performance,
        "btc_vol_adx_crosstab": btc_vol_adx_crosstab,
        "btc_rsi_1h_5m_crosstab": btc_rsi_1h_5m_crosstab,
        "adx_dir_crosstab": adx_dir_crosstab,
        "rsi_dir_crosstab": rsi_dir_crosstab,
        "btc_rsi_30m_5m_crosstab": btc_rsi_30m_5m_crosstab,
        "range_pos_btc_rsi_dir_crosstab": range_pos_btc_rsi_dir_crosstab,
        "range_pos_pair_rsi_dir_crosstab": range_pos_pair_rsi_dir_crosstab,
        "pair_slope_adx_crosstab": pair_slope_adx_crosstab,
        "btc_slope_adx_crosstab": btc_slope_adx_crosstab,
        "adx_delta_btc_adx_crosstab": adx_delta_btc_adx_crosstab,
        "btc_gap_btc_adx_crosstab": btc_gap_btc_adx_crosstab,
        "pair_gap_pair_adx_crosstab": pair_gap_pair_adx_crosstab,
        "btc_rsi_performance": btc_rsi_performance,
        "btc_rsi_adx_crosstab": btc_rsi_adx_crosstab,
        "quality_score_performance": quality_score_performance,
        "regime_performance": regime_performance,
        "regime_transition_performance": regime_transition_performance,
        "by_close_reason": by_close_reason,
        "stop_loss_deep_dive": stop_loss_deep_dive,
        "winning_trades_drawdown": winning_trades_drawdown,
        "post_exit_regret_deep_dive": post_exit_regret_deep_dive,
        "post_exit_untracked": post_exit_untracked_rows,
        "trough_recovery": trough_recovery,
        "rsi_adx_crosstab": rsi_adx_crosstab,
        "never_positive_deep_dive": never_positive_deep_dive,
        "performance_over_time": _compute_time_buckets(_all_orders),
        "by_entry_type": _compute_entry_type_stats(orders, signal_expired_orders=signal_expired_orders),
        "signal_expired_breakdown": _compute_signal_expired_breakdown(signal_expired_orders),
        "by_exit_type": _compute_exit_type_stats(orders),
        "recovery_hold": _compute_recovery_hold(orders),
        "hold_time_expectancy": hold_time_expectancy,
        "entry_conditions_by_reason": entry_conditions_by_reason,
        "entry_conditions_by_outcome": entry_conditions_by_outcome,
        "entry_conditions_by_strategy": entry_conditions_by_strategy,
        "spike_fires": spike_fires,
        "spike_summary": spike_summary,
        "bullrun_rows": bullrun_rows,
        "bullrun_monitor": _bullrun_monitor_payload(),
        "bullrun_periods": bullrun_periods,
        "bearrun_rows": bearrun_rows,
        "bearrun_monitor": _bearrun_monitor_payload(),
        "bearrun_periods": bearrun_periods,
        "surge_rows": surge_rows,
        "surge_triggers": surge_triggers,
        "surge_monitor": _surge_monitor_payload(),
        "frenzy_rows": frenzy_rows,
        "lite_c_rows": lite_c_rows,   # 🎯 (DECISION_LOG 301) LITE C tally — UI + both text exports
        "depth_capacity_rows": depth_capacity_rows,   # 📖📊 (DECISION_LOG 584) capacity at entry per sleeve — UI + both text exports
        "frenzy_flags": _frenzy_flag_rows(),
        "sleeve_status_rows": [dict(pair=k_, lines=v_) for k_, v_ in sorted((await _sleeve_status_map(db)).items())],   # 🧭 both text exports
        "frenzy_monitor": _frenzy_monitor_payload(),
        "entry_conditions_by_strategy_outcome": entry_conditions_by_strategy_outcome,
        "period_performance": _compute_period_performance(_all_orders),
        "equity_curve": _compute_equity_curve(_all_orders),
        "unfiltered_view": bool(_unfiltered_view),   # 📊 (495) the balance walks (POT line) only run on the whole-account view
        # 📊 (494) % only on the unfiltered account view (a window / regime / direction / origin … view has no known base)
        "equity_curve_stats": _equity_curve_stats(_compute_equity_curve(_all_orders),
                                                  initial_balance if _unfiltered_view else None),
        "pnl_distribution": _compute_pnl_distribution(orders),
        "pnl_distribution_stats": _compute_pnl_distribution_stats(orders),
        "mae_mfe": _compute_mae_mfe(orders),
        "sleeve_performance": _compute_sleeve_performance(_all_orders, initial_balance, runtime_days, _acct_rets),
        "sleeve_curve_base": _risk_base,   # 📐 (869) the per-sleeve running-return chart: % of this balance (None → no chart)
        "strategy_performance": _compute_strategy_performance(_all_orders, initial_balance, runtime_days, _acct_rets),
        "hourly_performance": _compute_hourly_performance(_all_orders),
        "daily_performance": _compute_daily_performance(_all_orders),
        "day_time_heatmap": _compute_day_time_heatmap(_all_orders),
        "volume_crosstab": _compute_volume_crosstab(orders),
        # May 10 evening: 2D Global Vol Ratio × Pair Vol USD cross-tab. Buckets
        # match existing Volume Cross-Tab (Global axis) and Performance by Pair
        # 24h Volume (Pair axis) tables for cross-reference consistency.
        "volume_intersection_crosstab": _compute_volume_intersection_crosstab(orders),
        "breadth_crosstab": _compute_breadth_crosstab(orders),
        "pair_performance": _compute_pair_performance(_all_orders),
        # May 10: pair 24h USD volume bucket performance — find structural size threshold
        "pair_volume_bucket_performance": _compute_pair_volume_bucket_performance(orders),
        "pair_rank_performance": _compute_pair_rank_performance(orders),
        # Pair listing-age buckets (Jul 13 — 180->90 new-listing step-down read gate)
        "pair_age_performance": _compute_pair_age_performance(orders),
        # May 9: ATR bucket performance — tests "high volatility = loss driver" hypothesis
        "atr_bucket_performance": _compute_atr_bucket_performance(_ind_orders),
        "atr_holdtime_crosstab": _compute_atr_holdtime_crosstab(_ind_orders),
        "holdtime_atr_table": _compute_holdtime_atr_table(orders),
        # Premium Multiplier Cell Performance (May 4, 2026 — Phase 3 Position Multiplier per CLAUDE.md May 3)
        "multiplier_cell_performance": _compute_multiplier_cell_performance(orders),
        # Pattern Cell Ship Performance (May 21, NEW — pattern-based rules per CLAUDE.md May 21 ship)
        "pattern_cell_performance": _compute_pattern_cell_performance(orders),
        # 4-Cohort Pattern Coverage (May 21 late — split Unm.L/Unm.W into Both/C-only/W-only/Truly)
        "pattern_4cohort_coverage": _compute_pattern_4cohort_coverage(orders),
        # Pattern Combo Trackers (May 26 evening — surface within-tracker combos like C2+C4 or W2+W4)
        "pattern_c_combo_tracker": _compute_pattern_combo_tracker(orders, tracker='C'),
        "pattern_w_combo_tracker": _compute_pattern_combo_tracker(orders, tracker='W'),
        "pattern_cw_combo_tracker": _compute_pattern_combo_tracker(orders, tracker='CW'),
        # Oct-5 (DECISION_LOG 211): 16 retired shadow/CF tables dropped from this payload — extension & BTC-1h multiplier perf,
        # EMA13 strict/cross-CF, trail-gate CF, gap-expand cohort, graduation doors, trailing-confirmation, post-exit snapshots,
        # fast-exit CF, leash shadow, HARD_TP shadow, post-exit regret, flagged exits, regime-drift, regime-exit CF.
        # Their per-trade columns stay on Order (orders CSV) for the analysis scripts.
        # Entry Extension / Late Entry Risk (May 13 PM) — tests whether bad trades
        # are timing failures (late entries) vs signal-quality failures.
        "ema13_extension_performance": _compute_ema13_extension_performance(_ind_orders),
        "ema13_extension_pvol_crosstab": _compute_ema13_extension_pvol_crosstab(_ind_orders),
        "ema13_extension_adxdelta_crosstab": _compute_ema13_extension_adxdelta_crosstab(_ind_orders),
        "ema13_extension_pair_adx_crosstab": _compute_ema13_extension_pair_adx_crosstab(orders),
        # BTC Market Extension / BTC Late Regime Risk (May 14) — macro counterpart of
        # pair extension. Tests whether losses cluster when BTC itself is stretched
        # (price far from BTC EMA13), and especially when both BTC and pair are
        # extended simultaneously (double-stretch).
        "btc_extension_performance": _compute_btc_extension_performance(_ind_orders),
        "btc_extension_globalvol_crosstab": _compute_btc_extension_globalvol_crosstab(orders),
        "btc_extension_pair_extension_crosstab": _compute_btc_extension_pair_extension_crosstab(orders),
        # BTC 1h Slope (May 14) — higher-TF macro context. Discriminator candidate
        # after May 4 finding that every 5m-timeframe dimension showed identical
        # winner/loser signatures. Tests "5m bearish blip during 1h uptrend" hypothesis.
        "btc_1h_slope_performance": _compute_btc_1h_slope_performance(_ind_orders),
        "btc_off24h_performance": _compute_btc_range_performance(orders, "entry_btc_off24h_pct", BTC_OFF24H_BUCKETS),  # Sep 16
        "btc_off24lo_performance": _compute_btc_range_performance(orders, "entry_btc_off24lo_pct", BTC_OFF24LO_BUCKETS),
        "btc_5m_1h_slope_alignment_crosstab": _compute_btc_5m_1h_slope_alignment_crosstab(orders),
        "btc_1h_30m_rsi_direction_crosstab": _compute_btc_1h_30m_rsi_direction_crosstab(orders),
        "btc_1h_slope_adx_crosstab": _compute_btc_1h_slope_adx_crosstab(orders),
        # BTC ATR × BTC ADX cross-tab (May 22, 2026). Surfaces the BTC ATR<0.10
        # × BTC ADX ≥30 SHORT killer cell and the asymmetric LONG mirror.
        "btc_atr_adx_crosstab": _compute_btc_atr_adx_crosstab(orders),
        # Pattern C Tracker validation (May 19, observation-only)
        "pattern_c_validation": _compute_pattern_c_validation(orders),
        # Pattern C batch coverage + unmatched-losers deep dive (May 20 late)
        "pattern_c_batch_coverage": _compute_pattern_c_batch_coverage(orders),
        "pattern_c_unmatched_losers": _compute_unmatched_losers(orders, limit=20),
        # Pattern W tracker (May 20 latest+2 — observation-only, mirror of Pattern C for WINNERS)
        "pattern_w_validation": _compute_pattern_w_validation(orders),
        # Pattern W batch coverage + unmatched-winners deep dive (May 20 latest+3)
        "pattern_w_batch_coverage": _compute_pattern_w_batch_coverage(orders),
        "pattern_w_unmatched_winners": _compute_unmatched_winners(orders, limit=20),
        # pattern_truly_unmatched RETIRED Jul-28 (operator): with keep-only-unmatched ON the cohort is
        # row-for-row ≈ the Unmatched Losers table (C-matches ~0, W-only ~17%) — pure duplication.
        # The 4-Cohort Pattern Coverage summary still reports the truly-unmatched aggregate.
        "flip_trades": _compute_flip_trades(_flip_orders),  # FLIP TRADE LOG (Jun 14 — merged scorecard; replaced flip_entry)
        # Jul 30 — data-driven options for the UI Momentum-cell filter (was "Cell/Door"; DL 346: only
        # MOMENTUM / FLIP sub-groups — sleeve-identity tags are hidden, the Sleeve filter already slices them).
        # Computed from ALL closed orders, not the filtered pool, so the dropdown stays stable while a filter is active.
        "cell_source_options": _cell_source_options_safe,
        # 🧹 (DL 346) Sleeve select: which sleeves the live config has switched OFF + closed trades per sleeve (whole book)
        "sleeve_filter_status": _sleeve_filter_status_safe,
        "runner_trail_perf": _compute_runner_trail_performance(orders),  # RUNNER TRAIL (Jun 1)
        "liquidity_sizing": _compute_liquidity_sizing(orders),  # LIQUIDITY SIZING (Jun 2, observation-only)
    }


# =================================================================
# Entry Extension / Late Entry Risk (May 13 PM)
# Hypothesis: bad trades may be late entries (timing failures) rather
# than wrong signals (quality failures). Distance from EMA13 at entry
# measures how late within the move the entry fired.
#
# LONG: signed_dist > 0 = price above EMA13 = chasing/late
# SHORT: signed_dist < 0 = price below EMA13 = late after capitulation
# =================================================================

def _compute_ema13_extension_performance(orders):
    """Single-dim bucketing of EMA13 extension by direction.

    For LONG: extension = signed_dist (positive = above EMA13 = late)
    For SHORT: extension = -signed_dist (positive = below EMA13 = late)

    So in both cases, "extension > 0" means the entry was late within the
    move. "extension < 0" means we entered on a pullback (ideal).
    """
    closed = [o for o in orders if (o.status == 'CLOSED') and o.entry_dist_from_ema13_pct is not None]
    if not closed:
        return {"longs": [], "shorts": [], "pool_size": 0}

    # Buckets sized for typical 5m crypto entries — 0.10% granularity
    # Refined May 24: previous coarse 3-bucket view at >+0.20% was hiding
    # non-monotonic structure. Cross-batch shows +0.50-0.70% is WINNER zone
    # while +0.70-0.80% is DISASTER cell. Fine granularity surfaces it.
    # Negative buckets = pullback entry (ideal); positive = late
    buckets = [
        ('< -0.20%', -99, -0.20, 'pullback'),
        ('-0.20 to -0.10%', -0.20, -0.10, 'pullback'),
        ('-0.10 to 0%', -0.10, 0.0, 'near mean'),
        ('0 to +0.10%', 0.0, 0.10, 'mild late'),
        ('+0.10 to +0.20%', 0.10, 0.20, 'late (blocked LONG)'),
        ('+0.20 to +0.30%', 0.20, 0.30, 'extended'),
        ('+0.30 to +0.40%', 0.30, 0.40, 'extended'),
        ('+0.40 to +0.50%', 0.40, 0.50, 'very extended'),
        ('+0.50 to +0.60%', 0.50, 0.60, 'very extended'),
        ('+0.60 to +0.70%', 0.60, 0.70, 'extreme'),
        ('+0.70 to +0.80%', 0.70, 0.80, 'extreme'),
        ('+0.80 to +1.00%', 0.80, 1.00, 'extreme'),
        ('> +1.00%', 1.00, 99, 'parabolic'),
    ]

    def _bucket_for_direction(direction):
        rows = []
        dir_orders = [o for o in closed if o.direction == direction]
        for label, lo, hi, tag in buckets:
            # For LONG, extension = entry_dist (positive = chasing)
            # For SHORT, extension = -entry_dist (positive = late)
            if direction == 'LONG':
                sub = [o for o in dir_orders if lo <= o.entry_dist_from_ema13_pct < hi]
            else:
                sub = [o for o in dir_orders if lo <= -o.entry_dist_from_ema13_pct < hi]
            if not sub:
                continue
            n = len(sub)
            wins = sum(1 for o in sub if (o.pnl or 0) > 0)
            total_pnl = sum(o.pnl or 0 for o in sub)
            avg_pnl_pct = sum(o.pnl_percentage or 0 for o in sub) / n
            avg_peak = sum(o.peak_pnl or 0 for o in sub) / n
            doa = sum(1 for o in sub if (o.peak_pnl or 0) <= 0.10)
            np = sum(1 for o in sub if (o.peak_pnl or 0) <= 0)
            conf = {}
            for o in sub:
                c = o.confidence or 'UNKNOWN'
                conf[c] = conf.get(c, 0) + 1
            rows.append({
                'range': label,
                'tag': tag,
                'count': n,
                'win_rate': round(wins / n * 100, 1),
                'avg_pnl_pct': round(avg_pnl_pct, 4),
                'avg_pnl_usd': round(total_pnl / n, 2),
                'total_pnl_usd': round(total_pnl, 2),
                'avg_peak_pct': round(avg_peak, 4),
                'doa_count': doa,
                'doa_pct': round(doa / n * 100, 1),
                'np_count': np,
                'np_pct': round(np / n * 100, 1),
                'by_confidence': conf,
            })
        return rows

    return {
        'longs': _bucket_for_direction('LONG'),
        'shorts': _bucket_for_direction('SHORT'),
        'pool_size': len(closed),
    }


def _compute_ema13_extension_pvol_crosstab(orders):
    """Cross-tab: Entry Extension (directional, positive = late) × Pair Vol Ratio.

    Per CLAUDE.md May 13 PM hypothesis: high extension + high pvol = exhaustion.
    """
    closed = [o for o in orders if (o.status == 'CLOSED') and o.entry_dist_from_ema13_pct is not None and o.entry_pair_volume_ratio is not None]
    if not closed:
        return {"longs": [], "shorts": [], "pool_size": 0}

    ext_buckets = [
        ('< 0%', -99, 0.0),
        ('0 to +0.20%', 0.0, 0.20),
        ('+0.20 to +0.40%', 0.20, 0.40),
        ('+0.40 to +0.60%', 0.40, 0.60),
        ('> +0.60%', 0.60, 99),
    ]
    pvol_buckets = [
        ('< 0.95', 0.0, 0.95),
        ('0.95-1.10', 0.95, 1.10),
        ('1.10-1.25', 1.10, 1.25),
        ('> 1.25', 1.25, 99),
    ]

    def _crosstab_for(direction):
        rows = []
        dir_orders = [o for o in closed if o.direction == direction]
        for ext_label, ext_lo, ext_hi in ext_buckets:
            for pv_label, pv_lo, pv_hi in pvol_buckets:
                # Direction-aware extension
                if direction == 'LONG':
                    sub = [o for o in dir_orders if ext_lo <= o.entry_dist_from_ema13_pct < ext_hi and pv_lo <= o.entry_pair_volume_ratio < pv_hi]
                else:
                    sub = [o for o in dir_orders if ext_lo <= -o.entry_dist_from_ema13_pct < ext_hi and pv_lo <= o.entry_pair_volume_ratio < pv_hi]
                if not sub:
                    continue
                n = len(sub)
                wins = sum(1 for o in sub if (o.pnl or 0) > 0)
                total_pnl = sum(o.pnl or 0 for o in sub)
                avg_pnl_pct = sum(o.pnl_percentage or 0 for o in sub) / n
                np = sum(1 for o in sub if (o.peak_pnl or 0) <= 0)
                rows.append({
                    'extension': ext_label,
                    'pvol_ratio': pv_label,
                    'count': n,
                    'win_rate': round(wins / n * 100, 1),
                    'avg_pnl_pct': round(avg_pnl_pct, 4),
                    'avg_pnl_usd': round(total_pnl / n, 2),
                    'total_pnl_usd': round(total_pnl, 2),
                    'np_count': np,
                    'np_pct': round(np / n * 100, 1),
                })
        return rows

    return {
        'longs': _crosstab_for('LONG'),
        'shorts': _crosstab_for('SHORT'),
        'pool_size': len(closed),
    }


def _compute_ema13_extension_adxdelta_crosstab(orders):
    """Cross-tab: Entry Extension × ADX Delta.

    Tests: late entries (high extension) combined with accelerating
    momentum (high ADX delta) = pure exhaustion signature.
    """
    closed = [o for o in orders if (o.status == 'CLOSED') and o.entry_dist_from_ema13_pct is not None and o.entry_adx_delta is not None]
    if not closed:
        return {"longs": [], "shorts": [], "pool_size": 0}

    ext_buckets = [
        ('< 0%', -99, 0.0),
        ('0 to +0.20%', 0.0, 0.20),
        ('+0.20 to +0.40%', 0.20, 0.40),
        ('+0.40 to +0.60%', 0.40, 0.60),
        ('> +0.60%', 0.60, 99),
    ]
    adxd_buckets = [
        ('< 0.3', -99, 0.3),
        ('0.3-0.7', 0.3, 0.7),
        ('0.7-1.2', 0.7, 1.2),
        ('1.2-1.8', 1.2, 1.8),
        ('> 1.8', 1.8, 99),
    ]

    def _crosstab_for(direction):
        rows = []
        dir_orders = [o for o in closed if o.direction == direction]
        for ext_label, ext_lo, ext_hi in ext_buckets:
            for adxd_label, adxd_lo, adxd_hi in adxd_buckets:
                if direction == 'LONG':
                    sub = [o for o in dir_orders if ext_lo <= o.entry_dist_from_ema13_pct < ext_hi and adxd_lo <= o.entry_adx_delta < adxd_hi]
                else:
                    sub = [o for o in dir_orders if ext_lo <= -o.entry_dist_from_ema13_pct < ext_hi and adxd_lo <= o.entry_adx_delta < adxd_hi]
                if not sub:
                    continue
                n = len(sub)
                wins = sum(1 for o in sub if (o.pnl or 0) > 0)
                total_pnl = sum(o.pnl or 0 for o in sub)
                avg_pnl_pct = sum(o.pnl_percentage or 0 for o in sub) / n
                np = sum(1 for o in sub if (o.peak_pnl or 0) <= 0)
                rows.append({
                    'extension': ext_label,
                    'adx_delta': adxd_label,
                    'count': n,
                    'win_rate': round(wins / n * 100, 1),
                    'avg_pnl_pct': round(avg_pnl_pct, 4),
                    'avg_pnl_usd': round(total_pnl / n, 2),
                    'total_pnl_usd': round(total_pnl, 2),
                    'np_count': np,
                    'np_pct': round(np / n * 100, 1),
                })
        return rows

    return {
        'longs': _crosstab_for('LONG'),
        'shorts': _crosstab_for('SHORT'),
        'pool_size': len(closed),
    }


def _compute_ema13_extension_pair_adx_crosstab(orders):
    """Cross-tab: Entry Extension × Pair ADX (May 24).

    Tests whether the extension failure modes are conditional on
    pair-level trend strength. Hypothesis: high extension + low pair ADX
    = chasing weak trend (high failure); high extension + high pair ADX
    = confirmed momentum (better odds).
    """
    closed = [o for o in orders
              if (o.status == 'CLOSED')
              and o.entry_dist_from_ema13_pct is not None
              and o.entry_adx is not None]
    if not closed:
        return {"longs": [], "shorts": [], "pool_size": 0}

    ext_buckets = [
        ('< 0%', -99, 0.0),
        ('0 to +0.20%', 0.0, 0.20),
        ('+0.20 to +0.40%', 0.20, 0.40),
        ('+0.40 to +0.60%', 0.40, 0.60),
        ('+0.60 to +0.80%', 0.60, 0.80),
        ('+0.80 to +1.00%', 0.80, 1.00),
        ('> +1.00%', 1.00, 99),
    ]
    # Pair ADX bins — match standard analytics
    adx_buckets = [
        ('< 15', 0, 15),
        ('15-18', 15, 18),
        ('18-22', 18, 22),
        ('22-25', 22, 25),
        ('25-28', 25, 28),
        ('28-30', 28, 30),
        ('30-33', 30, 33),
        ('> 33', 33, 99),
    ]

    def _crosstab_for(direction):
        rows = []
        dir_orders = [o for o in closed if o.direction == direction]
        for ext_label, ext_lo, ext_hi in ext_buckets:
            for adx_label, adx_lo, adx_hi in adx_buckets:
                if direction == 'LONG':
                    sub = [o for o in dir_orders
                           if ext_lo <= o.entry_dist_from_ema13_pct < ext_hi
                           and adx_lo <= o.entry_adx < adx_hi]
                else:
                    sub = [o for o in dir_orders
                           if ext_lo <= -o.entry_dist_from_ema13_pct < ext_hi
                           and adx_lo <= o.entry_adx < adx_hi]
                if not sub:
                    continue
                n = len(sub)
                wins = sum(1 for o in sub if (o.pnl or 0) > 0)
                total_pnl = sum(o.pnl or 0 for o in sub)
                avg_pnl_pct = sum(o.pnl_percentage or 0 for o in sub) / n
                np = sum(1 for o in sub if (o.peak_pnl or 0) <= 0)
                rows.append({
                    'extension': ext_label,
                    'pair_adx': adx_label,
                    'count': n,
                    'win_rate': round(wins / n * 100, 1),
                    'avg_pnl_pct': round(avg_pnl_pct, 4),
                    'avg_pnl_usd': round(total_pnl / n, 2),
                    'total_pnl_usd': round(total_pnl, 2),
                    'np_count': np,
                    'np_pct': round(np / n * 100, 1),
                })
        return rows

    return {
        'longs': _crosstab_for('LONG'),
        'shorts': _crosstab_for('SHORT'),
        'pool_size': len(closed),
    }


# BTC Market Extension / BTC Late Regime Risk (May 14) — macro counterpart of pair extension.
# Tests whether losses cluster when BTC itself is stretched (price far from BTC EMA13),
# and especially when both BTC and pair are extended simultaneously (double-stretch).

def _compute_btc_extension_performance(orders):
    """Single-dim bucketing of BTC Market Extension by direction.

    Direction-aware (same as pair extension):
    - LONG: extension = entry_btc_dist_from_ema13_pct (positive = BTC above EMA13)
    - SHORT: extension = -entry_btc_dist_from_ema13_pct (positive = BTC below EMA13)

    Positive extension = BTC stretched within the move = market late-entry risk.
    """
    closed = [o for o in orders if (o.status == 'CLOSED') and getattr(o, 'entry_btc_dist_from_ema13_pct', None) is not None]
    if not closed:
        return {"longs": [], "shorts": [], "pool_size": 0}

    buckets = [
        ('< -0.20%', -99, -0.20, 'pullback'),
        ('-0.20 to -0.10%', -0.20, -0.10, 'pullback'),
        ('-0.10 to 0%', -0.10, 0.0, 'near mean'),
        ('0 to +0.10%', 0.0, 0.10, 'mild late'),
        ('+0.10 to +0.20%', 0.10, 0.20, 'late'),
        ('+0.20 to +0.40%', 0.20, 0.40, 'extended'),
        ('+0.40 to +0.60%', 0.40, 0.60, 'very extended'),
        ('> +0.60%', 0.60, 99, 'extreme'),
    ]

    def _bucket_for_direction(direction):
        rows = []
        dir_orders = [o for o in closed if o.direction == direction]
        for label, lo, hi, tag in buckets:
            if direction == 'LONG':
                sub = [o for o in dir_orders if lo <= o.entry_btc_dist_from_ema13_pct < hi]
            else:
                sub = [o for o in dir_orders if lo <= -o.entry_btc_dist_from_ema13_pct < hi]
            if not sub:
                continue
            n = len(sub)
            wins = sum(1 for o in sub if (o.pnl or 0) > 0)
            total_pnl = sum(o.pnl or 0 for o in sub)
            avg_pnl_pct = sum(o.pnl_percentage or 0 for o in sub) / n
            avg_peak = sum(o.peak_pnl or 0 for o in sub) / n
            doa = sum(1 for o in sub if (o.peak_pnl or 0) <= 0.10)
            np = sum(1 for o in sub if (o.peak_pnl or 0) <= 0)
            conf = {}
            for o in sub:
                c = o.confidence or 'UNKNOWN'
                conf[c] = conf.get(c, 0) + 1
            rows.append({
                'range': label,
                'tag': tag,
                'count': n,
                'win_rate': round(wins / n * 100, 1),
                'avg_pnl_pct': round(avg_pnl_pct, 4),
                'avg_pnl_usd': round(total_pnl / n, 2),
                'total_pnl_usd': round(total_pnl, 2),
                'avg_peak_pct': round(avg_peak, 4),
                'doa_count': doa,
                'doa_pct': round(doa / n * 100, 1),
                'np_count': np,
                'np_pct': round(np / n * 100, 1),
                'by_confidence': conf,
            })
        return rows

    return {
        'longs': _bucket_for_direction('LONG'),
        'shorts': _bucket_for_direction('SHORT'),
        'pool_size': len(closed),
    }


def _compute_btc_extension_globalvol_crosstab(orders):
    """Cross-tab: BTC Market Extension × Global Volume Ratio.

    Market climax detector: BTC stretched + global volume spiking = whole market
    may be at exhaustion. Macro version of Pair Extension × Pair Volume Ratio.
    """
    closed = [o for o in orders if (o.status == 'CLOSED')
              and getattr(o, 'entry_btc_dist_from_ema13_pct', None) is not None
              and getattr(o, 'entry_global_volume_ratio', None) is not None]
    if not closed:
        return {"longs": [], "shorts": [], "pool_size": 0}

    ext_buckets = [
        ('< 0%', -99, 0.0),
        ('0 to +0.20%', 0.0, 0.20),
        ('+0.20 to +0.40%', 0.20, 0.40),
        ('+0.40 to +0.60%', 0.40, 0.60),
        ('> +0.60%', 0.60, 99),
    ]
    gvol_buckets = [
        ('< 0.85', 0.0, 0.85),
        ('0.85-1.00', 0.85, 1.00),
        ('1.00-1.20', 1.00, 1.20),
        ('> 1.20', 1.20, 99),
    ]

    def _crosstab_for(direction):
        rows = []
        dir_orders = [o for o in closed if o.direction == direction]
        for ext_label, ext_lo, ext_hi in ext_buckets:
            for gv_label, gv_lo, gv_hi in gvol_buckets:
                if direction == 'LONG':
                    sub = [o for o in dir_orders if ext_lo <= o.entry_btc_dist_from_ema13_pct < ext_hi and gv_lo <= o.entry_global_volume_ratio < gv_hi]
                else:
                    sub = [o for o in dir_orders if ext_lo <= -o.entry_btc_dist_from_ema13_pct < ext_hi and gv_lo <= o.entry_global_volume_ratio < gv_hi]
                if not sub:
                    continue
                n = len(sub)
                wins = sum(1 for o in sub if (o.pnl or 0) > 0)
                total_pnl = sum(o.pnl or 0 for o in sub)
                avg_pnl_pct = sum(o.pnl_percentage or 0 for o in sub) / n
                np = sum(1 for o in sub if (o.peak_pnl or 0) <= 0)
                rows.append({
                    'btc_extension': ext_label,
                    'global_vol': gv_label,
                    'count': n,
                    'win_rate': round(wins / n * 100, 1),
                    'avg_pnl_pct': round(avg_pnl_pct, 4),
                    'avg_pnl_usd': round(total_pnl / n, 2),
                    'total_pnl_usd': round(total_pnl, 2),
                    'np_count': np,
                    'np_pct': round(np / n * 100, 1),
                })
        return rows

    return {
        'longs': _crosstab_for('LONG'),
        'shorts': _crosstab_for('SHORT'),
        'pool_size': len(closed),
    }


def _compute_btc_extension_pair_extension_crosstab(orders):
    """Cross-tab: BTC Extension × Pair Extension — DOUBLE-STRETCH DETECTOR.

    The highest-information-value cell of the new BTC dimension: are losses
    concentrated when BOTH market and pair are stretched simultaneously?
    """
    closed = [o for o in orders if (o.status == 'CLOSED')
              and getattr(o, 'entry_btc_dist_from_ema13_pct', None) is not None
              and getattr(o, 'entry_dist_from_ema13_pct', None) is not None]
    if not closed:
        return {"longs": [], "shorts": [], "pool_size": 0}

    btc_ext_buckets = [
        ('< 0%', -99, 0.0),
        ('0 to +0.20%', 0.0, 0.20),
        ('+0.20 to +0.40%', 0.20, 0.40),
        ('> +0.40%', 0.40, 99),
    ]
    pair_ext_buckets = [
        ('< 0%', -99, 0.0),
        ('0 to +0.20%', 0.0, 0.20),
        ('+0.20 to +0.40%', 0.20, 0.40),
        ('+0.40 to +0.60%', 0.40, 0.60),
        ('+0.60 to +0.80%', 0.60, 0.80),
        ('+0.80 to +1.00%', 0.80, 1.00),
        ('> +1.00%', 1.00, 99),
    ]

    def _crosstab_for(direction):
        rows = []
        dir_orders = [o for o in closed if o.direction == direction]
        for btc_label, btc_lo, btc_hi in btc_ext_buckets:
            for pair_label, pair_lo, pair_hi in pair_ext_buckets:
                if direction == 'LONG':
                    sub = [o for o in dir_orders
                           if btc_lo <= o.entry_btc_dist_from_ema13_pct < btc_hi
                           and pair_lo <= o.entry_dist_from_ema13_pct < pair_hi]
                else:
                    sub = [o for o in dir_orders
                           if btc_lo <= -o.entry_btc_dist_from_ema13_pct < btc_hi
                           and pair_lo <= -o.entry_dist_from_ema13_pct < pair_hi]
                if not sub:
                    continue
                n = len(sub)
                wins = sum(1 for o in sub if (o.pnl or 0) > 0)
                total_pnl = sum(o.pnl or 0 for o in sub)
                avg_pnl_pct = sum(o.pnl_percentage or 0 for o in sub) / n
                np = sum(1 for o in sub if (o.peak_pnl or 0) <= 0)
                rows.append({
                    'btc_extension': btc_label,
                    'pair_extension': pair_label,
                    'count': n,
                    'win_rate': round(wins / n * 100, 1),
                    'avg_pnl_pct': round(avg_pnl_pct, 4),
                    'avg_pnl_usd': round(total_pnl / n, 2),
                    'total_pnl_usd': round(total_pnl, 2),
                    'np_count': np,
                    'np_pct': round(np / n * 100, 1),
                })
        return rows

    return {
        'longs': _crosstab_for('LONG'),
        'shorts': _crosstab_for('SHORT'),
        'pool_size': len(closed),
    }


# BTC 1h Slope (May 14) — higher-TF macro context. Three analytics surfaces:
# 1. Single-dim performance by 1h slope (signed buckets)
# 2. 5m × 1h slope alignment cross-tab (the diagnostic — Aligned/Opposite/Flat)
# 3. 1h slope × BTC ADX cross-tab

BTC_OFF24H_BUCKETS = [('within 0.8% of high', 0.0, 0.8), ('0.8 to 2% below', 0.8, 2.0), ('2 to 4% below', 2.0, 4.0), ('> 4% below high', 4.0, 1e9)]  # in DISTANCE-BELOW units (the stamped column is ≤0: bucket on −value so the −2% gate edge lands on the refused side)
BTC_OFF24LO_BUCKETS = [('<= 0.5% above low', -1e9, 0.5), ('0.5 to 1%', 0.5, 1.0), ('1 to 2%', 1.0, 2.0), ('2 to 4%', 2.0, 4.0), ('> 4% above low', 4.0, 1e9)]


def _range_bucket(value, buckets):
    """Sep 16: half-open [lo, hi) bucket lookup for the BTC 24h-range dimension tables (pure; tested)."""
    if value is None:
        return None
    for lbl, lo, hi in buckets:
        if lo <= value < hi:
            return lbl
    return None


def _off24h_bucket(value):
    """Bucket for `entry_btc_off24h_pct` (≤0 = % below the 24h high): distance-below units, so −2.0 → '2 to 4% below' (refused by the bull gate)."""
    return None if value is None else _range_bucket(-float(value), BTC_OFF24H_BUCKETS)


def _compute_btc_range_performance(orders, col, buckets):
    """Sep 16 (operator): performance by BTC's position in its 24h range at entry — `entry_btc_off24h_pct`
    (% below the 24h high) or `entry_btc_off24lo_pct` (% above the 24h low) — longs/shorts, same row shape as
    the 1h-slope table so the UI renderer and exports are shared. Stamped on every fill since the Sep-16 deploy."""
    closed = [o for o in orders if o.status == 'CLOSED' and getattr(o, col, None) is not None]
    if not closed:
        return {'longs': [], 'shorts': [], 'pool_size': 0}
    def _for(direction):
        rows = []
        dir_o = [o for o in closed if o.direction == direction]
        for lbl, lo, hi in buckets:
            sub = [o for o in dir_o if (_off24h_bucket(getattr(o, col)) if col == 'entry_btc_off24h_pct' else _range_bucket(getattr(o, col), buckets)) == lbl]
            if not sub:
                continue
            n = len(sub)
            wins = sum(1 for o in sub if (o.pnl or 0) > 0)
            tot = sum(o.pnl or 0 for o in sub)
            avg_pct = sum(o.pnl_percentage or 0 for o in sub) / n
            avg_peak = sum(o.peak_pnl or 0 for o in sub) / n
            np_ct = sum(1 for o in sub if (o.peak_pnl or 0) <= 0)
            rows.append({'range': lbl, 'count': n, 'win_rate': round(wins / n * 100, 1),
                         'avg_pnl_pct': round(avg_pct, 4), 'avg_pnl_usd': round(tot / n, 2),
                         'total_pnl_usd': round(tot, 2), 'avg_peak_pct': round(avg_peak, 4),
                         'np_count': np_ct, 'np_pct': round(np_ct / n * 100, 1)})
        return rows
    return {'longs': _for('LONG'), 'shorts': _for('SHORT'), 'pool_size': len(closed)}


def _compute_btc_1h_slope_performance(orders):
    closed = [o for o in orders if o.status == 'CLOSED' and getattr(o, 'entry_btc_1h_slope', None) is not None]
    if not closed:
        return {'longs': [], 'shorts': [], 'pool_size': 0}
    # Finer granularity in both negative and positive ranges to surface the
    # actual inflection point (May 14 — earlier table lumped <-0.20% which
    # hid potential signal in the deep-bear zone).
    buckets = [
        ('< -0.40%', -99, -0.40),
        ('-0.40 to -0.30%', -0.40, -0.30),
        ('-0.30 to -0.20%', -0.30, -0.20),
        ('-0.20 to -0.15%', -0.20, -0.15),
        ('-0.15 to -0.10%', -0.15, -0.10),
        ('-0.10 to -0.05%', -0.10, -0.05),
        ('-0.05 to 0%', -0.05, 0.0),
        ('0 to +0.05%', 0.0, 0.05),
        ('+0.05 to +0.10%', 0.05, 0.10),
        ('+0.10 to +0.15%', 0.10, 0.15),
        ('+0.15 to +0.20%', 0.15, 0.20),
        ('+0.20 to +0.30%', 0.20, 0.30),
        ('+0.30 to +0.40%', 0.30, 0.40),
        ('> +0.40%', 0.40, 99),
    ]
    def _for(direction):
        rows = []
        dir_o = [o for o in closed if o.direction == direction]
        for lbl, lo, hi in buckets:
            sub = [o for o in dir_o if lo <= o.entry_btc_1h_slope < hi]
            if not sub: continue
            n = len(sub)
            wins = sum(1 for o in sub if (o.pnl or 0) > 0)
            tot = sum(o.pnl or 0 for o in sub)
            avg_pct = sum(o.pnl_percentage or 0 for o in sub) / n
            avg_peak = sum(o.peak_pnl or 0 for o in sub) / n
            np_ct = sum(1 for o in sub if (o.peak_pnl or 0) <= 0)
            rows.append({
                'range': lbl, 'count': n, 'win_rate': round(wins/n*100, 1),
                'avg_pnl_pct': round(avg_pct, 4), 'avg_pnl_usd': round(tot/n, 2),
                'total_pnl_usd': round(tot, 2), 'avg_peak_pct': round(avg_peak, 4),
                'np_count': np_ct, 'np_pct': round(np_ct/n*100, 1),
            })
        return rows
    return {'longs': _for('LONG'), 'shorts': _for('SHORT'), 'pool_size': len(closed)}


def _compute_btc_5m_1h_slope_alignment_crosstab(orders):
    """5m × 1h BTC slope alignment cross-tab.

    Categories:
    - Aligned: 5m and 1h slope same sign AND both magnitudes >= flat_threshold
    - Opposite: 5m and 1h slope opposite signs (both magnitudes >= flat_threshold)
    - 5m flat: |5m slope| < flat_threshold (1h drives direction)
    - 1h flat: |1h slope| < flat_threshold (5m drives, no macro context)
    - Both flat: both within flat_threshold

    flat_threshold = 0.02% (matches existing macro_trend_flat_threshold).
    """
    closed = [o for o in orders if o.status == 'CLOSED'
              and getattr(o, 'entry_btc_1h_slope', None) is not None
              and getattr(o, 'entry_btc_ema20_slope', None) is not None]
    if not closed:
        return {'longs': [], 'shorts': [], 'pool_size': 0}
    flat = 0.02

    def _classify(s5, s1):
        f5 = abs(s5) < flat
        f1 = abs(s1) < flat
        if f5 and f1: return 'Both flat'
        if f5: return f'5m flat / 1h {"up" if s1 > 0 else "down"}'
        if f1: return f'5m {"up" if s5 > 0 else "down"} / 1h flat'
        # Both directional
        if (s5 > 0 and s1 > 0): return 'Aligned UP'
        if (s5 < 0 and s1 < 0): return 'Aligned DOWN'
        if s5 < 0 and s1 > 0: return '5m DOWN / 1h UP (counter-trend)'
        return '5m UP / 1h DOWN (counter-trend)'

    def _for(direction):
        rows = []
        dir_o = [o for o in closed if o.direction == direction]
        buckets = {}
        for o in dir_o:
            cat = _classify(o.entry_btc_ema20_slope, o.entry_btc_1h_slope)
            buckets.setdefault(cat, []).append(o)
        # Preserve a consistent display order
        order = ['Aligned UP', 'Aligned DOWN', '5m UP / 1h DOWN (counter-trend)',
                 '5m DOWN / 1h UP (counter-trend)', '5m flat / 1h up', '5m flat / 1h down',
                 '5m up / 1h flat', '5m down / 1h flat', 'Both flat']
        for cat in order:
            sub = buckets.get(cat, [])
            if not sub: continue
            n = len(sub)
            wins = sum(1 for o in sub if (o.pnl or 0) > 0)
            tot = sum(o.pnl or 0 for o in sub)
            avg_pct = sum(o.pnl_percentage or 0 for o in sub) / n
            np_ct = sum(1 for o in sub if (o.peak_pnl or 0) <= 0)
            rows.append({
                'alignment': cat, 'count': n, 'win_rate': round(wins/n*100, 1),
                'avg_pnl_pct': round(avg_pct, 4), 'total_pnl_usd': round(tot, 2),
                'avg_pnl_usd': round(tot/n, 2),
                'np_count': np_ct, 'np_pct': round(np_ct/n*100, 1),
            })
        return rows
    return {'longs': _for('LONG'), 'shorts': _for('SHORT'), 'pool_size': len(closed)}


def _compute_btc_1h_30m_rsi_direction_crosstab(orders):
    """BTC 1h × 30m RSI Direction 2D cross-tab (May 26, 2026 evening).

    Surfaces multi-timeframe BTC RSI direction patterns invisible in
    single-dim tables. Per CLAUDE.md May 26 watchlist:
    - SHORT 1h Falling × 30m Rising = cleanest winner cell
    - SHORT 1h Falling × 30m Falling = dominant losing cohort (R:R asymmetry)
    - LONG 1h Rising × 30m Rising = dominant LONG losing cohort

    Direction classification: simple Rising/Falling (current > prev) with
    Flat only when exactly equal (rare). Matches dashboard convention.
    """
    closed = [o for o in orders if o.status == 'CLOSED'
              and getattr(o, 'entry_btc_rsi', None) is not None
              and getattr(o, 'entry_btc_rsi_prev6', None) is not None
              and getattr(o, 'entry_btc_rsi_1h', None) is not None
              and getattr(o, 'entry_btc_rsi_1h_prev', None) is not None]
    if not closed:
        return {'longs': [], 'shorts': [], 'pool_size': 0}

    def _cls(curr, prev):
        if curr > prev: return 'Rising'
        if curr < prev: return 'Falling'
        return 'Flat'

    def _for(direction):
        rows = []
        dir_o = [o for o in closed if o.direction == direction]
        buckets = {}
        for o in dir_o:
            d30 = _cls(o.entry_btc_rsi, o.entry_btc_rsi_prev6)
            d1h = _cls(o.entry_btc_rsi_1h, o.entry_btc_rsi_1h_prev)
            key = (d1h, d30)
            buckets.setdefault(key, []).append(o)
        # Display order: 1h Rising/Falling/Flat × 30m Rising/Falling/Flat
        order = [
            ('Rising', 'Rising'), ('Rising', 'Falling'), ('Rising', 'Flat'),
            ('Falling', 'Rising'), ('Falling', 'Falling'), ('Falling', 'Flat'),
            ('Flat', 'Rising'), ('Flat', 'Falling'), ('Flat', 'Flat'),
        ]
        for (d1h, d30) in order:
            sub = buckets.get((d1h, d30), [])
            if not sub: continue
            n = len(sub)
            wins = sum(1 for o in sub if (o.pnl or 0) > 0)
            tot = sum(o.pnl or 0 for o in sub)
            avg_pct = sum(o.pnl_percentage or 0 for o in sub) / n
            np_ct = sum(1 for o in sub if (o.peak_pnl or 0) <= 0.005)
            rows.append({
                'dir_1h': d1h, 'dir_30m': d30, 'count': n,
                'win_rate': round(wins/n*100, 1),
                'avg_pnl_pct': round(avg_pct, 4),
                'total_pnl_usd': round(tot, 2),
                'avg_pnl_usd': round(tot/n, 2),
                'np_count': np_ct, 'np_pct': round(np_ct/n*100, 1),
            })
        return rows
    return {'longs': _for('LONG'), 'shorts': _for('SHORT'), 'pool_size': len(closed)}


def _compute_btc_atr_adx_crosstab(orders):
    """BTC ATR × BTC ADX 2D cross-tab (May 22, 2026).
    Surfaces the SHORT killer cell (BTC ATR <0.10 × BTC ADX ≥30 = 3t/33% WR/-$159
    cross-batch) vs adjacent winner zones, and reveals the asymmetric LONG mirror
    (same cell wins for LONGs)."""
    closed = [o for o in orders if o.status == 'CLOSED'
              and getattr(o, 'entry_btc_atr_pct', None) is not None
              and o.entry_btc_adx is not None]
    if not closed:
        return {'longs': [], 'shorts': [], 'pool_size': 0}
    atr_bk = [('<0.10%', 0.0, 0.10), ('0.10-0.15%', 0.10, 0.15),
              ('0.15-0.20%', 0.15, 0.20), ('0.20-0.30%', 0.20, 0.30),
              ('≥0.30%', 0.30, 99)]
    adx_bk = [('<18', 0, 18), ('18-22', 18, 22), ('22-25', 22, 25),
              ('25-30', 25, 30), ('30-35', 30, 35), ('≥35', 35, 999)]
    def _for(direction):
        rows = []
        dir_o = [o for o in closed if o.direction == direction]
        for atrl, atrlo, atrhi in atr_bk:
            for axl, axlo, axhi in adx_bk:
                sub = [o for o in dir_o
                       if atrlo <= (o.entry_btc_atr_pct or 0) < atrhi
                       and axlo <= (o.entry_btc_adx or 0) < axhi]
                if not sub: continue
                n = len(sub)
                wins = sum(1 for o in sub if (o.pnl or 0) > 0)
                tot = sum(o.pnl or 0 for o in sub)
                avg_pct = sum(o.pnl_percentage or 0 for o in sub) / n
                np_ct = sum(1 for o in sub if (o.peak_pnl or 0) <= 0)
                rows.append({
                    'btc_atr': atrl, 'btc_adx': axl, 'count': n,
                    'win_rate': round(wins/n*100, 1),
                    'avg_pnl_pct': round(avg_pct, 4),
                    'total_pnl_usd': round(tot, 2),
                    'np_count': np_ct, 'np_pct': round(np_ct/n*100, 1),
                })
        return rows
    return {'longs': _for('LONG'), 'shorts': _for('SHORT'), 'pool_size': len(closed)}


def _compute_btc_1h_slope_adx_crosstab(orders):
    closed = [o for o in orders if o.status == 'CLOSED'
              and getattr(o, 'entry_btc_1h_slope', None) is not None
              and o.entry_btc_adx is not None]
    if not closed:
        return {'longs': [], 'shorts': [], 'pool_size': 0}
    slope_bk = [('< -0.10%', -99, -0.10), ('-0.10 to 0%', -0.10, 0.0),
                ('0 to +0.10%', 0.0, 0.10), ('+0.10 to +0.20%', 0.10, 0.20),
                ('> +0.20%', 0.20, 99)]
    adx_bk = [('15-20', 15, 20), ('20-25', 20, 25), ('25-30', 25, 30),
              ('30-35', 30, 35), ('≥35', 35, 99)]
    def _for(direction):
        rows = []
        dir_o = [o for o in closed if o.direction == direction]
        for sl, slo, shi in slope_bk:
            for al, alo, ahi in adx_bk:
                sub = [o for o in dir_o if slo <= o.entry_btc_1h_slope < shi and alo <= o.entry_btc_adx < ahi]
                if not sub: continue
                n = len(sub)
                wins = sum(1 for o in sub if (o.pnl or 0) > 0)
                tot = sum(o.pnl or 0 for o in sub)
                avg_pct = sum(o.pnl_percentage or 0 for o in sub) / n
                np_ct = sum(1 for o in sub if (o.peak_pnl or 0) <= 0)
                rows.append({
                    'slope_1h': sl, 'btc_adx': al, 'count': n,
                    'win_rate': round(wins/n*100, 1),
                    'avg_pnl_pct': round(avg_pct, 4),
                    'total_pnl_usd': round(tot, 2),
                    'np_count': np_ct, 'np_pct': round(np_ct/n*100, 1),
                })
        return rows
    return {'longs': _for('LONG'), 'shorts': _for('SHORT'), 'pool_size': len(closed)}


def _compute_pattern_c_validation(orders):
    """Pattern C Tracker validation (May 19, 2026 — observation-only).

    For each (pattern, direction) bucket, count matched trades and report
    WR / Avg P&L % / Total $. The locked promotion gate is N≥30 per
    pattern with WR ≤40% AND Avg P&L % ≤ -0.20% — at that point the
    pattern becomes a filter candidate.

    Patterns (mirror SHORT vs LONG):
      C1: Capitulation chase  — extreme range pos + deep pair gap + ADX accelerating
      C2: Macro counter-trend — BTC trend opposite trade direction
      C3: Stretch exhaustion  — high EMA5 stretch + high pair ADX + range extreme
      C4: Low-vol chop        — low BTC ATR + low BTC ADX + low pair ADX
      C5: Slow Climber Death  — weak ADX + slow accel + flat slope (May 19)
      C6: Macro over-extended — BTC same-direction climactic (May 19)
      C7: Pair Countertrend Bounce — pair stretched + slope-confirmed + mid-range (May 20)
      C8: Oversold/Overbought Chop — range extreme + sharp ADXΔ + no pair trend
          + low BTC vol (May 20-late, hypothesis from C4 deep-dive)
      C9: Low-vol Countertrend Chop — C4 base + MILD countertrend pair_gap
          (May 20-latest, "tight C4-LOSS" sub-pattern from EDEN deep-dive)

    Returns per-pattern rows + ANY-match row + per-direction TOTAL row.
    """
    patterns = ['c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8', 'c9', 'c_any']
    # Batch P&L reference (May 20 latest+8): total $ of every closed trade in the batch
    # regardless of pattern match. Lets per-row "Batch If Shipped" column show what the
    # WHOLE batch P&L would become if THIS pattern's TP+SL fix were shipped alone.
    batch_actual_total_usd = sum((o.pnl or 0) for o in orders if o.status == 'CLOSED')
    pattern_labels = {
        'c1': 'C1 Capitulation chase',
        'c2': 'C2 Macro counter-trend',
        'c3': 'C3 Stretch exhaustion',
        'c4': 'C4 Low-vol chop',
        'c5': 'C5 Slow Climber Death',
        'c6': 'C6 Macro over-extended',
        'c7': 'C7 Pair Countertrend Bounce',
        'c8': 'C8 Oversold/Overbought Chop',
        'c9': 'C9 Low-vol Countertrend Chop',
        'c_any': 'ANY (C1∨…∨C9)',
    }
    # Helper: simulate fixed-TP outcome on a cohort.
    # For each trade: if peak >= tp_threshold, exit at tp_threshold (net %);
    # otherwise use actual pnl_percentage. Returns (sim_total$, fires, saves, kills).
    # Peak_pnl is net of fees per engine convention, so tp_threshold is net %.
    def _sim_tp_cohort(cohort, tp):
        sim_d = 0.0
        actual_d = 0.0
        fires = saves = kills = 0
        for o in cohort:
            nt = o.notional_value or ((o.investment or 0) * (o.leverage or 1))
            actual_pct = o.pnl_percentage or 0
            peak = o.peak_pnl
            actual_d += actual_pct / 100.0 * nt
            if peak is not None and peak >= tp:
                sim_pct = tp
                fires += 1
                if actual_pct <= 0:
                    saves += 1
                elif actual_pct > tp:
                    kills += 1
            else:
                sim_pct = actual_pct
            sim_d += sim_pct / 100.0 * nt
        return actual_d, sim_d, fires, saves, kills

    # Combined TP+SL counterfactual (May 20 latest+7): apply BOTH caps.
    # Uses peak_reached_at vs trough_reached_at to model which fires first.
    # If both would fire, sequence by timestamps; if no timestamps, favor TP
    # (conservative — TP firing is the safer assumption since it's a winner).
    # Returns (actual$, sim$, tp_fires, sl_fires, cut_winners).
    def _sim_combined_cohort(cohort, tp, sl):
        sim_d = 0.0
        actual_d = 0.0
        tp_fires = sl_fires = cut_winners = 0
        for o in cohort:
            nt = o.notional_value or ((o.investment or 0) * (o.leverage or 1))
            actual_pct = o.pnl_percentage or 0
            peak = o.peak_pnl
            trough = o.trough_pnl
            peak_at = getattr(o, 'peak_reached_at', None)
            trough_at = getattr(o, 'trough_reached_at', None)
            actual_d += actual_pct / 100.0 * nt
            tp_would_fire = peak is not None and peak >= tp
            sl_would_fire = trough is not None and trough <= -sl
            if tp_would_fire and sl_would_fire:
                # Both caps eligible — use timestamps to determine which fires first
                if peak_at and trough_at:
                    if peak_at <= trough_at:
                        sim_pct = tp
                        tp_fires += 1
                    else:
                        sim_pct = -sl
                        sl_fires += 1
                        if actual_pct > 0:
                            cut_winners += 1
                else:
                    # No timestamp data — assume TP fires (favorable assumption)
                    sim_pct = tp
                    tp_fires += 1
            elif tp_would_fire:
                sim_pct = tp
                tp_fires += 1
            elif sl_would_fire:
                sim_pct = -sl
                sl_fires += 1
                if actual_pct > 0:
                    cut_winners += 1
            else:
                sim_pct = actual_pct
            sim_d += sim_pct / 100.0 * nt
        return actual_d, sim_d, tp_fires, sl_fires, cut_winners

    # SL counterfactual (May 20 latest+6): cap losses at -sl_threshold% net.
    # For each trade with actual_pct < -sl_threshold → exit at -sl_threshold.
    # Cut-winner detection: trade whose TROUGH crossed -sl_threshold but actual
    # P&L > 0 — tighter SL would have stopped it before recovery. Mirrors the
    # kills metric on TP counterfactual.
    # Returns (actual$, sim$, fires, saves, cut_winners).
    def _sim_sl_cohort(cohort, sl_threshold):
        sim_d = 0.0
        actual_d = 0.0
        fires = saves = cut_winners = 0
        for o in cohort:
            nt = o.notional_value or ((o.investment or 0) * (o.leverage or 1))
            actual_pct = o.pnl_percentage or 0
            trough = o.trough_pnl
            actual_d += actual_pct / 100.0 * nt
            # Cut-winner: ended positive but trough touched the new SL
            if trough is not None and trough <= -sl_threshold and actual_pct > 0:
                cut_winners += 1
                sim_pct = -sl_threshold
                fires += 1
            elif actual_pct < -sl_threshold:
                # Loser worse than new SL → capped at new SL
                sim_pct = -sl_threshold
                fires += 1
                saves += 1
            else:
                sim_pct = actual_pct
            sim_d += sim_pct / 100.0 * nt
        return actual_d, sim_d, fires, saves, cut_winners

    rows = []
    for direction in ('LONG', 'SHORT'):
        for p in patterns:
            attr = f'entry_pattern_{p}_match'
            matched = [o for o in orders
                       if o.direction == direction
                       and getattr(o, attr, None) is True
                       and o.status == 'CLOSED']
            n = len(matched)
            if n == 0:
                continue
            wins = sum(1 for o in matched if (o.pnl or 0) > 0)
            wr = (wins / n * 100) if n > 0 else 0
            # Loser-precision: % of matches that were losers.
            # High loser_precision = pattern is a clean loser detector → filter candidate.
            # Low loser_precision = pattern mostly catches winners → blocking would kill them.
            loser_count = n - wins
            loser_precision_pct = (loser_count / n * 100) if n > 0 else 0
            total_usd = sum((o.pnl or 0) for o in matched)
            # R:R ratio (May 20 latest+5): avg loss $ / avg win $.
            # Lower = better. <2 green, 2-4 amber, >4 red.
            # Reveals the structural asymmetry — high WR with terrible R:R
            # can still net negative (e.g., 80% WR with 1:5 R:R = trap).
            win_sum = sum((o.pnl or 0) for o in matched if (o.pnl or 0) > 0)
            loss_sum_abs = sum(abs(o.pnl or 0) for o in matched if (o.pnl or 0) <= 0)
            avg_win_usd = (win_sum / wins) if wins > 0 else 0
            avg_loss_usd = (loss_sum_abs / loser_count) if loser_count > 0 else 0
            # rr_ratio = avg_loss / avg_win (1:X format — X is the multiple).
            # If no losses, RR is "perfect" (display as "1:0").
            # If no wins, RR is undefined (display as "—").
            if wins == 0:
                rr_ratio = None
            elif loser_count == 0:
                rr_ratio = 0.0  # pure winners — best possible R:R
            else:
                rr_ratio = avg_loss_usd / avg_win_usd if avg_win_usd > 0 else None
            pnls = [o.pnl_percentage for o in matched if o.pnl_percentage is not None]
            avg_pct = (sum(pnls) / len(pnls)) if pnls else 0
            avg_peak = None
            peaks = [o.peak_pnl for o in matched if o.peak_pnl is not None]
            if peaks:
                avg_peak = sum(peaks) / len(peaks)
            np_count = sum(1 for o in matched
                           if o.peak_pnl is not None and o.peak_pnl < 0.05)
            np_rate = (np_count / n * 100) if n > 0 else 0

            # TP counterfactual columns (May 20 — observation-only).
            # Shows what total $ would be if a fixed TP cap was applied to this
            # cohort at 0.05% and 0.10%. NP trades (peak <0.05%) cannot be
            # rescued by TP — only positive-peak trades that retraced get saved.
            # CLAUDE.md May 20-late entry locks decision matrix: ship TP when
            # cohort N≥30, TP-Δ$ ≥ +$80, AND kills ≤ saves/2.
            tp10_actual, tp10_sim, tp10_fires, tp10_saves, tp10_kills = _sim_tp_cohort(matched, 0.10)
            tp10_delta = tp10_sim - tp10_actual
            # Combined TP 0.10 + SL 0.50 counterfactual (May 20 latest+7)
            cb_actual, cb_sim, cb_tp_fires, cb_sl_fires, cb_cut = _sim_combined_cohort(matched, 0.10, 0.50)
            cb_delta = cb_sim - cb_actual

            # SL counterfactual columns (May 20 latest+6 — observation-only).
            # Shows what total $ would be if SL was tightened to -0.50% or -0.60%.
            # Mirror of TP counterfactual:
            #   fires = trades where new SL would activate
            #   saves = losers worse than new SL that get capped earlier
            #   cut_winners = winners whose trough crossed new SL (would have been killed pre-recovery)
            # Decision: ship SL tightening when cohort N≥30, SL-Δ$ ≥ +$100, AND
            # cut_winners ≤ saves/10 (low winner-kill collateral).
            sl50_actual, sl50_sim, sl50_fires, sl50_saves, sl50_cut = _sim_sl_cohort(matched, 0.50)
            sl50_delta = sl50_sim - sl50_actual
            # tp10_sim IS the new total (sum of sim$ across cohort)

            # Verdict per locked gates (CLAUDE.md May 20-latest+4 — BUG FIX:
            # all winner-verdicts now also require positive Avg P&L % AND positive
            # Total $. Previously a cohort with high WR but tiny wins and a few
            # big losses (e.g., 80% WR / +0.008% / -$28) was being labeled
            # "★ Winners cohort" — wrong because a multiplier on that would
            # amplify the net loss. Multipliers can't ship from cohorts that
            # lose money in absolute terms, regardless of how many trades won.
            #
            # The Pattern C tracker identifies BOTH directions of ship action:
            #   - High loser-precision + losing avg → FILTER candidate
            #   - High win-precision + WINNING avg + WINNING $ → MULTIPLIER candidate
            #   - Mixed or "high WR but net losing" → not actionable
            # Order matters: check the strict gates first, then weaker ones.
            if n >= 30 and wr >= 70 and avg_pct >= 0.10 and total_usd > 0:
                # May 20 latest+5: lowered Avg threshold from 0.20% → 0.10%.
                # With BE 0.10 floor the cohort avg can't mechanically reach
                # 0.20% — even 100% WR + avg win 0.10% only gives 0.10% avg.
                verdict = '★ MULTIPLIER CANDIDATE — meets winner ship gate (N≥30, WR≥70%, Avg≥+0.10%, Total$>0)'
            elif n >= 30 and wr <= 40 and avg_pct <= -0.20:
                verdict = '⚠ FILTER CANDIDATE — meets loser ship gate (N≥30, WR≤40%, Avg≤-0.20%)'
            elif n >= 10 and wr >= 60 and avg_pct > 0 and total_usd > 0:
                # Weak winner signal — high WR AND making money. Wait for N≥30.
                verdict = '★ Winners cohort — wait for N≥30 to promote to MULTIPLIER'
            elif n >= 10 and wr >= 60 and (avg_pct <= 0 or total_usd <= 0):
                # NEW verdict (May 20 latest+4): high WR but net losing.
                # Wins are too small or a few large losses dominate.
                # NOT a multiplier candidate — a multiplier would amplify the bleed.
                verdict = '⚠ High WR but net losing — wins too small or losses dominate (NOT MULTIPLIER candidate)'
            elif n >= 10 and wr <= 45 and avg_pct <= -0.15:
                verdict = '⚠ Warning — trending toward FILTER (wait for N≥30)'
            elif n < 10:
                verdict = '⚠ Low N'
            else:
                verdict = '✓ Inconclusive'
            rows.append({
                'direction': direction,
                'pattern': pattern_labels[p],
                'pattern_key': p,
                'n': n,
                'wr': round(wr, 1),
                'avg_pct': round(avg_pct, 3),
                'total_usd': round(total_usd, 2),
                'avg_peak_pct': round(avg_peak, 3) if avg_peak is not None else None,
                'np_count': np_count,
                'np_rate': round(np_rate, 1),
                'loser_count': loser_count,
                'loser_precision_pct': round(loser_precision_pct, 1),
                'avg_win_usd': round(avg_win_usd, 2),
                'avg_loss_usd': round(avg_loss_usd, 2),
                'rr_ratio': round(rr_ratio, 2) if rr_ratio is not None else None,
                # TP counterfactual columns
                'tp10_new_total_usd': round(tp10_sim, 2),
                'tp10_delta_usd': round(tp10_delta, 2),
                'tp10_fires': tp10_fires,
                'tp10_saves': tp10_saves,
                'tp10_kills': tp10_kills,
                # Combined TP+SL counterfactual (May 20 latest+7)
                'combined_new_total_usd': round(cb_sim, 2),
                'combined_delta_usd': round(cb_delta, 2),
                'combined_tp_fires': cb_tp_fires,
                'combined_sl_fires': cb_sl_fires,
                'combined_cut_winners': cb_cut,
                # SL counterfactual columns (May 20 latest+6)
                'sl50_new_total_usd': round(sl50_sim, 2),
                'sl50_delta_usd': round(sl50_delta, 2),
                'sl50_fires': sl50_fires,
                'sl50_saves': sl50_saves,
                'sl50_cut_winners': sl50_cut,
                # Batch P&L reference (May 20 latest+8): single-pattern ship projection.
                # batch_actual is constant on every row (whole-batch P&L); batch_if_shipped
                # shows what whole-batch P&L would become if this pattern's TP+SL fix
                # shipped alone (using combined_delta as the realistic dual-cap delta).
                'batch_actual_total_usd': round(batch_actual_total_usd, 2),
                'batch_if_shipped_usd': round(batch_actual_total_usd + cb_delta, 2),
                'verdict': verdict,
            })
    return rows


def _compute_pattern_w_match(o):
    """Pattern W (winner tracker) signature matching — computed at report time.

    Unlike Pattern C which stores per-trade match flags on Order, Pattern W
    evaluates signatures from already-captured entry features. This is
    LIGHTER than Pattern C's design (no schema, no engine touchpoints, no
    migration). When a Pattern W signature graduates to multiplier ship, we'd
    add per-trade capture for that specific signature at that point.

    Pattern W signatures — designed FROM cross-batch winner analysis (May 20),
    targeting the multiplier-candidate framework:
      W1: HighConv trend continuation — strong ADX + accel + stretch
      W2: Macro tailwind — BTC RSI in sweet spot + BTC ADX committed + gap aligned
      W3: Energetic volatility breakout — BTC ATR high + above-avg pair vol + stretch
      W4: Pullback entry aligned — mid-range + pair gap aligned + ADX not declining
      W5: Confluence — multiple "sweet spot" cells all true simultaneously

    Cross-batch baseline (May 20 latest+2, deduped pool May 4 → today):
      LONG winners: 136 / 252 (54.0% baseline WR)
      SHORT winners: 155 / 258 (60.1% baseline WR)
      Strongest LONG: W2 mod (BTC RSI 55-65 + BTC ADX 22-30) → 71.2% / N=66 ★
      Strongest SHORT: W4 (pullback aligned) → 71.4% / N=14 (small)

    Returns (w1, w2, w3, w4, w5, w_any) booleans.
    Direction-aware: LONG and SHORT use mirrored thresholds.
    """
    direction = o.direction
    if direction not in ('LONG', 'SHORT'):
        return (False, False, False, False, False, False)

    # Safe extraction
    rsi = o.entry_rsi
    adx = o.entry_adx
    adx_delta = getattr(o, 'entry_adx_delta', None)
    stretch = o.entry_ema5_stretch
    rng_pos = getattr(o, 'entry_range_position', None)
    pair_gap = getattr(o, 'entry_pair_ema20_ema50_gap_pct', None)
    btc_rsi = o.entry_btc_rsi
    btc_adx = o.entry_btc_adx
    btc_atr = getattr(o, 'entry_btc_atr_pct', None)
    btc_gap = getattr(o, 'entry_btc_trend_gap_pct', None)
    pair_vol = getattr(o, 'entry_pair_volume_ratio', None)

    def _and(*conds):
        return all(c is True for c in conds)

    if direction == 'LONG':
        w1 = _and(
            adx is not None and adx >= 22,
            adx_delta is not None and adx_delta >= 0.5,
            stretch is not None and stretch >= 0.16,
        )
        w2 = _and(
            btc_rsi is not None and 50 <= btc_rsi <= 65,
            btc_adx is not None and btc_adx >= 22,
            btc_gap is not None and btc_gap >= 0.10,
        )
        w3 = _and(
            btc_atr is not None and btc_atr >= 0.20,
            pair_vol is not None and pair_vol >= 1.20,
            stretch is not None and stretch >= 0.20,
        )
        w4 = _and(
            rng_pos is not None and 40 <= rng_pos <= 75,
            pair_gap is not None and pair_gap >= 0.10,
            adx_delta is not None and adx_delta >= 0,
        )
        w5 = _and(
            btc_adx is not None and 22 <= btc_adx <= 30,
            btc_rsi is not None and 55 <= btc_rsi <= 65,
            adx is not None and 22 <= adx <= 30,
            stretch is not None and 0.16 <= stretch <= 0.25,
        )
    else:  # SHORT
        w1 = _and(
            adx is not None and adx >= 22,
            adx_delta is not None and adx_delta >= 0.5,
            stretch is not None and stretch >= 0.20,
        )
        w2 = _and(
            btc_rsi is not None and 30 <= btc_rsi <= 45,
            btc_adx is not None and btc_adx >= 22,
            btc_gap is not None and btc_gap <= -0.10,
        )
        w3 = _and(
            btc_atr is not None and btc_atr >= 0.20,
            pair_vol is not None and pair_vol >= 1.20,
            stretch is not None and stretch >= 0.25,
        )
        w4 = _and(
            rng_pos is not None and 25 <= rng_pos <= 60,
            pair_gap is not None and pair_gap <= -0.10,
            adx_delta is not None and adx_delta >= 0,
        )
        w5 = _and(
            btc_adx is not None and 22 <= btc_adx <= 30,
            btc_rsi is not None and 30 <= btc_rsi <= 40,
            adx is not None and 22 <= adx <= 30,
            stretch is not None and 0.20 <= stretch <= 0.30,
        )

    # W6 added May 21 (late) — "Mature BTC Bear" SHORT / "Healthy BTC Tailwind" LONG.
    # Cross-batch validated 100% WR on N=25 SHORT / N=14 LONG (post-May-15 pool).
    # Mirror of engine helper in services/trading_engine.py::_compute_pattern_w_match.
    if direction == 'LONG':
        w6 = _and(
            btc_adx is not None and 22 <= btc_adx < 26,
            pair_gap is not None and pair_gap < 0.20,
        )
    else:
        w6 = _and(
            btc_adx is not None and btc_adx >= 32,
        )

    return (w1, w2, w3, w4, w5, w6, (w1 or w2 or w3 or w4 or w5 or w6))


def _compute_pattern_w_validation(orders):
    """Pattern W tracker analytics (May 20 latest+2 — observation-only).

    Symmetric to Pattern C but for WINNER patterns. Returns per (pattern × direction)
    rows with the same column structure as Pattern C tracker:
      - N, WR, AvgP&L%, Total$, AvgPeak%, NP rate
      - Winner-precision (% of matches that won) — mirrored from Loser %
      - Same verdict tiers as Pattern C but optimized for multiplier promotion

    Locked promotion gates (CLAUDE.md May 20 latest+1):
      ★ MULTIPLIER CANDIDATE: N≥30 AND WR≥70% AND Avg P&L%≥+0.20%
      (Cross-batch stability check required before actual ship — see CLAUDE.md)
    """
    patterns = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6', 'w_any']
    pattern_labels = {
        'w1': 'W1 HighConv trend',
        'w2': 'W2 Macro tailwind',
        'w3': 'W3 Energetic volatility',
        'w4': 'W4 Pullback aligned',
        'w5': 'W5 Confluence',
        'w6': 'W6 BTC Tailwind/Bear',
        'w_any': 'ANY (W1∨…∨W6)',
    }
    # Batch P&L reference (May 20 latest+8): mirrors Pattern C — total $ of every
    # closed trade in the batch. Per-row "Batch If Shipped" = batch_actual +
    # mult20_delta (single-row 2.0× multiplier ship projection).
    batch_actual_total_usd = sum((o.pnl or 0) for o in orders if o.status == 'CLOSED')

    # Cache match results per order (compute once)
    order_matches = {}
    for o in orders:
        if o.status == 'CLOSED' and o.direction in ('LONG', 'SHORT'):
            w1, w2, w3, w4, w5, w6, w_any = _compute_pattern_w_match(o)
            order_matches[id(o)] = {
                'w1': w1, 'w2': w2, 'w3': w3, 'w4': w4, 'w5': w5, 'w6': w6, 'w_any': w_any
            }

    rows = []
    for direction in ('LONG', 'SHORT'):
        for p in patterns:
            matched = [o for o in orders
                       if o.direction == direction
                       and o.status == 'CLOSED'
                       and id(o) in order_matches
                       and order_matches[id(o)][p]]
            n = len(matched)
            if n == 0:
                continue
            wins = sum(1 for o in matched if (o.pnl or 0) > 0)
            losses = n - wins
            wr = (wins / n * 100) if n > 0 else 0
            # Winner-precision: % of matches that won (the metric that matters for
            # multiplier candidates). This is just WR by another name but kept
            # explicit for parity with Pattern C's Loser %.
            winner_count = wins
            winner_precision_pct = (winner_count / n * 100) if n > 0 else 0
            # Loser % column (May 20 latest+5) added to Pattern W for symmetry
            # with Pattern C — although mathematically just 100 - Win%, having
            # both visible side by side helps operator at a glance.
            loser_precision_pct = 100 - winner_precision_pct if n > 0 else 0
            total_usd = sum((o.pnl or 0) for o in matched)
            # R:R ratio (May 20 latest+5): same logic as Pattern C
            win_sum = sum((o.pnl or 0) for o in matched if (o.pnl or 0) > 0)
            loss_sum_abs = sum(abs(o.pnl or 0) for o in matched if (o.pnl or 0) <= 0)
            avg_win_usd = (win_sum / wins) if wins > 0 else 0
            avg_loss_usd = (loss_sum_abs / losses) if losses > 0 else 0
            if wins == 0:
                rr_ratio = None
            elif losses == 0:
                rr_ratio = 0.0
            else:
                rr_ratio = avg_loss_usd / avg_win_usd if avg_win_usd > 0 else None
            pnls = [o.pnl_percentage for o in matched if o.pnl_percentage is not None]
            avg_pct = (sum(pnls) / len(pnls)) if pnls else 0
            avg_peak = None
            peaks = [o.peak_pnl for o in matched if o.peak_pnl is not None]
            if peaks:
                avg_peak = sum(peaks) / len(peaks)
            np_count = sum(1 for o in matched
                           if o.peak_pnl is not None and o.peak_pnl < 0.05)
            np_rate = (np_count / n * 100) if n > 0 else 0

            # Multiplier counterfactual (May 20 latest+3): at 2.0×, what's the new
            # cohort total $? Multiplier scales every trade in cohort linearly.
            # Mirror of Pattern C's TP CF columns but with no fires/saves/kills
            # concept — multiplier always applies to every match, just scales them.
            # Chose 2.0× over 1.5× because 2.0× is the hard cap value already in
            # the multiplier system — shows the maximum ship-decision scenario.
            mult_20 = 2.0
            mult20_new_total_usd = sum((o.pnl or 0) * mult_20 for o in matched)
            mult20_delta_usd = mult20_new_total_usd - total_usd

            # Verdict per locked gate (May 20 latest+5: lowered Avg threshold from
            # 0.20% to 0.10% because with BE 0.10 floor the cohort avg can never
            # mechanically reach 0.20% — even 100% WR with avg win 0.10% would
            # only give 0.10% avg. 0.10% is the realistic ceiling for "winner
            # cohort makes money" given current exit stack.)
            # May 20 latest+4 BUG FIX still holds: all winner verdicts require
            # positive Avg AND positive Total $.
            if n >= 30 and wr >= 70 and avg_pct >= 0.10 and total_usd > 0:
                verdict = '★ MULTIPLIER CANDIDATE — meets winner ship gate (N≥30, WR≥70%, Avg≥+0.10%, Total$>0)'
            elif n >= 10 and wr >= 60 and avg_pct > 0 and total_usd > 0:
                # Real winner signal: high WR AND making money.
                verdict = '★ Winners cohort — wait for N≥30 to promote'
            elif n >= 10 and wr >= 60 and (avg_pct <= 0 or total_usd <= 0):
                # NEW: high WR but net-losing cohort. Wins are tiny or losses
                # dominate. NOT a multiplier candidate.
                verdict = '⚠ High WR but net losing — wins too small or losses dominate (NOT MULTIPLIER candidate)'
            elif n >= 10 and wr <= 45:
                verdict = '✗ Anti-pattern (winners cohort showing losses) — drop from tracker'
            elif n < 10:
                verdict = '⚠ Low N'
            else:
                verdict = '✓ Inconclusive'

            rows.append({
                'direction': direction,
                'pattern': pattern_labels[p],
                'pattern_key': p,
                'n': n,
                'wr': round(wr, 1),
                'winner_count': winner_count,
                'loser_count': losses,
                'winner_precision_pct': round(winner_precision_pct, 1),
                'loser_precision_pct': round(loser_precision_pct, 1),
                'avg_win_usd': round(avg_win_usd, 2),
                'avg_loss_usd': round(avg_loss_usd, 2),
                'rr_ratio': round(rr_ratio, 2) if rr_ratio is not None else None,
                'avg_pct': round(avg_pct, 3),
                'total_usd': round(total_usd, 2),
                'avg_peak_pct': round(avg_peak, 3) if avg_peak is not None else None,
                'np_count': np_count,
                'np_rate': round(np_rate, 1),
                # Multiplier counterfactual (2.0×)
                'mult20_new_total_usd': round(mult20_new_total_usd, 2),
                'mult20_delta_usd': round(mult20_delta_usd, 2),
                # Batch P&L reference (May 20 latest+8): single-pattern multiplier ship.
                # batch_actual constant on every row; batch_if_shipped = what whole-batch
                # P&L becomes if this single pattern's 2.0× multiplier shipped alone.
                'batch_actual_total_usd': round(batch_actual_total_usd, 2),
                'batch_if_shipped_usd': round(batch_actual_total_usd + mult20_delta_usd, 2),
                'verdict': verdict,
            })
    return rows


def _compute_pattern_w_batch_coverage(orders):
    """Pattern W batch-level winner coverage (May 20 latest+3 — observation).

    Symmetric to Pattern C batch coverage but for WINNERS.

    For each direction, compute:
      - Total CLOSED trades
      - Winners + Losers count
      - How many winners match ANY W1..W5 signature (covered)
      - How many winners are OUTSIDE all W signatures (gap — discovery surface)
      - Coverage %

    Coverage answers: "Is Pattern W catching most winners, or are we missing
    winning signatures?" If coverage drops materially below current, the
    Unmatched Winners Deep Dive table surfaces what's outside.
    """
    out = {}
    for direction in ('LONG', 'SHORT'):
        closed = [o for o in orders if o.direction == direction and o.status == 'CLOSED']
        winners = [o for o in closed if (o.pnl or 0) > 0]
        losers = [o for o in closed if (o.pnl or 0) <= 0]

        def has_any_w(o):
            _, _, _, _, _, _, w_any = _compute_pattern_w_match(o)
            return w_any

        winners_in = [o for o in winners if has_any_w(o)]
        winners_out = [o for o in winners if not has_any_w(o)]

        coverage = (100 * len(winners_in) / max(len(winners), 1)) if winners else None

        out[direction] = {
            'total': len(closed),
            'winners': len(winners),
            'losers': len(losers),
            'winners_in_w': len(winners_in),
            'winners_outside_w': len(winners_out),
            'coverage_pct': round(coverage, 1) if coverage is not None else None,
        }
    return out


def _compute_unmatched_winners(orders, limit=20):
    """Unmatched Winners Deep Dive (May 20 latest+3 — observation, mirror of unmatched losers).

    Lists CLOSED winners that did NOT match any W1..W5 signature, with their
    entry conditions. These are winning trades our W framework is BLIND to.

    When ≥3 unmatched winners in a batch share a recognizable entry signature
    (e.g., all in a specific RngPos×BTC ADX combination), that's the discovery
    signal: define a new pattern (W6, W7, ...) and add to tracker.

    Sorted by $ gain magnitude (largest winners first). Capped at `limit` rows.
    """
    rows = []
    for o in orders:
        if o.status != 'CLOSED':
            continue
        if (o.pnl or 0) <= 0:
            continue  # losers excluded — this is the WINNERS table

        # Skip if any W pattern matched
        _, _, _, _, _, _, w_any = _compute_pattern_w_match(o)
        if w_any:
            continue

        rows.append({
            'pair': o.pair,
            'direction': o.direction,
            'opened_at': o.opened_at.isoformat() if o.opened_at else None,
            'pnl': round(o.pnl or 0, 2),
            'peak_pnl': round(o.peak_pnl, 3) if o.peak_pnl is not None else None,
            'pnl_percentage': round(o.pnl_percentage, 3) if o.pnl_percentage is not None else None,
            'entry_rsi': round(o.entry_rsi, 1) if o.entry_rsi is not None else None,
            'entry_adx': round(o.entry_adx, 1) if o.entry_adx is not None else None,
            'entry_adx_delta': round(o.entry_adx_delta, 2) if getattr(o, 'entry_adx_delta', None) is not None else None,
            'entry_ema5_stretch': round(o.entry_ema5_stretch, 3) if o.entry_ema5_stretch is not None else None,
            'entry_range_position': round(o.entry_range_position, 1) if getattr(o, 'entry_range_position', None) is not None else None,
            'entry_pair_ema20_ema50_gap_pct': round(o.entry_pair_ema20_ema50_gap_pct, 3) if getattr(o, 'entry_pair_ema20_ema50_gap_pct', None) is not None else None,
            'entry_atr_pct': round(o.entry_atr_pct, 3) if getattr(o, 'entry_atr_pct', None) is not None else None,
            'entry_btc_rsi': round(o.entry_btc_rsi, 1) if o.entry_btc_rsi is not None else None,
            'entry_btc_adx': round(o.entry_btc_adx, 1) if o.entry_btc_adx is not None else None,
            'entry_btc_atr_pct': round(o.entry_btc_atr_pct, 3) if getattr(o, 'entry_btc_atr_pct', None) is not None else None,
            'entry_btc_trend_gap_pct': round(o.entry_btc_trend_gap_pct, 3) if getattr(o, 'entry_btc_trend_gap_pct', None) is not None else None,
            'close_reason': o.close_reason or '',
        })

    # Sort by $ gain (best first), then cap
    rows.sort(key=lambda r: -r['pnl'])
    return rows[:limit]


def _compute_pattern_c_batch_coverage(orders):
    """Pattern C batch-level loser coverage (May 20 late — observation).

    For each direction, compute:
      - Total CLOSED trades
      - Winners + Losers count
      - How many losers match ANY C1..C8 signature (covered)
      - How many losers are OUTSIDE all C signatures (gap)
      - Coverage %

    Coverage answers the question: "Is Pattern C catching most losers, or
    are we missing failure modes?" If coverage drops below ~70% across
    a batch, that's the signal to define new C9/C10 signatures.

    Returns {LONG: {...}, SHORT: {...}}.
    """
    out = {}
    for direction in ('LONG', 'SHORT'):
        closed = [o for o in orders if o.direction == direction and o.status == 'CLOSED']
        winners = [o for o in closed if (o.pnl or 0) > 0]
        losers = [o for o in closed if (o.pnl or 0) <= 0]

        def has_any_c(o):
            for k in ('c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8', 'c9'):
                if getattr(o, f'entry_pattern_{k}_match', None) is True:
                    return True
            return False

        losers_in = [o for o in losers if has_any_c(o)]
        losers_out = [o for o in losers if not has_any_c(o)]

        coverage = (100 * len(losers_in) / max(len(losers), 1)) if losers else None

        out[direction] = {
            'total': len(closed),
            'winners': len(winners),
            'losers': len(losers),
            'losers_in_c': len(losers_in),
            'losers_outside_c': len(losers_out),
            'coverage_pct': round(coverage, 1) if coverage is not None else None,
        }
    return out


def _compute_unmatched_losers(orders, limit=20):
    """Unmatched-Losers Deep Dive (May 20 late — observation).

    Lists CLOSED losers that did NOT match any C1..C8 signature, with
    their entry conditions. These are losers our current pattern framework
    is BLIND to.

    When ≥3 unmatched losers in a batch share a recognizable entry
    signature (e.g., all small-cap + high stretch + RngPos extreme),
    that's the discovery signal: define a new pattern (C9, C10, ...).

    Sorted by $ loss magnitude (worst first). Capped at `limit` rows.
    """
    rows = []
    for o in orders:
        if o.status != 'CLOSED':
            continue
        if (o.pnl or 0) > 0:
            continue  # winners excluded

        # Skip if any C pattern matched
        has_any = False
        for k in ('c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8', 'c9'):
            if getattr(o, f'entry_pattern_{k}_match', None) is True:
                has_any = True
                break
        if has_any:
            continue

        rows.append({
            'pair': o.pair,
            'direction': o.direction,
            'opened_at': o.opened_at.isoformat() if o.opened_at else None,
            'pnl': round(o.pnl or 0, 2),
            'peak_pnl': round(o.peak_pnl, 3) if o.peak_pnl is not None else None,
            'pnl_percentage': round(o.pnl_percentage, 3) if o.pnl_percentage is not None else None,
            'entry_rsi': round(o.entry_rsi, 1) if o.entry_rsi is not None else None,
            'entry_adx': round(o.entry_adx, 1) if o.entry_adx is not None else None,
            'entry_adx_delta': round(o.entry_adx_delta, 2) if getattr(o, 'entry_adx_delta', None) is not None else None,
            'entry_ema5_stretch': round(o.entry_ema5_stretch, 3) if o.entry_ema5_stretch is not None else None,
            'entry_range_position': round(o.entry_range_position, 1) if getattr(o, 'entry_range_position', None) is not None else None,
            'entry_pair_ema20_ema50_gap_pct': round(o.entry_pair_ema20_ema50_gap_pct, 3) if getattr(o, 'entry_pair_ema20_ema50_gap_pct', None) is not None else None,
            'entry_atr_pct': round(o.entry_atr_pct, 3) if getattr(o, 'entry_atr_pct', None) is not None else None,
            'entry_btc_rsi': round(o.entry_btc_rsi, 1) if o.entry_btc_rsi is not None else None,
            'entry_btc_adx': round(o.entry_btc_adx, 1) if o.entry_btc_adx is not None else None,
            'entry_btc_atr_pct': round(o.entry_btc_atr_pct, 3) if getattr(o, 'entry_btc_atr_pct', None) is not None else None,
            'entry_btc_trend_gap_pct': round(o.entry_btc_trend_gap_pct, 3) if getattr(o, 'entry_btc_trend_gap_pct', None) is not None else None,
            'close_reason': o.close_reason or '',
        })

    # Sort by $ loss magnitude (worst first), then cap
    rows.sort(key=lambda r: r['pnl'])
    return rows[:limit]




# _compute_truly_unmatched RETIRED Jul-28 (operator table-value review): under keep-only-unmatched
# the no-C/no-W cohort duplicated the Unmatched Losers table row-for-row; aggregate lives on in
# _compute_pattern_cohort_coverage's 'truly_unmatched' row.


# Oct-5: the Leash Shadow dashboard table (_compute_leash_shadow) was RETIRED (DECISION_LOG 211); the engine still stamps
# the shadow_* columns into the orders CSV.
# Jul 30 — _compute_phantom_flip_performance REMOVED (phantom tracker retired, operator-
# directed). Final report archived: reports/scalpars_phantoms_paper_2026-07-30_13-38-44.csv.
# The LIVE Flip Trades × BTC-Regime cross-tab (authoritative gate surface) lives in
# _compute_flip_trades below and is unaffected.


def _compute_flip_trades(flip_orders):
    """Flip decision scorecard (Jun 14) — aggregated by TRIGGER (which filter blocked
    which side -> which way we faded), so the operator can judge each trigger's decision
    quality: N trades, WR, avg/total P&L, verdict against the revert gate. 'bug' counts
    pre-fix trades closed by the momentum stack (non-FLIP_* exits) — discount those."""
    from collections import Counter
    closed = [o for o in flip_orders if o.status == "CLOSED" and o.pnl_percentage is not None]
    groups = {}
    for o in closed:
        src = (o.entry_strategy or "").replace("FLIP:", "")
        blocked = "SHORT" if o.direction == "LONG" else "LONG"  # flip opened opposite of the blocked entry
        key = (f"{src} ⊘{blocked}", o.direction)
        groups.setdefault(key, []).append(o)
    rows = []
    for (trigger, flip_dir), rs in groups.items():
        n = len(rs)
        wins = sum(1 for r in rs if (r.pnl_percentage or 0) > 0)
        tot = sum((r.pnl_percentage or 0) for r in rs)
        usd = sum((r.pnl or 0) for r in rs)
        peak = sum((r.peak_pnl or 0) for r in rs) / n
        bug = sum(1 for r in rs if not (r.close_reason or "").startswith("FLIP_"))
        sl = sum(1 for r in rs if ("STOP_LOSS" in (r.close_reason or "")))
        # per-pair concentration (folded in from the old Flip Entry Sleeve table)
        pc = Counter((r.pair or '?') for r in rs)
        top_pair, top_n = pc.most_common(1)[0]
        wr = round(100.0 * wins / n, 1)
        avg = round(tot / n, 3)
        # Multiplier effect (Jun 15) — representative size/lev (most common in the group)
        # + the $ uplift the multiplier produced vs the same trades de-multiplied to 1x.
        # delta_usd = Σ pnl·(1 − 1/eff): >0 amplifies a gain, <0 amplifies a loss.
        size_mult = Counter(round(r.cell_multiplier or 1.0, 2) for r in rs).most_common(1)[0][0]
        lev_mult = Counter(round(r.cell_lev_multiplier or 1.0, 2) for r in rs).most_common(1)[0][0]
        eff = round(size_mult * lev_mult, 2)
        delta_usd = round(sum((r.pnl or 0) * (1 - 1.0 / ((r.cell_multiplier or 1.0) * (r.cell_lev_multiplier or 1.0)))
                              for r in rs if (r.cell_multiplier or 1.0) * (r.cell_lev_multiplier or 1.0) > 0), 2)
        if eff <= 1.0:
            mult_verdict = "—"                              # no multiplier applied
        elif bug == n:
            mult_verdict = "⏳ bug-exits"
        elif usd > 0:
            mult_verdict = "★ working"                      # multiplier amplified a net gain
        else:
            mult_verdict = "✗ harmful → revert 1×"          # multiplier amplified a net loss
        if bug == n:
            verdict = "⚠ bug-exits"          # all pre-fix, invalid sample
        elif n < 20:
            verdict = f"⏳ building {n}/20"
        elif wr > 55 and avg > 0.05:
            verdict = "★ paying"
        else:
            verdict = "✗ losing"
        rows.append({
            "trigger": trigger, "direction": flip_dir, "n": n,
            "wr": wr, "avg_pct": avg, "total_pct": round(tot, 2), "total_usd": round(usd, 2),
            "peak_pct": round(peak, 3), "sl_rate": round(100.0 * sl / n, 0),
            "distinct_pairs": len(pc), "top_pair": top_pair, "top_pair_share": round(100.0 * top_n / n, 0),
            "size_mult": size_mult, "lev_mult": lev_mult, "eff_mult": eff,
            "delta_usd": delta_usd, "mult_verdict": mult_verdict,
            "bug": bug, "verdict": verdict,
        })
    rows.sort(key=lambda r: -r["n"])
    # Section-level verdict — judged over VALID flips only (exclude pre-fix bug-exits)
    # against the same revert gate, so the whole sleeve gets one clear read.
    valid = [o for o in closed if (o.close_reason or "").startswith("FLIP_")]
    bug_total = len(closed) - len(valid)
    nv = len(valid)
    if nv == 0:
        overall = {"n": 0, "bug": bug_total, "verdict": "⏳ no valid flips yet", "wr": 0, "avg_pct": 0, "total_usd": 0}
    else:
        vw = sum(1 for o in valid if (o.pnl_percentage or 0) > 0)
        vt = sum((o.pnl_percentage or 0) for o in valid)
        vu = sum((o.pnl or 0) for o in valid)
        vwr = round(100.0 * vw / nv, 1)
        vavg = round(vt / nv, 3)
        if nv < 20:
            ov = f"⏳ BUILDING {nv}/20"
        elif vwr > 55 and vavg > 0.05:
            ov = "★ PAYING"
        else:
            ov = "✗ LOSING — revert"
        overall = {"n": nv, "bug": bug_total, "verdict": ov, "wr": vwr, "avg_pct": vavg, "total_usd": round(vu, 2)}

    # Jun 17 — LIVE Flip Trades × BTC-Regime cross-tab (real-trade twin of the phantom
    # Source×Regime table; this is the AUTHORITATIVE regime-gate surface — the phantom is the
    # proxy). Group by (source, flip_dir) with the ×N multiplier variant stripped (% is size-
    # invariant), bucket by the 6-way regime split. %-first + de-muxed $ (Σ pnl/eff to 1×).
    import re as _re
    def _rb(reg):
        r = (reg or '').upper()
        if 'BULL' in r:
            return 'sbull' if 'STRONG' in r else 'hbull'
        if 'BEAR' in r:
            return 'sbear' if 'STRONG' in r else 'hbear'
        return 'chop'
    def _agg_rx(rs):
        m = len(rs)
        if m == 0:
            return None
        wins = sum(1 for r in rs if (r.pnl_percentage or 0) > 0)
        tot = sum((r.pnl_percentage or 0) for r in rs)
        usd = sum((r.pnl or 0) / max((r.cell_multiplier or 1.0) * (r.cell_lev_multiplier or 1.0), 1e-9) for r in rs)
        return {"n": m, "wr": round(100.0 * wins / m, 1), "avg_pct": round(tot / m, 3), "usd": round(usd, 2)}
    _rx = {}
    for o in closed:
        if not o.entry_btc_regime:
            continue
        src = _re.sub(r'×[0-9.]+$', '', (o.entry_strategy or '').replace('FLIP:', ''))  # strip ×N variant
        key = (src, o.direction)
        slot = _rx.setdefault(key, {'sbull': [], 'hbull': [], 'sbear': [], 'hbear': [], 'chop': [], 'all': []})
        slot[_rb(o.entry_btc_regime)].append(o)
        slot['all'].append(o)
    regime_xtab = []
    for (src, fd), b in sorted(_rx.items(), key=lambda kv: -len(kv[1]['all'])):
        regime_xtab.append({
            "source": src, "direction": fd,
            "sbull": _agg_rx(b['sbull']), "hbull": _agg_rx(b['hbull']),
            "sbear": _agg_rx(b['sbear']), "hbear": _agg_rx(b['hbear']),
            "chop": _agg_rx(b['chop']), "all": _agg_rx(b['all']),
        })
    return {"rows": rows, "overall": overall, "regime_xtab": regime_xtab}


# ====================== RUNNER TRAIL START (Jun 1) ======================
def _compute_runner_trail_performance(orders):
    """🏃 Runner Trail Performance — the ship-validation surface for the scoped
    high-ATR LONG runner stretch-trail (CLAUDE.md Jun 1). One row per live
    RUNNER_TRAIL exit. The Tight-trail CF column is the counterfactual of what the
    old tight trailing would have banked (peak − ATR-floored pullback) — so each
    row directly shows whether the handoff gained or lost vs doing nothing.
    TO REMOVE: delete this fenced block + the payload line + the UI block."""
    def _cr(o):
        r = getattr(o, 'close_reason', '') or ''
        return r.split(' ')[0] if r else ''
    rt = [o for o in orders
          if getattr(o, 'status', None) == 'CLOSED' and _cr(o).startswith('RUNNER_TRAIL')
          and not _cr(o).startswith('RUNNER_TRAIL_LATE')]   # Sep-24 review M5: late fade exits have their own shadow
    rows = []
    tot_exit = tot_cf = tot_post = 0.0
    tot_actual_usd = tot_gain_usd = 0.0
    n_better = 0
    # Live-trailing pullback config (mirror indicators.py:644-688) so the Tight-CF
    # counterfactual matches the REAL level-aware trailing, not a flat 0.25.
    _th = config.trading_config.thresholds
    _widen = float(getattr(_th, 'pullback_widening_per_level', 0.0) or 0.0)
    _atr_mult = float(getattr(_th, 'trailing_atr_multiplier', 0.0) or 0.0)
    _cl = config.trading_config.confidence_levels
    for o in sorted(rt, key=lambda x: getattr(x, 'closed_at', None) or 0):
        atr = getattr(o, 'entry_atr_pct', None) or 0.0
        peak = getattr(o, 'peak_pnl', None) or 0.0
        exit_pct = o.pnl_percentage or 0.0
        post = getattr(o, 'post_exit_peak_pnl', None)
        post = post if post is not None else exit_pct
        # Tight-trail CF pullback = the SAME formula the live trailing uses at this
        # trade's TP level: max(base + widening×(L−1), ATR×atr_mult). (indicators.py)
        _cc = _cl.get(getattr(o, 'confidence', '') or '') if isinstance(_cl, dict) else None
        _base = float(getattr(_cc, 'pullback_trigger', 0.25)) if _cc is not None else 0.25
        _lvl = getattr(o, 'current_tp_level', None) or 1
        _fixed = _base + _widen * max(0, _lvl - 1)
        _atr_floor = atr * _atr_mult if (atr and _atr_mult > 0) else 0.0
        cf_pull = max(_fixed, _atr_floor)
        cf = round(peak - cf_pull, 3)
        ceiling = max(peak, post)
        pct_max = round(100.0 * exit_pct / ceiling, 0) if ceiling > 0 else None
        gain = round(exit_pct - cf, 3)
        if gain > 0:
            n_better += 1
        # $ columns — internally consistent: actual_usd − gain_usd = cf_usd.
        # gain_usd uses notional so it's fee-invariant (fees cancel in the Δ).
        notional = getattr(o, 'notional_value', None) or (getattr(o, 'investment', 0.0) or 0.0) * (getattr(o, 'leverage', 1) or 1)
        actual_usd = round(getattr(o, 'pnl', 0.0) or 0.0, 2)
        gain_usd = round((exit_pct - cf) * notional / 100.0, 2)
        cf_usd = round(actual_usd - gain_usd, 2)
        tot_exit += exit_pct; tot_cf += cf; tot_post += post
        tot_actual_usd += actual_usd; tot_gain_usd += gain_usd
        if exit_pct >= 0.60 * ceiling and ceiling > 0:
            verdict = '★ captured most'
        elif ceiling > 0 and exit_pct >= 0.40 * ceiling:
            verdict = '✓ partial'
        else:
            verdict = '⚠ left a lot'
        rows.append({
            'pair': o.pair,
            'atr': round(atr, 2), 'peak': round(peak, 2), 'exit': round(exit_pct, 2),
            'cf': cf, 'gain': gain, 'post': round(post, 2),
            'actual_usd': actual_usd, 'cf_usd': cf_usd, 'gain_usd': gain_usd,
            'pct_max': pct_max, 'verdict': verdict,
        })
    summary = {
        'n': len(rows),
        'tot_exit': round(tot_exit, 2),
        'tot_cf': round(tot_cf, 2),
        'tot_gain': round(tot_exit - tot_cf, 2),
        'tot_actual_usd': round(tot_actual_usd, 2),
        'tot_gain_usd': round(tot_gain_usd, 2),
        'n_better': n_better,
    } if rows else None
    # Jul-28 compression (operator table-value review): the decision surface is the
    # Leash Shadow aggregate + this summary line (both computed over the FULL cohort);
    # the per-trade listing is capped to the worst 10 + best 5 by gainΔ$ so the report
    # keeps the forensic tails without 69 near-identical mid rows.
    if len(rows) > 15:
        by_gain = sorted(rows, key=lambda r: r['gain_usd'])
        keep = by_gain[:10] + by_gain[-5:]
        keep_ids = {id(r) for r in keep}
        rows = [r for r in rows if id(r) in keep_ids]  # preserve chronological order
        if summary:
            summary['shown'] = len(rows)
    return {'rows': rows, 'summary': summary}
# ====================== RUNNER TRAIL END ======================


# 🔓 Gate 51 CELL classifier (Sep-11, operator: "we also should see the combination of them").
# The three relaxed bands are rectangles on BTC RSI × BTC ADX, so their overlaps are fixed cells.
# This maps a fill to EXACTLY ONE cell (a partition of the bands' union) so the dashboard can show
# attribution alongside the (overlapping, pre-committed) band rows. Cells carry NO locked bar —
# they say WHICH half of a band tripped it (full vs partial restore), never whether it tripped.
# Partition invariant (tested): ① = ①∩② ∪ ①only · ② = ①∩② ∪ ②∩③ ∪ ②only(<50) ∪ ②only(60+)
# · ③ = ②∩③ ∪ ③only. Anything outside all three bands → None.
# Sep-15: the dashboard tables that used this partition were retired (gate 51 closed); the helper stays for
# scripts/gate51_cross.py parity and tests/test_gate51_cells.py (pure-math invariants of the band partition).
_G51_CELL_ORDER = ("①∩②", "①only", "②∩③", "③only", "②only<50", "②only60+")
_G51_CELL_LABEL = {
    "①∩②": "①∩② RSI 50-55 × ADX 15-18",
    "①only": "① only RSI 50-55 × ADX ≥18",
    "②∩③": "②∩③ RSI 55-60 × ADX 15-18",
    "③only": "③ only RSI 55-60 × ADX [18,20)∪(25,30]",
    "②only<50": "② only RSI <50 × ADX 15-18",
    "②only60+": "② only RSI ≥60 × ADX 15-18 (history-flagged half)",
}
def _g51_cell(rsi, adx):
    """Return the gate-51 cell key for (BTC RSI, BTC ADX) at entry, or None if the fill is in no band."""
    try:
        # Null handling mirrors the band rows: ① needs only RSI, ② only ADX, ③ both.
        rsi = None if rsi is None else float(rsi)
        adx = None if adx is None else float(adx)
        in_b1 = rsi is not None and 50 <= rsi < 55
        in_b2 = adx is not None and 15 <= adx < 18
        in_b3 = rsi is not None and adx is not None and 55 <= rsi < 60 and (15 <= adx < 20 or 25 < adx <= 30)
        if in_b1 and in_b2:
            return "①∩②"
        if in_b1:
            return "①only"
        if in_b2 and in_b3:
            return "②∩③"
        if in_b3:
            return "③only"
        if in_b2:
            return "②only<50" if (rsi is not None and rsi < 50) else "②only60+"
        return None
    except (TypeError, ValueError):
        return None

# Oct-5 (DECISION_LOG 211): no production caller since the Fast-Exit CF table was retired — kept on purpose, it is pinned by
# tests/test_analytics_math.py::test_fast_exit_fee_follows_config (the fee-sync regression net).
def _fast_exit_fee_pct():
    # Sep-3 fee-hardcode audit: was a 0.063 literal (maker entry + taker exit, old rates) — now
    # computed from live config so the CF grid follows the auto-synced rates.
    tc = config.trading_config
    _entry = (tc.maker_fee if getattr(tc, 'maker_entry_enabled', False) else tc.taker_fee) or 0.00045
    return ((_entry + (tc.taker_fee or 0.00045)) * 100.0)


def _compute_recovery_hold(orders):
    """🩹 Oct-2 RECOVERY HOLD table (DECISION_LOG 172): every closed trade that was held at its stop, against the plain stop it
    replaced. delta = final P&L % − P&L % at the trigger (what the stop would have booked). Never raises."""
    out = {"n": 0, "better": 0, "worse": 0, "delta_pct": 0.0, "delta_usd": 0.0, "by_reason": [], "trades": []}
    try:
        held = sorted([o for o in orders if getattr(o, 'rh_triggered_at', None) is not None and o.closed_at],
                      key=lambda o: o.rh_triggered_at)
        groups = {}
        for o in held:
            d = (o.pnl_percentage or 0.0) - (o.rh_trigger_pnl or 0.0)
            usd = d / 100.0 * (o.notional_value or ((o.entry_price or 0.0) * (o.quantity or 0.0)))
            out["n"] += 1; out["better"] += 1 if d > 0 else 0; out["worse"] += 1 if d < 0 else 0
            out["delta_pct"] += d; out["delta_usd"] += usd
            g = groups.setdefault(o.close_reason or "UNKNOWN", {"n": 0, "delta_pct": 0.0, "delta_usd": 0.0})
            g["n"] += 1; g["delta_pct"] += d; g["delta_usd"] += usd
            out["trades"].append({
                "pair": o.pair, "triggered_at": o.rh_triggered_at.isoformat(), "close_reason": o.close_reason,
                "btc_rsi_entry": o.entry_btc_rsi_closed, "btc_rsi_trigger": o.rh_btc_rsi,
                "stop_level": o.rh_stop_level_pct, "hard_stop": o.rh_hard_stop_pct, "trigger_pnl": o.rh_trigger_pnl,
                "final_pnl": o.pnl_percentage, "delta_pct": round(d, 4), "delta_usd": round(usd, 2),
                "held_min": round((o.closed_at - o.rh_triggered_at).total_seconds() / 60.0, 1)})
        out["delta_pct"] = round(out["delta_pct"], 4); out["delta_usd"] = round(out["delta_usd"], 2)
        out["by_reason"] = [{"reason": k, "n": v["n"], "delta_pct": round(v["delta_pct"], 4), "delta_usd": round(v["delta_usd"], 2)}
                            for k, v in sorted(groups.items())]
    except Exception as e:
        logger.error(f"[RECOVERY_HOLD_TABLE] failed: {e}")
        out = {"n": 0, "better": 0, "worse": 0, "delta_pct": 0.0, "delta_usd": 0.0, "by_reason": [], "trades": []}
    return out


def _compute_multiplier_cell_performance(orders):
    """Premium Multiplier tracking — per CLAUDE.md May 3 design.

    Groups CLOSED orders by cell_multiplier_source and reports per-source:
      Source / Multi / N / WR / Avg P&L% / Total$ / Expect$/tr / PF / BL Avg% / Δ vs BL / Capped / Verdict

    Baseline (BL) = the same direction's overall Avg P&L% from trades that did NOT
    fire a multiplier rule (i.e., cell_multiplier == 1.0). This isolates the
    cell's effect from baseline regime drag.

    Verdict (per CLAUDE.md May 3 framework):
      ★ WORKING — cell Avg P&L% ≥ baseline AND total $ positive AND N ≥ 5
      ⚠ Low N — N < 5 (insufficient data, no verdict)
      ✓ Marginal — within ±0.10pp of baseline
      ⚠ DRAG — materially below baseline (cell hurt under leverage)
      ✗ HARMFUL — total $ negative (cell broke under leverage; revert immediately)
    """
    closed = [o for o in orders if (o.status == 'CLOSED') and (getattr(o, 'entry_strategy', None) or '') != 'MANUAL']  # 🖐 operator (MANUAL) trades never grade a bot cell — baseline included
    if not closed:
        return {"longs": [], "shorts": [], "summary": {}}

    # May 13: parse CURRENT config multipliers so we can flag cells that have been
    # demoted (historical trades stamped 2.0× but config now 1.0×).
    def _parse_rules(s, prefix):
        out = {}
        if not s: return out
        for rule in s.split(','):
            rule = rule.strip()
            if not rule: continue
            parts = rule.split(':')
            if prefix in ('STRETCH', 'SCORE') and len(parts) == 2:
                # 1D rule format: "<lo>-<hi>:<multiplier>" (no second dimension)
                # STRETCH retired May 15 PM; SCORE shipped May 18 (new dimension).
                out[f"{prefix}_{parts[0]}"] = float(parts[1])
            elif len(parts) == 3:
                # 2D rule format (legacy 3-part): "<dim1_lo>-<dim1_hi>:<dim2_lo>-<dim2_hi>:<invest_mult>"
                # → leverage_mult implicit 1.0 under old configs.
                out[f"{prefix}_{parts[0]}_{parts[1]}"] = float(parts[2])
            elif len(parts) == 4:
                # 2D rule format (May 21 extended): adds leverage_mult as 4th field.
                # For current-config diff we still key on the invest_mult value (the
                # historical-cell-perf table compares against past trades which only
                # stored cell_multiplier=invest side pre-May-21). Leverage side is
                # tracked separately via cell_lev_multiplier on the Order row.
                out[f"{prefix}_{parts[0]}_{parts[1]}"] = float(parts[2])
        return out

    try:
        th = config.trading_config.thresholds
        cur_pair_long = _parse_rules(getattr(th, 'rsi_adx_multiplier_long', ''), 'PAIR')
        cur_pair_short = _parse_rules(getattr(th, 'rsi_adx_multiplier_short', ''), 'PAIR')
        cur_btc_long = _parse_rules(getattr(th, 'btc_rsi_adx_multiplier_long', ''), 'BTC')
        cur_btc_short = _parse_rules(getattr(th, 'btc_rsi_adx_multiplier_short', ''), 'BTC')
        # SCORE-based multipliers retired May 21 (see CLAUDE.md removal entry).
        # STRETCH-based multiplier retired May 15 PM. Historical SCORE_* / STRETCH_*
        # sources in cell_multiplier_source still render in the Multiplier Cell
        # Performance table from past-config diffs — they show with no "current
        # config" map (i.e., as historical-only rows).
    except Exception:
        cur_pair_long = cur_pair_short = cur_btc_long = cur_btc_short = {}

    def _direction_baseline(direction):
        """Avg P&L% of NON-multiplied trades for this direction."""
        base_trades = [o for o in closed
                       if o.direction == direction and (o.cell_multiplier or 1.0) == 1.0
                       and o.pnl_percentage is not None]
        if not base_trades:
            return None
        return sum(o.pnl_percentage for o in base_trades) / len(base_trades)

    def _bucket_for_direction(direction):
        baseline = _direction_baseline(direction)
        # Pick the appropriate current-config map for this direction
        if direction == 'LONG':
            current_map = {**cur_pair_long, **cur_btc_long}
        else:
            current_map = {**cur_pair_short, **cur_btc_short}
        # Group by source (NULL = baseline 1.0×).
        # May 21: also track cell_lev_multiplier alongside cell_multiplier (invest side).
        # Effective multiplier (used for Δ$ math) = inv × lev.
        # Legacy trades pre-May-21 have cell_lev_multiplier=1.0 (default).
        groups = {}
        for o in closed:
            if o.direction != direction:
                continue
            inv_mult = o.cell_multiplier if o.cell_multiplier is not None else 1.0
            lev_mult = getattr(o, 'cell_lev_multiplier', None)
            if lev_mult is None:
                lev_mult = 1.0
            src = o.cell_multiplier_source or '[Default 1.0x]'
            groups.setdefault(src, {'inv_multi': inv_mult, 'lev_multi': lev_mult, 'orders': []})['orders'].append(o)

        rows = []
        for src, data in groups.items():
            os_ = data['orders']
            n = len(os_)
            if n == 0:
                continue
            wins = [o for o in os_ if (o.pnl or 0) > 0]
            losses = [o for o in os_ if (o.pnl or 0) <= 0]
            wr = 100.0 * len(wins) / n
            avg_pct = sum((o.pnl_percentage or 0) for o in os_) / n
            total_d = sum((o.pnl or 0) for o in os_)
            expect_d = total_d / n
            win_d = sum((o.pnl or 0) for o in wins)
            loss_d = abs(sum((o.pnl or 0) for o in losses))
            pf = (win_d / loss_d) if loss_d > 0 else (float('inf') if win_d > 0 else 0)
            capped = sum(1 for o in os_ if getattr(o, 'cell_multiplier_capped', False))

            is_default = (src == '[Default 1.0x]')
            inv_mult = data['inv_multi']
            lev_mult = data['lev_multi']
            # May 21: effective multiplier for Δ$ math = inv × lev.
            # In "investment" mode, lev=1.0 so effective = inv (no change vs pre-May-21).
            # In "leverage" mode, inv=1.0 so effective = lev.
            # In "both" mode, effective = inv × lev (compounding).
            effective_mult = inv_mult * lev_mult
            # Δ$ vs Baseline (May 4 redesign per user feedback): dollar impact of the
            # multiplier vs same trades at baseline (1.0× effective multiplier).  Formula:
            #   delta_dollars = total_$ × (1 − 1/effective_multiplier)
            # This isolates the multiplier's $-contribution.  Independent of confidence-
            # level leverage — both actual and counterfactual use the same leverage.
            # Positive Δ$ = multiplier extracted positive boost.  Negative Δ$ = multiplier
            # amplified losses.
            if is_default or effective_mult == 1.0:
                delta_dollars = 0.0
            else:
                delta_dollars = total_d * (1.0 - 1.0 / effective_mult)

            if is_default:
                verdict = '(baseline reference)'
            else:
                if n < 5:
                    verdict = '⚠ Low N'
                elif total_d < 0:
                    verdict = '✗ HARMFUL'
                elif delta_dollars > 1.0:
                    verdict = '★ WORKING'
                elif abs(delta_dollars) <= 1.0:
                    verdict = '✓ Marginal'
                else:
                    verdict = '⚠ DRAG'

            # May 13: current-config multiplier (for demotion flag) — keyed on
            # invest-side value (matches the historical cell_multiplier column).
            current_mult = current_map.get(src) if not is_default else None
            is_demoted = (current_mult is not None and current_mult < inv_mult)
            rows.append({
                'source': src,
                # Backward-compat: 'multiplier' field still present (= inv side) so older
                # UI/exports don't break.  New 'inv_multiplier' / 'lev_multiplier' / 'effective_multiplier'
                # added May 21 — use these in updated table renderers.
                'multiplier': round(inv_mult, 2),
                'inv_multiplier': round(inv_mult, 2),
                'lev_multiplier': round(lev_mult, 2),
                'effective_multiplier': round(effective_mult, 2),
                'current_config_multiplier': round(current_mult, 2) if current_mult is not None else None,
                'is_demoted': is_demoted,
                'n': n,
                'wr_pct': round(wr, 1),
                'avg_pnl_pct': round(avg_pct, 4),
                'total_dollars': round(total_d, 2),
                'expect_per_trade': round(expect_d, 3),
                'profit_factor': round(pf, 2) if pf != float('inf') else 999.99,
                'baseline_avg_pct': round(baseline, 4) if baseline is not None else None,
                'delta_vs_baseline_dollars': round(delta_dollars, 2),
                'capped_count': capped,
                'verdict': verdict,
            })
        # Sort: rules first (by effective_multiplier desc), default last
        rows.sort(key=lambda r: (r['source'] == '[Default 1.0x]', -r['effective_multiplier']))
        return rows

    longs = _bucket_for_direction('LONG')
    shorts = _bucket_for_direction('SHORT')

    # Summary uplift line — per CLAUDE.md May 3 spec.  May 4 redesign:
    # rename "1x" → "baseline" terminology to avoid confusion with leverage
    # (multiplier is independent of confidence-level leverage).
    def _uplift(rows):
        # May 21: a row is "boosted" if its EFFECTIVE multiplier (inv × lev) ≠ 1.0.
        # This correctly captures "both" mode rows where inv=1 but lev=2 (or vice versa).
        def _eff(r):
            return r.get('effective_multiplier') or r.get('multiplier') or 1.0
        boosted = [r for r in rows if r['source'] != '[Default 1.0x]' and _eff(r) != 1.0]
        actual_total = sum(r['total_dollars'] for r in boosted)
        # Counterfactual at baseline (effective_mult=1.0) = total / effective_mult (linear scaling).
        # "Baseline" here means "what the same trades would have made if cell multiplier
        # was 1.0 on both sides", regardless of confidence-level leverage.
        sim_baseline = sum(r['total_dollars'] / _eff(r) for r in boosted if _eff(r))
        return {
            'multiplied_trades_n': sum(r['n'] for r in boosted),
            'actual_total_dollars': round(actual_total, 2),
            'simulated_baseline_dollars': round(sim_baseline, 2),
            'uplift_dollars': round(actual_total - sim_baseline, 2),
        }

    return {
        'longs': longs,
        'shorts': shorts,
        'summary': {'longs': _uplift(longs), 'shorts': _uplift(shorts)},
    }


def _compute_pattern_4cohort_coverage(orders):
    """4-Cohort Pattern Coverage (May 21 late ship per CLAUDE.md).

    Bucket every CLOSED trade by C-match × W-match into 4 cohorts:
      1. BOTH (matches at least one C AND at least one W) — crossed cohort
      2. C only (matches at least one C but no W) — pure loser-shape signature
      3. W only (matches at least one W but no C) — pure winner-shape signature
      4. TRULY UNMATCHED (matches NO C and NO W) — outside the entire taxonomy

    The framing fix: the original "Unmatched Loser" / "Unmatched Winner"
    classification (loser without C, winner without W) conflated TRULY
    unmatched trades with crossed trades. The crossover analysis (cross-batch
    pool) showed:
      - 50% of Unm.L cross-batch ALSO match a W pattern → they're "Both"
      - 63% of Unm.W cross-batch ALSO match a C pattern → they're "Both"

    This table separates those concerns cleanly. The TRULY UNMATCHED cohort
    is the genuine residual outside the C1-C9 + W1-W6 taxonomy.

    Returns dict with 'cohorts' (list of 4 cohort rows) + 'total' summary.
    Each cohort row includes N, W, L, WR%, Total $, Avg $/tr, and
    direction split.
    """
    closed = [o for o in orders if o.status == 'CLOSED' and o.pnl is not None and (getattr(o, 'entry_strategy', None) or '') != 'MANUAL']  # 🖐 operator (MANUAL) trades never grade a bot pattern cohort
    if not closed:
        return {'cohorts': [], 'total': {}}

    def _c_flags(o):
        s = set()
        for i in range(1, 10):
            if getattr(o, f'entry_pattern_c{i}_match', None) is True:
                s.add(f'C{i}')
        return s

    def _w_flags(o):
        # DB flags (only populated for trades opened after Phase 1 engine ship,
        # CLAUDE.md May 21 late evening). For older trades, fall back to
        # post-hoc computation via _compute_pattern_w_match so the cohort
        # bucketing stays correct across the entire historical window.
        s = set()
        any_populated = any(
            getattr(o, f'entry_pattern_w{i}_match', None) is True
            for i in range(1, 7)
        )
        if any_populated:
            for i in range(1, 7):
                if getattr(o, f'entry_pattern_w{i}_match', None) is True:
                    s.add(f'W{i}')
        else:
            # post-hoc fallback: compute from raw entry features
            try:
                w1, w2, w3, w4, w5, w6, _ = _compute_pattern_w_match(o)
                if w1: s.add('W1')
                if w2: s.add('W2')
                if w3: s.add('W3')
                if w4: s.add('W4')
                if w5: s.add('W5')
                if w6: s.add('W6')
            except Exception:
                pass
        return s

    cohorts = {'both': [], 'c_only': [], 'w_only': [], 'truly_unmatched': []}
    for o in closed:
        cm = _c_flags(o)
        wm = _w_flags(o)
        if cm and wm:
            cohorts['both'].append(o)
        elif cm:
            cohorts['c_only'].append(o)
        elif wm:
            cohorts['w_only'].append(o)
        else:
            cohorts['truly_unmatched'].append(o)

    def stat(cohort):
        n = len(cohort)
        if n == 0:
            return {'n': 0, 'w': 0, 'l': 0, 'wr_pct': 0.0, 'total_dollars': 0.0,
                    'avg_dollars_per_trade': 0.0, 'pct_of_batch': 0.0,
                    'long_n': 0, 'long_w': 0, 'long_total': 0.0,
                    'short_n': 0, 'short_w': 0, 'short_total': 0.0}
        w = sum(1 for o in cohort if (o.pnl or 0) > 0)
        tot = sum((o.pnl or 0) for o in cohort)
        long_sub = [o for o in cohort if o.direction == 'LONG']
        short_sub = [o for o in cohort if o.direction == 'SHORT']
        return {
            'n': n,
            'w': w,
            'l': n - w,
            'wr_pct': round(100*w/n, 1),
            'total_dollars': round(tot, 2),
            'avg_dollars_per_trade': round(tot/n, 2),
            'pct_of_batch': round(100*n/len(closed), 1),
            'long_n': len(long_sub),
            'long_w': sum(1 for o in long_sub if (o.pnl or 0) > 0),
            'long_total': round(sum((o.pnl or 0) for o in long_sub), 2),
            'short_n': len(short_sub),
            'short_w': sum(1 for o in short_sub if (o.pnl or 0) > 0),
            'short_total': round(sum((o.pnl or 0) for o in short_sub), 2),
        }

    return {
        'cohorts': [
            {'key': 'both', 'label': 'Both C and W match (crossed)', **stat(cohorts['both'])},
            {'key': 'c_only', 'label': 'C only (no W match)', **stat(cohorts['c_only'])},
            {'key': 'w_only', 'label': 'W only (no C match)', **stat(cohorts['w_only'])},
            {'key': 'truly_unmatched', 'label': 'TRULY UNMATCHED (no C, no W)', **stat(cohorts['truly_unmatched'])},
        ],
        'total': {
            'n': len(closed),
            'w': sum(1 for o in closed if (o.pnl or 0) > 0),
            'l': sum(1 for o in closed if (o.pnl or 0) <= 0),
            'total_dollars': round(sum((o.pnl or 0) for o in closed), 2),
        },
    }


def _compute_pattern_combo_tracker(orders, tracker='C'):
    """Pattern combo tracker (May 26 evening ship).

    Groups CLOSED trades by their sorted+joined pattern signature within ONE
    tracker (C or W). Surfaces combos like "C2+C4" or "W2+W4" that fire on
    the same trade — currently invisible in single-pattern trackers.

    Triggered by today's RENDERUSDT/IOUSDT LONG observation: both trades
    matched C2+C4 simultaneously but the combo wasn't a row in any table.

    Per-row metrics: N, W/L, WR%, Avg P&L %, Total $, NP%, AvgPeak%, R:R,
    TP+SL combined Δ$ (per Pattern C verdict logic), MULT 2× Δ$ (per
    Pattern W verdict logic), Verdict.

    Combos shown for both directions. Sorted by Total $ ascending (worst
    losers first). Trades with NO match in this tracker get combo='(none)'
    — useful baseline reference.

    No schema change — reads entry_pattern_{c1-9, w1-6}_match columns.
    Falls back to post-hoc Pattern W computation for trades without
    populated w flags (mirrors _compute_pattern_4cohort_coverage logic).
    """
    closed = [o for o in orders if o.status == 'CLOSED' and o.pnl is not None and (getattr(o, 'entry_strategy', None) or '') != 'MANUAL']  # 🖐 operator (MANUAL) trades never grade a bot pattern cohort
    if not closed:
        return {'rows': [], 'tracker': tracker}

    def _c_flags_list(o):
        out = []
        for i in range(1, 10):
            if getattr(o, f'entry_pattern_c{i}_match', None) is True:
                out.append(f'C{i}')
        return out

    def _w_flags_list(o):
        any_populated = any(
            getattr(o, f'entry_pattern_w{i}_match', None) is True
            for i in range(1, 7)
        )
        out = []
        if any_populated:
            for i in range(1, 7):
                if getattr(o, f'entry_pattern_w{i}_match', None) is True:
                    out.append(f'W{i}')
        else:
            try:
                w1, w2, w3, w4, w5, w6, _ = _compute_pattern_w_match(o)
                for idx, flag in enumerate([w1, w2, w3, w4, w5, w6], start=1):
                    if flag:
                        out.append(f'W{idx}')
            except Exception:
                pass
        return out

    def _cw_flags_list(o):
        # Combined C+W signature: C flags then W flags, e.g. ['C2','C4','W2'].
        # Surfaces the fine-grained "Both" cohort (Pattern C-loser sig co-firing
        # with a W-winner sig) that the coarse 4-Cohort Coverage table only
        # shows in aggregate. Lets us empirically check the C-blocks-W (Option C)
        # conflict resolution: does a C4+W2 trade behave like the C or the W?
        return _c_flags_list(o) + _w_flags_list(o)

    flags_fn = _c_flags_list if tracker == 'C' else (_w_flags_list if tracker == 'W' else _cw_flags_list)

    # Group by (combo_signature, direction)
    groups = {}
    for o in closed:
        flags = flags_fn(o)
        combo = '+'.join(flags) if flags else '(none)'
        direction = o.direction or 'UNKNOWN'
        key = (combo, direction)
        groups.setdefault(key, []).append(o)

    # Per-cohort TP+SL counterfactual (mirror Pattern C tracker logic)
    def _sim_combined(cohort, tp=0.10, sl=0.50):
        sim_d = 0.0
        actual_d = 0.0
        tp_fires = sl_fires = cut_winners = 0
        for o in cohort:
            nt = o.notional_value or ((o.investment or 0) * (o.leverage or 1))
            actual_pct = o.pnl_percentage or 0
            peak = o.peak_pnl
            trough = o.trough_pnl
            peak_at = getattr(o, 'peak_reached_at', None)
            trough_at = getattr(o, 'trough_reached_at', None)
            actual_d += actual_pct / 100.0 * nt
            tp_would_fire = peak is not None and peak >= tp
            sl_would_fire = trough is not None and trough <= -sl
            if tp_would_fire and sl_would_fire:
                if peak_at and trough_at:
                    if peak_at <= trough_at:
                        sim_pct, tp_fires = tp, tp_fires + 1
                    else:
                        sim_pct, sl_fires = -sl, sl_fires + 1
                        if actual_pct > 0: cut_winners += 1
                else:
                    sim_pct, tp_fires = tp, tp_fires + 1
            elif tp_would_fire:
                sim_pct, tp_fires = tp, tp_fires + 1
            elif sl_would_fire:
                sim_pct, sl_fires = -sl, sl_fires + 1
                if actual_pct > 0: cut_winners += 1
            else:
                sim_pct = actual_pct
            sim_d += sim_pct / 100.0 * nt
        return actual_d, sim_d, tp_fires, sl_fires, cut_winners

    # Per-cohort MULT 2× counterfactual
    def _sim_mult2x(cohort):
        actual_d = sum((o.pnl_percentage or 0) / 100.0 *
                       (o.notional_value or ((o.investment or 0) * (o.leverage or 1)))
                       for o in cohort)
        return actual_d  # at 2× returns 2 × actual; Δ$ = actual

    rows = []
    for (combo, direction), cohort in groups.items():
        n = len(cohort)
        if n < 1:
            continue
        winners = [o for o in cohort if (o.pnl or 0) > 0]
        losers = [o for o in cohort if (o.pnl or 0) <= 0]
        nps = [o for o in cohort if (o.peak_pnl or 0) <= 0]
        total_pnl = sum(o.pnl or 0 for o in cohort)
        avg_pct = sum(o.pnl_percentage or 0 for o in cohort) / n
        avg_peak = sum(o.peak_pnl or 0 for o in cohort) / n
        wr = (len(winners) / n * 100) if n else 0
        np_pct = (len(nps) / n * 100) if n else 0
        loser_pct = (len(losers) / n * 100) if n else 0
        avg_win = (sum(o.pnl for o in winners) / len(winners)) if winners else 0
        avg_loss = abs(sum(o.pnl for o in losers) / len(losers)) if losers else 0
        rr = (avg_loss / avg_win) if avg_win > 0 else (float('inf') if losers else 0)
        rr_str = '∞' if rr == float('inf') else ('—' if not winners else f'{rr:.1f}')

        actual_d, sim_d, tp_fires, sl_fires, cw = _sim_combined(cohort)
        combined_delta = sim_d - actual_d

        mult_delta = _sim_mult2x(cohort)  # Δ$ at 2× = original total (linear)

        # Verdict (mirror Pattern C/W logic)
        verdict = ''
        if n < 5:
            verdict = '⚠ Low N'
        elif n >= 30 and wr <= 40 and avg_pct <= -0.20 and total_pnl < 0:
            verdict = '⚠ FILTER CANDIDATE'
        elif n >= 30 and wr >= 70 and avg_pct >= 0.10 and total_pnl > 0:
            verdict = '★ MULTIPLIER CANDIDATE'
        elif n >= 10 and wr <= 45 and avg_pct <= -0.15 and total_pnl < 0:
            verdict = '⚠ Warning (filter trend)'
        elif n >= 10 and wr >= 60 and avg_pct > 0 and total_pnl > 0:
            verdict = '★ Winner trend — wait for N≥30'
        elif n >= 10 and wr >= 60 and (avg_pct <= 0 or total_pnl <= 0):
            verdict = '⚠ High WR but net losing'
        else:
            verdict = '✓ Inconclusive'

        rows.append({
            'combo': combo,
            'direction': direction,
            'n': n,
            'w': len(winners),
            'l': len(losers),
            'wr_pct': round(wr, 1),
            'avg_pnl_pct': round(avg_pct, 3),
            'total_dollars': round(total_pnl, 2),
            'np_count': len(nps),
            'np_rate_pct': round(np_pct, 1),
            'loser_pct': round(loser_pct, 1),
            'avg_peak_pct': round(avg_peak, 3),
            'rr_ratio': rr_str,
            'combined_delta_usd': round(combined_delta, 2),
            'combined_fires_tp': tp_fires,
            'combined_fires_sl': sl_fires,
            'combined_cut_winners': cw,
            'mult2x_delta_usd': round(mult_delta, 2),
            'verdict': verdict,
        })

    # Sort by total_dollars ascending (worst losers first), but pull "(none)" baseline rows to bottom
    rows.sort(key=lambda r: (r['combo'] == '(none)', r['total_dollars']))

    return {'rows': rows, 'tracker': tracker}


def _compute_pattern_cell_performance(orders):
    """Pattern Cell Ship Performance (May 21 Phase 2) — sister to Multiplier Cell
    Performance but for the NEW pattern-based shipping mechanism.

    Groups closed trades by pattern_cell_source (e.g., "C4", "W2+W4") and computes
    per-cell verdicts. Distinct from Multiplier Cell Performance because:
      - Source is a pattern label (C4/C8/W1/W2/W4) not a RSI×ADX coordinate
      - Pattern C cells can have fixed_tp/fixed_sl overrides (active exit-side effect
        even when inv_mult / lev_mult = 1.0×)
      - Verdict considers both sizing AND exit effects

    Returns dict with 'rules' (list of per-cell rows) and 'summary' (aggregate uplift).
    """
    closed = [o for o in orders if o.status == 'CLOSED' and o.pnl is not None and (getattr(o, 'entry_strategy', None) or '') != 'MANUAL']  # 🖐 operator (MANUAL) trades never grade a bot cell — baseline included
    if not closed:
        return {'rules': [], 'summary': {}}

    # Pull current config rules so we can flag demoted cells AND surface configured
    # TP/SL even when a cell hasn't traded yet (informational).
    try:
        cfg_rules = getattr(config.trading_config.thresholds, 'pattern_cell_rules', []) or []
    except Exception:
        cfg_rules = []

    # Brief description map mirrors the UI labels — keep in sync if patterns added.
    PATTERN_BRIEF = {
        'C1': 'Capitulation chase', 'C2': 'Macro counter-trend', 'C3': 'Stretch exhaustion',
        'C4': 'Low-vol chop', 'C5': 'Slow Climber Death', 'C6': 'Macro over-extended same dir',
        'C7': 'Pair Countertrend Bounce', 'C8': 'Oversold/Overbought Chop',
        'C9': 'Low-vol Countertrend Chop',
        'W1': 'HighConv trend', 'W2': 'Macro tailwind', 'W3': 'Energetic vol breakout',
        'W4': 'Pullback aligned', 'W5': 'Confluence',
        'W6': 'BTC Tailwind/Bear',
    }

    # Build rule-lookup keyed by (pattern, direction). Pattern Cell rules apply at
    # entry time, but a trade may carry multiple matched patterns in its source
    # label (e.g., "C4+C8"). For attribution we surface ALL trades matching by
    # exact source string as one row, AND also synthesize "no shipped trade yet"
    # rows for cells configured but not yet triggered.
    rule_index = {}
    for r in cfg_rules:
        try:
            p = r.get('pattern', '')
            d = r.get('direction', '')
            if not p or not d:
                continue
            rule_index[(p, d)] = r
        except Exception:
            continue

    # Compute direction baseline = avg P&L% on non-multiplied non-pattern trades.
    def _direction_baseline(direction):
        base = [o for o in closed if o.direction == direction
                and (o.cell_multiplier or 1.0) == 1.0
                and (getattr(o, 'pattern_cell_source', None) is None)
                and o.pnl_percentage is not None]
        if not base:
            return None
        return sum(o.pnl_percentage for o in base) / len(base)

    bl_long = _direction_baseline('LONG')
    bl_short = _direction_baseline('SHORT')

    # Group closed trades by (direction, pattern_cell_source)
    groups = {}
    for o in closed:
        if getattr(o, 'exit_override_at', None) is not None:
            continue   # ✎ the operator replaced this trade's exit: its fixed TP/SL are his, not the cell's
        src = getattr(o, 'pattern_cell_source', None)
        if not src:
            continue
        key = (o.direction, src)
        groups.setdefault(key, []).append(o)

    rows = []
    for (direction, src), os_ in groups.items():
        n = len(os_)
        wins = [o for o in os_ if (o.pnl or 0) > 0]
        losses = [o for o in os_ if (o.pnl or 0) <= 0]
        wr = 100.0 * len(wins) / n if n else 0.0
        avg_pct = sum((o.pnl_percentage or 0) for o in os_) / n if n else 0
        total_d = sum((o.pnl or 0) for o in os_)
        expect_d = total_d / n if n else 0
        win_d = sum((o.pnl or 0) for o in wins)
        loss_d = abs(sum((o.pnl or 0) for o in losses))
        pf = (win_d / loss_d) if loss_d > 0 else (float('inf') if win_d > 0 else 0)
        capped = sum(1 for o in os_ if getattr(o, 'cell_multiplier_capped', False))

        # Aggregate inv/lev/effective mult — use mode (most common value) across
        # the cohort (config can change mid-batch; we report what trades actually used)
        inv_mults = [o.cell_multiplier for o in os_ if o.cell_multiplier is not None]
        lev_mults = [getattr(o, 'cell_lev_multiplier', None) or 1.0 for o in os_]
        avg_inv = sum(inv_mults) / max(len(inv_mults), 1)
        avg_lev = sum(lev_mults) / max(len(lev_mults), 1)
        avg_eff = avg_inv * avg_lev

        # Fixed TP/SL — surface from any trade in the group (consistent if rule unchanged)
        fixed_tp = next((getattr(o, 'pattern_fixed_tp_pct', None) for o in os_ if getattr(o, 'pattern_fixed_tp_pct', None) is not None), None)
        fixed_sl = next((getattr(o, 'pattern_fixed_sl_pct', None) for o in os_ if getattr(o, 'pattern_fixed_sl_pct', None) is not None), None)

        # Count close_reasons for diagnostic (how often did fixed TP/SL fire?)
        n_fixed_tp = sum(1 for o in os_ if o.close_reason and 'PATTERN_FIXED_TP' in o.close_reason)
        n_fixed_sl = sum(1 for o in os_ if o.close_reason and 'PATTERN_FIXED_SL' in o.close_reason)

        # Δ$ vs baseline = total_$ × (1 - 1/effective_mult). For pure-fixed-exit
        # cells (eff=1.0×) this is zero — they're shipped via exits, not sizing.
        # The exit-side effect on $ is implicit in total_d itself (already capped).
        if avg_eff == 1.0:
            delta_dollars = 0.0
        else:
            delta_dollars = total_d * (1.0 - 1.0 / avg_eff)

        # Brief description — derived from src label. For single-pattern (e.g. "W1")
        # use the brief directly; for combo (e.g., "C4+C8") build comma list.
        parts = src.split('+')
        brief_parts = [PATTERN_BRIEF.get(p, p) for p in parts]
        brief = ', '.join(brief_parts)

        # Verdict — for sized cells use Phase 3 matrix; for pure-exit cells use simpler logic
        if n < 5:
            verdict = '⚠ Low N'
        elif avg_eff > 1.0:
            # Sizing cell — standard verdict
            if total_d < 0:
                verdict = '✗ HARMFUL'
            elif wr >= 70 and delta_dollars > 1.0:
                verdict = '★ WORKING'
            elif delta_dollars > 1.0:
                verdict = '✓ Marginal'
            elif delta_dollars < -1.0:
                verdict = '⚠ DRAG'
            else:
                verdict = '✓ Marginal'
        else:
            # Pure exit cell (C-rule with fixed TP/SL, mult=1.0)
            # Verdict based on fixed exits firing + total $ outcome
            if total_d > 0:
                verdict = '★ EXITS WORKING'
            elif total_d > -10:
                verdict = '✓ Marginal (exits)'
            elif n_fixed_tp + n_fixed_sl >= n * 0.5:
                # At least half the cohort hit fixed TP or SL
                verdict = '✓ Exits firing'
            else:
                verdict = '⚠ Exits not firing'

        # Per-direction baseline for context
        baseline = bl_long if direction == 'LONG' else bl_short

        rows.append({
            'source': src,
            'brief': brief,
            'direction': direction,
            'inv_multiplier': round(avg_inv, 2),
            'lev_multiplier': round(avg_lev, 2),
            'effective_multiplier': round(avg_eff, 2),
            'fixed_tp_pct': fixed_tp,
            'fixed_sl_pct': fixed_sl,
            'n': n,
            'wr_pct': round(wr, 1),
            'avg_pnl_pct': round(avg_pct, 4),
            'total_dollars': round(total_d, 2),
            'expect_per_trade': round(expect_d, 3),
            'profit_factor': round(pf, 2) if pf != float('inf') else 999.99,
            'baseline_avg_pct': round(baseline, 4) if baseline is not None else None,
            'delta_vs_baseline_dollars': round(delta_dollars, 2),
            'capped_count': capped,
            'n_fixed_tp_fires': n_fixed_tp,
            'n_fixed_sl_fires': n_fixed_sl,
            'verdict': verdict,
        })

    # Synthesize rows for configured cells that haven't traded yet — informational
    # (operator can see all configured rules + their settings even at zero N).
    traded_sources = {r['source'] for r in rows}
    for (p, d), rule in rule_index.items():
        # A configured single-pattern cell may map to a multi-pattern source label
        # if the trade matched multiple patterns. Skip if the EXACT pattern label
        # (no combos) has been traded.
        if p in traded_sources:
            continue
        # Check if a combo with this pattern exists
        if any(p in s.split('+') for s in traded_sources):
            continue
        inv = float(rule.get('inv_mult', 1.0) or 1.0)
        lev = float(rule.get('lev_mult', 1.0) or 1.0)
        rows.append({
            'source': p,
            'brief': PATTERN_BRIEF.get(p, p),
            'direction': d,
            'inv_multiplier': round(inv, 2),
            'lev_multiplier': round(lev, 2),
            'effective_multiplier': round(inv * lev, 2),
            'fixed_tp_pct': rule.get('fixed_tp_pct'),
            'fixed_sl_pct': rule.get('fixed_sl_pct'),
            'n': 0,
            'wr_pct': 0.0,
            'avg_pnl_pct': 0.0,
            'total_dollars': 0.0,
            'expect_per_trade': 0.0,
            'profit_factor': 0,
            'baseline_avg_pct': None,
            'delta_vs_baseline_dollars': 0.0,
            'capped_count': 0,
            'n_fixed_tp_fires': 0,
            'n_fixed_sl_fires': 0,
            'verdict': '⏳ No trades yet',
        })

    # Sort: by direction, then by N desc, then by source
    rows.sort(key=lambda r: (r['direction'], -r['n'], r['source']))

    # Summary uplift across all cells
    def _eff_for_row(r):
        return r.get('effective_multiplier') or 1.0
    boosted = [r for r in rows if r['n'] > 0 and _eff_for_row(r) != 1.0]
    actual_total = sum(r['total_dollars'] for r in boosted)
    sim_baseline = sum(r['total_dollars'] / _eff_for_row(r) for r in boosted if _eff_for_row(r))
    fixed_cells = [r for r in rows if r['n'] > 0 and _eff_for_row(r) == 1.0 and (r['fixed_tp_pct'] is not None or r['fixed_sl_pct'] is not None)]
    fixed_total = sum(r['total_dollars'] for r in fixed_cells)
    fixed_n = sum(r['n'] for r in fixed_cells)
    summary = {
        'boosted_trades_n': sum(r['n'] for r in boosted),
        'boosted_actual_dollars': round(actual_total, 2),
        'boosted_baseline_dollars': round(sim_baseline, 2),
        'boosted_uplift_dollars': round(actual_total - sim_baseline, 2),
        'fixed_exit_trades_n': fixed_n,
        'fixed_exit_total_dollars': round(fixed_total, 2),
    }

    return {'rules': rows, 'summary': summary}




# ----- Investor Portfolio -----

class InvestorTransfer(BaseModel):
    from_investor_id: int
    to_investor_id: int
    amount: float                       # USD of CURRENT VALUE to move (operator: "transfer in dollars")


class InvestorCreate(BaseModel):
    name: str
    eth_wallet: Optional[str] = None   # optional at creation; can be added later via PATCH
    deposit_amount: Optional[float] = None   # Aug-24: optional initial deposit at creation (same NAV math as /deposit)
    founding: bool = False                   # Sep-21: this share DIVIDES pre-existing capital (NAV 1.0), it is not new money
    preview: bool = False                    # 📈 (337 I4) dry run: the price + nav_start_warning, nothing written (no lock taken)
    joined: Optional[str] = None             # 🗓 (DECISION_LOG 488) the JOINED date (YYYY-MM-DD, UTC-3 day) — blank / today = now
    from_investor_id: Optional[int] = None   # 🗓 (DECISION_LOG 490) NO new money: deposit_amount = the value taken from this investor's capital
                                             # ON the joined day, priced at that day's opening NAV (a dated transfer — nothing enters the fund)
    from_all_prorata: bool = False           # 🗓 (490) … or from ALL current holders, pro rata by the shares they held that day
    capital_source: Optional[str] = None     # 🗓 (490 review) "new" | "share" | "all" — explicit, so a missing giver is a 400, never a deposit


def add_joined_at(joined: Optional[str], today_utc3, prior_times) -> Optional[datetime]:
    """🗓 (DECISION_LOG 488) the Add-Investor JOINED date → the naive-UTC created_at to store (00:00 UTC-3 = 03:00 UTC of that day), or
    None = keep "now" (blank or today). prior_times = created_at of ledger rows ALREADY under this id before the new investor (a recycled
    id from the pre-AUTOINCREMENT era): a date at or before one of them would pull that old holder's rows into the new investor's ledger
    and statements (the same scope rule as investor_joined_change, DL 478). Raises ValueError (operator-readable). PURE."""
    if joined is None or not str(joined).strip():
        return None
    try:
        d = datetime.strptime(str(joined).strip(), "%Y-%m-%d").date()
    except ValueError:
        raise ValueError("Joined date must be YYYY-MM-DD")
    if d > today_utc3:
        raise ValueError("The joined date cannot be in the future")
    if d == today_utc3:
        return None
    at = datetime(d.year, d.month, d.day, 3, 0, 0)
    if any(t is not None and t >= at - _JOIN_GRACE for t in prior_times):
        raise ValueError("An older ledger entry under this investor id would join the new investor's history — choose a later date")
    return at


def dated_share_transfer(amount: float, nav_then: float, nav_now: float, src_shares_now: float, src_shares_then: float,
                         src_deposited: float, src_value_pnl_now: float = None) -> dict:
    """🗓 (DECISION_LOG 490) a share of an EXISTING investor's capital given to a new investor FROM the joined day — no money enters or
    leaves, NAV unchanged. Shares = amount ÷ the joined day's opening NAV (the transfer core prices it: shares + the moved deposit basis,
    investor_transfer_split — the recipient's basis = amount, so her P&L = the move since that day). Refused when the giver did not hold
    those shares on that day or does not hold them now. → {shares, basis, value_now, pnl, src_value_before, src_value_after,
    src_pnl_change}. src_pnl_change = −pnl when the whole amount carries basis. PURE."""
    if not (nav_then and float(nav_then) > 0):
        raise ValueError("No NAV for that day")
    if float(src_shares_then) + 1e-9 < float(amount) / float(nav_then):
        raise ValueError(f"On that day the giver held {float(src_shares_then):,.4f} shares (${float(src_shares_then) * float(nav_then or 0):,.2f}) — "
                         f"less than ${float(amount):,.2f}")
    mv = investor_transfer_split(amount, nav_then, src_shares_now, src_deposited)
    value_now = mv["shares"] * float(nav_now)
    before = float(src_shares_now) * float(nav_now)
    after = (float(src_shares_now) - mv["shares"]) * float(nav_now)
    return dict(shares=mv["shares"], basis=mv["basis"], value_now=round(value_now, 2), pnl=round(value_now - mv["basis"], 2),
                src_value_before=round(before, 2), src_value_after=round(after, 2), src_pnl_change=round((after - before) + mv["basis"], 2))


def backdate_preview(dep: float, nav_now: float, nav_then: float, holdings: list) -> dict:
    """🗓 (DECISION_LOG 488, operator option 1) INFORMATION ONLY — what pricing a NEW deposit at the joined date's NAV would do, never
    applied: the money arrives today, so equity grows by `dep`; shares issued at the old NAV change the NAV for everyone. holdings =
    [(name, shares)] of the existing investors. → {nav_then, new_shares, nav_after, value, pnl, others: [{name, before, after, delta}],
    fund_before, fund_after}. Σ deltas = −pnl (a transfer between investors, no new profit). PURE."""
    S = sum(sh for _, sh in holdings)
    E = nav_now * S
    sh_new = dep / nav_then
    nav_after = (E + dep) / (S + sh_new) if (S + sh_new) > 0 else nav_now
    others = [dict(name=n, before=round(sh * nav_now, 2), after=round(sh * nav_after, 2), delta=round(sh * (nav_after - nav_now), 2))
              for n, sh in holdings]
    value = sh_new * nav_after
    return dict(nav_then=round(nav_then, 6), new_shares=round(sh_new, 6), nav_after=round(nav_after, 6), value=round(value, 2),
                pnl=round(value - dep, 2), others=others, fund_before=round(E, 2), fund_after=round(E + dep, 2))


_ETH_ADDR_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")

def _clean_eth_wallet(raw) -> Optional[str]:
    """'' / None → None (clears). Otherwise must be a 42-char 0x-hex EVM address (checksum case preserved)."""
    w = (raw or "").strip()
    if not w:
        return None
    if not _ETH_ADDR_RE.match(w):
        raise HTTPException(400, "Invalid ETH address — expected 0x followed by 40 hex characters")
    return w

class InvestorDeposit(BaseModel):
    investor_id: int
    amount: float
    preview: bool = False   # 📈 (337 I4) dry run: the price + nav_start_warning, nothing written (no lock taken)

class InvestorWithdraw(BaseModel):
    investor_id: int
    amount: float

class InvestorRename(BaseModel):
    name: Optional[str] = None
    eth_wallet: Optional[str] = None   # PATCH: send to set/edit ('' clears); omit to leave unchanged
    deposit_total: Optional[float] = None  # Aug-24: EDIT the deposited total — the delta vs current is applied at NAV (deposit/withdraw + ledger)
    joined: Optional[str] = None           # 🗓 (11-05) YYYY-MM-DD, UTC-3 day — must not change which ledger rows belong to the investor


def _open_unrealized_pnl(open_orders) -> float:
    """Gross unrealized P&L of open positions from their live-tracked current_price.
    Gross (no fee deduction): fees are paid from the BNB balance at close, and BNB
    is already counted in portfolio value — netting fees here would double-count."""
    total = 0.0
    for o in open_orders:
        cp = o.current_price
        if not cp or cp <= 0 or not o.quantity or not o.entry_price:
            continue
        raw = (cp - o.entry_price) * o.quantity
        total += raw if o.direction == "LONG" else -raw
    return total


def live_equity_parts(bal: dict, live_open) -> tuple:
    """🏦 (DECISION_LOG 344) THE live USDT-equity definition → (usdt_equity, usdt_unrealized, usdt_initial_margin).
    usdt_equity = Binance's USDT-asset marginBalance (walletBalance + unrealizedProfit over EVERY USDT-margined position — bot rows,
    imported and untracked app trades alike); callers add the BNB leg (bnb_total × price) themselves. Per-USDT-asset on purpose:
    in Multi-Assets mode totalMarginBalance also values BNB, which would then be counted twice (the go-live preflight refuses
    Multi-Assets mode anyway). Legacy fallback (a balance payload without the 344 keys — old stubs): walletBalance + the DB rows'
    unrealized and ccxt 'used', i.e. the pre-344 formula."""
    if 'usdt_margin_balance' in bal:
        return (float(bal.get('usdt_margin_balance') or 0.0), float(bal.get('usdt_unrealized') or 0.0),
                float(bal.get('usdt_initial_margin') or 0.0))
    u = _open_unrealized_pnl(live_open)
    return float(bal.get('usdt_total') or 0.0) + u, u, float(bal.get('usdt_used') or 0.0)


# ⚡ Oct-5 refresh fix 3 (DECISION_LOG 212): the dashboard's 10-s batch hit the paper-book recompute 3× (balance card, investors,
# status) — ~24 sum queries on the ONE uvicorn worker that also runs the scan loops. Dashboard reads share one result for
# _PAPER_BOOK_TTL_S; money paths (deposits / withdrawals / NAV snapshots / engine sizing) always pass fresh=True or call the
# engine directly. The engine recomputes its own balance on every fill / close, so nothing it trades on depends on these reads.
_PAPER_BOOK = {"t": 0.0, "free": None, "bnb": None, "margin": None, "gen": 0}
_PAPER_BOOK_TTL_S = 4.0
_PAPER_BOOK_LOCK = asyncio.Lock()


def _paper_book_invalidate():
    _PAPER_BOOK["t"] = 0.0
    _PAPER_BOOK["gen"] += 1   # a recompute already in flight must not re-cache pre-reset values (review)


async def _paper_book(db: AsyncSession, fresh: bool = False):
    """(free USDT, BNB reserve USD, open margin) of the PAPER book — one snapshot, so free + margin never straddle a fill / close
    (review). fresh=False → a ≤ _PAPER_BOOK_TTL_S-old shared copy (dashboard only)."""
    def _hit():
        return (not fresh and _PAPER_BOOK["free"] is not None
                and time.monotonic() - _PAPER_BOOK["t"] < _PAPER_BOOK_TTL_S)
    if _hit():
        return _PAPER_BOOK["free"], _PAPER_BOOK["bnb"], _PAPER_BOOK["margin"]
    async with _PAPER_BOOK_LOCK:   # concurrent batch requests wait for ONE recompute instead of running three
        if _hit():
            return _PAPER_BOOK["free"], _PAPER_BOOK["bnb"], _PAPER_BOOK["margin"]
        gen = _PAPER_BOOK["gen"]
        free = await trading_engine._recalculate_paper_balance(db)
        bnb = await trading_engine._recalculate_paper_bnb(db)
        margin = float((await db.execute(select(func.coalesce(func.sum(Order.investment), 0.0)).where(
            and_(Order.status == "OPEN", Order.is_paper == True)))).scalar() or 0.0)
        if gen == _PAPER_BOOK["gen"]:
            _PAPER_BOOK.update(t=time.monotonic(), free=free, bnb=bnb, margin=margin)
        return free, bnb, margin


DASH_BALANCE_MAX_AGE_S = 4.0   # 🌡 (DECISION_LOG 814) a dashboard read may reuse an account read at most this old (the cards refresh every 5 s)


async def _portfolio_components(db: AsyncSession, fresh: bool = True) -> dict:
    """Single source of truth for equity components (Jul 2, 2026 review refactor).

    Returns {free, margin, unrealized, bnb, realized_equity, total_equity}.
    total_equity = TRUE equity (includes open unrealized P&L); realized_equity
    excludes it (stable seed/day-return baseline).

    Raises RuntimeError when the live balance fetch fails — get_balance fail-opens
    to zeros, and persisting those as NAV or pricing share issuance against them
    would corrupt the record (review C1). Callers either surface the error (API)
    or skip the cycle (snapshot loop)."""
    await trading_engine.initialize(db)
    if trading_engine.is_paper_mode:
        free, bnb_usd, margin = await _paper_book(db, fresh=fresh)   # one snapshot (free + margin consistent)
        result = await db.execute(
            select(Order).where(and_(Order.status == "OPEN", Order.is_paper == True))
        )
        open_orders = result.scalars().all()   # unrealized P&L of the positions open now
        realized = free + margin + bnb_usd
    else:
        # 🌡 (814) dashboard reads (fresh=False) reuse the account read /api/balance made this instant; NAV writes and share pricing never do
        bal = await (binance_service.get_balance() if fresh else binance_service.get_balance_shared(DASH_BALANCE_MAX_AGE_S))
        if not bal.get('ok', True):
            raise RuntimeError("Binance balance fetch failed — refusing zero-equity fallback")
        bnb_price = await binance_service.get_bnb_price()
        bnb_usd = bal['bnb_total'] * bnb_price if bnb_price > 0 else 0
        result = await db.execute(
            select(Order).where(and_(Order.status == "OPEN", Order.is_paper == False))
        )
        open_orders = result.scalars().all()
        # 🏦 (344) ONE live-equity definition with /api/balance: total = USDT marginBalance (all positions, untracked included)
        # + BNB; realized = walletBalance + BNB (the closed-P&L baseline the day-return walk needs); margin = USDT initialMargin.
        _usdt_eq, _unrl_live, _im = live_equity_parts(bal, open_orders)
        free, margin = bal['usdt_free'], _im
        realized = bal['usdt_total'] + bnb_usd
        return {"free": free, "margin": margin, "unrealized": _unrl_live, "bnb": bnb_usd,
                "realized_equity": realized, "total_equity": _usdt_eq + bnb_usd}
    unrealized = _open_unrealized_pnl(open_orders)
    return {"free": free, "margin": margin, "unrealized": unrealized, "bnb": bnb_usd,
            "realized_equity": realized, "total_equity": realized + unrealized}


async def _get_portfolio_value(db: AsyncSession) -> float:
    """Total TRUE equity: free + margin + open unrealized P&L + BNB.

    Jul 2, 2026 fix: unrealized P&L was previously excluded, so NAV/share jumped
    stepwise on every close instead of tracking true equity — and deposits made
    while positions were open priced shares at a slightly wrong NAV."""
    return (await _portfolio_components(db))["total_equity"]


async def _paper_capital_seed(db: AsyncSession) -> float:
    """The fund's SEEDED capital: USDT seed + BNB seed (operator, Aug-10: 'USDT seed 2800->2900,
    total $3000 unchanged' — the BNB tranche is capital, not a freebie).

    Reads BotState.runtime_initial_total_usd, the IMMUTABLE baseline set once at cold start. The
    first version read config.trading_config directly, which the operator can hot-edit — raising
    `paper_balance` to 5,000 would have retroactively created $2,000 of at-par minting room. That
    column exists precisely for this bug class (see its comment in models.py). Config is the
    fallback only when the baseline is NULL (pre-column rows; the engine backfills it on init).
    """
    st = (await db.execute(select(BotState).limit(1))).scalar_one_or_none()
    _base = getattr(st, "runtime_initial_total_usd", None) if st is not None else None
    if _base:
        return float(_base)
    _c = config.trading_config
    return float(_c.paper_balance or 0.0) + float(_c.paper_bnb_initial_usd or 0.0)


async def _founding_allocated(db: AsyncSession) -> float:
    """Capital ever issued as founding shares — MONOTONIC, so deleting or editing an investor
    cannot reopen room (deep review exploit; see BotState.founding_allocated_usd)."""
    st = (await db.execute(select(BotState).limit(1))).scalar_one_or_none()
    return float(getattr(st, "founding_allocated_usd", 0.0) or 0.0) if st is not None else 0.0


async def _get_total_shares(db: AsyncSession) -> float:
    result = await db.execute(select(func.coalesce(func.sum(Investor.shares), 0.0)))
    return result.scalar()


# 📈 (DECISION_LOG 337) NAV history "fund start" epoch — a READ boundary over nav_snapshots, never a delete.
_NAV_SHARES_EPS = 1e-6   # total shares at/below this = "no shares" (pro-rata dust); the epoch trigger's zero


def _nav_day_utc3(now_utc: datetime) -> str:
    """UTC-3 calendar day of a UTC-naive moment — the same day key NavSnapshot.date uses."""
    return (now_utc.replace(tzinfo=timezone.utc).astimezone(timezone(timedelta(hours=-3)))).strftime("%Y-%m-%d")


def nav_snapshot_in_epoch(snap_date, snap_updated_at, epoch_start, epoch_started_at) -> bool:
    """THE epoch rule (pure). No epoch -> every row counts. Otherwise a row counts iff its day is AFTER the epoch day,
    or it IS the epoch day and it was written at/after the epoch moment (the day row is upserted hourly, so a row last
    written before the epoch still holds the previous fund's NAV — it must not leak into the new history)."""
    if not epoch_start:
        return True
    if snap_date > epoch_start:
        return True
    if snap_date < epoch_start:
        return False
    if epoch_started_at is None:        # date-only epoch (never written by this code) — the whole day counts
        return True
    return snap_updated_at is not None and snap_updated_at >= epoch_started_at


def _nav_epoch_clause(epoch_start, epoch_started_at):
    """SQL twin of nav_snapshot_in_epoch (tests pin the two to the same answer). None = no filter."""
    if not epoch_start:
        return None
    if epoch_started_at is None:
        return NavSnapshot.date >= epoch_start
    return or_(NavSnapshot.date > epoch_start,
               and_(NavSnapshot.date == epoch_start, NavSnapshot.updated_at >= epoch_started_at))


async def _get_nav_epoch(db: AsyncSession):
    """(nav_epoch_start, nav_epoch_started_at) from the BotState singleton, or (None, None)."""
    st = (await db.execute(select(BotState).limit(1))).scalar_one_or_none()
    if st is None:
        return None, None
    return getattr(st, "nav_epoch_start", None), getattr(st, "nav_epoch_started_at", None)


async def _set_nav_epoch(db: AsyncSession, reason: str, now_utc: datetime = None):
    """Start a new NAV history NOW. Writes ONLY the three BotState epoch fields — no snapshot is touched.
    The caller commits. Returns (epoch_start, epoch_started_at); raises RuntimeError if BotState is missing."""
    st = (await db.execute(select(BotState).limit(1))).scalar_one_or_none()
    if st is None:
        raise RuntimeError("BotState row missing — cannot record the NAV epoch")
    now_utc = now_utc or datetime.utcnow()
    st.nav_epoch_start = _nav_day_utc3(now_utc)
    st.nav_epoch_started_at = now_utc
    st.nav_epoch_start_nav = None                 # ⚪ (813) the next snapshot records the new start
    logger.info(f"[NAV_EPOCH] New NAV history starts {st.nav_epoch_start} ({now_utc.isoformat()} UTC) — reason: {reason}. "
                f"Earlier nav_snapshots rows are KEPT (display boundary only).")
    return st.nav_epoch_start, st.nav_epoch_started_at


async def _nav_epoch_after_share_change(db: AsyncSession, shares_before: float):
    """Called inside _investor_serialized after every share mutator (before its commit): a > 0 -> 0 transition of the
    fund's TOTAL shares (last investor deleted, full withdrawal, pro-rata full withdraw-all, deposit edit to 0) ends
    the fund's life -> a new NAV history starts. 0 -> 0 and > 0 -> > 0 are no-ops (idempotent)."""
    if shares_before is None or shares_before <= _NAV_SHARES_EPS:
        return False
    after = await _get_total_shares(db)          # autoflush: sees the handler's pending changes
    if after > _NAV_SHARES_EPS:
        return False
    await _set_nav_epoch(db, reason=f"total shares {shares_before:.6f} -> {after:.6f}")
    return True


NAV_REBUILD_START_TOL = 150.0   # USD: pre-top-up snapshots carry open P&L and fees
NAV_REBUILD_TOPUP_DAY = datetime(2026, 10, 26).date()   # (422) the one top-up the one-time restatement may touch


async def _nav_paper_flows(db: AsyncSession):
    """(422) paper_balance / paper_bnb_initial_usd edits after the batch's first paper order = paper top-ups [(time, amount)]; earlier edits are the starting capital (same rule as DL 386)."""
    _first = (await db.execute(select(func.min(Order.opened_at)).where(Order.is_paper == True))).scalar()
    if _first is None:
        return []
    rows = (await db.execute(select(ConfigChangeLog.changed_at, ConfigChangeLog.old_value, ConfigChangeLog.new_value).where(and_(
        ConfigChangeLog.field.in_(("paper_balance", "paper_bnb_initial_usd")), ConfigChangeLog.changed_at > _first)).order_by(ConfigChangeLog.changed_at))).all()
    out = []
    for t, o, n in rows:
        try:
            a = float(n) - float(o)
        except (TypeError, ValueError):
            continue
        if abs(a) >= 0.005:
            out.append((t, a))
    return out


async def _nav_rebuild_once(db: AsyncSession) -> bool:
    """(422) ONE-TIME, paper only: the current fund's history was priced with a top-up counted as profit. Restates the sole investor and the epoch's nav_snapshots on the real path: start capital at
    NAV 1.00, each top-up minted at the NAV before it. portfolio_value and updated_at of every snapshot stay; old values are logged. Refuses (logs, changes nothing) unless the data fits exactly; the
    ledger marker makes it run once. The caller commits."""
    from services.nav_flows import REBUILD_MARK, rebuild_plan, shares_at
    from sqlalchemy.orm.attributes import flag_modified
    if not trading_engine.is_paper_mode:
        return False
    if (await db.execute(select(func.count(InvestorLedger.id)).where(InvestorLedger.note.like(f"%{REBUILD_MARK}%")))).scalar():
        return False
    flows = await _nav_paper_flows(db)
    # pinned to the one known case (operator's 10-26 top-up): any other history is left alone, whatever it looks like
    if not (len(flows) == 1 and abs(flows[0][1] - 7100.0) < 0.01 and flows[0][0].date() == NAV_REBUILD_TOPUP_DAY):
        if flows:
            logger.warning(f"[NAV_REBUILD] skipped: flows {flows} are not the 10-26 +$7,100 top-up")
        return False
    invs = (await db.execute(select(Investor))).scalars().all()
    ep_day, ep_at = await _get_nav_epoch(db)
    if len(invs) != 1 or ep_day is None or ep_at is None or invs[0].shares <= _NAV_SHARES_EPS:
        logger.warning(f"[NAV_REBUILD] skipped: needs exactly one investor with shares and an epoch (investors {len(invs)}, epoch {ep_day})")
        return False
    inv = invs[0]
    led = (await db.execute(select(InvestorLedger).where(InvestorLedger.investor_id == inv.id))).scalars().all()
    if len(led) != 1 or led[0].type not in ("FOUNDING", "DEPOSIT", "OPENING"):
        logger.warning(f"[NAV_REBUILD] skipped: {inv.name} has {len(led)} ledger rows, expected the single opening one")
        return False
    if flows[0][0] < ep_at or led[0].created_at is None or led[0].created_at >= flows[0][0]:
        logger.warning("[NAV_REBUILD] skipped: the top-up must fall inside the epoch, after the investor's opening row")
        return False
    # the batch's capital = today's config − the top-up, IF the log row agrees with today's config. runtime_initial_total_usd is NOT it: never re-anchored on a reset (production read 1,300.31)
    _c = config.trading_config
    start = float(_c.paper_balance or 0) + float(_c.paper_bnb_initial_usd or 0) - flows[0][1]
    _row = (await db.execute(select(ConfigChangeLog.old_value, ConfigChangeLog.new_value).where(and_(ConfigChangeLog.field == "paper_balance", ConfigChangeLog.changed_at >= flows[0][0] - timedelta(seconds=1),
                                                                                                          ConfigChangeLog.changed_at <= flows[0][0] + timedelta(seconds=1))))).first()   # a window: SQLite compares datetimes as text, and a func.now() row has no microseconds, so == never matches
    if _row is None or abs(float(_row[1]) - float(_c.paper_balance or 0)) > 0.01 or abs(float(_row[0]) + float(_c.paper_bnb_initial_usd or 0) - start) > 0.01:
        logger.warning(f"[NAV_REBUILD] skipped: the top-up log row {_row} does not agree with today's config (start {start:.2f})")
        return False
    closed = [(c, float(p or 0)) for c, p in (await db.execute(select(Order.closed_at, Order.pnl).where(and_(Order.is_paper == True, Order.status == 'CLOSED')))).all() if c is not None]
    steps, final_shares = rebuild_plan(start, flows, closed)
    clause = _nav_epoch_clause(ep_day, ep_at)
    snaps = (await db.execute(select(NavSnapshot).where(clause).order_by(NavSnapshot.date))).scalars().all()
    _first = (await db.execute(select(func.min(Order.opened_at)).where(Order.is_paper == True))).scalar()
    if not snaps or any(x.date < _nav_day_utc3(_first) for x in snaps):
        logger.warning(f"[NAV_REBUILD] skipped: {len(snaps)} epoch snapshots, or one older than the batch's first order")
        return False
    # independent proof of the start: snapshots written BEFORE the top-up, while config still said the old balance. Value − closed P&L so far = the capital then (open positions move it, hence the tolerance)
    _pre = [x for x in snaps if x.updated_at and x.updated_at < flows[0][0]]
    _implied = sorted(x.portfolio_value - sum(p for c, p in closed if c < x.updated_at) for x in _pre)
    logger.warning(f"[NAV_REBUILD] start {start:.2f}, implied by pre-top-up snapshots: {[round(v, 2) for v in _implied]}")
    if not _implied or abs(_implied[len(_implied) // 2] - start) > NAV_REBUILD_START_TOL:
        logger.warning("[NAV_REBUILD] skipped: pre-top-up snapshots do not confirm the start capital")
        return False
    for s in snaps:
        sh = shares_at(s.updated_at, start, steps)
        logger.warning(f"[NAV_REBUILD] {s.date}: value {s.portfolio_value} · shares {s.total_shares} → {sh:.6f} · NAV {s.nav_per_share} → {s.portfolio_value / sh:.6f}")
        s.total_shares, s.nav_per_share = round(sh, 6), round(s.portfolio_value / sh, 6)
        flag_modified(s, "updated_at")   # keep the write time: the column's onupdate would stamp now and break the epoch rule
    old_sh, old_dep = inv.shares, inv.total_deposited
    _log_investor_ledger(db, inv.id, "ADJUST", abs(start - old_dep), 1.0, start - old_sh, note=f"{REBUILD_MARK}: opening capital ${start:,.2f} at NAV 1.00 (was ${old_dep:,.2f})")
    _prev = start
    for (t, amt), (_, after, nav, eq) in zip(sorted(flows, key=lambda x: x[0]), steps):
        _log_investor_ledger(db, inv.id, "ADJUST", abs(amt), nav, after - _prev, note=f"{REBUILD_MARK}: paper top-up {t:%m-%d %H:%M} UTC, equity before ${eq:,.2f}")
        _prev = after
    inv.shares = final_shares
    inv.total_deposited = start + sum(a for _, a in flows)
    st = (await db.execute(select(BotState).limit(1))).scalar_one_or_none()
    if st is not None:   # all capital now belongs to the investor: no founding room left, whatever the opening row was
        st.founding_allocated_usd = max(float(st.founding_allocated_usd or 0.0), start)
    logger.warning(f"[NAV_REBUILD] {inv.name}: shares {old_sh:.4f} → {final_shares:.4f}, deposited {old_dep:.2f} → {inv.total_deposited:.2f}, {len(snaps)} snapshots restated")
    return True


async def _paper_topup_mint(db: AsyncSession, flow: float, nav: float, note: str) -> bool:
    """(422) a paper top-up never moves NAV: every investor gets shares pro rata at the NAV before it. The caller commits."""
    from services.nav_flows import prorata_mint
    invs = [i for i in (await db.execute(select(Investor))).scalars().all() if i.shares > _NAV_SHARES_EPS]
    plan = prorata_mint({i.id: i.shares for i in invs}, flow, nav)
    for i in invs:
        ds, du = plan[i.id]
        i.shares = max(0.0, i.shares + ds)
        i.total_deposited = max(0.0, i.total_deposited + du)
        _log_investor_ledger(db, i.id, "ADJUST", abs(du), nav, ds, note=note)
    return bool(invs)


_NAV_UNBOOKED = {"usd": None}   # (422) live: outside money the buttons did not book (flag only: banner + log, never touches shares or snapshots)


async def _nav_unbooked_check(db: AsyncSession, reference_equity: float):
    """(422) live only: Binance transfers since the fund's NAV start vs the ledger's cash rows. Fail-open: a read error never blocks. → the unbooked $ or None."""
    from services.nav_flows import unbooked_flow
    if trading_engine.is_paper_mode:
        _NAV_UNBOOKED.update(usd=None)
        return None
    _, ep_at = await _get_nav_epoch(db)
    if ep_at is None:
        logger.info("[NAV_FLOW] no NAV epoch set: unbooked check skipped")
        return None
    try:
        rows = await _external_flow_rows(db, int(ep_at.replace(tzinfo=timezone.utc).timestamp() * 1000))
        led = (await db.execute(select(InvestorLedger.type, InvestorLedger.amount).where(InvestorLedger.created_at >= ep_at))).all()
    except Exception as _e:
        logger.warning(f"[NAV_FLOW] unbooked check skipped: {str(_e)[:100]}")
        return None
    booked = sum(float(a or 0) for t, a in led if t == "DEPOSIT") - sum(float(a or 0) for t, a in led if t in ("WITHDRAW", "CASHOUT", "EXPENSE"))   # (486) a booked expense left the exchange
    gap = unbooked_flow(sum(a for _, a in rows), booked, reference_equity)
    if gap is not None:   # (550) a fund opened on money already on the account before the add-time check existed: relabel its first row once
        from services.nav_flows import legacy_opening_row
        try:
            _first = (await db.execute(select(InvestorLedger).where(InvestorLedger.created_at >= ep_at)
                                       .order_by(InvestorLedger.created_at, InvestorLedger.id).limit(1))).scalar_one_or_none()
            if _first is not None and legacy_opening_row((_first.type, _first.amount, _first.created_at), gap):
                _first.type = "OPENING"
                _first.note = ((_first.note + " · ") if _first.note else "") + "Opening capital — already on the account at the NAV start (DL 550 relabel)"   # the caller's snapshot commit persists it
                logger.warning(f"[NAV_FLOW] ledger row {_first.id}: DEPOSIT ${_first.amount:,.2f} relabelled OPENING (money already on the account at the NAV start)")
                gap = unbooked_flow(sum(a for _, a in rows), booked - float(_first.amount or 0), reference_equity)
        except Exception as _e:
            logger.warning(f"[NAV_FLOW] opening relabel skipped: {str(_e)[:100]}")
    if gap is not None and _NAV_UNBOOKED["usd"] != gap:
        logger.warning(f"[NAV_FLOW_UNBOOKED] outside money ${gap:+,.2f} does not match the ledger: if it is a real deposit or withdrawal, book it, or NAV reads it as profit / loss")
    _NAV_UNBOOKED.update(usd=gap)
    return gap


async def _nav_epoch_startup_backfill(db: AsyncSession) -> bool:
    """One-time rule for funds that emptied BEFORE this code existed (the Oct-21 live delete): no shares, no epoch,
    but old snapshots still on the chart -> start the history now. Re-runs are no-ops once an epoch exists. The
    caller commits."""
    st = (await db.execute(select(BotState).limit(1))).scalar_one_or_none()
    if st is None or getattr(st, "nav_epoch_start", None):
        return False
    if await _get_total_shares(db) > _NAV_SHARES_EPS:
        return False
    if not (await db.execute(select(func.count(NavSnapshot.id)))).scalar():
        return False                              # no history to scope — nothing to hide
    await _set_nav_epoch(db, reason="startup: no shares outstanding and no epoch set (fund emptied before DL 337)")
    return True


def nav_start_warning(equity: float, deposit: float):
    """📈 (DECISION_LOG 337, review I4) Non-blocking: the FIRST deposit into a share-less fund is minted at NAV 1.00
    (shares = deposit), but NAV is equity / shares — money already on the account that is not this deposit makes NAV
    jump on the next read. The server cannot tell whether the deposit has already landed, so:
      · |E − D| ≤ tol (tol = max($1, 0.5 % of D)) -> the deposit IS the account (it landed) -> NAV ≈ 1.00, no warning;
      · E ≤ tol -> empty account, the money is still to arrive -> NAV 1.00, no warning;
      · otherwise warn, with the starting NAV for the reading(s) still possible.
    Minting math is never changed by this. Returns the warning text or None."""
    e, d = float(equity or 0.0), float(deposit or 0.0)
    if d <= 0:
        return None
    tol = max(1.0, 0.005 * d)
    if e <= tol or abs(e - d) <= tol:
        return None
    msg = (f"Account equity is ${e:,.2f}; with a ${d:,.2f} deposit NAV would start at (E+D)/D ≈ {(e + d) / d:.4f} "
           f"if the deposit has not reached the account yet")
    if e > d:   # E/D > 1 is only possible if the account holds more than this deposit — the 'already landed' reading too
        msg += f" (or E/D ≈ {e / d:.4f} if it already has)"
    return (msg + f". To start at $1.00, enter ${e + d:,.2f} as this investor's deposit"
            + (f" (${e:,.2f} if the deposit is already on the account)" if e > d else "")
            + " — or record the existing equity first.")


async def _nav_start_warning_for(db: AsyncSession, deposit: float):
    """The warning only applies to a share-less fund (the first mint). Preview-only — it reads live equity."""
    if (await _get_total_shares(db)) > _NAV_SHARES_EPS:
        return None
    return nav_start_warning(await _get_portfolio_value(db), deposit)


async def _deposit_ledger_type(db: AsyncSession, deposit: float) -> str:
    """(DECISION_LOG 550) live, share-less fund, equity already ≈ the deposit → "OPENING" (capital already on the account: the outside-money
    check must not wait for a transfer that landed before the NAV start); anything else → "DEPOSIT". Read BEFORE the first write. Fail-open to DEPOSIT."""
    from services.nav_flows import opening_on_account, unbooked_flow, gap_is_this_deposit
    if trading_engine.is_paper_mode or deposit <= 0 or (await _get_total_shares(db)) > _NAV_SHARES_EPS:
        return "DEPOSIT"
    try:
        _eq = await _get_portfolio_value(db)
        if not opening_on_account(_eq, deposit):
            return "DEPOSIT"
        _, ep_at = await _get_nav_epoch(db)
        if ep_at is None:
            return "DEPOSIT"
        # (550 deep review) money on the account is not enough: a wire that landed AFTER the NAV start is a real DEPOSIT —
        # OPENING only when booking it as DEPOSIT would leave exactly this deposit with no transfer since the epoch
        ext = sum(a for _, a in await _external_flow_rows(db, int(ep_at.replace(tzinfo=timezone.utc).timestamp() * 1000)))
        led = (await db.execute(select(InvestorLedger.type, InvestorLedger.amount).where(InvestorLedger.created_at >= ep_at))).all()
        booked = sum(float(a or 0) for t, a in led if t == "DEPOSIT") - sum(float(a or 0) for t, a in led if t in ("WITHDRAW", "CASHOUT", "EXPENSE"))
        return "OPENING" if gap_is_this_deposit(unbooked_flow(ext, booked + deposit, _eq), deposit) else "DEPOSIT"
    except Exception as _e:
        logger.warning(f"[NAV_FLOW] opening check skipped (read failed): {str(_e)[:100]}")
        return "DEPOSIT"


async def _get_nav_per_share(db: AsyncSession) -> float:
    total_shares = await _get_total_shares(db)
    if total_shares <= _NAV_SHARES_EPS:          # 📈 (337 I3) dust = no shares: never price NAV off a 1e-13 denominator
        return 1.0
    portfolio = await _get_portfolio_value(db)
    return portfolio / total_shares




def investor_edit_adjustment(current_deposited, target_deposited, nav, shares):
    """💰 Pure core for a deposit-total EDIT. An edit is a CORRECTION, never a cash flow.

    Sep-21 bug (operator-found): the edit path booked `total_withdrawn += -delta` when the total
    was reduced, inventing a withdrawal of money that never left the account. One edit of
    $3,338.80 → $3,000 left total_withdrawn = $338.80, and since the UI computes
    `pnl = value - deposited + withdrawn` the investor read +$677.60 (+22.59%) against a true
    +$338.80 (+11.29%) — the NAV/share of 1.1129 was right, the row double-counted.

    Returns None when the edit is a no-op (below the half-cent threshold), else
    {'delta', 'shares_delta'}. `total_withdrawn` is NEVER part of the result: real cash movement
    goes through the deposit/withdraw endpoints, which is what those buttons are for.

    ⚠ KNOWN LIMITATION (deep review, not fixed here): the correction is priced at TODAY's NAV, so
    an edit made after the fund has moved is NOT NAV-neutral. Correcting 3338.80 → 3000 at NAV
    1.1129 removes only 304.25 shares, leaving the investor ~34.55 shares of return on money they
    never contributed — a windfall paid for by everyone else. Correct behaviour would unwind at
    the NAV of the deposit being corrected. The operator's case is clean only because the edit
    happened at NAV 1.0. Edits at NAV != 1 should be treated as suspect until this is addressed.
    """
    delta = float(target_deposited) - float(current_deposited)
    if abs(delta) <= 0.005:
        return None
    nav = float(nav)
    if nav <= 0:
        raise ValueError("NAV must be positive to price an edit adjustment")
    sh = abs(delta) / nav
    if delta < 0 and sh > float(shares) + 1e-9:
        raise ValueError(f"Reducing deposited by ${-delta:.2f} needs {sh:.4f} shares; "
                         f"investor holds {float(shares):.4f}")
    return {"delta": delta, "shares_delta": (sh if delta > 0 else -sh)}


_JOIN_GRACE = timedelta(seconds=2)     # the ledger-scope grace used by the ledger view and the statement


def investor_joined_change(old_created_at, new_day, ledger_times, today_utc3):
    """🗓 Pure core for editing an investor's JOINED date (operator 11-05).

    `Investor.created_at` is not only a label: the ledger view and the monthly statement keep ONLY the ledger rows at or after it
    (minus a 2 s grace) — rows from before belong to a previous holder of a recycled id (Jul 3). So a new date must leave that set
    EXACTLY as it is: a date after the first deposit would hide real deposits; a date before an old holder's rows would pull them in.

    new_day = the chosen calendar day (UTC-3, like every investor date) → stored as 00:00 UTC-3 of that day (= 03:00 UTC, naive UTC
    like the column). ledger_times = created_at of EVERY ledger row of this investor id (all holders). Returns the new naive-UTC
    datetime, or None when the day is unchanged; raises ValueError with an operator-readable reason. PURE."""
    if new_day > today_utc3:
        raise ValueError("The joined date cannot be in the future")
    if old_created_at is not None and (old_created_at - timedelta(hours=3)).date() == new_day:
        return None
    new_at = datetime(new_day.year, new_day.month, new_day.day, 3, 0, 0)

    def scope(at):
        return {i for i, t in enumerate(ledger_times) if t is not None and (at is None or t >= at - _JOIN_GRACE)}

    before, after = scope(old_created_at), scope(new_at)
    hidden = before - after
    if hidden:
        first = min(ledger_times[i] for i in hidden) - timedelta(hours=3)
        raise ValueError(f"The joined date cannot be after the investor's first ledger entry ({first:%b %d, %Y}) — "
                         f"{len(hidden)} entr{'y' if len(hidden) == 1 else 'ies'} would disappear from their history and statements")
    added = after - before
    if added:
        raise ValueError(f"{len(added)} older ledger entr{'y' if len(added) == 1 else 'ies'} of a previous investor with the same id "
                         f"would join this investor's history — choose a later date")
    return new_at


def investor_transfer_split(amount, nav, from_shares, from_deposited):
    """💰 Pure core for a TRANSFER of value between investors. No money enters or leaves the fund.

    Sep-21 (operator): "in reality I will receive $1,000, then I decide if I add $1,000, or if I
    transfer part of my $5,000." Both branches must leave the RECIPIENT identical — otherwise the
    choice between them is arbitrary. So the recipient's basis is the dollars they paid and their
    P&L starts at 0; the sender's basis drops by the same amount and keeps the gain they earned.

    Why not the edit path: reducing one investor and adding another are two operations at two
    different NAVs, so the shares never reconcile and value silently moves (the windfall documented
    on investor_edit_adjustment). A transfer moves shares directly — nothing is minted or burned,
    portfolio value and NAV are untouched, and SUM(total_deposited) is conserved exactly, so
    per-investor P&L still sums to fund P&L.

    Returns {'shares', 'basis'} — both to subtract from the sender and add to the recipient.
    """
    amount = float(amount)
    nav = float(nav)
    # 🛑 NaN/inf FIRST. `json.loads` accepts a bare NaN literal and Pydantic passes it straight
    # through; every comparison below is then False, so `nan <= 0` and `nan > from_shares` both
    # sail past. One request would zero the sender's shares AND basis (max(0.0, nan) == 0.0) while
    # setting the recipient's to NaN — poisoning _get_total_shares -> NAV for EVERY investor and
    # every snapshot, unrecoverable without DB surgery. Deep review, Sep-21.
    if not math.isfinite(amount):
        raise ValueError("Transfer amount must be a finite number")
    if not math.isfinite(nav):
        raise ValueError("NAV is not a finite number — refusing to price a transfer")
    if amount <= 0:
        raise ValueError("Transfer amount must be positive")
    if nav <= 0:
        raise ValueError("NAV must be positive to price a transfer")
    shares = amount / nav
    if shares > float(from_shares) + 1e-9:
        raise ValueError(f"Transfer of ${amount:,.2f} needs {shares:.4f} shares; "
                         f"sender holds {float(from_shares):.4f} (${float(from_shares) * nav:,.2f})")
    # Basis moves with the value, CLAMPED at what the sender actually has. Clamping is symmetric —
    # the recipient receives exactly what the sender gives — so SUM(total_deposited) is conserved
    # either way and per-investor P&L still sums to fund P&L.
    #
    # My first version REFUSED when amount > basis, which made it impossible to hand over a
    # profitable stake in full: at NAV 1.1129 a $3,000 basis is worth $3,338.80, so "transfer
    # everything" always exceeded the basis. Caught by test_full_transfer_empties_the_sender.
    # When the clamp binds, the sender has realised a gain outside the fund: they leave with basis
    # 0, and the recipient's basis is the capital the fund actually has on record (less than the
    # cash that changed hands), so the recipient starts slightly positive. That is the truthful
    # reading — the fund only ever saw the original contribution.
    basis = min(amount, float(from_deposited))
    if basis < amount and shares < float(from_shares) - 1e-9:
        # PARTIAL transfer exceeding the sender's recorded basis. Clamping here would silently
        # hand the recipient a positive opening P&L and credit the sender with a gain "out of
        # nowhere" — breaking this function's own contract (recipient starts at 0, sender keeps
        # the gain). The clamp is only honest on a FULL exit, where the sender leaves at basis 0
        # and the recipient inherits everything the fund ever recorded. Deep review, Sep-21.
        raise ValueError(
            f"Partial transfer of ${amount:,.2f} exceeds your recorded basis of "
            f"${float(from_deposited):,.2f} — transfer at most ${float(from_deposited):,.2f}, "
            f"or transfer your full stake")
    return {"shares": shares, "basis": basis}


def founding_allocation_shares(amount, already_allocated, initial_capital):
    """💰 Pure core for a FOUNDING allocation — dividing capital the fund ALREADY holds.

    Sep-21 (operator): three people each took $1,000 of an existing $3,000 fund. Routed through
    the normal deposit path they were priced at whatever NAV existed at that second — 1.0000 /
    3.3388 / 2.5693 — because the pot never grows when you divide it, so each new investor
    re-priced the fund downward for the next. Three equal contributors ended up owning
    59% / 18% / 23%.

    A founding share is issued at NAV 1.0 (`shares == amount`), so EVERY founder in the round is
    priced identically regardless of the order they are added in or what the bot earns in between.
    NAV then settles at portfolio / total_shares and the P&L is shared pro-rata, which is the
    intent: the gain was earned on their collective capital.

    ⚠ The guard is against the CAPITAL SEED, never the portfolio value — P&L must not create room
    to mint founding shares, or a profitable fund would let a latecomer buy in at par. And
    `already_allocated` must be the MONOTONIC founding counter, never SUM(total_deposited):
    deleting an investor or editing their deposit total shrinks that sum and reopens room
    against capital that has already left the fund (deep review exploit, Sep-21).
    """
    amount = float(amount)
    if amount <= 0:
        raise ValueError("Founding amount must be positive")
    room = float(initial_capital) - float(already_allocated)
    if amount > room + 0.005:
        raise ValueError(
            f"Founding allocation of ${amount:,.2f} exceeds the unallocated capital "
            f"(${room:,.2f} of ${float(initial_capital):,.2f} left). New money must be deposited "
            f"at the live NAV instead."
        )
    return amount                                   # NAV 1.0 by definition


def _log_investor_ledger(db: AsyncSession, investor_id: int, type_: str, amount: float,
                         nav: float = None, shares_delta: float = None, note: str = None, created_at: datetime = None):
    """Append a dated cash-flow row. Fail-open — a ledger error must NEVER break
    the underlying deposit/withdrawal (the shares/NAV math is the source of truth)."""
    try:
        db.add(InvestorLedger(
            investor_id=investor_id, type=type_, amount=round(abs(amount), 2),
            nav_at_time=round(nav, 6) if nav is not None else None,
            shares_delta=round(shares_delta, 6) if shares_delta is not None else None,
            note=note,
            **({"created_at": created_at} if created_at is not None else {}),   # 🗓 (490) a dated share transfer
        ))
    except Exception as e:
        logger.warning(f"[INVESTOR_LEDGER] failed to log {type_} for investor {investor_id}: {e}")


@app.get("/api/investors")
async def list_investors(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Investor).order_by(Investor.id))
    investors = result.scalars().all()

    total_shares = await _get_total_shares(db)
    # One components read serves portfolio value AND the reserve split — the previous
    # two-pass version could straddle a monitor-loop commit (review minor).
    comps = await _portfolio_components(db, fresh=False)   # ⚡ Oct-5: the 10-s investors list is a dashboard read
    portfolio_value = comps["total_equity"]
    nav = portfolio_value / total_shares if total_shares > _NAV_SHARES_EPS else 1.0   # (337 I3) same zero as _get_nav_per_share

    # 🧾 (486) each investor's fund-expense slices (their current life, the ledger view's 2 s grace) + the fund's total in this mode
    _exp_rows = (await db.execute(select(InvestorLedger.investor_id, InvestorLedger.amount, InvestorLedger.created_at)
                                  .where(InvestorLedger.type == "EXPENSE"))).all()
    _created = {inv.id: inv.created_at for inv in investors}
    _inv_exp = {}
    for _iid, _a, _t in _exp_rows:
        _c = _created.get(_iid)
        if _c is None or _t is None or _t >= _c - timedelta(seconds=2):
            _inv_exp[_iid] = _inv_exp.get(_iid, 0.0) + float(_a or 0.0)
    _fund_exp = float((await db.execute(select(func.coalesce(func.sum(FundExpense.amount), 0)).where(
        FundExpense.is_paper == bool(trading_engine.is_paper_mode)))).scalar() or 0.0)
    rows = []
    for inv in investors:
        pct = (inv.shares / total_shares * 100) if total_shares > 0 else 0.0
        value = inv.shares * nav
        rows.append({
            "id": inv.id,
            "name": inv.name,
            "shares": round(inv.shares, 6),
            "ownership_pct": round(pct, 2),
            "value_usd": round(value, 2),
            "total_deposited": round(inv.total_deposited, 2),
            "total_withdrawn": round(inv.total_withdrawn, 2),
            "total_expenses": round(_inv_exp.get(inv.id, 0.0), 2),               # 🧾 (486) their fund-expense slices (P&L is already net of them)
            "created_at": inv.created_at.isoformat() if inv.created_at else None,
            "eth_wallet": inv.eth_wallet,
        })

    # NAV history (last 120 days shown) + high-water mark, live point included via the hourly upsert.
    # 📈 (DECISION_LOG 337) both read ONLY the current fund epoch's rows — earlier rows stay in the table untouched.
    _ep_day, _ep_at = await _get_nav_epoch(db)
    _ep_clause = _nav_epoch_clause(_ep_day, _ep_at)
    _hq = select(NavSnapshot)
    if _ep_clause is not None:
        _hq = _hq.where(_ep_clause)
    hist_result = await db.execute(_hq.order_by(NavSnapshot.date.desc()).limit(120))
    snaps = list(reversed(hist_result.scalars().all()))
    nav_history = [{"date": s.date, "nav": round(s.nav_per_share, 6),
                    "portfolio_value": round(s.portfolio_value, 2)} for s in snaps]
    # HWM over the WHOLE epoch, not the 120-day display window — a windowed max would
    # silently decay once an early peak scrolls out (review I4; fee math depends on this)
    _mq = select(func.max(NavSnapshot.nav_per_share))
    if _ep_clause is not None:
        _mq = _mq.where(_ep_clause)
    hwm_result = await db.execute(_mq)
    high_water = max(hwm_result.scalar() or 0.0, nav)

    # Tradeable / Reserve split — same engine-mirroring helper as the balance card
    _reserve, _tradeable, _rmode = _reserve_split(comps["free"], comps["margin"])

    return {
        "investors": rows,
        "total_shares": round(total_shares, 6),
        "nav_per_share": round(nav, 6),
        "portfolio_value": round(portfolio_value, 2),
        "nav_history": nav_history,
        "nav_high_water": round(high_water, 6),
        "nav_unbooked_usd": _NAV_UNBOOKED.get("usd"),                          # (422) live outside money that does not match the ledger
        "nav_epoch_start": _ep_day,                                            # 📈 (337) None = no epoch (whole history)
        "nav_epoch_start_nav": (await db.execute(select(BotState.nav_epoch_start_nav).limit(1))).scalar(),   # ⚪ (813) card colour; None = not recorded yet
        "nav_epoch_started_at": (_ep_at.isoformat() + "Z") if _ep_at else None,
        "reserve": _reserve,
        "tradeable": _tradeable,
        "reserve_mode": _rmode,
        "fund_expenses_usd": round(_fund_exp, 2),                               # 🧾 (486) every fund expense booked in this mode
    }


@app.get("/api/investors/{investor_id}/ledger")
async def investor_ledger(investor_id: int, db: AsyncSession = Depends(get_db)):
    """Dated cash-flow history for one investor (most recent first).

    Jul 3, 2026: rows are scoped to the investor's CURRENT life — anything logged before
    this investor row was created belongs to a previous holder of a recycled id (pre-
    AUTOINCREMENT era). Those rows stay in the DB as audit trail but are not displayed
    (2s grace: the creation DEPOSIT/OPENING row can share the investor's timestamp)."""
    inv = await db.get(Investor, investor_id)
    q = select(InvestorLedger).where(InvestorLedger.investor_id == investor_id)
    if inv is not None and inv.created_at is not None:
        q = q.where(InvestorLedger.created_at >= inv.created_at - timedelta(seconds=2))
    result = await db.execute(q.order_by(InvestorLedger.created_at.desc(), InvestorLedger.id.desc()))
    entries = result.scalars().all()
    rows = [{
        "id": e.id,
        "type": e.type,
        "amount": round(e.amount, 2),
        "nav_at_time": round(e.nav_at_time, 6) if e.nav_at_time is not None else None,
        "shares_delta": round(e.shares_delta, 6) if e.shares_delta is not None else None,
        "note": e.note,
        "created_at": e.created_at.isoformat() if e.created_at else None,
    } for e in entries]
    return {"investor_id": investor_id, "entries": rows}


# ── 🧾 (DECISION_LOG 476) investor monthly statement — one-page PDF, built on click, nothing stored ───────────────────────────────
async def _statement_inputs(db: AsyncSession, inv):
    """(ledger rows of the investor's current life, {UTC-3 day: NAV close} of the current NAV history)."""
    from services import investor_statement as IS
    q = select(InvestorLedger).where(InvestorLedger.investor_id == inv.id)
    if inv.created_at is not None:
        q = q.where(InvestorLedger.created_at >= inv.created_at - timedelta(seconds=2))   # same scope as the ledger view
    ledger = [dict(type=e.type, amount=e.amount, shares_delta=e.shares_delta, nav_at_time=e.nav_at_time, created_at=e.created_at, note=e.note)
              for e in (await db.execute(q.order_by(InvestorLedger.created_at, InvestorLedger.id))).scalars().all()
              if e.created_at is not None]
    _ep_day, _ep_at = await _get_nav_epoch(db)
    _ep_clause = _nav_epoch_clause(_ep_day, _ep_at)
    sq = select(NavSnapshot.date, NavSnapshot.nav_per_share)
    if _ep_clause is not None:
        sq = sq.where(_ep_clause)
    snaps = {}
    for d, nav in (await db.execute(sq)).all():
        try:
            if nav and nav > 0:
                snaps[datetime.strptime(d, "%Y-%m-%d").date()] = float(nav)
        except (TypeError, ValueError):
            continue
    return ledger, snaps


@app.get("/api/investors/{investor_id}/statements")
async def investor_statement_months(investor_id: int, db: AsyncSession = Depends(get_db)):
    """the months a statement can be opened for (oldest first) — the current month is flagged preliminary."""
    from services import investor_statement as IS
    inv = await db.get(Investor, investor_id)
    if inv is None:
        raise HTTPException(status_code=404, detail="Investor not found")
    ledger, _ = await _statement_inputs(db, inv)
    now = datetime.utcnow()
    months = IS.statement_months(ledger, now)
    cur = IS.month_key(IS.day_utc3(now))
    j = IS.join_day(ledger)
    out = []
    for m in months:
        lab = IS.month_label(m)
        if j is not None and IS.month_key(j) == m and j.day != 1:
            lab += f" (from {IS.fmt_day_short(j)})"
        if m == cur:
            lab += " (to date, preliminary)"
        out.append({"month": m, "label": lab, "preliminary": m == cur})
    finals = [o["month"] for o in out if not o["preliminary"]]
    return {"investor_id": investor_id, "name": inv.name, "months": out,
            "default": finals[-1] if finals else (out[-1]["month"] if out else None)}


@app.get("/api/investors/{investor_id}/statement/{month}.pdf")
async def investor_statement_pdf(investor_id: int, month: str, db: AsyncSession = Depends(get_db)):
    from services import investor_statement as IS
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month or ""):
        raise HTTPException(status_code=400, detail="month must be YYYY-MM")
    inv = await db.get(Investor, investor_id)
    if inv is None:
        raise HTTPException(status_code=404, detail="Investor not found")
    ledger, snaps = await _statement_inputs(db, inv)
    m_first, m_last = IS.month_days(month)
    lo, hi = IS.utc_bounds(m_first, m_last)
    orows = (await db.execute(select(Order.closed_at, Order.pnl, Order.pnl_percentage, Order.is_paper).where(and_(
        Order.status == "CLOSED", Order.closed_at >= lo, Order.closed_at < hi)))).all()
    orders = [dict(closed_at=c, pnl=p, pnl_percentage=pp, is_paper=ip) for c, p, pp, ip in orows]
    try:
        st = IS.compute_statement(inv.name, ledger, snaps, orders, month, datetime.utcnow(),
                                  paper_now=bool(getattr(trading_engine, "is_paper_mode", True)))
        pdf = await asyncio.to_thread(IS.render_pdf, st)        # ~100 ms of layout: off the event loop the engine shares
    except IS.StatementError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:                                   # the renderer refuses to spill onto a 2nd page — say so, never a bare 500
        logger.error(f"[STATEMENT] {inv.name} {month}: {e}")
        raise HTTPException(status_code=500, detail=f"statement layout: {e}")
    logger.info(f"[STATEMENT] {inv.name} {month}: {len(pdf):,} bytes · {st.trades} trades · "
                f"{'simulated' if st.simulated else 'live'}{' · preliminary' if st.preliminary else ''}")
    return Response(content=pdf, media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="{IS.file_name(inv.name, month)}"',
        "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"})


@app.post("/api/investors")
@_investor_serialized
async def add_investor(body: InvestorCreate, db: AsyncSession = Depends(get_db)):
    name = body.name.strip()
    if not name:
        raise HTTPException(400, "Name is required")
    _today3 = (datetime.now(timezone.utc) - timedelta(hours=3)).date()
    try:
        add_joined_at(body.joined, _today3, [])          # 🗓 (488) format / future checked before anything is priced or written
    except ValueError as _je:
        raise HTTPException(400, str(_je))
    _cs = (getattr(body, "capital_source", None) or "").strip().lower() or None
    if _cs not in (None, "new", "share", "all"):
        raise HTTPException(400, "capital_source must be new, share or all")
    if body.from_investor_id is not None and getattr(body, "from_all_prorata", False):
        raise HTTPException(400, "Choose ONE investor or ALL investors pro rata, not both")
    if _cs == "share" and body.from_investor_id is None:
        raise HTTPException(400, "Pick whose capital this share comes from")
    if _cs == "all" and not getattr(body, "from_all_prorata", False):
        body.from_all_prorata = True
    if _cs in ("share", "all") or body.from_investor_id is not None or getattr(body, "from_all_prorata", False):   # 🗓 (490) no new money
        return await _add_investor_from_capital(body, name, _today3, db)

    existing = await db.execute(select(Investor).where(Investor.name == name))
    if existing.scalar():
        raise HTTPException(409, f"Investor '{name}' already exists")

    # Sep-7 full-review (DB red #1): price the NAV BEFORE the first write — the old order
    # flushed the INSERT (SQLite write lock taken) then awaited live Binance for NAV, holding
    # the write transaction across network I/O (the Aug-25 close-starvation class).
    _dep_shares = None
    _dep = float(body.deposit_amount or 0)
    _founding = bool(getattr(body, "founding", False))
    if _founding and _dep <= 0:
        raise HTTPException(400, "Founding allocation requires an amount")
    _founding_shares = None
    nav = None
    if _founding:
        # Dividing capital the fund ALREADY holds — priced at NAV 1.0 so every founder in the
        # round gets the same price regardless of order or interim P&L. Paper-mode only: in live
        # mode capital arrives by wire and must be deposited at the live NAV.
        if not trading_engine.is_paper_mode:
            raise HTTPException(400, "Founding allocation is paper-mode only — in live mode, "
                                     "deposit real capital at the live NAV")
        try:
            _founding_shares = founding_allocation_shares(
                _dep, await _founding_allocated(db), await _paper_capital_seed(db))
        except ValueError as _fe:
            raise HTTPException(400, str(_fe))
        nav = 1.0
    elif _dep > 0:
        nav = await _get_nav_per_share(db)
        if nav <= 0:
            raise HTTPException(503, "NAV unavailable — retry shortly (nothing was created)")
    _dep_type = "FOUNDING" if _founding else ((await _deposit_ledger_type(db, _dep)) if (_dep > 0 and not getattr(body, "preview", False)) else "DEPOSIT")
    _bd = None
    if getattr(body, "preview", False) and _dep > 0 and not _founding and body.joined and str(body.joined).strip():
        # 🗓 (488) information only: the NAV at the START of the joined day = the close of the day before (UTC-3 rows, current epoch)
        try:
            _jd = datetime.strptime(str(body.joined).strip(), "%Y-%m-%d").date()
            if _jd < _today3:
                _ep_day, _ep_at = await _get_nav_epoch(db)
                _q = select(NavSnapshot).where(NavSnapshot.date < _jd.isoformat())
                _ec = _nav_epoch_clause(_ep_day, _ep_at)
                if _ec is not None:
                    _q = _q.where(_ec)
                _snap = (await db.execute(_q.order_by(NavSnapshot.date.desc()).limit(1))).scalar_one_or_none()
                _hold = [(i.name, float(i.shares)) for i in (await db.execute(
                    select(Investor).where(Investor.shares > 0).order_by(Investor.id))).scalars().all()]
                if not _hold:
                    _bd = {"unavailable": "no existing investors — backdating moves nothing between investors"}
                elif _snap is not None and _snap.nav_per_share and _snap.nav_per_share > 0:
                    _bd = backdate_preview(_dep, nav, float(_snap.nav_per_share), _hold)
                    _bd["nav_day"] = _snap.date
                else:
                    _bd = {"unavailable": "no NAV history before that day in the current NAV history"}
        except Exception as _bde:
            _bd = {"unavailable": f"preview failed ({str(_bde)[:60]})"}
    if getattr(body, "preview", False):          # 📈 (337 I4) dry run — nothing created
        return {"ok": True, "preview": True, "nav": round(nav, 6) if nav else None, "backdate": _bd,
                "new_shares": round((_founding_shares if _founding_shares is not None else _dep / nav), 6) if _dep > 0 else None,
                "nav_start_warning": (await _nav_start_warning_for(db, _dep)) if (_dep > 0 and not _founding) else None}
    inv = Investor(name=name, shares=0.0, total_deposited=0.0, total_withdrawn=0.0,
                   eth_wallet=_clean_eth_wallet(body.eth_wallet))
    db.add(inv)
    await db.flush()
    if body.joined and str(body.joined).strip():   # 🗓 (488) a chosen JOINED date — only after the id exists (recycled-id scope check)
        _prior = [t for (t,) in (await db.execute(select(InvestorLedger.created_at).where(InvestorLedger.investor_id == inv.id))).all()]
        try:
            _jat = add_joined_at(body.joined, _today3, _prior)
        except ValueError as _je:
            raise HTTPException(400, str(_je))
        if _jat is not None:
            inv.created_at = _jat
            await db.flush()
    if _dep > 0:  # Aug-24: optional initial deposit — identical NAV/share math + ledger as /api/investors/deposit
        _dep_shares = _founding_shares if _founding_shares is not None else (_dep / nav)
        inv.shares += _dep_shares
        inv.total_deposited += _dep
        if _founding:
            # MONOTONIC bump — the only writer. Must happen in the same transaction as the mint.
            _st = (await db.execute(select(BotState).limit(1))).scalar_one_or_none()
            if _st is None:
                raise HTTPException(503, "Bot state unavailable — refusing to mint founding shares")
            _st.founding_allocated_usd = float(_st.founding_allocated_usd or 0.0) + _dep
        await db.flush()
        _log_investor_ledger(db, inv.id, _dep_type, _dep, nav, _dep_shares,
                             note=("Founding allocation — share of pre-existing capital at NAV 1.0" if _founding
                                   else ("Opening capital — already on the account at the NAV start (DL 550)" if _dep_type == "OPENING" else None)))
    binance_service.invalidate_flow_caches()  # Sep-7 integration review: initial deposit path — same class
    return {"ok": True, "id": inv.id, "name": inv.name, "eth_wallet": inv.eth_wallet,
            "deposited": _dep if _dep > 0 else None, "new_shares": round(_dep_shares, 6) if _dep_shares else None,
            "joined": ((inv.created_at - timedelta(hours=3)).date().isoformat() if inv.created_at else None)}   # the day actually stored (UTC-3)


async def _add_investor_from_capital(body, name: str, today3, db: AsyncSession):
    """🗓 (DECISION_LOG 490, operator 11-06: "maybe i dont get new money in, but i give part of what i already had in") the new investor
    receives `deposit_amount` of EXISTING capital as of the joined day — from ONE investor (`from_investor_id`) or from ALL existing
    investors PRO RATA by the shares they held that day (`from_all_prorata`, operator: "All existing investors, pro rata by ownership").
    Shares at that day's OPENING NAV (the prior close in the current NAV epoch; today → the live NAV) move from each giver, each giver's
    deposit basis moves with its slice (the transfer core), and every ledger row (one TRANSFER_OUT per giver, one TRANSFER_IN) is DATED
    that day. Nothing enters or leaves the fund: portfolio value and NAV are untouched; only the givers move. preview → the numbers."""
    if getattr(body, "founding", False):
        raise HTTPException(400, "A share of existing capital cannot also be a founding allocation")
    amt = float(body.deposit_amount or 0)
    import math as _m
    if not _m.isfinite(amt) or amt <= 0:
        raise HTTPException(400, "Enter the value (USD) to take from existing capital")
    amt = round(amt, 2)                                  # (490 review) cents, as fund_expense — slices and rows add up exactly
    if (await db.execute(select(Investor).where(Investor.name == name))).scalar():
        raise HTTPException(409, f"Investor '{name}' already exists")
    prorata = bool(getattr(body, "from_all_prorata", False))
    if prorata:
        givers = (await db.execute(select(Investor).where(Investor.shares > 0).order_by(Investor.id))).scalars().all()
        if not givers:
            raise HTTPException(400, "No existing investors hold shares")
    else:
        src = await db.get(Investor, int(body.from_investor_id))
        if src is None or float(src.shares or 0) <= 0:
            raise HTTPException(404, "The giving investor was not found or holds no shares")
        givers = [src]
    jd = None
    if body.joined and str(body.joined).strip():
        jd = datetime.strptime(str(body.joined).strip(), "%Y-%m-%d").date()
    nav_now = await _get_nav_per_share(db)
    if nav_now <= 0:
        raise HTTPException(503, "NAV unavailable — retry shortly (nothing was created)")
    if jd is None or jd >= today3:
        jd, at, nav_then, nav_day = today3, None, nav_now, "now"
    else:
        at = datetime(jd.year, jd.month, jd.day, 3, 0, 0)
        _ep_day, _ep_at = await _get_nav_epoch(db)
        _q = select(NavSnapshot).where(NavSnapshot.date < jd.isoformat())
        _ec = _nav_epoch_clause(_ep_day, _ep_at)
        if _ec is not None:
            _q = _q.where(_ec)
        _snap = (await db.execute(_q.order_by(NavSnapshot.date.desc()).limit(1))).scalar_one_or_none()
        if _snap is None or not _snap.nav_per_share or _snap.nav_per_share <= 0:
            raise HTTPException(400, f"No NAV history before {jd:%b %d, %Y} in the current NAV history — pick a later day")
        nav_then, nav_day = float(_snap.nav_per_share), _snap.date

    from services import investor_statement as _IS

    async def _held_then(inv):
        """(490 review 🔴×2) the shares the giver can give AS OF that day = the LOWEST running share count from that moment to now on his
        NORMALISED ledger (the statement's own history — the DL 422 rebuild rows moved to their real times), rows at the moment included:
        a later withdrawal / earlier dated share never leaves his history negative. Refused when his ledger does not reconcile with his
        shares now (pre-ledger legacy) or when fund expenses were booked after that day (their slices are not re-split). Today → shares now."""
        if at is None:
            return float(inv.shares)
        if inv.created_at is not None and inv.created_at > at + _JOIN_GRACE:
            return 0.0                                   # joined after that day: held nothing then
        rs = (await db.execute(select(InvestorLedger).where(InvestorLedger.investor_id == inv.id))).scalars().all()
        c = inv.created_at
        led = _IS.normalize_ledger([dict(type=r.type, amount=r.amount, shares_delta=r.shares_delta, nav_at_time=r.nav_at_time,
                                         note=r.note, created_at=r.created_at) for r in rs
                                    if r.created_at is not None and (c is None or r.created_at >= c - _JOIN_GRACE)])
        led.sort(key=lambda r: r["created_at"])
        total = sum(float(r.get("shares_delta") or 0) for r in led)
        if abs(total - float(inv.shares)) > 1e-3:
            raise HTTPException(400, f"{inv.name}'s ledger ({total:,.4f} shares) does not match his shares now ({float(inv.shares):,.4f}) — "
                                     f"a dated share cannot be priced on it; use today's date")
        if any(str(r.get("type") or "").upper() == "EXPENSE" and r["created_at"] >= at for r in led):
            raise HTTPException(400, f"Fund expenses were booked after {jd:%b %d, %Y} — a dated share cannot re-split them; pick a day after the last expense")
        run = sum(float(r.get("shares_delta") or 0) for r in led if r["created_at"] < at)
        low = run
        for r in led:
            if r["created_at"] >= at:
                run += float(r.get("shares_delta") or 0)
                low = min(low, run)
        return max(0.0, low)

    held = [(g, await _held_then(g)) for g in givers]
    if prorata:
        held = [(g, h) for g, h in held if h > 1e-9]     # only investors who held shares that day give (pro rata by those shares)
        if not held:
            raise HTTPException(400, f"No investor held shares on {jd:%b %d, %Y}")
        slices = expense_split(amt, [(g, h) for g, h in held])          # cents, remainder on the last, never negative (DL 486)
    else:
        if held[0][1] <= 1e-9:
            raise HTTPException(400, f"{givers[0].name} held no shares on {jd:%b %d, %Y} — pick a day on or after they joined")
        slices = [(givers[0], amt)]
    plan, tot_sh, tot_basis = [], 0.0, 0.0
    for g, a in slices:
        if a <= 0:
            continue
        h = dict(held)[g]
        try:
            pv = dated_share_transfer(a, nav_then, nav_now, float(g.shares), h, float(g.total_deposited or 0))
        except ValueError as _ve:
            raise HTTPException(400, f"{g.name}: {_ve}")
        plan.append((g, a, pv))
        tot_sh += pv["shares"]
        tot_basis += pv["basis"]
    value_now = tot_sh * nav_now
    out = {"ok": True, "prorata": prorata, "nav_then": round(nav_then, 6), "nav_day": nav_day, "nav_now": round(nav_now, 6),
           "joined": jd.isoformat(),
           "new": {"name": name, "shares": round(tot_sh, 6), "basis": round(tot_basis, 2), "value_now": round(value_now, 2),
                   "pnl": round(value_now - tot_basis, 2)},
           "givers": [{"id": g.id, "name": g.name, "amount": round(a, 2), "value_before": pv["src_value_before"],
                       "value_after": pv["src_value_after"], "pnl_change": pv["src_pnl_change"]} for g, a, pv in plan]}
    out["giver"] = out["givers"][0]                     # the one-giver view (single source)
    if getattr(body, "preview", False):
        return dict(out, preview=True)
    inv = Investor(name=name, shares=0.0, total_deposited=0.0, total_withdrawn=0.0, eth_wallet=_clean_eth_wallet(body.eth_wallet))
    db.add(inv)
    await db.flush()
    if at is not None:
        _prior = [t for (t,) in (await db.execute(select(InvestorLedger.created_at).where(InvestorLedger.investor_id == inv.id))).all()]
        try:
            add_joined_at(jd.isoformat(), today3, _prior)                  # (490 review) the DL 488 recycled-id scope check
        except ValueError as _je:
            raise HTTPException(400, str(_je))
        inv.created_at = at
    who = "all current holders pro rata" if prorata else plan[0][0].name
    for g, a, pv in plan:
        g.shares = float(g.shares) - pv["shares"]
        if abs(g.shares) < 1e-9:
            g.shares = 0.0
        g.total_deposited = float(g.total_deposited or 0.0) - pv["basis"]
        _log_investor_ledger(db, g.id, "TRANSFER_OUT", a, nav_then, -pv["shares"], created_at=at,
                             note=f"Share of capital ${a:,.2f} — {g.name} → {name} from {jd:%b %d, %Y} at NAV {nav_then:.4f}"
                                  + (" (pro rata)" if prorata else "") + " (no money entered or left the fund)")
    inv.shares = tot_sh
    inv.total_deposited = tot_basis
    _log_investor_ledger(db, inv.id, "TRANSFER_IN", amt, nav_then, tot_sh, created_at=at,
                         note=f"Share of capital ${amt:,.2f} from {who} → {name} from {jd:%b %d, %Y} at NAV {nav_then:.4f} (no money entered or left the fund)")
    await db.flush()
    return dict(out, id=inv.id, name=inv.name)


@app.post("/api/investors/deposit")
@_investor_serialized
async def investor_deposit(body: InvestorDeposit, db: AsyncSession = Depends(get_db)):
    if body.amount <= 0:
        raise HTTPException(400, "Amount must be positive")

    inv = await db.get(Investor, body.investor_id)
    if not inv:
        raise HTTPException(404, "Investor not found")

    nav = await _get_nav_per_share(db)
    if nav <= 0:
        raise HTTPException(503, "NAV unavailable — refusing to price share issuance (retry shortly)")
    new_shares = body.amount / nav
    if getattr(body, "preview", False):          # 📈 (337 I4) dry run — nothing written
        _w = await _nav_start_warning_for(db, body.amount)
        if trading_engine.is_paper_mode:   # (422) a Settings top-up already mints: both would count the same money twice
            _w = ((_w + " ") if _w else "") + "Paper: this adds shares without adding paper money. To add capital use Paper Balance in Settings, which mints the shares itself; do not do both."
        return {"ok": True, "preview": True, "new_shares": round(new_shares, 6), "nav": round(nav, 6), "nav_start_warning": _w}
    _dep_type = await _deposit_ledger_type(db, body.amount)   # (550) read before the first write
    inv.shares += new_shares
    inv.total_deposited += body.amount
    await db.flush()
    _log_investor_ledger(db, inv.id, _dep_type, body.amount, nav, new_shares,
                         note=("Opening capital — already on the account at the NAV start (DL 550)" if _dep_type == "OPENING" else None))

    binance_service.invalidate_flow_caches()  # Sep-7 integration review: single-investor flows also move real money — same cache staleness as the fund-level endpoints

    return {"ok": True, "new_shares": round(new_shares, 6), "nav": round(nav, 6)}


@app.post("/api/investors/transfer")
@_investor_serialized
async def investor_transfer(body: InvestorTransfer, db: AsyncSession = Depends(get_db)):
    """Move VALUE between two investors. Nothing enters or leaves the fund."""
    if body.from_investor_id == body.to_investor_id:
        raise HTTPException(400, "Cannot transfer to the same investor")
    src = await db.get(Investor, body.from_investor_id)
    dst = await db.get(Investor, body.to_investor_id)
    if not src:
        raise HTTPException(404, "Sending investor not found")
    if not dst:
        raise HTTPException(404, "Receiving investor not found")

    # NAV priced BEFORE any mutation (Sep-7 DB red #1: never hold the write lock across the
    # live equity fetch). Nothing is written until every read and guard has passed.
    nav = await _get_nav_per_share(db)
    if nav <= 0:
        raise HTTPException(503, "NAV unavailable — retry the transfer shortly (nothing moved)")
    try:
        _mv = investor_transfer_split(body.amount, nav, src.shares, src.total_deposited or 0.0)
    except ValueError as _te:
        raise HTTPException(400, str(_te))

    src.shares -= _mv["shares"]
    if abs(src.shares) < 1e-9:
        src.shares = 0.0                  # exact zero, not -1e-9 — and without inflating the total
    dst.shares += _mv["shares"]
    # `basis = min(amount, from_deposited)` already bounds this at >= 0; no max() needed (a clamp
    # here would be a fake safety net that hides a core regression instead of surfacing it).
    src.total_deposited = float(src.total_deposited or 0.0) - _mv["basis"]
    dst.total_deposited = float(dst.total_deposited or 0.0) + _mv["basis"]
    _note = f"Transfer ${body.amount:,.2f} — {src.name} → {dst.name} (no money entered or left the fund)"
    # Ledgered BEFORE the flush so the rows commit or roll back WITH the balances. Deposit and
    # withdraw can survive a lost row because real cash movement corroborates them; a transfer has
    # no external witness, so a fail-open row here would leave value moved with no audit trail.
    _log_investor_ledger(db, src.id, "TRANSFER_OUT", body.amount, nav, -_mv["shares"], note=_note)
    _log_investor_ledger(db, dst.id, "TRANSFER_IN", body.amount, nav, _mv["shares"], note=_note)
    await db.flush()
    return {"ok": True, "nav": round(nav, 6), "shares_moved": round(_mv["shares"], 6),
            "from": {"id": src.id, "shares": round(src.shares, 6)},
            "to": {"id": dst.id, "shares": round(dst.shares, 6)}}


@app.post("/api/investors/withdraw")
@_investor_serialized
async def investor_withdraw(body: InvestorWithdraw, db: AsyncSession = Depends(get_db)):
    if body.amount <= 0:
        raise HTTPException(400, "Amount must be positive")

    inv = await db.get(Investor, body.investor_id)
    if not inv:
        raise HTTPException(404, "Investor not found")

    nav = await _get_nav_per_share(db)
    if nav <= 0:
        raise HTTPException(503, "NAV unavailable — refusing to price share redemption (retry shortly)")
    shares_needed = body.amount / nav

    if shares_needed > inv.shares + 1e-9:
        max_value = inv.shares * nav
        raise HTTPException(400, f"Insufficient shares. Max withdrawal: ${max_value:.2f}")

    _left = inv.shares - shares_needed
    if _left <= _NAV_SHARES_EPS:                 # 📈 (337 I3) a full withdrawal's float dust (e.g. 1e-13) is EXACTLY zero —
        shares_needed = inv.shares               # the ledger burns what the investor held, so Σ ledger shares_delta == 0
        _left = 0.0
    inv.shares = _left
    inv.total_withdrawn += body.amount
    await db.flush()
    _log_investor_ledger(db, inv.id, "WITHDRAW", body.amount, nav, -shares_needed)

    binance_service.invalidate_flow_caches()  # Sep-7 integration review: mirror of investor_deposit

    return {"ok": True, "shares_removed": round(shares_needed, 6), "nav": round(nav, 6)}


class FundWithdraw(BaseModel):
    amount: float
    note: Optional[str] = None
    nav_override: Optional[float] = None  # manual override (advanced; rarely needed now)
    preview: bool = False  # Sep-10: dry run — returns the exact split/NAV without mutating anything (modal preview)
    already_executed: bool = False  # Aug-27: withdrawal already happened on the exchange → server RECONSTRUCTS
    # the registration NAV as (current equity + amount) / total shares. Exact and timing-independent for a
    # pro-rata burn: equity already dropped by `amount` with no shares burned, so adding it back recovers the
    # continuous NAV; burning at that price leaves every ownership %% unchanged and post-registration NAV == it.


@app.post("/api/investors/withdraw-all")
@_investor_serialized
async def fund_withdraw(body: FundWithdraw, db: AsyncSession = Depends(get_db)):
    """Aug-27 (operator): fund-wide withdrawal applied PRO-RATA by ownership. Burns each
    investor's shares at NAV (current, or nav_override when registering an exchange
    withdrawal that already happened — e.g. the unledgered -$3,000 that crashed displayed
    NAV to $0.2456). Every slice is ledgered per investor."""
    if body.amount <= 0:
        raise HTTPException(400, "Amount must be positive")
    invs = (await db.execute(select(Investor).where(Investor.shares > 0).order_by(Investor.id))).scalars().all()  # Sep-7: deterministic remainder assignment
    if not invs:
        raise HTTPException(400, "No investors with shares")
    _reconstructed = False
    if body.nav_override is not None:
        if body.nav_override <= 0:
            raise HTTPException(400, "nav_override must be positive")
        nav = float(body.nav_override)
    elif body.already_executed:
        _shares_now = await _get_total_shares(db)
        if _shares_now <= 0:
            raise HTTPException(400, "No shares outstanding")
        _equity_now = await _get_portfolio_value(db)
        nav = (_equity_now + body.amount) / _shares_now
        if nav <= 0:
            raise HTTPException(503, "NAV unavailable — retry shortly")
        _reconstructed = True
    else:
        nav = await _get_nav_per_share(db)
        if nav <= 0:
            raise HTTPException(503, "NAV unavailable — retry shortly")
    total_shares = sum(i.shares for i in invs)
    total_value = total_shares * nav
    if body.amount > total_value + 0.01:
        raise HTTPException(400, f"Amount exceeds fund value at this NAV (${total_value:.2f})")
    # Sep-10 (modal preview): PURE compute pass first — the split depends only on each
    # investor's CURRENT shares, so it can be computed without mutating; preview returns it,
    # the real call then applies exactly the computed triples (preview == real by construction).
    plan = []
    allocated = 0.0
    for idx, inv in enumerate(invs):
        if idx == len(invs) - 1:
            amt = max(0.0, round(body.amount - allocated, 2))  # Sep-7 review: rounding drift must never go NEGATIVE (would mint shares)
        else:
            amt = round(body.amount * (inv.shares / total_shares), 2)
        sh = amt / nav
        if sh > inv.shares + 1e-6:
            sh = inv.shares
            amt = round(sh * nav, 2)  # Sep-7 review: clamped burn must ledger the clamped VALUE, not the full slice
        elif inv.shares - sh <= _NAV_SHARES_EPS:
            sh = inv.shares           # 📈 (337 I3) float dust left by a full slice is burned too (amount unchanged: the split still sums)
        allocated += amt
        plan.append((inv, amt, sh))
    split = [{"investor": inv.name, "amount": amt, "shares_burned": round(sh, 6),
              "shares_after": round(max(0.0, inv.shares - sh), 6)} for inv, amt, sh in plan]
    if body.preview:
        return {"ok": True, "preview": True, "nav": round(nav, 6), "reconstructed": _reconstructed,
                "fund_value": round(total_value, 2), "split": split}
    for inv, amt, sh in plan:
        inv.shares = max(0.0, inv.shares - sh)
        inv.total_withdrawn += amt
        _note = (body.note or "Pro-rata fund withdrawal") + (
            f" (registered at reconstructed NAV {nav:.4f})" if _reconstructed
            else (f" (registered at NAV {nav:.4f})" if body.nav_override else ""))
        _log_investor_ledger(db, inv.id, "WITHDRAW", amt, nav, -sh, note=_note)
    await db.flush()
    binance_service.invalidate_flow_caches()  # Sep-7 review: a fresh flow must not sit behind the 10-min transfer cache distorting return metrics
    return {"ok": True, "nav": round(nav, 6), "reconstructed": _reconstructed, "split": split}


EXPENSE_CATEGORIES = ("servers", "data", "exchange", "other")


class FundExpenseIn(BaseModel):
    amount: float
    category: str = "other"
    note: Optional[str] = None
    preview: bool = False


def expense_split(amount: float, holdings: list):
    """(DECISION_LOG 486) holdings [(key, shares)] → [(key, slice)] pro rata by shares, rounded to cents, the remainder on the last holder
    (never negative), slices summing to amount (a non-last slice never exceeds what is left — 486 review: $0.05 over 7 holders). PURE."""
    tot = sum(sh for _, sh in holdings)
    out, alloc = [], 0.0
    for i, (k, sh) in enumerate(holdings):
        left = max(0.0, round(amount - alloc, 2))
        amt = left if i == len(holdings) - 1 else min(round(amount * sh / tot, 2), left)
        alloc += amt
        out.append((k, amt))
    return out


@app.post("/api/investors/expense")
@_investor_serialized
async def fund_expense(body: FundExpenseIn, db: AsyncSession = Depends(get_db)):
    """🧾 (DECISION_LOG 486, operator 11-06: pay servers / costs from the fund, shown honestly) a fund operating expense shared PRO RATA:
    no share is cancelled — the portfolio value drops, so NAV / share drops and every holder pays by ownership. One FundExpense row + one
    InvestorLedger EXPENSE row per investor (their slice, shares_delta 0, NAV before). PAPER: the paper account is reduced (the engine's
    balance subtracts paper expenses). LIVE: send the money out on the exchange first; this books it (the unbooked check counts it).
    Statements show it on its own "Fund expenses" line — never in the trading result, never as a withdrawal. preview → the split, no write."""
    import math as _math
    amt = float(body.amount or 0)
    if not _math.isfinite(amt) or amt <= 0:                 # (486 review) NaN / inf pass a plain <= 0 test
        raise HTTPException(400, "Amount must be a positive number")
    amt = round(amt, 2)
    cat = (body.category or "other").strip().lower()
    if cat not in EXPENSE_CATEGORIES:
        raise HTTPException(400, f"Category must be one of: {', '.join(EXPENSE_CATEGORIES)}")
    invs = (await db.execute(select(Investor).where(Investor.shares > 0).order_by(Investor.id))).scalars().all()
    if not invs:
        raise HTTPException(400, "No investors with shares")
    paper = bool(trading_engine.is_paper_mode)
    total_shares = sum(i.shares for i in invs)
    equity = await _get_portfolio_value(db)
    # NAV before the expense: paper = now (the expense is applied by this call) · live = the money already left → add it back
    nav = (equity / total_shares) if paper else ((equity + amt) / total_shares)
    if nav <= 0:
        raise HTTPException(503, "NAV unavailable — retry shortly")
    fund_value = total_shares * nav
    if amt > fund_value - 0.01:
        raise HTTPException(400, f"Amount exceeds the fund value (${fund_value:,.2f})")
    if paper:
        _free = float(trading_engine.paper_balance or 0.0)
        if amt > _free + 0.01:
            raise HTTPException(400, f"Amount exceeds the free paper balance (${_free:,.2f}) — close positions or pay less")
    split = expense_split(amt, [(inv, inv.shares) for inv in invs])
    out = [{"investor": inv.name, "amount": a, "ownership_pct": round(inv.shares / total_shares * 100, 2)} for inv, a in split]
    nav_after = (fund_value - amt) / total_shares
    if body.preview:
        return {"ok": True, "preview": True, "paper": paper, "nav": round(nav, 6), "nav_after": round(nav_after, 6),
                "fund_value": round(fund_value, 2), "split": out}
    note = (body.note or "").strip()[:150] or None
    fx = FundExpense(amount=amt, category=cat, note=note, is_paper=paper, nav_before=nav)
    db.add(fx)
    await db.flush()                                        # fx.id → each ledger slice links to its expense (reconciliation / a later undo)
    for inv, a in split:
        if a > 0:
            _log_investor_ledger(db, inv.id, "EXPENSE", a, nav, 0.0, note=f"Fund expense #{fx.id} · {cat}" + (f" · {note}" if note else ""))
    await db.flush()
    if paper:
        try:
            await trading_engine._recalculate_paper_balance(db)   # the paper account drops now
            _paper_book_invalidate()                              # the dashboard reads the new balance at once
        except Exception as _e:
            logger.warning(f"[FUND_EXPENSE] paper balance refresh failed (next sync applies it): {str(_e)[:100]}")
    binance_service.invalidate_flow_caches()
    try:   # (486 review) today's NAV row now, so a statement never books the add-back on a day whose NAV did not drop yet
        await _nav_snapshot_once(db)
    except Exception as _e:
        logger.warning(f"[FUND_EXPENSE] NAV snapshot refresh failed (the hourly loop writes it): {str(_e)[:100]}")
    logger.info(f"[FUND_EXPENSE] ${amt:,.2f} {cat} ({'paper' if paper else 'live'}) at NAV {nav:.6f} → {nav_after:.6f}: "
                + ", ".join(f"{x['investor']} ${x['amount']:.2f}" for x in out))
    return {"ok": True, "paper": paper, "nav": round(nav, 6), "nav_after": round(nav_after, 6), "split": out}


class FundDeposit(BaseModel):
    amount: float
    note: Optional[str] = None
    nav_override: Optional[float] = None  # manual override (advanced)
    preview: bool = False  # Sep-10: dry run — same math, no mutation (modal preview)
    already_executed: bool = False  # deposit already landed on the exchange → server RECONSTRUCTS the
    # registration NAV as (current equity - amount) / total shares: equity already INCLUDES the money
    # with no shares issued, so removing it recovers the continuous NAV; issuing at that price leaves
    # every ownership %% unchanged and post-registration NAV equals it (exact mirror of withdraw-all).


@app.post("/api/investors/deposit-all")
@_investor_serialized
async def fund_deposit(body: FundDeposit, db: AsyncSession = Depends(get_db)):
    """Aug-27 (operator: 'same way we have a general withdrawn we should add a general Deposit'):
    fund-wide deposit applied PRO-RATA by ownership. Issues each investor's shares at NAV
    (current, reconstructed, or nav_override). Every slice is ledgered per investor."""
    if body.amount <= 0:
        raise HTTPException(400, "Amount must be positive")
    invs = (await db.execute(select(Investor).where(Investor.shares > 0).order_by(Investor.id))).scalars().all()  # Sep-7: deterministic remainder assignment
    if not invs:
        raise HTTPException(400, "No investors with shares — use Add Investor for the first deposit")
    _reconstructed = False
    if body.nav_override is not None:
        if body.nav_override <= 0:
            raise HTTPException(400, "nav_override must be positive")
        nav = float(body.nav_override)
    elif body.already_executed:
        _shares_now = await _get_total_shares(db)
        if _shares_now <= 0:
            raise HTTPException(400, "No shares outstanding")
        _equity_now = await _get_portfolio_value(db)
        nav = (_equity_now - body.amount) / _shares_now
        if nav <= 0:
            raise HTTPException(400, "Amount ≥ current equity — cannot reconstruct NAV (was this deposit really already made?)")
        _reconstructed = True
    else:
        nav = await _get_nav_per_share(db)
        if nav <= 0:
            raise HTTPException(503, "NAV unavailable — retry shortly")
    total_shares = sum(i.shares for i in invs)
    plan = []  # Sep-10 (modal preview): pure compute pass, then apply — see fund_withdraw
    allocated = 0.0
    for idx, inv in enumerate(invs):
        if idx == len(invs) - 1:
            amt = max(0.0, round(body.amount - allocated, 2))  # Sep-7 review: guard against negative remainder (would confiscate shares)
        else:
            amt = round(body.amount * (inv.shares / total_shares), 2)
        allocated += amt
        sh = amt / nav
        plan.append((inv, amt, sh))
    split = [{"investor": inv.name, "amount": amt, "shares_issued": round(sh, 6),
              "shares_after": round(inv.shares + sh, 6)} for inv, amt, sh in plan]
    if body.preview:
        return {"ok": True, "preview": True, "nav": round(nav, 6), "reconstructed": _reconstructed, "split": split}
    for inv, amt, sh in plan:
        inv.shares += sh
        inv.total_deposited += amt
        _note = (body.note or "Pro-rata fund deposit") + (
            f" (registered at reconstructed NAV {nav:.4f})" if _reconstructed
            else (f" (registered at NAV {nav:.4f})" if body.nav_override else ""))
        _log_investor_ledger(db, inv.id, "DEPOSIT", amt, nav, sh, note=_note)
    await db.flush()
    binance_service.invalidate_flow_caches()  # Sep-7 review: same as withdraw-all
    return {"ok": True, "nav": round(nav, 6), "reconstructed": _reconstructed, "split": split}


@app.patch("/api/investors/{investor_id}")
@_investor_serialized
async def rename_investor(investor_id: int, body: InvestorRename, db: AsyncSession = Depends(get_db)):
    inv = await db.get(Investor, investor_id)
    if not inv:
        raise HTTPException(404, "Investor not found")
    fields = body.model_dump(exclude_unset=True)
    if not fields:
        raise HTTPException(400, "Nothing to update")
    # Sep-7 full-review (DB red #2): price the NAV BEFORE mutating the row — the old order
    # dirtied `inv`, then _get_nav_per_share's select autoflushed the UPDATE and the write
    # lock was held across the live Binance equity fetch (Aug-25 starvation class).
    _nav_pre = None
    if 'deposit_total' in fields and body.deposit_total is not None:
        _t_pre = float(body.deposit_total)
        if _t_pre < 0:
            raise HTTPException(400, "Deposited total cannot be negative")
        if abs(_t_pre - float(inv.total_deposited or 0)) > 0.005:
            _nav_pre = await _get_nav_per_share(db)
            if _nav_pre <= 0:
                raise HTTPException(503, "NAV unavailable — retry the deposit edit shortly")
    _new_joined = None
    if fields.get('joined'):
        try:
            _jd = datetime.strptime(str(body.joined).strip(), "%Y-%m-%d").date()
        except ValueError:
            raise HTTPException(400, "Joined date must be YYYY-MM-DD")
        _times = [t for (t,) in (await db.execute(
            select(InvestorLedger.created_at).where(InvestorLedger.investor_id == investor_id))).all()]
        try:
            _new_joined = investor_joined_change(inv.created_at, _jd, _times,
                                                 (datetime.now(timezone.utc) - timedelta(hours=3)).date())
        except ValueError as _ve:
            raise HTTPException(400, str(_ve))
    if 'name' in fields:
        new_name = (body.name or "").strip()
        if not new_name:
            raise HTTPException(400, "Name cannot be empty")
        inv.name = new_name
    if 'eth_wallet' in fields:
        inv.eth_wallet = _clean_eth_wallet(body.eth_wallet)
    _adj = None
    if 'deposit_total' in fields and body.deposit_total is not None:
        _target = float(body.deposit_total)
        # Aug-24: edit = apply the DELTA at current NAV so shares/ledger stay consistent.
        # Sep-21 FIX (operator-found): an edit is a CORRECTION, not a cash flow — it must never
        # write to total_withdrawn. Doing so invented a withdrawal and double-counted P&L
        # (value − deposited + withdrawn). Real money movement = the deposit/withdraw endpoints.
        if _nav_pre is None and abs(_target - float(inv.total_deposited or 0)) > 0.005:
            raise HTTPException(503, "NAV unavailable — retry the deposit edit shortly")
        try:
            _res = investor_edit_adjustment(inv.total_deposited or 0, _target, _nav_pre, inv.shares)
        except ValueError as _ve:
            raise HTTPException(400, str(_ve))
        if _res is not None:
            _delta = _res["delta"]
            _was = float(inv.total_deposited or 0)
            # clamp: the guard allows a full reduction to land at ~-1e-9, and a negative share
            # balance would feed _get_total_shares -> the NAV denominator and ownership %
            inv.shares = max(0.0, inv.shares + _res["shares_delta"])
            inv.total_deposited += _delta            # negative delta reduces it; withdrawn untouched
            _log_investor_ledger(db, inv.id, "ADJUST", _delta, _nav_pre, _res["shares_delta"],
                                 note=(f"Edit-investor adjustment: deposited ${_was:,.2f} → "
                                       f"${_target:,.2f} (correction, not a cash flow)"))
            _adj = round(_delta, 2)
    if _new_joined is not None:
        inv.created_at = _new_joined
    await db.flush()
    return {"ok": True, "id": investor_id, "name": inv.name, "eth_wallet": inv.eth_wallet, "deposit_adjustment": _adj,
            "joined": inv.created_at.isoformat() if inv.created_at else None}


@app.delete("/api/investors/{investor_id}")
@_investor_serialized
async def remove_investor(investor_id: int, db: AsyncSession = Depends(get_db)):
    inv = await db.get(Investor, investor_id)
    if not inv:
        raise HTTPException(404, "Investor not found")

    if inv.shares > 1e-9:
        nav = await _get_nav_per_share(db)
        remaining_value = inv.shares * nav
        inv.total_withdrawn += remaining_value
        _log_investor_ledger(db, inv.id, "CASHOUT", remaining_value, nav, -inv.shares,
                             note="Auto cash-out on investor removal")
        inv.shares = 0.0
        await db.flush()

    # keep the ledger rows for audit even after the investor is removed
    await db.execute(delete(Investor).where(Investor.id == investor_id))
    await db.flush()

    return {"ok": True}


class NavEpochRequest(BaseModel):
    force: bool = False   # required while investors hold shares (the HWM they see restarts)


@app.post("/api/nav/epoch")
@_investor_serialized
async def start_nav_epoch(body: Optional[NavEpochRequest] = None, db: AsyncSession = Depends(get_db)):
    """📈 (DECISION_LOG 337) "↺ Start new NAV history": the NAV/share chart, the HWM and both text exports read only
    snapshots from NOW on. Changes what is SHOWN, never data: no nav_snapshots row, investor, share or ledger row is
    touched. Serialized with the share mutators so it cannot interleave with one.
    Review I2: while investors hold shares it restarts the high-water mark THEY see -> 409 unless {"force": true}."""
    _shares = await _get_total_shares(db)
    if _shares > _NAV_SHARES_EPS and not (body is not None and body.force):
        raise HTTPException(409, f"Investors hold {_shares:,.4f} shares — a new NAV history also restarts the "
                                 f"high-water mark they see. Confirm with force=true.")
    try:
        _day, _at = await _set_nav_epoch(db, reason="manual (dashboard button)" + (f", forced with {_shares:.6f} shares outstanding" if _shares > _NAV_SHARES_EPS else ""))
    except RuntimeError as _e:
        raise HTTPException(503, str(_e))
    await db.flush()
    return {"ok": True, "nav_epoch_start": _day, "nav_epoch_started_at": _at.isoformat() + "Z"}


# ----- Server Info -----

_server_initial_ip = None
_server_current_ip = None
_server_ip_last_check = 0

async def _fetch_outbound_ip() -> str:
    try:
        import httpx
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get("https://api.ipify.org")
            return r.text.strip()
    except Exception:
        return "unavailable"

@app.get("/api/server-ip")
async def get_server_ip():
    global _server_initial_ip, _server_current_ip, _server_ip_last_check
    now = time.time()
    if _server_initial_ip is None:
        _server_initial_ip = await _fetch_outbound_ip()
        _server_current_ip = _server_initial_ip
        _server_ip_last_check = now
    elif now - _server_ip_last_check > 300:
        _server_current_ip = await _fetch_outbound_ip()
        _server_ip_last_check = now
    return {
        "ip": _server_current_ip,
        "initial_ip": _server_initial_ip,
        "changed": _server_current_ip != _server_initial_ip and _server_current_ip != "unavailable"
    }


# ----- Configuration -----

@app.get("/api/config")
async def get_config():
    """Get current trading configuration"""
    import config as _cfg
    config = load_trading_config()
    out = config.model_dump()
    # Sep-3 (review follow-up): while auto-sync is ON, the fee cells must show what the ENGINE
    # actually uses — overlay the live in-memory rates (the sync writes memory, not disk).
    _live = _cfg.trading_config
    if getattr(_live, 'fee_auto_fetch', False):
        out['taker_fee'] = _live.taker_fee
        out['maker_fee'] = _live.maker_fee
        out['trading_fee'] = _live.trading_fee
    _info = getattr(trading_engine, '_fee_sync_info', None)
    if _info:
        out['fee_sync_status'] = {
            'base_taker': _info['base_taker'], 'base_maker': _info['base_maker'],
            'discount_on': _info['discount_on'],
            'age_min': round((time.time() - _info['synced_at']) / 60.0, 1),
        }
    return out


@app.put("/api/config")
async def update_config(config_update: ConfigUpdate):
    """Update trading configuration"""
    global trading_config
    
    current_config = load_trading_config()
    update_data = config_update.model_dump(exclude_none=True)
    
    # Update nested configs
    if 'investment' in update_data:
        current_investment = current_config.investment.model_dump()
        current_investment.update(update_data['investment'])
        update_data['investment'] = InvestmentConfig(**current_investment)
    
    if 'thresholds' in update_data:
        current_thresholds = current_config.thresholds.model_dump()
        current_thresholds.update(update_data['thresholds'])
        update_data['thresholds'] = SignalThresholds(**current_thresholds)
    
    if 'confidence_levels' in update_data:
        current_levels = {k: v.model_dump() for k, v in current_config.confidence_levels.items()}
        for level, values in update_data['confidence_levels'].items():
            if level in current_levels:
                current_levels[level].update(values)
            else:
                current_levels[level] = values
        update_data['confidence_levels'] = {k: ConfidenceConfig(**v) for k, v in current_levels.items()}
    
    # Create new config
    new_config_data = current_config.model_dump()
    new_config_data.update(update_data)
    new_config = TradingConfig(**new_config_data)
    # 🛡 (DECISION_LOG 292 ⑤) never save a FRENZY sleeve without a bot stop · ② the untracked-position action is alert | flatten
    from services.golive_guards import bot_stop_errors, UNTRACKED_ACTIONS
    _cfg_errs = bot_stop_errors(new_config.thresholds)
    if str(getattr(new_config.thresholds, 'untracked_position_action', 'alert') or '').strip().lower() not in UNTRACKED_ACTIONS:
        _cfg_errs.append(f"untracked_position_action must be one of {', '.join(UNTRACKED_ACTIONS)}")
    from services.resting_tp import config_errors as _rtp_cfg_errors   # 🎯 (296) resting TP · ⏰ (297) WILLY late TP
    _cfg_errs.extend(_rtp_cfg_errors(new_config.thresholds))
    from services.frenzy import frenzy_lite_retry_config_errors as _lr_cfg_errors   # 🔁 (DECISION_LOG 316) FRENZY_LITE_RETRY
    _cfg_errs.extend(_lr_cfg_errors(new_config.thresholds))
    from services.frenzy import frenzy_willy_ht_config_errors as _ht_cfg_errors   # 🎲¼ (DECISION_LOG 341) FRENZY_WILLY_HT
    try:   # 🎚 (DECISION_LOG 717) HT's own leverage is checked at the STRONG_BUY level's leverage (the sleeves open at it)
        _ht_base_lev = float(new_config.confidence_levels["STRONG_BUY"].leverage)
    except Exception:
        _ht_base_lev = 20.0
    _cfg_errs.extend(_ht_cfg_errors(new_config.thresholds, _ht_base_lev))
    from services.frenzy import frenzy_willy_v2_config_errors as _wv2_cfg_errors   # 🎲² (DECISION_LOG 356) WILLY exit V2
    _cfg_errs.extend(_wv2_cfg_errors(new_config.thresholds))
    from services.frenzy import frenzy_willy_runner_config_errors as _wrun_cfg_errors   # 🏃 (DECISION_LOG 541) WILLY runner
    _cfg_errs.extend(_wrun_cfg_errors(new_config.thresholds))
    from services.frenzy import frenzy_long_stop_config_errors as _ls_cfg_errors   # 🛑 (DECISION_LOG 317) FRENZY_LONG's own stop
    try:
        _sb_lev = float(new_config.confidence_levels["STRONG_BUY"].leverage)   # the sleeves open at the STRONG_BUY level
    except Exception:
        _sb_lev = 20.0
    _cfg_errs.extend(_ls_cfg_errors(new_config.thresholds, _sb_lev))
    from services.flatbase import flatbase_config_errors as _fb_cfg_errors   # 🩳 (DECISION_LOG 348) FLATBASE_SHORT
    _cfg_errs.extend(_fb_cfg_errors(new_config.thresholds, _sb_lev))
    from services.exhaustion import exhaustion_config_errors as _exh_cfg_errors   # 🪫 (DECISION_LOG 578) EXHAUSTION_SHORT + the momentum entry switches
    _cfg_errs.extend(_exh_cfg_errors(new_config.thresholds, _sb_lev))
    from services.distribution import distribution_config_errors as _dist_cfg_errors   # 📉 (DECISION_LOG 586) DISTRIBUTION_SHORT
    _cfg_errs.extend(_dist_cfg_errors(new_config.thresholds, _sb_lev))
    from services.encore import encore_config_errors as _enc_cfg_errors   # 🔁💰 (DECISION_LOG 677) ENCORE_LONG
    _cfg_errs.extend(_enc_cfg_errors(new_config.thresholds, _sb_lev))
    from services.nospot import nospot_config_errors as _nsp_cfg_errors   # 🚫🔭 (DECISION_LOG 727) NOSPOT_SHORT (its exit / backstop are EXH's)
    _cfg_errs.extend(_nsp_cfg_errors(new_config.thresholds, _sb_lev))
    from services.market_crash import config_errors as _mc_cfg_errors   # 🌋 (DECISION_LOG 693) MARKET_CRASH long guard
    _cfg_errs.extend(_mc_cfg_errors(new_config.thresholds))
    try:   # ⚖️ (DECISION_LOG 298) the momentum-long margin share: 0.05 – 1 (the UI saves a blank as 1.0 = off)
        _mli = float(getattr(new_config.thresholds, 'momentum_long_invest_mult', 1.0))
        if not (math.isfinite(_mli) and 0.05 - 1e-12 <= _mli <= 1.0 + 1e-12):
            _cfg_errs.append("momentum_long_invest_mult must be from 0.05 to 1 (1 = off)")
    except (TypeError, ValueError):
        _cfg_errs.append("momentum_long_invest_mult must be a number from 0.05 to 1")
    if _cfg_errs:
        raise HTTPException(status_code=400, detail="Configuration NOT saved: " + "; ".join(_cfg_errs))

    # Detect changes between old and new config
    def flatten_config(cfg_dict, prefix=""):
        flat = {}
        for k, v in cfg_dict.items():
            key = f"{prefix}{k}" if prefix else k
            if isinstance(v, dict):
                flat.update(flatten_config(v, f"{key}."))
            else:
                flat[key] = v
        return flat

    old_flat = flatten_config(current_config.model_dump())
    new_flat = flatten_config(new_config.model_dump())
    changes = []
    for key in set(old_flat) | set(new_flat):
        old_val = old_flat.get(key)
        new_val = new_flat.get(key)
        # Float-safe comparison: numerically equal floats (e.g. 0.00018 vs 0.018/100
        # which differ in IEEE-754 representation but represent the same intended value)
        # should NOT log as a change. Use math.isclose for numeric pairs.
        if isinstance(old_val, float) and isinstance(new_val, float):
            if math.isclose(old_val, new_val, rel_tol=1e-9, abs_tol=1e-12):
                continue
        if old_val != new_val:
            changes.append({"field": key, "old": str(old_val), "new": str(new_val)})

    # (422) a paper top-up must not read as profit: price it BEFORE the equity moves, mint after the save
    _pf = 0.0
    for _k in ("paper_balance", "paper_bnb_initial_usd"):
        try:
            _pf += float(new_flat.get(_k) or 0) - float(old_flat.get(_k) or 0)
        except (TypeError, ValueError):
            pass
    _pf_nav = None
    if abs(_pf) >= 0.005 and trading_engine.is_paper_mode:
        from services.nav_flows import prorata_mint
        try:
            async with AsyncSessionLocal() as _pdb:
                if (await _get_total_shares(_pdb)) > _NAV_SHARES_EPS:
                    _pf_nav = await _get_nav_per_share(_pdb)
                    if _pf_nav <= 0:
                        raise ValueError(f"NAV {_pf_nav}")
                    prorata_mint({i.id: i.shares for i in (await _pdb.execute(select(Investor))).scalars().all() if i.shares > _NAV_SHARES_EPS}, _pf, _pf_nav)
        except Exception as _pe:   # never let capital move without shares: nothing is saved
            logger.error(f"[NAV_TOPUP_UNPRICED] paper ${_pf:+,.2f}: {_pe}")
            raise HTTPException(status_code=503, detail=f"Configuration NOT saved: the paper balance change could not be priced into shares ({str(_pe)[:80]})")

    # Save
    if save_trading_config(new_config):
        if _pf_nav is not None and _pf_nav > 0:
            try:
                async with _investor_lock:
                    async with AsyncSessionLocal() as _pdb:
                        if await _paper_topup_mint(_pdb, _pf, _pf_nav, f"paper top-up ${_pf:+,.2f}: shares at NAV {_pf_nav:.6f} (DL 422)"):
                            await locked_commit(_pdb)
                    # shares and equity move together: no await between the mint's commit and the new config
                    import config as _cfg_mod
                    _cfg_mod.trading_config = new_config
                    _paper_book_invalidate()
                logger.info(f"[NAV_TOPUP] paper ${_pf:+,.2f} minted at NAV {_pf_nav:.6f}")
            except Exception as _pe:
                logger.error(f"[NAV_TOPUP_UNMINTED] a paper top-up of ${_pf:+,.2f} moved equity without shares: {_pe}")
        # Log changes to DB
        if changes:
            try:
                async with AsyncSessionLocal() as db:
                    for ch in changes:
                        db.add(ConfigChangeLog(
                            field=ch["field"],
                            old_value=ch["old"],
                            new_value=ch["new"]
                        ))
                    await locked_commit(db)
                print(f"Config updated with {len(changes)} change(s) logged.")
            except Exception as e:
                print(f"Config saved but failed to log changes: {e}")

        # Reload global config
        import config
        config.trading_config = new_config
        trading_engine._fee_sync_at = 0  # Sep-3 review I1: a config save replaces the global with DISK values — force a fee re-sync on the next 15-min wake so a save can't silently revert synced rates for 24h
        _paper_book_invalidate()   # paper_balance / paper_bnb_initial_usd may have changed
        return {"status": "success", "message": f"Configuration saved ({len(changes)} change(s))"}
    else:
        raise HTTPException(status_code=500, detail="Failed to save configuration")


@app.get("/api/config/changelog")
async def get_config_changelog(limit: int = 50):
    """Get recent config change history"""
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(ConfigChangeLog)
            .order_by(ConfigChangeLog.changed_at.desc())
            .limit(limit)
        )
        rows = result.scalars().all()
        return [{
            "field": r.field,
            "old_value": r.old_value,
            "new_value": r.new_value,
            "changed_at": r.changed_at.isoformat() if r.changed_at else None
        } for r in rows]


@app.put("/api/config/pairs-limit")
async def update_pairs_limit(data: dict):
    """Update trading pairs limit (how many top pairs to trade)"""
    import config
    
    limit = data.get('limit', 50)
    # Validate limit (Jun 12: 100 replaced by 75 — see 50->75 expansion audit;
    # 100 caused a rate-limit ban in the pre-batching era and Tier B $27-49M
    # pairs are long-hostile + liquidity-cap-pinched)
    if limit not in [5, 10, 20, 50, 75]:  # Sep-7 hygiene: 75 is the documented Jun-12 policy cap, list had drifted
        raise HTTPException(status_code=400, detail="Limit must be 5, 10, 20, 50, or 75")
    
    current_config = load_trading_config()
    current_config.trading_pairs_limit = limit
    
    if save_trading_config(current_config):
        config.trading_config = current_config
        trading_engine._fee_sync_at = 0  # Sep-7 integration review: disk rebind must not silently revert auto-synced fees for 24h (same hole update_config was patched for)
        return {"success": True, "trading_pairs_limit": limit}
    else:
        raise HTTPException(status_code=500, detail="Failed to save configuration")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)

