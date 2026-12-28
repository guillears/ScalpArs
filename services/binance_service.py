"""
SCALPARS Trading Platform - Binance Service
"""
import ccxt.async_support as ccxt
from ccxt.base.errors import RateLimitExceeded, DDoSProtection, ExchangeNotAvailable
from typing import Dict, List, Optional, Tuple
import asyncio
import logging
import re
import math
import time
from config import settings, trading_config
from services.golive_guards import BACKSTOP_WORKING_TYPE   # 🛡 (DECISION_LOG 816) pure module, no import cycle
from datetime import datetime

logger = logging.getLogger(__name__)

# 🏦 (318) transfer-rows (Binance /fapi/v1/income TRANSFER, weight 30) cache ages. Default 10 min for the fund/return metrics;
# the live portfolio card reads with 60 s (+ its 60 s memo in main.py) → a new transfer shows within ~2 min, ≤ ~30 weight/min.
TRANSFER_ROWS_CACHE_S = 600
LIVE_CARD_TRANSFER_CACHE_S = 60


def transfer_reread_line(start_ms, fetched, pages, rows):
    """🏦 (318) Pure: the INFO line logged on every real Binance transfer re-read (rows fetched / kept, newest kept row)."""
    from datetime import datetime as _dt, timezone as _tz
    _iso = lambda ms: _dt.fromtimestamp(int(ms) / 1000, tz=_tz.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    newest = max(rows, key=lambda r: r[0]) if rows else None
    tail = f"newest {_iso(newest[0])} {float(newest[1]):+,.2f}" if newest else "newest none"
    return (f"[FLOW_READ] 🏦 Binance TRANSFER re-read: start {_iso(start_ms)} ({int(start_ms)}) · "
            f"{int(fetched)} rows / {int(pages)} page(s) · {len(rows)} USDT kept · {tail}")

_ban_until: float = 0
_ban_persist_callback = None
POST_BAN_COOLDOWN = 60

_leverage_blocked_pairs: dict = {}  # symbol -> blocked_at epoch. Sep-7 full-review: was a set with no
# expiry — one transient set_leverage failure benched a pair until process restart. TTL below.
_LEVERAGE_BLOCK_TTL_S = 3600.0


def is_leverage_blocked(symbol: str) -> bool:
    """TTL-aware check (Sep-7): a block older than 1h expires — a REAL config/exchange mismatch
    re-blocks on the next attempt within seconds, so expiry only costs one retried call."""
    _ts = _leverage_blocked_pairs.get(symbol)
    if _ts is None:
        return False
    if time.time() - _ts > _LEVERAGE_BLOCK_TTL_S:
        _leverage_blocked_pairs.pop(symbol, None)
        logger.info(f"[LEVERAGE_BLOCK] {symbol}: 1h TTL expired — pair eligible again")
        return False
    return True


def set_ban_persist_callback(callback):
    """Register a callback that persists ban_until to the database."""
    global _ban_persist_callback
    _ban_persist_callback = callback


def set_ban_until(value: float):
    """Set the ban expiry from external code (e.g. loaded from DB at startup)."""
    global _ban_until
    _ban_until = value
    if value > 0:
        wait = value - time.time()
        if wait > 0:
            logger.warning(f"[BINANCE] Ban state restored from DB, {wait:.0f}s remaining")
        else:
            logger.info("[BINANCE] Ban state from DB already expired, clearing")
            _ban_until = 0


def get_ban_status() -> dict:
    """Return current ban state for API consumers."""
    if _ban_until > 0:
        remaining = _ban_until - time.time()
        if remaining > 0:
            return {"banned": True, "remaining_seconds": int(remaining)}
    return {"banned": False, "remaining_seconds": 0}


def _liq_price(pos) -> Optional[float]:
    """📥 (DECISION_LOG 343) a ccxt position's liquidation price (unified liquidationPrice, else info.liquidationPrice) → float ≥ 0, or None
    when Binance did not report one (never invented). 0.0 is a real answer on a LONG (cross margin covering a fall to zero)."""
    for v in ((pos or {}).get('liquidationPrice'), ((pos or {}).get('info') or {}).get('liquidationPrice')):
        if v is None or v == '':
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if x == x and x >= 0 and x != float('inf'):
            return x
    return None


def _range_24h_pct(high, low) -> float:
    """24 h low→high swing in % from a ccxt ticker's high / low; 0.0 when either is missing or not positive (never raises)."""
    try:
        h, l = float(high), float(low)
        return (h / l - 1) * 100 if h > 0 and l > 0 and h >= l else 0.0
    except (TypeError, ValueError):
        return 0.0



OHLCV_CCXT_CAP = 1000   # 🔧 Oct-6 (DECISION_LOG 230): newer ccxt caps fetch_ohlcv here; larger reads go to the raw klines endpoint

class BinanceService:
    """Service for interacting with Binance Futures API"""
    
    def __init__(self):
        # 📖 Oct-3: research reads (order-book snapshots) get their OWN client and throttle — never queued in front of orders (trading
        # client) nor of the scan / FRENZY kline reads (public client). Created lazily on first use.
        self.research_exchange = None
        # 💹 Oct-7 (DECISION_LOG 245): dashboard display reads (all-symbols last price) — own client + throttle, created lazily.
        self.display_exchange = None
        self.recorder_exchange = None   # 🧾 (DECISION_LOG 329 review I5) the Binance-app trade recorder's own authenticated client (lazy)
        self.flatbase_exchange = None   # 🩳 (DECISION_LOG 348) FLATBASE 14-day history reads: own public client + throttle (lazy)
        self.flatbase_limited_until = 0.0   # 🩳 a 429 / 418 on the FLATBASE client → its reader defers until then
        self.flatbase_used_weight = 0   # the X-MBX-USED-WEIGHT-1M of its last response (the reader stops above FLATBASE_WEIGHT_STOP)
        self.burst_exchange = None      # 💥 (DECISION_LOG 619) WILLY_HT_BURST_REJECTION 1m reads (the rolling buffer + the decision fallback): own public client (lazy)
        self.burst_limited_until = 0.0  # 💥 a 429 / 418 on the burst client → no burst read until then (the filter fails open: _UNREAD)
        self.burst_used_weight = 0      # the X-MBX-USED-WEIGHT-1M of its last response
        self.exh_exchange = None        # 🪫 (DECISION_LOG 578) EXHAUSTION_SHORT signal reads (perp 5m klines with quote volume): own public client (lazy)
        self.exh_spot_exchange = None   # 🪫 … spot 15m klines + spot exchangeInfo (the SPOT API's own weight budget): own public client (lazy)
        self.exh_limited_until = 0.0    # 🪫 a 429 / 418 on either EXH client → no EXH read until then (the signal fails closed: EXH_NO_DATA)
        self.exh_acct_limited_until = 0.0  # 🐂 (865) a 429 on topLongShortAccountRatio → only the EXH_RALLY read stands down
        self.exh_pos_limited_until = 0.0  # 📉 (586 review I6) a 429 on topLongShortPositionRatio → only the DISTRIBUTION position read stands down
        self.exh_oi_limited_until = 0.0  # 🧯 (582) a 429 on the openInterestHist DATA endpoint (its own 1,000 / 5 min cap) → only the OI read stands down
        self.exh_gla_limited_until = 0.0  # 🚫🔭 (727) a 429 on globalLongShortAccountRatio → only the NOSPOT_SHORT crowd read stands down
        self.exh_used_weight = 0        # X-MBX-USED-WEIGHT-1M of the last perp answer (the engine stands down above EXH_WEIGHT_STOP)
        self.exh_spot_used_weight = 0   # X-MBX-USED-WEIGHT-1M of the last spot answer (spot budget 6,000 / min; stop above EXH_SPOT_WEIGHT_STOP)
        self.regime_exchange = None     # 📈 (DECISION_LOG 383) alt-correlation stamp reads (5m / 1d klines, ticker/24hr, exchangeInfo): own public client (lazy)
        self.regime_limited_until = 0.0   # 📈 (383 review) a 429 / 418 / -1003 (or used weight > REGIME_WEIGHT_STOP) on the regime client → no regime read until then
        self.regime_used_weight = None    # the X-MBX-USED-WEIGHT-1M of its last response
        # Public exchange for market data (no auth needed)
        self.public_exchange = ccxt.binanceusdm({
            'enableRateLimit': True,
            'sandbox': False,
            'options': {
                'defaultType': 'future',
                'adjustForTimeDifference': True
            }
        })
        
        # Private exchange for trading (requires API keys)
        self._commission_cache = None  # (monotonic_ts, rates) -- fee auto-sync (Sep-3)
        self.exchange = ccxt.binanceusdm({
            'apiKey': settings.binance_api_key,
            'secret': settings.binance_api_secret,
            'enableRateLimit': True,
            'sandbox': False,
            'options': {
                'defaultType': 'future',
                'adjustForTimeDifference': True
            }
        })
        
        # Spot exchange for BNB purchases (same API keys)
        self.spot_exchange = ccxt.binance({
            'apiKey': settings.binance_api_key,
            'secret': settings.binance_api_secret,
            'enableRateLimit': True,
            'options': {
                'adjustForTimeDifference': True
            }
        })
        self._markets_loaded = False
        self._public_markets_loaded = False
        self._spot_markets_loaded = False
        # Funding rate cache (Apr 28, Exploration Analytics): {symbol: (rate, fetched_at_unix_seconds)}
        # Funding intervals are 8h on Binance, so caching for ~8h saves API calls.
        self._funding_rate_cache: Dict[str, Tuple[float, float]] = {}
        self._funding_rate_ttl_seconds = 8 * 60 * 60  # 8 hours

    async def load_markets(self):
        """Load market data for private exchange"""
        if not self._markets_loaded:
            await self.exchange.load_markets()
            self._markets_loaded = True
    
    async def load_public_markets(self):
        """Load market data for public exchange"""
        if not self._public_markets_loaded:
            await self.public_exchange.load_markets()
            self._public_markets_loaded = True
    
    async def _check_ban(self):
        """If Binance has IP-banned us, sleep until the ban expires + cooldown buffer."""
        global _ban_until
        if _ban_until > 0:
            now = time.time()
            if now < _ban_until:
                wait = _ban_until - now + 2
                logger.warning(f"[BINANCE] IP banned, waiting {wait:.0f}s until ban expires")
                await asyncio.sleep(wait)
            logger.info(f"[BINANCE] Ban expired, waiting {POST_BAN_COOLDOWN}s cooldown before resuming API calls")
            await asyncio.sleep(POST_BAN_COOLDOWN)
            _ban_until = 0
            if _ban_persist_callback:
                try:
                    _ban_persist_callback(0)
                except Exception:
                    pass

    @staticmethod
    def _detect_ban(error):
        """Check if an error is an IP ban and record the expiry."""
        global _ban_until
        match = re.search(r'banned until (\d+)', str(error))
        if match:
            _ban_until = int(match.group(1)) / 1000
            logger.error(f"[BINANCE] IP ban detected, expires at {_ban_until:.0f} (epoch)")
            if _ban_persist_callback:
                try:
                    _ban_persist_callback(_ban_until)
                except Exception as cb_err:
                    logger.error(f"[BINANCE] Failed to persist ban state: {cb_err}")

    async def _load_spot_markets(self):
        """Load market data for spot exchange"""
        if not self._spot_markets_loaded:
            await self.spot_exchange.load_markets()
            self._spot_markets_loaded = True

    async def get_bnb_price(self) -> float:
        """Get current BNB/USDT price from spot market"""
        try:
            await self.load_public_markets()
            ticker = await self.public_exchange.fetch_ticker('BNB/USDT:USDT')
            return float(ticker.get('last', 0))
        except Exception:
            try:
                await self._load_spot_markets()
                ticker = await self.spot_exchange.fetch_ticker('BNB/USDT')
                return float(ticker.get('last', 0))
            except Exception as e:
                logger.error(f"[BINANCE] Error fetching BNB price: {e}")
                return 0.0

    async def get_capital_flows(self, start_ms: int):
        """Aug-27 flow-reconciliation alarm: TRUE external flows (on-chain/fiat) from the
        capital endpoints — deposits (status 1=success? Binance: 1=success for hisrec... we
        keep completed only) and withdrawals (status 6=completed). These land SPOT-side; the
        futures TRANSFER feed is the primary ledger — this is the cross-check. Returns
        [(ts_ms, +amount|for deposits / -amount|for withdrawals, coin)]. 10-min dict cache.
        Fail-open: raises to caller."""
        import time as _t
        _cache = getattr(self, '_cap_flow_cache', None) or {}
        _hit = _cache.get(start_ms)
        if _hit and (_t.monotonic() - _hit[0]) < 600:
            return _hit[1]
        out = []
        _now_ms = int(_t.time() * 1000)
        # capital endpoints cap the window at 90d — clamp
        _s = max(start_ms, _now_ms - 89 * 86400000)
        deps = await self.spot_exchange.sapiGetCapitalDepositHisrec({'startTime': _s, 'endTime': _now_ms, 'limit': 1000})
        for r in deps or []:
            if str(r.get('status')) in ('1', '6'):  # review: 6 = credited-but-cannot-withdraw is already usable capital
                out.append((int(r.get('insertTime') or 0), abs(float(r.get('amount') or 0)), r.get('coin')))
        wds = await self.spot_exchange.sapiGetCapitalWithdrawHistory({'startTime': _s, 'endTime': _now_ms, 'limit': 1000})
        for r in wds or []:
            if str(r.get('status')) == '6':
                _ts = r.get('completeTime') or r.get('applyTime')
                try:
                    _tms = int(_ts) if str(_ts).isdigit() else int(__import__('datetime').datetime.fromisoformat(str(_ts)).replace(tzinfo=__import__('datetime').timezone.utc).timestamp() * 1000)
                except Exception:
                    _tms = 0
                out.append((_tms, -abs(float(r.get('amount') or 0)), r.get('coin')))
        _cache[start_ms] = (_t.monotonic(), out)
        if len(_cache) > 8:  # Sep-7 hygiene: keys accumulate as the era window shifts — keep newest
            for _k in sorted(_cache, key=lambda k: _cache[k][0])[:-8]:
                _cache.pop(_k, None)
        self._cap_flow_cache = _cache
        return out

    async def get_transfer_rows(self, start_ms: int, max_age_s: float = TRANSFER_ROWS_CACHE_S):
        """Aug-27 phase-2: raw external USDT transfer rows [(ts_ms, amount)] since start_ms
        (deposits +, withdrawals −). Cache keyed on start_ms; a hit is served while younger than
        max_age_s (default 10 min). 🏦 (318) the live portfolio card passes LIVE_CARD_TRANSFER_CACHE_S
        (60 s) so a fresh Spot→UM transfer shows within ~2 min instead of up to 10 (the Oct-20
        +$1,045.08 deposit read as P&L for 10 min). A real re-read logs an INFO line when its result changes or every 10 min."""
        import time as _t
        _cache = getattr(self, '_tx_rows_cache', None) or {}
        _hit = _cache.get(start_ms)
        if _hit and (_t.monotonic() - _hit[0]) < float(max_age_s):
            return _hit[1]
        out = []
        cursor = start_ms
        _fetched = 0; _pages = 0
        for _page in range(10):
            rows = await self.exchange.fapiPrivateGetIncome({
                'incomeType': 'TRANSFER', 'startTime': int(cursor),
                'endTime': int(_t.time() * 1000), 'limit': 1000})
            if not rows:
                break
            _fetched += len(rows); _pages += 1
            for r in rows:
                if r.get('asset') == 'USDT':
                    out.append((int(r.get('time') or 0), float(r.get('income') or 0), str(r.get('tranId') or '')))
            if len(rows) < 1000:
                break
            # Sep-7 hygiene: page on the LAST timestamp itself (not +1) so same-millisecond rows
            # split across a page boundary are not dropped; the overlap dedups below.
            _next = int(rows[-1].get('time') or 0)
            if _next <= cursor:  # no forward progress (pathological) — stop rather than loop
                break
            cursor = _next
        _seen = set()
        # Sep-7 review: dedup on tranId (unique per income row) so two GENUINE same-ms same-amount
        # transfers survive; rows lacking tranId fall back to the (ts, amount) identity.
        out = [r for r in out if not ((r[2] or r[:2]) in _seen or _seen.add(r[2] or r[:2]))]
        out = [(t, a) for t, a, _ in out]  # callers consume (ts, amount)
        # 🏦 (318 review) log a re-read only when what it found changed (row count / newest row) or ≥ 10 min after the last line —
        # the live card re-reads every 60 s, one INFO line per minute would flood the hourly log reviews
        _sig = (len(out), (max(out, key=lambda r: r[0]) if out else None))
        _logged = getattr(self, '_tx_rows_logged', None)
        if not isinstance(_logged, dict):
            _logged = {}
        _last = _logged.get(start_ms)                    # per start_ms key (deep review: the 600 s callers' keys never flip the card's)
        if _last is None or _last[0] != _sig or (_t.monotonic() - _last[1]) >= 600:
            logger.info(transfer_reread_line(start_ms, _fetched, _pages, out))
            _logged[start_ms] = (_sig, _t.monotonic())
            if len(_logged) > 8:
                for _k in sorted(_logged, key=lambda k: _logged[k][1])[:-8]:
                    _logged.pop(_k, None)
            self._tx_rows_logged = _logged
        _cache[start_ms] = (_t.monotonic(), out)
        if len(_cache) > 8:  # Sep-7 hygiene: same cap as _cap_flow_cache
            for _k in sorted(_cache, key=lambda k: _cache[k][0])[:-8]:
                _cache.pop(_k, None)
        self._tx_rows_cache = _cache
        return out

    async def get_spot_balance_usd(self) -> Optional[Dict]:
        """Spot wallet snapshot in USD (Aug-24, operator: Futures/Spot split on the portfolio card
        to catch stranded-funds errors like the $77.64 BNB-swap incident). 60s TTL cache — the UI
        polls /api/balance every few seconds; spot balances only move during swaps. Fail-open None."""
        try:
            import time as _t
            _c = getattr(self, '_spot_bal_cache', None)
            if _c and (_t.monotonic() - _c[0]) < 60:
                return _c[1]
            await self._load_spot_markets()
            bal = await self.spot_exchange.fetch_balance()
            usdt = float((bal.get('USDT') or {}).get('total') or 0)
            bnb = float((bal.get('BNB') or {}).get('total') or 0)
            bnb_usd = 0.0
            if bnb > 0:
                px = await self.get_bnb_price()
                bnb_usd = bnb * px if px > 0 else 0.0
            out = {'usdt': round(usdt, 2), 'bnb': bnb, 'bnb_usd': round(bnb_usd, 2),
                   'total': round(usdt + bnb_usd, 2)}
            self._spot_bal_cache = (_t.monotonic(), out)
            return out
        except Exception as e:
            logger.warning(f"[SPOT_BAL] fetch failed: {e}")
            return None

    async def buy_bnb(self, amount_usdt: float) -> Optional[Dict]:
        """Buy BNB with USDT via transfer-to-spot + spot market buy + transfer-back.
        Four steps; all non-time-sensitive, no expiring quotes."""
        try:
            await self.load_markets()
            await self._load_spot_markets()

            # Aug-24 live incident: the raw float shortfall (77.637613796537) TRANSFERRED fine
            # (ccxt truncates), crediting spot 77.6376 — but step 2's buy asked round(...,2)=77.64,
            # more than spot held → 'insufficient balance' AFTER the debit. Floor to 2 dp up front
            # so the transfer and the buy use the identical amount.
            amount_usdt = int(amount_usdt * 100) / 100.0
            # Sep-7 full-review (2 reviewers): spot BNB/USDT min order is ~$10 — a $5-10 request
            # previously TRANSFERRED to spot (step 1) then the buy rejected, stranding the USDT.
            # Refuse BEFORE any money moves (exact mirror of the Aug-24 sell-path check).
            try:
                _bm = self.spot_exchange.market('BNB/USDT')
                _min_cost = float(((_bm.get('limits') or {}).get('cost') or {}).get('min') or 10.0)
            except Exception:
                _min_cost = 10.0
            _floor = max(1.0, _min_cost)
            if amount_usdt < _floor:
                logger.warning(f"[BNB_SWAP] Refused: ${amount_usdt:.2f} is below the spot minimum order of ${_floor:.0f} — nothing transferred")
                return None

            # Step 1: Transfer USDT from futures wallet to spot wallet
            logger.info(f"[BNB_SWAP] Step 1/4: Transferring {amount_usdt} USDT futures → spot")
            await self.spot_exchange.transfer('USDT', amount_usdt, 'future', 'spot')

            # Step 2: Buy BNB on spot using quoteOrderQty (spend exact USDT amount)
            logger.info(f"[BNB_SWAP] Step 2/4: Buying BNB with {amount_usdt} USDT on spot")
            try:
                order = await self.spot_exchange.create_order(
                    'BNB/USDT', 'market', 'buy', None, None,
                    {'quoteOrderQty': round(amount_usdt, 2)}
                )
            except Exception as _buy_err:
                # Sep-7 full-review: the USDT is already ON SPOT — roll it back instead of
                # stranding it silently (sell path got this rollback Aug-24; buy was missed).
                logger.error(f"[BNB_SWAP] Spot buy failed ({_buy_err}) — rolling {amount_usdt} USDT back to futures")
                try:
                    await self.spot_exchange.transfer('USDT', amount_usdt, 'spot', 'future')
                    logger.info(f"[BNB_SWAP] Rollback complete: {amount_usdt} USDT returned to futures")
                except Exception as _rb_err:
                    logger.error(f"[BNB_SWAP] ROLLBACK FAILED ({_rb_err}) — {amount_usdt} USDT STRANDED ON SPOT; manual sweep needed (a later successful buy also sweeps it)")
                return None

            avg_price = float(order.get('average') or order.get('price') or 0)
            cost = float(order.get('cost') or amount_usdt)
            order_id = order.get('id', 'spot_buy')

            # Step 3: Fetch actual spot balances and transfer BNB back to futures
            spot_bal = await self.spot_exchange.fetch_balance()
            actual_bnb = float(spot_bal.get('BNB', {}).get('free', 0))
            if actual_bnb <= 0:
                logger.error("[BNB_SWAP] No BNB on spot after buy. Check order status.")
                return None

            if avg_price <= 0 and actual_bnb > 0:
                avg_price = cost / actual_bnb

            logger.info(f"[BNB_SWAP] Step 3/4: Transferring {actual_bnb} BNB spot → futures")
            await self.spot_exchange.transfer('BNB', actual_bnb, 'spot', 'future')

            # Step 4: Return any leftover USDT (from lot-size rounding) back to futures
            leftover_usdt = float(spot_bal.get('USDT', {}).get('free', 0))
            if leftover_usdt > 0.01:
                logger.info(f"[BNB_SWAP] Step 4/4: Returning {leftover_usdt:.2f} leftover USDT spot → futures")
                await self.spot_exchange.transfer('USDT', leftover_usdt, 'spot', 'future')

            logger.info(f"[BNB_SWAP] Complete: {cost:.2f} USDT → {actual_bnb} BNB @ {avg_price:.2f}")
            return {
                'bnb_amount': actual_bnb,
                'price': avg_price,
                'cost_usdt': cost,
                'order_id': str(order_id)
            }
        except Exception as e:
            logger.error(f"[BNB_SWAP] Failed: {e}. If transfer already happened, check spot wallet for stranded funds.")
            return None

    async def sell_bnb(self, amount_usdt: float) -> Optional[Dict]:
        """Sell BNB for USDT via transfer-to-spot + spot market sell + transfer-back.
        Mirror of buy_bnb (May 25). Spec:
        - Input: amount_usdt = approximate USDT value of BNB to sell.
        - Convert to BNB quantity at current price.
        - Transfer that BNB from futures wallet → spot wallet.
        - Market-sell on BNB/USDT spot pair.
        - Transfer received USDT spot → futures.
        - Return any leftover BNB (lot-size remainder) back to futures.
        """
        try:
            await self.load_markets()
            await self._load_spot_markets()

            # Step 0: Convert USDT amount to BNB units at current price
            bnb_price = await self.get_bnb_price()
            if bnb_price <= 0:
                logger.error("[BNB_SWAP_SELL] Failed: could not get BNB price")
                return None
            bnb_to_sell = round(amount_usdt / bnb_price, 4)
            if bnb_to_sell <= 0:
                logger.error(f"[BNB_SWAP_SELL] Computed BNB qty too small: {bnb_to_sell} at price {bnb_price}")
                return None

            # Aug-24 fix (live -1013 NOTIONAL + stranded funds): check the spot min-notional BEFORE any transfer.
            try:
                _bm = self.spot_exchange.market('BNB/USDT')
                _min_cost = float(((_bm.get('limits') or {}).get('cost') or {}).get('min') or 10.0)
            except Exception:
                _min_cost = 10.0
            if amount_usdt < _min_cost:
                logger.error(f"[BNB_SWAP_SELL] Refused: ${amount_usdt:.2f} is below the spot minimum order of ${_min_cost:.0f} — nothing transferred. Enter the USD value to sell (≥ ${_min_cost:.0f}).")
                return None

            # Sweep any BNB already stranded on spot (e.g. from a previously failed sell) into this sell.
            try:
                _sb = await self.spot_exchange.fetch_balance()
                _stranded = float((_sb.get('BNB') or {}).get('free') or 0)
                if _stranded > 0.0005:
                    logger.info(f"[BNB_SWAP_SELL] Sweeping {_stranded} stranded spot BNB into this sell")
                    bnb_to_sell = round(bnb_to_sell, 4)
            except Exception:
                _stranded = 0.0

            # Step 1: Transfer BNB from futures wallet to spot wallet
            bnb_to_sell = int(bnb_to_sell * 1e8 + 0.5) / 1e8  # review: half-up to 8 dp — a pure floor can land 1e-8 below the 4-dp value while _sell_qty rounds back up over the transferred balance
            logger.info(f"[BNB_SWAP_SELL] Step 1/4: Transferring {bnb_to_sell} BNB futures → spot")
            await self.spot_exchange.transfer('BNB', bnb_to_sell, 'future', 'spot')

            # Step 2: Sell BNB on spot for USDT (market order) — on failure, transfer the BNB BACK (no stranding)
            _sell_qty = round(bnb_to_sell + (_stranded if _stranded > 0.0005 else 0.0), 4)
            logger.info(f"[BNB_SWAP_SELL] Step 2/4: Selling {_sell_qty} BNB on spot")
            try:
                order = await self.spot_exchange.create_order(
                    'BNB/USDT', 'market', 'sell', _sell_qty, None
                )
            except Exception as _sell_err:
                logger.error(f"[BNB_SWAP_SELL] Spot sell failed ({_sell_err}) — transferring {bnb_to_sell} BNB back to futures")
                try:
                    await self.spot_exchange.transfer('BNB', bnb_to_sell, 'spot', 'future')
                    logger.info("[BNB_SWAP_SELL] Rollback transfer completed — no stranded funds")
                except Exception as _rb_err:
                    logger.critical(f"[BNB_SWAP_SELL] ROLLBACK FAILED ({_rb_err}) — {bnb_to_sell} BNB stranded on SPOT; move it back manually")
                return None

            avg_price = float(order.get('average') or order.get('price') or 0)  # Sep-7: 'average': None must not TypeError post-trade
            cost = float(order.get('cost') or 0)  # USDT received
            order_id = order.get('id', 'spot_sell')

            # Step 3: Fetch actual spot balances and transfer USDT back to futures
            spot_bal = await self.spot_exchange.fetch_balance()
            actual_usdt = float(spot_bal.get('USDT', {}).get('free', 0))
            if actual_usdt <= 0:
                logger.error("[BNB_SWAP_SELL] No USDT on spot after sell. Check order status.")
                return None

            if avg_price <= 0 and actual_usdt > 0 and bnb_to_sell > 0:
                avg_price = actual_usdt / bnb_to_sell

            logger.info(f"[BNB_SWAP_SELL] Step 3/4: Transferring {actual_usdt:.2f} USDT spot → futures")
            await self.spot_exchange.transfer('USDT', actual_usdt, 'spot', 'future')

            # Step 4: Return any leftover BNB (lot-size rounding remainder) back to futures
            leftover_bnb = float(spot_bal.get('BNB', {}).get('free', 0))
            if leftover_bnb > 0.0001:
                logger.info(f"[BNB_SWAP_SELL] Step 4/4: Returning {leftover_bnb} leftover BNB spot → futures")
                await self.spot_exchange.transfer('BNB', leftover_bnb, 'spot', 'future')

            logger.info(f"[BNB_SWAP_SELL] Complete: {bnb_to_sell} BNB → {actual_usdt:.2f} USDT @ {avg_price:.2f}")
            return {
                'bnb_amount': bnb_to_sell,
                'price': avg_price,
                'proceeds_usdt': actual_usdt,
                'order_id': str(order_id)
            }
        except Exception as e:
            logger.error(f"[BNB_SWAP_SELL] Failed: {e}. If transfer already happened, check spot wallet for stranded funds.")
            return None

    async def close(self):
        """Close exchange connections"""
        await self.exchange.close()
        await self.public_exchange.close()
        await self.spot_exchange.close()
        if getattr(self, 'research_exchange', None) is not None:
            await self.research_exchange.close()
        if getattr(self, 'display_exchange', None) is not None:
            await self.display_exchange.close()
        if getattr(self, 'recorder_exchange', None) is not None:   # 🧾 (DECISION_LOG 329 review I5)
            await self.recorder_exchange.close()
        if getattr(self, 'flatbase_exchange', None) is not None:   # 🩳 (DECISION_LOG 348)
            await self.flatbase_exchange.close()
        if getattr(self, 'burst_exchange', None) is not None:   # 💥 (DECISION_LOG 619)
            try:
                await self.burst_exchange.close()
            finally:
                self.burst_exchange = None   # (619 review) a later read re-creates it instead of using a closed client
        if getattr(self, 'regime_exchange', None) is not None:   # 📈 (DECISION_LOG 383)
            await self.regime_exchange.close()
        for _xc in ('exh_exchange', 'exh_spot_exchange'):   # 🪫 (DECISION_LOG 578)
            if getattr(self, _xc, None) is not None:
                await getattr(self, _xc).close()
    
    @property
    def _last_balance_payload(self):
        """Last successful get_balance payload if fetched ≤5 s ago, else None (status-poll reuse)."""
        p = getattr(self, '_last_balance_payload_raw', None)
        return p if (p and time.time() - p.get('_ts', 0) <= 5.0) else None

    @_last_balance_payload.setter
    def _last_balance_payload(self, v):
        self._last_balance_payload_raw = v

    async def get_balance_shared(self, max_age_s: float = 0.0) -> Dict:
        """🌡 (DECISION_LOG 814) get_balance for DASHBOARD reads only: calls that overlap share ONE account read (weight 5), and a caller
        that allows it (max_age_s > 0) gets the last good payload while it is younger than that. The money cards ask for the balance twice
        in the same instant (/api/balance + /api/investors, every 5 s). Orders, sizing, NAV writes and share pricing keep get_balance()
        (always a fresh read). A failed read is never kept: only the calls that were already waiting for it see its ok=False."""
        p = getattr(self, '_last_balance_payload_raw', None)
        if p and 0.0 <= time.time() - p.get('_ts', 0) < float(max_age_s):
            return dict(p)
        t = getattr(self, '_balance_shared_task', None)
        if t is None or t.done() or t.get_loop() is not asyncio.get_running_loop():
            t = self._balance_shared_task = asyncio.ensure_future(self.get_balance())
        return dict(await asyncio.shield(t))   # shield: a browser that disconnects never cancels the read another card waits for

    def invalidate_flow_caches(self):
        """Sep-7 review: called by the fund deposit/withdraw endpoints so a just-registered
        flow is visible to the return metrics immediately (not after the 10-min TTL)."""
        self._tx_rows_cache = {}
        self._cap_flow_cache = {}

    async def get_commission_rates(self) -> Dict:
        """Sep-3 (operator): the account's ACTUAL futures fee rates + BNB-discount state.
        /fapi/v1/commissionRate returns the BASE tier rate (BNB discount NOT included);
        /fapi/v1/feeBurn says whether the futures 10% pay-in-BNB discount is switched on.
        Effective rate = base x 0.9 when feeBurn AND BNB fuel exists (caller's job).
        Raises to caller (fail-open there). 1h cache -- rates change at most daily."""
        _now = time.monotonic()
        if self._commission_cache and _now - self._commission_cache[0] < 3600:
            return self._commission_cache[1]
        cr = await self.exchange.fapiPrivateGetCommissionRate({'symbol': 'BTCUSDT'})
        fb = await self.exchange.fapiPrivateGetFeeBurn()
        out = {
            'maker': float(cr.get('makerCommissionRate') or 0),
            'taker': float(cr.get('takerCommissionRate') or 0),
            'fee_burn': str(fb.get('feeBurn')).lower() == 'true',
        }
        if out['maker'] <= 0 or out['taker'] <= 0:
            raise ValueError(f"commissionRate returned non-positive rates: {cr}")
        self._commission_cache = (_now, out)
        return out

    async def get_balance(self) -> Dict:
        """Get account balance"""
        try:
            await self.load_markets()
            balance = await self.exchange.fetch_balance()
            
            usdt_balance = balance.get('USDT', {})
            bnb_balance = balance.get('BNB', {})
            
            # Extract stable Wallet Balance and USDT-only Available Balance
            # from raw Binance response (the CCXT 'free' field is account-wide,
            # which includes BNB value — we want USDT-only).
            usdt_wallet = float(usdt_balance.get('total') or 0)    # (344) `or 0`: ccxt leaves a field None when Binance omits its source
            usdt_free = float(usdt_balance.get('free') or 0)
            # 🏦 (DECISION_LOG 344) Binance's own equity for the USDT asset: marginBalance = walletBalance + unrealizedProfit over
            # EVERY USDT-margined position (bot rows, imported app trades AND untracked ones). ccxt 4.5.x maps 'total' to marginBalance
            # and 'used' to initialMargin, but the raw asset fields are read explicitly so a ccxt mapping change cannot move the card.
            def _num(v, fb):
                """(344 review) None / '' / unparsable / non-finite → fb."""
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    return fb
                return x if math.isfinite(x) else fb
            usdt_unrealized = 0.0
            usdt_margin_balance = usdt_wallet          # no raw USDT asset → ccxt 'total' (= marginBalance on ccxt 4.5.x)
            usdt_initial_margin = _num(usdt_balance.get('used'), 0.0)
            raw_info = balance.get('info', {})
            for asset in raw_info.get('assets', []):
                if asset.get('asset') == 'USDT':
                    usdt_wallet = _num(asset.get('walletBalance'), usdt_wallet)
                    usdt_free = _num(asset.get('maxWithdrawAmount'), usdt_free)
                    usdt_unrealized = _num(asset.get('unrealizedProfit'), 0.0)
                    usdt_margin_balance = _num(asset.get('marginBalance'), usdt_wallet + usdt_unrealized)
                    _pim, _oim = _num(asset.get('positionInitialMargin'), None), _num(asset.get('openOrderInitialMargin'), None)
                    _fb_im = (_pim or 0.0) + (_oim or 0.0) if (_pim is not None or _oim is not None) else usdt_initial_margin
                    usdt_initial_margin = _num(asset.get('initialMargin'), _fb_im)
                    break
            
            # Aug-22: Binance "Margin Ratio" inputs (cross wallet): totalMaintMargin / totalMarginBalance
            # (liquidation at 100%). Surfaced as-is; the dashboard computes the ratio.
            try:
                _maint = float(raw_info.get('totalMaintMargin', 0) or 0)
                _mbal = float(raw_info.get('totalMarginBalance', 0) or 0)
            except Exception:
                _maint, _mbal = 0.0, 0.0
            _payload = {
                'ok': True,
                'usdt_free': usdt_free,
                'usdt_used': float(usdt_balance.get('used') or 0),
                'usdt_total': usdt_wallet,
                'bnb_free': float(bnb_balance.get('free') or 0),
                'bnb_total': float(bnb_balance.get('total') or 0),
                'total_portfolio': float((balance.get('total') or {}).get('USDT') or 0),
                'maint_margin': _maint,
                'margin_balance': _mbal,
                # 🏦 (344) per-USDT-asset (never totalMarginBalance: in Multi-Assets mode that also values BNB, which the card adds
                # separately as bnb_total × price → it would be counted twice)
                'usdt_margin_balance': usdt_margin_balance,
                'usdt_unrealized': usdt_unrealized,
                'usdt_initial_margin': usdt_initial_margin,
            }
            # Aug-22 review: short-lived copy for same-poll consumers (status margin ratio) — 5 s TTL
            self._last_balance_payload = dict(_payload, _ts=time.time())
            return _payload
        except Exception as e:
            logger.error(f"[BINANCE] Error fetching balance: {e}")
            # 'ok': False lets callers distinguish a FAILED fetch from a genuinely
            # empty account — zeros must never be persisted as NAV or used to price
            # share issuance (Jul 2 review C1).
            return {
                'ok': False,
                'usdt_free': 0,
                'usdt_used': 0,
                'usdt_total': 0,
                'bnb_free': 0,
                'bnb_total': 0,
                'total_portfolio': 0,
                'maint_margin': 0,
                'margin_balance': 0,
                'usdt_margin_balance': 0,
                'usdt_unrealized': 0,
                'usdt_initial_margin': 0,
            }
    
    async def get_top_futures_pairs(
        self,
        limit: int = 20,
        new_listing_filter_days: int = 0,
        alpha_subtype_filter_enabled: bool = False,
        coin_underlying_only: bool = False,
    ) -> List[Dict]:
        """Get top USDT-perpetual futures pairs by 24h volume.

        When ``new_listing_filter_days`` > 0, pairs whose Binance onboardDate
        (from exchangeInfo, surfaced via CCXT ``markets[symbol]['info']``) is
        within the last N days are excluded *before* the top-N-by-volume cut.
        This filters out Binance's Seed Tag / Monitoring Tag pairs — low
        liquidity, manipulation-prone, poor fit for 5m-EMA strategy.  See
        CLAUDE.md Apr 17 analysis for the RAVEUSDT blow-up that motivated this.

        When ``alpha_subtype_filter_enabled`` is True, pairs whose Binance
        ``underlyingSubType`` contains "Alpha" are excluded.  This is Binance's
        launchpad / Innovation Zone tier — pairs that carry the "high
        volatility" UI warning regardless of listing age.  Catches pairs like
        LABUSDT and RAVEUSDT proactively before they hit the bot.  See
        CLAUDE.md May 5 entry on Alpha subtype filter.
        """
        try:
            await self._check_ban()
            await self.load_public_markets()

            tickers = None
            for attempt in range(3):
                try:
                    tickers = await self.public_exchange.fetch_tickers()
                    break
                except (RateLimitExceeded, DDoSProtection, ExchangeNotAvailable) as e:
                    self._detect_ban(e)
                    if _ban_until > 0:
                        await self._check_ban()
                        continue
                    wait = (attempt + 1) * 5
                    logger.warning(f"[BINANCE] Rate limited fetching tickers, waiting {wait}s (attempt {attempt + 1}/3): {e}")
                    await asyncio.sleep(wait)
                except Exception as e:
                    if 'Too many requests' in str(e) or '1003' in str(e) or '429' in str(e) or 'banned' in str(e).lower():
                        self._detect_ban(e)
                        if _ban_until > 0:
                            await self._check_ban()
                            continue
                        wait = (attempt + 1) * 5
                        logger.warning(f"[BINANCE] Rate limited fetching tickers, waiting {wait}s (attempt {attempt + 1}/3): {e}")
                        await asyncio.sleep(wait)
                    else:
                        raise

            if tickers is None:
                logger.error("[BINANCE] Failed to fetch tickers after 3 attempts")
                return []

            # Filter USDT perpetual futures and sort by volume
            futures_pairs = []
            for symbol, ticker in tickers.items():
                if symbol.endswith('/USDT:USDT'):  # USDT perpetual futures
                    # Safe conversion with defaults for None values
                    last_price = ticker.get('last')
                    quote_volume = ticker.get('quoteVolume')
                    percentage = ticker.get('percentage')

                    # Skip if no price data
                    if last_price is None:
                        continue

                    futures_pairs.append({
                        'symbol': symbol,
                        'pair': symbol.replace('/USDT:USDT', 'USDT'),
                        'price': float(last_price) if last_price is not None else 0.0,
                        'volume_24h': float(quote_volume) if quote_volume is not None else 0.0,
                        'change_24h': float(percentage) if percentage is not None else 0.0,
                        # 🔥 Oct-3: 24 h low→high swing (%) — FRENZY's shortlist also admits pairs that dumped then pumped back (MOVR: change −0.6 %, range 28 %)
                        'range_24h': _range_24h_pct(ticker.get('high'), ticker.get('low'))
                    })

            # New-listing filter: drop pairs listed within the last N days,
            # based on Binance's onboardDate in market metadata.  Applied
            # BEFORE the top-N-by-volume cut so "top 50" stays "top 50 of
            # eligible pairs."  Fails open: pairs without a parseable
            # onboardDate are kept (conservative — don't accidentally block
            # established pairs due to missing metadata).
            # Jul 14: crypto-only universe — allowlist Binance `underlyingType == "COIN"`.
            # ONE condition excludes tokenized stocks (MU/INTC/SPY/NVDA...), commodities
            # (NATGAS/COPPER/XPT), indexes and leveraged ETFs — 132+ EQUITY/TradFi perps —
            # BEFORE the top-N cut. Signals are calibrated to crypto microstructure; equity
            # perps trade synthetically while the underlying market is closed (MU 07-14 short,
            # our first-ever equity trade, fired at 03:26 UTC). Fail-open: missing/unknown
            # underlyingType keeps the pair (never drop an established crypto on a metadata gap).
            if coin_underlying_only:
                _cu_mkts = self.public_exchange.markets or {}
                _cu_before = len(futures_pairs)
                _cu_kept, _cu_dropped = [], []
                for p in futures_pairs:
                    _ut = (((_cu_mkts.get(p['symbol'], {}) or {}).get('info', {}) or {}).get('underlyingType'))
                    if _ut is None or _ut == 'COIN':
                        _cu_kept.append(p)
                    else:
                        _cu_dropped.append(p['pair'])
                futures_pairs = _cu_kept
                if _cu_dropped:
                    _cu_prev = ', '.join(sorted(_cu_dropped)[:8])
                    _cu_extra = f" +{len(_cu_dropped) - 8} more" if len(_cu_dropped) > 8 else ""
                    logger.info(
                        f"[BINANCE] Crypto-only filter: excluded {len(_cu_dropped)}/{_cu_before} "
                        f"non-COIN perps ({_cu_prev}{_cu_extra})"
                    )

            # Jul 13: stamp listing age (days since Binance onboardDate) on EVERY pair —
            # threaded scan→order as entry_pair_age_days (read gate for the 180→90-day
            # new-listing step-down). None when metadata is missing (fail-open, like the filter).
            import time as _time
            _now_ms = _time.time() * 1000
            _age_mkts = self.public_exchange.markets or {}
            for p in futures_pairs:
                try:
                    _ob = ((_age_mkts.get(p['symbol'], {}) or {}).get('info', {}) or {}).get('onboardDate')
                    p['age_days'] = round((_now_ms - int(_ob)) / 86400000.0, 1) if _ob is not None else None
                except (ValueError, TypeError):
                    p['age_days'] = None

            if new_listing_filter_days > 0:
                cutoff_ms = int((_time.time() - new_listing_filter_days * 86400) * 1000)
                markets = self.public_exchange.markets or {}
                before_count = len(futures_pairs)
                filtered_pairs = []
                filtered_out_names = []
                for p in futures_pairs:
                    market = markets.get(p['symbol'], {})
                    info = market.get('info', {}) if isinstance(market, dict) else {}
                    onboard_raw = info.get('onboardDate')
                    if onboard_raw is None:
                        # No metadata -> keep (fail open)
                        filtered_pairs.append(p)
                        continue
                    try:
                        onboard_ms = int(onboard_raw)
                    except (ValueError, TypeError):
                        filtered_pairs.append(p)
                        continue
                    if onboard_ms >= cutoff_ms:
                        # Listed within the filter window -> skip
                        filtered_out_names.append(p['pair'])
                    else:
                        filtered_pairs.append(p)
                futures_pairs = filtered_pairs
                if filtered_out_names:
                    _preview = ', '.join(sorted(filtered_out_names)[:8])
                    _extra = f" +{len(filtered_out_names) - 8} more" if len(filtered_out_names) > 8 else ""
                    logger.info(
                        f"[BINANCE] New-listing filter ({new_listing_filter_days}d): "
                        f"excluded {len(filtered_out_names)}/{before_count} pairs "
                        f"({_preview}{_extra})"
                    )

            # Alpha-subtype filter (May 5, 2026): drop pairs whose Binance
            # `underlyingSubType` contains "Alpha".  This is the launchpad /
            # Innovation Zone tier — pairs flagged with the "high volatility"
            # UI warning, elevated triggerProtect (0.15 vs 0.05 for liquid
            # pairs), and historically the "never-positive + emergency-SL"
            # failure pattern.  Runs alongside the new-listing filter; together
            # they catch different failure modes.  Fails open when subtype
            # metadata is missing.
            if alpha_subtype_filter_enabled:
                markets = self.public_exchange.markets or {}
                before_count_alpha = len(futures_pairs)
                kept_pairs = []
                alpha_excluded = []
                for p in futures_pairs:
                    market = markets.get(p['symbol'], {})
                    info = market.get('info', {}) if isinstance(market, dict) else {}
                    subtype = info.get('underlyingSubType')
                    # Be defensive: subtype may be a list, a string, or None.
                    is_alpha = False
                    if isinstance(subtype, list):
                        is_alpha = any(s == "Alpha" for s in subtype)
                    elif isinstance(subtype, str):
                        is_alpha = subtype == "Alpha"
                    if is_alpha:
                        alpha_excluded.append(p['pair'])
                    else:
                        kept_pairs.append(p)
                futures_pairs = kept_pairs
                if alpha_excluded:
                    _preview = ', '.join(sorted(alpha_excluded)[:8])
                    _extra = f" +{len(alpha_excluded) - 8} more" if len(alpha_excluded) > 8 else ""
                    logger.info(
                        f"[BINANCE] Alpha-subtype filter: "
                        f"excluded {len(alpha_excluded)}/{before_count_alpha} pairs "
                        f"({_preview}{_extra})"
                    )

            # Sort by volume descending
            futures_pairs.sort(key=lambda x: x['volume_24h'], reverse=True)

            return futures_pairs[:limit]
        except Exception as e:
            self._detect_ban(e)
            logger.error(f"[BINANCE] Error fetching top pairs: {e}", exc_info=True)
            return []
    
    async def get_ohlcv(self, symbol: str, timeframe: str = '5m', limit: int = 100) -> List:
        """Get OHLCV data for indicator calculation"""
        try:
            await self._check_ban()
            await self.load_public_markets()
        except Exception as e:
            self._detect_ban(e)
            logger.error(f"[BINANCE] Error initializing for OHLCV {symbol}: {e}")
            return []
        for attempt in range(3):
            try:
                if limit and int(limit) > OHLCV_CCXT_CAP:
                    # 🔧 Oct-6 (DECISION_LOG 230): ccxt ≥ 4.5.40 caps fetch_ohlcv at 1000 bars although Binance futures serves up to 1500, so
                    # the live FRENZY window was 999 closed bars while every study used 1499 (a spike > ~58 h old dropped out of "verified").
                    # Read the raw endpoint directly — same rows ([open ms, o, h, l, c, v]), independent of the installed ccxt version.
                    raw = await self.public_exchange.fapiPublicGetKlines({
                        'symbol': self.public_exchange.market(symbol)['id'], 'interval': timeframe, 'limit': min(int(limit), 1500)})
                    return [[int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])] for r in raw or []]
                ohlcv = await self.public_exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
                return ohlcv
            except (RateLimitExceeded, DDoSProtection, ExchangeNotAvailable) as e:
                self._detect_ban(e)
                if _ban_until > 0:
                    await self._check_ban()
                    continue
                wait = (attempt + 1) * 5
                logger.warning(f"[BINANCE] Rate limited fetching OHLCV for {symbol}, waiting {wait}s (attempt {attempt + 1}/3): {e}")
                await asyncio.sleep(wait)
            except Exception as e:
                if 'Too many requests' in str(e) or '1003' in str(e) or '429' in str(e) or 'banned' in str(e).lower():
                    self._detect_ban(e)
                    if _ban_until > 0:
                        await self._check_ban()
                        continue
                    wait = (attempt + 1) * 5
                    logger.warning(f"[BINANCE] Rate limited fetching OHLCV for {symbol}, waiting {wait}s (attempt {attempt + 1}/3): {e}")
                    await asyncio.sleep(wait)
                else:
                    logger.error(f"[BINANCE] Error fetching OHLCV for {symbol}: {e}")
                    return []
        logger.error(f"[BINANCE] Failed to fetch OHLCV for {symbol} after 3 attempts")
        return []
    
    async def get_ohlcv_until(self, pair_id: str, timeframe: str, end_ms: int, limit: int = 1500) -> Optional[List]:
        """🩳 (DECISION_LOG 348) the `limit` (≤ 1500) bars of `timeframe` whose OPEN is ≤ end_ms, oldest first — the PUBLIC /fapi/v1/klines
        with endTime (weight 10 at limit > 1000) on the FLATBASE client: its OWN lazily-created public ccxt client and throttle, so the
        14-day history reads never queue in front of the scan / FRENZY / order reads. pair_id = the exchange id ('ABCUSDT'; no markets load).
        The used weight of the last response is kept in self.flatbase_used_weight (X-MBX-USED-WEIGHT-1M). → None on any failure or during a
        ban / cooldown (never sleeps it out; the caller fails closed and retries later), [] when the exchange has no bar there. Never raises."""
        try:
            if _ban_until > time.time():
                return None
            if self.flatbase_exchange is None:
                self.flatbase_exchange = ccxt.binanceusdm({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
            raw = await self.flatbase_exchange.fapiPublicGetKlines({
                'symbol': str(pair_id).replace('/USDT:USDT', 'USDT').replace('/', ''), 'interval': timeframe,
                'endTime': int(end_ms), 'limit': max(1, min(int(limit), 1500))})
            try:
                _h = getattr(self.flatbase_exchange, 'last_response_headers', None) or {}
                _w = next((v for k, v in _h.items() if str(k).lower() == 'x-mbx-used-weight-1m'), None)
                self.flatbase_used_weight = int(_w) if _w is not None else self.flatbase_used_weight
            except (TypeError, ValueError, AttributeError):
                pass
            return [[int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])] for r in raw or []]
        except Exception as e:
            self._detect_ban(e)
            if isinstance(e, (RateLimitExceeded, DDoSProtection)) or any(x in str(e) for x in ('429', '418', '-1003', 'Too many requests')):
                self.flatbase_limited_until = time.time() + 60.0   # the reader defers (no attempt spent) for a minute
            logger.warning(f"[BINANCE] FLATBASE klines until {end_ms} for {pair_id} ({timeframe}) failed: {str(e)[:120]}")
            return None

    BURST_WEIGHT_STOP = 1500   # 💥 (DECISION_LOG 619 review) IP used weight (1 min) at / above which the burst reads stand down to the next minute (= REGIME_WEIGHT_STOP)
    BURST_LIMIT_BACKOFF_S = 60.0   # a 429 / 418 / -1003 on the burst client → no burst read for this long

    def burst_limited(self) -> bool:
        """💥 (DECISION_LOG 619) True = no burst read now: an ACTIVE IP ban (_ban_until in the future — the EXH helpers' check) or the burst
        client's own back-off (a rate-limit answer, or the IP used weight ≥ BURST_WEIGHT_STOP until the next minute boundary). Never raises."""
        try:
            now = time.time()
            return _ban_until > now or now < float(self.burst_limited_until or 0.0)
        except Exception:
            return True

    def _burst_after_ok(self) -> None:
        """💥 (619 review) read X-MBX-USED-WEIGHT-1M of the last burst answer; ≥ BURST_WEIGHT_STOP → stand down until the next minute boundary
        (Binance's 1-minute weight window resets there). Never raises."""
        try:
            _h = getattr(self.burst_exchange, 'last_response_headers', None) or {}
            _w = next((v for k, v in dict(_h).items() if str(k).lower() == 'x-mbx-used-weight-1m'), None)
            if _w is None:
                return
            self.burst_used_weight = int(float(_w))
            if self.burst_used_weight >= self.BURST_WEIGHT_STOP:
                now = time.time()
                self.burst_limited_until = max(float(self.burst_limited_until or 0.0), (math.floor(now / 60.0) + 1) * 60.0)
                logger.warning(f"[BINANCE] burst 1m reads paused to the next minute — IP used weight {self.burst_used_weight}")
        except (TypeError, ValueError, AttributeError):
            pass

    async def get_klines_1m_recent(self, pair_id: str, limit: int = 90) -> Optional[List]:
        """💥 (DECISION_LOG 619) the newest `limit` (1 … 99 → weight 1) 1m klines of a pair, oldest first, incl. the forming bar — the PUBLIC
        /fapi/v1/klines on the burst client: its OWN lazily-created public ccxt client and throttle, so these reads never queue in front of
        the scan / FRENZY / order reads. pair_id = 'ABCUSDT' (or 'ABC/USDT:USDT'; no markets load). → [[open_ms, o, h, l, c, v], …] as
        Binance returns them, or None on any failure, during an active ban or the burst back-off (never sleeps it out: the caller fails
        open). Never raises (a cancellation propagates)."""
        try:
            if self.burst_limited():
                return None
            if self.burst_exchange is None:
                self.burst_exchange = ccxt.binanceusdm({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
            raw = await self.burst_exchange.fapiPublicGetKlines({
                'symbol': str(pair_id).replace('/USDT:USDT', 'USDT').replace('/', ''), 'interval': '1m',
                'limit': max(1, min(int(limit), 99))})
            self._burst_after_ok()
            return [[int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])] for r in raw or []]
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._detect_ban(e)
            if isinstance(e, (RateLimitExceeded, DDoSProtection)) or any(x in str(e) for x in ('429', '418', '-1003', 'Too many requests')):
                self.burst_limited_until = max(float(self.burst_limited_until or 0.0), time.time() + self.BURST_LIMIT_BACKOFF_S)
            logger.warning(f"[BINANCE] burst 1m klines for {pair_id} failed: {str(e)[:120]}")
            return None

    @staticmethod
    def premium_5m_closed_from_rows(rows, decision_ms) -> Optional[float]:
        """🫧 (DECISION_LOG 804) the pure picker: the newest premiumIndexKlines 5m row [open_ms, o, h, l, c, …] that CLOSED before the decision
        minute (open_ms + 300 000 ≤ floor(decision_ms / 60 000) × 60 000 — the forming bar is ignored) → its close × 100 (%), else None
        (no closed row / unreadable / non-finite). The HT_PREMIUM_2026-12-21 P0 definition. Never raises."""
        try:
            m0 = (int(decision_ms) // 60_000) * 60_000
            best_ot, best = None, None
            for r in rows or []:
                try:
                    ot, c = int(r[0]), float(r[4])
                except (TypeError, ValueError, IndexError):
                    continue
                if ot + 300_000 <= m0 and math.isfinite(c) and (best_ot is None or ot > best_ot):
                    best_ot, best = ot, c * 100.0
            return best
        except Exception:
            return None

    async def get_premium_5m_closed(self, pair_id: str, decision_ms: int) -> Optional[float]:
        """🫧 (DECISION_LOG 804) WILLY_HT_PREMIUM_GAP — the futures-vs-spot PREMIUM INDEX (%) of the last 5m bar CLOSED before the decision
        minute: GET /fapi/v1/premiumIndexKlines interval 5m limit 3 (weight 1) on the burst client (its own public ccxt client, the same
        ban / back-off / used-weight guards as get_klines_1m_recent). → close × 100 of the newest closed bar, or None on any failure, an
        active ban or the burst back-off (the caller fails OPEN). Never raises (a cancellation propagates)."""
        try:
            if self.burst_limited():
                return None
            if self.burst_exchange is None:
                self.burst_exchange = ccxt.binanceusdm({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
            raw = await self.burst_exchange.fapiPublicGetPremiumIndexKlines({
                'symbol': str(pair_id).replace('/USDT:USDT', 'USDT').replace('/', ''), 'interval': '5m', 'limit': 3})
            self._burst_after_ok()
            return self.premium_5m_closed_from_rows(raw, decision_ms)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._detect_ban(e)
            if isinstance(e, (RateLimitExceeded, DDoSProtection)) or any(x in str(e) for x in ('429', '418', '-1003', 'Too many requests')):
                self.burst_limited_until = max(float(self.burst_limited_until or 0.0), time.time() + self.BURST_LIMIT_BACKOFF_S)
            logger.warning(f"[BINANCE] premium 5m klines for {pair_id} failed: {str(e)[:120]}")
            return None

    async def get_klines_1h_burst(self, pair_id: str, limit: int, end_ms: int) -> Optional[List]:
        """🌫 (DECISION_LOG 850) WILLY_HT_FLAT_QUIET — `limit` 1h klines opened ≤ end_ms (weight 1 below 100 bars, 2 below 500) on the burst
        client (the guards of get_klines_1m_recent). None on any failure / ban / back-off (the caller fails OPEN). Never raises (a cancellation
        propagates)."""
        try:
            if self.burst_limited():
                return None
            if self.burst_exchange is None:
                self.burst_exchange = ccxt.binanceusdm({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
            raw = await self.burst_exchange.fapiPublicGetKlines({
                'symbol': str(pair_id).replace('/USDT:USDT', 'USDT').replace('/', ''), 'interval': '1h',
                'limit': max(1, min(int(limit), 499)), 'endTime': int(end_ms)})
            self._burst_after_ok()
            return list(raw or [])
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._detect_ban(e)
            if isinstance(e, (RateLimitExceeded, DDoSProtection)) or any(x in str(e) for x in ('429', '418', '-1003', 'Too many requests')):
                self.burst_limited_until = max(float(self.burst_limited_until or 0.0), time.time() + self.BURST_LIMIT_BACKOFF_S)
            logger.warning(f"[BINANCE] burst 1h klines for {pair_id} failed: {str(e)[:120]}")
            return None

    def _exh_note(self, cl, spot: bool) -> None:
        try:
            _h = getattr(cl, 'last_response_headers', None) or {}
            _w = next((v for k, v in _h.items() if str(k).lower() == 'x-mbx-used-weight-1m'), None)
            if _w is not None:
                if spot:
                    self.exh_spot_used_weight = int(_w)
                else:
                    self.exh_used_weight = int(_w)
        except (TypeError, ValueError, AttributeError):
            pass

    def _exh_error(self, e, what) -> None:
        self._detect_ban(e)
        if isinstance(e, (RateLimitExceeded, DDoSProtection)) or any(x in str(e) for x in ('429', '418', '-1003', 'Too many requests')):
            self.exh_limited_until = time.time() + 120.0   # both EXH clients stand down for 2 min (the signal fails closed)
        logger.warning(f"[BINANCE] EXHAUSTION {what} failed: {str(e)[:120]}")

    async def fetch_exh_klines(self, pair_id: str, interval: str, limit: int, end_ms: Optional[int] = None, spot: bool = False) -> Optional[List]:
        """🪫 (DECISION_LOG 578) RAW public klines (open ms, o, h, l, c, v, close ms, QUOTE VOLUME, …) for pair_id ('ABCUSDT') — the perp
        /fapi/v1/klines (weight 10 at limit > 1000) or, spot=True, the spot /api/v3/klines (weight 2) — the `limit` bars opened ≤ end_ms
        (or the newest). Own lazily-created public clients and throttles (never the scan / FRENZY / order clients). None on any error,
        during a ban or the EXH back-off (never sleeps, never raises): the caller fails closed."""
        try:
            if _ban_until > time.time() or time.time() < float(self.exh_limited_until or 0.0):
                return None
            sym = str(pair_id).replace('/USDT:USDT', 'USDT').replace('/', '')
            params = {'symbol': sym, 'interval': interval, 'limit': max(1, min(int(limit), 1000 if spot else 1500))}
            if end_ms is not None:
                params['endTime'] = int(end_ms)
            if spot:
                if self.exh_spot_exchange is None:
                    self.exh_spot_exchange = ccxt.binance({'enableRateLimit': True})
                raw = await self.exh_spot_exchange.publicGetKlines(params)
                self._exh_note(self.exh_spot_exchange, True)
            else:
                if self.exh_exchange is None:
                    self.exh_exchange = ccxt.binanceusdm({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
                raw = await self.exh_exchange.fapiPublicGetKlines(params)
                self._exh_note(self.exh_exchange, False)
            return list(raw or [])
        except Exception as e:
            self._exh_error(e, f"klines {pair_id} {interval}{' spot' if spot else ''}")
            return None

    async def fetch_exh_open_interest(self, pair_id: str, end_ms: int, limit: int = 12) -> Optional[List]:
        """🧯 (DECISION_LOG 582) the 5m open-interest history (GET /futures/data/openInterestHist, period 5m, endTime = end_ms) on the EXH perp
        client — rows {'symbol', 'sumOpenInterest', 'sumOpenInterestValue', 'timestamp' (= the snapshot time; DL 614)}. A data endpoint: weight 0 against
        the 1-min IP budget, its own 1,000 requests / 5 min cap — one call per EXHAUSTION signal the rule already passed. None on any error /
        ban / the EXH back-off (never sleeps, never raises): the caller fails OPEN (the EXH_SSC_OIVOL filter is skipped, counted)."""
        try:
            if _ban_until > time.time() or time.time() < float(self.exh_limited_until or 0.0) or time.time() < float(self.exh_oi_limited_until or 0.0):
                return None
            if self.exh_exchange is None:
                self.exh_exchange = ccxt.binanceusdm({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
            sym = str(pair_id).replace('/USDT:USDT', 'USDT').replace('/', '')
            raw = await self.exh_exchange.fapiDataGetOpenInterestHist({'symbol': sym, 'period': '5m', 'endTime': int(end_ms),
                                                                        'limit': max(1, min(int(limit), 500))})
            return list(raw or [])
        except Exception as e:
            # (582 review) a 429 on this DATA endpoint has its own cap → only the OI read backs off (the filter fails OPEN); the kline clients
            # keep working. A 418 / ban still goes through the shared EXH handler.
            if '418' in str(e) or '-1003' in str(e):
                self._exh_error(e, f"openInterestHist {pair_id}")
            else:
                self._detect_ban(e)
                if isinstance(e, (RateLimitExceeded, DDoSProtection)) or '429' in str(e) or 'Too many requests' in str(e):
                    self.exh_oi_limited_until = time.time() + 120.0
                logger.warning(f"[BINANCE] EXHAUSTION openInterestHist {pair_id} failed: {str(e)[:120]}")
            return None

    async def fetch_exh_global_ls_ratio(self, pair_id: str, end_ms: int, limit: int = 30) -> Optional[List]:
        """🚫🔭 (DECISION_LOG 727) the 5m GLOBAL long/short ACCOUNT ratio history (GET /futures/data/globalLongShortAccountRatio, period 5m,
        endTime = end_ms) on the EXH perp client — rows {'symbol', 'longShortRatio', 'longAccount', 'shortAccount', 'timestamp'}. A data
        endpoint: weight 0 against the 1-min IP budget, its own 1,000 requests / 5 min IP cap; its OWN back-off (exh_gla_limited_until: 429 →
        2 min, 418 / -1003 → 10 min) — never the EXH limiter, so a throttle here never stops the EXH klines / OI / DISTRIBUTION reads. One call per NOSPOT_SHORT signal that passed every kline gate. None on any error /
        ban / back-off (never sleeps, never raises): the caller fails CLOSED (NOSPOT_NO_DATA)."""
        try:
            if _ban_until > time.time() or time.time() < float(self.exh_limited_until or 0.0) or time.time() < float(self.exh_gla_limited_until or 0.0):
                return None
            if self.exh_exchange is None:
                self.exh_exchange = ccxt.binanceusdm({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
            sym = str(pair_id).replace('/USDT:USDT', 'USDT').replace('/', '')
            raw = await self.exh_exchange.fapiDataGetGlobalLongShortAccountRatio({'symbol': sym, 'period': '5m', 'endTime': int(end_ms),
                                                                                   'limit': max(1, min(int(limit), 500))})
            return list(raw or [])
        except Exception as e:
            # (727 review) its OWN limiter for every throttle answer — a 418 / -1003 here never stops EXH's reads (exh_limited_until untouched);
            # the global ban detector still sees it (an IP ban is IP-wide)
            self._detect_ban(e)
            if '418' in str(e) or '-1003' in str(e):
                self.exh_gla_limited_until = time.time() + 600.0
            elif isinstance(e, (RateLimitExceeded, DDoSProtection)) or '429' in str(e) or 'Too many requests' in str(e):
                self.exh_gla_limited_until = time.time() + 120.0
            logger.warning(f"[BINANCE] NOSPOT globalLongShortAccountRatio {pair_id} failed: {str(e)[:120]}")
            return None

    async def fetch_exh_top_pos_ratio(self, pair_id: str, end_ms: int, limit: int = 60) -> Optional[List]:
        """📉 (DECISION_LOG 586) the 5m TOP-TRADER POSITION long/short ratio history (GET /futures/data/topLongShortPositionRatio, period 5m,
        endTime = end_ms) on the EXH perp client — rows {'symbol', 'longShortRatio', 'longAccount', 'shortAccount', 'timestamp' (= the snapshot
        time, DL 614 — the vision files label rows 5 min early 2024-05 … 2026-11-15; API rounded to 4 decimals)}. A data endpoint:
        weight 0 against the 1-min IP budget, its own 1,000 requests / 5 min IP cap; its OWN back-off (exh_pos_limited_until, review I6) — a 429 here never stops the EXH OI read — one call per DISTRIBUTION
        signal (a red VSW candle on a tracked coin). None on any error / ban / back-off (never sleeps, never raises): the caller fails CLOSED."""
        try:
            if _ban_until > time.time() or time.time() < float(self.exh_limited_until or 0.0) or time.time() < float(self.exh_pos_limited_until or 0.0):
                return None
            if self.exh_exchange is None:
                self.exh_exchange = ccxt.binanceusdm({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
            sym = str(pair_id).replace('/USDT:USDT', 'USDT').replace('/', '')
            raw = await self.exh_exchange.fapiDataGetTopLongShortPositionRatio({'symbol': sym, 'period': '5m', 'endTime': int(end_ms),
                                                                                 'limit': max(1, min(int(limit), 500))})
            return list(raw or [])
        except Exception as e:
            if '418' in str(e) or '-1003' in str(e):
                self._exh_error(e, f"topLongShortPositionRatio {pair_id}")
            else:
                self._detect_ban(e)
                if isinstance(e, (RateLimitExceeded, DDoSProtection)) or '429' in str(e) or 'Too many requests' in str(e):
                    self.exh_pos_limited_until = time.time() + 120.0
                logger.warning(f"[BINANCE] DISTRIBUTION topLongShortPositionRatio {pair_id} failed: {str(e)[:120]}")
            return None

    async def fetch_exh_top_acct_ratio(self, pair_id: str, end_ms: int, limit: int = 24) -> Optional[List]:
        """🐂 (DECISION_LOG 865) the 5m TOP-TRADER ACCOUNT long/short ratio history (GET /futures/data/topLongShortAccountRatio) on the EXH perp
        client — rows {'longShortRatio', 'timestamp' (= the snapshot time)}. A data endpoint (weight 0, its own 1,000 / 5 min IP cap) with its OWN
        back-off; one call per EXHAUSTION signal that reaches EXH_RALLY during a BTC rally. None on any error / ban / back-off (never sleeps, never
        raises): the caller fails OPEN."""
        try:
            if time.time() < max(_ban_until, float(self.exh_limited_until or 0.0), float(self.exh_acct_limited_until or 0.0)):
                return None
            if self.exh_exchange is None:
                self.exh_exchange = ccxt.binanceusdm({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
            sym = str(pair_id).replace('/USDT:USDT', 'USDT').replace('/', '')
            return list(await self.exh_exchange.fapiDataGetTopLongShortAccountRatio({'symbol': sym, 'period': '5m', 'endTime': int(end_ms),
                                                                                      'limit': max(1, min(int(limit), 500))}) or [])
        except Exception as e:
            _lim = '429' in str(e) or 'Too many requests' in str(e)   # this endpoint's own cap: never stops the shared EXH reads, whatever the body says
            if '418' in str(e) or 'banned' in str(e) or ('-1003' in str(e) and not _lim):
                self._exh_error(e, f"topLongShortAccountRatio {pair_id}")
            else:
                self._detect_ban(e)
                if _lim or isinstance(e, (RateLimitExceeded, DDoSProtection)):
                    self.exh_acct_limited_until = time.time() + 120.0
                logger.warning(f"[BINANCE] EXHAUSTION topLongShortAccountRatio {pair_id} failed: {str(e)[:120]}")
            return None

    async def fetch_exh_spot_symbols(self) -> Optional[set]:
        """🪫 (DECISION_LOG 578) the symbols with a TRADING Binance SPOT market quoted in USDT (spot /api/v3/exchangeInfo, weight 20) — the
        caller caches it for hours. None on any error / ban / back-off (the caller fails closed: no spot market known → no trade)."""
        try:
            if _ban_until > time.time() or time.time() < float(self.exh_limited_until or 0.0):
                return None
            if self.exh_spot_exchange is None:
                self.exh_spot_exchange = ccxt.binance({'enableRateLimit': True})
            info = await self.exh_spot_exchange.publicGetExchangeInfo()
            self._exh_note(self.exh_spot_exchange, True)
            out = {str(x.get('symbol')) for x in (info or {}).get('symbols') or []
                   if x.get('status') == 'TRADING' and str(x.get('quoteAsset')) == 'USDT'}
            return out or None
        except Exception as e:
            self._exh_error(e, "spot exchangeInfo")
            return None

    REGIME_LIMIT_BACKOFF_S = 120.0   # 📈 (383 review) minimum back-off after a rate-limit answer (or Retry-After, whichever is longer)
    REGIME_WEIGHT_STOP = 1500        # IP used weight (1 min) above which the regime reads stand down (the trading / scan clients keep the room)
    REGIME_WEIGHT_PAUSE_S = 30.0

    def _regime_client(self):
        """📈 (DECISION_LOG 383) the alt-correlation stamp's OWN public client + throttle (never queued in front of the scan / FRENZY / order reads)."""
        if self.regime_exchange is None:
            self.regime_exchange = ccxt.binanceusdm({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
        return self.regime_exchange

    def regime_limited(self) -> bool:
        """📈 (383 review) True = no regime read now: an IP ban is recorded (_ban_until > 0 — stays set until the main client's
        POST_BAN_COOLDOWN clears it) or the regime client is in its own back-off window. Never raises."""
        try:
            return _ban_until > 0 or time.time() < float(self.regime_limited_until or 0.0)
        except Exception:
            return True

    def _regime_headers(self):
        try:
            return dict(getattr(self.regime_exchange, 'last_response_headers', None) or {})
        except Exception:
            return {}

    def _regime_after_ok(self) -> None:
        """read X-MBX-USED-WEIGHT-1M of the last response; above REGIME_WEIGHT_STOP → a short back-off (the rest of this bar is skipped)."""
        try:
            h = self._regime_headers()
            w = next((v for k, v in h.items() if str(k).lower() == 'x-mbx-used-weight-1m'), None)
            if w is not None:
                self.regime_used_weight = int(w)
                if self.regime_used_weight > self.REGIME_WEIGHT_STOP:
                    self.regime_limited_until = max(float(self.regime_limited_until or 0.0), time.time() + self.REGIME_WEIGHT_PAUSE_S)
                    logger.warning(f"[BINANCE] regime reads paused {self.REGIME_WEIGHT_PAUSE_S:.0f}s — IP used weight {self.regime_used_weight}")
        except (TypeError, ValueError):
            pass

    def _regime_on_error(self, e) -> None:
        """a rate-limit answer → back off max(Retry-After, REGIME_LIMIT_BACKOFF_S); a ban is recorded for the whole bot (_detect_ban)."""
        self._detect_ban(e)
        txt = str(e)
        if isinstance(e, (RateLimitExceeded, DDoSProtection)) or any(x in txt for x in ('429', '418', '-1003', 'Too many requests')):
            ra = 0.0
            try:
                h = self._regime_headers()
                v = next((v for k, v in h.items() if str(k).lower() == 'retry-after'), None)
                ra = float(v) if v is not None else 0.0
            except (TypeError, ValueError):
                ra = 0.0
            self.regime_limited_until = max(float(self.regime_limited_until or 0.0), time.time() + max(ra, self.REGIME_LIMIT_BACKOFF_S))
            logger.warning(f"[BINANCE] regime reads backing off {max(ra, self.REGIME_LIMIT_BACKOFF_S):.0f}s after a rate-limit answer: {txt[:100]}")

    async def fetch_regime_klines(self, pair_id: str, interval: str = '5m', limit: int = 290, end_ms: Optional[int] = None) -> Optional[List]:
        """📈 (DECISION_LOG 383) RAW public /fapi/v1/klines rows (open ms, o, h, l, c, v, close ms, quote volume, …) for pair_id ('ABCUSDT'),
        newest `limit` bars incl. the forming one — or, with end_ms (🩹 DECISION_LOG 443 stamp repair), the `limit` bars opened ≤ end_ms.
        Weight 2 at limit 100–499. None on any error, during a ban or the regime back-off (never raises, never sleeps)."""
        if self.regime_limited():
            return None
        try:
            params = {'symbol': str(pair_id).replace('/USDT:USDT', 'USDT').replace('/', ''), 'interval': interval, 'limit': max(1, min(int(limit), 499))}
            if end_ms is not None:
                params['endTime'] = int(end_ms)
            raw = await self._regime_client().fapiPublicGetKlines(params)
            self._regime_after_ok()
            return list(raw or [])
        except Exception as e:
            self._regime_on_error(e)
            logger.debug(f"[BINANCE] regime klines {pair_id} {interval} failed: {str(e)[:120]}")
            return None

    async def fetch_regime_universe_inputs(self) -> Optional[Tuple[Dict[str, float], Dict[str, int]]]:
        """📈 (DECISION_LOG 383) once per UTC day: ({symbol: rolling 24 h quote volume} of every USDT PERPETUAL (ticker/24hr, weight 40),
        {symbol: onboardDate ms} (exchangeInfo, weight 1)). None on any error / ban / back-off (never raises)."""
        if self.regime_limited():
            return None
        try:
            cl = self._regime_client()
            info = await cl.fapiPublicGetExchangeInfo()
            self._regime_after_ok()
            if self.regime_limited():
                return None
            perp, listed = set(), {}
            for s in (info or {}).get('symbols') or []:
                sym = str(s.get('symbol') or '')
                if sym.endswith('USDT') and s.get('contractType') == 'PERPETUAL' and s.get('status') in ('TRADING', 'SETTLING'):
                    perp.add(sym)
                    try:
                        listed[sym] = int(s.get('onboardDate') or 0) or None
                    except (TypeError, ValueError):
                        listed[sym] = None
            tick = await cl.fapiPublicGetTicker24hr()
            self._regime_after_ok()
            vols = {}
            for t in tick or []:
                sym = str(t.get('symbol') or '')
                if sym in perp:
                    try:
                        vols[sym] = float(t.get('quoteVolume') or 0)
                    except (TypeError, ValueError):
                        continue
            return (vols, listed) if vols else None
        except Exception as e:
            self._regime_on_error(e)
            logger.warning(f"[BINANCE] regime universe read failed: {str(e)[:120]}")
            return None

    def ip_used_weight_1m(self) -> Optional[int]:
        """🌡 (DECISION_LOG 489) the highest X-MBX-USED-WEIGHT-1M (an IP-wide counter) among the last answers of the trading, public and regime
        clients — the shared budget the observe-only Market-hot reads defer to. None when no client has a header yet. Never raises."""
        best = None
        _now_ms = time.time() * 1000
        for cl in (getattr(self, 'exchange', None), getattr(self, 'public_exchange', None), getattr(self, 'regime_exchange', None),
                   getattr(self, 'burst_exchange', None)):   # 💥 (619 review) the burst client's answers carry the same IP-wide counter
            try:
                _last = getattr(cl, 'lastRestRequestTimestamp', None)
                if _last and _now_ms - float(_last) > 60_000:
                    continue                                 # (489 safety review) a stale header from a quiet client never blocks the tracker
                for k, v in dict(getattr(cl, 'last_response_headers', None) or {}).items():
                    if str(k).lower() == 'x-mbx-used-weight-1m':
                        w = int(float(v))
                        best = w if best is None or w > best else best
            except (TypeError, ValueError, AttributeError):
                continue
        return best

    async def fetch_up4h_universe_inputs(self) -> Optional[Dict[str, Dict]]:
        """🌡 (DECISION_LOG 489) once per UTC day, for the Market-hot (top-100 up over 4 h) list (services.mkt_up4h): every USDT-margined PERPETUAL's
        exchangeInfo status + baseAsset (weight 1) and its ticker/24hr quoteVolume + lastPrice (weight 40), on the regime client.
        → dict(vols, statuses, bases, prices) or None on any error / ban / back-off (never raises)."""
        if self.regime_limited():
            return None
        try:
            cl = self._regime_client()
            info = await cl.fapiPublicGetExchangeInfo()
            self._regime_after_ok()
            if self.regime_limited():
                return None
            statuses, bases = {}, {}
            for s in (info or {}).get('symbols') or []:
                sym = str(s.get('symbol') or '')
                if s.get('quoteAsset') == 'USDT' and s.get('contractType') == 'PERPETUAL':
                    statuses[sym] = str(s.get('status') or '')
                    bases[sym] = str(s.get('baseAsset') or '')
            tick = await cl.fapiPublicGetTicker24hr()
            self._regime_after_ok()
            vols, prices = {}, {}
            for t in tick or []:
                sym = str(t.get('symbol') or '')
                if sym in statuses:
                    try:
                        vols[sym] = float(t.get('quoteVolume') or 0)
                        prices[sym] = float(t.get('lastPrice') or 0)
                    except (TypeError, ValueError):
                        continue
            return dict(vols=vols, statuses=statuses, bases=bases, prices=prices) if vols else None
        except Exception as e:
            self._regime_on_error(e)
            logger.warning(f"[BINANCE] Market-hot (top-100) universe read failed: {str(e)[:120]}")
            return None

    async def get_current_price(self, symbol: str) -> float:
        """Get current price for a symbol"""
        try:
            await self._check_ban()
            await self.load_public_markets()
            ticker = await self.public_exchange.fetch_ticker(symbol)
            return float(ticker.get('last', 0))
        except (DDoSProtection, RateLimitExceeded) as e:
            self._detect_ban(e)
            logger.error(f"[BINANCE] Rate limited fetching price for {symbol}: {e}")
            return 0.0
        except Exception as e:
            self._detect_ban(e)
            logger.error(f"[BINANCE] Error fetching price for {symbol}: {e}")
            return 0.0
    
    async def get_leverage_brackets(self) -> Dict[str, list]:
        """🪜 Oct-1: the exchange's leverage brackets per pair → {"MOVRUSDT": [(notional_cap, max_leverage), …]} sorted by cap
        (e.g. MOVR: up to $5k at 25×, then lower leverage for bigger positions). Account-level endpoint (needs the API keys);
        cached 6 h, a failure keeps the last table and is retried after 10 min. {} when unavailable (no keys / never fetched)
        — callers then apply NO bracket cap. Called from the order path and the status poll, so it NEVER sleeps out a ban,
        is single-flight (concurrent callers get the last table at once) and bounded at 6 s. Never raises."""
        now = time.monotonic(); c = getattr(self, '_lev_brackets', None) or {"at": -1e18, "ok": False, "data": {}}
        if now - c["at"] < (6 * 3600 if c["ok"] else 600):
            return c["data"]
        # stamp BEFORE any await: the next 10 min of callers return the last table instead of queueing behind this fetch
        self._lev_brackets = {"at": now, "ok": False, "data": c["data"]}
        if not (settings.binance_api_key and settings.binance_api_secret):
            if not getattr(self, '_lev_brackets_nokey_logged', False):
                self._lev_brackets_nokey_logged = True
                logger.info("[BRACKETS] no exchange API keys — leverage brackets unavailable, no bracket cap is applied")
            return c["data"]
        if _ban_until > time.time():                                    # a ban is active: do not call, do not wait
            return c["data"]
        try:
            async def _fetch():
                await self.load_markets()
                return await self.exchange.fetch_leverage_tiers()
            raw = await asyncio.wait_for(_fetch(), timeout=6.0)
            out = {}
            for sym, tiers in (raw or {}).items():
                if not str(sym).endswith(":USDT"):
                    continue
                rows = []
                for t in tiers or []:
                    cap, lev = t.get("maxNotional"), t.get("maxLeverage")
                    if cap and lev and float(cap) > 0 and float(lev) >= 1:
                        rows.append((float(cap), float(lev)))
                if rows:
                    out[str(sym).split("/")[0] + "USDT"] = sorted(rows)
            if not out:
                raise RuntimeError("empty bracket table")
            self._lev_brackets = {"at": now, "ok": True, "data": out}
            logger.info(f"[BRACKETS] leverage brackets loaded for {len(out)} pairs")
            return out
        except Exception as e:
            try:
                self._detect_ban(e)
            except Exception:
                pass
            logger.warning(f"[BRACKETS] leverage bracket fetch failed ({str(e)[:80] or type(e).__name__}) — keeping the last table ({len(c['data'])} pairs), retry in 10 min")
            return c["data"]

    async def set_leverage(self, symbol: str, leverage: int) -> int:
        """Set leverage for a symbol. Returns actual leverage applied, or 0 on failure."""
        try:
            await self.load_markets()
            result = await self.exchange.set_leverage(leverage, symbol)
            actual = int(result.get('leverage', leverage)) if isinstance(result, dict) else leverage
            if actual != leverage:
                logger.warning(f"[BINANCE] Leverage for {symbol}: requested {leverage}x but got {actual}x")
            return actual
        except Exception as e:
            logger.warning(f"[BINANCE] set_leverage({symbol}, {leverage}x) failed: {e}")
            try:
                pos = await self.get_position(symbol)
                if pos and pos.get('leverage'):
                    actual = int(pos['leverage'])
                    logger.info(f"[BINANCE] Current leverage for {symbol}: {actual}x (from position)")
                    return actual
            except Exception:
                pass
            logger.error(f"[BINANCE] Cannot determine actual leverage for {symbol}")
            return 0
    
    async def create_market_order(
        self,
        symbol: str,
        side: str,  # 'buy' or 'sell'
        amount: float,
        leverage: int = 1,
        is_close: bool = False,
        status: Optional[Dict] = None,
    ) -> Optional[Dict]:
        """Create a market order. `status` (optional dict): status['sent'] is set True right before the order request leaves, so
        a caller that gets None back can tell "never sent" (refused before the request) from "sent, outcome unknown"."""
        try:
            await self._check_ban()  # Aug-24 M3: private calls respect an active IP ban (close_position delegates here too)
            await self.load_markets()

            if not is_close:
                actual_leverage = await self.set_leverage(symbol, leverage)
                if actual_leverage == 0:
                    logger.error(f"[LEVERAGE_MISMATCH] {symbol}: Cannot determine leverage, skipping order")
                    _leverage_blocked_pairs[symbol] = time.time()
                    return None
                if actual_leverage != leverage:
                    logger.warning(f"[LEVERAGE_MISMATCH] {symbol}: Binance leverage {actual_leverage}x != configured {leverage}x — blocking pair")
                    _leverage_blocked_pairs[symbol] = time.time()
                    return None
            
            # Aug-24 M5: client-side precision + MIN_NOTIONAL check (entries only) — a -1013/-4164 reject
            # used to surface as a silent None (the flip-bug class). Rounded amount, then min-cost gate.
            try:
                _amt_p = float(self.exchange.amount_to_precision(symbol, amount))
                if _amt_p > 0:
                    amount = _amt_p
                if not is_close:
                    _mkt = self.exchange.market(symbol)
                    _min_amt = ((_mkt.get('limits') or {}).get('amount') or {}).get('min')
                    _min_cost = ((_mkt.get('limits') or {}).get('cost') or {}).get('min') or 5.0
                    if _min_amt and amount < float(_min_amt):
                        logger.error(f"[MIN_NOTIONAL_BLOCK] {symbol}: amount {amount} < exchange min {_min_amt} — order not sent")
                        return None
                    _tk = await self.exchange.fetch_ticker(symbol)
                    _last = float(_tk.get('last') or 0)
                    if _last > 0 and amount * _last < float(_min_cost):
                        logger.error(f"[MIN_NOTIONAL_BLOCK] {symbol}: notional {amount * _last:.2f} < min {_min_cost} — order not sent")
                        return None
            except Exception as _m5e:
                logger.warning(f"[MIN_NOTIONAL_CHECK] {symbol}: pre-check failed ({_m5e}) — proceeding (exchange will validate)")
            # reduceOnly prevents position flip on close orders
            params = {'reduceOnly': True} if is_close else {}
            if status is not None:
                status['sent'] = True
            order = await self.exchange.create_order(
                symbol=symbol,
                type='market',
                side=side,
                amount=amount,
                params=params
            )
            
            # Aug-24 LIVE M2 fix: a market-order ACK can lack average/price → a 0 used to stamp through and the
            # realtime SL then SKIPS the position (entry_price<=0 guard) = live position with NO stop (GRASS incident).
            _px = float(order.get('average') or order.get('price') or 0)
            _filled_ref = None   # the filled size from a refetch (the first ACK often reports 0 before the fill is in)
            if _px <= 0:
                # Aug-25: RETRY the refetch (3x, 0.4s apart) — the single instant refetch kept
                # finding avgPrice still 0 (fill not yet reported) and control fell through to
                # the ticker/WS fallbacks, booking the DECISION price as the fill (BTC id 3:
                # exit off by $35/0.044%, slip recorded 0.0). Fills report within ~1s.
                for _m2_try in range(3):
                    try:
                        if _m2_try:
                            await asyncio.sleep(0.4)
                        _ref = await self.exchange.fetch_order(order['id'], symbol)
                        _px = float((_ref or {}).get('average') or (_ref or {}).get('price') or 0)
                        if (_ref or {}).get('filled'):
                            _filled_ref = _ref.get('filled')
                        if _px > 0:
                            break
                    except Exception as _re:
                        logger.warning(f"[BINANCE] fill-price refetch failed for {symbol} (try {_m2_try+1}/3): {_re}")
            if _px <= 0:
                try:
                    _tk = await self.exchange.fetch_ticker(symbol)
                    _px = float(_tk.get('last') or 0)
                    logger.critical(f"[BINANCE] {symbol}: fill price unavailable from order+refetch — stamped TICKER last {_px} (M2 fallback)")
                except Exception:
                    pass
            if _px <= 0:  # review M2: both fallbacks failed — never be silent (the [M2_REPAIR] scan pass is the last net)
                logger.critical(f"[BINANCE] {symbol}: fill price STILL 0 after refetch + ticker — order {order.get('id')} returns price 0; scan repair must fix it")
            return {
                'id': order['id'],
                'symbol': symbol,
                'side': side,
                'amount': float(order.get('amount') or amount),
                'filled': float(_filled_ref or order.get('filled') or 0),   # 0 = not reported (callers fall back to 'amount')
                'price': _px,
                'cost': float(order.get('cost') or 0),
                'fee': float((order.get('fee') or {}).get('cost') or 0),
                'timestamp': order.get('timestamp', datetime.now().timestamp() * 1000)
            }
        except Exception as e:
            logger.error(f"[BINANCE] Error creating order for {symbol}: {e}")
            return None
    
    # ── Aug-11 🛡 BROKER BACKSTOP (Algo Order API) ────────────────────────────
    # -4120 ROOT CAUSE SOLVED: Binance MANDATORILY migrated conditional orders
    # (STOP_MARKET / TAKE_PROFIT_MARKET / TRAILING_STOP_MARKET) from /fapi/v1/order
    # to POST /fapi/v1/algoOrder (algoType=CONDITIONAL), account waves through
    # 2025-12-09 (error -4120 = STOP_ORDER_SWITCH_ALGO). The Apr-17 "removal after
    # 4 failed hotfixes" retried params on the deprecated endpoint — never an
    # account defect. closePosition=true makes these orders structurally incapable
    # of creating exposure (flatten-only). DECISION_LOG 2026-08-11 (6).
    async def place_backstop_stop(self, pair: str, direction: str, trigger_price: float):
        """Place a resting CONDITIONAL STOP_MARKET (close-all). Returns algoId or None."""
        try:
            await self._check_ban()
            side = 'SELL' if direction == 'LONG' else 'BUY'
            try:
                _trig = self.public_exchange.price_to_precision(pair.replace('USDT', '/USDT:USDT'), trigger_price)
            except Exception:
                _trig = f"{trigger_price:.6g}"
            res = await self.exchange.fapiPrivatePostAlgoOrder({
                'algoType': 'CONDITIONAL',
                'symbol': pair,
                'side': side,
                'type': 'STOP_MARKET',
                'triggerPrice': _trig,
                'closePosition': 'true',
                'workingType': BACKSTOP_WORKING_TYPE,   # 🛡 (DECISION_LOG 816) the traded price, like the bot's own stop
                'priceProtect': 'TRUE',
            })
            _aid = res.get('algoId') if isinstance(res, dict) else None
            return str(_aid) if _aid else None
        except Exception as e:
            # Aug-25 live (PROM): -4130 'an open stop already exists' = an ORPHAN backstop from a
            # failed open attempt (placed, then the DB insert died). Backstops are the ONLY algo
            # orders this bot uses, so cancel-all-for-symbol is safe: clear the orphan, retry once.
            if '-4130' in str(e):
                try:
                    await self.exchange.fapiPrivateDeleteAlgoOpenOrders({'symbol': pair})
                    logger.warning(f"[BINANCE] {pair}: cleared orphan algo order(s) after -4130 — retrying backstop place")
                    res = await self.exchange.fapiPrivatePostAlgoOrder({
                        'algoType': 'CONDITIONAL', 'symbol': pair,
                        'side': 'SELL' if direction == 'LONG' else 'BUY',
                        'type': 'STOP_MARKET', 'triggerPrice': _trig,
                        'closePosition': 'true', 'workingType': BACKSTOP_WORKING_TYPE, 'priceProtect': 'TRUE',
                    })
                    _aid = res.get('algoId') if isinstance(res, dict) else None
                    if _aid:
                        return str(_aid)
                except Exception as e2:
                    logger.error(f"[BINANCE] backstop -4130 recovery failed for {pair}: {e2}")
            self._detect_ban(e)
            logger.error(f"[BINANCE] backstop place failed for {pair}: {e}")
            return None

    async def cancel_backstop_stop(self, pair: str, algo_id: str) -> bool:
        """Cancel a resting backstop. Already-gone/triggered orders count as success."""
        try:
            await self._check_ban()
            await self.exchange.fapiPrivateDeleteAlgoOrder({'algoId': algo_id})
            return True
        except Exception as e:
            _m = str(e)
            if any(t in _m for t in ('-2011', 'Unknown order', 'not exist', 'NOT_FOUND', 'CANCELED', 'TRIGGERED')):
                return True  # nothing resting = already done
            self._detect_ban(e)
            logger.error(f"[BINANCE] backstop cancel failed for {pair} algoId={algo_id}: {e}")
            return False

    async def query_backstop_stop(self, algo_id: str):
        """Query a backstop algo order (dict incl. algoStatus) or None."""
        try:
            await self._check_ban()
            return await self.exchange.fapiPrivateGetAlgoOrder({'algoId': algo_id})
        except Exception as e:
            self._detect_ban(e)
            logger.error(f"[BINANCE] backstop query failed algoId={algo_id}: {e}")
            return None

    async def cancel_all_backstops(self, pair: str) -> bool:
        """🛡 (DECISION_LOG 292) cancel every resting algo order on one symbol — backstops are the only algo orders this bot places (the
        same assumption as the -4130 orphan clear above). Used only after an UNTRACKED position on that symbol was flattened, so a stale
        close-all stop can never hit a future position there. False on error."""
        try:
            await self._check_ban()
            await self.exchange.fapiPrivateDeleteAlgoOpenOrders({'symbol': pair})
            return True
        except Exception as e:
            self._detect_ban(e)
            logger.error(f"[BINANCE] cancel-all algo orders failed for {pair}: {e}")
            return False

    # ── 🎯 RESTING TAKE-PROFIT (DECISION_LOG 296): a reduce-only, post-only (GTX) LIMIT at the take profit. Never raises into the engine. ──
    @staticmethod
    def _rtp_view(order) -> Dict:
        info = (order or {}).get('info') or {}
        raw = str(info.get('status') or (order or {}).get('status') or '').upper()
        return {
            'id': str((order or {}).get('id') or info.get('orderId') or ''),
            'status': raw,
            'filled': float((order or {}).get('filled') or info.get('executedQty') or 0),
            'amount': float((order or {}).get('amount') or info.get('origQty') or 0),
            'average': float((order or {}).get('average') or info.get('avgPrice') or 0),
            'price': float((order or {}).get('price') or info.get('price') or 0),
        }

    async def place_resting_tp(self, pair: str, direction: str, amount: float, price: float) -> Optional[Dict]:
        """Place the resting TP: LIMIT, reduceOnly, timeInForce GTX (post-only — Binance rejects / expires it instead of filling as taker),
        price and amount rounded to the market's precision. → {'id', 'price', 'amount', 'status'} when it RESTS · {'rejected': True,
        'error'} when Binance refused it (would cross / no position / precision) · None on any other failure."""
        symbol = pair.replace('USDT', '/USDT:USDT')
        try:
            await self._check_ban()
            await self.load_markets()
            _px = float(self.exchange.price_to_precision(symbol, price))
            _amt = float(self.exchange.amount_to_precision(symbol, amount))
            if not (_px > 0 and _amt > 0):
                return {'rejected': True, 'error': f'precision rounded to px={_px} amt={_amt}'}
            side = 'sell' if direction == 'LONG' else 'buy'
            order = await self.exchange.create_order(symbol=symbol, type='limit', side=side, amount=_amt, price=_px,
                                                      params={'reduceOnly': True, 'timeInForce': 'GTX'})
            v = self._rtp_view(order)
            if v['status'] in ('EXPIRED', 'EXPIRED_IN_MATCH'):   # GTX: Binance expires a post-only order that would take → the price is through
                return {'rejected': True, 'crossed': True, 'error': f"GTX order {v['id']} came back {v['status']} (would have crossed)"}
            if v['status'] in ('REJECTED', 'CANCELED'):
                return {'rejected': True, 'error': f"order {v['id']} came back {v['status']}"}
            if not v['id']:
                return None
            return {'id': v['id'], 'price': v['price'] or _px, 'amount': v['amount'] or _amt, 'status': v['status'] or 'NEW'}
        except Exception as e:
            self._detect_ban(e)
            _m = str(e)
            logger.error(f"[BINANCE] resting TP place failed for {pair}: {e}")
            if any(t in _m for t in ('-5022', 'Post Only', 'could not be executed as maker')):   # GTX would take → crossed
                return {'rejected': True, 'crossed': True, 'error': _m[:200]}
            if any(t in _m for t in ('-2022', '-1111', '-4014', '-4164', 'ReduceOnly', 'reduceOnly')):   # no position / precision / size
                return {'rejected': True, 'error': _m[:200]}
            return None

    async def cancel_resting_tp(self, pair: str, order_id: str):
        """Cancel the resting TP → {'result': 'canceled', + Binance's cancel response: status / filled (executedQty) / average (avgPrice) /
        amount} — the caller needs no follow-up read · 'gone' (unknown order: already filled / canceled / expired — the caller READS it) ·
        'error'."""
        symbol = pair.replace('USDT', '/USDT:USDT')
        try:
            await self._check_ban()
            await self.load_markets()
            res = await self.exchange.cancel_order(str(order_id), symbol)
            v = self._rtp_view(res if isinstance(res, dict) else {})
            v['result'] = 'canceled'
            return v
        except Exception as e:
            _m = str(e)
            if any(t in _m for t in ('-2011', 'Unknown order', 'OrderNotFound', 'not exist', 'NOT_FOUND')):
                return 'gone'
            self._detect_ban(e)
            logger.error(f"[BINANCE] resting TP cancel failed for {pair} orderId={order_id}: {e}")
            return 'error'

    async def fetch_resting_tp(self, pair: str, order_id: str) -> Optional[Dict]:
        """Read the resting TP → {'id', 'status' (Binance raw: NEW / PARTIALLY_FILLED / FILLED / CANCELED / EXPIRED …), 'filled', 'amount',
        'average', 'price'} or None when unreadable."""
        symbol = pair.replace('USDT', '/USDT:USDT')
        try:
            await self._check_ban()
            await self.load_markets()
            return self._rtp_view(await self.exchange.fetch_order(str(order_id), symbol))
        except Exception as e:
            self._detect_ban(e)
            logger.error(f"[BINANCE] resting TP read failed for {pair} orderId={order_id}: {e}")
            return None

    async def fetch_open_reduce_only_orders(self, pair: Optional[str] = None) -> Optional[List[Dict]]:
        """Open REGULAR (non-algo) reduce-only orders — one symbol (weight 1) or all (weight 40). → [{'id', 'pair', 'side', 'type', 'price',
        'amount', 'filled', 'timestamp'}] or None when unreadable. Entry orders (not reduce-only) are never listed."""
        try:
            await self._check_ban()
            await self.load_markets()
            if not pair:   # ccxt refuses an all-symbols read unless told the weight (40) is intended
                try:
                    self.exchange.options['warnOnFetchOpenOrdersWithoutSymbol'] = False
                except Exception:
                    pass
            rows = await self.exchange.fetch_open_orders(pair.replace('USDT', '/USDT:USDT') if pair else None)
            out = []
            for o in rows or []:
                info = o.get('info') or {}
                ro = o.get('reduceOnly')
                if ro is None:
                    ro = str(info.get('reduceOnly', '')).lower() == 'true'
                if not ro or str(info.get('closePosition', '')).lower() == 'true':
                    continue
                sym = str(o.get('symbol') or '')
                out.append({'id': str(o.get('id') or info.get('orderId') or ''),
                            'pair': (sym.split('/')[0] + 'USDT') if '/' in sym else str(info.get('symbol') or ''),
                            'side': str(o.get('side') or info.get('side') or '').lower(), 'type': str(o.get('type') or info.get('type') or '').lower(),
                            'price': float(o.get('price') or 0), 'amount': float(o.get('amount') or 0), 'filled': float(o.get('filled') or 0),
                            'timestamp': o.get('timestamp') or info.get('time')})
            return out
        except Exception as e:
            self._detect_ban(e)
            logger.error(f"[BINANCE] open reduce-only orders read failed ({pair or 'all symbols'}): {e}")
            return None

    async def count_symbol_open_orders(self, pair: str) -> Optional[Dict]:
        """📥 (DECISION_LOG 328, read-only) every open order on ONE symbol, of any kind: REGULAR orders (limits / stops, reduce-only or not —
        weight 1) + ALGO (conditional) orders (GET /fapi/v1/openAlgoOrders — where the app's position TP / SL and the bot's backstops live,
        weight 1). → {'regular': n, 'algo': n, 'total': n} or None when either read failed (never taken as "none")."""
        try:
            await self._check_ban()
            await self.load_markets()
            rows = await self.exchange.fetch_open_orders(pair.replace('USDT', '/USDT:USDT'))
            algo = await self.exchange.fapiPrivateGetOpenAlgoOrders({'symbol': pair})
            if isinstance(algo, dict):   # tolerate a wrapped list ({'orders': [...]}) as well as the plain list
                algo = algo.get('orders') or algo.get('rows') or []
            n_reg, n_algo = len(rows or []), len(algo or [])
            return {'regular': n_reg, 'algo': n_algo, 'total': n_reg + n_algo}
        except Exception as e:
            self._detect_ban(e)
            logger.error(f"[BINANCE] open orders read failed for {pair}: {e}")
            return None

    @staticmethod
    def _open_order_view(o, kind) -> Dict:
        """📥 (DECISION_LOG 343) one open order (regular ccxt order or a raw ALGO row) → the fields the import classifies on. Missing → 0 / ''."""
        o = o or {}
        info = (o.get('info') or {}) if kind == 'regular' else o

        def _num(*vals):
            for v in vals:
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    continue
                if x == x and x not in (float('inf'), float('-inf')):
                    return x
            return 0.0

        def _flag(*vals):
            for v in vals:
                if v is None or v == '':
                    continue
                return v is True or str(v).strip().lower() == 'true'
            return False
        if kind == 'regular':
            typ = str(info.get('type') or info.get('origType') or o.get('type') or '').upper()
            return {'kind': 'regular', 'id': str(o.get('id') or info.get('orderId') or ''), 'type': typ,
                    'side': str(info.get('side') or o.get('side') or '').upper(),
                    'qty': _num(info.get('origQty'), o.get('amount')), 'price': _num(info.get('price'), o.get('price')),
                    'trigger_price': _num(info.get('stopPrice'), o.get('stopPrice'), o.get('triggerPrice')),
                    'reduce_only': _flag(o.get('reduceOnly'), info.get('reduceOnly')), 'close_position': _flag(info.get('closePosition'))}
        typ = str(o.get('orderType') or o.get('type') or '').upper()
        return {'kind': 'algo', 'id': str(o.get('algoId') or ''), 'type': typ, 'side': str(o.get('side') or '').upper(),
                'qty': _num(o.get('quantity'), o.get('origQty')), 'price': _num(o.get('price')),
                'trigger_price': _num(o.get('triggerPrice'), o.get('stopPrice')),
                'reduce_only': _flag(o.get('reduceOnly')), 'close_position': _flag(o.get('closePosition'))}

    async def list_symbol_open_orders(self, pair: str) -> Optional[List[Dict]]:
        """📥 (DECISION_LOG 343, read-only) every open order on ONE symbol, REGULAR (weight 1) + ALGO / conditional (weight 1 — where the app's
        position TP / SL and the bot's backstops live), each as _open_order_view → [{'kind', 'id', 'type', 'side', 'qty', 'price',
        'trigger_price', 'reduce_only', 'close_position'}] · None when either read failed (never taken as "none")."""
        try:
            await self._check_ban()
            await self.load_markets()
            rows = await self.exchange.fetch_open_orders(pair.replace('USDT', '/USDT:USDT'))
            algo = await self.exchange.fapiPrivateGetOpenAlgoOrders({'symbol': pair})
            if isinstance(algo, dict):   # tolerate a wrapped list ({'orders': [...]}) as well as the plain list
                algo = algo.get('orders') or algo.get('rows') or []
            return [self._open_order_view(o, 'regular') for o in (rows or [])] + [self._open_order_view(o, 'algo') for o in (algo or [])]
        except Exception as e:
            self._detect_ban(e)
            logger.error(f"[BINANCE] open orders list failed for {pair}: {e}")
            return None

    async def get_position_mode_dual(self) -> Optional[bool]:
        """🛡 (DECISION_LOG 292 ④, read-only) True = HEDGE (dual-side) position mode, False = ONE-WAY (what the bot assumes), None = unreadable."""
        try:
            await self._check_ban()
            res = await self.exchange.fapiPrivateGetPositionSideDual()
            v = (res or {}).get('dualSidePosition')
            if v is None:
                return None
            return v is True or str(v).strip().lower() == 'true'
        except Exception as e:
            self._detect_ban(e)
            logger.error(f"[BINANCE] position-mode read failed: {e}")
            return None

    async def get_multi_assets_mode(self) -> Optional[bool]:
        """🛡 (DECISION_LOG 292 ④, read-only) True = Multi-Assets margin mode ON, False = OFF (what the bot assumes), None = unreadable."""
        try:
            await self._check_ban()
            res = await self.exchange.fapiPrivateGetMultiAssetsMargin()
            v = (res or {}).get('multiAssetsMargin')
            if v is None:
                return None
            return v is True or str(v).strip().lower() == 'true'
        except Exception as e:
            self._detect_ban(e)
            logger.error(f"[BINANCE] Multi-Assets mode read failed: {e}")
            return None

    async def get_isolated_margin_symbols(self) -> Optional[List[str]]:
        """🛡 (DECISION_LOG 292 ④, read-only, GET /fapi/v1/symbolConfig) symbols whose margin type is ISOLATED (the bot runs CROSS and never
        sets it) → [] = all CROSS, None = unreadable."""
        try:
            await self._check_ban()
            res = await self.exchange.fapiPrivateGetSymbolConfig()
            if not isinstance(res, list):
                return None
            return sorted(str(r.get('symbol')) for r in res if isinstance(r, dict) and str(r.get('marginType', '')).upper() == 'ISOLATED')
        except Exception as e:
            self._detect_ban(e)
            logger.error(f"[BINANCE] symbol margin-type read failed: {e}")
            return None

    async def get_tick_size(self, symbol: str) -> float:
        """Get the minimum price increment (tick size) for a symbol"""
        try:
            await self.load_markets()
            market = self.exchange.market(symbol)
            tick = market.get('precision', {}).get('price')
            if tick is not None:
                if isinstance(tick, int):
                    return 10 ** (-tick)
                return float(tick)
            return 0.01
        except Exception as e:
            logger.error(f"[BINANCE] Error getting tick size for {symbol}: {e}")
            return 0.01

    async def fetch_orderbook_depth(self, symbol: str, limit: int = 500) -> Optional[Dict]:
        """📖 Oct-3: the raw book (bids / asks, best first) for research stamps — {'bids': [[p, q], …], 'asks': […]}. Public endpoint (weight
        10 at 500 levels). None on any error (never raises); never sleeps out a ban (the caller bounds it with wait_for)."""
        try:
            if _ban_until > time.time():
                return None
            if self.research_exchange is None:
                self.research_exchange = ccxt.binanceusdm({'enableRateLimit': True, 'options': {'defaultType': 'future', 'adjustForTimeDifference': True}})
            if not getattr(self.research_exchange, 'markets', None):
                await self.research_exchange.load_markets()
            ob = await self.research_exchange.fetch_order_book(symbol, limit)   # its own client + throttle (deep review)
            if ob and ob.get('bids') and ob.get('asks'):
                return {'bids': ob['bids'], 'asks': ob['asks']}
            return None
        except Exception as e:
            self._detect_ban(e)
            logger.debug(f"[BINANCE] depth read failed for {symbol}: {e}")
            return None

    async def fetch_all_prices(self, max_age_s: float = 60.0) -> Optional[Dict[str, float]]:
        """💹 Oct-7 (DECISION_LOG 245): {symbol: last price} for every futures contract from ONE public call (fapi /ticker/price, weight 2)
        on the DISPLAY client (its own throttle — never queued in front of the scan / FRENZY / order reads). Rows whose price time is older
        than max_age_s (halted / settling contracts) are dropped. None on any error or during a ban (never raises, never sleeps out a ban;
        a ban in the error is recorded for the whole bot)."""
        try:
            if _ban_until > time.time():
                return None
            if self.display_exchange is None:
                self.display_exchange = ccxt.binanceusdm({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
            raw = await self.display_exchange.fapiPublicGetTickerPrice()
            now_ms = time.time() * 1000.0
            out = {}
            for r in raw or []:
                try:
                    v = float(r.get('price') or 0)
                    t = float(r.get('time') or 0)
                    if v > 0 and (t <= 0 or now_ms - t <= max_age_s * 1000.0):
                        out[str(r.get('symbol'))] = v
                except (TypeError, ValueError, AttributeError):
                    continue
            return out or None
        except Exception as e:
            self._detect_ban(e)
            logger.debug(f"[BINANCE] display price read failed: {str(e)[:120]}")
            return None

    async def fetch_ohlcv_research(self, symbol: str, timeframe: str = '5m', limit: int = 60) -> Optional[List]:
        """🌊 Oct-3: klines on the RESEARCH client (its own throttle — FRENZY's market-wide volume read at the bar close never queues behind the
        scan / FRENZY / order reads). One attempt, None on any error (never raises, never sleeps out a ban; the caller bounds it with wait_for)."""
        try:
            if _ban_until > time.time():
                return None
            if self.research_exchange is None:
                self.research_exchange = ccxt.binanceusdm({'enableRateLimit': True, 'options': {'defaultType': 'future', 'adjustForTimeDifference': True}})
            if not getattr(self.research_exchange, 'markets', None):
                await self.research_exchange.load_markets()
            return await self.research_exchange.fetch_ohlcv(symbol, timeframe, limit=limit) or None
        except Exception as e:
            self._detect_ban(e)
            logger.debug(f"[BINANCE] research kline read failed for {symbol}: {e}")
            return None

    async def fetch_funding_history(self, pair: str, start_ms: int, end_ms: int) -> Optional[List[Tuple[int, float, Optional[float]]]]:
        """💸 (DECISION_LOG 539) the settled funding of one contract over (start_ms, end_ms]: [(fundingTime ms, rate, markPrice | None), …]
        oldest first, from the PUBLIC /fapi/v1/fundingRate (no key; its own 500 / 5 min / IP budget). None on any error / during a ban
        (never raises, never sleeps out a ban) — the caller keeps what it already counted and retries later."""
        try:
            if _ban_until > time.time():
                return None
            _mid = pair.replace('/USDT:USDT', 'USDT') if '/' in pair else pair   # the fapi symbol IS the bot's pair id (BARDUSDT)
            rows = await self.public_exchange.fapiPublicGetFundingRate({'symbol': _mid, 'startTime': int(start_ms) + 1,
                                                                        'endTime': int(end_ms), 'limit': 1000})
            out = []
            for r in rows or []:
                try:
                    mp = r.get('markPrice')
                    out.append((int(r['fundingTime']), float(r['fundingRate']), float(mp) if mp not in (None, '') else None))
                except (KeyError, TypeError, ValueError):
                    continue
            return sorted(out)
        except Exception as e:
            self._detect_ban(e)
            logger.warning(f"[FUNDING] public history read failed for {pair}: {str(e)[:120]}")
            return None

    async def fetch_orderbook(self, symbol: str, limit: int = 5) -> Optional[Dict]:
        """Get best bid/ask from orderbook (None during an IP ban — 💸 DL 539 review: the paper exit read must never add a banned request)"""
        try:
            if _ban_until > time.time():
                return None
            await self.load_markets()
            ob = await self.exchange.fetch_order_book(symbol, limit)
            if ob and ob.get('bids') and ob.get('asks'):
                return {
                    'best_bid': float(ob['bids'][0][0]),
                    'best_ask': float(ob['asks'][0][0]),
                    'bid_qty': float(ob['bids'][0][1]),
                    'ask_qty': float(ob['asks'][0][1]),
                    'bids': ob['bids'], 'asks': ob['asks'],   # 📖 (DECISION_LOG 551) the levels read (best first) — the entry depth guard sizes on them
                }
            return None
        except Exception as e:
            logger.error(f"[BINANCE] Error fetching orderbook for {symbol}: {e}")
            return None

    async def create_limit_order(
        self,
        symbol: str,
        side: str,
        amount: float,
        price: float,
        leverage: int = 1,
        is_close: bool = False
    ) -> Optional[Dict]:
        """Place a limit (maker) order"""
        try:
            await self._check_ban()  # Aug-24 M3
            await self.load_markets()
            if not is_close:
                actual_leverage = await self.set_leverage(symbol, leverage)
                if actual_leverage == 0:
                    logger.error(f"[LEVERAGE_MISMATCH] {symbol}: Cannot determine leverage, skipping limit order")
                    _leverage_blocked_pairs[symbol] = time.time()
                    return None
                if actual_leverage != leverage:
                    logger.warning(f"[LEVERAGE_MISMATCH] {symbol}: Binance leverage {actual_leverage}x != configured {leverage}x — blocking pair")
                    _leverage_blocked_pairs[symbol] = time.time()
                    return None

            # reduceOnly prevents position flip on close orders
            params = {'reduceOnly': True} if is_close else {}
            order = await self.exchange.create_order(
                symbol=symbol,
                type='limit',
                side=side,
                amount=amount,
                price=price,
                params=params
            )

            return {
                'id': order['id'],
                'symbol': symbol,
                'side': side,
                'amount': float(order.get('amount') or amount),
                'price': float(order.get('price') or price),
                'status': order.get('status', 'open'),
                'filled': float(order.get('filled') or 0),
                'remaining': float(order.get('remaining') or amount),
                'fee': float((order.get('fee') or {}).get('cost') or 0),
                'timestamp': order.get('timestamp', datetime.now().timestamp() * 1000)
            }
        except Exception as e:
            logger.error(f"[BINANCE] Error creating limit order for {symbol}: {e}")
            return None

    _CAP_TERMINAL = ('closed', 'canceled', 'cancelled', 'expired', 'rejected')

    async def _cap_settle(self, symbol: str, oid, px: float, st: Dict, cid: Optional[str] = None) -> Dict:
        """📖🧢 (DL 553 deep review B1 / B2) make the capped order TERMINAL and read its final fill: cancel → re-read, re-sending the cancel on
        every non-terminal read (5 tries) → else cancel_all_orders(symbol) (regular orders only — never the algo backstops; the pair has no
        open row (PAIR_HELD) so only this order is there, but an operator's own app order on the symbol would be cancelled too) → one more
        read. Still not terminal → 'unconfirmed' and the final size falls back to the live position. Writes filled / average into `st`."""
        def _q(x):
            return {'origClientOrderId': cid} if (cid and not oid) else {}
        final = None
        _not_found = 0
        for _i in range(5):
            if final is not None:
                break
            try:
                if oid:
                    await self.exchange.cancel_order(oid, symbol)
                elif cid:
                    await self.exchange.cancel_order(None, symbol, params={'origClientOrderId': cid})
            except Exception:
                pass                                       # "unknown order" = it filled / was cancelled meanwhile — the re-read decides
            await asyncio.sleep(0.3 if _i == 0 else 0.5)
            try:
                o = await (self.exchange.fetch_order(oid, symbol) if oid else self.exchange.fetch_order(None, symbol, params={'origClientOrderId': cid}))
                oid = oid or o.get('id')
                cur = {'status': o.get('status'), 'filled': float(o.get('filled') or 0), 'average': float(o.get('average') or 0)}
                if cur['status'] in self._CAP_TERMINAL:
                    final = cur
            except Exception as e:
                self._detect_ban(e)
                if not oid and isinstance(e, ccxt.OrderNotFound):
                    _not_found += 1
                    if _not_found >= 2:                           # (re-review N1) searched by client id twice: it was never placed
                        final = {'status': 'canceled', 'filled': 0.0, 'average': 0.0}
        unconfirmed = False
        if final is None:
            try:
                await self.exchange.cancel_all_orders(symbol)
                await asyncio.sleep(0.5)
                if oid:
                    o = await self.exchange.fetch_order(oid, symbol)
                    if o.get('status') in self._CAP_TERMINAL:
                        final = {'status': o.get('status'), 'filled': float(o.get('filled') or 0), 'average': float(o.get('average') or 0)}
            except Exception as e:
                self._detect_ban(e)
        if final is None:
            unconfirmed = True
            try:
                pos = await self.get_position_for_symbol(symbol)
                final = {'filled': abs(float((pos or {}).get('contracts') or 0)), 'average': float((pos or {}).get('entry_price') or 0) or px}
                logger.critical(f"[CAPPED_ENTRY] {symbol}: order {oid or cid} NOT confirmed terminal after cancel + cancel-all — booking the live "
                                f"position {final['filled']} @ {final['average']} (a later fill would not be ours to book: CHECK BINANCE)")
            except Exception as e:
                final = {'filled': float(st.get('filled') or 0), 'average': float(st.get('average') or 0) or px}
                logger.critical(f"[CAPPED_ENTRY] {symbol}: order {oid or cid} AND position unreadable ({e}) — booking the at-once fill "
                                f"{final['filled']} (CHECK BINANCE)")
        st.update(filled=float(final.get('filled') or 0), average=float(final.get('average') or 0) or px, unconfirmed=unconfirmed, id=oid)
        return st

    _CAP_PX_TRIES, _CAP_PX_GAP_S, _CAP_PX_MAX_S = 3, 0.4, 3.0

    async def _cap_true_price(self, symbol: str, px: float, st: Dict) -> None:
        """📖🧢 (DECISION_LOG 815) the capped entry's REAL average fill. BANK 12-22 (live #1): sold at 0.01398, booked at the limit 0.01396
        (the send's reply either had no average, or gave the limit as one: not logged then, logged now); the stop, the resting TP and the P&L
        are all measured from that price. An average that is missing or equal to the limit is therefore read again: the order (3 tries, only a
        read that shows the whole fill counts), then its own trades — also when the order itself says "the limit". Bounded (_CAP_PX_MAX_S: the
        position has no stop yet), stops at a rate limit / ban, and never raises on an error: the limit stays, with a warning. Writes
        st['average'] only — the filled size is never touched."""
        filled, avg, oid = float(st.get('filled') or 0), float(st.get('average') or 0), st.get('id')
        at_limit = lambda p: abs(p - px) <= px * 1e-9
        if filled <= 0 or st.get('unconfirmed') or not oid or (avg > 0 and not at_limit(avg)):
            return
        whole = lambda q: abs(q - filled) <= filled * 1e-3
        found = [0.0, 'nothing readable']                            # the best answer so far (kept when a later read fails or times out)

        async def _read():
            for _i in range(self._CAP_PX_TRIES):
                if _i:
                    await asyncio.sleep(self._CAP_PX_GAP_S)
                try:
                    o = await self.exchange.fetch_order(oid, symbol)
                except (DDoSProtection, RateLimitExceeded):
                    raise                                            # never keep asking during a limit / ban
                except Exception as e:
                    self._detect_ban(e)
                    continue
                a = float(o.get('average') or 0)
                if a > 0 and whole(float(o.get('filled') or 0)):
                    found[:] = [a, 'order']
                    break
            if found[0] > 0 and not at_limit(found[0]):
                return
            rows = await self.exchange.fetch_my_trades(symbol, params={'orderId': oid})
            rows = [r for r in rows or [] if str(r.get('order')) == str(oid)]
            q = sum(float(r.get('amount') or 0) for r in rows)
            if q > 0 and whole(q):                                   # the whole fill, never a part of it
                found[:] = [sum(float(r['price']) * float(r['amount']) for r in rows) / q, 'trades']
        try:
            await asyncio.wait_for(_read(), self._CAP_PX_MAX_S)
        except Exception as e:                                       # a cancel (deploy restart) is a BaseException: it goes through to the caller
            self._detect_ban(e)
            if found[0] <= 0:
                found[1] = f"{type(e).__name__}: {str(e)[:80]}"
        true, src = found
        if true > 0:
            st['average'] = px if at_limit(true) else true
            logger.info(f"[CAPPED_ENTRY] {symbol}: fill price checked — send reply {st.get('reply')} · limit {px} → booked {st['average']} (from the {src})")
        else:
            logger.warning(f"[CAPPED_ENTRY] {symbol}: average fill price unreadable ({src}) — booked at the limit {px}, the worst price allowed · "
                           f"send reply {st.get('reply')}")

    async def create_capped_entry(self, symbol: str, side: str, amount: float, limit_price: float, wait_s: float = 15.0,
                                  poll_s: float = 1.0, status: Optional[Dict] = None) -> Optional[Dict]:
        """📖🧢 (DECISION_LOG 553) a capped ENTRY: a GTC limit at `limit_price` (the depth guard's ceiling — the caller has already set and
        verified the leverage, so nothing runs between its book read and this order). What fills at once fills; the rest rests up to wait_s
        seconds, then is cancelled. → {'id', 'amount' (filled), 'price' (average), 'immediate', 'requested', 'limit', 'wait_s', 'unconfirmed'}
        — amount 0 = nothing bought. None = refused before sending (status['sent'] stays False).
        Deep review: ① a cancel (deploy restart) at ANY point after the send runs the shielded settle (cancel + final read) and writes
        status['filled'] / ['average'] before re-raising, so the caller can flatten what filled · ② a send that raised after leaving is
        recovered by its client order id · ③ the final size never trusts a missing read (cancel-all, then the live position, flagged)."""
        st = status if status is not None else {}
        try:
            await self._check_ban()
            await self.load_markets()
            amount = float(self.exchange.amount_to_precision(symbol, amount))
            px = float(self.exchange.price_to_precision(symbol, limit_price))
            if (side == 'buy' and px > limit_price * (1 + 1e-12)) or (side == 'sell' and px < limit_price * (1 - 1e-12)):
                px = float(limit_price)                              # the formatter rounded the wrong way: keep the tick-safe price
            _mkt = self.exchange.market(symbol)
            _min_amt = ((_mkt.get('limits') or {}).get('amount') or {}).get('min')
            _min_cost = ((_mkt.get('limits') or {}).get('cost') or {}).get('min') or 5.0
            if amount <= 0 or (_min_amt and amount < float(_min_amt)) or amount * px < float(_min_cost):
                logger.error(f"[CAPPED_ENTRY] {symbol}: {amount} @ {px} below the exchange minimum — order not sent")
                return None
        except Exception as e:
            self._detect_ban(e)
            logger.error(f"[CAPPED_ENTRY] {symbol}: pre-send failed ({e}) — order not sent")
            return None
        import uuid as _uuid
        cid = f"cap{_uuid.uuid4().hex[:24]}"
        st.update(sent=True, filled=0.0, average=0.0, id=None, cid=cid)
        oid, immediate, t0 = None, 0.0, time.time()
        try:
            try:
                order = await self.exchange.create_order(symbol=symbol, type='limit', side=side, amount=amount, price=px,
                                                         params={'timeInForce': 'GTC', 'newClientOrderId': cid})
            except asyncio.CancelledError:
                raise
            except Exception as e:                                   # it may have left: recover it by its client id (review M1)
                self._detect_ban(e)
                if not isinstance(e, ccxt.NetworkError):             # (re-review N1) a definite rejection (margin, invalid order …): nothing rests
                    logger.error(f"[CAPPED_ENTRY] {symbol}: order rejected ({e}) — not sent")
                    return None
                logger.error(f"[CAPPED_ENTRY] {symbol}: send raised ({e}) — recovering order {cid}")
                await asyncio.shield(self._cap_settle(symbol, None, px, st, cid))
                if float(st.get('filled') or 0) <= 0 and not st.get('unconfirmed'):
                    return None
                order, oid, immediate = None, st.get('id'), float(st.get('filled') or 0)   # recovered and terminal: only its price is left to read
            if order is not None:
                oid = order.get('id')
                immediate = float(order.get('filled') or 0)              # RESULT response type: the crossing fill is in the reply
                cur = {'status': order.get('status'), 'filled': immediate, 'average': float(order.get('average') or 0)}
                st.update(id=oid, filled=immediate, average=cur['average'] or px,
                          reply={k: (order.get('info') or {}).get(k) for k in ('status', 'avgPrice', 'cumQuote', 'executedQty')})   # (815) evidence
                while cur.get('status') not in self._CAP_TERMINAL and time.time() - t0 < float(wait_s):
                    await asyncio.sleep(poll_s)
                    _s = await self.fetch_order_status(symbol, oid)
                    if _s:
                        cur = _s
                        st.update(filled=float(_s.get('filled') or 0), average=float(_s.get('average') or 0) or px)
                if cur.get('status') == 'closed':
                    st.update(filled=float(cur.get('filled') or 0), average=float(cur.get('average') or 0) or px, unconfirmed=False)
                else:
                    await asyncio.shield(self._cap_settle(symbol, oid, px, st, cid))
        except BaseException:
            # a cancel (deploy restart) mid-wait: settle under shield, record the fill for the caller's flatten, re-raise
            try:
                await asyncio.shield(self._cap_settle(symbol, oid, px, st, cid))
            except BaseException:
                pass
            raise
        waited = round(time.time() - t0, 2)
        await self._cap_true_price(symbol, px, st)                   # (815) outside the try: the order is terminal, a cancel here must not settle again
        filled = float(st.get('filled') or 0)
        return {'id': oid, 'amount': filled, 'price': float(st.get('average') or 0) or px, 'immediate': min(immediate, filled),
                'requested': amount, 'limit': px, 'wait_s': waited, 'unconfirmed': bool(st.get('unconfirmed'))}

    async def fetch_order_status(self, symbol: str, order_id: str) -> Optional[Dict]:
        """Check the fill status of an order"""
        try:
            await self.load_markets()
            order = await self.exchange.fetch_order(order_id, symbol)
            return {
                'id': order['id'],
                'status': order.get('status', 'unknown'),
                'filled': float(order.get('filled') or 0),
                'remaining': float(order.get('remaining') or 0),
                'average': float(order.get('average') or order.get('price') or 0),
                'fee': float((order.get('fee') or {}).get('cost') or 0),
            }
        except Exception as e:
            logger.error(f"[BINANCE] Error fetching order status {order_id} for {symbol}: {e}")
            return None

    async def cancel_order(self, symbol: str, order_id: str) -> bool:
        """Cancel an unfilled or partially filled order"""
        try:
            await self.load_markets()
            await self.exchange.cancel_order(order_id, symbol)
            return True
        except Exception as e:
            logger.error(f"[BINANCE] Error cancelling order {order_id} for {symbol}: {e}")
            return False

    async def close_position(self, symbol: str, side: str, amount: float) -> Optional[Dict]:
        """Close a position"""
        # To close a LONG, we sell. To close a SHORT, we buy.
        close_side = 'sell' if side == 'LONG' else 'buy'
        return await self.create_market_order(symbol, close_side, amount, is_close=True)

    
    async def get_open_positions(self) -> Optional[List[Dict]]:
        """Get all open positions from Binance. Returns None on API error (distinct from empty list)."""
        try:
            await self.load_markets()
            positions = await self.exchange.fetch_positions()
            
            open_positions = []
            for pos in positions:
                contracts = float(pos.get('contracts', 0))
                if contracts != 0:
                    open_positions.append({
                        'symbol': pos['symbol'],
                        'side': 'LONG' if pos.get('side') == 'long' else 'SHORT',
                        'contracts': abs(contracts),
                        'entry_price': float(pos.get('entryPrice', 0)),
                        'mark_price': float(pos.get('markPrice', 0)),
                        'unrealized_pnl': float(pos.get('unrealizedPnl', 0)),
                        'leverage': int(pos.get('leverage') or 1),
                        'notional': float(pos.get('notional', 0)),
                        'margin': float(pos.get('initialMargin', 0)),
                        # 📥 (DECISION_LOG 343) Binance's liquidation price — None = not reported (never read as "no liquidation"); 0.0 on a
                        # LONG = the account covers a fall to zero (cross margin). The No-stop import's emergency stop is judged against it.
                        'liquidation_price': _liq_price(pos),
                    })
            
            return open_positions
        except Exception as e:
            logger.error(f"[BINANCE] Error fetching positions: {e}")
            return None

    async def get_position_for_symbol(self, symbol: str) -> Optional[Dict]:
        """Lightweight check: fetch position for a single symbol.
        Returns the position dict if open, None ONLY when Binance answered and there is no position. A FAILED read RAISES
        (Oct-2, DECISION_LOG 183): it used to return None as well, so "could not read" looked like "position gone" — the close
        path then booked a still-open trade as closed (its safety stop already cancelled), and the reconciler's per-symbol
        fallback, which only runs when the exchange is failing, closed every live row as EXTERNAL. Both callers already treat an
        exception as "still open"."""
        try:
            await self.load_markets()
            positions = await self.exchange.fetch_positions([symbol])
            for pos in positions:
                contracts = float(pos.get('contracts') or 0)
                if contracts != 0:
                    return {
                        'symbol': pos['symbol'],
                        'side': 'LONG' if pos.get('side') == 'long' else 'SHORT',
                        'contracts': abs(contracts),
                        'entry_price': float(pos.get('entryPrice', 0)),
                        'mark_price': float(pos.get('markPrice', 0)),
                        'unrealized_pnl': float(pos.get('unrealizedPnl', 0)),
                        'leverage': int(pos.get('leverage') or 1),
                        'liquidation_price': _liq_price(pos),   # 📥 (343) None = not reported
                    }
            return None
        except Exception as e:
            self._detect_ban(e)
            logger.error(f"[BINANCE] Error fetching position for {symbol}: {e}")
            raise

    async def get_funding_fees_usd(self, pair: str, start_ms: int, end_ms: int) -> Optional[float]:
        """Aug-24 M6: Σ FUNDING_FEE income for one symbol over [start_ms, end_ms] (negative = paid). None on error."""
        try:
            if _ban_until > 0 and time.time() < _ban_until:  # review I1: optional metadata — never sleep out a ban for it
                return None
            await self.load_markets()
            _sym = pair.replace('USDT', '/USDT:USDT') if '/' not in pair else pair
            _mid = self.exchange.market_id(_sym)
            rows = await self.exchange.fapiPrivateGetIncome({
                'symbol': _mid, 'incomeType': 'FUNDING_FEE',
                'startTime': int(start_ms), 'endTime': int(end_ms), 'limit': 1000,
            })
            return float(sum(float(r.get('income', 0) or 0) for r in (rows or [])))
        except Exception as e:
            logger.warning(f"[FUNDING] income fetch failed for {pair}: {e}")
            return None

    async def fetch_my_trades(self, symbol: str, limit: int = 5, since: Optional[int] = None) -> Optional[List[Dict]]:
        """Fetch recent trades for a symbol from Binance (since = startTime ms: trades from then on, oldest first).
        Returns list of trade dicts, or None on error."""
        try:
            await self.load_markets()
            trades = await self.exchange.fetch_my_trades(symbol, since=since, limit=limit)
            return [
                {
                    'price': float(t.get('price', 0)),
                    'amount': float(t.get('amount', 0)),
                    'cost': float(t.get('cost', 0)),
                    'side': t.get('side', ''),
                    'timestamp': t.get('timestamp'),
                    'datetime': t.get('datetime'),
                    'fee': t.get('fee', {}),
                    'order': t.get('order'),   # (321) the Binance orderId — the reconciler leaves the row's resting-TP fills out
                }
                for t in trades
            ]
        except Exception as e:
            logger.error(f"[BINANCE] Error fetching trades for {symbol}: {e}")
            return None

    # ── 🧾 (DECISION_LOG 329) auto-record Binance-app trades — RAW reads for services/app_trades.py ─────────────────────────────────────
    # (329 review I5) ALL of them run on a DEDICATED authenticated client (same keys, its OWN ccxt rate limiter), created lazily: the
    # recorder's 30-weight income pages are never queued in front of the bot's orders (trading client) nor of the scan / FRENZY kline reads
    # (public client). The ban state stays SHARED: services/app_trades._call runs BinanceService._detect_ban on every error of these calls
    # and checks get_ban_status() before each one. They RAISE on any error (never swallow) and never sleep out a ban.
    # Weights (Binance USDⓈ-M): income 30 · userTrades 5 · symbolConfig 5 · positionRisk 5 · klines limit 1000 → 5 · ticker price 1.
    def _recorder_client(self):
        """(DECISION_LOG 329 review I5) the app-trade recorder's own authenticated client (lazily created, closed in close())."""
        if getattr(self, 'recorder_exchange', None) is None:
            self.recorder_exchange = ccxt.binanceusdm({
                'apiKey': settings.binance_api_key, 'secret': settings.binance_api_secret, 'enableRateLimit': True, 'sandbox': False,
                'options': {'defaultType': 'future', 'adjustForTimeDifference': True}})
        return self.recorder_exchange

    def used_weight_1m(self) -> Optional[int]:
        """(DECISION_LOG 329) X-MBX-USED-WEIGHT-1M of the recorder client's last answer (IP-wide counter), None when absent."""
        h = getattr(getattr(self, 'recorder_exchange', None), 'last_response_headers', None) or {}
        try:
            for k, v in dict(h).items():
                if str(k).lower() == 'x-mbx-used-weight-1m':
                    return int(float(v))
        except (TypeError, ValueError):
            return None
        return None

    async def fetch_income_page(self, start_ms: int, end_ms: int, limit: int = 1000, symbol: Optional[str] = None,
                                income_type: Optional[str] = None) -> List[Dict]:
        """(DECISION_LOG 329) GET /fapi/v1/income, oldest first — ALL types by default (one call covers REALIZED_PNL + COMMISSION +
        FUNDING_FEE), or one symbol id / one income type. The caller keeps windows ≤ 7 days and pages on the last row's time (dedup on
        (incomeType, tranId, symbol, asset) — tranId alone is unique only within an income type). Raises on error."""
        q = {'startTime': int(start_ms), 'endTime': int(end_ms), 'limit': int(limit)}
        if symbol:
            q['symbol'] = str(symbol)
        if income_type:
            q['incomeType'] = str(income_type)
        rows = await self._recorder_client().fapiPrivateGetIncome(q)
        return list(rows or [])

    async def fetch_user_trades_page(self, symbol_id: str, start_ms: Optional[int] = None, end_ms: Optional[int] = None, limit: int = 1000,
                                     from_id: Optional[int] = None) -> List[Dict]:
        """(DECISION_LOG 329) GET /fapi/v1/userTrades for ONE symbol id (e.g. 'BTCUSDT'), oldest first: a time window ≤ 7 days, OR (Binance
        forbids both together) from_id = the next trade id — the lossless continuation of a full page. Raw rows (price, qty, side,
        realizedPnl, commission, commissionAsset, orderId, id, time, maker). Raises on error."""
        q = {'symbol': str(symbol_id), 'limit': int(limit)}
        if from_id is not None:
            q['fromId'] = int(from_id)
        else:
            q['startTime'], q['endTime'] = int(start_ms), int(end_ms)
        rows = await self._recorder_client().fapiPrivateGetUserTrades(q)
        return list(rows or [])

    async def _pricing_spend(self, weight: int):
        """💥 (574 review) the reduction-pricing reads share the app-trade recorder's budget size (services/app_trades.WeightBudget, its own
        rolling 60 s window) and stop — never sleep in the caller — when the IP-wide X-MBX-USED-WEIGHT-1M of the last answer is high."""
        from services.app_trades import WeightBudget, APP_HEADER_PAUSE
        b = getattr(self, '_pricing_budget', None)
        if b is None:
            b = self._pricing_budget = WeightBudget()
        await b.spend(int(weight))
        uw = self.used_weight_1m()
        if uw is not None and uw > APP_HEADER_PAUSE:
            raise RuntimeError(f"X-MBX-USED-WEIGHT-1M {uw} > {APP_HEADER_PAUSE} — pricing deferred")

    async def fetch_force_orders(self, symbol_id: str, start_ms: int, end_ms: int, limit: int = 100) -> List[Dict]:
        """💥 (DECISION_LOG 574) GET /fapi/v1/forceOrders for ONE symbol id: the account's FORCED orders (liquidation / ADL auto-close) in
        [start_ms, end_ms] (≤ 7 days; weight 20 with a symbol). Raw rows (orderId, side, executedQty, avgPrice, time, …). Raises on error
        and during an active ban (never sleeps one out)."""
        if _ban_until > time.time():
            raise RuntimeError("Binance ban active")
        if int(end_ms) - int(start_ms) > 7 * 86_400_000:
            raise ValueError("forceOrders window > 7 days")   # (574 review) the caller books it UNCLASSIFIED (the P&L stays right)
        q = {'symbol': str(symbol_id), 'startTime': int(start_ms), 'endTime': int(end_ms), 'limit': int(limit)}
        try:
            await self._pricing_spend(20)
            rows = await self._recorder_client().fapiPrivateGetForceOrders(q)
        except Exception as e:
            self._detect_ban(e)
            raise
        return list(rows or [])

    async def fetch_reduce_fills(self, symbol_id: str, start_ms: int, end_ms: int) -> List[Dict]:
        """💥 (DECISION_LOG 574) every userTrades row of ONE symbol in [start_ms, end_ms] (≤ 7 days per page window, full pages continued
        with fromId). Raises on error and during an active ban."""
        if _ban_until > time.time():
            raise RuntimeError("Binance ban active")
        out, a = [], int(start_ms)
        try:
            while a <= int(end_ms):
                b = min(int(end_ms), a + 7 * 86_400_000 - 1)
                await self._pricing_spend(5)
                page = await self.fetch_user_trades_page(symbol_id, start_ms=a, end_ms=b, limit=1000)
                out.extend(page)
                while len(page) >= 1000:
                    await self._pricing_spend(5)
                    page = await self.fetch_user_trades_page(symbol_id, from_id=int(page[-1]['id']) + 1, limit=1000)
                    page = [r for r in page if int(float(r.get('time') or 0)) <= b]
                    out.extend(page)
                a = b + 1
        except Exception as e:
            self._detect_ban(e)
            raise
        return out

    async def get_symbol_leverages(self) -> Dict[str, int]:
        """(DECISION_LOG 329) {symbol id: CURRENT leverage setting} from GET /fapi/v1/symbolConfig (all symbols, one call). The setting at
        record time, not necessarily the one a past trade used — rows record it as approximate. Raises on error."""
        res = await self._recorder_client().fapiPrivateGetSymbolConfig()
        out = {}
        for r in (res or []):
            try:
                out[str(r.get('symbol'))] = int(float(r.get('leverage')))
            except (TypeError, ValueError, AttributeError):
                continue
        return out

    async def get_net_positions(self) -> Dict[str, float]:
        """(DECISION_LOG 329) {symbol id: SIGNED net quantity} of every non-zero position (one-way mode: positionAmt, + long / − short) from
        the raw positionRisk endpoint (no market load). The recorder anchors each symbol's fill replay on it. Raises on error (never 'no
        positions' for a failed read)."""
        cli = self._recorder_client()
        fn = getattr(cli, 'fapiPrivateV3GetPositionRisk', None) or getattr(cli, 'fapiPrivateV2GetPositionRisk')
        res = await fn()
        if not isinstance(res, list):
            raise ValueError("positionRisk answer is not a list")
        out = {}
        for r in res:
            sid = str(r.get('symbol') or '')
            amt = float(r['positionAmt'])                  # a malformed row raises — never read as flat
            if sid and amt != 0:
                out[sid] = out.get(sid, 0.0) + amt
        return out

    async def fetch_bnb_1m_closes(self, start_ms: int, limit: int = 1000) -> List[Tuple[int, float]]:
        """(DECISION_LOG 329) BNBUSDT perpetual 1m klines from start_ms: [(open ms, close)] — BNB-paid commissions → USDT at the fill's
        minute. Raises on error."""
        raw = await self._recorder_client().fapiPublicGetKlines({'symbol': 'BNBUSDT', 'interval': '1m', 'startTime': int(start_ms),
                                                                 'limit': int(limit)})
        return [(int(r[0]), float(r[4])) for r in raw or []]

    async def fetch_bnb_price_raw(self) -> float:
        """(DECISION_LOG 329 review) the current BNBUSDT perpetual price (the estimate fallback) — raises on error / a non-positive price."""
        r = await self._recorder_client().fapiPublicGetTickerPrice({'symbol': 'BNBUSDT'})
        px = float((r or {}).get('price'))
        if not (px > 0):
            raise ValueError(f"BNB price {px}")
        return px

    async def fetch_funding_rate(self, symbol: str, max_age_s: Optional[float] = None) -> Optional[float]:
        """Fetch the current funding rate for a futures symbol (Exploration Analytics, Apr 28).

        Returns the rate as a decimal (e.g., 0.0001 = 0.01%) or None on error.
        Cached per-symbol for 8h to match Binance's funding interval — first call
        per scan-cycle hits the API, subsequent same-symbol calls within 8h reuse.
        max_age_s (🩳 DECISION_LOG 348): a cached rate older than this is re-read (FLATBASE_SHORT stamps the rate AT its entry — hourly-
        funding pumps move it within the hour); None = the 8 h cache as before.
        """
        try:
            now = time.time()
            cached = self._funding_rate_cache.get(symbol)
            if cached:
                rate, fetched_at = cached
                _ttl = self._funding_rate_ttl_seconds if max_age_s is None else min(self._funding_rate_ttl_seconds, float(max_age_s))
                if (now - fetched_at) < _ttl:
                    return rate

            await self.load_public_markets()
            data = await self.public_exchange.fetch_funding_rate(symbol)
            if data is None:
                return None
            rate = data.get('fundingRate')
            if rate is None:
                return None
            rate_f = float(rate)
            self._funding_rate_cache[symbol] = (rate_f, now)
            return rate_f
        except Exception as e:
            logger.warning(f"[BINANCE] Error fetching funding rate for {symbol}: {e}")
            return None

    async def fetch_funding_for_guard(self, symbol: str, max_age_s: float = 300.0, timeout_s: float = 4.0,
                                      stale_max_s: float = 3600.0) -> Tuple[Optional[float], str]:
        """🛡 (DECISION_LOG 770) the funding rate an entry GUARD decides on → (rate decimal or None, source). One slow request must not switch
        a filter off (CLO 12-17 01:45 UTC: the single 4 s read timed out, DIST_CRASH_FUNDING failed open, a coin at +0.0725 % funding was
        shorted and stopped −6.32 %; the post-fill stamp read it 8 s later).
          ① the usual read (fetch_funding_rate, ≤ max_age_s fresh, ≤ timeout_s)            → 'live'
          ② a second premiumIndex read (fetch_funding_next — its own request, weight 1; the SAME throttled ccxt client, so a backed-up
             request queue can delay it too — ③ covers that)                                  → 'premium'
          ③ the newest rate either cache holds when ≤ stale_max_s old                      → 'cache'
          else (None, 'unread'). Both reads return premiumIndex lastFundingRate (ccxt maps it to fundingRate). Never raises."""
        try:
            r = await asyncio.wait_for(self.fetch_funding_rate(symbol, max_age_s=max_age_s), timeout_s)
            if r is not None and math.isfinite(float(r)):
                return float(r), 'live'
        except Exception:
            pass
        try:
            n = await asyncio.wait_for(self.fetch_funding_next(symbol, max_age_s=60.0), timeout_s)
            if n and n[0] is not None and math.isfinite(float(n[0])):
                return float(n[0]), 'premium'
        except Exception:
            pass
        try:
            now, best = time.time(), None
            c = self._funding_rate_cache.get(symbol)
            if c and c[0] is not None and math.isfinite(float(c[0])) and 0 <= now - c[1] <= stale_max_s:
                best = (c[1], float(c[0]))
            c2 = (getattr(self, '_funding_next_cache', None) or {}).get(symbol)
            if c2 and c2[0] is not None and math.isfinite(float(c2[0])) and 0 <= now - c2[2] <= stale_max_s and (best is None or c2[2] > best[0]):
                best = (c2[2], float(c2[0]))   # (deep review) a non-finite entry never wins the 'newest' pick over a valid one
            if best is not None:
                return best[1], 'cache'
        except Exception:
            pass
        return None, 'unread'

    async def fetch_funding_next(self, symbol: str, max_age_s: float = 60.0):
        """💸 (DECISION_LOG 566) → (rate decimal, next settlement ms) from the public premiumIndex (lastFundingRate + nextFundingTime), cached
        per symbol ≤ max_age_s (one request per pair per minute at most; weight 1). None on any error / missing field (the guard fails open)."""
        try:
            now = time.time()
            cache = getattr(self, '_funding_next_cache', None)
            if cache is None:
                cache = self._funding_next_cache = {}
            hit = cache.get(symbol)
            if hit and hit[0] is None and (now - hit[2]) < 30.0:   # (565 review) a recent failure is cached 30 s — never a request per open
                return None
            if hit and hit[0] is not None and (now - hit[2]) < max_age_s and (hit[1] is None or hit[1] > now * 1000):
                return hit[0], hit[1]
            if _ban_until > now:   # (565 review) an active 418 / 429 ban → no request (fail-open)
                return None
            await self.load_public_markets()
            raw_sym = symbol.replace('/USDT:USDT', 'USDT').replace('/', '')
            data = await self.public_exchange.fapiPublicGetPremiumIndex({'symbol': raw_sym})
            if isinstance(data, list):
                data = data[0] if data else None
            if not data:
                return None
            rate, nxt = data.get('lastFundingRate'), data.get('nextFundingTime')
            if rate is None or nxt is None:
                return None
            out = (float(rate), int(float(nxt)))
            cache[symbol] = (out[0], out[1], now)
            return out
        except Exception as e:
            try:
                self._detect_ban(e)   # (565 review) a 418 / 429 here is recorded like every other request
            except Exception:
                pass
            try:
                self._funding_next_cache[symbol] = (None, None, time.time())
            except Exception:
                pass
            logger.warning(f"[BINANCE] funding next read failed for {symbol}: {str(e)[:80]}")
            return None


# Global service instance
binance_service = BinanceService()
