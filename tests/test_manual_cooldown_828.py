"""⏳ (DECISION_LOG 828) a manual / imported / app-recorded trade never starts the bot's same-pair re-entry wait; a bot trade still does."""
import asyncio
from datetime import datetime, timedelta
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from sqlalchemy.pool import StaticPool
from models import Base, Order
from services.trading_engine import _last_bot_close_query, TradingEngine
import inspect

NOW = datetime(2026, 12, 24, 13, 30, 40)


def _found(rows, paper=False):
    async def go():
        eng = create_async_engine("sqlite+aiosqlite://")
        async with eng.begin() as c:
            await c.run_sync(Base.metadata.create_all)
        async with async_sessionmaker(eng, expire_on_commit=False)() as db:
            for k in rows:
                db.add(Order(**{**dict(pair="ZILUSDT", direction="SHORT", status="CLOSED", is_paper=False, entry_price=1.0, quantity=1.0, investment=1.0, leverage=5.0,
                                       notional_value=5.0, confidence="STRONG_BUY", opened_at=NOW - timedelta(hours=1), closed_at=NOW - timedelta(minutes=1)), **k}))
            await db.commit()
            r = (await db.execute(_last_bot_close_query("ZILUSDT", paper, NOW - timedelta(minutes=5)))).scalar_one_or_none()
        await eng.dispose()
        return r.entry_strategy if r is not None else "none"
    return asyncio.run(go())


def test_only_a_bot_trade_starts_the_wait():
    man, bot = dict(entry_strategy="MANUAL"), dict(entry_strategy="FRENZY_WILLY_HT")
    assert _found([man]) == "none"
    assert _found([dict(man, import_source="BINANCE_APP")]) == "none"
    assert _found([dict(bot, import_source="BINANCE_APP_HISTORY")]) == "none"
    assert _found([bot]) == "FRENZY_WILLY_HT"
    assert _found([dict(entry_strategy=None)]) is None                                                       # a legacy momentum row still counts
    # a newer manual close never hides the bot's own close 3 minutes ago
    assert _found([dict(bot, closed_at=NOW - timedelta(minutes=3)), man]) == "FRENZY_WILLY_HT"


def test_scope_of_the_wait_is_unchanged():
    bot = dict(entry_strategy="EXHAUSTION_SHORT")
    assert _found([dict(bot, closed_at=NOW - timedelta(minutes=6))]) == "none"
    assert _found([dict(bot, pair="ARPAUSDT")]) == "none" and _found([dict(bot, status="OPEN", closed_at=None)]) == "none"
    assert _found([bot], paper=True) == "none" and _found([dict(bot, is_paper=True)], paper=True) == "EXHAUSTION_SHORT"


def test_leftover_check_after_a_manual_close(monkeypatch):
    """review: coins still held on Binance right after a manual close → the bot entry is refused; unreadable → refused; else no extra read."""
    import services.trading_engine as T

    def go(held, **k):
        async def run():
            eng = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)
            async with eng.begin() as c:
                await c.run_sync(Base.metadata.create_all)
            mk = async_sessionmaker(eng, expire_on_commit=False)
            async with mk() as db:
                db.add(Order(**{**dict(pair="ZILUSDT", direction="SHORT", status="CLOSED", is_paper=False, entry_price=1.0, quantity=1.0, investment=1.0, leverage=5.0,
                                       notional_value=5.0, confidence="STRONG_BUY", entry_strategy="MANUAL", closed_at=datetime.utcnow() - timedelta(minutes=1)), **k}))
                await db.commit()
            monkeypatch.setattr(T, "AsyncSessionLocal", mk)
            e, reads = object.__new__(TradingEngine), []

            async def _read(sym):
                reads.append(sym)
                if isinstance(held, Exception):
                    raise held
                return held
            e._add_pos_read = _read
            out = await e._manual_leftover("ZILUSDT", "ZIL/USDT:USDT")
            await eng.dispose()
            return out, len(reads)
        return asyncio.run(run())
    assert go((None, 0.0, None)) == (None, 1)
    assert "still holds SHORT 200" in go(("SHORT", 200.0, 1.0))[0]
    assert "could not be read" in go(None)[0] and "could not be checked" in go(TimeoutError())[0]
    for other in (dict(entry_strategy="EXHAUSTION_SHORT"), dict(closed_at=datetime.utcnow() - timedelta(minutes=9)), dict(pair="ARPAUSDT"), dict(is_paper=True)):
        assert go(("SHORT", 200.0, 1.0), **other) == (None, 0)


def test_order_of_the_checks():
    src = inspect.getsource(TradingEngine.open_position)
    assert src.index("rtp_preopen_clear(") < src.index("Already have open position") < src.index("_last_bot_close_query(")
    k = src.index("self._manual_leftover(pair, symbol, after_ht_tp=_after_ht_tp)")
    assert src.index("[DEPTH_GUARD]") < k < src.index("self._try_maker_entry(") and "return None" in src[k:k + 700]
    for order in ("create_capped_entry(", "create_market_order("):                                         # no entry order is sent before the check
        assert order in src[k:] and order not in src[:k]
