"""🌡 (DECISION_LOG 814) dashboard cards share one Binance account read; trading and NAV reads stay fresh."""
import asyncio
import inspect
import time

import main
from services.binance_service import BinanceService


def _svc(ok=True, delay=0.01):
    s = BinanceService.__new__(BinanceService)
    s.reads = 0

    async def get_balance():
        s.reads += 1
        n = s.reads
        await asyncio.sleep(delay)
        out = {'ok': ok, 'usdt_total': float(n)}
        if ok:
            s._last_balance_payload = dict(out, _ts=time.time())
        return out
    s.get_balance = get_balance
    return s


def test_overlapping_calls_share_one_read():
    async def go():
        s = _svc()
        a, b = await asyncio.gather(s.get_balance_shared(), s.get_balance_shared(4.0))
        assert s.reads == 1 and a['usdt_total'] == b['usdt_total'] == 1.0
        a['usdt_total'] = -1                                   # a caller's edit never reaches the others
        assert b['usdt_total'] == 1.0 and (await s.get_balance_shared(4.0))['usdt_total'] == 1.0
    asyncio.run(go())


def test_reuse_only_when_asked_and_young():
    async def go():
        s = _svc()
        await s.get_balance_shared()
        await s.get_balance_shared(4.0)
        assert s.reads == 1                                    # young payload reused
        await s.get_balance_shared()
        assert s.reads == 2                                    # /api/balance: never an older balance
        s._last_balance_payload_raw['_ts'] -= 4.5
        await s.get_balance_shared(4.0)
        assert s.reads == 3                                    # too old
        s._last_balance_payload_raw['_ts'] = time.time() + 60
        await s.get_balance_shared(4.0)
        assert s.reads == 4                                    # clock stepped back: never trusted
    asyncio.run(go())


def test_failed_read_is_not_kept():
    async def go():
        s = _svc(ok=False)
        assert (await s.get_balance_shared(4.0))['ok'] is False
        await s.get_balance_shared(4.0)
        assert s.reads == 2
    asyncio.run(go())


def test_a_cancelled_card_does_not_cancel_the_other():
    async def go():
        s = _svc(delay=0.05)
        a = asyncio.create_task(s.get_balance_shared())
        await asyncio.sleep(0.01)
        b = asyncio.create_task(s.get_balance_shared())
        await asyncio.sleep(0.01)
        a.cancel()
        assert (await b)['ok'] and s.reads == 1
    asyncio.run(go())


def test_only_dashboard_reads_share(monkeypatch):
    """Behaviour, live mode: fresh=True (NAV writes, share pricing) calls only get_balance; fresh=False only the shared read."""
    import pytest
    calls, ok = [], [True]

    def payload(name):
        calls.append(name)
        return {'ok': ok[0], 'usdt_free': 90.0, 'usdt_total': 100.0, 'usdt_margin_balance': 100.0, 'usdt_unrealized': 0.0,
                'usdt_initial_margin': 10.0, 'bnb_total': 1.0}

    async def fresh_read():
        return payload('fresh')

    async def shared_read(max_age_s=0.0):
        return payload(('shared', max_age_s))

    async def px():
        return 5.0

    async def init(db):
        return None

    class _DB:
        async def execute(self, *a, **k):
            class R:
                def scalars(self):
                    return self

                def all(self):
                    return []
            return R()
    monkeypatch.setattr(main.binance_service, 'get_balance', fresh_read)
    monkeypatch.setattr(main.binance_service, 'get_balance_shared', shared_read)
    monkeypatch.setattr(main.binance_service, 'get_bnb_price', px)
    monkeypatch.setattr(main.trading_engine, 'initialize', init)
    monkeypatch.setattr(main.trading_engine, 'is_paper_mode', False)
    assert asyncio.run(main._get_portfolio_value(_DB())) == 105.0 and calls == ['fresh']
    calls.clear()
    assert asyncio.run(main._portfolio_components(_DB(), fresh=False))['total_equity'] == 105.0
    assert calls == [('shared', main.DASH_BALANCE_MAX_AGE_S)] and main.DASH_BALANCE_MAX_AGE_S < 5.0
    ok[0] = False
    for fresh in (True, False):
        with pytest.raises(RuntimeError):
            asyncio.run(main._portfolio_components(_DB(), fresh=fresh))


def test_the_engine_never_uses_the_shared_read():
    import services.trading_engine as te
    assert "get_balance_shared" not in inspect.getsource(te)                                 # orders and sizing: always fresh
