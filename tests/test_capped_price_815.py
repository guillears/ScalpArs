"""📖🧢 (DECISION_LOG 815) a capped entry books its real average fill, never the limit that stood in for a missing one."""
import asyncio

import pytest

from tests.test_capped_entry import _Ex, _bs

OID, PX, TRUE, QTY = '3676', 0.01396, 0.01398, 132074.0


class _Fx(_Ex):
    def __init__(self, *a, trades=None, **k):
        super().__init__(*a, **k)
        self.trades, self.reads, self.trade_reads = trades, 0, 0

    async def fetch_order(self, *a, **k):
        self.reads += 1
        return await super().fetch_order(*a, **k)

    async def fetch_my_trades(self, symbol, params=None):
        self.trade_reads += 1
        assert params == {'orderId': OID}
        if self.trades is None:
            raise RuntimeError("down")
        return self.trades


def _o(avg, status='closed', filled=QTY):
    return {'id': OID, 'status': status, 'filled': filled, 'average': avg}


def _go(monkeypatch, ex, st=None):
    bs = _bs(monkeypatch, ex)
    monkeypatch.setattr(type(bs), '_CAP_PX_GAP_S', 0.001)
    st = {} if st is None else st
    return asyncio.run(bs.create_capped_entry("BANK/USDT:USDT", "sell", QTY, PX, wait_s=0.05, poll_s=0.01, status=st)), st


@pytest.mark.parametrize('reply', [None, 0, PX])
def test_bank_missing_or_limit_average_is_read_again(monkeypatch, reply):
    ex = _Fx(_o(reply), [_o(TRUE)])
    r, st = _go(monkeypatch, ex)
    assert r['price'] == st['average'] == TRUE and r['amount'] == r['immediate'] == QTY and ex.reads == 1 and not ex.cancelled


def test_a_good_average_costs_no_extra_read(monkeypatch):
    ex = _Fx(_o(TRUE), [_o(0.5)])
    assert _go(monkeypatch, ex)[0]['price'] == TRUE and ex.reads == 0


def test_a_real_fill_at_the_limit_stays(monkeypatch):
    ex = _Fx(_o(PX), [_o(PX)], trades=[{'order': OID, 'price': PX, 'amount': QTY}])
    assert _go(monkeypatch, ex)[0]['price'] == PX and ex.reads == 1 and ex.trade_reads == 1
    assert _go(monkeypatch, _Fx(_o(PX), [_o(PX)]))[0]['price'] == PX                         # trades unreadable: the order's own answer stays


def test_an_order_that_repeats_the_limit_is_checked_against_its_trades(monkeypatch):
    ex = _Fx(_o(PX), [_o(PX)], trades=[{'order': OID, 'price': TRUE, 'amount': QTY}])
    assert _go(monkeypatch, ex)[0]['price'] == TRUE


def test_a_stale_partial_read_is_never_the_price(monkeypatch):
    ex = _Fx(_o(0), [_o(0.0145, 'open', 10.0), _o(TRUE)])
    r, _ = _go(monkeypatch, ex)
    assert r['price'] == TRUE and r['amount'] == QTY and ex.reads == 2


def test_partial_fill_then_settle(monkeypatch):
    half = QTY / 2

    class _Part(_Fx):                                          # open until cancelled; the first terminal read has no average yet
        async def fetch_order(self, *a, **k):
            self.reads += 1
            self.after = getattr(self, 'after', 0) + bool(self.cancelled)
            return _o(0, 'open', half) if not self.cancelled else _o(TRUE if self.after > 1 else 0, 'canceled', half)
    ex = _Part(_o(0, 'open', half), [])
    r, _ = _go(monkeypatch, ex)
    assert r['amount'] == r['immediate'] == half and r['price'] == TRUE and ex.cancelled


def test_a_rate_limit_stops_the_reads(monkeypatch):
    import ccxt.async_support as c
    from services import binance_service as B
    monkeypatch.setattr(B.binance_service, '_detect_ban', lambda e: None)
    for err in (c.RateLimitExceeded("429"), c.DDoSProtection("418")):
        ex = _Fx(_o(0), [_o(0)], fetch_fails=err)
        assert _go(monkeypatch, ex)[0]['price'] == PX and ex.reads == 1 and ex.trade_reads == 0


def test_send_raised_recovery_reads_the_price(monkeypatch):
    ex = _Fx({}, [_o(0), _o(TRUE)], send_raises=True)
    r, st = _go(monkeypatch, ex)
    assert r['id'] == OID and r['price'] == TRUE and r['amount'] == r['immediate'] == QTY and st['filled'] == QTY


def test_a_cancel_in_the_recovery_read_never_settles_again(monkeypatch):
    class _Late(_Fx):
        async def fetch_order(self, *a, **k):
            if self.reads >= 1:                                # the price read hangs; a second settle would lose the fill
                self.reads += 1
                await asyncio.sleep(30)
            return await super().fetch_order(*a, **k)
    ex, st = _Late({}, [_o(0)], send_raises=True), {}
    bs = _bs(monkeypatch, ex)

    async def go():
        t = asyncio.create_task(bs.create_capped_entry("BANK/USDT:USDT", "sell", QTY, PX, wait_s=0.05, poll_s=0.01, status=st))
        while ex.reads < 2:
            await asyncio.sleep(0.01)
        n = len(ex.cancelled)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        assert len(ex.cancelled) == n
    asyncio.run(go())
    assert st['filled'] == QTY and ex.reads == 2


def test_late_average_then_trades(monkeypatch):
    ex = _Fx(_o(0), [_o(0), _o(None), _o(TRUE)])
    assert _go(monkeypatch, ex)[0]['price'] == TRUE and ex.reads == 3
    tr = [{'order': OID, 'price': 0.01398, 'amount': 100000.0}, {'order': OID, 'price': 0.01397, 'amount': 32074.0},
          {'order': 'other', 'price': 9.0, 'amount': 5.0}]
    r, _ = _go(monkeypatch, _Fx(_o(0), [_o(0)], trades=tr))
    assert r['price'] == pytest.approx((0.01398 * 100000 + 0.01397 * 32074) / QTY)


def test_unreadable_or_partial_trades_keep_the_limit(monkeypatch):
    for tr in (None, [], [{'order': OID, 'price': TRUE, 'amount': 10.0}]):
        r, _ = _go(monkeypatch, _Fx(_o(0), [_o(0)], trades=tr))
        assert r['price'] == PX and r['amount'] == QTY


def test_bounded_when_binance_hangs(monkeypatch):
    class _Hang(_Fx):
        async def fetch_order(self, *a, **k):
            await asyncio.sleep(30)
    ex = _Hang(_o(0), [_o(0)])
    bs = _bs(monkeypatch, ex)
    monkeypatch.setattr(type(bs), '_CAP_PX_MAX_S', 0.05)
    assert _go(monkeypatch, ex)[0]['price'] == PX


def test_a_cancel_during_the_read_keeps_the_fill_for_the_flatten(monkeypatch):
    class _Hang(_Fx):
        async def fetch_order(self, *a, **k):
            self.reads += 1
            await asyncio.sleep(30)
    ex, st = _Hang(_o(0), [_o(0)]), {}
    bs = _bs(monkeypatch, ex)

    async def go():
        t = asyncio.create_task(bs.create_capped_entry("BANK/USDT:USDT", "sell", QTY, PX, wait_s=0.05, poll_s=0.01, status=st))
        await asyncio.sleep(0.05)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    asyncio.run(go())
    assert st['filled'] == QTY and st['average'] == PX and ex.reads == 1 and not ex.cancelled


def test_nothing_filled_or_unconfirmed_is_left_alone(monkeypatch):
    ex = _Fx(_o(0), [_o(TRUE)])
    bs = _bs(monkeypatch, ex)
    for st in (dict(filled=0.0, average=PX, id=OID), dict(filled=QTY, average=PX, id=OID, unconfirmed=True), dict(filled=QTY, average=PX, id=None)):
        asyncio.run(bs._cap_true_price("BANK/USDT:USDT", PX, st))
        assert st['average'] == PX
    assert ex.reads == 0
