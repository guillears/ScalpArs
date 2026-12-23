"""🛡 DECISION_LOG 816: the resting exchange stop watches the traded price (the bot's own stop does too), and a fired one is recorded as
BACKSTOP_STOP. Live DIAUSDT 12-23: the mark price fired it while the traded price never reached the bot's stop. No network."""
import asyncio, os, sys
from datetime import datetime, timedelta
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///./_x.db")
import pytest
from services.golive_guards import algo_order_fired, algo_status_resting


def _svc(errors=()):
    from services.binance_service import BinanceService
    b = BinanceService.__new__(BinanceService); sent, errs = [], list(errors)
    class Ex:
        async def fapiPrivatePostAlgoOrder(self, p):
            sent.append(dict(p))
            if errs:
                raise RuntimeError(errs.pop(0))
            return {"algoId": 77}
        async def fapiPrivateDeleteAlgoOpenOrders(self, p):
            return {}
    class Pub:
        def price_to_precision(self, s, p):
            return f"{p:.4f}"
    async def _ok():
        return None
    b.exchange, b.public_exchange, b._check_ban, b._detect_ban = Ex(), Pub(), _ok, lambda e: None
    return b, sent


@pytest.mark.parametrize("errors,n", [((), 1), (("binance -4130 an open stop already exists",), 2)])
def test_both_placements_watch_the_traded_price(errors, n):
    b, sent = _svc(errors)
    assert asyncio.run(b.place_backstop_stop("DIAUSDT", "SHORT", 0.2445008895)) == "77" and len(sent) == n
    for p in sent:
        assert p["workingType"] == "CONTRACT_PRICE" and p["closePosition"] == "true" and p["type"] == "STOP_MARKET"
        assert p["side"] == "BUY" and p["triggerPrice"] == "0.2445" and p["priceProtect"] == "TRUE" and "quantity" not in p


@pytest.mark.parametrize("ans,fired", [
    ({"algoStatus": "FINISHED", "actualOrderId": "123"}, True), ({"algoStatus": "TRIGGERED", "actualOrderId": ""}, True),
    ({"algoStatus": "SOMETHING_NEW", "actualOrderId": 987}, True), ({"algoStatus": "NEW", "actualOrderId": ""}, False),
    ({"algoStatus": "CANCELED", "actualOrderId": ""}, False), ({"algoStatus": "CANCELED", "actualOrderId": "0"}, False),
    ({"algoStatus": "EXPIRED"}, False), ({"algoStatus": "NEW", "actualOrderId": None}, False), ({}, False), (None, False), ("x", False)])
def test_fired_rule(ans, fired):
    assert algo_order_fired(ans) is fired
    assert not (fired and algo_status_resting(ans))


@pytest.mark.parametrize("ans,reason,cancelled", [
    ({"algoStatus": "FINISHED", "actualOrderId": "123", "actualPrice": "0.2395"}, "BACKSTOP_STOP", False),
    ({"algoStatus": "CANCELED", "actualOrderId": ""}, "EXTERNAL_CLOSE", True), (None, "EXTERNAL_CLOSE", True)])
def test_reconciler_names_a_fired_stop(monkeypatch, ans, reason, cancelled):
    from tests.test_resting_tp import _reconcile_setup, _row_with_rtp
    row = _row_with_rtp(opened_at=datetime.utcnow() - timedelta(minutes=9), backstop_algo_id="B1")
    main, T, eng, engine, S, seed, read, log, blocks = _reconcile_setup(monkeypatch, [row], cancel="canceled", fetch=None)
    async def _q(aid):
        assert aid == "B1"; return ans
    monkeypatch.setattr(T.binance_service, "query_backstop_stop", _q)
    async def go():
        await seed()
        async with S() as s:
            await main._close_orphan_orders(s, set())
        r = await read(); await engine.dispose(); return r
    r = asyncio.run(go())
    assert r[1].status == "CLOSED" and r[1].close_reason == reason
    assert any(x[0] == "bk_cancel" for x in log) is cancelled


@pytest.mark.parametrize("answers,reason,reads", [
    ([None, {"algoStatus": "FINISHED", "actualOrderId": "9"}], "BACKSTOP_STOP", 2),      # one slow answer, then the truth
    ([RuntimeError("x"), RuntimeError("x")], "EXTERNAL_CLOSE", 2)])                       # never readable: booked, never lost
def test_unreadable_status_is_read_once_more(monkeypatch, answers, reason, reads):
    from tests.test_resting_tp import _reconcile_setup, _row_with_rtp
    row = _row_with_rtp(opened_at=datetime.utcnow() - timedelta(minutes=9), backstop_algo_id="B1")
    main, T, eng, engine, S, seed, read, log, blocks = _reconcile_setup(monkeypatch, [row], cancel="canceled", fetch=None)
    seq, n = list(answers), []
    async def _q(aid):
        n.append(aid); v = seq.pop(0)
        if isinstance(v, Exception):
            raise v
        return v
    monkeypatch.setattr(T.binance_service, "query_backstop_stop", _q)
    async def go():
        await seed()
        async with S() as s:
            await main._close_orphan_orders(s, set())
        r = await read(); await engine.dispose(); return r
    r = asyncio.run(go())
    assert r[1].status == "CLOSED" and r[1].close_reason == reason and len(n) == reads
