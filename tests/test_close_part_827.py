"""✂ (DECISION_LOG 827) closing a part of an open manual / imported live trade from the page."""
import asyncio, json, os, shutil, subprocess
import pytest
from services.position_size_adopt import part_close_qty, part_close_values, fold_partial
from tests.test_exit_override import _setup, ROOT
UI = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
ROW = dict(entry_strategy="MANUAL", manual_exit_mode="FIXED", direction="SHORT", leverage=5.0, entry_price=1.0, quantity=1000.0, investment=200.0, notional_value=1000.0,
           entry_fee=0.45, pattern_fixed_sl_pct=-4.0, pattern_fixed_tp_pct=1.5, protective_tp_order_id="T1", resting_tp_price=0.985, backstop_algo_id="A1")


def test_pure_sizes_and_money():
    assert part_close_qty(1000, 50, 1, 1.0, 5) == 500 and part_close_qty(7, 50, 1, 10, 5) == 3 and part_close_qty(0.3, 33, 0.001, 1000, 5) == 0.099
    for bad in ((1000, 0, 1, 1, 5), (1000, 96, 1, 1, 5), (1000, None, 1, 1, 5), (1000, "x", 1, 1, 5), (1000, 50, 1, None, 5), (8, 50, 1, 1, 5), (100, 95, 1, 1, 5)):
        with pytest.raises(ValueError):
            part_close_qty(*bad)
    m = part_close_values("SHORT", 1000, 1.0, 200, 0.45, 400, 0.98, 0.00045)
    assert m["quantity"] == 600 and m["investment"] == pytest.approx(120) and m["entry_fee"] == pytest.approx(0.27) and m["realised"] == pytest.approx(8.0)
    assert m["fee"] == pytest.approx(0.18 + 400 * 0.98 * 0.00045)
    # part + rest = the whole trade closed in two pieces: nothing lost, nothing counted twice
    rest = (1.0 - 1.02) * 600 - m["entry_fee"] - 600 * 1.02 * 0.00045
    whole = 8.0 - 12.0 - 0.45 - (400 * 0.98 + 600 * 1.02) * 0.00045
    assert fold_partial(rest, 600, 1.0, m["realised"] - m["fee"], 400)[0] == pytest.approx(whole, abs=1e-4)
    assert part_close_values("LONG", 1000, 1.0, 200, 0, 500, 1.1, 0)["realised"] == pytest.approx(50)


def _go(monkeypatch, pct=40, expect=1000.0, paper=False, fill=None, pos_after=None, withdraw="withdrawn", pre=("SHORT", 1000.0, 1.0), after=None, twice=False, during=None, **row):
    run, T = _setup(monkeypatch, paper=paper, price=0.98, **{**ROW, **row})
    log = []

    async def close_position(sym, side, amt):
        log.append(("order", sym, side, amt, T._close_lock.locked()))
        if during:
            await during(T)
        return {"id": "9", "price": 0.98, "filled": amt} if fill is None else fill
    monkeypatch.setattr(T.binance_service, "close_position", close_position)
    monkeypatch.setattr(T, "MANUAL_FILL_POLL_S", 0)
    monkeypatch.setattr(T.config.trading_config, "taker_fee", 0.00045, raising=False)

    async def go(eng, db, oid):
        async def _px(p, s): return 0.98
        async def _wd(i, why): log.append(("withdraw",)); return withdraw
        async def _heal(i): log.append(("heal", oid in eng._add_hold))
        async def _read(s):
            if not any(x[0] == "order" for x in log):
                log.append(("precheck",))
                return pre if pre != "FAIL" else None
            return pos_after
        async def _fund(o, px): return (-1.25, 777)
        eng._add_live_price, eng._rtp_withdraw, eng._rtp_heal, eng._add_pos_read, eng._funding_at_close = _px, _wd, _heal, _read, _fund
        eng._add_market_limits = lambda s: (1.0, 5.0)
        T._open_orders_cache["FOOUSDT"] = [{"id": oid, "quantity": 1000.0, "entry_fee": 0.45}]
        err = None
        try:
            out = await eng.close_part(db, oid, pct, expect)
            if twice:
                await eng.close_part(db, oid, pct, expect)
            if after:
                await after(eng, db, oid, T)
        except (ValueError, RuntimeError) as e:
            err = f"{type(e).__name__}: {e}"; out = None
        o = (await db.execute(T.select(T.Order).execution_options(populate_existing=True))).scalar_one()
        import models
        tx = (await db.execute(T.select(models.Transaction))).scalars().all()
        ci = T._open_orders_cache.pop("FOOUSDT")[0]
        assert not eng._add_hold and not T._close_lock.locked()                          # never left held
        return out, err, o, tx, ci
    return asyncio.run(run(go)), log


def test_a_part_is_closed_and_the_rest_keeps_its_exit(monkeypatch):
    (out, err, o, tx, ci), log = _go(monkeypatch)
    assert err is None and [x[0] for x in log] == ["withdraw", "precheck", "order", "heal"] and log[2][1:] == ("FOO/USDT:USDT", "SHORT", 400.0, True)   # under the close lock
    assert log[3] == ("heal", False) and o.status == "OPEN" and not o.closing_in_progress
    assert (o.quantity, o.entry_price, o.pattern_fixed_sl_pct, o.pattern_fixed_tp_pct, o.backstop_algo_id) == (600.0, 1.0, -4.0, 1.5, "A1")
    assert o.investment == pytest.approx(120) and o.notional_value == pytest.approx(600) and o.entry_fee == pytest.approx(0.27)
    assert o.partial_closed_qty == 400 and o.partial_realized_pnl_usd == pytest.approx(8.0) and o.partial_fee_usd == pytest.approx(0.3564, abs=1e-4)
    assert o.funding_fee_usd == -1.25 and o.funding_accrued_ms == 777 and o.partial_priced_until_ms > 1e12 and not o.partial_unpriced_qty and o.size_adopted_at is None
    assert ci["quantity"] == 600 and ci["entry_fee"] == pytest.approx(0.27)                # the monitor's row follows at once
    assert [(t.action, t.quantity, t.price) for t in tx] == [("PART_CLOSE_SHORT", 400.0, 0.98)] and out["closed_pct"] == 40 and out["realised"] == 7.64
    from services.trading_engine import pnl_pct_net
    assert pnl_pct_net("SHORT", 1, 1000, .45, .985, .00045) == pytest.approx(pnl_pct_net("SHORT", 1, 600, o.entry_fee, .985, .00045))   # every % level at the same price


def test_double_click_and_refusals_send_nothing_more(monkeypatch):
    (_, err, o, _, _), log = _go(monkeypatch, twice=True)
    assert "just changed" in err and o.quantity == 600 and sum(x[0] == "order" for x in log) == 1
    for kw, word in ((dict(paper=True), "live trades only"), (dict(entry_strategy="EXHAUSTION_SHORT"), "one piece"), (dict(closing_in_progress=True), "being closed"),
                     (dict(resting_tp_filled_qty=5.0), "filled in part"), (dict(partial_unpriced_qty=5.0), "priced"), (dict(pct=100), "1 and 95"), (dict(withdraw="FILLED"), "already filled"),
                     (dict(withdraw="failed"), "could not be cancelled"), (dict(pre=("SHORT", 5.0, 1.0)), "Binance holds"), (dict(pre=(None, 0.0, None)), "no position"), (dict(pre="FAIL"), "could not read")):
        (_, err, o, tx, _), log = _go(monkeypatch, **kw)
        assert word in err and err.startswith("ValueError") and o.quantity == 1000 and not tx and not any(x[0] == "order" for x in log), (kw, err)
        assert ("heal", False) in log if "pre" in kw else True                             # a refusal after the TP came off puts it back


def test_an_unreported_or_unsaved_fill_is_left_to_the_size_adoption(monkeypatch):
    for fill in ({"id": "9", "price": 0.98, "filled": 0}, {"id": "9", "price": 0, "filled": 400}, {}):
        (_, err, o, tx, _), log = _go(monkeypatch, fill=fill, pos_after=("SHORT", 600.0, 1.0))
        assert err.startswith("RuntimeError") and "do NOT press again" in err and o.quantity == 1000 and not o.partial_closed_qty and not tx and ("heal", False) not in log
    (_, err, o, _, _), log = _go(monkeypatch, fill={}, pos_after=("SHORT", 1000.0, 1.0))
    assert "nothing closed" in err and log[-1] == ("heal", False)                          # the position kept its full size → refused, TP back
    async def gone(T):
        from sqlalchemy.exc import OperationalError
        async def bad(db, work): raise OperationalError("locked", None, Exception())
        async def nosleep(s): return None
        monkeypatch.setattr(T, "locked_write_commit", bad); monkeypatch.setattr(T.asyncio, "sleep", nosleep)
    (_, err, o, tx, ci), log = _go(monkeypatch, during=gone)
    assert "could not be saved" in err and o.quantity == 1000 and not tx and ci["quantity"] == 1000 and ("heal", False) not in log


def test_a_busy_database_is_retried_under_the_lock_and_booked_once(monkeypatch):
    calls = []

    async def busy(T):
        real = T.locked_write_commit

        async def flaky(db, work):
            calls.append(T._close_lock.locked())
            if len(calls) < 3:
                raise RuntimeError("database is locked")
            await real(db, work)
            if len(calls) == 3:
                raise RuntimeError("the answer was lost after the commit")                 # committed, yet reported as failed → never booked twice
        monkeypatch.setattr(T, "locked_write_commit", flaky)
    (_, err, o, tx, _), _ = _go(monkeypatch, during=busy)
    assert err is None and calls == [True] * 4 and o.quantity == 600 and o.partial_closed_qty == 400 and len(tx) == 1


def test_a_fill_reported_while_still_filling_uses_the_position(monkeypatch):
    half = {"id": "9", "price": 0.98, "filled": 100.0}
    (_, err, o, _, _), _ = _go(monkeypatch, fill=half, pos_after=("SHORT", 600.0, 1.0))
    assert err is None and o.quantity == 600 and o.partial_closed_qty == 400
    (_, err, o, _, _), _ = _go(monkeypatch, fill=half, pos_after=("SHORT", 900.0, 1.0))    # it really filled 100 only
    assert err is None and o.quantity == 900 and o.partial_closed_qty == 100
    (_, err, o, _, _), _ = _go(monkeypatch, fill=half, pre=("SHORT", 1003.0, 1.0), pos_after=("SHORT", 603.0, 1.0))
    assert err is None and o.partial_closed_qty == 400                                      # Binance before − after, not the row's size − after
    assert "do NOT press again" in _go(monkeypatch, fill=half)[0][1]                        # unreadable → left to the size adoption


def test_a_waiting_stop_aborts_and_two_parts_add_up(monkeypatch):
    async def after(eng, db, oid, T):
        async def _held(s): return ("SHORT", 600.0, 1.0)
        eng._add_pos_read = _held
        await eng.close_part(db, oid, 50, 600.0)
        o = (await db.execute(T.select(T.Order).where(T.Order.id == oid).execution_options(populate_existing=True))).scalar_one()
        assert await eng._close_size_changed(db, o, 1000.0, 0, "FIXED_STOP") is True and o.status == "OPEN"      # it was decided on 1,000: not closed
        assert await eng._close_size_changed(db, o, 300.0, 0, "FIXED_STOP") is False
        pnl, _ = T.TradingEngine._fold_partial_close(o, (1.0 - 1.02) * 300 - o.entry_fee - 300 * 1.02 * 0.00045, 0.0)
        assert pnl == pytest.approx(0.02 * 700 - 0.02 * 300 - 0.45 - (700 * 0.98 + 300 * 1.02) * 0.00045, abs=1e-3)   # = the whole trade, each fee once
    (_, err, o, tx, _), _ = _go(monkeypatch, after=after)
    assert err is None and o.quantity == 300 and o.partial_closed_qty == 700 and len(tx) == 2


def test_the_part_is_never_priced_twice(monkeypatch):
    """After a part closed here, a cut made in the app is priced from Binance's fills — without the part's own fill."""
    import time
    from tests.test_position_size_adopt import _run, _manual_row, _pos, _fill
    now = int(time.time() * 1000)
    row = _manual_row(partial_closed_qty=400.0, partial_realized_pnl_usd=100.0, partial_fee_usd=1.0, partial_priced_until_ms=now - 60_000)
    out, o, _, _ = _run(monkeypatch, row, [_pos(700.0, 10.0)] * 2, fills=[_fill("BUY", 400.0, 100.0, 1.0, "P", t=now - 61_000), _fill("BUY", 300.0, 30.0, 0.5, "A", t=now - 30_000)])
    assert o.quantity == 700 and o.partial_closed_qty == 700 and o.partial_realized_pnl_usd == 130 and o.partial_fee_usd == 1.5 and not o.partial_unpriced_qty


def test_ui_wiring():
    for s in ("'exit-part'", "'exit-part-pct'", "'exit-part-go'", "/api/orders/close_part", "action: 'part'", "quantity: choice.quantity", "return partialCloseBadgeHtml(o);"):
        assert s in UI, s
    m = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
    assert '@app.post("/api/orders/close_part")' in m and "request.pct, request.quantity" in m
