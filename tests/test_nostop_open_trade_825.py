"""🚫 (DECISION_LOG 825) the stop of an open manual / imported trade is removed · 🖐 (824 review) a wide typed stop against Binance's liquidation price."""
import asyncio, json, os, shutil, subprocess
import pytest
from tests.test_exit_override import _setup, ROOT
UI = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
EXH = dict(entry_strategy="MANUAL", manual_exit_mode="EXH", direction="SHORT", leverage=5.0, pattern_fixed_sl_pct=-6.09, pattern_fixed_tp_pct=5.94,
           backstop_pct=6.59, backstop_trigger_price=1.0659, backstop_algo_id="A1", encore_atr1h=0.02, frenzy_willy_tp_target_pct=3.0)


def _go(monkeypatch, fn, *, paper=False, price=1.0, liq=1.195, withdraw="withdrawn", **row):
    run, T = _setup(monkeypatch, paper=paper, price=price, **{**EXH, **row})
    th = T.config.trading_config.thresholds
    for k, v in (("broker_backstop_enabled", True), ("broker_backstop_pct", 2.5), ("manual_floor_sl_pct", -3.0), ("manual_emergency_stop_pct", 15.0)):
        monkeypatch.setattr(th, k, v, raising=False)
    log = []

    async def _pos(sym):
        log.append(sym)
        if liq == "FAIL":
            raise RuntimeError("down")
        return {"liquidation_price": liq}
    monkeypatch.setattr(T.binance_service, "get_position_for_symbol", _pos)

    async def go(eng, db, oid):
        async def _px(pair, symbol): return price
        async def _wd(i, why): log.append("withdraw"); return withdraw
        async def _heal(i): log.append("heal")
        eng._add_live_price, eng._rtp_withdraw, eng._rtp_heal = _px, _wd, _heal
        return await fn(eng, db, oid, T, th)
    return asyncio.run(run(go)), log


def test_remove_the_stop(monkeypatch):
    async def f(eng, db, oid, T, th):
        o = await eng.set_manual_nostop(db, oid)
        assert eng._bk_reprice_at == -1e18 and o.encore_atr1h is None and o.frenzy_willy_tp_target_pct is None and o.exit_override_at is None
        return o.manual_exit_mode, o.pattern_fixed_sl_pct, o.pattern_fixed_tp_pct, o.manual_emergency_stop_pct, T.row_backstop_pct(th, o), "EXH" in o.exit_override_prev
    r, log = _go(monkeypatch, f, resting_tp_price=0.94)
    assert r == ("NOSTOP", None, 5.94, 15.0, 15.0, True) and "withdraw" in log
    async def g(eng, db, oid, T, th):
        o = await eng.set_manual_nostop(db, oid, False, None, 8)
        return o.pattern_fixed_tp_pct, o.manual_emergency_stop_pct, T.row_backstop_pct(th, o)
    assert _go(monkeypatch, g, liq="FAIL") == ((8.0, None, None), ["heal"])                                # no emergency stop: nothing to check
    async def h(eng, db, oid, T, th):                                                                  # … and a typed stop brings one back
        await eng.set_manual_nostop(db, oid)
        o = await eng.set_exit_override(db, oid, sl_pct=-2)
        return o.manual_exit_mode, o.pattern_fixed_sl_pct, o.manual_emergency_stop_pct
    assert _go(monkeypatch, h)[0] == ("FIXED", -2.0, None)


def test_refusals_change_nothing(monkeypatch):
    def why(*a, **kw):
        async def f(eng, db, oid, T, th):
            if kw.get("hold"):
                eng._add_hold = {oid}
            try:
                await eng.set_manual_nostop(db, oid, *a)
                return "accepted"
            except ValueError as e:
                o = (await db.execute(T.select(T.Order).execution_options(populate_existing=True))).scalar_one()
                assert (o.manual_exit_mode, o.pattern_fixed_sl_pct, o.backstop_algo_id) == ("EXH", -6.09, "A1")
                return str(e)
        return _go(monkeypatch, f, **{k: v for k, v in kw.items() if k != "hold"})[0]
    assert "only on manual / imported trades" in why(entry_strategy="EXHAUSTION_SHORT")
    assert "at or above the liquidation price" in why(liq=1.12) and "did not report" in why(liq=None) and "did not report" in why(liq="FAIL")
    assert "already past the 15 % emergency" in why(price=1.16) and "between 0 and 95" in why(True, 99)
    assert "being closed or added to" in why(hold=True) and "being closed or added to" in why(closing_in_progress=True)
    assert "already reached" in why(True, None, 1, price=0.95) and "target must be above 0" in why(True, None, -1)
    assert "could not be cancelled" in why(resting_tp_price=0.94, withdraw="blocked") and "already filled" in why(resting_tp_price=0.94, withdraw="FILLED")
    assert "other mode" in why(is_paper=True)


@pytest.mark.parametrize("ok,fired", [(True, False), (False, False), (True, True)])
def test_the_sweep_removes_the_stop_still_resting(monkeypatch, ok, fired):
    async def f(eng, db, oid, T, th):
        from sqlalchemy.ext.asyncio import AsyncSession
        monkeypatch.setattr(T, "AsyncSessionLocal", lambda: AsyncSession(db.bind, expire_on_commit=False))
        calls = []
        async def cancel(pair, i): calls.append((pair, i)); return ok
        async def query(i): return {"algoStatus": "NEW", "actualOrderId": "77" if fired else ""}
        monkeypatch.setattr(T.binance_service, "cancel_backstop_stop", cancel); monkeypatch.setattr(T.binance_service, "query_backstop_stop", query)
        await eng.set_manual_nostop(db, oid, False)
        out = await eng.backstop_reprice_sweep(now=100.0)
        o = (await db.execute(T.select(T.Order).execution_options(populate_existing=True))).scalar_one()
        return out == ([] if fired else [(oid, "removed" if ok else "remove_failed")]), calls, o.backstop_algo_id, o.backstop_pct
    gone = ok and not fired
    assert _go(monkeypatch, f)[0] == (True, [] if fired else [("FOOUSDT", "A1")], None if gone else "A1", None if gone else 6.59)


def test_paper_long_and_an_edit_in_between(monkeypatch):
    async def paper(eng, db, oid, T, th):                                                              # paper: the record only, no exchange call
        from sqlalchemy.ext.asyncio import AsyncSession
        monkeypatch.setattr(T, "AsyncSessionLocal", lambda: AsyncSession(db.bind, expire_on_commit=False))
        await eng.set_manual_nostop(db, oid, False); await eng.backstop_reprice_sweep(now=100.0)
        o = (await db.execute(T.select(T.Order).execution_options(populate_existing=True))).scalar_one()
        return o.manual_exit_mode, o.backstop_pct, o.resting_tp_pinned_price
    assert _go(monkeypatch, paper, paper=True, resting_tp_pinned_price=0.94) == (("NOSTOP", None, 0.94), ["heal"])   # a kept target keeps its adopted price
    long = dict(direction="LONG", backstop_trigger_price=0.9341)
    async def one(eng, db, oid, T, th): return (await eng.set_manual_nostop(db, oid)).manual_emergency_stop_pct
    assert _go(monkeypatch, one, liq=0.8, **long)[0] == 15.0 and _go(monkeypatch, one, liq=0.0, **long)[0] == 15.0
    assert "at or below the liquidation price" in _go(monkeypatch, one, liq=0.88, **long)[0]
    async def race(eng, db, oid, T, th):
        async def liq(pair):
            from sqlalchemy.ext.asyncio import AsyncSession
            async with AsyncSession(db.bind) as d2:
                await d2.execute(T.update(T.Order).values(manual_exit_mode="FIXED", pattern_fixed_sl_pct=-2.0)); await d2.commit()
            return 1.195
        eng._manual_liq_price = liq
        try:
            await eng.set_manual_nostop(db, oid)
        except ValueError as e:
            o = (await db.execute(T.select(T.Order).execution_options(populate_existing=True))).scalar_one()
            return "changed while" in str(e), o.manual_exit_mode, o.pattern_fixed_sl_pct
    assert _go(monkeypatch, race)[0] == (True, "FIXED", -2.0)
    async def off(eng, db, oid, T, th):
        monkeypatch.setattr(th, "broker_backstop_enabled", False, raising=False)
        return await eng.set_manual_nostop(db, oid, False)
    assert "safety stops are off" in _go(monkeypatch, off)[0]


@pytest.mark.parametrize("nostop,want", [(True, 15.0), (False, 10.5)])
def test_the_sweep_moves_the_stop_out(monkeypatch, nostop, want):
    async def f(eng, db, oid, T, th):
        from sqlalchemy.ext.asyncio import AsyncSession
        monkeypatch.setattr(T, "AsyncSessionLocal", lambda: AsyncSession(db.bind, expire_on_commit=False))
        async def px(p): return 1.0
        async def place(pair, d, trig): return "A2"
        async def cancel(pair, i): return True
        for k, v in (("get_current_price", px), ("place_backstop_stop", place), ("cancel_backstop_stop", cancel)):
            monkeypatch.setattr(T.binance_service, k, v)
        await (eng.set_manual_nostop(db, oid) if nostop else eng.set_exit_override(db, oid, sl_pct=-10))
        await eng.backstop_reprice_sweep(now=100.0)
        o = (await db.execute(T.select(T.Order).execution_options(populate_existing=True))).scalar_one()
        return o.backstop_algo_id, o.backstop_pct, round(o.backstop_trigger_price, 6)
    assert _go(monkeypatch, f)[0] == ("A2", want, round(1 + want / 100, 6))


def test_a_wide_typed_stop_is_checked_against_binance_liquidation_824(monkeypatch):
    def edit(sl, **kw):
        async def f(eng, db, oid, T, th):
            return (await eng.set_exit_override(db, oid, sl_pct=sl)).pattern_fixed_sl_pct
        return _go(monkeypatch, f, **kw)
    assert edit(-10)[0] == -10.0 and "too close to this position's liquidation price on Binance (1.09)" in edit(-10, liq=1.09)[0]
    assert "did not report" in edit(-10, liq=None)[0]
    assert edit(-5, liq=None) == (-5.0, []) and edit(-2, liq=None) == (-2.0, [])                        # tightened: never needs the read
    import services.trading_engine as T
    TH = type("T", (), {"manual_floor_sl_pct": -3.0, "broker_backstop_enabled": True, "broker_backstop_pct": 2.5})
    f = lambda sl, liq, d="LONG", lev=10: T.custom_stop_liq_refusal(TH, "X", d, 100.0, sl, lev, liq)
    assert f(-3.0, None) is None and f(-7.6, 92.3) and f(-7.0, 92.3) is None and f(-7.6, 0) is None and f(-7.6, 0, "SHORT")
    with pytest.raises(ValueError, match="allowed at 30×: -2.26%"):
        T.manual_exit_levels(TH, "FIXED", 2.27, None, 30)
    src = open(os.path.join(ROOT, "services", "trading_engine.py"), encoding="utf-8").read()
    assert src.count("custom_stop_liq_refusal(th, ") == 4                                               # definition, entry, import, edit


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_window_sends_it():
    a = UI.index("        async function closeOrder(orderId"); b = UI.index("        // ----- Investor Portfolio -----", a)
    prog = """const API_BASE = '', SLX_LABEL = {}; let sent = [], toasts = [], choice; const window = { _openOrdersById: { 7: { entry_price: 1, quantity: 100, entry_strategy: 'MANUAL' } } };
const showToast = t => toasts.push(t), loadOpenOrders = () => {}; async function closeChoiceNear() { return choice; }
async function fetch(u, o) { sent.push([u, JSON.parse(o.body)]); return { ok: true, json: async () => ({ pair: 'Q', direction: 'SHORT', emergency_pct: sent[sent.length - 1][1].emergency_pct, tp_pct: 5.94 }) }; }
""" + UI[a:b] + """
(async () => { const btn = { getBoundingClientRect() { return {}; } };
  choice = { action: 'nostop', emergency: 15, tp: null, unit: 'pct', notional: 100 }; await closeOrder(7, btn);
  choice = { action: 'nostop', emergency: null, tp: 4, unit: 'usd', notional: 100 }; await closeOrder(7, btn);
  choice = { action: 'nostop', emergency: 15, tp: 4, unit: 'usd', notional: 90 }; await closeOrder(7, btn);
  console.log(JSON.stringify({ sent, toasts })); })();"""
    r = json.loads(subprocess.run(["node", "-e", prog], capture_output=True, text=True, check=True).stdout)
    assert r["sent"] == [["/api/orders/exit_mode", dict(order_id=7, exit_mode="NOSTOP", emergency_on=True, emergency_pct=15, tp_pct=None)],
                         ["/api/orders/exit_mode", dict(order_id=7, exit_mode="NOSTOP", emergency_on=False, emergency_pct=None, tp_pct=4)]]
    assert "emergency stop at −15 % of price" in r["toasts"][0] and "NO stop at all" in r["toasts"][1] and "size changed" in r["toasts"][2]
    assert "Or remove the stop" in UI and "id = 'exit-nostop-go'" in UI
