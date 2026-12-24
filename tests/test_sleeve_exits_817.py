"""🎯 (DECISION_LOG 817) the active sleeves' exits on manual / imported trades: the levels, what is refused, both exit paths, the switch of an
open trade, the import, and the lists + the TP / SL text on the screen. No network."""
import asyncio, datetime as dt, json, os, re, shutil, subprocess, sys
from types import SimpleNamespace as NS
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///./_x.db")

import pytest

from services import sleeve_exits as X
from services.position_add import pnl_pct_net, price_at_pnl
from test_exit_override import _setup

UI = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
ENG = open(os.path.join(ROOT, "services", "trading_engine.py"), encoding="utf-8").read()
TK, MK = 0.045, 0.00018
WIL = dict(spike_high=1.05, atr_pct=0.8, gap=2.0)


def TH(**kw):
    import copy, services.trading_engine as T
    th = copy.deepcopy(T.config.trading_config.thresholds)
    on = dict(frenzy_willy_enabled=True, frenzy_willy_ht_enabled=True, frenzy_willy_plain_entries_enabled=True, encore_long_enabled=True,
              exhaustion_short_enabled=True, distribution_short_enabled=True, broker_backstop_enabled=True, broker_backstop_pct=2.5)
    for k, v in {**on, **kw}.items():
        setattr(th, k, v)
    return th


def plan(mode, d=None, e=1.0, x=None, **kw):
    return X.plan(TH(**kw), mode, d or X.SIDE[mode], e, x if x is not None else {"EXH": {"atr_pct": 1.0}, "DIST": {"atr_pct": 1.0}, "WILLY": WIL,
                                                                                  "ENCORE": {"atr1h": 0.02}}.get(mode, {}), TK, MK)


def test_the_levels_are_the_sleeves_own():
    p = plan("HT")
    assert (p["sl"], p["tp"], p["hold_min"]) == (-4.0, 6.0, 1440)
    p = plan("WILLY")
    assert p["sl"] == -4.0 and p["hold_min"] == 90 and 3.0 < p["tp"] < 5.0 and p["willy_tp"] == p["tp"] and p["runner_k"] is None
    assert plan("WILLY", x=dict(WIL, gap=-2.0))["runner_k"] == 2.0                                   # a falling coin trails from its target
    p = plan("ENCORE")
    assert (p["sl"], p["tp"], p["encore_atr"], p["hold_min"]) == (-10.0, None, 0.02, 7200)
    for m, th_tp in (("EXH", 6.0), ("DIST", 10.0)):
        p = plan(m)                                                                                 # ATR 1 %: stop 1.5 %, target at the cap
        assert p["hold_min"] == 1440
        assert abs(price_at_pnl("SHORT", 1.0, 1.0, TK / 100, p["sl"], TK / 100) - 1.015) < 2e-6     # the PRICE distance is the sleeve's
        assert abs(price_at_pnl("SHORT", 1.0, 1.0, TK / 100, p["tp"], MK) - (1 - th_tp / 100)) < 2e-5
        assert abs(pnl_pct_net("SHORT", 1.0, 1.0, TK / 100, 1.015, TK / 100) - p["sl"]) < 1e-4
    r = X.row_values(plan("EXH"))
    assert r["pattern_fixed_sl_pct"] < 0 < r["pattern_fixed_tp_pct"] and r["frenzy_willy_tp_target_pct"] is None
    r = X.row_values(plan("WILLY"))
    assert r["pattern_fixed_sl_pct"] is None and r["pattern_fixed_tp_pct"] is None and r["frenzy_willy_tp_target_pct"] > 0


def test_what_cannot_run_is_refused_with_the_reason():
    for args, kw, txt in ((("HT", "SHORT"), {}, "is for LONG positions"), (("EXH", "LONG"), {}, "is for SHORT positions"),
                          (("DIST",), dict(distribution_short_enabled=False), "switched off"), (("WILLY",), dict(x={}), "no recent price spike"),
                          (("EXH",), dict(x={}), "volatility (ATR) could not be read"), (("ENCORE",), dict(x={}), "hourly volatility"),
                          (("HT",), dict(frenzy_willy_ht_late_tp_enabled=True), "moving take profit"), (("HT",), dict(e=None), "no entry price")):
        with pytest.raises(ValueError, match=re.escape(txt)):
            plan(*args, **kw)


def test_leverage_check_on_the_sleeves_own_stop():
    import services.trading_engine as T
    th = TH()
    f = lambda m, sl, lev: T.sleeve_exit_leverage_refusal(th, m, sl, lev)
    assert f("HT", -4.0, 10) is None and "not safe at 25×" in f("HT", -4.0, 25)
    assert f("ENCORE", None, 5) is None and "lower leverage" in f("ENCORE", None, 10)
    assert T.order_backstop_pct(th, "MANUAL", "ENCORE", None, 5) == 10.5 and T.order_backstop_pct(th, "MANUAL", "HT", -4.0, 10) == 4.5
    assert T.order_backstop_pct(th, "MANUAL", "WILLY", None, 5) == 4.5
    for lev in range(1, 60):                                                                       # whatever is accepted, the exchange stop rests beyond it
        for m, sl in (("HT", -4.0), ("WILLY", None), ("ENCORE", None), ("EXH", -6.1)):
            if f(m, sl, lev) is None:
                assert T.order_backstop_pct(th, "MANUAL", m, sl, lev) >= X.own_stop_pct(th, m, sl) + T.MANUAL_BACKSTOP_MIN_GAP_PCT - 1e-9


def test_willy_and_encore_run_the_sleeves_function():
    th = TH()
    row = dict(manual_exit_mode="WILLY", frenzy_willy_tp_target_pct=4.0, frenzy_willy_runner_k=None, entry_atr_pct=0.8)
    f = lambda pnl, peak, held, r=row: X.exit_for(th, r, 1.0, pnl, peak, held, 0.00045)[0]
    assert f(4.0, 4.0, 5) == "MANUAL_TP" and f(-4.0, 0, 5) == "MANUAL_SL" and f(1.0, 1.0, 5) is None
    assert f(0.3, 1.0, 31) == "MANUAL_TP" and f(0.1, 0.2, 31) is None and f(0.1, 0.2, 91) == "MAX_HOLD_TIME"
    run = dict(row, frenzy_willy_runner_k=2.0)
    assert f(4.5, 4.5, 5, run) is None and f(1.0, 4.5, 5, run) == "MANUAL_TRAIL"
    enc = dict(manual_exit_mode="ENCORE", entry_price=1.0, quantity=1000.0, entry_fee=0.45)
    g = lambda px, peak, flag=False, held=60: X.exit_for(th, enc, px, pnl_pct_net("LONG", 1.0, 1000.0, 0.45, px, 0.00045), peak, held, 0.00045, 0.02, flag)[0]
    assert g(0.89, 0) == "MANUAL_SL" and g(1.05, 20.0) == "MANUAL_TRAIL" and g(1.15, 20.0) is None
    assert g(1.35, 36.0, True) == "MANUAL_FADE" and g(1.0, 0.5, held=7300) == "MAX_HOLD_TIME"


def _switch(monkeypatch, mode, *, inputs=None, price=1.0, **row):
    run, T = _setup(monkeypatch, price=price, **{**dict(entry_strategy="MANUAL", manual_exit_mode="FLOOR", pattern_fixed_sl_pct=-3.0, leverage=5.0), **row})
    monkeypatch.setattr(T.config.trading_config, "thresholds", TH())

    async def go(eng, db, oid):
        async def _in(pair, m): return inputs if inputs is not None else {}
        async def _heal(i): pass
        async def _px(pair, sym): return price
        eng._sleeve_exit_inputs = _in; eng._rtp_heal = _heal; eng._add_live_price = _px
        o = await eng.set_manual_exit_mode(db, oid, mode)
        return o
    return asyncio.run(run(go)), T


def test_switch_an_open_manual_trade(monkeypatch):
    o, _ = _switch(monkeypatch, "HT")
    assert (o.manual_exit_mode, o.pattern_fixed_sl_pct, o.pattern_fixed_tp_pct, o.exit_override_at) == ("HT", -4.0, 6.0, None) and "FLOOR" in o.exit_override_prev
    o, _ = _switch(monkeypatch, "ENCORE", inputs={"atr1h": 0.02})
    assert o.manual_exit_mode == "ENCORE" and o.encore_atr1h == 0.02 and o.pattern_fixed_sl_pct is None
    o, _ = _switch(monkeypatch, "WILLY", inputs=WIL)
    assert o.manual_exit_mode == "WILLY" and o.frenzy_willy_tp_target_pct > 3


def test_switch_refusals(monkeypatch):
    f = lambda mode, **kw: _switch(monkeypatch, mode, **kw)[0]
    assert "only on manual / imported trades" in f("HT", entry_strategy="EXHAUSTION_SHORT")
    assert "pick one of" in f("FLOOR") and "is for SHORT positions" in f("EXH", inputs={"atr_pct": 1.0})
    assert "close it at once (stop)" in f("HT", price=0.95) and "close it at once (take profit)" in f("HT", price=1.08)
    assert "older than" in f("WILLY", inputs=WIL, opened_at=dt.datetime.utcnow() - dt.timedelta(hours=3))
    assert "close it at once (trailing stop)" in f("ENCORE", inputs={"atr1h": 0.02}, price=1.05, peak_pnl=25.0)
    assert "lower leverage" in f("ENCORE", inputs={"atr1h": 0.02}, leverage=20.0) and "being closed" in f("HT", closing_in_progress=True)


def test_a_target_alone_moves_only_the_take_profit_820(monkeypatch):
    """HT / EXH / DIST on a manual row: the exit keeps its name, stop and time limit; the resting limit is withdrawn, then re-placed."""
    t0 = dt.datetime.utcnow() - dt.timedelta(minutes=5)

    def edit(sl, tp, price=1.0, withdraw="withdrawn", **row):
        run, T = _setup(monkeypatch, price=price, **{**dict(entry_strategy="MANUAL", manual_exit_mode="HT", pattern_fixed_sl_pct=-4.0, pattern_fixed_tp_pct=6.0,
                                                            leverage=10.0, opened_at=t0, resting_tp_price=1.06, resting_tp_pinned_price=1.06), **row})
        monkeypatch.setattr(T.config.trading_config, "thresholds", TH())
        log = []

        async def go(eng, db, oid):
            async def _wd(i, why):
                log.append("withdraw")
                assert sl == -2.0 or eng._pair_open_locks[1]["FOOUSDT"].locked()                      # a target-only edit never runs beside an add / an exit switch
                return withdraw
            async def _heal(i): log.append("heal")
            eng._rtp_withdraw = _wd; eng._rtp_heal = _heal
            o = await eng.set_exit_override(db, oid, sl_pct=sl, tp_pct=tp)
            return (o.manual_exit_mode, o.pattern_fixed_sl_pct, o.pattern_fixed_tp_pct, o.exit_override_at, o.resting_tp_pinned_price, o.opened_at)
        return asyncio.run(run(go)), log
    for mode, sl0 in (("HT", -4.0), ("EXH", -6.1234), ("DIST", -5.4)):
        for sl in (None, round(sl0, 3)):                                                              # alone, or with the stop it already has
            assert edit(sl, 8.0, manual_exit_mode=mode, pattern_fixed_sl_pct=sl0) == ((mode, sl0, 8.0, None, None, t0), ["withdraw", "heal"])
    r, _ = edit(-2.0, 8.0)
    assert r[:3] == ("FIXED", -2.0, 8.0) and r[3] is not None                                          # another stop = Custom, as before
    assert "wider than the widest stop" in edit(-7.7, 8.0)[0]                                          # (824) Custom at 10×: at most −7.6
    assert "already reached" in edit(None, 3.0, price=1.05)[0] and edit(None, -1.0)[0].endswith("type a target above 0")
    assert "already filled" in edit(None, 8.0, withdraw="FILLED")[0]
    for w in ("blocked", "failed"):                                                                    # the old limit still rests: nothing is saved
        r, log = edit(None, 5.0, withdraw=w)
        assert "could not be cancelled" in r and log == ["withdraw"]
    assert "type a stop too" in edit(None, 8.0, manual_exit_mode="WILLY", pattern_fixed_sl_pct=None)[0]
    assert "type a stop too" in edit(None, 8.0, entry_strategy="EXHAUSTION_SHORT", manual_exit_mode=None, pattern_fixed_sl_pct=None)[0]
    assert "type only a target to change just its take profit" in UI


def test_a_target_edit_waits_for_the_pair_and_reads_the_row_again_820(monkeypatch):
    run, T = _setup(monkeypatch, entry_strategy="MANUAL", manual_exit_mode="HT", pattern_fixed_sl_pct=-4.0, pattern_fixed_tp_pct=6.0, leverage=10.0)
    monkeypatch.setattr(T.config.trading_config, "thresholds", TH())

    async def go(eng, db, oid):
        from sqlalchemy import update
        from sqlalchemy.ext.asyncio import AsyncSession
        async with eng._pair_open_guard("FOOUSDT"):                                                   # an exit switch in flight
            async def edit():
                async with AsyncSession(db.bind, expire_on_commit=False) as d2:
                    return await eng.set_exit_override(d2, oid, sl_pct=None, tp_pct=8.0)
            t = asyncio.create_task(edit()); await asyncio.sleep(0.05)
            assert not t.done()
            await db.execute(update(T.Order).where(T.Order.id == oid).values(manual_exit_mode="WILLY", pattern_fixed_sl_pct=None)); await db.commit()
        return await t
    assert "its exit changed meanwhile" in asyncio.run(run(go))


def test_import_books_the_sleeve_exit(monkeypatch, tmp_path):
    import test_manual_import as I
    h = I._harness(monkeypatch, tmp_path, positions_seq=([I._pos(lev=10)],))
    import services.trading_engine as T
    monkeypatch.setattr(T.config.trading_config, "thresholds", TH())
    run, log, read = h[0], h[1], h[3]
    r = asyncio.run(run(I._imp(exit_mode="HT", sl=None, tp=None)))
    assert not isinstance(r, str), r
    o = asyncio.run(read())[0]
    assert (o.manual_exit_mode, o.pattern_fixed_sl_pct, o.pattern_fixed_tp_pct, o.backstop_pct) == ("HT", -4.0, 6.0, 4.5)
    assert ("backstop", "FOOUSDT", "LONG", round(2.0 * 0.955, 8)) in log                             # the exchange stop just beyond −4 %


def test_both_exit_paths_and_the_encore_pass_know_the_modes():
    assert ENG.count("in MANUAL_OWN_EXIT_MODES)") == 2 and ENG.count("_slx.exit_for(config.trading_config.thresholds") == 2
    assert 'and_(Order.entry_strategy == "MANUAL", Order.manual_exit_mode == "ENCORE")' in ENG
    assert "max_hold = _slx.max_hold_minutes(config.trading_config.thresholds, order.manual_exit_mode)" in ENG
    from services.resting_tp import RTP_MANUAL_TP_MODES
    assert set(X.LINE_MODES) < set(RTP_MANUAL_TP_MODES) and "WILLY" not in RTP_MANUAL_TP_MODES and "ENCORE" not in RTP_MANUAL_TP_MODES


def test_lists_offer_the_sleeves_and_three_manual_exits():
    for i in ("manual", "import"):
        s = re.search(rf'<select id="{i}-exit-mode"[^>]*>(.*?)</select>', UI, re.S).group(1)
        assert re.findall(r'value="([A-Z_]+)"', s) == ["FIXED", "FLOOR", "NOSTOP"] and f'id="{i}-exit-sleeves"' in s
    assert UI.count('id="import-exit-card"') == 1 and "/api/manual/exit_options?" in UI and "/api/orders/exit_mode" in UI


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_text_says_tp_sl_and_time():
    a, b = UI.index("// ⇄ SLTP-UNITS BEGIN"), UI.index("// ⇄ SLTP-UNITS END")
    c, d = UI.index("        // 🎯 SLEEVE EXITS BEGIN"), UI.index("        // 🎯 SLEEVE EXITS END")
    th = TH()
    p = plan("HT")
    ht = dict(mode="HT", label="HT exit", ok=True, sl_pct=p["sl"], tp_pct=p["tp"], sl_price=0.18058, tp_price=0.19939, **X.texts(th, p, 0.1881))
    pw = plan("WILLY", x=dict(WIL, gap=-1.0)); tw = X.texts(th, pw, 1.0)
    assert "drops to +0.25 %" in tw["tp_note"] and "after 30 min" in tw["tp_note"] and "2 × ATR" in tw["tp_note"]
    te = X.texts(th, plan("ENCORE"), 1.0)
    assert "10.0 % of the entry price" in te["tp_note"] and "+30 %" in te["tp_note"] and "5 days" in te["hold"]
    r = subprocess.run(["node", "-e", "global.localStorage={getItem(){return null},setItem(){}};global.document={getElementById(){return null}};global.window={};var API_BASE='';"
                        + UI[a:b] + UI[c:d] + f"""
const o = {{ opt: {json.dumps(ht)}, pos: 5000, acct: 2816, entry: 0.1881, dir: 'LONG', since: 'counted from the import' }};
const fees = {{ taker: 0.00045, maker: 0.00018 }};
console.log(JSON.stringify([exitCardText('HT', o), exitCardText('FIXED', {{ pos: 1000, acct: 2000, entry: 100, dir: 'SHORT', sl: 2, tp: 5, fees, holdMin: 1200 }}),
  exitCardText('NOSTOP', {{ pos: 1000, acct: 2000, entry: 100, dir: 'LONG', emergency: 15, fees }}), exitCardText('ENCORE', {{ opt: {{ label: 'ENCORE exit', ok: false, why: 'x' }} }}), exitCardText('MOMENTUM', {{}})]));"""],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    h, fx, ns, en, mo = json.loads(r.stdout)
    assert h.split("\n")[0] == "HT exit" and "🎯 TP +6.00 % → 0.19939 · about +$300.00" in h and "🛑 SL −4.00 % → 0.18058 · about −$200.00 (7.1 % of the account)" in h
    assert "⏱ Closes after 24 h if nothing was hit (counted from the import)" in h
    assert "🎯 TP +5.00 % → 94.9" in fx and "🛑 SL −2.00 % → 101.9" in fx and "20 h" in fx
    assert "emergency stop at −15 %" in ns and "No time limit" in ns and en == "ENCORE exit\n⚠ x" and mo == ""


# ── the real engine paths ─────────────────────────────────────────────────────────
def test_realtime_path_closes_each_mode(monkeypatch):
    from test_import_nostop_block import _drive_realtime
    import services.trading_engine as T
    monkeypatch.setattr(T.config.trading_config, "thresholds", TH())
    d = lambda row, px: _drive_realtime(monkeypatch, row, px, False)
    assert d(dict(manual_exit_mode="HT", pattern_fixed_sl_pct=-4.0, pattern_fixed_tp_pct=6.0), [97.0, 95.9, 106.2]) == [[], ["MANUAL_SL"], ["MANUAL_TP"]]
    w = dict(manual_exit_mode="WILLY", frenzy_willy_tp_target_pct=4.0, entry_atr_pct=0.8)
    assert d(w, [97.0, 95.9, 103.0, 104.2]) == [[], ["MANUAL_SL"], [], ["MANUAL_TP"]]
    assert d(dict(w, opened_at=T.datetime.utcnow() - dt.timedelta(minutes=40)), [100.0, 100.5]) == [[], ["MANUAL_TP"]]     # the late target
    e = dict(manual_exit_mode="ENCORE", encore_atr1h=2.0)
    assert d(e, [95.0, 89.8]) == [[], ["MANUAL_SL"]] and d(dict(e, peak_pnl=20.0), [115.0, 109.0]) == [[], ["MANUAL_TRAIL"]]
    assert d(dict(e, encore_atr1h=None), [95.0, 89.8]) == [[], ["MANUAL_SL"]]                                               # no ATR: the stop still stands


def test_cache_rebuild_then_a_tick_through_the_stop(monkeypatch, tmp_path):
    """restart: the row alone (rebuilt cache) must carry the exit."""
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
    import models, services.trading_engine as T
    monkeypatch.setattr(T.config.trading_config, "thresholds", TH())
    eng = T.TradingEngine.__new__(T.TradingEngine); eng.is_paper_mode = True
    closed = []

    async def _close(db, order, price, reason): closed.append((order.pair, reason)); return True
    monkeypatch.setattr(eng, "close_position", _close, raising=False)

    async def go():
        e = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'c.db'}"); S = async_sessionmaker(e, expire_on_commit=False)
        monkeypatch.setattr(T, "AsyncSessionLocal", S)
        async with e.begin() as c:
            await c.run_sync(models.Base.metadata.create_all)
        async with S() as db:
            for p, k in (("AUSDT", dict(manual_exit_mode="WILLY", frenzy_willy_tp_target_pct=4.0)), ("BUSDT", dict(manual_exit_mode="ENCORE", encore_atr1h=0.02))):
                db.add(models.Order(pair=p, direction="LONG", status="OPEN", entry_price=1.0, quantity=1000.0, investment=200.0, leverage=5.0, notional_value=1000.0,
                                    confidence="STRONG_BUY", entry_fee=0.45, is_paper=True, entry_strategy="MANUAL", opened_at=dt.datetime.utcnow(), **k))
            await db.commit(); T._open_orders_cache.clear(); await eng.update_orders_cache(db)
        await eng.check_realtime_stop_loss("AUSDT", 0.97); await eng.check_realtime_stop_loss("BUSDT", 0.92)
        assert closed == []
        await eng.check_realtime_stop_loss("AUSDT", 0.955); await eng.check_realtime_stop_loss("BUSDT", 0.89)
        T._open_orders_cache.clear(); await e.dispose()
    asyncio.run(go())
    assert closed == [("AUSDT", "MANUAL_SL"), ("BUSDT", "MANUAL_SL")]


def test_live_open_on_willy_uses_the_fill_for_its_target(monkeypatch):
    import services.trading_engine as T
    from services.frenzy import frenzy_willy_high_target
    from test_manual_live import _harness
    run, log = _harness(monkeypatch); th = TH()                              # click 2.00, fill 2.01
    monkeypatch.setattr(T.config.trading_config, "thresholds", th)
    monkeypatch.setitem(T._frenzy_flags, "FOOUSDT", dict(peak=2.10, atr_pct=0.8, spike_ts=1))
    kind, o = asyncio.run(run(exit_mode="WILLY", leverage=5))
    tc = T.config.trading_config
    want = lambda e: frenzy_willy_high_target(th, e, 2.10, tc.taker_fee * 100, T.TradingEngine._rtp_maker())[0]
    assert kind == "OK" and o.entry_price == 2.01 and abs(o.frenzy_willy_tp_target_pct - want(2.01)) < 1e-9 and want(2.01) < want(2.0)
    assert o.pattern_fixed_sl_pct is None and ("backstop", "LONG", round(2.01 * 0.955, 5)) in log
    run, log = _harness(monkeypatch); monkeypatch.setattr(T.config.trading_config, "thresholds", th)
    T._frenzy_flags.pop("FOOUSDT")
    r = asyncio.run(run(exit_mode="WILLY", leverage=5))
    assert r[0] == "ValueError" and "no recent price spike" in r[1] and not [x for x in log if x[0] == "order"]
    assert X.at_fill(None, dict(mode="WILLY", tp=1.0), 1.0, 0.045, 0.0)["tp"] == 1.0                                       # never raises after a fill


def test_the_readings_come_from_closed_candles(monkeypatch):
    import time, services.trading_engine as T
    monkeypatch.setattr(T.config.trading_config, "thresholds", TH())
    eng = T.TradingEngine.__new__(T.TradingEngine); eng.is_paper_mode = True
    STEP = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000}

    async def _k(pair, tf, n, end_ms=None):
        s = STEP[tf]; last = int(end_ms) // s * s
        return [[last - (n - 1 - i) * s, 100.0, 101.0, 99.0, 100.0, 1000.0, last - (n - 1 - i) * s + s - 1, 1e5, 10, 500.0, 5e4, 0] for i in range(n)]
    monkeypatch.setattr(T.binance_service, "fetch_exh_klines", _k)

    async def go():
        a = [await eng._sleeve_exit_inputs("FOOUSDT", m) for m in ("EXH", "DIST", "ENCORE")]
        T._frenzy_flags["FOOUSDT"] = dict(peak=105.0, atr_pct=1.0)

        async def _boom(*x): raise TimeoutError()
        monkeypatch.setattr(T.binance_service, "get_ohlcv", _boom)
        w = await eng._sleeve_exit_inputs("FOOUSDT", "WILLY"); T._frenzy_flags.pop("FOOUSDT")
        return a, w
    (ex, di, en), w = asyncio.run(go())
    assert abs(ex["atr_pct"] - 2.0) < 1e-6 and abs(di["atr_pct"] - 2.0) < 1e-6 and abs(en["atr1h"] - 2.0) < 1e-6
    assert w["trend_unread"]
    with pytest.raises(ValueError, match="hourly trend could not be read"):
        plan("WILLY", x=w)


def test_a_failing_endpoint_is_not_hammered():
    blk = UI[UI.index("        // 🎯 SLEEVE EXITS BEGIN"):UI.index("        // 🎯 SLEEVE EXITS END")]
    assert "st.at = Date.now() - 45000" in blk and "st.at = 0;" not in blk


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_flag_818():
    c = UI.index("        function manualBadgeTitle("); d = UI.index("\n        function ", c + 40)
    a = UI.index("        function manualFlagBadge("); b = UI.index("        // 🎯 SLEEVE EXITS END")
    r = subprocess.run(["node", "-e", """
global.window = { _cachedConfig: { taker_fee: 0.00045, maker_fee: 0.00018, thresholds: { frenzy_willy_stop_pct: 4, frenzy_willy_tp_pct: 1.25, frenzy_willy_late_tp_minutes: 30, frenzy_willy_late_tp_pct: 0.25, frenzy_willy_runner_floor_pct: 0.1 } } };
""" + UI[c:d] + "\n" + UI[a:b] + """
const t = o => manualFlagBadge(o, Date.parse('2026-12-23T16:00:00Z')).replace(/<[^>]*>/g, '').trim();
const w = { manual_exit_mode: 'WILLY', frenzy_willy_tp_target_pct: 3.972, opened_at: '2026-12-23T15:50:00' };
console.log(JSON.stringify([t({ manual_exit_mode: 'HT', pattern_fixed_sl_pct: -4, pattern_fixed_tp_pct: 6 }), t({ manual_exit_mode: 'EXH', pattern_fixed_sl_pct: -2.1909, pattern_fixed_tp_pct: 5.9381 }),
  t({ pattern_fixed_sl_pct: -2, pattern_fixed_tp_pct: null }), t({ pattern_fixed_sl_pct: 0.5, pattern_fixed_tp_pct: 4 }), t({ manual_exit_mode: 'FLOOR', pattern_fixed_sl_pct: -3 }),
  t({ manual_exit_mode: 'NOSTOP', manual_emergency_stop_pct: 15 }), t(w), t({ ...w, opened_at: '2026-12-23 15:20:00' }), t({ ...w, frenzy_willy_runner_k: 2, entry_atr_pct: 1, peak_pnl: 5 }), t({ ...w, peak_pnl: 5 }), t({ manual_exit_mode: 'DIST', pattern_fixed_sl_pct: -5.4, pattern_fixed_tp_pct: 10 })]));
// a missing config / date / level never throws: one throw would blank the whole open-orders table
for (const cfg of [undefined, {}]) { window._cachedConfig = cfg; for (const m of [null, 'HT', 'EXH', 'DIST', 'WILLY', 'ENCORE', 'FLOOR', 'NOSTOP', 'FIXED']) { const x = manualFlagBadge({ entry_strategy: 'MANUAL', manual_exit_mode: m, opened_at: null }); if (/NaN|undefined/.test(x.replace(/<[^>]*>/g, ''))) throw new Error(m + x); } }"""], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    assert json.loads(r.stdout) == ["🎯 HT · +6 · −4", "🎯 EXH · +5.94 · −2.19", "🎯 Custom · −2", "🎯 Custom · +4 · +0.5", "🎯 Floor · −3", "🚫 No stop · 🛡 −15",
                                    "🎯 WILLY · +3.97 · −4", "🎯 WILLY · +0.25 · −4", "🏃 WILLY · +3", "🎯 WILLY · +3.97 · −4", "🎯 DIST · +10 · −5.4"]
    assert "tpTierBadge = manualFlagBadge(o);" in UI and "o.manual_exit_mode === 'ENCORE')) {" in UI
