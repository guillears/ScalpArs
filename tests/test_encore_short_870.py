"""🔁🩳 DECISION_LOG 870 — ENCORE_SHORT: the pure rule, the setup ledger / trigger / order through the real engine pass, the real open path, both exit chains on its
own levels and hold, the resting take profit, the skipped re-entry wait, config, surfaces and the scout."""
import asyncio
import datetime as dt
import json
import os
import time
from types import SimpleNamespace as NS

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import services.encore_short as X      # noqa: E402
import services.exhaustion as EX       # noqa: E402
from tests.test_exhaustion_short import _hold_db   # noqa: E402

MIN, M5, HR, DAY = 60_000, 300_000, 3_600_000, 86_400_000
U = int(dt.datetime(2026, 12, 29, 12, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)     # close of the −10 % candle
TOUCH = U - 3 * HR + 95_000                                                              # EXHAUSTION sold at its target
E0 = 2.0                                                                                 # its entry


def _vals(**kw):
    return {**{X.FIELDS[k]: v for k, v in X.DEFAULTS.items()}, "encore_short_enabled": True, "exhaustion_short_enabled": True, **kw}


def _th(**kw):
    return NS(**_vals(**kw))


def _patch(mp, TE, **kw):
    for k, v in _vals(**kw).items():
        mp.setattr(TE.config.trading_config.thresholds, k, v, raising=False)


def close_at(t, base=1.0, last=1.79):
    """flat at `base` until 30 h before U, a pump to 2.1, then ≈ EXHAUSTION's target, then the −10 % candle (close 1.79 < 2.0 × 0.9)."""
    if t < U - 30 * HR:
        return base * (1.01 if (t // M5) % 2 else 1.0)
    if t < U - 3 * HR:
        return 2.1
    return last if t >= U - M5 else 1.87


class Net:
    def __init__(self, close=close_at, btc=(100.0, 99.0), q=1e6, fail=()):
        self.close, self.btc, self.q, self.fail, self.calls = close, btc, q, set(fail), []

    async def klines(self, pair, iv, limit, end_ms=None, spot=False):
        self.calls.append((pair, iv, limit, end_ms))
        if iv in self.fail or (iv, limit) in self.fail:
            return None
        e = end_ms + 1
        step = M5 if iv == "5m" else HR
        e = e // step * step
        if pair == "BTCUSDT":
            return [[t, "1", "1", "1", str(self.btc[0] if i < limit - 1 else self.btc[1]), "1", t + HR - 1, "1", 1, "0", "0", "0"] for i, t in enumerate(range(e - limit * HR, e, HR))]
        return [[t, str(self.close(t)), str(self.close(t) * 1.001), str(self.close(t) * .999), str(self.close(t)), "1", t + M5 - 1, str(self.q), 1, "0", "0", "0"]
                for t in range(e - limit * M5, e, M5)]


def ts(ms):
    return dt.datetime.utcfromtimestamp(ms / 1000)


def exh(closed=TOUCH, reason="FRENZY_TP", **k):
    return dict(dict(pair="BANKUSDT", direction="SHORT", status="CLOSED", is_paper=True, entry_strategy="EXHAUSTION_SHORT", confidence="STRONG_BUY", entry_price=E0, quantity=1.0,
                     investment=20.0, leverage=5, notional_value=100.0, entry_fee=0.045, opened_at=ts(closed - HR), closed_at=ts(closed), close_reason=reason, pnl_percentage=6.0), **k)


def run(monkeypatch, orders=None, net=None, T=U, now=None, th_kw=None, opens=True, passes=1, setups=(), running=True, hook=None):
    import models
    import services.trading_engine as TE
    from sqlalchemy import select
    net = net or Net()
    _patch(monkeypatch, TE, **(th_kw or {}))
    monkeypatch.setattr(TE.binance_service, "fetch_exh_klines", net.klines)
    monkeypatch.setattr(TE, "_bs_ban_active", lambda: False)

    async def fr(*a, **k):
        return 0.0001
    monkeypatch.setattr(TE.binance_service, "fetch_funding_rate", fr)
    monkeypatch.setattr(TE._leash_time, "time", lambda: (now if now is not None else T + 2000) / 1000.0)
    _sleep = asyncio.sleep

    async def nosleep(s, *a):
        await _sleep(0)
    monkeypatch.setattr(TE.asyncio, "sleep", nosleep)

    class _D(dt.datetime):
        @classmethod
        def utcnow(cls):
            return cls.utcfromtimestamp((T + 2300) / 1000)
    monkeypatch.setattr(TE, "datetime", _D)
    calls, blocks = [], []

    async def go():
        eng, SL = await _hold_db(monkeypatch)()
        async with SL() as s:
            for o in ([exh()] if orders is None else orders):
                s.add(models.Order(**o))
            for r in setups:
                s.add(models.EncoreShortSetup(**r))
            await s.commit()
        e = TE.TradingEngine(); e.is_running = running; e.is_paper_mode = True
        e._record_filter_block = lambda n, d, had_room=True: blocks.append(n)

        async def op(**kw):
            calls.append(kw)
            if not opens:
                e._frenzy_open_refusal = "bot slots full (4 open, max 4)"
                return None
            return NS(id=77)
        e.open_position = op
        if hook:
            hook(e)
        for _ in range(passes):
            await e.ens_pass(T)
        async with SL() as s:
            rows = (await s.execute(select(models.EncoreShortSetup))).scalars().all()
        await eng.dispose()
        return rows
    return asyncio.run(go()), calls, blocks, net


# ── ① the pure rule ──────────────────────────────────────────────────────────

def test_only_an_exhaustion_take_profit_is_a_setup():
    assert X.is_setup("EXHAUSTION_SHORT", "FRENZY_TP") and X.is_setup("EXHAUSTION_SHORT", "FRENZY_TP L1")
    for s, r in (("EXHAUSTION_SHORT", "STOP_LOSS"), ("EXHAUSTION_SHORT", "MANUAL"), ("EXHAUSTION_SHORT", None), ("DISTRIBUTION_SHORT", "FRENZY_TP"), ("ENCORE_SHORT", "FRENZY_TP")):
        assert not X.is_setup(s, r)


def test_walk_down_first_close_at_or_below_the_level():
    th, t0 = _th(), TOUCH // M5 * M5
    b = lambda i, c: (t0 + i * M5, c, c, c, c)
    assert X.walk_down([b(0, 1.0), b(1, 1.81), b(2, 1.80), b(3, 1.5)], TOUCH, E0, th) == ("DOWN", t0 + 3 * M5)   # the candle of the sale never counts
    assert X.walk_down([b(1, 1.81)], TOUCH, E0, th) == (X.WAIT_DOWN, None)
    assert X.walk_down([b(287, 1.0)], TOUCH, E0, th)[0] == "DOWN"                                                # the last candle of the window
    assert X.walk_down([b(288, 1.0)], TOUCH, E0, th) == (X.E_NO_DOWN, None)


def test_decide_either_base_and_every_block():
    th = _th()
    f = dict(ok=True, close=1.8, vol24=3e7, a_range=2.0, a_above=80.0, b_range=40.0, b_above=80.0)
    assert X.flat_base(f, th) == "A" and X.decide(f, 0.0, th)[0] is True
    assert X.flat_base(dict(f, a_range=26.0, b_range=25.0), th) == "B" and X.flat_base(dict(f, b_range=1.0), th) == "AB"
    assert X.decide(dict(f, a_above=29.9, b_range=None, b_above=None), 0.0, th)[1] == X.B_NO_BASE
    assert X.decide(f, 0.01, th)[1] == X.B_BTC_UP and X.decide(f, None, th)[1] == X.B_NO_DATA
    assert X.decide(dict(f, vol24=1.99e7), -1.0, th)[1] == X.B_VOL and X.decide(dict(ok=False), -1.0, th)[1] == X.B_NO_DATA


def test_params_never_widen_and_config_errors():
    assert X.encore_short_params(NS()) == X.DEFAULTS == X.encore_short_params(NS(encore_short_invest_mult=9, encore_short_stop_pct="x", encore_short_tp_pct=float("nan")))
    assert X.encore_short_config_errors(_th()) == []
    assert any("backstop" in e for e in X.encore_short_config_errors(_th(encore_short_lev_mult=1.0)))           # 20×: liquidation inside the 10 % stop
    assert any("encore_short_enabled" in e for e in X.encore_short_config_errors(_th(encore_short_enabled="yes")))


def test_exit_levels_are_ten_net_and_review_alert():
    tk, mk = 0.00045, 0.00018
    tp, sl = X.exit_levels(_th(), tk, mk)
    net = lambda move, xf: move - (tk + xf * (1 - move / 100)) * 100
    assert net(tp, mk) == pytest.approx(10.0, abs=0.02) and net(-sl, tk) == pytest.approx(-10.0, abs=0.02)
    assert X.revert_gate([-1.0] * 9)[0] not in ("REVIEW", "KEEP") and X.revert_gate([-1.0] * 10)[0] == "REVIEW" and X.revert_gate([1.0] * 10 + [-99.0])[0] == "KEEP"


# ── ② the engine pass ────────────────────────────────────────────────────────

def test_collapse_after_the_take_profit_opens_once(monkeypatch):
    rows, calls, blocks, net = run(monkeypatch, passes=2)
    assert len(calls) == 1 and blocks == [] and [(r.status, r.order_id, r.base) for r in rows] == [("OPENED", 77, "AB")]
    k = calls[0]
    assert k["encore_short"] is True and k["direction"] == "SHORT" and k["exhaustion_bar_close_ms"] == U and k["current_price"] == pytest.approx(1.79)
    assert (k["entry_exh_tp_pct"], k["entry_exh_sl_pct"]) == X.exit_levels(_th(), *_fees())
    assert k["entry_ens_exh_price"] == E0 and k["entry_ens_down_pct"] == pytest.approx(10.5) and k["entry_ens_btc4h_pct"] == pytest.approx(-1.0) and k["entry_ens_a_range_pct"] == pytest.approx(1.0)
    assert max(n for p, iv, n, _ in net.calls) <= 1500


def _fees():
    import config
    c = config.trading_config
    return getattr(c, "taker_fee", c.trading_fee), getattr(c, "maker_fee", 0.00018)


@pytest.mark.parametrize("o", [exh(reason="STOP_LOSS"), exh(reason="MANUAL_CLOSE"), exh(is_paper=False), exh(entry_strategy="NOSPOT_SHORT"), exh(closed=U - 26 * HR)])
def test_other_closes_are_no_setup(monkeypatch, o):
    rows, calls, *_ = run(monkeypatch, orders=[o])
    assert not rows and not calls


@pytest.mark.parametrize("net,kw,code", [
    (Net(btc=(100.0, 100.5)), {}, "ENS_BTC_UP"), (Net(q=1e4), {}, "ENS_VOL24_LOW"), (Net(fail=["1h"]), {}, "ENS_NO_DATA"), (Net(fail=[("5m", 396)]), {}, "ENS_NO_DATA"),
    (Net(close=lambda t: close_at(t, base=1.7)), {}, "ENS_NO_BASE"), (Net(), dict(now=U + 181_000), "ENS_LATE"),
    (Net(), dict(orders=[exh(), exh(status="OPEN", closed_at=None, close_reason=None, entry_strategy="DISTRIBUTION_SHORT")]), "ENS_PAIR_HELD")])
def test_blocks_are_counted_and_journaled_once(monkeypatch, net, kw, code):
    rows, calls, blocks, _ = run(monkeypatch, net=net, passes=2, **kw)
    assert not calls and blocks == [code] and [r.block for r in rows] == [code]


def test_open_refusal_text_reaches_the_journal(monkeypatch):
    rows, calls, blocks, _ = run(monkeypatch, opens=False, passes=2)
    assert len(calls) == 1 and rows[0].status == "REFUSED" and "bot slots full" in rows[0].reason and blocks == []


def test_waits_then_ends_and_never_judges_a_hole(monkeypatch):
    up = lambda t: 1.9 if t >= U - 3 * HR else close_at(t)
    rows, calls, *_ = run(monkeypatch, net=Net(close=up))
    assert not calls and rows[0].status == X.WAIT_DOWN
    rows, calls, *_ = run(monkeypatch, net=Net(close=up), orders=[exh(closed=U - 24 * HR - 10 * MIN)])
    assert not calls and (rows[0].status, rows[0].block) == ("ENDED", X.E_NO_DOWN)

    class Hole(Net):
        async def klines(self, pair, iv, limit, end_ms=None, spot=False):
            r = await super().klines(pair, iv, limit, end_ms, spot)
            return r[:-1] if (iv == "5m" and limit < 300) else r                                                  # the last candle is not published yet
    rows, calls, *_ = run(monkeypatch, net=Hole())
    assert not calls and rows[0].status == X.WAIT_DOWN


def test_a_failed_read_is_tried_again_in_the_same_pass_and_other_coins_go_on(monkeypatch):
    class Slow(Net):
        n = 0

        async def klines(self, pair, iv, limit, end_ms=None, spot=False):
            if pair == "BANKUSDT" and iv == "5m" and limit < 300:
                self.n += 1
                if self.n <= 3:
                    raise asyncio.TimeoutError()
            r = await super().klines(pair, iv, limit, end_ms, spot)
            return r[1:] if (iv == "5m" and limit < 300) else r                                                    # the first candle never existed
    rows, calls, blocks, net = run(monkeypatch, net=Slow(), orders=[exh(), exh(pair="ZZZUSDT")])
    assert net.n == 4 and sorted(c["pair"] for c in calls) == ["BANKUSDT", "ZZZUSDT"] and {r.status for r in rows} == {"OPENED"}


def test_old_waiting_row_is_ended_and_off_or_paused_does_nothing(monkeypatch):
    old = dict(pair="ZUSDT", setup_at=ts(U - 30 * HR), is_paper=True, entry_price=1.0, status=X.WAIT_DOWN)
    rows, calls, *_ = run(monkeypatch, orders=[], setups=[old])
    assert rows[0].status == "ENDED" and rows[0].block == X.E_OLD
    for kw in (dict(th_kw=dict(encore_short_enabled=False)), dict(running=False)):
        rows, calls, *_ = run(monkeypatch, **kw)
        assert not rows and not calls


def test_failed_ledger_write_is_retried_and_never_judged_twice(monkeypatch):
    def hook(e):
        real, n = e._ens_update, []

        async def flaky(rid, **v):
            n.append(1)
            return False if len(n) == 1 else await real(rid, **v)
        e._ens_update = flaky
    rows, calls, *_ = run(monkeypatch, passes=3, hook=hook)
    assert len(calls) == 1 and rows[0].status == "OPENED"


# ── ③ the real open path ─────────────────────────────────────────────────────

def _open(monkeypatch, late_ms=0, **kw):
    import services.trading_engine as TE
    from tests import test_willy_global_hold_switch as W
    _patch(monkeypatch, TE, **kw)
    tp, sl = X.exit_levels(_th(), *_fees())
    return TE, W._e2e(monkeypatch, "ENSUSDT", direction="SHORT", encore_short=True, exhaustion_bar_close_ms=int(time.time() * 1000) - late_ms, entry_exh_tp_pct=tp, entry_exh_sl_pct=sl,
                      entry_exh_decision_price=1.0, entry_ens_base="B", entry_ens_exh_price=1.12, entry_ens_down_pct=10.7, entry_ens_btc4h_pct=-0.5, entry_bull_pct=50.0)


def test_open_position_tag_size_levels_backstop(monkeypatch):
    TE, (r, blocks, rows, opened) = _open(monkeypatch)
    assert r is not None and r.entry_strategy == r.cell_multiplier_source == "ENCORE_SHORT" and r.direction == "SHORT"
    assert r.leverage == 5 and r.cell_multiplier == pytest.approx(0.5)
    assert (r.entry_ens_base, r.entry_ens_exh_price, r.entry_ens_btc4h_pct) == ("B", 1.12, -0.5) and r.entry_exh_universe is None
    assert r.entry_exh_tp_pct == pytest.approx(10.07, abs=0.02) and r.entry_exh_sl_pct == pytest.approx(9.9, abs=0.02)      # never cut to EXHAUSTION's 6 % caps
    assert r.backstop_pct == TE.order_backstop_pct(TE.config.trading_config.thresholds, "ENCORE_SHORT", leverage=5) > 10.0
    assert TE._open_orders_cache["ENSUSDT"][-1]["stop_loss"] == pytest.approx(-10.0, abs=0.1)


def test_a_lower_stop_setting_never_pulls_the_safety_stop_inside_an_open_trade():
    import services.trading_engine as TE
    import config as C
    th = C.trading_config.thresholds.model_copy(update=_vals(encore_short_stop_pct=5.0))
    r = dict(entry_strategy="ENCORE_SHORT", leverage=5, entry_exh_tp_pct=10.07, entry_exh_sl_pct=9.9)
    assert EX.row_levels(r, th)[1] == 9.9 and TE.row_backstop_pct(th, r) >= 9.9 + 0.3
    assert TE.row_backstop_pct(C.trading_config.thresholds.model_copy(update=_vals()), r) == TE.order_backstop_pct(C.trading_config.thresholds, "ENCORE_SHORT", leverage=5)
    assert TE.row_backstop_pct(th, dict(r, entry_strategy="EXHAUSTION_SHORT", entry_exh_sl_pct=5.0)) == TE.order_backstop_pct(th, "EXHAUSTION_SHORT", leverage=5)


def test_open_position_late_and_backstop_refusals(monkeypatch):
    _, (r, blocks, *_x) = _open(monkeypatch, late_ms=170_000)
    assert r is not None                                                                            # 3 minutes, not EXHAUSTION's limit
    _, (r, blocks, *_x) = _open(monkeypatch, late_ms=181_000)
    assert r is None and "ENS_LATE" in blocks and "EXH_LATE" not in blocks
    _, (r, blocks, *_x) = _open(monkeypatch, encore_short_lev_mult=0.5)
    assert r is None and "ENS_BACKSTOP" in blocks


@pytest.mark.parametrize("last,opens", [(dict(entry_strategy="EXHAUSTION_SHORT", close_reason="FRENZY_TP", pnl=50.0), True), (dict(entry_strategy="EXHAUSTION_SHORT", close_reason="STOP_LOSS", pnl=-50.0), False),
                                        (dict(entry_strategy="DISTRIBUTION_SHORT", close_reason="FRENZY_TP", pnl=50.0), False)])
def test_no_reentry_wait_right_after_the_take_profit_only(monkeypatch, last, opens):
    import models
    import services.trading_engine as TE
    from tests import test_willy_global_hold_switch as W
    monkeypatch.setattr(TE.config.trading_config.investment, "cooldown_after_loss_minutes", 5)
    base = W._hold_db

    def seeded(mp, **k):
        async def go():
            eng, SL = await base(mp, **k)()
            async with SL() as s:
                now = dt.datetime.utcnow()
                s.add(models.Order(**dict(dict(pair="ENSUSDT", direction="SHORT", status="CLOSED", is_paper=True, confidence="STRONG_BUY", entry_price=1.1, quantity=1.0, investment=1.0, leverage=5,
                                               notional_value=5.0, opened_at=now - dt.timedelta(hours=2), closed_at=now - dt.timedelta(minutes=2)), **last)))
                await s.commit()
            return eng, SL
        return go
    monkeypatch.setattr(W, "_hold_db", seeded)
    _, (r, blocks, *_x) = _open(monkeypatch)
    assert (r is not None) is opens and ("ENS_COOLDOWN" in blocks) is (not opens)


# ── ④ the exits ──────────────────────────────────────────────────────────────

def _row(price_opened_min, **k):
    tp, sl = X.exit_levels(_th(), *_fees())
    return dict(dict(pair="ENXUSDT", direction="SHORT", status="OPEN", is_paper=True, entry_strategy="ENCORE_SHORT", confidence="STRONG_BUY", entry_price=1.0, quantity=100.0, investment=20.0,
                     leverage=5, notional_value=100.0, entry_fee=0.045, opened_at=dt.datetime.utcnow() - dt.timedelta(minutes=price_opened_min), entry_exh_tp_pct=tp, entry_exh_sl_pct=sl), **k)


CASES = [(0.93, 10, None), (0.899, 10, "FRENZY_TP"), (1.08, 10, None), (1.0995, 10, "STOP_LOSS"), (0.95, 25 * 60, None), (0.95, 120 * 60 + 2, "MAX_HOLD_TIME")]


@pytest.mark.parametrize("price,held,want", CASES)
def test_realtime_exit(monkeypatch, price, held, want):
    import models
    import services.trading_engine as TE
    _patch(monkeypatch, TE)
    closed = []

    async def go():
        eng, SL = await _hold_db(monkeypatch)()
        row = _row(held)
        async with SL() as s:
            o = models.Order(**row); s.add(o); await s.commit(); oid = o.id
        e = TE.TradingEngine(); e.is_running = True; e.is_paper_mode = True

        async def cp(db, order, px, reason):
            closed.append(reason); order.status = "CLOSED"; return order
        e.close_position = cp
        TE._open_orders_cache["ENXUSDT"] = [dict(id=oid, direction="SHORT", entry_price=1.0, quantity=100.0, entry_fee=0.045, stop_loss=-10.0, entry_strategy="ENCORE_SHORT",
                                                 opened_at=row["opened_at"], peak_pnl=0.0, trough_pnl=0.0, confidence="STRONG_BUY", entry_exh_tp_pct=row["entry_exh_tp_pct"],
                                                 entry_exh_sl_pct=row["entry_exh_sl_pct"])]
        await e.check_realtime_stop_loss("ENXUSDT", price)
        await eng.dispose()
    asyncio.run(go())
    assert [c.split(" ")[0] for c in closed] == ([want] if want else [])


@pytest.mark.parametrize("price,held,want", CASES)
def test_monitor_exit_chain(monkeypatch, price, held, want):
    import models
    import services.trading_engine as TE
    _patch(monkeypatch, TE)
    closed = []

    async def px(pair):
        return price
    monkeypatch.setattr(TE.binance_service, "get_current_price", px)
    monkeypatch.setattr(TE.websocket_tracker, "pair_silence_seconds", lambda p: 1.0)
    monkeypatch.setattr(TE.websocket_tracker, "get_tracker", lambda p: NS(last_price=price))
    monkeypatch.setattr(TE.websocket_tracker, "get_high_low", lambda p: (None, None))
    monkeypatch.setattr(TE.websocket_tracker, "update_price", lambda *a, **k: None)

    async def go():
        eng, SL = await _hold_db(monkeypatch)()
        async with SL() as s:
            s.add(models.Order(**_row(held, peak_pnl=0.0, trough_pnl=0.0, current_tp_level=1))); await s.commit()
        e = TE.TradingEngine(); e.is_running = True; e.is_paper_mode = True

        async def cp(db, order, px_, reason):
            closed.append(reason); order.status = "CLOSED"; return order
        e.close_position = cp
        async with SL() as db:
            await e.update_open_positions(db)
        await eng.dispose()
    asyncio.run(go())
    assert [c.split(" ")[0] for c in closed] == ([want] if want else [])


def test_the_other_shorts_keep_their_own_levels_and_hold():
    th = _th(exhaustion_max_hold_hours=24.0, exhaustion_tp_cap_pct=6.0, exhaustion_sl_cap_pct=6.0)
    r = dict(entry_exh_tp_pct=10.07, entry_exh_sl_pct=9.9)
    assert max(EX.row_levels(dict(r, entry_strategy="EXHAUSTION_SHORT"), th)) <= 6.0 and EX.row_levels(dict(r, entry_strategy="ENCORE_SHORT"), th) == (10.07, 9.9)
    assert EX.max_hold_minutes(th) == EX.max_hold_minutes(th, "NOSPOT_SHORT") == 1440 and EX.max_hold_minutes(th, "ENCORE_SHORT") == 7200


def test_resting_take_profit_sits_at_its_own_level():
    import services.resting_tp as R
    th = _th(resting_tp_exhaustion_enabled=True)
    assert R.RTP_SLEEVES["ENCORE_SHORT"] == "resting_tp_exhaustion_enabled"
    tp, sl = X.exit_levels(_th(), *_fees())
    o = NS(**_row(1))
    t = R._exhaustion_row_target(th, o)
    assert t[1] == "FRENZY_TP" and t[0] == pytest.approx(10.0, abs=0.03)                            # the maker limit rests at +10 % net, not EXHAUSTION's 6 %


# ── ⑤ config, surfaces, scout ────────────────────────────────────────────────

def test_config_defaults_json_and_ui():
    import config as C
    f = type(C.trading_config.thresholds).model_fields
    js = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    html = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
    assert f["encore_short_enabled"].default is False and js["encore_short_enabled"] is True
    for k, d in X.DEFAULTS.items():
        assert f[X.FIELDS[k]].default == d == js[X.FIELDS[k]], k
        assert html.count(f"'{X.FIELDS[k]}', ") == 1, k                                            # one list → load + save
    for m in ("enabled", "down", "base-range", "base-above", "btc4h", "min-vol", "tp", "stop", "max-hold", "invest-mult", "lev-mult"):
        assert html.count(f'id="config-ens-{m}"') == 1, m
    assert "encore_short_enabled: document.getElementById('config-ens-enabled')?.checked ?? false" in html and "config.thresholds.encore_short_enabled === true" in html
    assert html.count("ENCORE_SHORT_NUM_FIELDS") == 3 and "ENCORE_SHORT (DECISION_LOG 870)" in html and "m.encore_short_enabled === undefined" in html
    assert html.count("_stratRaw === 'ENCORE_SHORT' ? 'ENC-S'") == 2 and '<option value="ENCORE_SHORT">' in html


def test_contracts_and_scout():
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import pandas as pd
    import main as M
    import observe_registry as OR
    import scout_encore_short_870 as SC
    import services.trading_engine as TE
    th = TE.config.trading_config.thresholds
    assert TE.TradingEngine.stamp_class("entry_ens_base") == "sleeve" and TE._ema13_cross_exit_applies("ENCORE_SHORT") is False
    assert TE.bot_own_stop_pct(th, "ENCORE_SHORT") == 10.0 and TE.pair_reason_stampable("ENS_NO_BASE") is False
    src = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
    assert src.count("await _encore_short_reset_state(db, is_paper)") == 2 and "trading_engine.ens_pass()" in src and 'e="ENCORE_SHORT"' in src
    f = pd.DataFrame(dict(pnl_percentage=[10.0, -10.0], entry_ens_base=["A", "B"]))
    t = "\n".join(SC.report(frame=f, dec=pd.DataFrame(dict(ens_status=["BLOCKED", "ENDED"], ens_block=["ENS_NO_BASE", "NO_DOWN10"]))))
    assert "2 · 50 % wins · avg +0.00 %" in t and "ENS_NO_BASE 1" in t and "none yet" in "\n".join(SC.report(frame=f[:0], dec=pd.DataFrame()))
    js = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert all(js[k] == v for k, v in OR.BOOKED["scout_encore_short_870.py"].items())


def test_status_line_and_terminal_chip():
    from services import sleeve_status as SS
    th = _th()
    r = SS.ens_line([dict(status="WAIT_DOWN", block=None, reason=None, setup_ms=U - HR, at_ms=U - HR)], U, th)
    assert r["state"] == "waiting" and "10 %" in r["reason"]
    assert SS.ens_line([dict(status="BLOCKED", block="ENS_NO_BASE", reason="x", setup_ms=U - HR, at_ms=U)], U, th)["reason"] == "no flat base"
    assert SS.ens_line([dict(status="ENDED", block="NO_DOWN10", reason="x", setup_ms=U - HR, at_ms=U)], U, th) is None and SS.active_sleeves(th)["ENS"] is True
