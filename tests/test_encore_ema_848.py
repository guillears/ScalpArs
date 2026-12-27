"""🕐 DL 848 — ENCORE's hourly EMA exit: a losing trade is sold at market when an hourly candle closes below its EMA20. Pure rule, the exit flag, the hourly pass, manual
trades on ENCORE's exit, the scout walk / gate, config / UI parity."""
import json
import os
import subprocess
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests"), os.path.join(ROOT, "scripts")]
from services import encore as X  # noqa: E402

MIN, HR = 60_000, 3_600_000


class TH:
    def __init__(self, **kw):
        self.__dict__.update({X.FIELDS[k]: v for k, v in X.DEFAULTS.items()})
        self.__dict__.update(kw)


def k1(closes, T):
    n = len(closes)
    return [[T - (n - i) * HR, str(c), str(c * 1.01), str(c * 0.99), str(c), "1", T - (n - i) * HR + HR - 1] for i, c in enumerate(closes)]


def test_ema_line_is_the_plain_ema_on_closed_hours():
    import pandas as pd
    T = 490_000 * HR
    c = [100 + (i * 7 % 13) - i * 0.05 for i in range(120)]
    close, e = X.ema_line(k1(c, T), T, 20)
    assert close == pytest.approx(c[-1]) and e == pytest.approx(pd.Series(c).ewm(span=20, adjust=False).mean().iloc[-1])
    running = k1(c, T) + [[T, "1", "1", "1", "1", "1", T + HR - 1]]                                   # the hour still running never counts
    assert X.ema_line(running, T, 20) == (close, e)
    assert X.ema_line(k1(c, T)[:-1], T, 20) == (None, None)                                             # the candle that just closed is not served yet
    assert X.ema_line(k1(c[:20], T), T, 20) == (None, None) and X.ema_line(k1(c[:21], T), T, 20)[1] is not None
    for bad in (None, [], [["x"]], k1(c[:-1] + [float("nan")], T)):
        assert X.ema_line(bad, T, 20) == (None, None)


def test_ema_exit_needs_both_a_loss_and_a_close_under_the_ema():
    f = X.ema_exit
    assert f(98, 99, 100) and not f(98, 97, 100) and not f(101, 102, 100) and not f(100, 101, 100) and not f(99, 99, 100)
    assert not f(None, 99, 100) and not f(98, None, 100) and not f(98, 99, None)


def test_a_close_is_below_the_new_ema_exactly_when_it_is_below_the_last_one():
    """the badge shows the last hour's EMA as the next candle's line — that is exact, not an estimate."""
    T = 490_000 * HR
    c = [100 + (i * 5 % 11) for i in range(80)]
    e0 = X.ema_line(k1(c, T), T, 20)[1]
    for nxt in (e0 * 0.999, e0 * 1.001):
        cl, e1 = X.ema_line(k1(c + [nxt], T + HR), T + HR, 20)
        assert (cl < e1) == (nxt < e0)


def test_the_flag_sells_a_loser_and_never_a_trade_in_profit():
    th, f = TH(), X.encore_exit_for
    assert f(100.0, 97.0, 1.0, 0.05, -3.1, 1.0, 60, th, atr=9.0, oi_exit=X.R_EMA)[:2] == (True, "ENCORE_EMA")
    assert f(100.0, 100.5, 1.0, 0.05, 0.4, 1.0, 60, th, atr=9.0, oi_exit=X.R_EMA)[0] is False
    assert f(100.0, 100.0, 1.0, 0.05, -0.1, 1.0, 60, th, atr=9.0, oi_exit=X.R_EMA)[0] is False
    assert f(100.0, 89.0, 1.0, 0.05, -11.1, 1.0, 60, th, atr=9.0, oi_exit=X.R_EMA)[:2] == (True, "STOP_LOSS")       # the stop first
    assert f(100.0, 100.5, 1.0, 0.05, 0.4, 1.0, 7200, th, atr=9.0, oi_exit=X.R_EMA)[:2] == (True, "MAX_HOLD_TIME")   # a pending flag never hides the time exit
    assert f(100.0, 97.0, 1.0, 0.05, -3.1, 1.0, 60, th, atr=9.0, oi_exit=X.R_FADE)[:2] == (True, "ENCORE_FADE")


def _net(H, hourly):
    class N(H.Net):
        async def klines(self, pair, iv, limit, end_ms=None, spot=False):
            if iv == '1h' and limit == X.EMA_BARS:
                self.calls.append((iv, limit, end_ms))
                return hourly(end_ms + 1)
            return await super().klines(pair, iv, limit, end_ms, spot)
    return N(H.path)


FALL = lambda T: k1([110.0] * 60 + [96.0], T)          # EMA20 ≈ 108.7, the last hour closed at 96 (entry 100)


def _go(T, opened, hourly=FALL, **k):
    import test_encore_long_677 as H
    n = _net(H, hourly)
    mp = pytest.MonkeyPatch()
    try:
        o = H.ht(opened, entry_strategy=k.pop("strategy", "ENCORE_LONG"), encore_atr1h=9.0, peak_pnl=1.0, entry_price=100.0, **k.pop("row", {}))
        e, _, od, _, _ = H.run_pass(mp, [], n, T, orders=[o], th_kw=dict(dict(encore_long_enabled=False), **k.pop("th", {})), **k)
        return e, od[0].id, n, e.encore_ema(od[0].id)
    finally:
        mp.undo()


def test_the_hourly_pass_arms_the_sale():
    import test_encore_long_677 as H
    T = H.T0
    assert T % HR == 0
    e, i, n, px = _go(T, T - 3 * HR)                                                                   # upkeep runs with the sleeve off
    assert e.encore_rt(i)[1] == "ENCORE_EMA" and px == pytest.approx(X.ema_line(FALL(T), T, 20)[1])
    assert [c for c in n.calls if len(c) == 3] == [('1h', X.EMA_BARS, T - 1)]
    e, i, _, px = _go(T, T - 3 * HR, hourly=lambda t: k1([90.0] * 60 + [96.0], t))                     # losing but above its EMA
    assert e.encore_rt(i)[1] is False and px is not None
    e, i, _, _ = _go(T, T - 3 * HR, hourly=lambda t: k1([110.0] * 60 + [101.0], t))                    # under the EMA but not losing
    assert e.encore_rt(i)[1] is False


def test_only_a_candle_that_closed_after_the_entry_counts():
    import test_encore_long_677 as H
    T = H.T0
    e, i, _, px = _go(T + 5 * MIN, T + 5_000)
    assert e.encore_rt(i)[1] is False and px is not None                                                # the level shows, nothing is armed


def test_read_once_an_hour_and_retried_after_a_failed_read():
    import test_encore_long_677 as H
    T, seen = H.T0, []

    def flaky(t):
        seen.append(t)
        return None if len(seen) == 1 else FALL(t)
    e, i, _, _ = _go(T, T - 3 * HR, hourly=flaky, passes=4)                                            # 12:00 fails, 12:05 reads, 12:10 / 12:15 do not read again
    assert seen == [T, T] and e.encore_rt(i)[1] == "ENCORE_EMA"


def test_a_new_hour_replaces_the_last_verdict():
    import test_encore_long_677 as H
    T = H.T0
    e, i, _, _ = _go(T, T - 3 * HR, hourly=lambda t: FALL(t) if t == T else k1([90.0] * 60 + [96.0], t), passes=13)
    assert e.encore_rt(i)[1] is False


def test_switched_off_reads_nothing_and_arms_nothing():
    import test_encore_long_677 as H
    T = H.T0
    e, i, n, px = _go(T, T - 3 * HR, th=dict(encore_ema_exit_hours=0.0))
    assert e.encore_rt(i)[1] is False and px is None and not [c for c in n.calls if len(c) == 3]


def test_a_manual_trade_is_never_sold_on_a_candle_from_before_the_switch():
    import test_encore_long_677 as H
    T, man = H.T0, dict(strategy="MANUAL")
    e, i, _, px = _go(T + 5 * MIN, T - 3 * HR, row=dict(manual_exit_mode="ENCORE"), **man)            # picked at 12:0x: the 12:00 candle is older
    assert e.encore_rt(i)[1] is False and px is not None and e.encore_ema_armed(i) is False
    e, i, _, _ = _go(T + 5 * MIN, T - 3 * HR, row=dict(manual_exit_mode="ENCORE"), passes=12, **man)   # … the 13:00 one counts
    assert e.encore_rt(i)[1] == "ENCORE_EMA" and e.encore_ema_armed(i) is True
    e, i, _, _ = _go(T + 5 * MIN, T - 3 * HR)                                                          # the bot's own trade: read after a restart at once
    assert e.encore_rt(i)[1] == "ENCORE_EMA"


def test_a_flag_of_an_older_hour_is_dropped_even_during_a_ban():
    import inspect
    import services.trading_engine as TE
    src = inspect.getsource(TE.TradingEngine._encore_positions)
    assert src.index("m.get('ema_hour') != int(T) // 3_600_000") < src.index("_bs_ban_active()") < src.index("fetch_exh_klines")


def test_a_manual_trade_on_encores_exit_runs_it():
    import test_encore_long_677 as H
    from services import sleeve_exits as SX
    T = H.T0
    e, i, _, _ = _go(T, T - 3 * HR, strategy="MANUAL", row=dict(manual_exit_mode="ENCORE"))
    assert e.encore_rt(i)[1] == "ENCORE_EMA"
    row = dict(manual_exit_mode="ENCORE", entry_price=100.0, quantity=1.0, entry_fee=0.05)
    assert SX.exit_for(TH(), row, 97.0, -3.1, 1.0, 60, 0.00045, 9.0, X.R_EMA)[0] == "MANUAL_EMA"
    assert SX.exit_for(TH(), row, 100.5, 0.4, 1.0, 60, 0.00045, 9.0, X.R_EMA)[0] is None
    t = SX.texts(TH(), dict(mode="ENCORE", encore_atr=2.0, hold_min=7200, runner_k=None), 100.0)
    assert "below its 20-hour average (EMA20)" in t["sl_note"]
    assert SX.texts(TH(encore_ema_exit_hours=0.0), dict(mode="ENCORE", encore_atr=2.0, hold_min=7200, runner_k=None), 100.0)["sl_note"] == ""


def test_scout_walk_fires_on_the_same_hour_as_the_bot():
    import numpy as np
    import scout_ht_encore130_677 as S
    rng, fired = np.random.default_rng(848), 0
    for _ in range(40):
        t0 = 490_000 * HR
        n = 200 * 60
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
        A = dict(t=t0 + np.arange(n) * MIN, o=c, h=c, l=c, c=c, v=c)
        i, E = 100 * 60 + int(rng.integers(0, 120)), None
        E = c[i] * 1.001
        h1 = S.hours_of(A)
        x = S.ema_first(A, i, n, E, h1)
        want = None
        for T in range((int(A["t"][i]) // HR + 1) * HR, t0 + n * MIN + 1, HR):
            if X.ema_exit(*X.ema_line(h1, T, 20), E):
                want = int((T - MIN - t0) // MIN) - i
                break
        assert x == want
        fired += x is not None
    assert fired >= 20


def test_scout_gate_reads_the_ema_sales():
    import pandas as pd
    import scout_encore_long_677 as S
    assert S.fade_gate([3.0, 1.0, -2.0, 0.5, 0.1], "EMA", "the exit without the rule", "x")[0] == "KEEP"
    st, tx = S.fade_gate([1.0, -9.0, 1.0, 1.0, 1.0], "EMA", "the exit without the rule", "encore_ema_exit_hours back to 0")
    assert st == "REVIEW" and "encore_ema_exit_hours back to 0" in tx and "the exit without the rule" in tx
    f = pd.DataFrame([dict(pair="A", o=pd.Timestamp(S.ERA_689_MS + HR, unit="ms"), closed_at=pd.Timestamp(S.ERA_689_MS + 3 * HR, unit="ms"), pnl_percentage=-3.0, close_reason="ENCORE_EMA",
                           entry_enc_kind="REAL")])

    def bars(p, a, z):                                                                               # 100, then 97 when it was sold, then 80: the sale saved the gap to 80, ≈ 17 points
        out = []
        for t in range(a, z, MIN):
            k = (t - S.ERA_689_MS - HR) / HR
            c = 100.0 if k < 1 else 97.0 if k < 5 else 80.0
            out.append([t, c, c * 1.02, c * 0.98, c, 1.0, t + MIN - 1, 100.0, 1, 0.5, 50.0])
        return out
    now = S.ERA_689_MS + 30 * 24 * HR
    d = S.fade_vs_trail(f, now, bars, fade=30.0)
    assert d[0] is not None and 16 < d[0] < 18
    t = "\n".join(S.report(frame=f, dec=pd.DataFrame(), now_ms=now, bars_fn=bars))
    assert "🕐 HOURLY EMA EXIT (DL 848): **COLLECTING**" in t and "1/5 priced EMA sales" in t and "1 EMA sales of 1 fills" in t


def test_config_ui_exports_parity():
    import config
    import observe_registry as OR
    assert config.SignalThresholds().encore_ema_exit_hours == 20.0
    js = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert js["encore_ema_exit_hours"] == 20.0
    html = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
    assert html.count('id="config-enc-ema"') == 1 and "['config-enc-ema', 'encore_ema_exit_hours', 20.0]" in html
    assert html.count("🕐 hourly EMA exit (DL 848)") == 1 and "🕐 EMA exit ${" in html
    main = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
    assert "1h close < EMA%g while losing / " in main and '"encore_ema1h": trading_engine.encore_ema(o.id), "encore_ema_armed": trading_engine.encore_ema_armed(o.id)' in main
    for v, bad in ((5.0, True), (20.5, True), (101.0, True), (0.0, False), (10.0, False), (100.0, False)):
        assert any("encore_ema_exit_hours" in e for e in X.encore_config_errors(TH(encore_ema_exit_hours=v))) is bad
    assert OR.EXIT["scout_ht_encore130_677.py"]["walks"]["encore_ema_exit_hours"] == 20.0 == OR.BOOKED["scout_encore_long_677.py"]["encore_ema_exit_hours"]


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_the_flag_and_its_hover():
    html = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
    a = html.index("const _enSl = Number(_rtTh.encore_stop_pct) || 10")
    z = html.index("} else if ((o.entry_strategy || '') === 'DISTRIBUTION_SHORT') {", a)
    js = ("const window = {_cachedConfig: {taker_fee: 0.0005}};\nfunction f(o, _rtTh) { let tpTierBadge = '';\n" + html[a:z] + "\nreturn tpTierBadge; }\n"
          "const B = {entry_strategy: 'ENCORE_LONG', entry_price: 100, quantity: 1, entry_fee: 0.05, peak_pnl: 2, opened_at: new Date().toISOString(), encore_atr1h: 4};\n"
          "const T = {encore_stop_pct: 10, encore_atr_trail_mult: 5, encore_fade_exit_min_gain_pct: 30, encore_max_hold_hours: 120, encore_ema_exit_hours: 20};\n"
          "console.log(JSON.stringify([f({...B, encore_ema1h: 97.5}, T), f({...B, encore_ema1h: 104}, T), f({...B, encore_ema1h: null}, T), f({...B, encore_ema1h: 80}, T),"
          " f({...B, encore_ema1h: 97.5}, {...T, encore_ema_exit_hours: 0}), f({...B, encore_ema1h: 125, peak_pnl: 45}, T), f({...B, encore_ema1h: 97.5, encore_ema_armed: true}, T)]));")
    r = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert ">🛑 −10 · 🕐 −2.5</span>" in r[0] and "closes below 97.5 (−2.5%, its EMA20). Never while in profit." in r[0]
    assert ">🛑 −10 · 🕐 entry</span>" in r[1] and "closes below 100 (our entry price; its EMA20 is higher)" in r[1]
    assert ">🛑 −10</span>" in r[2] and "level not read yet" in r[2]
    assert ">🛑 −10</span>" in r[3] and "so the stop comes first" in r[3]
    assert ">🛑 −10</span>" in r[4] and "Hourly check" not in r[4]
    assert "sold as soon as the price is under our entry" in r[6]
    assert "🏃 +" in r[5] and "🕐 entry" not in r[5] and "so the trail comes first" in r[5]
