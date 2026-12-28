"""🔄 DECISION_LOG 868 — EXH_REVERSAL declared-override entry block: BTC readings, the bearish share 60 min ago from the scan's own candles, the pure rule,
config / UI / snapshot parity, the REAL engine judge (blocked → journaled, never ordered; unread → traded, counted), the hourly BTC cache, stamps, scout.
No network."""
import asyncio
import json
import math
import os
import sys
import time

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts", "route_b_signals"), os.path.join(ROOT, "scripts"), ROOT]
from services import exhaustion as X  # noqa: E402
from tests import test_exhaustion_short as TX  # noqa: E402

DAY, H, M5 = 86_400_000, 3_600_000, 300_000
HC = 1_800_000_000_000 // DAY * DAY + 5 * H
UP = dict(r4=0.25, atr=0.75)


def _th(**kw):
    return TX._th(**dict(dict(exhaustion_reversal_block_enabled=True), **kw))


def _src(p):
    return open(os.path.join(ROOT, p), encoding="utf-8").read()


def _h1(n=400):
    c = [100.0 + 5 * math.sin(i / 7) + i * 0.01 for i in range(n)]
    return [[HC - (n - i) * H, c[i], c[i] + 0.6 + (i % 5) * 0.1, c[i] - 0.5, c[i], 1.0] for i in range(n)]


def test_btc_readings_match_pandas():
    h = _h1()
    x = X.btc_reversal_inputs(h[::-1] + [[HC, 1, 9, 1, 5.0]], HC)                                # any order · the running hour is ignored
    d = pd.DataFrame(h, columns=list("tohlcv"))
    pc = d.c.shift(1).fillna(d.c)
    tr = pd.concat([d.h - d.l, (d.h - pc).abs(), (d.l - pc).abs()], axis=1).max(axis=1)
    assert x["atr"] == pytest.approx(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1] / d.c.iloc[-1] * 100)
    assert x["r4"] == pytest.approx((d.c.iloc[-1] / d.c.iloc[-5] - 1) * 100)


def test_btc_readings_refuse_gaps_stale_and_short():
    h = _h1()
    for bad in (h[:-1], h[:100] + h[101:], h[-199:], [], None, ["x"]):
        assert X.btc_reversal_inputs(bad, HC) is None
    assert X.btc_reversal_inputs(h[-200:], HC) is not None


def _coin(slope, n=100, end=HC, last=None):
    """n 5m bars: +slope % a bar until 60 min before the last bar, then +last (default the same)."""
    c, out = 100.0, []
    for i in range(n):
        c *= 1 + (slope if i < n - 12 or last is None else last) / 100
        out.append([end - (n - 1 - i) * M5, c, c, c, c, 1.0])
    return out


def test_bear_share_ago_reads_the_past_not_the_present():
    coins = [_coin(-0.05, last=0.4)] * 30 + [_coin(0.05, last=-0.4)] * 10                        # fell then, rise now · and the reverse
    assert X.bear_share_ago(coins, 0.02) == 75.0
    rows = coins[0]
    e = pd.Series([r[4] for r in rows[:-12]]).ewm(span=20, adjust=False).mean()                   # the [BREADTH] measure, on the bars up to 60 min ago
    chg = (e.iloc[-1] / e.iloc[-4] - 1) * 100
    assert X.bear_share_ago([rows] * 30, -chg - 1e-9) == 100.0 and X.bear_share_ago([rows] * 30, -chg + 1e-9) == 0.0
    assert X.bear_share_ago(coins, 0.02, back_ms=0) == 25.0
    assert X.bear_share_ago([_coin(0.0)] * 30, 0.02) == 0.0


def test_bear_share_ago_needs_enough_coins():
    ok, hole = _coin(-0.05), [r for r in _coin(-0.05) if r[0] != HC - H]
    assert X.bear_share_ago([ok] * 29, 0.02) is None and X.bear_share_ago([ok] * 30, 0.02) == 100.0
    assert X.bear_share_ago([ok] * 32 + [None] * 8, 0.02) == 100.0 and X.bear_share_ago([ok] * 32 + [hole] * 9, 0.02) is None
    assert X.bear_share_ago([ok] * 40 + [_coin(-0.05, n=70)] * 5 + [["x"]], 0.02) == 100.0
    for bad in (None, [], "x"):
        assert X.bear_share_ago(bad, 0.02) is None


def test_same_measure_as_the_scan():
    import random
    from services.indicators import calculate_indicators, determine_macro_regime
    rnd = random.Random(8)
    coins = []
    for _ in range(40):
        c, rows = 100.0, []
        for i in range(100):
            c *= 1 + rnd.gauss(0, 0.1) / 100
            rows.append([HC - (99 - i) * M5, c, c * 1.001, c * 0.999, c, 10.0])
        coins.append(rows)

    def scan(cut):                                                                               # what the scan's Phase 1 / 2 does with the same candles
        ind = [calculate_indicators(r[:cut]) for r in coins]
        return round(sum(determine_macro_regime(d["ema20"], d["ema20_prev3"], 0.02) == "BEARISH" for d in ind) / len(ind) * 100, 1)
    assert X.bear_share_ago(coins, 0.02, back_ms=0) == scan(None) and X.bear_share_ago(coins, 0.02) == scan(-12)
    assert scan(None) != scan(-12) and 0 < scan(-12) < 100


def test_rule_table():
    th = _th()
    code, unread, why = X.reversal_block(UP, -5.0, "FRENZY", th)
    assert (code, unread) == (X.B_REVERSAL, False) and "-5.0 points" in why and "+0.25 %" in why and len(why) <= 240     # every cut inclusive
    assert X.reversal_block(UP, -40.0, None, th)[0] == X.B_REVERSAL
    no = (None, False, "")
    assert X.reversal_block(UP, -4.9, "FRENZY", th) == no and X.reversal_block(UP, 20.0, "FRENZY", th) == no
    assert X.reversal_block(dict(UP, r4=0.24), -30.0, "FRENZY", th) == no and X.reversal_block(dict(UP, atr=0.74), -30.0, "FRENZY", th) == no
    assert X.reversal_block(None, 3.0, "FRENZY", th) == no and X.reversal_block(dict(r4=-1.0), None, "FRENZY", th) == no       # one leg says no = no
    for x, d in ((None, -30.0), ({}, -30.0), (UP, None), (UP, float("nan")), (dict(r4=1.0), -30.0), (None, None)):
        assert X.reversal_block(x, d, "FRENZY", th)[:2] == (None, True)
    assert X.reversal_block(UP, -30.0, "WIDE", th) == no and not X.reversal_judged("WIDE", th)
    for off in (False, "yes", 1, None):
        assert X.reversal_block(UP, -30.0, "FRENZY", _th(exhaustion_reversal_block_enabled=off)) == no
    own = _th(exhaustion_reversal_bear_drop_min=20.0, exhaustion_reversal_btc_4h_min_pct=1.0, exhaustion_reversal_btc_atr1h_min_pct=0.5)
    assert X.reversal_block(dict(r4=1.0, atr=0.5), -20.0, "FRENZY", own)[0] == X.B_REVERSAL
    assert X.reversal_block(dict(r4=1.0, atr=0.5), -19.0, "FRENZY", own) == no


def test_config_ui_exports_and_snapshot():
    import config as C
    import today_stack as TS
    errs = " | ".join(X.exhaustion_config_errors(_th(exhaustion_reversal_block_enabled="yes", exhaustion_reversal_bear_drop_min=0,
                                                     exhaustion_reversal_btc_4h_min_pct=-1, exhaustion_reversal_btc_atr1h_min_pct=99)))
    f = type(C.trading_config.thresholds).model_fields
    js, html = json.loads(_src("trading_config.json"))["thresholds"], _src("templates/index.html")
    for k, dflt, live, i in (("exhaustion_reversal_block_enabled", False, True, "config-exh-reversal-enabled"),
                             ("exhaustion_reversal_bear_drop_min", 5.0, 5.0, "config-exh-reversal-drop"),
                             ("exhaustion_reversal_btc_4h_min_pct", 0.25, 0.25, "config-exh-reversal-btc4h"),
                             ("exhaustion_reversal_btc_atr1h_min_pct", 0.75, 0.75, "config-exh-reversal-atr")):
        assert k in errs and f[k].default == dflt and js[k] == live and TS.ENTRY_SNAPSHOT[k] == live, k
        assert html.count(f'id="{i}"') == 1, i
        if i != "config-exh-reversal-enabled":
            assert f"['{i}', '{k}', {dflt}]" in html
            assert [ln for ln in html.split("\n") if f'id="{i}"' in ln and f'value="{dflt:g}"' in ln]
    assert X.exhaustion_config_errors(C.trading_config.thresholds) == []
    assert "exhaustion_reversal_block_enabled: document.getElementById('config-exh-reversal-enabled')?.checked ?? false" in html
    assert "config.thresholds.exhaustion_reversal_block_enabled === true" in html
    assert "EXH_REVERSAL (DL 868, declared override): ${_bt.exhaustion_reversal_block_enabled === true ? 'ON' : 'OFF'}" in html   # _buildConfigLines → both exports
    from services import sleeve_status as SS
    assert SS.EXH_REASON["EXH_REVERSAL"] and SS.EXH_REASON["EXH_REVERSAL_UNREAD"]


def _go(x=UP, now=60.0, ago=80.0, on=True, snap="auto"):
    import services.trading_engine as TE
    mp, reads = pytest.MonkeyPatch(), []
    try:
        mp.setattr(TE, "_market_stamps_snap", (time.time(), 20.0, now, 1.0, ago) if snap == "auto" else snap)

        def hook(e):
            async def sh(db):
                return 5000.0

            async def rv(T):
                reads.append("btc")
                return x
            e._exh_shadow_notional, e._exh_btc_reversal = sh, rv
        return TX._run(mp, k=1, th_kw=dict(exhaustion_reversal_block_enabled=on), oi_rows=[], engine_hook=hook) + (reads,)
    finally:
        mp.undo()


def test_engine_blocks_journals_and_never_orders():
    e, opens, sig, _, _, reads = _go()
    assert opens == [] and e.blocks.count("EXH_REVERSAL") == 1 and reads == ["btc"]
    s = sig[0]
    assert s.status == "BLOCKED" and s.block == "EXH_REVERSAL" and "-20.0 points" in s.reason and len(s.reason) <= 240
    assert s.decision_price and s.tp_pct and s.sl_pct and s.shadow_notional_usd == 5000.0 and s.model_slip_pct is not None


def test_engine_trades_when_a_leg_says_no_unread_or_off():
    e, opens, _, _, _, _ = _go(ago=60.0)
    assert len(opens) == 1 and e.blocks == [] and opens[0]["entry_exh_bear_chg60"] == 0.0
    assert (opens[0]["entry_exh_btc_ret4h"], opens[0]["entry_exh_btc_atr1h"]) == (0.25, 0.75)
    e, opens, _, _, _, _ = _go(x=dict(UP, r4=-1.4))                                              # HOLO: easing, but BTC was falling
    assert len(opens) == 1 and e.blocks == [] and opens[0]["entry_exh_bear_chg60"] == -20.0
    e, opens, _, _, _, reads = _go(on=False)
    assert len(opens) == 1 and e.blocks == [] and reads == [] and opens[0]["entry_exh_bear_chg60"] is None and opens[0]["entry_exh_btc_ret4h"] is None
    old = (time.time() - 3600, 20.0, 60.0, 1.0, 80.0)
    for kw in (dict(x=None), dict(ago=None), dict(snap=None), dict(snap=old), dict(snap=(time.time(), 20.0, 60.0, 1.0))):
        e, opens, _, _, _, _ = _go(**kw)
        assert len(opens) == 1 and e.blocks == ["EXH_REVERSAL_UNREAD"], kw


def test_judged_last_and_only_by_exh():
    src = _src("services/trading_engine.py")
    ry, rv = src.index("_exh_rules.rally_block(_ry"), src.index("_exh_rules.reversal_block(_rv")
    assert ry < rv < src.index('logger.warning(f"[EXHAUSTION_SHORT] {pair}: {why} · TP {tp:.2f} % / SL {sl:.2f} %')
    assert src.count("_exh_rules.reversal_block(") == 1
    assert "_exh_rules.bear_share_ago([r.get('ohlcv') for r in _collected], _breadth_flat_th)" in src


def test_btc_read_is_cached_per_hour_and_retried(monkeypatch):
    import services.trading_engine as TE
    e = TE.TradingEngine.__new__(TE.TradingEngine)
    calls, ok = [], [False]

    async def kl(sym, iv, n, end_ms=None, spot=False):
        calls.append((sym, iv, n, end_ms))
        return [r for r in _h1() if r[0] <= end_ms][-n:] if ok[0] else None
    monkeypatch.setattr(TE.binance_service, "fetch_exh_klines", kl)
    monkeypatch.setattr(TE, "_bs_ban_active", lambda: False)
    go = lambda t: asyncio.run(e._exh_btc_reversal(t))  # noqa: E731
    assert go(HC + 900_000) is None and len(calls) == 1                                          # a failed read is not kept
    ok[0] = True
    x = go(HC + 900_000)
    assert x["atr"] > 0 and calls[-1] == ("BTCUSDT", "1h", 499, HC - 1) and go(HC + 2_700_000) is x and len(calls) == 2
    assert go(HC + H) is None and len(calls) == 3                                                # the next hour is read again
    monkeypatch.setattr(TE, "_bs_ban_active", lambda: True)
    assert go(HC + 2 * H) is None and len(calls) == 3


STAMPS = ("entry_exh_bear_chg60", "entry_exh_btc_ret4h", "entry_exh_btc_atr1h")


def test_stamps_columns_and_migration():
    import models
    from services.trading_engine import TradingEngine
    db, src = _src("database.py"), _src("services/trading_engine.py")
    for c in STAMPS:
        assert c in models.Order.__table__.columns and f"'{c}'" in db and TradingEngine.stamp_class(c) == "sleeve" and f"{c}={c}" in src


def test_the_fill_keeps_the_stamps(monkeypatch):
    r, *_ = TX._e2e(monkeypatch, n_open=0, exhaustion_short=True, exhaustion_bar_close_ms=int(time.time() * 1000), entry_exh_tp_pct=5.0, entry_exh_sl_pct=2.0,
                    entry_exh_bear_chg60=-12.5, entry_exh_btc_ret4h=-0.4, entry_exh_btc_atr1h=0.8)
    assert tuple(getattr(r, c) for c in STAMPS) == (-12.5, -0.4, 0.8)


def test_scout_alert(tmp_path):
    import observe_registry as R
    import scout_exh_reversal_868 as S
    assert S.CUTS == {k: X.exhaustion_params(_th())[k] for k in S.CUTS} and "scout_exh_reversal_868.py" in R.EXIT
    t0 = S.SQ8.SO._ms("2027-01-01T00:00:00")
    iso = lambda t: pd.Timestamp(t, unit="ms").strftime("%Y-%m-%dT%H:%M:%S")  # noqa: E731
    base = dict(exh_block="EXH_REVERSAL", exh_decision_price=1.0, exh_tp_pct=6.0, exh_sl_pct=3.0, exh_atr_pct=2.0, exh_model_slip_pct=0.0)
    j = pd.DataFrame([dict(base, pair=f"P{i}USDT", exh_signal_at=iso(t0 + i * DAY)) for i in range(5)]
                     + [dict(base, pair="XUSDT", exh_block="EXH_RALLY", exh_signal_at=iso(t0))])
    fetch = lambda p, t, now: ([[t + i * 60_000, *b] for i, b in enumerate([(1.0, 1.001, 0.999, 1.0)] * 3 + [(1.0, 1.0, 0.93, 0.94)])], [(t + 9 * H, 0.0, 1.0)])  # noqa: E731
    kw = dict(floor_ms=t0, fetch_fn=fetch, state_path=str(tmp_path / "s.json"), cache_path=str(tmp_path / "c.json"), now_ms=t0 + 9 * DAY)
    txt = S.report(j, **kw)
    assert "EXH_REVERSAL alert (DECISION_LOG 868" in txt and "priced 5 · 5 won" in txt and "REVERT ALERT" in txt and "⚠" not in txt
    assert "FIRST5@868" in json.loads((tmp_path / "s.json").read_text())
    assert "DECISION_LOG 868 commit is not in git" in S.report(j, floor_ms=None)
    assert "import scout_exh_reversal_868 as _rv8" in _src("scripts/opportunity_scout.py")
    gi = _src(".gitignore")
    assert "reports/SCOUT_EXH_REVERSAL_868.json" in gi and "reports/.exh_reversal_868_cache.json" in gi
