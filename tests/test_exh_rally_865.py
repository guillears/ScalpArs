"""🐂 DECISION_LOG 865 — EXH_RALLY declared-override entry block: BTC readings, the account-ratio read, the pure rule, config / UI / snapshot parity, the
REAL engine judge (blocked → journaled, never ordered; unread → traded, counted), the hourly BTC cache, the stamps, the alert scout. No network."""
import asyncio
import json
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts", "route_b_signals"), os.path.join(ROOT, "scripts"), ROOT]
from services import exhaustion as X  # noqa: E402
from tests import test_exhaustion_short as TX  # noqa: E402

DAY, H, M5 = 86_400_000, 3_600_000, 300_000
HC = 1_800_000_000_000 // DAY * DAY + 5 * H
UP = dict(r7=5.0, off90=-5.0, up=1.0, day_up=1.0)


def _th(**kw):
    return TX._th(**dict(dict(exhaustion_rally_block_enabled=True), **kw))


def _src(p):
    return open(os.path.join(ROOT, p), encoding="utf-8").read()


def _h1(n=2190, f=lambda i: 100.0 + i * 0.01):
    return [[HC - (n - i) * H, f(i), f(i) * 1.001, f(i) * 0.999, f(i)] for i in range(n)]


def _d1(n=700, f=lambda i: 100.0 + i):
    d0 = HC // DAY * DAY
    return [[d0 - (n - i) * DAY, 0, 0, 0, f(i)] for i in range(n)] + [[d0, 0, 0, 0, 1.0]]      # + the open day: never read


def test_btc_readings_match_pandas():
    f = lambda i: 100.0 + 10 * ((i * 7919) % 101) / 101 + i * 0.005  # noqa: E731
    h, d = _h1(f=f), _d1(f=lambda i: 100.0 + (i * 31) % 57 + i * 0.1)
    x = X.btc_rally_inputs(h[::-1], d, HC)
    c, dc = pd.Series([r[4] for r in h]), pd.Series([r[4] for r in d[:-1]])
    e = lambda s, n: s.ewm(span=n, adjust=False).mean().iloc[-1]  # noqa: E731
    assert x["r7"] == pytest.approx((c.iloc[-1] / c.iloc[-169] - 1) * 100)
    assert x["off90"] == pytest.approx((c.iloc[-1] / max(r[2] for r in h[-2160:]) - 1) * 100)
    assert x["up"] == float(c.iloc[-1] > e(c, 50)) and x["day_up"] == float(e(dc, 50) > e(dc, 200))
    up = X.btc_rally_inputs(_h1(), _d1(), HC)
    assert up["up"] == up["day_up"] == 1.0 and X.btc_rally_inputs(_h1(), _d1(f=lambda i: 900.0 - i), HC)["day_up"] == 0.0


def test_btc_readings_refuse_gaps_stale_and_short():
    h, d = _h1(), _d1()
    for a, b in ((h[:-1], d), (h[:500] + h[501:], d), (h[-2159:], d), (h, d[:-2]), (h, d[-600:]), (h, d[:50] + d[51:]), (None, d), (h, None), (["x"], d)):
        assert X.btc_rally_inputs(a, b, HC) is None
    assert X.btc_rally_inputs(h + [[HC, 1, 1, 1, 1.0]], d, HC) is not None                       # the running hour is ignored


def test_account_ratio_change_uses_the_study_row_age():
    T = HC
    rows = [dict(timestamp=str(T - k * M5), longShortRatio=str(2.0 - 0.01 * k)) for k in range(0, 12)]
    assert X.acct_chg30(rows[::-1], T) == pytest.approx(0.06)                                   # newest used = T − 10 min (k=2) vs k=8
    fresh = [dict(r, longShortRatio="9") if int(r["timestamp"]) > T - 2 * M5 else r for r in rows]
    assert X.acct_chg30(fresh, T) == pytest.approx(0.06)                                        # the two youngest rows never count
    assert X.acct_chg30(rows[:7], T) == pytest.approx(0.04)                                     # 20 min apart = the tolerance
    for bad in (rows[:6], rows[:2], [], None, ["x"], [dict(timestamp=T - H, longShortRatio="2")], [dict(r, longShortRatio="0") for r in rows]):
        assert X.acct_chg30(bad, T) is None


def test_rule_table():
    th = _th()
    code, unread, why = X.rally_block(UP, -0.05, "FRENZY", th)
    assert (code, unread) == (X.B_RALLY, False) and "+5.0 %" in why and "-0.050" in why          # every cut inclusive
    assert X.rally_block(UP, 0.3, None, th)[0] == X.B_RALLY
    assert X.rally_block(UP, -0.0501, "FRENZY", th) == (None, False, "")
    for k, v in (("r7", 4.99), ("off90", -5.01), ("up", 0.0), ("day_up", 0.0)):
        assert X.rally_block(dict(UP, **{k: v}), 0.3, "FRENZY", th) == (None, False, "")
        assert X.rally_block(dict(UP, **{k: v}), None, "FRENZY", th) == (None, False, "")        # no rally: the ratio is not needed
    assert X.rally_block(None, 0.3, "FRENZY", th)[:2] == (None, True) and X.rally_block(UP, None, "FRENZY", th)[:2] == (None, True)
    assert X.rally_block(UP, float("nan"), "FRENZY", th)[:2] == (None, True) and X.rally_block({}, 0.3, "FRENZY", th)[:2] == (None, True)
    assert X.rally_block(dict(r7=9.0), 0.3, "FRENZY", th)[:2] == (None, True)
    assert X.rally_block(UP, 0.3, "WIDE", th) == (None, False, "") and not X.rally_judged("WIDE", th)
    for off in (False, "yes", 1, None):
        assert X.rally_block(UP, 0.3, "FRENZY", _th(exhaustion_rally_block_enabled=off)) == (None, False, "")
    own = _th(exhaustion_rally_btc_7d_min_pct=2.0, exhaustion_rally_btc_off90_max_pct=10.0, exhaustion_rally_acct_chg_min=-0.2)
    assert X.rally_block(dict(UP, r7=2.0, off90=-10.0), -0.2, "FRENZY", own)[0] == X.B_RALLY


def test_config_ui_exports_and_snapshot():
    import config as C
    import today_stack as TS
    errs = " | ".join(X.exhaustion_config_errors(_th(exhaustion_rally_block_enabled="yes", exhaustion_rally_btc_7d_min_pct=-1,
                                                     exhaustion_rally_btc_off90_max_pct=99, exhaustion_rally_acct_chg_min=2)))
    f = type(C.trading_config.thresholds).model_fields
    js = json.loads(_src("trading_config.json"))["thresholds"]
    html = _src("templates/index.html")
    for k, dflt, live, i in (("exhaustion_rally_block_enabled", False, True, "config-exh-rally-enabled"),
                             ("exhaustion_rally_btc_7d_min_pct", 5.0, 5.0, "config-exh-rally-r7"),
                             ("exhaustion_rally_btc_off90_max_pct", 5.0, 5.0, "config-exh-rally-off90"),
                             ("exhaustion_rally_acct_chg_min", -0.05, -0.05, "config-exh-rally-acct")):
        assert k in errs and f[k].default == dflt and js[k] == live and TS.ENTRY_SNAPSHOT[k] == live, k
        assert html.count(f'id="{i}"') == 1, i
        if i != "config-exh-rally-enabled":
            assert f"['{i}', '{k}', {dflt}]" in html
            assert f'id="{i}"' in [ln for ln in html.split("\n") if f'id="{i}"' in ln and f'value="{dflt:g}"' in ln][0]
    assert X.exhaustion_config_errors(C.trading_config.thresholds) == []
    assert "exhaustion_rally_block_enabled: document.getElementById('config-exh-rally-enabled')?.checked ?? false" in html
    assert "config.thresholds.exhaustion_rally_block_enabled === true" in html
    assert "EXH_RALLY (DL 865, declared override): ${_bt.exhaustion_rally_block_enabled === true ? 'ON' : 'OFF'}" in html   # _buildConfigLines → both exports
    from services import sleeve_status as SS
    assert SS.EXH_REASON["EXH_RALLY"] and SS.EXH_REASON["EXH_RALLY_UNREAD"]


def _go(x=UP, chg=0.1, on=True, univ=None):
    import services.trading_engine as TE
    mp, reads = pytest.MonkeyPatch(), []
    try:
        async def ratio(pair, end_ms, limit=24):
            reads.append((pair, end_ms, limit))
            if chg is None:
                raise RuntimeError("down")
            return [dict(timestamp=end_ms - k * M5, longShortRatio=str(2.0 + (chg if k <= 2 else 0.0))) for k in range(12)]
        mp.setattr(TE.binance_service, "fetch_exh_top_acct_ratio", ratio, raising=False)

        def hook(e):
            async def sh(db):
                return 5000.0

            async def ry(T):
                reads.append("btc")
                return x
            e._exh_shadow_notional, e._exh_btc_rally = sh, ry
            if univ:
                e._exh_universe_of = lambda pair, sp: univ
        return TX._run(mp, k=1, th_kw=dict(exhaustion_rally_block_enabled=on), oi_rows=[], engine_hook=hook) + (reads,)
    finally:
        mp.undo()


def test_engine_blocks_journals_and_never_orders():
    e, opens, sig, _, _, reads = _go()
    assert opens == [] and e.blocks.count("EXH_RALLY") == 1 and reads[0] == "btc" and len(reads) == 2 and reads[1][2] == X.ACCT_LIMIT
    s = sig[0]
    assert s.status == "BLOCKED" and s.block == "EXH_RALLY" and "BTC rally" in s.reason and len(s.reason) <= 240
    assert s.decision_price and s.tp_pct and s.sl_pct and s.shadow_notional_usd == 5000.0 and s.model_slip_pct is not None


def test_engine_trades_when_turning_no_rally_unread_or_off():
    e, opens, _, _, _, reads = _go(chg=-0.1)
    assert len(opens) == 1 and e.blocks == [] and opens[0]["entry_exh_btc_rally"] == 1.0 and opens[0]["entry_exh_acct_chg30"] == -0.1
    e, opens, _, _, _, reads = _go(x=dict(UP, r7=1.0))
    assert len(opens) == 1 and e.blocks == [] and reads == ["btc"] and opens[0]["entry_exh_btc_rally"] == 0.0 and opens[0]["entry_exh_acct_chg30"] is None
    e, opens, _, _, _, reads = _go(on=False)
    assert len(opens) == 1 and e.blocks == [] and reads == [] and opens[0]["entry_exh_btc_rally"] is None
    for kw in (dict(x=None), dict(chg=None)):
        e, opens, _, _, _, _ = _go(**kw)
        assert len(opens) == 1 and e.blocks == ["EXH_RALLY_UNREAD"], kw


def test_judged_last_and_only_by_exh():
    src = _src("services/trading_engine.py")
    sq, ry = src.index("_exh_rules.squeeze_block(_sq_f"), src.index("_exh_rules.rally_block(_ry")
    assert sq < ry < src.index('logger.warning(f"[EXHAUSTION_SHORT] {pair}: {why} · TP {tp:.2f} % / SL {sl:.2f} %')
    assert src.count("_exh_rules.rally_block(") == 1


def test_btc_read_is_cached_per_hour_and_retried(monkeypatch):
    import services.trading_engine as TE
    e = TE.TradingEngine.__new__(TE.TradingEngine)
    calls, ok = [], [False]

    async def kl(sym, iv, n, end_ms=None, spot=False):
        calls.append((sym, iv, n))
        if not ok[0]:
            return None
        return [r for r in (_h1() if iv == "1h" else _d1()) if r[0] <= end_ms][-n:]
    monkeypatch.setattr(TE.binance_service, "fetch_exh_klines", kl)
    monkeypatch.setattr(TE, "_bs_ban_active", lambda: False)
    go = lambda t: asyncio.run(e._exh_btc_rally(t))  # noqa: E731
    assert go(HC + 900_000) is None and len(calls) == 3                                     # a failed read is not kept
    ok[0] = True
    x = go(HC + 900_000)
    assert x["up"] == 1.0 and len(calls) == 6 and go(HC + 2_700_000) is x and len(calls) == 6
    assert calls[-3:] == [("BTCUSDT", "1h", 1500), ("BTCUSDT", "1h", 690), ("BTCUSDT", "1d", 1000)]
    assert go(HC + H) is None and len(calls) == 9                                           # the next hour is read again
    monkeypatch.setattr(TE, "_bs_ban_active", lambda: True)
    assert go(HC + 2 * H) is None and len(calls) == 9


def test_ratio_reader_backs_off_alone(monkeypatch):
    import services.binance_service as BS
    b = BS.BinanceService.__new__(BS.BinanceService)
    b.exh_limited_until = b.exh_acct_limited_until = b.exh_pos_limited_until = 0.0
    seen = []

    class Ex:
        err = None

        async def fapiDataGetTopLongShortAccountRatio(self, p):
            seen.append(p)
            if self.err:
                raise self.err
            return [dict(timestamp=1, longShortRatio="2")]
    b.exh_exchange = Ex()
    monkeypatch.setattr(BS, "_ban_until", 0.0)
    monkeypatch.setattr(BS.BinanceService, "_detect_ban", lambda self, e: None)
    go = lambda: asyncio.run(b.fetch_exh_top_acct_ratio("A/USDT:USDT", 7))  # noqa: E731
    assert len(go()) == 1 and seen == [dict(symbol="AUSDT", period="5m", endTime=7, limit=24)]
    Ex.err = Exception('429 {"code":-1003,"msg":"Too many requests"}')
    assert go() is None and b.exh_acct_limited_until > BS.time.time() and b.exh_limited_until == b.exh_pos_limited_until == 0.0
    n = len(seen)
    assert go() is None and len(seen) == n


def test_stamps_columns_and_migration():
    import models
    from services.trading_engine import TradingEngine
    db, src = _src("database.py"), _src("services/trading_engine.py")
    for c in ("entry_exh_btc_rally", "entry_exh_acct_chg30"):
        assert c in models.Order.__table__.columns and f"'{c}'" in db and TradingEngine.stamp_class(c) == "sleeve" and f"{c}={c}" in src


def test_scout_alert(tmp_path):
    import observe_registry as R
    import scout_exh_rally_865 as S
    assert S.CUTS == {k: X.exhaustion_params(_th())[k] for k in S.CUTS} and "scout_exh_rally_865.py" in R.EXIT
    t0 = S.SQ8.SO._ms("2027-01-01T00:00:00")
    iso = lambda t: pd.Timestamp(t, unit="ms").strftime("%Y-%m-%dT%H:%M:%S")  # noqa: E731
    base = dict(exh_block="EXH_RALLY", exh_decision_price=1.0, exh_tp_pct=6.0, exh_sl_pct=3.0, exh_atr_pct=2.0, exh_model_slip_pct=0.0)
    j = pd.DataFrame([dict(base, pair=f"P{i}USDT", exh_signal_at=iso(t0 + i * DAY)) for i in range(5)]
                     + [dict(base, pair="XUSDT", exh_block="EXH_SQUEEZE", exh_signal_at=iso(t0))])
    fetch = lambda p, t, now: ([[t + i * 60_000, *b] for i, b in enumerate([(1.0, 1.001, 0.999, 1.0)] * 3 + [(1.0, 1.0, 0.93, 0.94)])], [(t + 9 * H, 0.0, 1.0)])  # noqa: E731
    kw = dict(floor_ms=t0, fetch_fn=fetch, state_path=str(tmp_path / "s.json"), cache_path=str(tmp_path / "c.json"), now_ms=t0 + 9 * DAY)
    txt = S.report(j, **kw)
    assert "EXH_RALLY alert (DECISION_LOG 865" in txt and "priced 5 · 5 won" in txt and "FROZEN" in txt and "REVERT ALERT" in txt and "⚠" not in txt
    assert "FIRST5@865" in json.loads((tmp_path / "s.json").read_text())
    assert "DECISION_LOG 865 commit is not in git" in S.report(j, floor_ms=None)
    assert "import scout_exh_rally_865 as _ry8" in _src("scripts/opportunity_scout.py")
    gi = _src(".gitignore")
    assert "reports/SCOUT_EXH_RALLY_865.json" in gi and "reports/.exh_rally_865_cache.json" in gi


def test_the_fill_keeps_both_stamps(monkeypatch):
    import time
    r, *_ = TX._e2e(monkeypatch, n_open=0, exhaustion_short=True, exhaustion_bar_close_ms=int(time.time() * 1000), entry_exh_tp_pct=5.0, entry_exh_sl_pct=2.0,
                    entry_exh_btc_rally=1.0, entry_exh_acct_chg30=-0.08)
    assert (r.entry_exh_btc_rally, r.entry_exh_acct_chg30) == (1.0, -0.08)
