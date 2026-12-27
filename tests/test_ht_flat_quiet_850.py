"""🌫 (DECISION_LOG 850) WILLY_HT_FLAT_QUIET — FRENZY_WILLY_HT refused when BTC's 1h ADX(14) ≤ 20 AND the coin's range over its last 24 closed 1h
candles ≤ 40 % (last closed hour). Pure rule · the read · the engine · config / UI / stamps · the scout's first-5 alert."""
import asyncio
import json
import os
import pathlib
import sys
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from services import distribution as D
from services import watch_filters as WF
from tests.test_willy_global_hold_switch import _off, _hold_db, BAR_OPEN

ROOT = pathlib.Path(__file__).resolve().parents[1]
HR = 3_600_000
LINE = "WILLY_HT_FLAT_QUIET"
ON = NS(frenzy_willy_ht_flat_quiet_enabled=True)


def coin(T, rng=20.0, n=25):
    hc = T // HR * HR
    return [[hc - (n - i) * HR, "1", str(1 + rng / 100) if i == n - 5 else "1", "1", "1", "9"] for i in range(n)]


def test_state_table():
    S = WF.ht_flat_quiet_state
    for a, r, want in ((20.0, 40.0, "zone"), (14, 23.7, "zone"), (20.01, 10, "rest"), (10, 40.01, "rest"),
                       (None, 41, "rest"), (30, None, "rest"), (None, 10, "unread"), (10, None, "unread"), (None, None, "unread"),
                       (float("nan"), 10, "unread"), ("x", 10, "unread")):
        assert S(a, r, ON) == want, (a, r)
    own = NS(frenzy_willy_ht_flat_quiet_btc_adx_max=25.0, frenzy_willy_ht_flat_quiet_range24h_max_pct=30.0)
    assert S(24, 29, own) == "zone" and S(24, 31, own) == "rest"
    assert WF.ht_flat_quiet_on(ON) is True
    for v in (False, None, "true", 1):
        assert WF.ht_flat_quiet_on(NS(frenzy_willy_ht_flat_quiet_enabled=v)) is False, v
    assert WF.ht_flat_quiet_on(NS()) is False


def test_range_uses_the_last_24_closed_hours_only():
    T = 490_000 * HR + 7 * 60_000
    rows = coin(T, 20)
    assert D.range24h(rows, T) == pytest.approx(20.0)
    assert D.range24h(rows + [[T // HR * HR, 1, 9, 0.1, 1, 1]], T) == pytest.approx(20.0)      # the running hour never counts
    old = [list(x) for x in rows]; old[0][2] = "50"
    assert D.range24h(old, T) == pytest.approx(20.0)                                            # the 25th hour back never counts
    assert D.range24h(rows[2:], T) is None and D.range24h(rows[:-1], T) is None and D.range24h(None, T) is None   # young coin · late · nothing
    assert D.range24h(rows[:10] + rows[11:], T) is None                                         # a gap


# ── the read ──
def _eng(monkeypatch, fn):
    import services.trading_engine as TE
    monkeypatch.setattr(TE.binance_service, "get_klines_1h_burst", fn, raising=False)
    monkeypatch.setattr(TE._dist_rules, "btc_adx1h", lambda rows, T: None if rows is None else 14.0)
    return TE, object.__new__(TE.TradingEngine)


def test_read_shares_the_hour_with_dist(monkeypatch):
    T = 490_000 * HR + 300_000; calls = []

    async def rd(sym, n, end):
        calls.append((sym, n, end)); return coin(T, 30)
    TE, e = _eng(monkeypatch, rd)
    a, r, ms, src = asyncio.run(e._ht_flat_quiet_read("FOOUSDT", T))
    assert (a, src) == (14.0, "OK") and r == pytest.approx(30.0) and isinstance(ms, int)
    assert sorted(calls) == [("BTCUSDT", D.MKT_BARS, T // HR * HR - 1), ("FOOUSDT", 25, T // HR * HR - 1)]
    assert e.__dict__["_dist_mkt1h"] == [T // HR * HR, 14.0, None]                              # DIST only needs ETH now
    asyncio.run(e._ht_flat_quiet_read("BARUSDT", T + 600_000))
    assert [c[0] for c in calls].count("BTCUSDT") == 1                                          # once per hour
    e.__dict__["_dist_mkt1h"] = [T // HR * HR, None, -0.7]                                      # DIST read ETH only → its value survives
    asyncio.run(e._ht_flat_quiet_read("BARUSDT", T))
    assert e.__dict__["_dist_mkt1h"] == [T // HR * HR, 14.0, -0.7]
    e.__dict__["_dist_mkt1h"] = [T // HR * HR + HR, 33.0, 1.0]                                  # never over a newer hour
    assert asyncio.run(e._ht_flat_quiet_read("BARUSDT", T))[0] == 14.0 and e.__dict__["_dist_mkt1h"][1] == 33.0


def test_read_failures(monkeypatch):
    T = 490_000 * HR

    async def boom(sym, n, end):
        if sym == "BTCUSDT":
            raise RuntimeError("x")
        return coin(T, 50)
    TE, e = _eng(monkeypatch, boom)
    a, r, _, src = asyncio.run(e._ht_flat_quiet_read("FOOUSDT", T))
    assert a is None and r == pytest.approx(50) and src == "OK" and "_dist_mkt1h" not in e.__dict__   # one failure never loses the other value

    async def slow(sym, n, end):
        await asyncio.sleep(5)
    monkeypatch.setattr(TE, "HT_FLAT_QUIET_TIMEOUT_S", 0.03)
    monkeypatch.setattr(TE.binance_service, "get_klines_1h_burst", slow)
    a, r, ms, _ = asyncio.run(e._ht_flat_quiet_read("FOOUSDT", T))
    assert a is None and r is None and ms < 1500
    monkeypatch.setattr(TE.binance_service, "get_klines_1h_burst", None)
    assert asyncio.run(e._ht_flat_quiet_read("FOOUSDT", T)) == (None, None, None, "NA")


def test_service_read(monkeypatch):
    from services import binance_service as B
    monkeypatch.undo()
    s = B.BinanceService.__new__(B.BinanceService); got = []

    class Ex:
        last_response_headers = {}

        async def fapiPublicGetKlines(self, p):
            got.append(p); return [[1, "1", "1", "1", "1", "1"]]
    s.burst_exchange, s.burst_limited_until = Ex(), 0.0
    monkeypatch.setattr(B, "_ban_until", 0.0)
    assert asyncio.run(s.get_klines_1h_burst("FOO/USDT:USDT", 400, 123)) == [[1, "1", "1", "1", "1", "1"]]
    assert got == [{'symbol': 'FOOUSDT', 'interval': '1h', 'limit': 400, 'endTime': 123}]
    s.burst_limited_until = 9e12
    assert asyncio.run(s.get_klines_1h_burst("FOOUSDT", 25, 1)) is None and len(got) == 1


# ── the engine ──
def _run(monkeypatch, adx=14.0, rng=20.0, on=True, src="OK", prem=0.0):
    import services.trading_engine as TE
    _off(monkeypatch, TE)
    monkeypatch.setattr(TE, "FRENZY_ENTRY_MAX_LATE_S", 10**12)
    monkeypatch.setattr(TE, "_current_btc_trend_gap_pct", 0.5)
    monkeypatch.setattr(TE, "_current_btc_1d_ret_pct", 1.0)
    th = TE.config.trading_config.thresholds
    for k, v in dict(frenzy_willy_ht_min_dip_pct=0, frenzy_willy_ht_burst_rejection_enabled=False, frenzy_willy_ht_premium_gap_enabled=True,
                     watch_block_willy_ht_failed_spike=False, frenzy_willy_ht_flat_quiet_enabled=on, frenzy_willy_ht_flat_quiet_btc_adx_max=20.0,
                     frenzy_willy_ht_flat_quiet_range24h_max_pct=40.0).items():
        monkeypatch.setattr(th, k, v, raising=False)
    reads = []

    async def pr(pair, ms):
        return prem

    async def go():
        eng, SL = await _hold_db(monkeypatch, open_willy=False)()
        e = object.__new__(TE.TradingEngine); e.is_paper_mode = True
        blocks, opened, rec, ev = [], [], [], []
        monkeypatch.setattr(TE.binance_service, "get_premium_5m_closed", pr, raising=False)
        monkeypatch.setattr(TE.binance_service, "burst_limited", lambda: False, raising=False)
        e._record_filter_block = lambda name, d, had_room=True: blocks.append(name)
        e._flip_entry_fields = lambda *a, **k: {}
        e._blocked_record = lambda *a, **k: rec.append((a, k))
        e._willy_event = lambda gate, pair, reason=None, price=None, tally=True: ev.append((gate, reason, tally))

        async def fq(pair, ms):
            reads.append(pair); return adx, rng, 9, src
        e._ht_flat_quiet_read = fq

        async def gvv(sig, wait=True): return 0.5
        e._frenzy_gvol_value = gvv; e._frenzy_gvol_catchup_value = gvv

        async def fake_open(**k): opened.append(k); return object()
        e.open_position = fake_open
        flag = dict(pair="FOOUSDT", spike_ts=BAR_OPEN - 600_000, hours=5.0, vwap=0.9, vs_vwap_pct=1.0, vol_mult=400.0, run_pct=8.0, atr_pct=1.0,
                    volume_24h=5e7, price=1.0, live_price=1.0, adx_delta=1.0, di_spread=2.0, above_streak=14, above_share=90.0, bar_ret_pct=-0.1, peak=1.05)
        async with SL() as db:
            r = await e._frenzy_open(db, flag, {"adx": 30.0, "rsi": 55.0}, BAR_OPEN, willy="A", willy_ht=True)
        await eng.dispose()
        return r, blocks, opened, rec, ev, flag, reads
    return asyncio.run(go())


def test_engine_refuses_in_the_zone(monkeypatch):
    r, blocks, opened, rec, ev, flag, reads = _run(monkeypatch)
    assert r is None and opened == [] and len(reads) == 1 and len(rec) == 1
    assert [b for b in blocks if "_BLOCK_" in b] == ["FRENZY_WILLY_HT_BLOCK_" + LINE]
    sl, d, pair, px, lines, ef = rec[0][0]
    assert (sl, d, pair, lines) == ("FRENZY_WILLY_HT", "LONG", "FOOUSDT", [LINE])
    assert ef["entry_ht_btc_adx1h"] == 14.0 and ef["entry_ht_rng24h_pct"] == 20.0 and ef["entry_ht_premium_pct"] == 0.0
    assert len(ev) == 1 and ev[0][0] == LINE and "ADX 14.0 ≤ 20" in ev[0][1] and "20.0 % ≤ 40 %" in ev[0][1] and ev[0][2] is False
    assert "armed filter " + LINE in flag["willy_ht_last"]


def test_engine_trades_otherwise(monkeypatch):
    for a, r_, src, unread in ((21.0, 20.0, "OK", False), (14.0, 41.0, "OK", False), (None, 60.0, "OK", False),
                               (None, 20.0, "OK", True), (None, None, "ERROR", True), (None, None, "NA", False)):
        r, blocks, opened, rec, ev, *_ = _run(monkeypatch, a, r_, src=src)
        assert r is True and len(opened) == 1 and rec == [] and ev == [], (a, r_)
        assert ((LINE + "_UNREAD") in blocks) is unread and not [b for b in blocks if "_BLOCK_" in b], (a, r_, src)
        assert opened[0]["entry_ht_btc_adx1h"] == a and opened[0]["entry_ht_rng24h_pct"] == r_


def test_engine_off_or_refused_earlier_never_reads(monkeypatch):
    r, blocks, opened, *_, reads = _run(monkeypatch, on=False)
    assert r is True and reads == [] and opened[0]["entry_ht_btc_adx1h"] is None
    r, blocks, opened, rec, *_, reads = _run(monkeypatch, prem=-0.7)                             # the premium gap is judged first
    assert opened == [] and reads == [] and rec[0][0][4] == ["WILLY_HT_PREMIUM_GAP"]


def test_open_position_stamps_ht_only(monkeypatch):
    from tests.test_frenzy_willy_ht import _open
    kw = dict(frenzy_willy=True, entry_ht_btc_adx1h=22.5, entry_ht_rng24h_pct=61.0)
    r, _, _ = _open(monkeypatch, "FOOUSDT", frenzy_willy_ht=True, **kw)
    assert r.entry_strategy == "FRENZY_WILLY_HT" and r.entry_ht_btc_adx1h == 22.5 and r.entry_ht_rng24h_pct == 61.0
    r, _, _ = _open(monkeypatch, "BARUSDT", frenzy_willy_ht=False, **kw)
    assert r.entry_strategy == "FRENZY_WILLY" and r.entry_ht_btc_adx1h is None and r.entry_ht_rng24h_pct is None


# ── config · UI · stamps · ENCORE ──
def test_wiring():
    import config as C
    import models
    from services import encore, frenzy
    from services.trading_engine import TradingEngine
    ks = ("frenzy_willy_ht_flat_quiet_enabled", "frenzy_willy_ht_flat_quiet_btc_adx_max", "frenzy_willy_ht_flat_quiet_range24h_max_pct")
    mf = type(C.trading_config.thresholds).model_fields
    js = json.loads((ROOT / "trading_config.json").read_text())["thresholds"]
    assert [mf[k].default for k in ks] == [False, 20.0, 40.0] and [js[k] for k in ks] == [True, 20.0, 40.0]
    html = (ROOT / "templates" / "index.html").read_text()
    for i in ("config-fz-willy-ht-flat-quiet", "config-fz-willy-ht-flat-adx", "config-fz-willy-ht-quiet-range"):
        assert html.count(f'id="{i}"') == 1, i
    assert "frenzy_willy_ht_flat_quiet_enabled === true; }" in html and "getElementById('config-fz-willy-ht-flat-quiet')?.checked ?? false," in html
    assert "HT flat BTC + quiet coin block ${" in html                                          # the config line both text exports share
    db = (ROOT / "database.py").read_text()
    for c in ("entry_ht_btc_adx1h", "entry_ht_rng24h_pct"):
        assert hasattr(models.Order, c) and f"('{c}', 'FLOAT')" in db and c in TradingEngine.STAMP_SLEEVE_ONLY
    th = C.trading_config.thresholds
    bad = lambda **k: [x for x in frenzy.frenzy_willy_ht_config_errors(th.model_copy(update=k)) if "flat_quiet" in x]
    assert bad() == [] and all(bad(**k) for k in ({ks[0]: 1}, {ks[1]: 0}, {ks[1]: 101}, {ks[2]: -1}, {ks[2]: None}))
    assert encore.refused_lines_ok(LINE)                                                       # still a possible ENCORE seed, as every HT filter


# ── the scout ──
def test_first_five_alert():
    os.path.join(ROOT, "scripts") in sys.path or sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import scout_blocked_filters as S
    assert LINE in S.LINES["FRENZY_WILLY_HT"] and S.LINE_FLOOR_DL[LINE] == 850 and S.PREM_GATE[LINE] == (5, None) and LINE not in S.SOLE_GATED
    K = pd.DataFrame(columns=["te", "status", "pct", "sleeve"])

    def g(p, pend=None):
        r = [dict(te=i, lines=LINE, status="PRICED", pct=x, day=i, sleeve="FRENZY_WILLY_HT", sole=True) for i, x in enumerate(p)]
        if pend is not None:
            r.append(dict(te=pend, lines=LINE, status="PENDING", pct=None, day=0, sleeve="FRENZY_WILLY_HT", sole=True))
        return S.gate_read(pd.DataFrame(r), K, LINE)
    st, det, _ = g([6.0] * 4)
    assert st == "COLLECTING" and "4/5" in det and "EARLY" not in det                           # no early step
    assert g([6, 6, -4, -4, -3.9])[0].startswith("REVERT") and g([6, 6, -4, -4, -4])[0] == "KEEP"
    assert g([-4] * 5 + [6] * 9)[0] == "KEEP" and g([6] * 5, pend=-1)[0] == "COLLECTING"
