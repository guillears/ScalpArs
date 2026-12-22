"""🫧 (DECISION_LOG 804) WILLY_HT_PREMIUM_GAP — FRENZY_WILLY_HT refused when the Binance futures PREMIUM INDEX of the last 5m bar CLOSED before
the decision minute sits in (−1.0, −0.5] % (operator-declared override, PAPER). The pure band (services/watch_filters), the premium picker +
the burst-client read (services/binance_service), the engine at RUNTIME (the real _frenzy_open / _frenzy_willy_ht_try on the SQLite harness of
tests/test_willy_global_hold_switch, the premium read stubbed), D11 / D13 wiring, and the pricer's EARLY / FINAL revert gate.
Hermetic: no network."""
import asyncio
import json
import math
import pathlib
import sys
import time
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from services import watch_filters as WF
from tests.test_willy_global_hold_switch import _off, _hold_db, BAR_OPEN

ROOT = pathlib.Path(__file__).resolve().parents[1]
M, M5 = 60_000, 300_000


# ── ① the pure band + the switch ──────────────────────────────────────────────────────────────────────────────────────────────────────
def test_band_edges_frozen():
    S = WF.ht_premium_gap_state
    assert WF.HT_PREMIUM_GAP_LO == -1.0 and WF.HT_PREMIUM_GAP_HI == -0.5
    assert S(-1.0) == "rest"                                               # strict on the low edge
    assert S(-0.9999) == "zone"
    assert S(-0.75) == "zone"
    assert S(-0.5) == "zone"                                               # inclusive on the high edge
    assert S(-0.4999) == "rest"
    assert S(-1.5) == "rest" and S(0.2) == "rest" and S(0) == "rest"
    assert S(None) == "unread" and S(float("nan")) == "unread" and S(float("inf")) == "unread" and S("x") == "unread"
    assert S("-0.7") == "zone"                                             # a numeric string is read like the stamp


def test_switch_only_a_real_true_arms():
    on = WF.ht_premium_gap_on
    assert on(NS(frenzy_willy_ht_premium_gap_enabled=True)) is True
    for v in (False, None, 1, "true", "yes"):
        assert on(NS(frenzy_willy_ht_premium_gap_enabled=v)) is False, v
    assert on(NS()) is False


# ── ② the premium picker + the burst-client read ──────────────────────────────────────────────────────────────────────────────────────
def _prem_rows(m0, closes):
    """premiumIndexKlines rows: closed 5m bars ending at the bar whose close ≤ m0, then the forming bar (open ≤ m0 < open + 5 min)."""
    b0 = (m0 // M5) * M5                                                   # the forming 5m bar's open
    out = []
    for i, c in enumerate(closes):
        ot = b0 - (len(closes) - i) * M5
        out.append([ot, "0", "0", "0", f"{c}", "0", ot + M5 - 1, "0", 12, "0", "0", "0"])
    out.append([b0, "0", "0", "0", "-0.0900", "0", b0 + M5 - 1, "0", 12, "0", "0", "0"])   # forming: never read
    return out


def test_picker_newest_closed_bar_ignores_forming():
    import services.binance_service as BS
    P = BS.BinanceService.premium_5m_closed_from_rows
    m0 = (1_700_000_000_000 // M5) * M5 + 2 * M                            # 2 minutes into a 5m bar
    rows = _prem_rows(m0, [-0.004, -0.0072])
    assert P(rows, m0 + 7_000) == pytest.approx(-0.72)                     # the newest CLOSED bar × 100; the forming −9 % never read
    assert P(list(reversed(rows)), m0 + 7_000) == pytest.approx(-0.72)     # order-independent (newest by open time)
    b0 = (m0 // M5) * M5
    # a decision exactly on the 5m boundary: the bar that just closed (open b0 − 5 min, close b0) counts; the bar opening at b0 does not
    assert P(rows, b0) == pytest.approx(-0.72)
    # a decision 30 s into the minute right after b0 + 5 min — the bar at b0 has closed by the minute floor → now it counts
    assert P(rows, b0 + M5 + 30_000) == pytest.approx(-9.0)
    assert P([], m0) is None and P(None, m0) is None and P([["x"]], m0) is None
    assert P([[b0, 0, 0, 0, "nan"]], b0 + M5) is None                       # non-finite close → None
    assert P(rows[-1:], m0) is None                                        # only the forming bar → None


class _FakeEx:
    def __init__(self, rows=None, err=None, weight="7"):
        self.rows, self.err, self.calls = rows or [], err, []
        self.last_response_headers = {"X-MBX-USED-WEIGHT-1M": weight}

    async def fapiPublicGetPremiumIndexKlines(self, params):
        self.calls.append(params)
        if self.err:
            raise self.err
        return self.rows


def _svc(ex):
    import services.binance_service as BS
    svc = object.__new__(BS.BinanceService)
    svc.burst_exchange, svc.burst_limited_until, svc.burst_used_weight = ex, 0.0, 0
    return BS, svc


def test_burst_client_premium_read(monkeypatch):
    m0 = (1_700_000_000_000 // M5) * M5 + 2 * M
    BS, svc = _svc(_FakeEx(rows=_prem_rows(m0, [-0.004, -0.0061])))
    monkeypatch.setattr(BS, "_ban_until", 0)
    out = asyncio.run(BS.BinanceService.get_premium_5m_closed(svc, "ABC/USDT:USDT", m0 + 1_000))
    assert out == pytest.approx(-0.61)
    assert svc.burst_exchange.calls == [{"symbol": "ABCUSDT", "interval": "5m", "limit": 3}]   # weight 1
    assert svc.burst_used_weight == 7
    import ccxt.async_support as ccxt
    assert callable(getattr(ccxt.binanceusdm(), "fapiPublicGetPremiumIndexKlines", None))   # the implicit method exists in this ccxt


def test_burst_client_premium_failure_never_raises(monkeypatch):
    from ccxt.base.errors import RateLimitExceeded
    BS, svc = _svc(_FakeEx(err=RateLimitExceeded("429 Too many requests")))
    monkeypatch.setattr(BS, "_ban_until", 0)
    assert asyncio.run(BS.BinanceService.get_premium_5m_closed(svc, "ABCUSDT", int(time.time() * 1000))) is None
    assert svc.burst_limited_until >= time.time() + BS.BinanceService.BURST_LIMIT_BACKOFF_S - 5
    n = len(svc.burst_exchange.calls)
    assert asyncio.run(BS.BinanceService.get_premium_5m_closed(svc, "ABCUSDT", int(time.time() * 1000))) is None
    assert len(svc.burst_exchange.calls) == n                              # backed off: no read
    BS, svc = _svc(_FakeEx(err=ValueError("boom")))
    assert asyncio.run(BS.BinanceService.get_premium_5m_closed(svc, "ABCUSDT", int(time.time() * 1000))) is None


def test_engine_read_sources(monkeypatch):
    import services.trading_engine as TE
    e = object.__new__(TE.TradingEngine)
    monkeypatch.setattr(TE, "binance_service", NS())                       # an engine replay's fake exchange
    assert asyncio.run(e._ht_premium_read("FOOUSDT", 0)) == (None, None, "NA")

    async def val(p, ms): return -0.712345
    monkeypatch.setattr(TE, "binance_service", NS(get_premium_5m_closed=val, burst_limited=lambda: False))
    v, ms, src = asyncio.run(e._ht_premium_read("FOOUSDT", 0))
    assert (v, src) == (-0.712345, "OK") and isinstance(ms, int)   # (804 deep review) the RAW value is returned and judged

    async def none(p, ms): return None
    monkeypatch.setattr(TE, "binance_service", NS(get_premium_5m_closed=none, burst_limited=lambda: False))
    assert asyncio.run(e._ht_premium_read("FOOUSDT", 0))[::2] == (None, "FETCH_FAILED")
    monkeypatch.setattr(TE, "binance_service", NS(get_premium_5m_closed=val, burst_limited=lambda: True))
    assert asyncio.run(e._ht_premium_read("FOOUSDT", 0))[::2] == (None, "LIMITED")

    async def slow(p, ms):
        await asyncio.sleep(5); return -0.7
    monkeypatch.setattr(TE, "HT_PREMIUM_FETCH_TIMEOUT_S", 0.05)
    monkeypatch.setattr(TE, "binance_service", NS(get_premium_5m_closed=slow, burst_limited=lambda: False))
    assert asyncio.run(e._ht_premium_read("FOOUSDT", 0))[::2] == (None, "TIMEOUT")

    async def bad(p, ms): raise RuntimeError("x")
    monkeypatch.setattr(TE, "binance_service", NS(get_premium_5m_closed=bad, burst_limited=lambda: False))
    assert asyncio.run(e._ht_premium_read("FOOUSDT", 0))[::2] == (None, "ERROR")


# ── ③ the engine at runtime ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _run(monkeypatch, prem=-0.7, on=True, via_try=False, min_dip=0, peak=1.05, has_read=True):
    import services.trading_engine as TE
    _off(monkeypatch, TE)
    monkeypatch.setattr(TE, "FRENZY_ENTRY_MAX_LATE_S", 10**12)
    monkeypatch.setattr(TE, "_current_btc_trend_gap_pct", 0.5)
    monkeypatch.setattr(TE, "_current_btc_1d_ret_pct", 1.0)
    th = TE.config.trading_config.thresholds
    monkeypatch.setattr(th, "frenzy_willy_ht_min_dip_pct", min_dip, raising=False)
    monkeypatch.setattr(th, "frenzy_willy_ht_burst_rejection_enabled", False, raising=False)   # isolate this line
    monkeypatch.setattr(th, "frenzy_willy_ht_premium_gap_enabled", on, raising=False)
    monkeypatch.setattr(th, "watch_block_willy_ht_failed_spike", False)
    reads = []

    async def fake_prem(pair, ms):
        reads.append((pair, ms)); return prem
    if has_read:
        monkeypatch.setattr(TE.binance_service, "get_premium_5m_closed", fake_prem, raising=False)
    else:
        monkeypatch.delattr(TE.binance_service, "get_premium_5m_closed", raising=False)
        monkeypatch.delattr(type(TE.binance_service), "get_premium_5m_closed", raising=False)
    monkeypatch.setattr(TE.binance_service, "burst_limited", lambda: False, raising=False)

    async def go():
        eng, SL = await _hold_db(monkeypatch, open_willy=False)()
        e = object.__new__(TE.TradingEngine); e.is_paper_mode = True
        blocks, opened, spawned, rec, ev = [], [], [], [], []
        e._record_filter_block = lambda name, d, had_room=True: blocks.append(name)
        e._flip_entry_fields = lambda *a, **k: {"entry_ema_gap_8_13": 0.5}
        e._sanitize_open_kwargs = lambda ef, s_, d: ef
        e._wh_spawn = lambda coro: (spawned.append(coro), coro.close())
        _br = e._blocked_record
        e._blocked_record = lambda *a, **k: (rec.append((a, k)), _br(*a, **k))[1]
        e._willy_event = lambda gate, pair, reason=None, price=None, tally=True: ev.append((gate, pair, reason, price, tally))

        async def gvv(sig, wait=True): return 0.5
        e._frenzy_gvol_value = gvv; e._frenzy_gvol_catchup_value = gvv

        async def fake_open(**k): opened.append(k); return object()
        e.open_position = fake_open
        flag = dict(pair="FOOUSDT", spike_ts=BAR_OPEN - 600_000, hours=5.0, vwap=0.9, vs_vwap_pct=1.0, vol_mult=400.0, run_pct=8.0, atr_pct=1.0,
                    volume_24h=5e7, price=1.0, live_price=1.0, adx_delta=1.0, di_spread=2.0, above_streak=14, above_share=90.0,
                    bar_ret_pct=-0.1, peak=peak)
        async with SL() as db:
            if via_try:
                pd_ = dict(trig="A", armed=BAR_OPEN - 600_000)
                r = await e._frenzy_willy_ht_try(db, "FOOUSDT", dict(bar_ret_pct=-0.1), flag, {"adx": 30.0, "rsi": 55.0}, BAR_OPEN, pd_, 0.5, "x")
            else:
                r = await e._frenzy_open(db, flag, {"adx": 30.0, "rsi": 55.0}, BAR_OPEN, willy="A", willy_ht=True)
        await eng.dispose()
        return r, blocks, opened, spawned, rec, ev, flag, reads
    return asyncio.run(go())


def test_engine_refuses_in_the_band(monkeypatch):
    r, blocks, opened, spawned, rec, ev, flag, reads = _run(monkeypatch, prem=-0.7)
    assert r is None and opened == [] and len(reads) == 1
    assert [b for b in blocks if "_BLOCK_" in b] == ["FRENZY_WILLY_HT_BLOCK_WILLY_HT_PREMIUM_GAP"]
    assert "WILLY_HT_PREMIUM_GAP_UNREAD" not in blocks
    assert len(rec) == 1
    (sl, d, pair, px, lines, ef), kw = rec[0]
    assert (sl, d, pair, lines) == ("FRENZY_WILLY_HT", "LONG", "FOOUSDT", ["WILLY_HT_PREMIUM_GAP"])
    assert ef["entry_ht_premium_pct"] == -0.7 and isinstance(ef["entry_ht_premium_read_ms"], int)
    assert len(ev) == 1 and ev[0][0] == "WILLY_HT_PREMIUM_GAP" and ev[0][4] is False and "premium -0.700 %" in ev[0][2]
    assert "armed filter WILLY_HT_PREMIUM_GAP" in flag["willy_ht_last"]


def test_engine_trades_outside_the_band_and_stamps(monkeypatch):
    for prem in (-1.0, -0.4999, 0.1, -1.7):
        r, blocks, opened, _, rec, ev, _, reads = _run(monkeypatch, prem=prem)
        assert r is True and len(opened) == 1 and rec == [] and ev == [] and len(reads) == 1, prem
        assert not [b for b in blocks if "PREMIUM" in b], prem
        k = opened[0]
        assert k["entry_ht_premium_pct"] == pytest.approx(prem) and isinstance(k["entry_ht_premium_read_ms"], int)


def test_engine_fail_open_unread(monkeypatch):
    for prem in (None, float("nan")):
        r, blocks, opened, _, rec, *_ = _run(monkeypatch, prem=prem)
        assert r is True and len(opened) == 1 and rec == [] and "WILLY_HT_PREMIUM_GAP_UNREAD" in blocks, prem
        assert opened[0]["entry_ht_premium_pct"] is None


def test_engine_switch_off_never_reads(monkeypatch):
    r, blocks, opened, _, rec, ev, _, reads = _run(monkeypatch, prem=-0.7, on=False)
    assert r is True and len(opened) == 1 and rec == [] and reads == [] and not [b for b in blocks if "PREMIUM" in b]
    assert opened[0]["entry_ht_premium_pct"] is None and opened[0]["entry_ht_premium_read_ms"] is None


def test_engine_without_the_read_is_not_applied(monkeypatch):
    """an engine replay's fake exchange (no get_premium_5m_closed) → source NA: no read, no UNREAD count, the entry proceeds."""
    r, blocks, opened, _, rec, *_ = _run(monkeypatch, prem=-0.7, has_read=False)
    assert r is True and len(opened) == 1 and rec == [] and not [b for b in blocks if "PREMIUM" in b]


def test_ht_pending_entry_ends_on_the_block(monkeypatch):
    r, blocks, opened, *_ = _run(monkeypatch, prem=-0.7, via_try=True)
    assert r == "ended" and opened == [] and "FRENZY_WILLY_HT_BLOCK_WILLY_HT_PREMIUM_GAP" in blocks
    r, _, opened, *_ = _run(monkeypatch, prem=-0.2, via_try=True)
    assert r == "opened" and len(opened) == 1


def test_earlier_refusal_skips_the_premium_read(monkeypatch):
    """NEAR_HIGH (or any earlier line / MARKET_CRASH) already refuses → no premium read, one counter, stamps None on the row."""
    r, blocks, opened, _, rec, ev, _, reads = _run(monkeypatch, prem=-0.7, min_dip=1.4, peak=1.01)
    assert r is None and opened == [] and reads == []
    assert [b for b in blocks if "_BLOCK_" in b] == ["FRENZY_WILLY_HT_BLOCK_WILLY_HT_NEAR_HIGH"]
    (sl, d, pair, px, lines, ef), kw = rec[0]
    assert lines == ["WILLY_HT_NEAR_HIGH"] and ef.get("entry_ht_premium_pct") is None


def test_open_position_writes_the_stamps(monkeypatch):
    from tests.test_frenzy_willy_ht import _open
    r, _, _ = _open(monkeypatch, "FOOUSDT", frenzy_willy=True, frenzy_willy_ht=True, entry_ht_premium_pct=-0.3, entry_ht_premium_read_ms=41)
    assert r is not None and r.entry_strategy == "FRENZY_WILLY_HT"
    assert r.entry_ht_premium_pct == pytest.approx(-0.3) and r.entry_ht_premium_read_ms == 41
    r, _, _ = _open(monkeypatch, "BARUSDT", frenzy_willy=True, frenzy_willy_ht=False, entry_ht_premium_pct=-0.3, entry_ht_premium_read_ms=41)
    assert r is not None and r.entry_strategy == "FRENZY_WILLY" and r.entry_ht_premium_pct is None and r.entry_ht_premium_read_ms is None   # HT only


# ── ④ D11 / D13 wiring ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_config_json_ui_validator_and_stamp_contract():
    import config
    import models
    from services.trading_engine import TradingEngine
    from services.frenzy import frenzy_willy_ht_config_errors as E
    mf = type(config.trading_config.thresholds).model_fields
    assert mf["frenzy_willy_ht_premium_gap_enabled"].default is False           # code default OFF
    assert "DECISION_LOG 804" in (ROOT / "config.py").read_text()
    assert json.loads((ROOT / "trading_config.json").read_text())["thresholds"]["frenzy_willy_ht_premium_gap_enabled"] is True
    html = (ROOT / "templates/index.html").read_text()
    assert html.count('id="config-fz-willy-ht-premium-gap"') == 1
    assert ("getElementById('config-fz-willy-ht-premium-gap'); if (_e) _e.checked = config.thresholds.frenzy_willy_ht_premium_gap_enabled === true;"
            in html)                                                              # load
    assert "frenzy_willy_ht_premium_gap_enabled: document.getElementById('config-fz-willy-ht-premium-gap')?.checked ?? false," in html   # save
    assert "HT: skip when futures trade 0.5–1.0 % below spot at entry (DL 804)" in html   # tooltip
    assert "HT premium-gap block ${" in html                                       # the config block (shared by both exports)
    for c in ("entry_ht_premium_pct", "entry_ht_premium_read_ms"):
        assert c in models.Order.__table__.columns and TradingEngine.stamp_class(c) == "sleeve"
        assert f"'{c}'" in (ROOT / "database.py").read_text()                      # migration
    base = dict(frenzy_willy_tp_pct=1.25, frenzy_willy_ht_tp_pct=6.0)
    bad = lambda v: [e for e in E(NS(**base, frenzy_willy_ht_premium_gap_enabled=v)) if "premium" in e]
    assert not bad(True) and not bad(False) and bad("yes") and bad(1)


def test_encore_counts_the_refusal_as_an_ht_filter():
    from services import encore
    assert encore.refused_lines_ok("WILLY_HT_PREMIUM_GAP") and not encore.refused_lines_ok("WILLY_HT_PREMIUM_GAP+MARKET_CRASH")


# ── ⑤ the pricer: the EARLY / FINAL revert gate ───────────────────────────────────────────────────────────────────────────────────────
def _S():
    sys.path.insert(0, str(ROOT / "scripts"))
    import scout_blocked_filters as S
    return S


def _B(pcts, pend=0, pend_te=-1):
    rows = [dict(te=i, lines="WILLY_HT_PREMIUM_GAP", status="PRICED", pct=p, day=i, sleeve="FRENZY_WILLY_HT", sole=True) for i, p in enumerate(pcts)]
    rows += [dict(te=pend_te, lines="WILLY_HT_PREMIUM_GAP", status="PENDING", pct=None, day=0, sleeve="FRENZY_WILLY_HT", sole=True)] * pend
    return pd.DataFrame(rows)


def test_pricer_line_and_gate():
    S = _S()
    assert "WILLY_HT_PREMIUM_GAP" in S.LINES["FRENZY_WILLY_HT"] and S.LINE_FLOOR_DL["WILLY_HT_PREMIUM_GAP"] == 804
    assert S.PREM_GATE["WILLY_HT_PREMIUM_GAP"] == (8, 12.0) and "WILLY_HT_PREMIUM_GAP" not in S.SOLE_GATED
    K = pd.DataFrame(columns=["te", "status", "pct", "sleeve"])
    g = lambda B: S.gate_read(B, K, "WILLY_HT_PREMIUM_GAP")
    assert g(_B([-1.0] * 7))[0] == "COLLECTING"
    st, det, pre = g(_B([6.0, 6.0]))                                          # EARLY: Σ +12 after 2 → revert at once
    assert st.startswith("REVERT") and "EARLY" in det and len(pre) == 2
    st, det, pre = g(_B([6.0, -4.0, 6.0, 4.0]))                               # Σ 2, 8, 12 → EARLY at the 4th
    assert st.startswith("REVERT") and len(pre) == 4
    assert g(_B([6.0, 5.9]))[0] == "COLLECTING"                               # Σ 11.9 < 12
    st, det, pre = g(_B([-4.0] * 7 + [6.0]))                                  # FINAL: avg < 0 → KEEP
    assert st == "KEEP" and "FINAL" in det and len(pre) == 8
    st, det, _ = g(_B([1.0] * 4 + [-0.5] * 4))                                # FINAL: avg +0.25 > 0, Σ 2 < 12 → REVERT
    assert st.startswith("REVERT") and "FINAL" in det
    assert g(_B([1.0] * 4 + [-1.0] * 4))[0] == "KEEP"                         # avg exactly 0 → KEEP (> 0 only)
    assert g(_B([-1.0] * 8, pend=1))[0] == "COLLECTING"                       # an earlier refusal still pending holds the FINAL read
    assert g(_B([6.0, 6.0], pend=1))[0] == "COLLECTING"                       # (deep review) EARLY never skips an earlier PENDING refusal
    assert g(_B([6.0, 6.0], pend=1, pend_te=99))[0].startswith("REVERT")      # a LATER pending refusal does not hold the EARLY read
    assert g(_B([-4.0] * 8 + [6.0] * 4))[0] == "KEEP"                         # only the first 8 count (the later Σ never re-opens it)


def _dec_rows(T0, n, line):
    out = []
    for i in range(n):
        t = T0 + pd.Timedelta(days=i // 2, minutes=i * 7)
        out.append(dict(t=t.strftime("%Y-%m-%dT%H:%M:%S.000"), e="BLOCKED", pair=f"P{i}USDT", dir="LONG", price=1.0, gate=line,
                        strategy="FRENZY_WILLY_HT", bl_sleeve="FRENZY_WILLY_HT", bl_bar_at=t.strftime("%Y-%m-%dT%H:%M:00.000"),
                        bl_lines=line, bl_sole=True, bl_is_paper=True, bl_entry_fields="{}"))
    return out


def test_pricer_run_floor_and_freeze(tmp_path, monkeypatch):
    S = _S()
    T0 = pd.Timestamp("2026-12-22 00:00"); since = int(T0.value // 10**6)
    p = tmp_path / "scalpars_decisions_paper_2027-01-10_00-00-00.csv"
    pd.DataFrame(_dec_rows(T0, 10, "WILLY_HT_PREMIUM_GAP")).to_csv(p, index=False)
    monkeypatch.setattr(S, "price_all", lambda B, now_ms, fetch=True, store_path=None: B.assign(pct=-1.0, why="STOP", status="PRICED", exit_ms=B.te + 60_000))
    st = tmp_path / "g.json"
    kw = dict(now_ms=since + 30 * 86_400_000, dec_paths=[str(p)], ord_paths=[], store_path=None, since_ms=since)
    floors = {"WILLY_HT_BURST_REJECTION": since}
    txt = "\n".join(S.run(state_path=str(st), line_floors={**floors, "WILLY_HT_PREMIUM_GAP": None}, **kw))
    assert "NOT EVALUABLE — the DECISION_LOG 804 commit is not in git" in txt
    assert "WILLY_HT_PREMIUM_GAP" not in json.load(open(st)) if st.exists() else True
    txt = "\n".join(S.run(state_path=str(st), line_floors={**floors, "WILLY_HT_PREMIUM_GAP": since}, **kw))
    g = json.load(open(st))
    rec = g["FRENZY_WILLY_HT@608:WILLY_HT_PREMIUM_GAP"]
    assert rec["state"] == "KEEP" and "FINAL" in rec["detail"]
    assert "FRENZY_WILLY_HT@608:WILLY_HT_PREMIUM_GAP|sole" not in g
    assert "Alert only: the operator decides" in txt and "≥ +12 points" in txt
