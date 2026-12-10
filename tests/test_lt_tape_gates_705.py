"""🧾🧱 DECISION_LOG 705 — Live Terminal decision tape (static/lt_tape.js, pure, driven through node) + gate wall
(live_terminal/gates.py, the engine's own judges) + the coin parser fix (digits inside a symbol)."""
import json
import os
import shutil
import subprocess
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAPE = os.path.join(ROOT, "static", "lt_tape.js")
HTML = open(os.path.join(ROOT, "templates", "index.html")).read()
JS = open(os.path.join(ROOT, "static", "live_terminal.js")).read()
T0 = 1_796_900_000
NOW = 1_796_950_000.0
NOW_MS = NOW * 1000


def _ev(i, tag, msg, level="INFO", category="INFO", symbol=None, side=None, kv=None):
    return dict(ts=T0 + i, level=level, tag=tag, category=category, symbol=symbol, side=side, kv=kv or {}, msg=msg)


def _run(events, off=False):
    """feed the events through the tape in node → the surviving rows (add / replace / repeat applied) + refusal counts + veto."""
    script = f"""
const T = require({json.dumps(TAPE)});
const t = T.create({{ momentumOff: () => {str(off).lower()} }});
const rows = new Map();
for (const e of {json.dumps(events)}) for (const o of t.ingest(e)) {{
  if (o.op === 'add') rows.set(o.row.id, o.row);
  else if (o.op === 'replace') {{ rows.delete(o.id); rows.set(o.row.id, o.row); }}
  else if (o.op === 'repeat') {{ const r = rows.get(o.id); if (r) r.n = o.n; }}
}}
console.log(JSON.stringify({{ rows: [...rows.values()], refusals: t.refusalCounts(0), veto: t.veto() }}));
"""
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def _scan(i, blocks, attrib=None):
    ev = [_ev(i, "SCAN", "[SCAN] Starting scan_and_trade cycle...", category="SCAN"),
          _ev(i, "SCAN", "[SCAN] BTC regime=BULLISH slope=0.05%", category="SCAN"),
          _ev(i, "BREADTH", "[BREADTH] Bull=60.0% (27/45) Bear=33.3% (15/45) threshold=0.02%")]
    if attrib:
        ev.append(_ev(i, "FILTER_BLOCK_ATTRIB", f"[FILTER_BLOCK_ATTRIB] BTC macro veto active this scan — {attrib}; pair-level blocks"))
    for sym in blocks:
        ev.append(_ev(i, "RAW", f"  · [SIGNAL-FOUND] {sym}: LONG VERY_STRONG - RSI=53.9"))
        ev.append(_ev(i, "BTC_RSI_ADX_CROSS", f"[BTC_RSI_ADX_CROSS] {sym}: LONG blocked — BTC RSI 52.0 in [50.0-55.0) requires 99≤ADX≤100, got 26.9",
                      category="REJECT", symbol=sym, side="LONG"))
    ev.append(_ev(i, "SCAN", f"[SCAN] Completed in 39.0s - 45 pairs processed, 0 positions opened", category="SCAN"))
    return ev


node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


@node
def test_a_scan_folds_into_a_header_and_one_row_per_side_and_reason():
    r = _run(_scan(0, ["SUIUSDT", "LINKUSDT", "UNIUSDT"], attrib="LONG=BTC_RSI_ADX_CROSS SHORT=OK"))
    titles = [x["title"] for x in r["rows"]]
    assert titles == ["momentum scan", "BTC_RSI_ADX_CROSS · 3 longs"]
    assert r["rows"][1]["detail"].startswith("SUI LINK UNI — BTC RSI 52.0")
    assert "45 pairs · 39 s · 0 opened · BULLISH · breadth 60 / 33 · veto L BTC_RSI_ADX_CROSS · S OK" == r["rows"][0]["detail"]
    assert r["veto"]["long"] == "BTC_RSI_ADX_CROSS" and r["veto"]["short"] == "OK"
    assert r["refusals"] == [{"reason": "BTC_RSI_ADX_CROSS", "n": 3}]


@node
def test_identical_scans_bump_the_header_and_no_veto_reads_ok():
    r = _run(_scan(0, ["SUIUSDT"]) + _scan(70, ["SUIUSDT"]) + _scan(140, ["SUIUSDT"]))
    assert len(r["rows"]) == 2 and r["rows"][0]["n"] == 3          # header ×3, the group row once
    assert r["veto"] == {"long": "OK", "short": "OK", "at": (T0 + 140) * 1000}


@node
def test_momentum_off_rolls_every_scan_into_one_line_and_counts_no_refusal():
    ev = _scan(0, ["SUIUSDT", "LINKUSDT"]) + [
        _ev(30, "EXHAUSTION_SHORT", "[EXHAUSTION_SHORT] UMAUSDT signal 12-10 12:15 UTC: BLOCKED (EXH_VOL_DECAY) — vol_decay 0.499 < 0.6366",
            symbol="UMAUSDT")] + _scan(70, ["SUIUSDT"])
    r = _run(ev, off=True)
    assert [x["kind"] for x in r["rows"]] == ["decision", "scan"]     # the rolling line moved below the newer decision
    assert r["rows"][1]["title"] == "momentum scans · entries OFF · ×2" and r["rows"][1]["dim"]
    assert "1 setups refused (BTC_RSI_ADX_CROSS 1)" in r["rows"][1]["detail"]
    assert r["refusals"] == [{"reason": "EXH_VOL_DECAY", "n": 1}]     # a switched-off momentum side never counts


@node
def test_sleeve_verdicts_one_row_each_repeat_within_15_min_and_digit_coins():
    m = "[DISTRIBUTION_SHORT] BSBUSDT signal 12-10 12:15 UTC: BLOCKED (DIST_NOT_VSW) — exchange quote volume 3.27× the 20-candle mean"
    ev = [_ev(0, "DISTRIBUTION_SHORT", m, symbol="BSBUSDT"), _ev(600, "DISTRIBUTION_SHORT", m, symbol="BSBUSDT"),
          _ev(2000, "DISTRIBUTION_SHORT", m, symbol="BSBUSDT"),                             # > 15 min after the last → a new row
          # an older server left symbol None for API3USDT — the tape reads the coin from the message
          _ev(3000, "FLATBASE_SHORT", "[FLATBASE_SHORT] API3USDT: FLAT base — 14-day range 43.2 % → waiting for the S4 4-hour close"),
          _ev(3001, "FLATBASE_SHORT", "[FLATBASE_SHORT] SAPIENUSDT (spike 12-10 11:10 UTC): NOT_FLAT — 14-day range 65.9 % > 44.4 %"),
          _ev(3002, "FRENZY_WILLY", "[FRENZY_WILLY] SAPIENUSDT: episode already flagged … 12 bars old > the 3-bar late window — no entry A",
              symbol="SAPIENUSDT"),
          _ev(3003, "RAW", "[VOL-GATE] ENAUSDT: LONG blocked — Global Vol 0.65 < 0.7 for LONG", symbol="ENAUSDT", side="LONG")]
    rows = _run(ev)["rows"]
    assert [x["title"] for x in rows] == ["BSB · DIST · DIST_NOT_VSW", "BSB · DIST · DIST_NOT_VSW", "API3 · Flatbase · setup",
                                          "SAPIEN · Flatbase · NOT_FLAT", "SAPIEN · WILLY · refused", "ENA · momentum long · VOL_GATE"]
    assert rows[0]["n"] == 2 and rows[0]["detail"].startswith("exchange quote volume 3.27×") and rows[2]["kind"] == "watch"


@node
def test_open_filtered_last_block_is_the_final_momentum_verdict():
    ev = [_ev(0, "SCAN", "[SCAN] Starting scan_and_trade cycle...", category="SCAN"),
          _ev(0, "SIGNAL", "[SIGNAL] KATUSDT: LONG with STRONG_BUY confidence - candidate accepted, not yet opened", symbol="KATUSDT", side="LONG"),
          _ev(0, "PAIR_ATR_MIN", "[PAIR_ATR_MIN] KATUSDT: LONG blocked — pair ATR 0.22% < min 0.25%", symbol="KATUSDT", side="LONG"),
          _ev(0, "OPEN_FILTERED", "[OPEN_FILTERED] KATUSDT LONG STRONG_BUY: declined by a counted entry filter (last block: MOMENTUM_LONG_OFF)",
              symbol="KATUSDT", side="LONG"),
          _ev(0, "SIGNAL", "[SIGNAL] PEPEUSDT: LONG with STRONG_BUY confidence - candidate accepted", symbol="PEPEUSDT", side="LONG"),
          _ev(1, "SCAN", "[SCAN] Completed in 39.0s - 45 pairs processed, 0 positions opened", category="SCAN")]
    titles = [x["title"] for x in _run(ev)["rows"]]
    assert "MOMENTUM_LONG_OFF · 1 long" in titles and "PAIR_ATR_MIN · 1 long" not in titles
    assert "signal, no verdict logged · 1" in titles                                     # PEPE: a signal with no verdict is shown


@node
def test_fills_closes_warnings_and_crash_transitions_from_real_log_lines():
    """real formats (CloudWatch / trading_engine.py): only POST-fill lines make an OPENED row, one row per close with $ P&L."""
    ev = [_ev(0, "TRADE", "[TRADE] Opening UMAUSDT SHORT ...", category="ENTRY", symbol="UMAUSDT", side="SHORT"),       # pre-refusal → no row
          _ev(0, "MAKER_ENTRY", "[MAKER_ENTRY] UMAUSDT: Placing limit 0.29", category="ENTRY", symbol="UMAUSDT"),
          _ev(0, "CELL_MULT", "[CELL_MULT] UMAUSDT applied 0.5", category="ENTRY", symbol="UMAUSDT"),
          _ev(1, "ENTRY_EXEC", "[ENTRY_EXEC] UMAUSDT SHORT (EXHAUSTION_SHORT): drift -0.70% · spread 0.02% · fill vs book 0.12% · "
              "lag 10.6s · total vs decision -0.57%", symbol="UMAUSDT", side="SHORT"),
          _ev(2, "DEBUG_OPENED", "[DEBUG_OPENED] SUIUSDT LONG STRONG_BUY: open_position returned order id=137", category="WARN",
              symbol="SUIUSDT", side="LONG"),
          _ev(3, "REALTIME_BULLRUN_EXIT", "[REALTIME_BULLRUN_EXIT] BBUSDT SHORT BEARRUN_SHORT: stop pnl=-6.1095% peak=0.2%",
              level="WARNING", category="WARN", symbol="BBUSDT", side="SHORT"),                                                # notice → no row
          _ev(4, "CLOSE_COMMITTED", "[CLOSE_COMMITTED] BBUSDT SHORT: essential close saved (waited=0.31s, reason=STOP_LOSS, "
              "pnl=$-177.1409, exit=0.123400)", category="EXIT", symbol="BBUSDT", side="SHORT"),
          _ev(5, "PORTFOLIO_CLOSE", "[PORTFOLIO_CLOSE] BBUSDT SHORT | PnL=-177.1409 (raw=-170.0000 entry_fee=1.0 exit_fee=1.0) | Total=5100",
              category="EXIT", symbol="BBUSDT", side="SHORT"),                                                                  # same close → no 2nd row
          _ev(6, "EXIT_SLIPPAGE", "[EXIT_SLIPPAGE] BBUSDT SHORT: 0.02%", category="EXIT", symbol="BBUSDT", side="SHORT"),
          _ev(7, "PORTFOLIO_CLOSE", "[PORTFOLIO_CLOSE] STRKUSDT LONG | PnL=+301.2000 (raw=+305.0 entry_fee=2.0 exit_fee=1.8) | Total=5400",
              category="EXIT", symbol="STRKUSDT", side="LONG"),
          _ev(8, "BALANCE_SYNC", "[BALANCE_SYNC] in_memory=5289.22, db_correct=5283.97, diff=5.25", level="WARNING", category="WARN"),
          _ev(9, "MARKET_CRASH", "[MARKET_CRASH] 🌋 ON — new WILLY / HT / ENCORE longs blocked · BTC −7 %", level="WARNING", category="WARN"),
          _ev(10, "MARKET_CRASH", "[MARKET_CRASH] ✅ OFF — long entries allowed again · no crash", level="WARNING", category="WARN"),
          _ev(11, "FRENZY_LOOP", "[FRENZY_LOOP] tick 42"),                                             # progress → no row
          _ev(12, "MAJORS_PROBE", "[MAJORS_PROBE] SUIUSDT LONG skipped: probe off", symbol="SUIUSDT", side="LONG")]
    rows = _run(ev)["rows"]
    assert [x["kind"] for x in rows] == ["entry", "entry", "exit loss", "exit", "warn", "gate on", "gate"]
    assert rows[0]["title"] == "UMA · EXH short · OPENED" and rows[0]["detail"].endswith("total vs decision -0.57%")
    assert rows[1]["title"] == "SUI · momentum long · OPENED"
    assert rows[2]["title"] == "BB short · CLOSED · −$177.14" and rows[2]["detail"] == "STOP_LOSS"
    assert rows[3]["title"] == "STRK long · CLOSED · +$301.20"


@node
def test_skipped_refusals_market_crash_armed_filters_and_execution():
    ev = [_ev(0, "FRENZY_WILLY_HT", "[FRENZY_WILLY_HT] SKYAIUSDT: red bar READY but MARKET_CRASH — skipped (BTC −7 % · vol ×2.1)",
              symbol="SKYAIUSDT"),
          _ev(1, "FRENZY_WILLY_HT", "[FRENZY_WILLY_HT] IOTXUSDT: red bar READY but armed filter WILLY_HT_BURST_REJECTION — skipped "
              "(WILLY_HT_BURST_REJECTION; adx=38)", symbol="IOTXUSDT"),
          _ev(2, "FRENZY_WILLY", "[FRENZY_WILLY] LAUSDT: red bar READY but 2 entries already today (max 2) — skipped", symbol="LAUSDT"),
          _ev(3, "EXHAUSTION_SHORT", "[EXHAUSTION_SHORT] NMRUSDT: no free slot (10 open) — skipped", level="WARNING", category="WARN",
              symbol="NMRUSDT"),
          _ev(4, "EXHAUSTION_SHORT", "[EXHAUSTION_SHORT] NMRUSDT: open interest unreadable — EXH_SSC_OIVOL skipped (fail-open, counted)",
              level="WARNING", category="WARN", symbol="NMRUSDT")]                                       # a fail-open note, not a refusal
    r = _run(ev)
    t = [(x["kind"], x["title"], x["detail"]) for x in r["rows"]]
    assert t[0] == ("decision", "SKYAI · HT · MARKET_CRASH", "MARKET_CRASH")
    assert t[1][1] == "IOTX · HT · WILLY_HT_BURST_REJECTION" and t[1][2] == "armed filter WILLY_HT_BURST_REJECTION"
    assert t[2] == ("decision", "LA · WILLY · skipped", "2 entries already today (max 2)")
    assert t[3] == ("decision", "NMR · EXH · skipped", "no free slot (10 open)")
    assert t[4][0] == "warn"
    assert {x["reason"] for x in r["refusals"]} == {"MARKET_CRASH", "WILLY_HT_BURST_REJECTION", "WILLY skipped", "EXH skipped"}


@node
def test_forget_lets_an_evicted_decision_start_a_new_row():
    m = "[DISTRIBUTION_SHORT] BSBUSDT signal 12-10 12:15 UTC: BLOCKED (DIST_NOT_VSW) — volume 3.27×"
    script = f"""
const T = require({json.dumps(TAPE)}); const t = T.create();
const a = t.ingest({json.dumps(_ev(0, "DISTRIBUTION_SHORT", m, symbol="BSBUSDT"))})[0];
t.forget(a.row.id);
const b = t.ingest({json.dumps(_ev(60, "DISTRIBUTION_SHORT", m, symbol="BSBUSDT"))})[0];
console.log(JSON.stringify([a.op, b.op, b.row && b.row.id !== a.row.id]));
"""
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert json.loads(out.stdout) == ["add", "add", True]


def _th(**kw):
    base = dict(market_crash_guard_enabled=True, exhaustion_short_enabled=True, exhaustion_crowded_shorts_block_enabled=True,
                exhaustion_crowded_shorts_btc_funding_max=0.0, exhaustion_bear80_block_enabled=True, exhaustion_bear_pct_max=80.0,
                momentum_long_entries_enabled=False, momentum_short_entries_enabled=True)
    base.update(kw)
    return SimpleNamespace(**base)


def test_gate_wall_uses_the_engine_judges():
    from live_terminal.gates import gate_wall
    g = {r["key"]: r for r in gate_wall(_th(), {"on": True, "why": "BTC −7 % under its 24 h high"}, (0, -0.00002, NOW_MS - 3_600_000), (NOW, 10.0, 84.0, 1.0), False, now_s=NOW)}
    assert [k for k in g] == ["crash", "crowded", "bear80", "veto_long", "veto_short", "ban"]
    assert g["crash"]["state"] == "block" and "BTC −7 %" in g["crash"]["reading"]
    assert g["crowded"]["state"] == "block" and g["crowded"]["reading"].startswith("BTC funding -0.0020 %")
    assert g["bear80"]["state"] == "block" and "84 % bearish" in g["bear80"]["reading"]
    assert g["veto_long"]["state"] == "off" and g["veto_short"]["state"] == "tape" and g["ban"]["state"] == "pass"
    g = {r["key"]: r for r in gate_wall(_th(), {"on": False, "why": "no crash"}, (0, 0.00003, NOW_MS), (NOW - 60, 60.0, 33.0, 1.0), True, now_s=NOW)}
    assert (g["crash"]["state"], g["crowded"]["state"], g["bear80"]["state"], g["ban"]["state"]) == ("pass", "pass", "pass", "block")
    g = {r["key"]: r for r in gate_wall(_th(), None, None, None, False, now_s=NOW)}     # nothing read yet → unread, never "pass"
    assert (g["crash"]["state"], g["crowded"]["state"], g["bear80"]["state"]) == ("unread", "unread", "unread")
    # the engine's own input rules: a breadth snapshot > 30 min old or a funding settlement > 9 h old is UNREAD (fail-open), never a block
    g = {r["key"]: r for r in gate_wall(_th(), None, (0, -0.001, NOW_MS - 10 * 3_600_000), (NOW - 1801, 0.0, 99.0, 1.0), False, now_s=NOW)}
    assert (g["crowded"]["state"], g["bear80"]["state"]) == ("unread", "unread")
    g = {r["key"]: r for r in gate_wall(_th(exhaustion_short_enabled=False, market_crash_guard_enabled=False), None, None,
                                        (NOW, 0.0, 99.0, 1.0), False, now_s=NOW)}
    assert (g["crash"]["state"], g["crowded"]["state"], g["bear80"]["state"]) == ("off", "off", "off")
    assert all(r["state"] in ("block", "pass", "off", "unread", "tape") for r in gate_wall(object(), None, None, None, False))  # bad config never raises


def test_symbol_parser_reads_digits_inside_a_coin():
    from live_terminal.handler import _parse_message as p
    assert p("[FLATBASE_SHORT] API3USDT: FLAT base")["symbol"] == "API3USDT"
    assert p("[X] 1000CHEEMSUSDT: LONG blocked")["symbol"] == "1000CHEEMSUSDT"
    assert p("[SCAN] Fetched 45 pairs from Binance")["symbol"] is None


def test_terminal_wiring_tape_gate_wall_and_no_brain_loop():
    assert '<script src="/static/lt_tape.js?v=20"></script>\n    <script src="/static/live_terminal.js?v=23"></script>' in HTML
    for el in ('id="lt-tape"', 'id="lt-view-tape"', 'id="lt-view-raw"', 'id="lt-gate-body"', 'id="lt-refusal-body"'):
        assert HTML.count(el) == 1, el
    assert "lt-brain" not in HTML and "fireBrain" not in JS and "_ltBrainTick" not in JS     # the 700 ms reflow loop is gone
    assert "renderGateWall(evt.hb.state.gates)" in JS
    assert "if (feedView === 'raw') appendFeedRow(evt, isReplay);" in JS                      # raw DOM only while it is on screen
    stream = open(os.path.join(ROOT, "live_terminal", "stream.py")).read()
    assert 'state["gates"] = gate_wall(' in stream


def test_decorative_timers_only_run_while_the_terminal_is_on_screen():
    JS2 = open(os.path.join(ROOT, "static", "live_terminal.js")).read()
    assert "function _onScreen() { return state.inTerminal && !document.hidden; }" in JS2
    rain = JS2[JS2.index("window._ltRainTick = setInterval"):][:200]
    assert "if (!_onScreen()) return;" in rain
    assert "function updateRealStats() {\n    if (!state.inTerminal) return;" in JS2     # (706) the old random flickers are gone
    assert "if (!elFooterStats || !state.inTerminal) return;" in JS2
    sync = JS2[JS2.index("async function syncRealPositions() {"):][:80]
    assert "if (!state.inTerminal) return;" in sync          # the 3 s bot-API poll never runs behind the dashboard


@node
def test_711_momentum_refusals_outside_a_scan_are_dropped_while_momentum_is_off():
    """a page that joins mid-scan (restart / reconnect) sees momentum block lines before any "[SCAN] Starting": with momentum off they
    are neither rows nor refusal counts; a sleeve refusal in the same spot still is; with momentum ON they still show."""
    ev = [_ev(0, "PAIR_ADX_DIR", "[PAIR_ADX_DIR] CKBUSDT: LONG blocked — ADX falling", category="REJECT", symbol="CKBUSDT", side="LONG"),
          _ev(1, "FAN_RATIO_GATE", "[FAN_RATIO_GATE] ENAUSDT: LONG blocked — fan_ratio 1.64 in [0.85-99.0)", category="REJECT",
              symbol="ENAUSDT", side="LONG"),
          _ev(2, "EXHAUSTION_SHORT", "[EXHAUSTION_SHORT] UMAUSDT signal 12-10 12:15 UTC: BLOCKED (EXH_VOL_DECAY) — vol_decay 0.499 < 0.6366",
              symbol="UMAUSDT")]
    off = _run(ev, off=True)
    assert [x["title"] for x in off["rows"]] == ["UMA · EXH · EXH_VOL_DECAY"] and off["refusals"] == [{"reason": "EXH_VOL_DECAY", "n": 1}]
    on = _run(ev, off=False)
    assert len(on["rows"]) == 3 and {r["reason"] for r in on["refusals"]} == {"PAIR_ADX_DIR", "FAN_RATIO_GATE", "EXH_VOL_DECAY"}
    # (711 deep review) guards every sleeve passes through, a line naming a sleeve, a CRITICAL line and a non-momentum pre-fill row are
    # never dropped — even with momentum off and outside a scan
    keep = [_ev(10, "FUNDING_GUARD", "[FUNDING_GUARD] SKYAIUSDT LONG FRENZY_WILLY_HT: funding −0.9 % against the long — skipped",
                symbol="SKYAIUSDT", side="LONG"),
            _ev(11, "DEPTH_GUARD_SKIP", "[DEPTH_GUARD_SKIP] IOTXUSDT LONG FRENZY_WILLY: book too thin — skipped", symbol="IOTXUSDT", side="LONG"),
            _ev(12, "MANUAL_BLOCK", "[MANUAL_BLOCK] UMAUSDT SHORT: bot entry refused — ⛔ bot trades blocked by the manual UMAUSDT",
                symbol="UMAUSDT", side="SHORT"),
            _ev(13, "UNTRACKED_POSITION_BLOCK", "[UNTRACKED_POSITION_BLOCK] NMRUSDT LONG: entry refused — untracked position on Binance",
                level="CRITICAL", category="WARN", symbol="NMRUSDT", side="LONG"),
            dict(_ev(14, "SPIKE_FADE", "[SPIKE_FADE] BSBUSDT signal: BLOCKED (WATCH_FILTER) — refused by WATCH_FILTER", symbol="BSBUSDT",
                     side="SHORT"), hist=True),
            dict(_ev(15, "MOMENTUM_LONG", "[MOMENTUM_LONG] SUIUSDT signal: BLOCKED (ML_MKT_HOT) — refused by ML_MKT_HOT", symbol="SUIUSDT",
                     side="LONG"), hist=True)]                                    # a momentum pre-fill row → dropped while momentum is off
    kept = _run(keep, off=True)
    assert [x["title"].split(" · ")[0] for x in kept["rows"]] == ["SKYAI", "IOTX", "UMA", "NMR", "BSB"]
    assert {r["reason"] for r in kept["refusals"]} >= {"FUNDING_GUARD", "DEPTH_GUARD_SKIP", "MANUAL_BLOCK", "WATCH_FILTER"}
