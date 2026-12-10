"""📟 DECISION_LOG 706 — the Live Terminal top row shows REAL numbers (was random theatre): process CPU / memory + Binance IP weight
from the heartbeat, round trip / events / warnings / scan duration / bot→screen delay measured in the browser."""
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS = open(os.path.join(ROOT, "static", "live_terminal.js")).read()
HTML = open(os.path.join(ROOT, "templates", "index.html")).read()


def test_sysmetrics_snapshot_is_real_and_never_raises():
    from live_terminal import sysmetrics as sm
    sm._last.clear()
    a = sm.snapshot(None)
    assert a["cpu_pct"] is None and a["bn_weight"] is None and a["bn_limit"] == 2400   # the first call has no interval yet
    assert a["mem_mb"] is None or a["mem_mb"] > 1
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.3:
        sum(i * i for i in range(10_000))                                              # burn CPU between the two samples
    b = sm.snapshot("812")
    assert b["cpu_pct"] is not None and 20 <= b["cpu_pct"] <= 400 and b["bn_weight"] == 812
    assert sm.snapshot("not a number")["bn_weight"] is None


def test_heartbeat_carries_sys_from_the_existing_ip_weight_helper():
    stream = open(os.path.join(ROOT, "live_terminal", "stream.py")).read()
    assert 'state["sys"] = _sys_snapshot(_bw)' in stream and "_bw = _bs.ip_used_weight_1m()" in stream


def test_no_theatre_left_and_every_cell_is_painted_from_data():
    for gone in ("_flickerState", "updateFlickers", "_ltFlickerTick", "+ 25 + Math.random()", "serverTimeGaps", "bumpScanCrawl"):
        assert gone not in JS, gone
    assert 'id="lt-fl-fps"' not in HTML and ">QUE<" not in HTML and ">NET<" not in HTML
    for lbl in (">BN WT<", ">ERR 1h<", ">SCAN<"):
        assert lbl in HTML, lbl
    for cell in ("lt-fl-net", "lt-fl-cpu", "lt-fl-mem", "lt-fl-rtt", "lt-fl-pkt", "lt-fl-err", "lt-fl-que"):
        assert f"_setStat('{cell}'" in JS, cell
    assert "real.rtt.push(performance.now() - _t0);" in JS                      # the 3 s open-positions read times the round trip
    assert "const lag = Date.now() - (Number(evt.ts) || 0) * 1000;" in JS and "if (!isReplay) {" in JS   # LAT on live events only
    assert "Starting scan_and_trade cycle/.test(msg)) {\n        state.scanCycle += 1;" in JS            # cyc counts real scans
    assert "real.sys = evt.hb.state.sys || {}; updateRealStats();" in JS


def test_712_pair_funnel_is_one_line():
    js = open(os.path.join(ROOT, "static", "live_terminal.js")).read()
    html = open(os.path.join(ROOT, "templates", "index.html")).read()
    assert 'class="lt-side-panel lt-funnel-panel"' in html and html.count('id="lt-funnel-body"') == 1
    assert '<div class="lt-funnel-line${flashCls}"' in js and "lt-funnel-arrow" not in js       # the 9-line ladder is gone
    assert 'title="scanned each cycle (scan limit)">' in js
