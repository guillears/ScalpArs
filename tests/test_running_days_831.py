"""⏱ DECISION_LOG 831: every %/day and $/day of the calendar, the monthly card, the daily-compound chart and both exports divides by the
bot's RUNNING time (the performance table's exponent), spread evenly from the start to now over the months / days."""
import json
import os
import re
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
MAIN = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
UTC = lambda s: f"Date.parse('{s}Z')"
LIVE = {"2026-12-22": {"pnl": -79.59, "trades": 1, "wins": 0, "wr": 0, "day_return_pct": -2.57, "g": 0.9743},
        "2026-12-23": {"pnl": 106.0, "trades": 11, "wins": 7, "wr": 64, "day_return_pct": 3.51, "g": 1.0351},
        "2026-12-24": {"pnl": 746.0, "trades": 9, "wins": 7, "wr": 78, "day_return_pct": 23.85, "g": 1.2385}}


def _node(days, T, now, body, tz="America/Argentina/Buenos_Aires"):
    a, b = HTML.index("function _pnlCalFmt$("), HTML.index("// ── EOM Projection Revisions")
    prog = ("const els = {}; const document = {getElementById: i => (els[i] = els[i] || {textContent: '', innerHTML: '', className: '', style: {}})};\n"
            "const ORIGIN_LABELS = {ALL: 'All trades'}; const window = {}; const _RD = Date;\n"
            f"const NOW = {UTC(now)}; Date = class extends _RD {{ constructor(...x) {{ if (x.length) super(...x); else super(NOW); }} static now() {{ return NOW; }} }};\n"
            f"let pnlCalData = {{days: {json.dumps(days)}, runtime_days: {json.dumps(T)}, runtime_as_of_ms: NOW, batch_start_day: {json.dumps(min(days) if days else None)}}};\n"
            "let pnlCalDataView = 'ALL', pnlCalYear = 2026, pnlCalMonth = 12; function _renderEomPanel() {}\n" + HTML[a:b] + body)
    return json.loads(subprocess.run(["node", "-e", prog], capture_output=True, text=True, check=True, env=dict(os.environ, TZ=tz)).stdout)


def test_the_page_shows_one_rate():
    r = _node(LIVE, 1.96, "2026-12-24T15:10:00", """renderPnlCalendar(); pnlMonYear = 2026; renderPnlMonthly();
        const s = dcrSeries(pnlCalData, 'ALL', _pnlLocalTodayKey(), pnlRunDays(pnlCalData));
        console.log(JSON.stringify({m: els['pnl-cal-month-total'].textContent, l: els['pnl-cal-lifetime'].innerHTML, y: els['pnl-mon-year-total'].textContent,
            g: els['pnl-monthly-grid'].innerHTML, s, mr: monthlyPnlReportLines('--').join('|'), dr: dailyCompoundReportLines('--').join('|')}));""")
    comp = 0.9743 * 1.0351 * 1.2385
    want = (comp ** (1 / 1.96) - 1) * 100
    txt = f"+{want:.2f}%/day"
    assert txt in r["m"] and "over 1.96 running days (3 with trades)" in r["m"] and "≈+$394/day" in r["m"]
    assert txt in r["l"] and "1.96 running days (3 with trades)" in r["l"] and "avg +$394/day" in r["l"]
    assert txt in r["y"] and "1.96 running days" in r["y"] and txt in r["g"]
    assert r["s"][-1]["now"] * 100 == pytest.approx(want) and r["s"][-1]["batch"] * 100 == pytest.approx(want) and r["s"][-1]["roll7"] * 100 == pytest.approx(want)
    assert f"+{want:.2f}%" in r["mr"] and "3/1.96" in r["mr"] and f"+{want:.2f}%" in r["dr"]
    assert "NaN" not in json.dumps(r) and "undefined" not in json.dumps(r)


def test_a_day_without_a_close_yet_still_counts_as_running_time():
    r = _node(LIVE, 2.96, "2026-12-25T15:10:00", """renderPnlCalendar(); const s = dcrSeries(pnlCalData, 'ALL', _pnlLocalTodayKey(), pnlRunDays(pnlCalData));
        console.log(JSON.stringify({m: els['pnl-cal-month-total'].textContent, s}));""")
    want = (0.9743 * 1.0351 * 1.2385) ** (1 / 2.96) - 1
    assert r["s"][-1]["day"] == "2026-12-24" and r["s"][-1]["now"] == pytest.approx(want) and r["s"][-1]["batch"] > want
    assert f"+{want * 100:.2f}%/day" in r["m"]
    assert r["s"][-1]["now7"] == pytest.approx(want)                                    # ≤ 7 days: Batch and last 7 days are the same trades


def test_the_seven_day_window_on_a_longer_batch():
    days = {f"2026-12-{d:02d}": {"pnl": 1, "trades": 1, "day_return_pct": 0, "g": 1.10 if d in (1, 9) else 1.0} for d in range(1, 11)}
    s = _node(days, 9.5, "2026-12-10T12:00:00", "console.log(JSON.stringify(dcrSeries(pnlCalData, 'ALL', _pnlLocalTodayKey(), pnlRunDays(pnlCalData))));", tz="UTC")
    assert s[-1]["now"] == pytest.approx(1.21 ** (1 / 9.5) - 1) and s[-1]["roll7"] == pytest.approx(1.10 ** (1 / 6.5) - 1) == pytest.approx(s[-1]["now7"])
    assert s[7]["roll7"] == pytest.approx(0) and s[8]["roll7"] == pytest.approx(1.10 ** (1 / 7) - 1)


SHARES = "const u = pnlRunDays(pnlCalData); console.log(JSON.stringify(u && {o: u.month(2026, 10), n: u.month(2026, 11), d: u.month(2026, 12), j: u.month(2027, 1), t: u.total}));"


def test_months_share_the_running_time_and_add_up():
    days = {"2026-11-20": {"pnl": 1, "trades": 1, "day_return_pct": 1}, "2026-12-10": {"pnl": 1, "trades": 1, "day_return_pct": 1}}
    r = _node(days, 20.0, "2026-12-11T00:00:00", SHARES, tz="UTC")                       # a day short of the span (a pause): the start moves back to the first day
    assert r["n"] + r["d"] == pytest.approx(20.0) and r["o"] == 0 and r["j"] == 0
    r = _node(days, 21.0, "2026-12-11T00:00:00", SHARES, tz="UTC")                       # no pause at all: exactly 11 + 10 days
    assert (r["n"], r["d"]) == (pytest.approx(11.0), pytest.approx(10.0))
    r = _node(days, 10.5, "2026-12-11T00:00:00", SHARES, tz="UTC")                       # paused half the time: spread evenly
    assert (r["n"], r["d"]) == (pytest.approx(5.5), pytest.approx(5.0))


def test_running_before_the_first_trade_stays_in_the_first_month():
    r = _node({"2026-12-02": {"pnl": 1, "trades": 1, "day_return_pct": 1}}, 5.0, "2026-12-03T00:00:00", SHARES, tz="UTC")
    assert r["d"] == pytest.approx(5.0)                                                # the page never asks for a month before the first trade


def test_not_usable_falls_back_to_calendar_days():
    for T in (None, 0, 0.3):
        assert _node(LIVE, T, "2026-12-24T15:10:00", SHARES) is None
    many = {f"2026-12-{d:02d}": {"pnl": 1, "trades": 1, "wins": 1, "wr": 100, "day_return_pct": 1} for d in range(1, 21)}
    assert _node(many, 1.0, "2026-12-20T15:00:00", SHARES) is None                       # a timer reset that kept the trades
    r = _node(LIVE, 0.3, "2026-12-24T15:10:00", "renderPnlCalendar(); console.log(JSON.stringify(els['pnl-cal-month-total'].textContent));")
    assert "over 3 days (3 with trades)" in r and "+7.6" in r


def test_payload_uses_the_performance_tables_timer():
    assert re.search(r'"runtime_days": trading_engine\.get_runtime_seconds\(\) / 86400\.0, "runtime_as_of_ms"', MAIN)
    assert "runtime_days = trading_engine.get_runtime_seconds() / 86400.0" in MAIN
