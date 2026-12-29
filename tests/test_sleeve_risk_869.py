"""📐 DECISION_LOG 869: max drawdown + Sharpe on the Sleeve / Strategy tables and the running-return-by-sleeve chart — the pure math,
the views without a known base, the 30-day Sharpe floor, the UI cells and BOTH text exports."""
import datetime as dt
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
HTML = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
T0 = dt.datetime(2026, 12, 1, 15, 0)


def _o(h, pnl, es="EXHAUSTION_SHORT", d="SHORT", src=None):
    c = T0 + dt.timedelta(hours=h)
    return NS(closed_at=c, opened_at=c - dt.timedelta(hours=1), pnl=pnl, pnl_percentage=pnl / 100, direction=d, entry_strategy=es, import_source=src)


def _risk(g, base, days=None, book=None):
    import main
    return main._row_risk(g, main._account_returns(book or g, base), days)


def test_drawdown_is_the_deepest_fall_and_the_start_is_a_peak():
    r = _risk([_o(3, -330), _o(0, 100), _o(1, -110), _o(2, 200)], 1000, 5)               # out of order on purpose: 1000 → 1100 → 990 → 1190 → 860
    assert r == {"max_dd_pct": round((860 - 1190) / 1190 * 100, 2), "sharpe": None}      # a single-row book = the real account's fall
    assert _risk([_o(0, -200)], 1000)["max_dd_pct"] == -20.0
    assert _risk([_o(0, 50)], 1000)["max_dd_pct"] == 0.0
    assert _risk([_o(0, -1500), _o(30, 10)], 1000, 60)["max_dd_pct"] == -100.0           # wiped out: floor, no division by ≤ 0
    empty = {"max_dd_pct": None, "sharpe": None}
    assert _risk([_o(0, 50)], None, 60) == _risk([], 1000, 60) == _risk([_o(0, 5)], 0, 60) == empty
    assert _risk([NS(pnl=5, pnl_percentage=1)], 1000, 60) == empty                      # a row without closed_at never raises


def test_a_loss_counts_against_the_account_it_was_sized_on():
    win, loss = _o(0, 9000, "FRENZY_WILLY_HT", "LONG"), _o(5, -600)                      # the account grew 1,000 → 10,000 before the loss
    assert _risk([loss], 1000, book=[win, loss])["max_dd_pct"] == -6.0                   # not −60 % of the starting balance


def test_deposits_count_and_nothing_raises():
    import main
    ms = lambda h: int((T0 + dt.timedelta(hours=h)).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    a, b = _o(0, 100), _o(5, -600)
    r = main._account_returns([a, b], 1000, [(ms(2), 10_000)])
    assert r[id(a)] == pytest.approx(0.1) and r[id(b)] == pytest.approx(-600 / 11_100)
    aware = _o(1, 10); aware.closed_at = aware.closed_at.replace(tzinfo=dt.timezone.utc)
    assert main._row_risk([a, aware, b], main._account_returns([a, aware, b], 1000), 5)["max_dd_pct"] < 0
    assert main._account_returns([a], 1000, [("x", None)]) == {}


def test_sharpe_counts_every_day_and_needs_thirty():
    g = [_o(0, 100), _o(1, -50), _o(24, 80), _o(72, -40)]
    assert _risk(g, 1000, 29.9)["sharpe"] is None
    r = [50 / 1000, 80 / 1050, -40 / 1130] + [0.0] * 28                                 # 30.2 running days → 31 days
    assert _risk(g, 1000, 30.2)["sharpe"] == pytest.approx(statistics.mean(r) / statistics.stdev(r) * math.sqrt(365), abs=0.006)
    assert _risk([_o(0, 0)], 1000, 40)["sharpe"] is None                                # no variance
    # the day is UTC-3: 02:30 UTC belongs to the day before
    mk = lambda t, p: NS(closed_at=t, pnl=p, pnl_percentage=1.0)
    a, b = mk(dt.datetime(2026, 12, 2, 2, 30), 10), mk(dt.datetime(2026, 12, 1, 20, 0), 10)
    assert _risk([a, b], 1000, 40)["sharpe"] == _risk([mk(b.closed_at, 20)], 1000, 40)["sharpe"]


def test_rows_total_and_old_callers():
    import main
    os_ = [_o(0, 100), _o(1, -50, "FRENZY_WILLY_HT", "LONG"), _o(2, 30, "MANUAL", "LONG", "BINANCE_APP_HISTORY")]
    for fn, key in ((main._compute_sleeve_performance, "sleeve"), (main._compute_strategy_performance, "strategy")):
        rows = {r[key]: r for r in fn(os_, 1000, 5, main._account_returns(os_, 1000))}
        assert rows["Total"]["max_dd_pct"] == round(-50 / 1100 * 100, 2)
        assert all(r["max_dd_pct"] is None and r["sharpe"] is None for r in fn(os_, 1000, 5))   # no base given → blank


def test_payload_whole_batch_view_only():
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    from test_origin_view import _perf
    p = _perf(True, None, 10_000.0)
    assert "_error" not in p and p["sleeve_curve_base"] > 0
    assert all(r["max_dd_pct"] is not None for r in p["sleeve_performance"] + p["strategy_performance"])
    assert {q["sleeve"] for q in p["equity_curve"]} == {r["sleeve"] for r in p["sleeve_performance"]} - {"Total"}
    bot = _perf(True, "BOT", 10_000.0)
    assert bot["sleeve_curve_base"] == pytest.approx(p["sleeve_curve_base"])
    allr = {r["sleeve"]: r["max_dd_pct"] for r in p["sleeve_performance"]}
    for r in bot["sleeve_performance"]:                                                # 🤖 view: the same row, the same drawdown (the account holds the manual P&L)
        assert r["sleeve"] == "Total" or r["max_dd_pct"] == allr[r["sleeve"]]
    src = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
    assert src.count('"sleeve_curve_base": None') == 2 


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_chart_lines_sum_to_the_total():
    a, b = HTML.index("const SLEEVE_LINES = ["), HTML.index("function renderSleeveCurve(")
    pts = [{"ts": i, "pnl": p, "sleeve": s} for i, (p, s) in enumerate([(100, "Exhaustion-Short"), (-50, "App"), (20, "Mom-Long"), (30, "Manual")])]
    prog = HTML[a:b] + f"const P={json.dumps(pts)};console.log(JSON.stringify([sleeveCurves(P,1000),sleeveCurves(P,null),sleeveCurves([],1000)]))"
    c, no_base, empty = json.loads(subprocess.run(["node", "-e", prog], capture_output=True, text=True, check=True).stdout)
    assert no_base is None and empty is None
    assert [l["label"] for l in c["lines"]] == ["EXH", "Manual + App", "Other"] and [l["n"] for l in c["lines"]] == [1, 2, 1]
    assert c["total"] == pytest.approx([0, 10, 5, 7, 10]) and len(c["x"]) == 5
    for i, t in enumerate(c["total"]):
        assert sum(l["y"][i] for l in c["lines"]) == pytest.approx(t)


def test_ui_and_both_exports():
    assert HTML.count(">Max DD</th>") >= 2 and HTML.count(">Sharpe</th>") == 2
    assert HTML.count("${riskCells(s)}") == 2 and HTML.count("${riskText(s)}") == 4            # 2 tables · 2 tables × 2 exports
    assert HTML.count("${'MaxDD%'.padStart(8)} ${'Sharpe'.padStart(7)}") == 4
    assert HTML.count("Running return by sleeve (% of the starting balance)") == 1             # in the shared chart lines …
    assert HTML.count("lines.push(...chartSummaryReportLines(perf, hr2));") == 2               # … that both exports call
    for i in ("sleeve-curve-chart", "sleeve-curve-empty", "sleeve-curve-stats"):
        assert HTML.count(f'id="{i}"') == 1


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_cells_and_redraw_behaviour():
    a, b = HTML.index("function riskCells(s)"), HTML.index("function chartSummaryReportLines(")
    js = """const els={};const document={getElementById:i=>els[i]=els[i]||{style:{}}};let made=0,fail=false;const window={};
    class Chart{constructor(){if(fail)throw new Error('x');made++;}destroy(){}}
    """ + HTML[a:b] + """
    const P=[{ts:1,pnl:10,sleeve:'Manual'}],out=[],go=(c,base)=>{try{renderSleeveCurve({equity_curve:c,sleeve_curve_base:base})}catch(e){}out.push(made)};
    go(P,1000);go(P,1000.4);go(P,1020);go(P,null);go(P,1000);fail=true;go([...P,...P],1000);fail=false;go([...P,...P],1000);
    const c=(sh,n,dd)=>riskCells({n,sharpe:sh,max_dd_pct:dd});
    console.log(JSON.stringify([out,c(1,9,-5),c(.5,9,-5),c(-1,9,-5),c(null,9,-5),c(null,9,null),c(2,3,-5),riskText({max_dd_pct:-24.31,sharpe:null})]))"""
    out, g, am, red, wait, view, few, txt = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out == [1, 1, 2, 2, 3, 3, 4]            # cents → no redraw · ≥ 1 % → redraw · filtered view and back · a failed draw is retried
    assert "emerald" in g and "amber" in am and "text-red-400" in red and "30 running days" in wait and "this view" in view and "gray-500" in few
    assert txt == "  -24.3%       —"
