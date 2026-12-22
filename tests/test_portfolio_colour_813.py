"""⚪🟢🔴 DECISION_LOG 813 — Total Portfolio Value colour: white until the fund has been 5 % above its start, then the peak bands (699);
red at any stage more than 15 % below the peak. The start is the NAV epoch's first snapshot, kept in BotState."""
import json
import os
import shutil
import subprocess
from datetime import datetime

import pytest
from sqlalchemy import select

import main
import models
from tests.test_nav_epoch import _fresh_lock, _inv, _mock_equity, _snap, _state   # noqa: F401  (autouse lock fixture + helpers)

UI = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "templates", "index.html"), encoding="utf-8").read()
T0 = datetime(2026, 12, 22, 15, 56)


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_colour_bands():
    i = UI.index("const PF_GREEN_PCT = 5, PF_RED_PCT = 15;")
    js = UI[i:UI.index("window._paintPortfolioColor = function ()", i)]
    #        now   peak  start  colour
    cases = [(1.00, 1.00, 1.00, "white"),      # day one
             (1.04, 1.04, 1.00, "white"), (1.05, 1.05, 1.00, "green"),
             (0.96, 1.00, 1.00, "white"), (0.86, 1.00, 1.00, "white"), (0.84, 1.00, 1.00, "red"),
             (0.84, 0.84, 1.00, "red"),        # the server's peak forgot the start (day row overwritten) → the start still counts
             (1.02, 1.06, 1.00, "green"), (1.00, 1.06, 1.00, "white"), (0.89, 1.06, 1.00, "red"),
             (1.90, 2.00, 1.00, "green"), (1.80, 2.00, 1.00, "white"), (1.69, 2.00, 1.00, "red"),
             (1.00, 1.00, None, "white"), (0.80, 1.00, None, "red"), (0.0, 1.00, 1.00, None)]
    out = subprocess.run(["node", "-e", js + f"const T={json.dumps(cases)};console.log(JSON.stringify(T.map(t=>{{const r=_pfColor(t[0],t[1],Number(t[2]));return r?r.c:null}})))"],
                         capture_output=True, text=True, timeout=30, check=True).stdout
    assert json.loads(out) == [c[3] for c in cases]


def test_ui_wiring():
    assert "window._navStart = data.nav_epoch_start_nav;" in UI and UI.count("function _pfColor(") == 1


async def _start(db):
    return (await db.execute(select(models.BotState.nav_epoch_start_nav))).scalar()


async def test_start_is_the_first_snapshot_and_never_moves(db, monkeypatch):
    st = await _state(db); st.nav_epoch_start, st.nav_epoch_started_at = "2026-12-22", T0
    await _snap(db, "2026-12-21", 1.8654, datetime(2026, 12, 21, 20))                       # the previous fund: never the start
    await _inv(db, "A", 3000.0)
    _mock_equity(monkeypatch, 3100.0)
    assert await main._nav_snapshot_once(db, now_utc=datetime(2026, 12, 22, 16, 32)) is True
    assert await _start(db) == pytest.approx(3100 / 3000, abs=1e-6)
    _mock_equity(monkeypatch, 2400.0)
    await main._nav_snapshot_once(db, now_utc=datetime(2026, 12, 22, 17, 32))
    out = await main.list_investors(db=db)
    assert out["nav_epoch_start_nav"] == pytest.approx(3100 / 3000, abs=1e-6) and out["nav_per_share"] == pytest.approx(0.8)


async def test_existing_epoch_takes_its_earliest_row(db, monkeypatch):
    st = await _state(db); st.nav_epoch_start, st.nav_epoch_started_at = "2026-12-22", T0
    await _snap(db, "2026-12-22", 1.0236, datetime(2026, 12, 22, 16, 32))                   # written before this code existed
    await _inv(db, "A", 100.0)
    _mock_equity(monkeypatch, 110.0)
    await main._nav_snapshot_once(db, now_utc=datetime(2026, 12, 22, 17, 0))
    assert await _start(db) == pytest.approx(1.0236)


async def test_nothing_is_dirty_before_the_commit_and_a_failure_keeps_the_snapshot(db, monkeypatch):
    """review: a dirty BotState would autoflush at the next SELECT = the SQLite file lock taken outside the write queue"""
    await _state(db); await _inv(db, "A", 100.0)
    await db.commit()
    _mock_equity(monkeypatch, 100.0)
    r = await main._nav_start_value(db, 1.0, T0)
    assert r is not None and r[1] == 1.0 and not db.dirty

    def _boom(*a):
        raise RuntimeError("x")
    monkeypatch.setattr(main, "_nav_epoch_clause", _boom)
    assert await main._nav_start_value(db, 1.0, T0) is None
    assert await main._nav_snapshot_once(db, now_utc=T0) is True and await _start(db) is None


async def test_new_epoch_clears_it_and_a_stale_write_records_nothing(db, monkeypatch):
    st = await _state(db); st.nav_epoch_start_nav = 1.5
    await main._set_nav_epoch(db, reason="test", now_utc=T0)
    assert await _start(db) is None
    await _inv(db, "A", 100.0)
    _mock_equity(monkeypatch, 100.0)
    await main._nav_snapshot_once(db, now_utc=datetime(2026, 12, 22, 15, 0))                # reads that pre-date the epoch
    assert await _start(db) is None
