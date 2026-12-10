"""🔁💰 DECISION_LOG 708 — WATCHING NOW shows ENCORE_LONG setups that can BUY now (WAIT_UP), from the database (encore_setups), with the
price level and the deadline; WAIT_TOUCH (repeats the HT row, cannot fire) and ended / expired / other-mode setups are left out."""
import datetime as dt
import os
from types import SimpleNamespace

import pytest

import models
from live_terminal.watching import encore_armed
from services import encore as enc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.asyncio
async def test_only_wait_up_setups_with_level_and_deadline(db):
    now = dt.datetime.utcnow().replace(microsecond=0)
    now_ms = int(now.replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    base = dict(is_paper=True, setup_at=now - dt.timedelta(hours=3))
    db.add_all([
        models.EncoreSetup(pair="EVAAUSDT", kind="REAL", entry_price=2.0, status=enc.WAIT_UP, touch_at=now - dt.timedelta(hours=2), **base),
        models.EncoreSetup(pair="RFDUSDT", kind="REFUSED", entry_price=1.0, status=enc.WAIT_UP, touch_at=now - dt.timedelta(hours=1), **base),
        models.EncoreSetup(pair="WAITUSDT", kind="REAL", entry_price=1.0, status=enc.WAIT_TOUCH, **base),             # cannot fire → out
        models.EncoreSetup(pair="OLDUSDT", kind="REAL", entry_price=1.0, status=enc.WAIT_UP, touch_at=now - dt.timedelta(hours=25), **base),
        models.EncoreSetup(pair="DONEUSDT", kind="REAL", entry_price=1.0, status=enc.ST_OPENED, touch_at=now - dt.timedelta(hours=1), **base),
        models.EncoreSetup(pair="LIVEUSDT", kind="REAL", entry_price=1.0, status=enc.WAIT_UP, touch_at=now - dt.timedelta(hours=1),
                           is_paper=False, setup_at=now - dt.timedelta(hours=3)),
    ])
    await db.commit()
    th = SimpleNamespace(encore_long_enabled=True)
    rows = await encore_armed(db, True, th, now_ms)
    assert [r["pair"] for r in rows] == ["EVAAUSDT", "RFDUSDT"]                     # soonest deadline first
    e = rows[0]
    assert e["until_ms"] == (now_ms - 2 * 3_600_000) // 60_000 * 60_000 + enc.WAIT_MAX_MS   # from the touch MINUTE (the engine's t0)
    assert e["level"] == pytest.approx(2.2) and "5m close ≥ 2.2 (+10 % over HT's entry)" in e["text"]
    assert "HT itself refused" in rows[1]["text"]
    s = await db.get(models.EncoreSetup, 1)                                             # a REAL touch carries seconds (HT's closed_at)
    s.touch_at = now - dt.timedelta(hours=2) + dt.timedelta(seconds=37)
    await db.commit()
    e2 = [r for r in await encore_armed(db, True, th, now_ms) if r["pair"] == "EVAAUSDT"][0]
    assert e2["until_ms"] == (now_ms - 2 * 3_600_000 + 37_000) // 60_000 * 60_000 + enc.WAIT_MAX_MS   # seconds floored to the minute
    assert await encore_armed(db, True, SimpleNamespace(encore_long_enabled=False), now_ms) == []    # ENCORE off → nothing
    assert await encore_armed(None, True, th, now_ms) == []                                            # never raises


def test_wiring_endpoint_poll_and_merge():
    main = open(os.path.join(ROOT, "main.py")).read()
    js = open(os.path.join(ROOT, "static", "live_terminal.js")).read()
    assert '@app.get("/api/terminal/encore")' in main and "encore_armed(db, bool(trading_engine.is_paper_mode)" in main
    assert "setInterval(_loadEncore, 30000);" in js and "if (!_onScreen()) return;\n    fetch('/api/terminal/encore')" in js
    assert "r.chips.push({ sleeve: 'ENCORE' + (e.level != null ? ' ≥ ' + Number(e.level).toPrecision(5) : ''), state: 'armed'," in js
    assert "_loadEncore();        // 🔁💰 (708)" in js
