"""🔔 DECISION_LOG 714 — Live Terminal trade sounds: option 5 on a new order (2 notes up = long, down = short), B1 on a close
(coin = win, knock = loss). The tape (pure, node) tags the rows; the terminal plays only live rows while on screen."""
import json
import os
import re
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAPE = os.path.join(ROOT, "static", "lt_tape.js")
JS = open(os.path.join(ROOT, "static", "live_terminal.js")).read()
HTML = open(os.path.join(ROOT, "templates", "index.html")).read()


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_tape_rows_carry_the_sound_kind():
    ev = [
        {"id": 1, "ts": 1000, "tag": "ENTRY_EXEC", "symbol": "SKYAIUSDT", "category": "ENTRY", "level": "INFO",
         "msg": "[ENTRY_EXEC] SKYAIUSDT LONG (FRENZY_WILLY_HT): filled at 0.0454"},
        {"id": 2, "ts": 1001, "tag": "ENTRY_EXEC", "symbol": "SHELLUSDT", "category": "ENTRY", "level": "INFO",
         "msg": "[ENTRY_EXEC] SHELLUSDT SHORT (DISTRIBUTION_SHORT): filled at 0.12"},
        {"id": 3, "ts": 1002, "tag": "DEBUG_OPENED", "symbol": "ABCUSDT", "category": "ENTRY", "level": "INFO",
         "msg": "[DEBUG_OPENED] ABCUSDT SHORT STRONG_BUY: open_position returned order id=77"},
        {"id": 4, "ts": 1003, "tag": "PORTFOLIO_CLOSE", "symbol": "SKYAIUSDT", "side": "LONG", "category": "EXIT", "level": "INFO",
         "msg": "[PORTFOLIO_CLOSE] SKYAIUSDT LONG | PnL=-201.9000 | reason=STOP_LOSS (FRENZY_WILLY_HT)"},
        {"id": 5, "ts": 1004, "tag": "PORTFOLIO_CLOSE", "symbol": "SHELLUSDT", "side": "SHORT", "category": "EXIT", "level": "INFO",
         "msg": "[PORTFOLIO_CLOSE] SHELLUSDT SHORT | PnL=12.5000 | reason=TAKE_PROFIT"},
        {"id": 8, "ts": 1004, "tag": "CLOSE_COMMITTED", "symbol": "DEFUSDT", "side": "LONG", "category": "EXIT", "level": "INFO",
         "msg": "[CLOSE_COMMITTED] DEFUSDT LONG pnl=$-12.3400 reason=STOP_LOSS"},
        {"id": 9, "ts": 1005, "tag": "PORTFOLIO_CLOSE", "symbol": "DEFUSDT", "side": "LONG", "category": "EXIT", "level": "INFO",
         "msg": "[PORTFOLIO_CLOSE] DEFUSDT LONG | PnL=-12.3400 | reason=STOP_LOSS"},
        {"id": 6, "ts": 1005, "tag": "PORTFOLIO_CLOSE", "symbol": "XYZUSDT", "side": "LONG", "category": "EXIT", "level": "INFO",
         "msg": "[PORTFOLIO_CLOSE] XYZUSDT LONG | reason=MANUAL"},
        {"id": 7, "ts": 1006, "tag": "CLOSE_COMMITTED", "symbol": "SHELLUSDT", "side": "SHORT", "category": "EXIT", "level": "INFO",
         "msg": "[CLOSE_COMMITTED] SHELLUSDT pnl=$12.50"},
    ]
    script = f"""
const T = require({json.dumps(TAPE)}); const t = T.create();
const rows = []; for (const e of {json.dumps(ev)}) for (const o of t.ingest(e)) if (o.op === 'add') rows.push([o.row.title, o.row.sound || null]);
console.log(JSON.stringify(rows));"""
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    rows = dict(json.loads(out.stdout))
    assert rows["SKYAI · HT long · OPENED"] == "long"
    assert [v for k, v in rows.items() if k.startswith("SHELL ·") and k.endswith("short · OPENED")] == ["short"]
    assert rows["ABC · momentum short · OPENED"] == "short"
    assert rows["SKYAI long · CLOSED · −$201.90"] == "loss"
    assert rows["SHELL short · CLOSED · +$12.50"] == "win"
    assert [v for k, v in rows.items() if k.startswith("DEF long · CLOSED")] == ["loss"]   # CLOSE_COMMITTED first (live order), one row
    assert rows["XYZ long · CLOSED"] is None                       # unknown P&L → silent
    assert sum(1 for k in rows if k.startswith("SHELL short · CLOSED")) == 1   # the CLOSE_COMMITTED twin adds no 2nd row / sound


def test_terminal_plays_only_live_rows_on_screen():
    assert "tapeIngest(evt, isReplay);" in JS
    assert "_tapeApply(evt, false, !isReplay);" in JS
    assert "if (o.op === 'add' && o.row.sound && live && !bulk) ltSound.play(o.row.sound, evt.ts, evt.symbol);" in JS
    # the pre-fill / held fold calls _tapeApply(e, true) — bulk, never a sound
    assert "_tapeApply(e, true);" in JS
    body = JS[JS.index("const ltSound = (function () {"):JS.index("// ─── 👁 WATCHING NOW")]
    assert "!_onScreen()" in body and "MAX_AGE_S = 60" in body
    assert "Date.now() / 1000 - skew - ts > MAX_AGE_S" in body and "ltSound.clock(evt.ts);" in JS
    assert "TS.play(kind, symbol);" in body and "ltSound.play(o.row.sound, evt.ts, evt.symbol);" in JS                                  # the shared engine (715) plays it
    assert "isOpen: () => state.inTerminal" in JS


def test_toggle_wired_and_cache_busted():
    assert HTML.count('id="trade-sound-btn"') == 1 and 'id="lt-sound"' not in HTML   # ONE switch, in the header (715)
    assert '<script src="/static/trade_sounds.js?v=1"></script>\n    <script src="/static/lt_tape.js?v=20"></script>' in HTML
    assert '/static/live_terminal.css?v=23' in HTML
