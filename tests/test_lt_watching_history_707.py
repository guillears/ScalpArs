"""👁🧾 DECISION_LOG 707 — Live Terminal WATCHING NOW (live_terminal/watching.py: what each switched-on sleeve is waiting for, from the
engine's in-memory state) + the decision tape's 24 h PRE-FILL (live_terminal/history.py: the bot's own decision tables as tape events)."""
import datetime as dt
import json
import os
import shutil
import subprocess
from types import SimpleNamespace

import pytest

import models
from live_terminal.history import history_events
from live_terminal.watching import watching

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOW = 1_796_950_000_000
H = 3_600_000


def _th(**kw):
    base = dict(frenzy_willy_enabled=True, exhaustion_short_enabled=True, distribution_short_enabled=True, flatbase_short_enabled=True,
                exhaustion_wide_enabled=False)
    base.update(kw)
    return SimpleNamespace(**base)


def _state():
    flags = {"SKYAIUSDT": dict(spike_ts=NOW - 1 * H, run_pct=23.4, off_peak_pct=-2.1, vs_vwap_pct=5.7),
             "BANUSDT": dict(spike_ts=NOW - 9 * H, run_pct=12.0)}
    willy = {"SKYAIUSDT": dict(trig="A", armed=NOW - 60_000, exp=NOW + 14 * 60_000),
             "OLDUSDT": dict(trig="A", armed=NOW - 2 * H, exp=NOW - 60_000)}                                # expired → not shown
    exh = {("SKYAIUSDT", NOW - H): dict(status="TRACKING", universe="FRENZY"),
           ("NMRUSDT", NOW - 52 * H): dict(status="TRACKING"),
           ("GONEUSDT", NOW - 80 * H): dict(status="TRACKING"),                                             # past its 72 h window
           ("DONEUSDT", NOW - 5 * H): dict(status="OPENED"),
           ("WIDEUSDT", NOW - 2 * H): dict(status="TRACKING", universe="WIDE")}                              # WIDE off → not read → not shown
    fbs = {("API3USDT", NOW - 3 * H): dict(status="TRACKING", flat=0.432),
           ("UMAUSDT", NOW - 6 * H): dict(status="TRACKING", flat=0.30, confirm=dict(px=0.2913, close_ms=NOW - 4 * H, hours=24.0)),
           ("SAPIENUSDT", NOW - 2 * H): dict(status="NOT_FLAT")}
    return flags, willy, exh, fbs


def test_watching_lists_every_tracked_coin_with_its_deadline_armed_first():
    rows = watching(_th(), *_state(), NOW)
    by = {r["pair"]: r for r in rows}
    assert rows[0]["pair"] == "SKYAIUSDT"                                                    # an armed entry first
    assert [c["sleeve"] for c in by["SKYAIUSDT"]["chips"]] == ["WILLY/HT", "EXH + DIST"]
    assert by["SKYAIUSDT"]["chips"][0] == {"sleeve": "WILLY/HT", "state": "armed", "until_ms": NOW + 14 * 60_000,
                                           "text": "armed — waiting for the first red 5m candle"}
    assert by["SKYAIUSDT"]["chips"][1]["until_ms"] == NOW - H + 72 * H and by["SKYAIUSDT"]["run_pct"] == 23.4
    assert by["UMAUSDT"]["chips"][0]["state"] == "confirm" and by["UMAUSDT"]["chips"][0]["until_ms"] == NOW + 20 * H
    assert by["UMAUSDT"]["chips"][0]["label"].startswith("Flatbase signal · may short on a 4 h close < ") and "NO order yet" in by["UMAUSDT"]["chips"][0]["text"]   # (12-20) not "confirm"
    assert by["API3USDT"]["chips"][0]["state"] == "waiting" and "base range 43 %" in by["API3USDT"]["chips"][0]["text"]
    assert by["API3USDT"]["chips"][0]["until_ms"] == NOW - 3 * H + 96 * H                    # Flatbase's own max_h (96 h)
    assert by["NMRUSDT"]["chips"][0]["until_ms"] == NOW + 20 * H
    assert by["BANUSDT"]["chips"] == []                                                      # flagged, nothing tracking it yet
    assert "WIDEUSDT" not in by
    rows = watching(_th(exhaustion_wide_enabled=True), *_state(), NOW)
    wide = [r for r in rows if r["pair"] == "WIDEUSDT"][0]["chips"][0]
    assert wide["sleeve"] == "EXH" and wide["text"].endswith("(WIDE)")                       # DIST never reads WIDE episodes
    for gone in ("OLDUSDT", "GONEUSDT", "DONEUSDT", "SAPIENUSDT"):
        assert gone not in by, gone


def test_watching_shows_only_switched_on_sleeves_and_never_raises():
    rows = watching(_th(frenzy_willy_enabled=False, distribution_short_enabled=False, flatbase_short_enabled=False), *_state(), NOW)
    chips = [c for r in rows for c in r["chips"]]
    assert {c["sleeve"] for c in chips} == {"EXH"}
    assert watching(_th(), {"X": "bad"}, {"Y": None}, {("Z",): {}}, {"bad-key": {}}, NOW) == []
    assert watching(object(), None, None, None, None, NOW) == []


@pytest.mark.asyncio
async def test_history_turns_the_decision_tables_into_tape_events(db):
    now = dt.datetime.utcnow()
    old = now - dt.timedelta(hours=30)
    db.add_all([
        models.ExhaustionSignal(pair="UMAUSDT", signal_at=now - dt.timedelta(hours=2), is_paper=True, status="BLOCKED", block="EXH_VOL_DECAY",
                                reason="vol_decay 0.499 < 0.6366"),
        models.ExhaustionSignal(pair="NMRUSDT", signal_at=now - dt.timedelta(hours=3), is_paper=True, status="OPENED", order_id=1),
        models.ExhaustionSignal(pair="OLDUSDT", signal_at=old, is_paper=True, status="BLOCKED", block="EXH_VOL24_LOW"),
        models.ExhaustionSignal(pair="LIVEUSDT", signal_at=now - dt.timedelta(hours=1), is_paper=False, status="BLOCKED", block="X"),
        models.DistributionSignal(pair="BSBUSDT", signal_at=now - dt.timedelta(hours=1), is_paper=True, status="BLOCKED", block="DIST_NOT_VSW",
                                  reason="volume 3.27×"),
        models.FlatbaseEpisode(pair="SAPIENUSDT", spike_at=now - dt.timedelta(hours=5), is_paper=True, first_seen_at=now - dt.timedelta(hours=5),
                               status="NOT_FLAT", reason="14-day range 65.9 % > 44.4 %", decided_at=now - dt.timedelta(hours=4)),
        models.FlatbaseEpisode(pair="API3USDT", spike_at=now - dt.timedelta(hours=3), is_paper=True, first_seen_at=now - dt.timedelta(hours=3),
                               status="TRACKING"),
        models.BlockedSignal(pair="SKYAIUSDT", sleeve="FRENZY_WILLY_HT", direction="LONG", at=now - dt.timedelta(minutes=50),
                             bar_at=now - dt.timedelta(minutes=55), lines="MARKET_CRASH", is_paper=True),
        models.Order(pair="SKYAIUSDT", direction="LONG", status="CLOSED", entry_price=0.0454, exit_price=0.0436, investment=1000.0, leverage=5.0,
                     notional_value=5000.0, quantity=1.0, confidence="STRONG_BUY", entry_strategy="FRENZY_WILLY_HT", is_paper=True, pnl=-201.9,
                     pnl_percentage=-4.03, close_reason="STOP_LOSS", opened_at=now - dt.timedelta(hours=6), closed_at=now - dt.timedelta(hours=5)),
        models.Order(pair="MANUSDT", direction="LONG", status="CLOSED", entry_price=1.0, exit_price=1.1, investment=100.0, leverage=5.0,
                     notional_value=500.0, quantity=1.0, confidence="MANUAL", entry_strategy="MANUAL", is_paper=True, pnl=50.0,
                     pnl_percentage=10.0, opened_at=now - dt.timedelta(hours=2), closed_at=now - dt.timedelta(hours=1)),
    ])
    await db.commit()
    ev = await history_events(db, True, 24)
    msgs = [e["msg"] for e in ev]
    assert [e["ts"] for e in ev] == sorted(e["ts"] for e in ev) and all(e["hist"] for e in ev)
    assert len(ev) == 6, msgs                                     # NMR OPENED, OLD (30 h), LIVE (live mode), API3 TRACKING, MANUAL → out
    assert any(m.startswith("[EXHAUSTION_SHORT] UMAUSDT signal") and "BLOCKED (EXH_VOL_DECAY) — vol_decay" in m for m in msgs)
    assert any(m.startswith("[DISTRIBUTION_SHORT] BSBUSDT") and "BLOCKED (DIST_NOT_VSW)" in m for m in msgs)
    assert "[FLATBASE_SHORT] SAPIENUSDT episode: NOT_FLAT (NOT_FLAT) — 14-day range 65.9 % > 44.4 %" in msgs
    assert "[FRENZY_WILLY_HT] SKYAIUSDT signal: BLOCKED (MARKET_CRASH) — refused by MARKET_CRASH" in msgs
    assert "[ENTRY_EXEC] SKYAIUSDT LONG (FRENZY_WILLY_HT): filled at 0.0454" in msgs
    assert "[PORTFOLIO_CLOSE] SKYAIUSDT LONG | PnL=-201.9000 | reason=STOP_LOSS (FRENZY_WILLY_HT)" in msgs
    if shutil.which("node"):                                      # the tape folds the history with its live parser
        script = f"""
const T = require({json.dumps(os.path.join(ROOT, 'static', 'lt_tape.js'))}); const t = T.create();
const rows = []; for (const e of {json.dumps(ev)}) for (const o of t.ingest(e)) if (o.op === 'add') rows.push(o.row.title);
console.log(JSON.stringify(rows));"""
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
        titles = json.loads(out.stdout)
        assert "SKYAI · HT long · OPENED" in titles and "SKYAI long · CLOSED · −$201.90" in titles
        assert "UMA · EXH short · EXH_VOL_DECAY" in titles and "SAPIEN · Flatbase short · NOT_FLAT" in titles
        assert "SKYAI · HT long · MARKET_CRASH" in titles


def test_wiring_endpoint_heartbeat_and_panel():
    main = open(os.path.join(ROOT, "main.py")).read()
    stream = open(os.path.join(ROOT, "live_terminal", "stream.py")).read()
    js = open(os.path.join(ROOT, "static", "live_terminal.js")).read()
    html = open(os.path.join(ROOT, "templates", "index.html")).read()
    assert '@app.get("/api/terminal/history")' in main and "history_events(db, bool(trading_engine.is_paper_mode), hours)" in main
    assert 'state["watching"] = _watching(' in stream
    assert "renderWatching(evt.hb.state.watching)" in js and "fetch('/api/terminal/history?hours=24', ctl ? { signal: ctl.signal } : undefined)" in js
    assert "return t < cut && !(t > cut - 180 && heldSyms.has(e.symbol));" in js            # no decision shown twice (3-min margin)
    assert "if (ctl) setTimeout(() => ctl.abort(), 5000);" in js                              # the pre-fill can never arrive after the hold
    assert html.count('id="lt-watch-body"') == 1 and html.count('id="lt-watch-head"') == 1


def test_709_one_chip_per_coin_hot_rsi_and_passive_windows_folded():
    flags, willy, exh, fbs = _state()
    exh[("NMRUSDT", NOW - 30 * H)] = dict(status="TRACKING")                      # a second live episode on NMR
    exh[("HOTUSDT", NOW - 2 * H)] = dict(status="TRACKING")
    rsi = {"HOTUSDT": (NOW - 10 * 60_000, 74.2), "NMRUSDT": (NOW - 10 * 60_000, 55.0),
           "SKYAIUSDT": (NOW - 50 * 60_000, 80.0)}                                   # SKYAI's read is > 30 min old → not hot
    rows = watching(_th(), flags, willy, exh, fbs, NOW, exh_rsi=rsi)
    by = {r["pair"]: r for r in rows}
    nmr = by["NMRUSDT"]["chips"]
    assert len(nmr) == 1 and nmr[0]["sleeve"] == "EXH + DIST ×2" and nmr[0]["until_ms"] == NOW - 30 * H + 72 * H   # latest deadline
    assert "(2 episodes)" in nmr[0]["text"] and by["NMRUSDT"]["folded"] is True and nmr[0]["rsi"] == 55.0
    sky = by["SKYAIUSDT"]["chips"][1]
    assert sky.get("rsi_unread") is True and "not read yet" in sky["text"]          # its read is 50 min old → unread, never "not hot"
    hot = by["HOTUSDT"]["chips"][0]
    assert hot["state"] == "hot" and "last 15m RSI 74.2" in hot["text"] and by["HOTUSDT"]["folded"] is False
    assert by["SKYAIUSDT"]["folded"] is False                                       # armed → a full row
    assert [c["state"] for c in by["SKYAIUSDT"]["chips"]] == ["armed", "window"]
    assert by["API3USDT"]["folded"] is False and by["BANUSDT"]["folded"] is False   # Flatbase / flagged-only rows are not folded
    order = [r["pair"] for r in rows]
    assert order.index("SKYAIUSDT") < order.index("HOTUSDT") < order.index("UMAUSDT") < order.index("NMRUSDT") < order.index("BANUSDT")
    # armed · hot · confirm · … · folded windows · flagged-only last
    js = open(os.path.join(ROOT, "static", "live_terminal.js")).read()
    assert "rows.filter(r => r.chips && r.chips.length && r.folded)" in js and "EXH / DIST short window open, waiting for the signal" in js
    stream = open(os.path.join(ROOT, "live_terminal", "stream.py")).read()
    assert 'exh_rsi=getattr(_eng, "_exh_rsi_last", None)' in stream


def test_710_hot_needs_exh_standing_checks():
    flags, willy, exh, fbs = _state()
    for p in ("OKUSDT", "THINUSDT", "NOSPOTUSDT", "HELDUSDT"):
        exh[(p, NOW - 2 * H)] = dict(status="TRACKING")
    rsi = {p: (NOW - 5 * 60_000, 75.0) for p in ("OKUSDT", "THINUSDT", "NOSPOTUSDT", "HELDUSDT")}
    vol = {"OKUSDT": (NOW - 60_000, 50e6), "THINUSDT": (NOW - 60_000, 5.7e6), "NOSPOTUSDT": (NOW - 60_000, 90e6),
           "HELDUSDT": (NOW - 60_000, 60e6)}
    spot = {"OKUSDT", "THINUSDT", "HELDUSDT"}
    rows = watching(_th(), flags, willy, exh, fbs, NOW, exh_rsi=rsi, exh_vol24=vol, spot_syms=spot, open_pairs={"HELDUSDT"})
    c = {r["pair"]: r["chips"][0] for r in rows if r["pair"] in rsi}
    f = {r["pair"]: r["folded"] for r in rows}
    assert c["OKUSDT"]["state"] == "hot" and c["OKUSDT"]["label"] == "EXH hot · DIST window" and f["OKUSDT"] is False
    assert c["THINUSDT"]["state"] == "hot_blocked" and "24 h volume $5.7M < $20M" in c["THINUSDT"]["label"] and f["THINUSDT"] is True
    assert c["NOSPOTUSDT"]["state"] == "hot_blocked" and "no Binance spot market" in c["NOSPOTUSDT"]["text"]
    assert c["HELDUSDT"]["state"] == "hot_blocked" and "already open" in c["HELDUSDT"]["text"]
    # a 0 volume (the ticker's missing-value placeholder) is unknown, not a block; within 5 % of the floor is not a block
    v2 = dict(vol, OKUSDT=(NOW - 60_000, 0.0), THINUSDT=(NOW - 60_000, 19.5e6))
    rows = watching(_th(), flags, willy, exh, fbs, NOW, exh_rsi=rsi, exh_vol24=v2, spot_syms=spot, open_pairs=set())
    st = {r["pair"]: r["chips"][0]["state"] for r in rows if r["pair"] in rsi}
    assert st["OKUSDT"] == "hot" and st["THINUSDT"] == "hot"
    # a WIDE-only coin is judged on the WIDE floor ($5M by default)
    exh2 = dict(exh); exh2[("WIDEHOTUSDT", NOW - 2 * H)] = dict(status="TRACKING", universe="WIDE")
    rows = watching(_th(exhaustion_wide_enabled=True), flags, willy, exh2, fbs, NOW, exh_rsi={"WIDEHOTUSDT": (NOW - 60_000, 75.0)},
                    exh_vol24={"WIDEHOTUSDT": (NOW - 60_000, 7e6)}, spot_syms={"WIDEHOTUSDT"}, open_pairs=set())
    assert [r for r in rows if r["pair"] == "WIDEHOTUSDT"][0]["chips"][0]["state"] == "hot"
    # EXH_EARLY_SPIKE (armed): a FRENZY spike 10 min ago → hot ✗ until 30 min after the spike
    exh3 = dict(exh); exh3[("FRESHUSDT", NOW - 10 * 60_000)] = dict(status="TRACKING")
    rows = watching(_th(exhaustion_early_spike_block_enabled=True), flags, willy, exh3, fbs, NOW,
                    exh_rsi={"FRESHUSDT": (NOW - 60_000, 80.0)}, exh_vol24={"FRESHUSDT": (NOW - 60_000, 60e6)},
                    spot_syms={"FRESHUSDT"}, open_pairs=set())
    fr = [r for r in rows if r["pair"] == "FRESHUSDT"][0]["chips"][0]
    if (NOW // 900_000 + 1) * 900_000 < NOW - 10 * 60_000 + 30 * 60_000:
        assert fr["state"] == "hot_blocked" and "EXH_EARLY_SPIKE" in fr["text"]
    # unknown inputs never block: no volume read / no spot list → judged on the RSI alone
    rows = watching(_th(), flags, willy, exh, fbs, NOW, exh_rsi=rsi, exh_vol24=None, spot_syms=None, open_pairs=None)
    assert all(r["chips"][0]["state"] == "hot" for r in rows if r["pair"] in rsi)
    eng = open(os.path.join(ROOT, "services", "trading_engine.py")).read()
    assert "_vl = self.__dict__.setdefault('_exh_vol24_last', {})" in eng                 # display-only stash, no read
    stream = open(os.path.join(ROOT, "live_terminal", "stream.py")).read()
    assert 'exh_vol24=getattr(_eng, "_exh_vol24_last", None)' in stream and "spot_syms=_spot_list(" in stream


def test_flatbase_signal_chip_carries_its_trigger_level_805():
    """💲 (DECISION_LOG 805) the Flatbase signal chip carries fb_level (the 4 h trigger) so the browser can show "now P (± %)"; the label is unchanged."""
    by = {r["pair"]: r for r in watching(_th(), *_state(), NOW)}
    c = by["UMAUSDT"]["chips"][0]
    assert c["fb_level"] > 0 and c["label"].endswith(f"{c['fb_level']:g}")
    assert "fb_level" not in by["API3USDT"]["chips"][0]                                     # the waiting chip has no trigger yet


def test_terminal_prices_endpoint_805(monkeypatch):
    """💲 (805) /api/terminal/prices: valid USDT symbols only, ≤ 12, deduplicated, unreadable coins left out, never raises."""
    import asyncio
    import main
    seen = []

    async def fake(pair):
        seen.append(pair)
        return None if pair == "BADUSDT" else 1.5
    monkeypatch.setattr(main, "_terminal_px", fake)
    out = asyncio.run(main.terminal_prices("gweiusdt, GWEIUSDT,BADUSDT,x;drop,FOO/BAR," + ",".join(f"C{i}USDT" for i in range(20))))
    assert out.get("GWEIUSDT") == 1.5 and "BADUSDT" not in out and len(seen) == main.TERMINAL_PX_MAX
    assert seen[0] == "GWEIUSDT" and seen.count("GWEIUSDT") == 1
    assert asyncio.run(main.terminal_prices("")) == {}


def test_live_terminal_js_flatbase_price_805():
    """💲 (805) the browser appends the price to a COPY of the chip (never grows the server's object) and fetches every 30 s."""
    import pathlib
    js = (pathlib.Path(__file__).resolve().parents[1] / "static" / "live_terminal.js").read_text()
    assert "/api/terminal/prices?pairs=" in js and "setInterval(_loadFbPrices, 30000)" in js
    assert "r.chips[i] = Object.assign({}, c," in js and "only the 4-hour candle CLOSE decides" in js
