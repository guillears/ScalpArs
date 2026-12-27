"""SCALPARS regression suite (Sep-7, operator-directed).

Scope: the SILENT-MATH money cores — the bug class every incident and review
finding in this project shares (code that runs clean but computes the wrong
number). Pure functions are tested directly; endpoint/DB logic runs against an
in-memory SQLite with the REAL models and monkeypatched exchange calls.

Run: venv/bin/pytest tests/ -q      (no network, no real DB, ~seconds)
Rule: green suite required before every commit (alongside compile + JS checks).
"""
import asyncio
import sys, os
os.environ.setdefault("SCALPARS_JOURNAL_OFF", "1")   # 📓 Sep-30: tests never write the local decision journal (journal tests opt back in)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

import models


@pytest_asyncio.fixture
async def db():
    """Fresh in-memory DB with the real schema per test."""
    eng = create_async_engine("sqlite+aiosqlite://", future=True)
    async with eng.begin() as conn:
        await conn.run_sync(models.Base.metadata.create_all)
    Session = async_sessionmaker(eng, expire_on_commit=False)
    async with Session() as session:
        yield session
    await eng.dispose()



@pytest.fixture(autouse=True)
def _fresh_process_locks(monkeypatch):
    """🔒 (DECISION_LOG 340 review) every process-wide asyncio.Lock gets a FRESH instance per test. Python ≥ 3.10 binds a Lock to the event
    loop of its first CONTENDED acquire; tests run many asyncio.run() loops in one process, so a lock contended in one test (e.g. concurrent
    background inserts through database.locked_commit) raised "bound to a different event loop" in the next — an order-dependent leak.
    Names imported by value elsewhere (main._cache_lock) are replaced alongside their source."""
    import database as _db
    import services.trading_engine as _te
    monkeypatch.setattr(_db, "db_write_lock", asyncio.Lock())
    _cl = asyncio.Lock()
    monkeypatch.setattr(_te, "_cache_lock", _cl)
    monkeypatch.setattr(_te, "_close_lock", asyncio.Lock())
    _m = sys.modules.get("main")
    if _m is not None:
        if hasattr(_m, "_cache_lock"):
            monkeypatch.setattr(_m, "_cache_lock", _cl)
        for _n in ("_scan_lock", "_investor_lock", "_live_px_lock", "_PAPER_BOOK_LOCK"):
            if isinstance(getattr(_m, _n, None), asyncio.Lock):
                monkeypatch.setattr(_m, _n, asyncio.Lock())
    from services import mcap_service as _mcs
    if getattr(_mcs, "_save_lock", None) is not None:
        monkeypatch.setattr(_mcs, "_save_lock", None)


@pytest.fixture(autouse=True)
def _momentum_entries_on(monkeypatch):
    """⛔ (DECISION_LOG 578) trading_config.json switches new MOMENTUM entries OFF for the FLATBASE + EXHAUSTION paper run. The suite pins the
    open-path MECHANICS (sizing, cells, holds, guards), so every test starts with both switches ON; the switch tests turn them off themselves
    (tests/test_exhaustion_short.py)."""
    import config as _cfg
    for _k in ("momentum_long_entries_enabled", "momentum_short_entries_enabled"):
        monkeypatch.setattr(_cfg.trading_config.thresholds, _k, True, raising=False)


@pytest.fixture(autouse=True)
def _market_crash_guard_off(monkeypatch):
    """🌋 (DECISION_LOG 693) the MARKET_CRASH long guard reads BTC / ETH candles from Binance. The suite pins each sleeve's own open-path mechanics, so every test
    starts with the guard OFF (no network, no MARKET_CRASH_UNREAD count); tests/test_market_crash_693.py switches it on itself."""
    import config as _cfg
    monkeypatch.setattr(_cfg.trading_config.thresholds, "market_crash_guard_enabled", False, raising=False)


@pytest.fixture(autouse=True)
def _nospot_off_no_network(monkeypatch):
    """🚫🔭 (DECISION_LOG 727) NOSPOT_SHORT judges EXH's EXH_NO_SPOT signals (trading_config.json has it ON): every test starts with it OFF, so the
    EXHAUSTION suites keep pinning EXH's own path (refused before any kline read), and its crowd read never reaches Binance (None = unreadable →
    NOSPOT_NO_DATA). tests/test_nospot_short_727.py switches it on and stubs the read itself."""
    import config as _cfg
    from services import binance_service as _bs
    monkeypatch.setattr(_cfg.trading_config.thresholds, "nospot_short_enabled", False, raising=False)

    async def _none(*a, **k):
        return None
    monkeypatch.setattr(_bs.binance_service, "fetch_exh_global_ls_ratio", _none, raising=False)


@pytest.fixture(autouse=True)
def _btc_funding_not_crowded(monkeypatch):
    """🫂 (DECISION_LOG 694) EXH_CROWDED_SHORTS reads BTC's settled funding from Binance: every test sees +0.0001 (not crowded, no network);
    tests/test_exh_crowded_694.py stubs its own values and drives the real reader (_btc_settled_funding_read)."""
    import services.trading_engine as _te

    async def _fs(self):
        return 0.0001
    monkeypatch.setattr(_te.TradingEngine, "_btc_settled_funding", _fs)


@pytest.fixture(autouse=True)
def _no_burst_network(monkeypatch):
    """💥 (DECISION_LOG 619) the WILLY_HT_BURST_REJECTION 1m read never reaches Binance in tests (an unread read = fail-open, as live);
    tests/test_willy_ht_burst_rejection_619.py stubs it with bars where it needs them."""
    from services import binance_service as _bs

    async def _none(*a, **k):
        return None
    monkeypatch.setattr(_bs.binance_service, "get_klines_1m_recent", _none, raising=False)
    # 🫧 (DECISION_LOG 804) the WILLY_HT_PREMIUM_GAP premium read too (None = unreadable → fail-open); tests/test_ht_premium_gap_804.py stubs values
    monkeypatch.setattr(_bs.binance_service, "get_premium_5m_closed", _none, raising=False)
    # 🌫 (DECISION_LOG 850) the WILLY_HT_FLAT_QUIET 1h reads too; tests/test_ht_flat_quiet_850.py stubs values
    monkeypatch.setattr(_bs.binance_service, "get_klines_1h_burst", _none, raising=False)


@pytest.fixture(autouse=True)
def _no_orderbook_network(monkeypatch):
    """📖 Oct-3: manual opens read the order book (research stamp) — never the network in tests."""
    from services import binance_service as _bs

    async def _none(*a, **k):
        return None
    monkeypatch.setattr(_bs.binance_service, "fetch_orderbook_depth", _none, raising=False)


@pytest.fixture(autouse=True)
def _no_display_price_network(monkeypatch):
    """💹 Oct-7 (DECISION_LOG 245): /api/pairs' live display price never reaches the network in tests (and no real map stays cached)."""
    from services import binance_service as _bs

    async def _none(*a, **k):
        return None
    monkeypatch.setattr(_bs.binance_service, "fetch_all_prices", _none)
    _m = sys.modules.get("main")
    if _m is not None and hasattr(_m, "_live_px"):
        _m._live_px.update(t=0.0, px={})
        _m._live_px["try"] = 0.0


@pytest.fixture(autouse=True)
def _willy_hold_free(request, monkeypatch):
    """🔒 Oct-8 (DECISION_LOG 251): the FRENZY_WILLY global hold reads the open-orders cache + the DB and REFUSES when it cannot (fail-closed).
    Older tests drive the open paths with STUB db objects that cannot answer that read — for those (and for db=None, which would reach the
    real AsyncSessionLocal) the hold reads 'no WILLY open'. A real SQLAlchemy AsyncSession (in-memory SQLite) always gets the REAL check, and
    tests marked @pytest.mark.willy_hold get the real check whatever the db (tests/test_frenzy_willy.py)."""
    import services.trading_engine as _te
    if request.node.get_closest_marker("willy_hold"):
        # 🔓 (DECISION_LOG 340) the hold's own tests pin the switch ON (trading_config.json runs it OFF since 2026-10-21); a test that
        # checks the OFF path monkeypatches _willy_global_hold_on / frenzy_willy_global_hold itself
        monkeypatch.setattr(_te.TradingEngine, "_willy_global_hold_on", lambda self: True)
        return
    from sqlalchemy.ext.asyncio import AsyncSession as _AS
    _real = _te.TradingEngine._willy_hold_state

    async def _narrow(self, db=None):
        if isinstance(db, _AS):
            return await _real(self, db)
        return False, None, None, None
    monkeypatch.setattr(_te.TradingEngine, "_willy_hold_state", _narrow)


@pytest.fixture(autouse=True)
def _mcap_isolated(request, monkeypatch, tmp_path):
    """🗄 Oct-8: services.mcap_service never fetches from the network or writes the real mcap_cache.json (repo dir / /opt/scalpars-data) in a
    test — the persist path is ALWAYS a per-test tmp file; request_pair / ensure_refresh / fetch_pair_now (cache-only) are no-ops unless the test is @pytest.mark.mcap_real."""
    from services import mcap_service as _mcs
    _p = str(tmp_path / "mcap_cache.json")
    monkeypatch.setattr(_mcs, "_path", lambda: _p)
    if request.node.get_closest_marker("mcap_real"):
        return
    monkeypatch.setattr(_mcs, "request_pair", lambda pair: False)
    monkeypatch.setattr(_mcs, "ensure_refresh", lambda pairs: None)

    async def _no_fetch(pair, timeout_s=20.0):   # 🏷 (311) the post-fill one-pair backfill never touches the network in a test
        return _mcs.get(pair)
    monkeypatch.setattr(_mcs, "fetch_pair_now", _no_fetch)


@pytest.fixture(autouse=True)
def _export_archive_isolated(tmp_path_factory, monkeypatch):
    """🗄 (DECISION_LOG 409 review) no test reads or writes the real exports_archive/: the archive and its Downloads trigger point at an empty
    temp dir, so a test globbing the real ~/Downloads sees exactly the pre-409 behaviour (Downloads only). Archive tests set their own."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import export_glob as _EG
    d = tmp_path_factory.mktemp("export_archive")
    monkeypatch.setattr(_EG, "DOWNLOADS", str(d / "downloads"))
    monkeypatch.setattr(_EG, "ARCHIVE_DIR", str(d / "archive"))
    # 🧹 (DECISION_LOG 463) no test ever moves a file into the real Trash, and the Downloads tidy stays off unless a test asks for it
    monkeypatch.setattr(_EG, "TRASH", str(d / "trash"))
    monkeypatch.setattr(_EG, "KEEP_DAYS", 10 ** 6)
