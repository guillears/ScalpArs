"""🙈🌋🫂 DECISION_LOG 700 (header chips) + 🟢 699 (Total Portfolio Value colour) — the status field the funding chip reads, and the
dashboard wiring: chips of OFF sleeves hidden after they are painted, the two new chips with hovers, the NAV-vs-peak colour bands."""
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
UI = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()


def test_status_exposes_btc_settled_funding_from_the_cache():
    import services.trading_engine as TE
    e = TE.TradingEngine(); e.is_paper_mode = True
    assert e.get_status()["btc_funding"] is None                       # never read yet → None (no network in get_status)
    e._btc_fs_cache = (1_700_000_000_000, -0.0001, 1_699_990_000_000)  # (read ms, rate, settlement ms) — the DL 694 reader's cache
    bf = e.get_status()["btc_funding"]
    assert bf["rate"] == -0.0001 and bf["settled_at"] == 1_699_990_000_000 and bf["read_at"] == 1_700_000_000_000
    assert isinstance(bf["crowded_on"], bool) and bf["crowded_max"] == 0.0


def test_scan_start_keeps_the_funding_fresh():
    src = open(os.path.join(ROOT, "services", "trading_engine.py"), encoding="utf-8").read()
    i = src.index("async def scan_and_trade(self, db")
    body = src[i:src.index("async def _scan_and_trade_body", i)]
    assert "await self._market_crash_refresh()" in body and "await self._btc_settled_funding()" in body


def test_new_chips_markup_and_hovers():
    for cid in ("crash-chip", "btcfund-chip"):
        assert UI.count(f'id="{cid}"') == 1
        assert re.search(rf'id="{cid}"[^>]*data-tip="', UI)
    assert "data.market_crash" in UI and "data.btc_funding" in UI
    for leg in ("_ck(r.c_speed)", "_ck(r.c_pressure)", "_ck(r.c_bear)", "_ck(r.c_panic)", "_ck(r.c_broad)"):
        assert leg in UI                                               # the crash hover reads the engine's real reading keys
    assert "btc_off24_pct" in UI and "eth_off24_pct" in UI and "vol_ratio" in UI


def test_off_sleeve_chips_hidden_after_paint():
    hide = UI.index("[['bullrun-chip', _bullOff], ['bearrun-chip', _bearOff], ['surge-chip', _surgeOff]]")
    for paint in ("_brChip.className =", "_beChip.className =", "_sgChip.className ="):
        assert UI.rindex(paint, 0, hide) < hide                        # every chip paint (which resets className) runs BEFORE the hide


def test_portfolio_colour_bands_and_hover():
    assert "const PF_GREEN_PCT = 5, PF_RED_PCT = 15;" in UI
    i = UI.index("window._paintPortfolioColor = function ()")
    assert "el.dataset.tip" in UI[i:UI.index("async function loadInvestors()", i)]     # the bands themselves: tests/test_portfolio_colour_813.py
    assert "window._navNow = data.nav_per_share; window._navHwm = data.nav_high_water;" in UI
    assert re.search(r'id="total-portfolio"[^>]*data-tip="', UI)
