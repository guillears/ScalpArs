"""🫗 DL 689 — ENCORE_LONG buyers-fade exit: the pure rule (= the DL 677 study cell cvd_div@30), the exit flag, the 15m pass wiring, the scout gate, config / UI parity."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests"), os.path.join(ROOT, "scripts")]
from services import encore as X  # noqa: E402

MIN = 60_000
T_END = 1_796_400_000_000 // (15 * MIN) * (15 * MIN)     # a 15m close


class TH:
    def __init__(self, **kw):
        self.__dict__.update({X.FIELDS[k]: v for k, v in X.DEFAULTS.items()})
        self.__dict__.update(kw)


def bars(n=800, top=140.0, buy_prev=600.0, buy_last=500.0, flat_tail=0, qv=1000.0, gap_at=None):
    """n closed 1m bars ending at T_END; price rises 100 → top (the high of each bar = its close), the last `flat_tail` bars sit 1 % under the top.
    quote volume qv per bar; taker-buy quote buy_prev in the 4 h before the last 4 h, buy_last in the last 4 h (net = 2 × buy − qv)."""
    out = []
    for i in range(n):
        t = T_END - (n - i) * MIN
        if gap_at is not None and i == gap_at:
            continue
        k = min(i, n - 1 - flat_tail) / (n - 1 - flat_tail)
        c = 100.0 + (top - 100.0) * k
        if flat_tail and i >= n - flat_tail:
            c = top * 0.99
        tb = buy_last if i >= n - 240 else (buy_prev if i >= n - 480 else qv / 2)
        out.append([t, c, c, c * 0.999, c, 1.0, t + MIN - 1, qv, 1, 0.0, tb])
    return out


T0 = T_END - 800 * MIN                                     # the entry minute = the first bar


def test_fires_on_the_study_shape():
    ok, d = X.buyers_fade(bars(), T_END, 100.0, T0, TH())
    assert ok and d["new_high"] and d["up12"] and d["gain"] == pytest.approx(40.0, abs=0.1)
    assert d["prev4h"] == pytest.approx(240 * 200.0) and d["net4h"] == pytest.approx(0.0)


@pytest.mark.parametrize("kw, th, why", [
    (dict(top=125.0), {}, "gain below +30"),
    (dict(buy_last=600.0), {}, "buyers stayed"),
    (dict(buy_prev=400.0), {}, "the 4 h before was not net buying"),
    (dict(flat_tail=20), {}, "no new high in the last 15 bars"),
    ({}, dict(encore_fade_exit_min_gain_pct=0.0), "off"),
    ({}, dict(encore_fade_exit_min_gain_pct=50.0), "a higher arm level"),
])
def test_does_not_fire(kw, th, why):
    assert X.buyers_fade(bars(**kw), T_END, 100.0, T0, TH(**th))[0] is False, why


def test_fails_closed_on_unreadable_data():
    th = TH()
    assert X.buyers_fade(bars()[-700:], T_END, 100.0, T_END - 700 * MIN, th) == (False, None)       # < 721 bars
    assert X.buyers_fade(bars()[100:], T_END, 100.0, T0, th) == (False, None)                        # entry older than the bars (the best before them is unknown)
    assert X.buyers_fade(bars(gap_at=400), T_END, 100.0, T0, th) == (False, None)                    # a missing minute
    assert X.buyers_fade(bars(), T_END + MIN, 100.0, T0, th) == (False, None)                        # the last bar must close at T
    assert X.buyers_fade(bars(), T_END, 100.0, T_END - 20 * MIN, th) == (False, None)                # held < 30 min
    assert X.buyers_fade(None, T_END, 100.0, T0, th) == (False, None) and X.buyers_fade(bars(), T_END, None, T0, th) == (False, None)


def test_a_retest_of_an_old_high_is_not_a_new_high():
    """(689 parity bug) the entry is inside the bars; the old high stays the high → a retest just under it never fires."""
    b = bars(n=900)
    for r in b[100:110]:
        r[2] = 150.0                                                                          # an older, higher high
    ok, d = X.buyers_fade(b, T_END, 100.0, T_END - 900 * MIN, TH())
    assert ok is False and d["new_high"] is False and d["gain"] == pytest.approx(50.0, abs=0.1)


def test_exit_flag_and_arming():
    th = TH()
    assert X.encore_exit_for(100.0, 140.0, 1.0, 0.05, 39.9, 40.0, 600, th, atr=1.0, oi_exit=X.R_FADE)[:2] == (True, "ENCORE_FADE")
    assert X.encore_exit_for(100.0, 140.0, 1.0, 0.05, 39.9, 40.0, 600, th, atr=1.0, oi_exit=True)[:2] == (True, "ENCORE_OI")
    assert X.encore_exit_for(100.0, 140.0, 1.0, 0.05, 39.9, 40.0, 600, th, atr=1.0, oi_exit=False)[0] is False
    assert X.fade_armed(100.0, 1.0, 0.05, 29.0, 0.00045, th) and not X.fade_armed(100.0, 1.0, 0.05, 20.0, 0.00045, th)
    assert not X.fade_armed(100.0, 1.0, 0.05, 90.0, 0.00045, TH(encore_fade_exit_min_gain_pct=0.0))


def test_engine_flag_name():
    import services.trading_engine as TE
    e = TE.TradingEngine.__new__(TE.TradingEngine)
    e.__dict__["_encore_mem"] = {7: dict(atr=2.0, fade=True, oi=True), 8: dict(atr=2.0, oi=True), 9: dict(atr=2.0)}
    assert e.encore_rt(7) == (2.0, "ENCORE_FADE") and e.encore_rt(8) == (2.0, "ENCORE_OI") and e.encore_rt(9) == (2.0, False)


def test_the_15m_pass_arms_the_fade_exit(monkeypatch):
    import test_encore_long_677 as H

    class NetFade(H.Net):
        async def klines(self, pair, iv, limit, end_ms=None, spot=False):
            self.calls.append((iv, limit))
            if iv != '1m':
                return await super().klines(pair, iv, limit, end_ms, spot)
            e, n = end_ms + 1, 900
            out = []
            for i in range(n):                                                               # 100 → 140 into the close, buyers fading in the last 4 h
                t = e - (n - i) * MIN
                c = 100.0 + 40.0 * i / (n - 1)
                tb = 500.0 if i >= n - 240 else (600.0 if i >= n - 480 else 500.0)
                out.append([t, str(c), str(c), str(c * 0.999), str(c), "1", t + MIN - 1, "1000", 1, "0", str(tb)])
            return [r for r in out if r[0] <= end_ms][-limit:]

    T = H.T0 // (15 * MIN) * (15 * MIN)
    o = H.ht(T - 10 * H.HR, entry_strategy="ENCORE_LONG", encore_atr1h=9.0, peak_pnl=38.0, entry_price=100.0)
    e, _, od, _, _ = H.run_pass(monkeypatch, [], NetFade(H.path), T, orders=[o], th_kw=dict(encore_long_enabled=False))   # upkeep runs with the sleeve off
    assert e.encore_rt(od[0].id)[1] == "ENCORE_FADE"
    e, _, od, _, _ = H.run_pass(pytest.MonkeyPatch(), [], NetFade(H.path), T, orders=[o], th_kw=dict(encore_fade_exit_min_gain_pct=0.0))
    assert e.encore_rt(od[0].id)[1] is False                                                   # switched off → never fires


def test_scout_fade_gate():
    import scout_encore_long_677 as S
    assert S.fade_gate([])[0] == "COLLECTING" and S.fade_gate([5.0, None])[0] == "COLLECTING"
    assert S.fade_gate([5.0, -2.0, 1.0, 3.0, -1.0])[0] == "KEEP" and S.fade_gate([5.0, -9.0, 1.0, 1.0, 1.0])[0] == "REVIEW"
    assert S.fade_gate([10.0, -31.0])[0] == "REVIEW"


def test_config_ui_exports_parity():
    import config
    assert config.SignalThresholds().encore_fade_exit_min_gain_pct == 30.0
    js = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert js["encore_fade_exit_min_gain_pct"] == 30.0
    html = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
    assert html.count('id="config-enc-fade-gain"') == 1 and "['config-enc-fade-gain', 'encore_fade_exit_min_gain_pct', 30.0]" in html
    assert html.count("🫗 buyers-fade exit (DL 689)") == 1 and "🫗 fade ${" in html and "Buyers-fade sale possible from +${_enFadeG}%" in html   # 💬 DL 796: the open-orders hover names the fade arm
    main = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
    assert "fade from +%g %% / " in main
    errs = X.encore_config_errors(TH(encore_fade_exit_min_gain_pct=5.0))
    assert any("encore_fade_exit_min_gain_pct" in e for e in errs) and not any("fade" in e for e in X.encore_config_errors(TH(encore_fade_exit_min_gain_pct=0.0)))


def test_held_counts_from_the_entry_minute():
    """(689 deep) a fill 3 s after a 15m close is eligible 30 min after that minute, as the study (x ≥ 29 from the entry bar)."""
    t_fill = T0 + 3_000
    b = bars()
    T = T0 + 30 * MIN
    rows = [r for r in b if r[0] + MIN <= T]
    assert X.buyers_fade(rows, T, 100.0, t_fill, TH()) == X.buyers_fade(rows, T, 100.0, T0, TH())


def test_fade_gate_waits_for_the_first_five_in_order():
    import scout_encore_long_677 as S
    assert S.fade_gate([None, 1.0, 1.0, 1.0, 1.0, 1.0])[0] == "COLLECTING"
    assert S.fade_gate([1.0, 1.0, 1.0, 1.0, 1.0, None])[0] == "KEEP"


def test_fade_vs_trail_is_like_for_like():
    import pandas as pd
    import scout_encore_long_677 as S
    t = S.ERA_689_MS // MIN * MIN
    hr = 3_600_000

    def path(p, a, z):                                                   # 100 flat 16 h, then +60 % in 10 h, then back to 100: the trail sells low, the fade at +50
        out = []
        for x in range(a, z, MIN):
            k = (x - t) / hr
            c = 100.0 if k < 0 else (100.0 + 6.0 * k if k < 10 else max(100.0, 160.0 - 6.0 * (k - 10)))
            out.append([x, c, c * 1.002, c * 0.998, c, 1.0])
        return out
    f = pd.DataFrame([dict(pair="A", o=pd.Timestamp(t, unit="ms"), closed_at=pd.Timestamp(t + int(8.33 * hr), unit="ms"), pnl_percentage=49.0)])
    d = S.fade_vs_trail(f, t + 7 * 24 * hr, bars_fn=path)
    assert d[0] is not None and d[0] > 0
    assert S.fade_vs_trail(f, t + 2 * 24 * hr, bars_fn=path) == [None]          # the trail's 5-day path is not finished yet
