"""📦 DECISION_LOG 811 / 873 — B28 (PAPER 2026-11-18 → 12-22) and B29 (LIVE 2026-12-22 → 12-31) in the master: every bot fill comes from
reports/B28_ / B29_TODAY_STACK_CF.csv, once, at the size of 2026-12-31."""
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = ["opened_at", "pair", "direction"]
B = .24375


def _csv(p):
    d = pd.read_csv(os.path.join(ROOT, "reports", p), low_memory=False)
    d["opened_at"] = d.opened_at.astype(str).str[:19]
    return d


def test_b28_master_rows_match_the_per_fill_file():
    m = _csv("MASTER_POOL_stacked.csv")
    m = m[m.era == "B28"]
    c = _csv("B28_TODAY_STACK_CF.csv")
    arch = glob.glob(os.path.join(ROOT, "reports", "BASELINE28_*_orders.csv"))
    assert len(arch) == 1 and len(_csv(os.path.basename(arch[0]))) == len(c) == len(m) == 205
    assert not c.duplicated(KEY).any() and not m.duplicated(KEY).any()
    j = m.merge(c, on=KEY, validate="1:1")
    assert len(j) == 205 and (j.stack_keep.astype(bool) == j.keep.astype(bool)).all() and not j.is_probe.astype(bool).any()
    assert np.allclose(j.pnl_percentage, j.booked_pct, atol=1e-5)
    k = j[j.keep.astype(bool)]
    assert len(k) == 130 and np.allclose(k.stack_pct, k.today_pct)
    assert np.allclose(k.stack_pnl, k.today_pct / 100 * k.notional_value * k.size_factor, atol=.011)
    assert j[~j.keep.astype(bool)].stack_pct.isna().all() and (j[~j.keep.astype(bool)].stack_pnl == 0).all()
    assert j[~j.keep.astype(bool)].reason.notna().all()


def test_b28_sizes_and_switched_off_sleeves():
    c = _csv("B28_TODAY_STACK_CF.csv")
    size = dict(FRENZY_WILLY_HT=(.75, 8), FRENZY_WILLY=(.75, 5), EXHAUSTION_SHORT=(.5, 5), DISTRIBUTION_SHORT=(.5, 5), ENCORE_LONG=(.5, 5),
                FLATBASE_SHORT=(.2, 1), NOSPOT_SHORT=(.2, 5))      # sizes on 2026-12-31, frozen with the file
    assert set(c.entry_strategy) == set(size)
    for s, (inv, lev) in size.items():
        assert np.allclose(c[c.entry_strategy == s].acct_x, inv * lev * B, atol=1e-5), s
    assert set(c[~c.sleeve_on.astype(bool)].entry_strategy) == {"FLATBASE_SHORT", "NOSPOT_SHORT"}
    on = c[c.keep.astype(bool) & c.sleeve_on.astype(bool)]
    assert len(on) == 102
    # settled funding is in the re-priced walks (BARD 12-16 paid 6.6 % and ends a loser), never added twice to a booked fill
    bard = on[(on.pair == "BARDUSDT") & on.opened_at.str.startswith("2026-12-16")].iloc[0]
    assert bard.funding_pct < -6 and bard.today_pct < 0
    assert (c[c.source == "booked"].funding_pct == 0).all()


def test_b29_master_rows_match_the_per_fill_file():
    m = _csv("MASTER_POOL_stacked.csv")
    m = m[m.era == "B29"]
    c = _csv("B29_TODAY_STACK_CF.csv")
    man = m.entry_strategy == "MANUAL"
    assert len(m) == 59 and man.sum() == 20 and len(c) == 39 and not m.duplicated(KEY).any() and not c.duplicated(KEY).any()
    assert not m[man].stack_keep.astype(bool).any() and (m[man].stack_pnl == 0).all()      # the operator's own trades never count for a sleeve
    j = m[~man].merge(c, on=KEY, validate="1:1")
    assert len(j) == 39 and (j.stack_keep.astype(bool) == j.keep.astype(bool)).all() and not j.is_probe.astype(bool).any()
    k = j[j.keep.astype(bool)]
    assert len(k) == 34 and np.allclose(k.stack_pct, k.today_pct)
    assert np.allclose(k.stack_pnl, k.today_pct / 100 * k.notional_value * k.size_factor, atol=.011)


def test_every_today_rule_is_applied_once():
    r = _csv("TODAY_RULES_2026-12-31.csv")
    assert not r.duplicated(["opened_at", "pair", "entry_strategy"]).any() and set(r.action) == {"BLOCK", "REPRICE"} and set(r.era) == {"B28", "B29", "OLD"}
    for era in ("B28", "B29"):
        j = r[r.era == era].merge(_csv(f"{era}_TODAY_STACK_CF.csv"), on=["opened_at", "pair", "entry_strategy"], how="left", validate="1:1")
        b = j.action == "BLOCK"
        assert j.keep.notna().all() and not j[b].keep.astype(bool).any() and j[~b].keep.astype(bool).all()
        assert np.allclose(j[~b].today_pct, j[~b].pct)
