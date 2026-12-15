"""Trade Outcome Distribution ranges (2026-12-15): (lo, hi] edges, every trade in exactly one range, avg % / $ per range."""
from services.outcome_distribution import OUTCOME_RANGES, build


def test_ranges_cover_the_line_without_gaps():
    edges = [(lo, hi) for _, lo, hi in OUTCOME_RANGES]
    assert edges[0][1] == float("inf") and edges[-1][0] == float("-inf")
    for (lo_a, _), (_, hi_b) in zip(edges, edges[1:]):
        assert lo_a == hi_b                     # contiguous, descending


def test_edges_and_averages():
    rows = [(8.0, 80), (8.01, 81), (5.0, 50), (0.0, 0), (None, None), (-2.0, -20), (-8.0, -80), (-6.0, -60), (-12.7, -400), (6.3, 290), (6.1, 280)]
    out = {r["range"]: r for r in build(rows)}
    assert sum(r["count"] for r in out.values()) == len(rows)
    assert out["> +8%"]["count"] == 1 and out["+5% to +8%"]["count"] == 3     # 8.0 is (5, 8]
    assert out["+2% to +5%"]["count"] == 1                                      # 5.0 is (2, 5]
    assert out["-2% to 0%"]["count"] == 2                                       # 0 and None → 0
    assert out["-5% to -2%"]["count"] == 1 and out["-8% to -5%"]["count"] == 1 and out["< -8%"]["count"] == 2   # -8.0 is (-inf, -8]
    r = out["+5% to +8%"]
    assert r["avg_pnl_pct"] == round((8.0 + 6.3 + 6.1) / 3, 2) and r["avg_pnl_usd"] == round((80 + 290 + 280) / 3, 2)
    e = out["0% to +2%"]
    assert e["count"] == 0 and e["avg_pnl_pct"] == 0 and e["avg_pnl_usd"] == 0


def test_nan_pct_counts_as_zero():
    out = {r["range"]: r for r in build([(float("nan"), 5.0), (1.0, 10.0)])}
    assert sum(r["count"] for r in out.values()) == 2 and out["-2% to 0%"]["count"] == 1
