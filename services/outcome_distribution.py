"""📊 Trade Outcome Distribution (dashboard + both text exports) — closed trades grouped by booked P&L %.

Ranges (2026-12-15, operator: "update this table ranges, they fitted old trades"): symmetric, set where today's exits land —
TPs +5 … +10 % (EXH 7, HT +6, FB +5, DIST ≤ 10), stops −4 … −6 % (ATR-capped) and −10 % (Flatbase / Encore). The old ±0.15 … 1 % scalping
ranges put 165 of B30's 169 trades in the two outer rows. Each range is (lo, hi]: a trade at exactly +5.00 % is in "+2% to +5%"; 0 % is in
"-2% to 0%". Pure, no I/O."""
from typing import Dict, Iterable, List, Optional, Tuple

INF = float("inf")
# (label, lo, hi) — lo < pct ≤ hi
OUTCOME_RANGES: Tuple[Tuple[str, float, float], ...] = (
    ("> +8%", 8.0, INF),
    ("+5% to +8%", 5.0, 8.0),
    ("+2% to +5%", 2.0, 5.0),
    ("0% to +2%", 0.0, 2.0),
    ("-2% to 0%", -2.0, 0.0),
    ("-5% to -2%", -5.0, -2.0),
    ("-8% to -5%", -8.0, -5.0),
    ("< -8%", -INF, -8.0),
)


def build(rows: Iterable[Tuple[Optional[float], Optional[float]]]) -> List[Dict]:
    """rows = (pnl_percentage, pnl_usd) per closed trade (None / NaN % → 0). → one dict per range:
    range · count · avg_pnl_usd · avg_pnl_pct (simple mean of the trades' booked %, comparable across batches)."""
    acc = [[0, 0.0, 0.0] for _ in OUTCOME_RANGES]
    for pct, usd in rows:
        p = float(pct or 0.0)
        if p != p:              # NaN → 0 (as None), so the counts always add up to N
            p = 0.0
        for i, (_, lo, hi) in enumerate(OUTCOME_RANGES):
            if lo < p <= hi:
                a = acc[i]
                a[0] += 1
                a[1] += float(usd or 0.0)
                a[2] += p
                break
    return [dict(range=lab, count=n, avg_pnl_usd=round(s / n, 2) if n else 0, avg_pnl_pct=round(sp / n, 2) if n else 0)
            for (lab, _, _), (n, s, sp) in zip(OUTCOME_RANGES, acc)]
