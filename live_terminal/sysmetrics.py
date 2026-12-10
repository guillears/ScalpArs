"""Real process numbers for the Live Terminal's top row (DECISION_LOG 706) — replaces the random "theatre" values.

cpu_pct  — this bot process's CPU use between two heartbeats: Δ process CPU time ÷ Δ wall time × 100 (stdlib time.process_time;
           > 100 only if several threads run at once). None on the first call.
mem_mb   — this process's resident memory now (Linux /proc/self/statm × page size; elsewhere the PEAK from resource.getrusage, flagged).
bn_weight — Binance's IP-wide X-MBX-USED-WEIGHT-1M from the bot's own last answers (binance_service.ip_used_weight_1m, headers
           < 60 s old only) — the counter Binance bans the IP on; None when no client answered in the last minute.
Pure stdlib, no network, never raises; ~µs per call (runs inside the 3 s heartbeat)."""
from __future__ import annotations

import os
import sys
import time
from typing import Dict, Optional

BN_WEIGHT_LIMIT = 2400          # Binance USDⓈ-M futures REQUEST_WEIGHT per minute per IP
_last: Dict[str, float] = {}


def _mem_mb() -> tuple:
    try:
        with open("/proc/self/statm") as f:
            rss_pages = int(f.read().split()[1])
        return round(rss_pages * os.sysconf("SC_PAGE_SIZE") / 1_048_576, 1), False
    except Exception:
        try:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss       # bytes on macOS, KB on Linux
            return round(peak / (1_048_576 if sys.platform == "darwin" else 1024), 1), True
        except Exception:
            return None, False


def _cpu_pct(now_wall: float, now_cpu: float) -> Optional[float]:
    pw, pc = _last.get("wall"), _last.get("cpu")
    _last["wall"], _last["cpu"] = now_wall, now_cpu
    if pw is None or now_wall - pw <= 0.2:
        return None
    return round(max(0.0, (now_cpu - pc) / (now_wall - pw) * 100.0), 1)


def snapshot(bn_weight: Optional[int] = None) -> Dict:
    out: Dict = {"cpu_pct": None, "mem_mb": None, "mem_is_peak": False, "bn_weight": None, "bn_limit": BN_WEIGHT_LIMIT}
    try:
        out["cpu_pct"] = _cpu_pct(time.monotonic(), time.process_time())
    except Exception:
        pass
    try:
        out["mem_mb"], out["mem_is_peak"] = _mem_mb()
    except Exception:
        pass
    try:
        out["bn_weight"] = int(bn_weight) if bn_weight is not None else None
    except (TypeError, ValueError):
        pass
    return out
