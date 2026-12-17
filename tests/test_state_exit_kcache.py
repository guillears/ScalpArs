"""Research 1m cache (scripts/STATE_EXIT_2026-11-21_common): a recent partial / empty day is never treated as final (12-16 fix)."""
import importlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
C = importlib.import_module("STATE_EXIT_2026-11-21_common")
DAY, MIN = C.DAY, C.MIN


def _day_ms(ds):
    return int(pd.Timestamp(ds).value // 10**6)


def _save(f, ts):
    np.savez_compressed(f, t=np.asarray(ts, "int64"))


def test_old_day_is_final_even_when_empty_or_partial(tmp_path):
    ds, now = "2026-11-01", _day_ms("2026-12-16") + 12 * 3_600_000
    f = str(tmp_path / "a.npz")
    _save(f, [])
    assert C.kday_complete(f, ds, now)                                  # old empty, written after the day = no data that day (final)
    _save(f, [_day_ms(ds), _day_ms(ds) + 60 * MIN])
    assert C.kday_complete(f, ds, now)                                  # old partial written later = listing / delisting day (final)


def test_old_partial_written_during_its_day_is_refetched(tmp_path):
    """deep review: a recent partial that aged past RECENT without a re-run must not lock in."""
    ds, now = "2026-11-01", _day_ms("2026-12-16")
    f = str(tmp_path / "d.npz")
    _save(f, np.arange(_day_ms(ds), _day_ms(ds) + 14 * 3_600_000, MIN))
    w = (_day_ms(ds) + 14 * 3_600_000) / 1000                           # written at 14:00 of its own day
    os.utime(f, (w, w))
    assert not C.kday_complete(f, ds, now)
    w2 = (_day_ms(ds) + 2 * DAY) / 1000                                 # the same rows written 2 days later = a complete read
    os.utime(f, (w2, w2))
    assert C.kday_complete(f, ds, now)


def test_recent_day_final_only_when_it_reaches_2359(tmp_path):
    ds = "2026-12-16"; t0 = _day_ms(ds); now = t0 + DAY + 3_600_000
    f = str(tmp_path / "b.npz")
    assert not C.kday_complete(f, ds, now)                              # missing
    _save(f, [])
    assert not C.kday_complete(f, ds, now)                              # recent empty → re-fetch
    _save(f, np.arange(t0, t0 + 14 * 3_600_000, MIN))                    # ends 13:59 (the OUSDT 12-16 case)
    assert not C.kday_complete(f, ds, now)
    _save(f, np.arange(t0, t0 + DAY, MIN))                               # full day, last bar 23:59
    assert C.kday_complete(f, ds, now)


def test_future_or_today_day_never_final(tmp_path):
    ds = "2026-12-17"; now = _day_ms("2026-12-16") + 20 * 3_600_000
    f = str(tmp_path / "c.npz")
    _save(f, [])
    assert not C.kday_complete(f, ds, now)
