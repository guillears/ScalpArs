#!/usr/bin/env python3
"""ENCORE_CRASH 2026-12-09 — step 1: rebuild the ENCORE re-buy files (enc_DEV_B / enc_OOS_B) by running the ORIGINAL builder
scripts/ENCORE_OOS_2026-12-01.py main() unchanged, into reports/ENCORE_CRASH_2026-12-09_data/. The shared 1m / funding caches of
reports/STATE_EXIT_2026-11-21_data are READ; anything missing is fetched into our own data folder (the shared cache is never written).
Research only. Usage: venv/bin/python -I -B scripts/ENCORE_CRASH_2026-12-09_build.py [DEV,OOS]"""
import importlib, os, shutil, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); W = os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_data"); os.makedirs(W, exist_ok=True)
sys.path[:0] = [os.path.join(R, "scripts"), R]; WHICH = (sys.argv[1] if len(sys.argv) > 1 else "DEV,OOS").split(",")
sys.argv = [sys.argv[0], W, ",".join(WHICH)]
EO = importlib.import_module("ENCORE_OOS_2026-12-01"); C = EO.C
import numpy as np, pandas as pd

SH_K1, SH_FUN = C.K1, C.FUN
MY_K1, MY_FUN = os.path.join(W, "k1m"), os.path.join(W, "fund"); os.makedirs(MY_K1, exist_ok=True); os.makedirs(MY_FUN, exist_ok=True)
C.K1, C.FUN = MY_K1, MY_FUN
_fk, _ff = C.fetch_kday, C.fetch_funding
NEW = {"k": 0, "f": 0}


def _path(p, ds):
    for b in (MY_K1, SH_K1):
        f = os.path.join(b, p, ds + ".npz")
        if os.path.exists(f): return f
    return None


def fetch_kday(p, ds):
    if _path(p, ds): return 0
    NEW["k"] += 1; return _fk(p, ds)


def kday(p, ds):
    k = (p, ds)
    if k in C._KC: return C._KC[k]
    f = _path(p, ds); a = None
    if f:
        z = np.load(f)
        if len(z["t"]): a = {c: z[c] for c in ("t", "o", "h", "l", "c", "v", "qv", "tbq")}
    if len(C._KC) > 4000: C._KC.clear()
    C._KC[k] = a; return a


def fetch_funding(p, months):
    mine, sh = os.path.join(MY_FUN, p + ".csv"), os.path.join(SH_FUN, p + ".csv")
    if not os.path.exists(mine) and os.path.exists(sh): shutil.copy(sh, mine)
    have = set(pd.read_csv(mine).m.astype(str)) if os.path.exists(mine) else set()
    if set(months) - have: NEW["f"] += 1
    return _ff(p, months)


def funding(p):
    if p in C._FC: return C._FC[p]
    f = next((x for x in (os.path.join(MY_FUN, p + ".csv"), os.path.join(SH_FUN, p + ".csv")) if os.path.exists(x)), None)
    if f is None: C._FC[p] = (np.array([], "int64"), np.array([])); return C._FC[p]
    x = pd.read_csv(f).dropna(subset=["rate"]); x = x[x.t > 0].drop_duplicates("t").sort_values("t")
    C._FC[p] = (x.t.values.astype("int64"), x.rate.values.astype(float)); return C._FC[p]


C.fetch_kday, C.kday, C.fetch_funding, C.funding = fetch_kday, kday, fetch_funding, funding
EO.days = lambda p, a, b: [q for q in ((p, d) for d in C.days_of(a, b)) if not _path(*q)]

if __name__ == "__main__":
    EO.main(tuple(WHICH)); print("new 1m days fetched", NEW["k"], "· funding files extended", NEW["f"], flush=True)
