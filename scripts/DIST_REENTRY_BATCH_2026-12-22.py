#!/usr/bin/env python3
"""DIST exits with re-entries on the CURRENT batch (reports/DIST_REENTRY_2026-12-22_PREREG.md; research only): real kept fills + the DIST signals
rebuilt from exchange data on the same coins (15m klines + top-trader ratio, engine rule functions), each exit freeing the coin at its own exit.
Usage: venv/bin/python -I scripts/DIST_REENTRY_BATCH_2026-12-22.py <orders export>"""
import importlib.util
import json
import os
import sys
import time
import types
import urllib.request

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
sp = importlib.util.spec_from_file_location("RE", os.path.join(R, "scripts", "DIST_REENTRY_2026-12-22.py"))
RE = importlib.util.module_from_spec(sp)
sp.loader.exec_module(RE)
from services import distribution as D  # noqa: E402

TH = types.SimpleNamespace(**RE.V.TH)
MIN, M15, H1 = 60_000, 900_000, 3_600_000


def get(u):
    with urllib.request.urlopen("https://fapi.binance.com" + u, timeout=30) as r:
        if int(r.headers.get("x-mbx-used-weight-1m") or 0) > 900:
            time.sleep(61)
        return json.loads(r.read())


def kl(p, iv, a, b, step):
    out = []
    while a < b:
        x = get(f"/fapi/v1/klines?symbol={p}&interval={iv}&startTime={a}&endTime={b}&limit=1000")
        if not x:
            break
        out += x
        a = int(x[-1][0]) + step
    return out


def main(exp):
    d, _ = RE.W.batch(exp)
    d = d[d.s == "DISTRIBUTION_SHORT"]
    raw = pd.read_csv(exp, low_memory=False)
    raw = raw[raw.entry_strategy == "DISTRIBUTION_SHORT"].set_index(["pair", "opened_at"])
    now = int(time.time() * 1000)
    dd = RE.V.Z.btc_prev_dd30()
    btc = kl("BTCUSDT", "1d", now - 90 * 86_400_000, now, 86_400_000)
    rows, extra = [], 0
    for pair, g in d.groupby("pair"):
        cand = {}
        for q in g.itertuples():
            o = raw.loc[(pair, q.o.strftime("%Y-%m-%dT%H:%M:%S"))]
            cand[q.te // M15 * M15] = dict(te=q.te, E=float(o.entry_price), tp15=float(o.entry_dist_atr_pct), atr=float(o.entry_atr_pct), real=True)
        for T0 in sorted(cand):
            k = kl(pair, "15m", T0 - 499 * M15, min(T0 + 24 * H1, now), M15)
            pos = []
            for s in (0, 1):
                a = T0 - 5 * H1 + s * 15 * H1
                try:
                    pos += get(f"/futures/data/topLongShortPositionRatio?symbol={pair}&period=5m&startTime={a}&endTime={min(a + 15 * H1, now)}&limit=500")
                except Exception as e:
                    print("  ratio unread", pair, pd.Timestamp(T0, unit="ms"), str(e)[:60])
            fund = get(f"/fapi/v1/fundingRate?symbol={pair}&startTime={T0 - 2 * 86_400_000}&endTime={min(T0 + 24 * H1, now)}&limit=200")
            for T in range(T0 + M15, min(T0 + 24 * H1, now - M15) + 1, M15):
                if T in cand:
                    continue
                f = D.features([x for x in k if int(x[0]) + M15 <= T][-499:], T, TH)
                if not f.get("ok") or not f.get("vsw"):
                    continue
                chg = D.pos_chg_4h([x for x in pos if int(x["timestamp"]) <= T], T)[0]
                if not D.decide(f, chg, TH)[0] or D.rsi1h_block(f["rsi1h"], TH)[0]:
                    continue
                fr = [float(x["fundingRate"]) for x in fund if int(x["fundingTime"]) <= T]
                b = D.btc_dd30(btc, T)
                if b is not None and b <= -20 and fr and fr[-1] >= .00005:
                    continue
                cand[T] = dict(te=T, E=None, tp15=f["atr_pct"], atr=None, real=False)
                extra += 1
        for T, q in sorted(cand.items()):
            a = np.array([x[:5] for x in kl(pair, "1m", T // MIN * MIN - 9 * H1, min(T + 25 * H1, now), MIN)], float)
            t, o, h, l, c = a.T
            i = int(np.searchsorted(t, T if not q["real"] else q["te"] // MIN * MIN + MIN))
            E = q["E"] or float(o[i])
            atr = q["atr"] or RE.W.atr5m(t, h, l, c, T)
            sl, z = min(1.5 * q["tp15"], 6.0), (t[i:], o[i:], h[i:], l[i:])
            rec = dict(pair=pair, te=T, real=q["real"], atr=atr)
            for e, cap in RE.CAP.items():
                kk, gg, x = RE.TD.walk_dist(*z, c[i:], E, T, min(20 * q["tp15"], cap), sl, 0.0)
                rec[e], rec[e + "|k"], rec[e + "|x"] = RE.TD.cost_dist(kk, gg), kk, x
            n, kk, x = RE.W.walk_v(*z, E, T, RE.W.Cost(.17, .30, None), "M_TRAIL", None, sl, atr)
            rec["TRAIL"], rec["TRAIL|k"], rec["TRAIL|x"] = n, kk, x
            rows.append(rec)
    G = pd.DataFrame(rows).drop_duplicates(["pair", "te"])
    G.to_pickle(os.path.join(RE.DATA, "batch.pkl"))
    print("kept real fills", int(G.real.sum()), "· rebuilt extra signals", int((~G.real).sum()), "· still open (marked at the last price)",
          int(((G.te + 24 * H1 > now) & (G["B10|k"] == "TIME")).sum()))
    RE.report(G, half=False)


if __name__ == "__main__":
    main(sys.argv[1])
