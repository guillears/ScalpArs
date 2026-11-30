#!/usr/bin/env python3
"""ASK_VACUUM_BT: openers (V on the ±0.2 % and the ±1 % band) + matched controls + outcomes (TP 5 / stop 3 / 24 h). Research only. argv: hist | seen"""
import bisect, importlib.util, os, sys, io, json, time, zipfile, datetime as dt, urllib.request, urllib.error, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); D = os.path.join(R, "reports", "ASK_VACUUM_BT_2026-11-30_data"); sys.path.insert(0, os.path.join(R, "scripts"))
sp = importlib.util.spec_from_file_location("F", os.path.join(R, "scripts", "ASK_VACUUM_BT_2026-11-30_fetch.py")); F = importlib.util.module_from_spec(sp); sp.loader.exec_module(F)
MIN = 60_000; TP, SL, HOLD = 5.0, 3.0, 1440; TK, MK = .05, .02; V = .35
ms = lambda d: int(pd.Timestamp(d).value // 10**6)


def day(kind, s, d):
    f = os.path.join(D, kind, s, d + ".npz")
    if not os.path.exists(f): return None
    z = np.load(f)
    return z if int(z["n"]) == 1 else None


def cat(kind, s, days, keys):
    out = {k: [] for k in keys}; any_ = False
    for d in days:
        z = day(kind, s, d)
        for k in keys: out[k].append(z[k].astype(float) if z is not None else np.full(1440, np.nan))
        any_ |= z is not None
    return {k: np.concatenate(v) for k, v in out.items()} if any_ else None


def funding(s):
    f = os.path.join(D, "fund", s + ".npz")
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f), exist_ok=True); t, r = [], []
        for m in pd.period_range("2026-01", "2026-11", freq="M"):
            b = F.get(f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{s}/{s}-fundingRate-{m}.zip")
            if b:
                z = zipfile.ZipFile(io.BytesIO(b)); x = pd.read_csv(io.BytesIO(z.read(z.namelist()[0]))); t += x.iloc[:, 0].astype("int64").tolist(); r += x.iloc[:, -1].astype(float).tolist()
        o = np.argsort(t); np.savez(f, t=np.array(t, "int64")[o], r=np.array(r, float)[o])
    z = np.load(f); return z["t"], z["r"]


def walk(o, h, l, c, i0, t0, ft, fr, tp=TP, sl=SL, hold=HOLD, slip=.10):
    """long from the open of bar i0; → (net %, exit index, why) or None. NaN bars inside the path → drop if > 3 % of the hold."""
    H, L, C, O = h[i0:i0 + hold], l[i0:i0 + hold], c[i0:i0 + hold], o[i0:i0 + hold]
    if len(O) < hold or not np.isfinite(O[0]) or np.isnan(C).mean() > .03: return None
    E = O[0]; H, L = np.where(np.isnan(H), -np.inf, H), np.where(np.isnan(L), np.inf, L); s = E * (1 - sl / 100); p = E * (1 + tp / 100) * 1.0005
    hs, ht = L <= s, H >= p; a = int(np.argmax(hs)) if hs.any() else 10**9; b = int(np.argmax(ht)) if ht.any() else 10**9
    if a <= b and a < 10**9: x, j, w, taker = min(s, O[a] if np.isfinite(O[a]) else s), a, "SL", True
    elif b < 10**9: x, j, w, taker = E * (1 + tp / 100), b, "TP", False
    else:
        q = np.nonzero(np.isfinite(C))[0][-1]; x, j, w, taker = C[q], q, "TIME", True
    f0 = t0 + i0 * MIN; fe = f0 + j * MIN; i1, i2 = np.searchsorted(ft, f0, "right"), np.searchsorted(ft, fe, "right"); fu = -100 * fr[i1:i2].sum()
    net = (x / E - 1) * 100 - slip - (slip if taker else 0) - TK - (TK if taker else MK) + fu
    best = float(np.max(H[:j + 1])) if j >= 0 else E
    st = int(np.argmax(hs)) if hs.any() else hold; hb = float(np.max(H[:st])) if st > 0 else E   # best price before the stop bar (reach)
    return net, j, w, (hb / E - 1) * 100


def openers(ask, n0, n1, vv=V):
    med = pd.Series(ask).rolling(1440, min_periods=60).median().shift(1).to_numpy(); hit = np.isfinite(ask) & np.isfinite(med) & (ask < vv * med); out, last = [], -10**9
    for i in np.nonzero(hit)[0]:
        if i - last >= 60:
            last = i
            if n0 <= i < n1: out.append(i)
    return out, med, hit


def sym(a):
    s, starts, seen = a; rows = []; import zlib; rng = np.random.default_rng(zlib.crc32(s.encode()))
    ft = fr = None
    for b in starts:
        nb = 6 if seen else 3; ks = 6 if seen else 4
        bd = [(b + dt.timedelta(days=j)).isoformat() for j in range(nb)]; kd = [(b + dt.timedelta(days=j)).isoformat() for j in range(ks)]
        bk = cat("book", s, bd, ("a02", "b02", "a1", "b1")); kl = cat("k1m", s, kd, ("o", "h", "l", "c", "qv", "tb"))
        if bk is None or kl is None or not np.isfinite(bk["a02"][:1440]).sum() >= 0: continue
        t0 = ms(bd[0]); n0, n1 = 1440, nb * 1440
        qv, tb, cl = kl["qv"], kl["tb"], kl["c"]; cq = np.nancumsum(np.where(np.isnan(qv), 0, qv)); ct = np.nancumsum(np.where(np.isnan(tb), 0, tb))
        cs = lambda c, i, n: c[i] - (c[i - n] if i >= n else 0.)
        busy = {}
        for nm, key, bkey, vv in (("02", "a02", "b02", .35), ("1", "a1", "b1", .35), ("02v5", "a02", "b02", .5), ("1v5", "a1", "b1", .5)):
            ask = bk[key]; op, med, hit = openers(ask, n0, n1, vv)
            if not op: continue
            if ft is None: ft, fr = funding(s)
            busy[nm] = np.array(op); rec = []
            for m in op:
                q24 = cs(cq, m, 1440); rec.append((m, q24, "S"))
            # controls: 4 random minutes of the same UTC day, book present, ≥ 60 min away from any opener
            for m in list(op):
                d0 = m // 1440 * 1440; cand = np.arange(d0, d0 + 1440); cand = cand[np.isfinite(ask[cand]) & np.isfinite(med[cand]) & (np.abs(cand[:, None] - busy[nm][None, :]).min(1) > 60)]
                for mm in rng.choice(cand, min(4, len(cand)), replace=False) if len(cand) >= 4 else []: rec.append((int(mm), cs(cq, int(mm), 1440), f"C{m}"))
            for m, q24, tag in rec:
                e = m + 2; w = walk(kl["o"], kl["h"], kl["l"], kl["c"], e, t0, ft, fr)
                # (seen: only paths ending by 11-24 20:00)
                if w is None: continue
                net, j, why, reach = w; md = med[m]; eat = cs(ct, m, 5) / max(md - ask[m], 1.0)
                c0 = cl[m]; r24 = (c0 / cl[m - 1440] - 1) * 100 if m >= 1440 and np.isfinite(c0) and np.isfinite(cl[m - 1440]) else np.nan
                w20 = walk(kl["o"], kl["h"], kl["l"], kl["c"], e, t0, ft, fr, slip=.20); w4 = walk(kl["o"], kl["h"], kl["l"], kl["c"], e, t0, ft, fr, 5., 5., 240)
                cc = lambda n: cl[m - n] if m >= n else np.nan
                hi24, lo60, hi60 = np.nanmax(kl["h"][max(0, m - 1439):m + 1]), np.nanmin(kl["l"][max(0, m - 59):m + 1]), np.nanmax(kl["h"][max(0, m - 59):m + 1])
                A1, B1 = bk["a1"], bk["b1"]; bmed = np.nanmedian(bk[bkey][max(0, m - 1440):m]) if m else np.nan; j2 = int(np.searchsorted(ft, t0 + m * MIN, "right")) - 1
                f2 = dict(hole=ask[m] / md, bid_norm=bk[bkey][m] / bmed if bmed > 0 else np.nan, wall=(A1[m] / ask[m]) if ask[m] > 0 else np.nan, bid1=B1[m], askbid=ask[m] / bk[bkey][m] if bk[bkey][m] > 0 else np.nan,
                          persist=float(ask[m + 1] < vv * md) if np.isfinite(ask[m + 1]) else np.nan, sudden=ask[m] / ask[m - 5] if m >= 5 and ask[m - 5] > 0 else np.nan, r1h=(c0 / cc(60) - 1) * 100, r4h=(c0 / cc(240) - 1) * 100, r5=(c0 / cc(5) - 1) * 100,
                          rng60=(hi60 / lo60 - 1) * 100, offhi=(c0 / hi24 - 1) * 100, qv5=cs(cq, m, 5), buy5=cs(ct, m, 5), share5=cs(ct, m, 5) / max(cs(cq, m, 5), 1), share60=cs(ct, m, 60) / max(cs(cq, m, 60), 1), qv60=cs(cq, m, 60),
                          volr=cs(cq, m, 60) / max(q24 / 24, 1), fund=100 * fr[j2] if j2 >= 0 and j2 < len(fr) else np.nan, hour=(m % 1440) // 60, med_usd=md)
                rows.append(dict(pair=s, band=nm, tag=tag, m=t0 + m * MIN, ask=ask[m], med=md, bid=bk[bkey][m], eat=eat, qv24=q24, r24=r24, r15=(c0 / cl[m - 15] - 1) * 100 if m >= 15 else np.nan, net=net, reach=reach, dur=j, why=why, net20=w20[0] if w20 else np.nan, net4=w4[0] if w4 else np.nan, **f2))
    return rows


def main():
    seen = sys.argv[1] == "seen"; us = sorted(os.listdir(os.path.join(D, "book"))); starts = [dt.date(2026, 11, 19)] if seen else [dt.date.fromisoformat(x) for x in sorted(set(open(os.path.join(D, "blocks_done.txt")).read().split()) - {"SEEN"})]
    t0 = time.time(); out = []
    with ProcessPoolExecutor(9) as ex:
        for n, r in enumerate(ex.map(sym, [(s, starts, seen) for s in us], chunksize=4)):
            out += r
            if n % 100 == 0: print(n, len(us), len(out), f"{time.time() - t0:.0f}s", flush=True)
    X = pd.DataFrame(out); X.to_pickle(os.path.join(D, f"rows_{sys.argv[1]}.pkl")); print("rows", len(X), X.groupby(["band", X.tag.str[0]]).size().to_dict())


if __name__ == "__main__": main()
