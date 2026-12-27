#!/usr/bin/env python3
"""EXH_ENTRY_TIMING (2026-11-30, research only, READ-ONLY on the bot). Rules: reports/EXH_ENTRY_TIMING_2026-11-30_PREREG.md.
LATER = limit above the signal price on today's EXH cohort; EARLY = 15m RSI cross on the forming candle (own signal set).
Usage: venv/bin/python -I scripts/EXH_ENTRY_TIMING_2026-11-30.py"""
import glob, importlib.util, os, sys, warnings
warnings.filterwarnings("ignore")
import multiprocessing as mp
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE); sys.path[:0] = [HERE, R]
def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
SA = _imp("sa", "EXH_SPIKE_AGE_2026-11-26.py")
import exh_exit2_sim as XS, exh_exit2_data as XD, unified_short_build as UB  # noqa
S, TB = XS.S, XS.TB; XS.K1_CSV.append(os.path.join(R, "reports/TP_GRID_2026-11-20_EXH_data/k1m"))
load1m = XS.load1m
MIN, M5, M15, H1, DAY = 60_000, 300_000, 900_000, 3_600_000, 86_400_000
HOL = SA.HOL; SIZE = 0.609375
LATER = {"LIVE": None, "L1": (1, 60, 0), "L2": (2, 60, 0), "L3": (3, 60, 0), "L2_4h": (2, 240, 0), "L3_4h": (3, 240, 0), "L2_S0": (2, 60, 1)}

def fund(F, T, x):
    ft, fc, months = F
    ms = lambda q: pd.Timestamp(int(q), unit="ms").strftime("%Y-%m")
    if ms(T) not in months or ms(x) not in months:
        return -(x - T) / (8 * H1) * TB.FUND_MISS
    return float((fc[np.searchsorted(ft, x, "right")] - fc[np.searchsorted(ft, T, "right")]) * 100) if len(ft) else 0.0

def walk(t, o, h, l, c, i, E, atrp, slip, tick, nb, maker, stop_px=None):
    """short from bar i at E. maker = limit fill inside bar i (TP not allowed on bar i)."""
    S0 = E * (1 + min(1.5 * atrp, 6) / 100) if stop_px is None else stop_px
    TP = E * (1 - min(20 * atrp, 7) / 100)
    e = int(np.searchsorted(t, t[i] + 24 * H1)); e = max(e, i + 1)
    hs = np.nonzero(h[i:e] >= S0)[0]; lo = l[i:e] <= TP - tick
    if maker: lo[0] = False
    ht = np.nonzero(lo)[0]; a = hs[0] if len(hs) else 10**9; b = ht[0] if len(ht) else 10**9
    if a < 10**9 and a <= b:
        X = S0 if (maker and a == 0) else max(S0, o[i + a]); k, j = 1, a
    elif b < 10**9: X, k, j = TP, 0, b
    else: X, k, j = c[e - 1], 2, e - 1 - i
    s = max(slip, 0.10)
    net = -(X / E - 1) * 100 - (0.02 if maker else 0.05 + s) - (0.02 if k == 0 else 0.05 + s)
    return net, k, int(t[i + j] + nb * MIN)

def series(p, T, one, okd, five):
    need = {int(T) // DAY + q for q in range(3)}
    if one is not None and need <= okd:
        t, o, h, l, c = one; nb = 1
        a = int(np.searchsorted(t, T))
        if a < len(t) and t[a] == T:
            b = int(np.searchsorted(t, T + 30 * H1)); x = (t[a:b], o[a:b], h[a:b], l[a:b], c[a:b])
            return (*x, S.tick_of(o, h, l, c), 1)
    if five is None: return None
    t, o, h, l, c = five[:5]; a = int(np.searchsorted(t, T))
    if a >= len(t) or t[a] != T: return None
    b = int(np.searchsorted(t, T + 30 * H1))
    return t[a:b], o[a:b], h[a:b], l[a:b], c[a:b], S.tick_of(o, h, l, c), 5

def later_pair(a):
    p, g = a; days = sorted({int(T) // DAY + q for T in g.entry_ms for q in range(3)})
    one, okd = load1m(p, days); five = TB.load(p); F = TB.funding_for(p); F = (np.asarray(F[0], "int64"), np.asarray(F[1], float), F[2])
    out = []
    for r in g.itertuples():
        x = series(p, r.entry_ms, one, okd, five)
        if x is None or len(x[0]) < 2: continue
        t, o, h, l, c, tick, nb = x; E0 = o[0]; tp0 = E0 * (1 - min(20 * r.atrp, 7) / 100)
        for nm, spec in LATER.items():
            if spec is None:
                n, k, xm = walk(t, o, h, l, c, 0, E0, r.atrp, r.slip, tick, nb, False); fr = r.entry_ms; sx = 0.0
            else:
                lim = E0 * (1 + spec[0] / 100); e = int(np.searchsorted(t, r.entry_ms + spec[1] * MIN))
                hit = np.nonzero(h[:e] >= lim + tick)[0]; go = np.nonzero(l[:e] <= tp0)[0]
                if not len(hit) or (len(go) and go[0] <= hit[0]):     # tie -> cancelled (conservative)
                    out.append((r.Index, p, r.entry_ms, nm, np.nan, -1, r.entry_ms)); continue
                i = int(hit[0]); fr = t[i]
                n, k, xm = walk(t, o, h, l, c, i, lim, r.atrp, r.slip, tick, nb, True, E0 * (1 + min(1.5 * r.atrp, 6) / 100) if spec[2] else None)
            out.append((r.Index, p, r.entry_ms, nm, n + fund(F, fr, xm), k, xm))
    return out

def early_pair(p):
    f = os.path.join(R, "reports/UNIFIED_SHORT_data/rows", p + ".pkl")
    x = TB.load(p)
    if x is None or not os.path.exists(f): return []
    try: D = pd.read_pickle(f)
    except Exception: return []
    if not len(D): return []
    t, o, h, l, c, v, qv = x
    D = D[D.is15 & (D.has_spot == 1)].drop_duplicates("entry_ms").set_index("entry_ms")
    if not len(D): return []
    st, en, O, H, L, C, V = UB.agg(t, o, h, l, c, qv, M15); full = (en - st) == 2
    d = np.diff(C, prepend=C[0]); n = 14
    up, dn = np.maximum(d, 0), np.maximum(-d, 0)
    g = TB.wilder(up, n) if hasattr(TB, "wilder") else pd.Series(up).ewm(alpha=1/n, adjust=False).mean().values
    b = TB.wilder(dn, n) if hasattr(TB, "wilder") else pd.Series(dn).ewm(alpha=1/n, adjust=False).mean().values
    R15 = TB.rsi(C, 14); roll1h = np.nan_to_num(pd.Series(qv).rolling(12, min_periods=12).sum().values)
    cand = []
    for k in np.nonzero(full[1:] & (np.nan_to_num(R15[:-1]) > 70))[0] + 1:
        T0 = int(t[st[k]]); T1 = T0 + M15
        if T0 not in D.index: continue
        a = D.loc[T0]                        # last closed 15m row (state known at T0)
        f1 = None
        for m in (1, 2, 3):
            j = st[k] + m - 1
            if m < 3:
                dd = c[j] - C[k - 1]; G = (g[k-1]*(n-1) + max(dd, 0)) / n; B = (b[k-1]*(n-1) + max(-dd, 0)) / n
                r = 100 - 100 / (1 + G / B) if B > 0 else 100; s = a
                on = int(np.searchsorted(t, a.ep_on_ms)); vd = roll1h[j] / max(roll1h[on:j+1].max(), 1e-9)
            else:
                r = R15[k]
                if T1 not in D.index: break
                s = D.loc[T1]; vd = s.vd
            ok = r <= 70 and vd >= 0.6366 and np.isfinite(s.ssc) and s.ssc < -0.0066 and not (s.ssc > -0.0366 and np.nan_to_num(s.oi_to_vol24) > 0.128) \
                and s.vol24 >= 2e7 and (t[j] + M5 - s.spike_ms) >= 0.5 * H1 and (t[j] + M5 - s.ep_on_ms) <= 72 * H1 + M5
            if ok: cand.append((p, int(t[j] + M5), m, float(a.atr15_pct if m < 3 else s.atr15_pct), float(s.q5), int(T1)))
    if not cand: return []
    days = sorted({z[1] // DAY + q for z in cand for q in range(3)})
    one, okd = load1m(p, days); F = TB.funding_for(p); F = (np.asarray(F[0], "int64"), np.asarray(F[1], float), F[2])
    out = []
    for p_, T, m, atrp, q5, T1 in cand:
        # 5m path for every EARLY cell (1m days exist only around close entries -> one resolution for all)
        y = series(p, T, None, okd, x)
        if y is None or len(y[0]) < 2: continue
        tt, oo, hh, ll, cc, tick, nb = y
        sl = float(XD.slip_of(q5)); net, k, xm = walk(tt, oo, hh, ll, cc, 0, oo[0], atrp, sl, tick, nb, False)
        out.append((p, T, m, T1, oo[0], net + fund(F, T, xm), k, xm))
    return out

def summ(g, nm, d0, d1, scope):
    r = dict(scope=scope, cell=nm, N=len(g), WR=(g.net > 0).mean() * 100, avg=g.net.mean(), sum=g.net.sum())
    s = pd.Series(g.net.values * SIZE / 100).groupby(g.xm.values // DAY).sum().reindex(np.arange(d0, d1 + 1), fill_value=0.).values
    e = np.cumprod(1 + s); r["DCR"] = (e[-1] ** (1 / len(s)) - 1) * 100 if e[-1] > 0 else np.nan
    r["maxDD"] = (e / np.maximum.accumulate(np.r_[1, e])[1:] - 1).min() * 100; return r

def boot(a, b, d0, d1, nb=3000, blk=10):
    rng = np.random.default_rng(1130); n = d1 - d0 + 1
    f = lambda g: np.bincount((g.entry_ms.values // DAY - d0).astype(int), g.net.values, n)
    dd = f(a) - f(b); st = rng.integers(0, n - blk, (nb, n // blk + 1)); ix = (st[:, :, None] + np.arange(blk)).reshape(nb, -1)[:, :n]
    z = dd[ix].sum(1); return dd.sum(), np.percentile(z, 2.5), np.percentile(z, 97.5)

def report(K, base, out):
    for sc, lo, hi in (("ALL", 0, 9e15), ("DESIGN", 0, HOL), ("HOLDOUT", HOL, 9e15)):
        for nm, g in K.items():
            z = g[(g.entry_ms >= lo) & (g.entry_ms < hi)]; b = K[base]; b = b[(b.entry_ms >= lo) & (b.entry_ms < hi)]
            d0, d1 = int(b.entry_ms.min() // DAY), int(b.xm.max() // DAY) + 1
            r = summ(z, nm, d0, d1, sc); r["dSum"], r["lo"], r["hi"] = boot(z, b, d0, d1)
            if sc == "ALL":
                hf = lambda q: pd.to_datetime(q.entry_ms, unit="ms").map(lambda d: f"{d.year}-{(d.month-1)//6+1}")
                q = z.groupby(hf(z)).net.sum() - b.groupby(hf(b)).net.sum(); r["halves+"] = f"{(q > 0).sum()}/{len(q)}"
            out.append(r)

if __name__ == "__main__":
    ctx = mp.get_context("fork")
    D, _ = SA.load_bt(); D = D[D.hrs >= .5]
    X = pd.read_pickle(os.path.join(R, "reports/TP_GRID_2026-11-20_EXH_data/rows_FRENZY.pkl"))
    X = X.merge(D[["pair", "entry_ms", "net"]].rename(columns={"net": "f7"}), on=["pair", "entry_ms"]).reset_index(drop=True)
    with ctx.Pool(7) as po: L = [z for q in po.imap_unordered(later_pair, list(X.groupby("pair"))) for z in q]
    L = pd.DataFrame(L, columns=["ix", "pair", "entry_ms", "cell", "net", "k", "xm"]); L["pair"] = L.pair.astype(str)
    chk = L[L.cell == "LIVE"].set_index("ix").net; print("parity LIVE vs F7: n", len(chk), "max|d|", (chk - X.f7.reindex(chk.index)).abs().quantile([.5, .99, 1]).round(3).tolist())
    def op(g):
        g = g[np.isfinite(g.net)]; keep = SA.EV.one_pos(g.pair.values, g.entry_ms.values, g.xm.values, np.ones(len(g), bool)); return g[keep].reset_index(drop=True)
    K = {nm: op(L[L.cell == nm]) for nm in LATER}
    lv, l2 = L[L.cell == "LIVE"].copy(), L[L.cell == "L2"].set_index("ix").net
    lv["net"] = 0.5 * lv.net + 0.5 * l2.reindex(lv.ix).fillna(0).values; K["HALF2"] = op(lv)
    out = []; report(K, "LIVE", out)
    bl = L.pivot(index="ix", columns="cell", values="net")
    print("what LIVE earned on the signals a limit fills / misses:")
    for nm in ("L1", "L2", "L3", "L3_4h"):
        f = bl[nm].notna(); print(nm, f"filled {f.mean()*100:.0f}% LIVE there {bl.LIVE[f].mean():+.2f} limit {bl[nm][f].mean():+.2f} | missed {(~f).sum()} LIVE there {bl.LIVE[~f].mean():+.2f}")
    with ctx.Pool(7) as po:
        E = [z for q in po.imap_unordered(early_pair, sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(R, "reports/UNIFIED_SHORT_data/rows/*.pkl")))) for z in q]
    E = pd.DataFrame(E, columns=["pair", "entry_ms", "m", "bar", "px", "net", "k", "xm"])
    ky = set(zip(X.pair, X.entry_ms)); e3 = E[E.m == 3]; hit = sum((p, T) in ky for p, T in zip(e3.pair, e3.entry_ms)); print("EARLY CLOSE cell", len(e3), "overlap with cohort", hit, "of", len(X))
    Q = {"CLOSE": op(e3), "E5": op(E[E.m == 1]), "E10": op(E[E.m == 2]), "EANY": op(E.sort_values("m").drop_duplicates(["pair", "bar"]))}
    o2 = []; report(Q, "CLOSE", o2)
    cf = set(zip(e3.pair, e3.bar)); cp = e3.set_index(["pair", "bar"])
    for m in (1, 2):
        z = E[E.m == m]; inn = np.array([(a, b) in cf for a, b in zip(z.pair, z.bar)])
        j = z[inn].merge(e3[["pair", "bar", "px", "net"]], on=["pair", "bar"], suffixes=("", "_c"))
        print(f"E{m*5}: {len(z)} signals, confirmed at close {inn.mean()*100:.0f}% early {j.net.mean():+.2f} vs close {j.net_c.mean():+.2f}, price gain {((j.px/j.px_c-1)*100).mean():+.2f}% (median {((j.px/j.px_c-1)*100).median():+.2f}) | NOT confirmed {(~inn).sum()} avg {z[~inn].net.mean():+.2f}")
    pd.set_option("display.width", 220)
    T = pd.DataFrame(out).round(2); U = pd.DataFrame(o2).round(2); print(T.to_string()); print(U.to_string())
    pd.concat([T.assign(table="LATER"), U.assign(table="EARLY")]).to_csv(os.path.join(R, "reports/EXH_ENTRY_TIMING_2026-11-30.csv"), index=False)
