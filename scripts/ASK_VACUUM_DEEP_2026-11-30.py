#!/usr/bin/env python3
"""ASK_VACUUM deep vacuum re-test (PREREG Addendum 2). Research only. argv: rows | report"""
import importlib.util, os, sys, zlib, datetime as dt, numpy as np, pandas as pd, warnings
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore"); R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
def imp(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(R, "scripts", f)); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
B = imp("B", "ASK_VACUUM_BT_2026-11-30_rows.py"); D = B.D; MIN = 60_000
F = 0.25071910061371977        # FROZEN (PREREG Addendum 2, shown as 0.251: the median on the seen deep triggers); only the report needs the seen rows
Z2 = pd.read_pickle(os.path.join(D, "seen_z2.pkl")) if os.path.exists(os.path.join(D, "seen_z2.pkl")) else None


def sym(a):
    s, starts, seen = a; rows = []; rng = np.random.default_rng(zlib.crc32(s.encode()) + 7); ft = None
    for b in starts:
        nb = 6 if seen else 3; ks = 6 if seen else 4; bd = [(b + dt.timedelta(days=j)).isoformat() for j in range(nb)]; kd = [(b + dt.timedelta(days=j)).isoformat() for j in range(ks)]
        bk = B.cat("book", s, bd, ("a02", "a1")); kl = B.cat("k1m", s, kd, ("o", "h", "l", "c", "qv", "tb"))
        if bk is None or kl is None: continue
        t0 = B.ms(bd[0]); n0, n1 = 1440, nb * 1440; md = {k: pd.Series(bk[k]).rolling(1440, min_periods=60).median().shift(1).to_numpy() for k in ("a02", "a1")}
        hit = (bk["a02"] < .35 * md["a02"]) & (bk["a1"] < .5 * md["a1"]); op, last = [], -10**9
        for i in np.nonzero(hit)[0]:
            if i - last >= 60:
                last = i
                if n0 <= i < n1: op.append(i)
        if not op: continue
        if ft is None: ft, fr = B.funding(s)
        ct = np.nancumsum(np.where(np.isnan(kl["tb"]), 0, kl["tb"])); cs = lambda i: ct[i] - (ct[i - 5] if i >= 5 else 0.)
        ask = bk["a02"] + F * (bk["a1"] - bk["a02"]); nm = md["a02"] + F * (md["a1"] - md["a02"]); ok = np.isfinite(ask) & np.isfinite(nm); oa = np.array(op); rec = [(m, "S") for m in op]; done = {}
        for m in op:
            d0 = m // 1440 * 1440
            if d0 not in done: c = np.arange(d0, d0 + 1440); done[d0] = c[ok[c] & (np.abs(c[:, None] - oa[None, :]).min(1) > 60)]
            c = done[d0]
            for mm in rng.choice(c, 4, replace=False) if len(c) >= 4 else []: rec.append((int(mm), f"C{m}"))
        for m, tag in rec:
            e = m + 2; w = B.walk(kl["o"], kl["h"], kl["l"], kl["c"], e, t0, ft, fr)
            if w is None: continue
            d0 = m // 1440 * 1440; v = np.unique(np.concatenate([kl[k][d0:d0 + 1440] for k in "ohlc"])); v = v[np.isfinite(v)]; g = np.diff(v); g = g[g > v[0] * 1e-9]; tk = g.min() / np.nanmedian(kl["c"][d0:d0 + 1440]) * 100 if len(g) else np.nan
            w20 = B.walk(kl["o"], kl["h"], kl["l"], kl["c"], e, t0, ft, fr, slip=.20); w4 = B.walk(kl["o"], kl["h"], kl["l"], kl["c"], e, t0, ft, fr, 5., 5., 240)
            rows.append(dict(pair=s, band="deep", tag=tag, m=t0 + m * MIN, ask=ask[m], med=nm[m], a1=bk["a1"][m], eat=cs(m) / max(nm[m] - ask[m], 1.), net=w[0], dur=w[1], why=w[2], reach=w[3], net20=w20[0] if w20 else np.nan, net4=w4[0] if w4 else np.nan, tick=tk))
    return rows


def rows(kind):
    seen = kind == "seen"; us = sorted(os.listdir(os.path.join(D, "book"))); st = [dt.date(2026, 11, 19)] if seen else [dt.date.fromisoformat(x) for x in sorted(set(open(os.path.join(D, "blocks_done.txt")).read().split()) - {"SEEN"})]; out = []
    with ProcessPoolExecutor(9) as ex:
        for r in ex.map(sym, [(s, st, seen) for s in us], chunksize=4): out += r
    pd.DataFrame(out).to_pickle(os.path.join(D, f"deep_{kind}.pkl")); print(kind, len(out), "f", round(F, 3))


def report():
    Q = imp("Q", "ASK_VACUUM_BT_2026-11-30_report.py"); print("f =", round(F, 3))
    S = pd.read_pickle(os.path.join(D, "deep_seen.pkl")); S = S[S.tag == "S"]; end = int(pd.Timestamp("2026-11-24 20:00").value // 10**6); S = S[(S.m + 1442 * MIN <= end)]; S["sl"] = (S.eat >= 3.64) & (S.ask >= 6000); z = Z2[Z2.sl & Z2.deep]
    for nm, T in (("V", S), ("D", S[S.sl])):
        g = {p: x.m.values for p, x in T.groupby("pair")}; print(f"parity: recall of the 20 by {nm} (±3 min)", sum(any(abs(g.get(p, np.array([])) - m) <= 3 * MIN) for p, m in zip(z.pair, z.minute)), "(±30 min)", sum(any(abs(g.get(p, np.array([])) - m) <= 30 * MIN) for p, m in zip(z.pair, z.minute)))
    f = pd.read_pickle(os.path.join(R, "reports/ROUTE_B_REPORT_2026-11-28_data/features_all.pkl.gz"))[["sym", "minute", "n_book"]]; f = f[f.minute <= int(pd.Timestamp("2026-11-24 20:00").value // 10**6)]; sm = set(zip(f[f.n_book > 0].sym, f[f.n_book > 0].minute)); rec = S[[(p, m) in sm for p, m in zip(S.pair, S.m)]]
    for nm, T in (("seen V, all coins", S), ("seen D, all coins", S[S.sl]), ("seen V, recorder coins", rec), ("seen D, recorder coins", rec[rec.sl])):
        K = Q.one(T) if len(T) else T; print(f"  {nm}: {len(K)} · {(K.net > 0).mean():.0%} · {K.net.mean():+.2f} by day", K.assign(d=pd.to_datetime(K.m, unit="ms").dt.strftime("%m-%d")).groupby("d").net.agg(["size", "mean"]).round(1).to_dict("index"))
    X = pd.read_pickle(os.path.join(D, "deep_hist.pkl")); X = X[X.m < Q.END].drop_duplicates(["pair", "tag", "m"]); st = np.array(sorted(int(pd.Timestamp(x).value // 10**6) for x in set(open(os.path.join(D, "blocks_done.txt")).read().split()) - {"SEEN"}))
    X["bl"] = np.searchsorted(st, X.m.values, "right") - 1; X["idx"] = (X.m - st[X.bl.values]) // MIN; X["S"] = X.tag == "S"; X["key"] = np.where(X.S, X.idx, pd.to_numeric(X.tag.str[1:], errors="coerce").fillna(0)).astype(int); X["h"] = X.m // 3600_000 * 3600_000; X["day"] = X.m // Q.DAY
    xs = pd.read_pickle(os.path.join(D, "xs.pkl")); xs["mv"] = xs.r24.where(xs.v24 >= 5e6).groupby(xs.h).rank(ascending=False); X = X.merge(xs[["pair", "h", "vr", "mv"]], on=["pair", "h"], how="left"); ep = pd.read_csv(os.path.join(R, "reports/FRENZY_TA_CATALOG_data/episodes_meta.csv")); X["frenzy"] = False
    G = dict(tuple(ep.groupby("pair")))
    for p, g in X.groupby("pair"):
        if p in G:
            f_ = np.zeros(len(g), bool)
            for a, s in zip(G[p].on_ms, G[p].spike_ms): f_ |= ((g.m >= a) & (g.m <= s + 72 * 3600_000)).values
            X.loc[g.index, "frenzy"] = f_
    b5 = pd.read_pickle(os.path.join(D, "btc5m.pkl")); bt = b5.t.values + 300_000; at = lambda t: b5.c.values[np.clip(np.searchsorted(bt, t, "right") - 1, 0, None)]; X["btc4h"] = (at(X.m.values + MIN) / at(X.m.values + MIN - 4 * 3600_000) - 1) * 100; X.to_pickle(os.path.join(D, "deep_enr.pkl"))
    P = X[X.S]; e, a = P.eat >= 3.64, P.ask >= 6000; rl = (P.mv <= 40) | (P.vr <= 15); HD = "n | /day | WR / BE | avg (CI) | random | Δ (CI) | Kelly floor | months+ | slip .20 | 4 h var"; print("\n| cell | " + HD + " |\n|" + "---|" * 11)
    def go(n, q): K = Q.ctrl(X, Q.one(P[np.asarray(q)]), "deep"); print(f"| {n} " + Q.f(Q.line(K))); return K
    for n, q in (("V · ALL", e | True), ("V + EATEN · ALL", e), ("D · ALL", e & a), ("V · RECORDER-LIKE", rl), ("V + EATEN · RECORDER-LIKE", rl & e), ("D · RECORDER-LIKE ★ PRIMARY", rl & e & a), ("D · FRENZY", e & a & P.frenzy), ("D · NON-FRENZY", e & a & ~P.frenzy), ("D · TOP 50", e & a & (P.vr <= 50)), ("D · coarse tick", e & a & (P.tick >= .02)), ("D · coarse tick ∧ RECORDER-LIKE", e & a & rl & (P.tick >= .02))): go(n, q)
    for n, q in (("ALL", e & a), ("RECORDER-LIKE", rl & e & a)):
        K = Q.ctrl(X, Q.one(P[q]), "deep"); mid = np.sort(X.bl.unique())[len(X.bl.unique()) // 2]; d = Q.line(K); print(f"\n{n}: halves {K[K.bl < mid].net.mean():+.2f} / {K[K.bl >= mid].net.mean():+.2f}; coin conc {d['coinc']:.2f} day conc {d['dayc']:.2f}; days + {(K.groupby('day').net.sum() > 0).sum()}/{K.day.nunique()}; median ask05 ${K.ask.median():.0f}; why", K.why.value_counts().to_dict()); print(K.groupby(pd.cut(K.btc4h, [-99, -2, 0, 99])).agg(n=("net", "size"), days=("day", "nunique"), avg=("net", "mean"), ctrl=("c", "mean")).round(2).to_string()); print(K.groupby(pd.to_datetime(K.m, unit="ms").dt.strftime("%m")).net.agg(["size", "mean"]).round(2).T.to_string())
        w = K.groupby("day").net.sum(); bd = w.idxmax(); print("without best day", round(K[K.day != bd].net.mean(), 2), "| windows of 4 consecutive sampled... best 4-day stretch:", (lambda q2: f"{q2.net.mean():+.2f} on {len(q2)}")(K[K.day.isin(w.nlargest(4).index)]))


if __name__ == "__main__":
    if sys.argv[1] == "report": report()
    else: rows("seen"); rows("hist")
