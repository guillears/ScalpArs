#!/usr/bin/env python3
"""ASK_VACUUM_BT report per reports/ASK_VACUUM_BT_2026-11-30_PREREG.md. Research only. argv: main | wl"""
import os, sys, json, itertools, warnings, datetime as dt, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); D = os.path.join(R, "reports", "ASK_VACUUM_BT_2026-11-30_data"); MIN = 60_000; DAY = 1440 * MIN; H4 = 4 * 3600_000
EAT = {"02": 5.94, "1": 4.17, "02v5": 5.94, "1v5": 4.17}; ASK = {"02": 1983, "1": 21744, "02v5": 1983, "1v5": 21744}; NM = {"02": "±0.2 % · V 0.35", "1": "±1 % · V 0.35", "02v5": "±0.2 % · V 0.50", "1v5": "±1 % · V 0.50"}
END = int(pd.Timestamp("2026-11-16").value // 10**6)


def load():
    c = os.path.join(D, "enriched.pkl")
    if os.path.exists(c): return pd.read_pickle(c)
    X = pd.read_pickle(os.path.join(D, "rows_hist.pkl")); X = X[X.m < END].drop_duplicates(["pair", "band", "tag", "m"])
    st = np.array(sorted(int(pd.Timestamp(x).value // 10**6) for x in set(open(os.path.join(D, "blocks_done.txt")).read().split()) - {"SEEN"}))
    X["bl"] = np.searchsorted(st, X.m.values, "right") - 1; X["idx"] = (X.m - st[X.bl.values]) // MIN; X["S"] = X.tag == "S"
    X["key"] = np.where(X.S, X.idx, pd.to_numeric(X.tag.str[1:], errors="coerce").fillna(0)).astype(int); X["h"] = X.m // 3600_000 * 3600_000; X["day"] = X.m // DAY
    xs = pd.read_pickle(os.path.join(D, "xs.pkl")); xs["mv"] = xs.r24.where(xs.v24 >= 5e6).groupby(xs.h).rank(ascending=False)
    # only coins with volume count for breadth
    b = xs[xs.v24 > 0].groupby("h").r1.agg(breadth=lambda v: (v > 0).mean() * 100).reset_index(); X = X.merge(xs[["pair", "h", "vr", "mv"]], on=["pair", "h"], how="left").merge(b, on="h", how="left")
    b5 = pd.read_pickle(os.path.join(D, "btc5m.pkl")); bt = b5.t.values + 300_000; bc = b5.c.values; at = lambda t: bc[np.clip(np.searchsorted(bt, t, "right") - 1, 0, None)]
    m1 = X.m.values + MIN; now = at(m1)
    for k, n in (("btc1h", 1), ("btc4h", 4), ("btc12h", 12), ("btc24h", 24)): X[k] = (now / at(m1 - n * 3600_000) - 1) * 100
    X["btcday"] = (now / at(X.m.values // DAY * DAY) - 1) * 100
    d1 = pd.read_pickle(os.path.join(D, "btc1d.pkl")); e = d1.c.ewm(span=50, adjust=False).mean() - d1.c.ewm(span=200, adjust=False).mean(); td = d1.t.values + DAY; X["btctrend"] = np.sign(e.values[np.searchsorted(td, X.m.values, "right") - 1])
    X["btcema"] = (d1.c / d1.c.ewm(span=20, adjust=False).mean() - 1).mul(100).values[np.searchsorted(td, X.m.values, "right") - 1]
    ep = pd.read_csv(os.path.join(R, "reports/FRENZY_TA_CATALOG_data/episodes_meta.csv")); X["frenzy"] = False
    for p, g in ep.groupby("pair"):
        i = np.nonzero((X.pair == p).values)[0] if p in EPN else []
        if len(i):
            mm = X.m.values[i]; f = np.zeros(len(i), bool)
            for a, s in zip(g.on_ms, g.spike_ms): f |= (mm >= a) & (mm <= s + 72 * 3600_000)
            X.loc[X.index[i], "frenzy"] = f
    X["open15"] = 0
    for nm, g in X[X.S].groupby("band"):
        t = np.sort(g.m.values); X.loc[g.index, "open15"] = np.searchsorted(t, g.m.values, "right") - np.searchsorted(t, g.m.values - 15 * MIN, "left") - 1
    X["net10"] = X.net; X.to_pickle(c); return X


EPN = set(pd.read_csv(os.path.join(R, "reports/FRENZY_TA_CATALOG_data/episodes_meta.csv")).pair)
GR = [("ALL", lambda x: np.ones(len(x), bool)), ("FRENZY", lambda x: x.frenzy.values), ("NON-FRENZY", lambda x: ~x.frenzy.values), ("TOP 50 volume", lambda x: (x.vr <= 50).values), ("rest", lambda x: ~(x.vr <= 50).values), ("LIVE-LIKE HOT", lambda x: ((x.vr <= 60) | (x.mv <= 25) | x.frenzy).values)]


def one(S):
    """one position per coin (next entry after the previous exit)"""
    S = S.sort_values(["pair", "m"]); keep, last, pp = [], 0, None
    for p, m, d in zip(S.pair.values, S.m.values, S.dur.values):
        if p != pp: pp, last = p, -1
        ok = m + 2 * MIN >= last; keep.append(ok)
        if ok: last = m + 2 * MIN + (d + 1) * MIN
    return S[np.array(keep, bool)]


def ci(v, w, n=2000, seed=1):
    g = pd.DataFrame(dict(v=v, w=w)).groupby("w").v.agg(["sum", "size"]).to_numpy(float); rng = np.random.default_rng(seed); i = rng.integers(0, len(g), (n, len(g))) if len(g) else None
    if len(g) < 3: return np.nan, np.nan
    b = g[i, 0].sum(1) / g[i, 1].sum(1); return tuple(np.percentile(b, [2.5, 97.5]))


def wil(k, n, z=1.645): p = k / n; return (p + z*z/2/n - z*np.sqrt(p*(1-p)/n + z*z/4/n/n)) / (1 + z*z/n)


def ctrl(X, K, nm):
    C = X[(X.band == nm) & ~X.S].groupby(["pair", "bl", "key"]).agg(c=("net", "mean")); return K.merge(C, left_on=["pair", "bl", "idx"], right_index=True, how="left")


def line(K):
    n = len(K)
    if n < 10: return dict(n=n)
    v = K.net.values; w = K.m // H4; a = ci(v, w); wr = (v > 0).mean(); W, L = v[v > 0].mean(), -v[v <= 0].mean(); fl = wil((v > 0).sum(), n); be = L / (W + L); kel = fl - (1 - fl) / (W / L); d = (K.net - K.c).dropna(); dc = ci(d.values, K.loc[d.index].m // H4)
    mo = pd.to_datetime(K.m, unit="ms").dt.strftime("%m"); mm = K.net.groupby(mo).mean()
    def conc(col): s = K.net.groupby(K[col]).sum(); return s.abs().max() / abs(s.sum()) if s.sum() else np.nan
    return dict(n=n, wr=wr, avg=v.mean(), lo=a[0], hi=a[1], ctrl=K.c.mean(), dlt=d.mean(), dlo=dc[0], dhi=dc[1], be=be, floor=fl, kelly=kel, mpos=int((mm > 0).sum()), mtot=len(mm), slip20=K.net20.mean(), s5=K.net4.mean(), coins=K.pair.nunique(), days=K.day.nunique(), perday=n / 94, coinc=conc("pair"), dayc=conc("day"), ask=K.ask.median())


def f(d):
    if d["n"] < 10: return f"| {d['n']} | – | | | | | | | | |"
    return f"| {d['n']:,} | {d['perday']:.0f} | {d['wr']:.0%} / {d['be']:.0%} | {d['avg']:+.2f} ({d['lo']:+.2f} … {d['hi']:+.2f}) | {d['ctrl']:+.2f} | {d['dlt']:+.2f} ({d['dlo']:+.2f} … {d['dhi']:+.2f}) | {d['kelly']:+.2f} | {d['mpos']}/{d['mtot']} | {d['slip20']:+.2f} | {d['s5']:+.2f} |"


def main():
    X = load(); HD = "| n | /day | WR / BE | avg % (95 % CI) | random entry | Δ (CI) | Kelly floor | months + | slip .20 | 4 h variant |\n|---|---|---|---|---|---|---|---|---|---|"
    for nm in NM:
        B = X[(X.band == nm) & X.S]; print(f"\n## {NM[nm]} — openers {len(B):,}, coins {B.pair.nunique()}, days {B.day.nunique()}\n| layer · group {HD.splitlines()[0]}\n|---{HD.splitlines()[1]}")
        e, a = B.eat >= EAT[nm], B.ask >= ASK[nm]; L = [("V", np.ones(len(B), bool)), ("+ EATEN", e), ("+ ASK", a), ("all", e & a)] + ([("all, ask ≥ $6k", e & (B.ask >= 6000))] if nm in ("1", "1v5") else [])
        for ln, q in L:
            K = ctrl(X, one(B[np.asarray(q)]), nm); print(f"| {ln} · ALL " + f(line(K)))
        for g, fn in GR[1:]: Z = B[(e & a).values]; print(f"| all · {g} " + f(line(ctrl(X, one(Z[fn(Z)]), nm))))
    print("\nreference: every control minute, per band", X[~X.S].groupby("band").net.mean().round(3).to_dict())
    for nm in ("02", "1"):
        B = X[(X.band == nm) & X.S & (X.eat >= EAT[nm]) & (X.ask >= ASK[nm])]; K = ctrl(X, one(B), nm); K["mo"] = pd.to_datetime(K.m, unit="ms").dt.strftime("%m"); print(f"\nper month {NM[nm]}"); print(K.groupby("mo").agg(n=("net", "size"), wr=("net", lambda v: (v > 0).mean()), avg=("net", "mean"), ctrl=("c", "mean")).round(2).to_string())
        d = line(K); print("concentration coin/day", {k: round(d[k], 2) for k in ("coinc", "dayc")}, "median ask $", round(d["ask"]))
        # path
        w = K.reach >= 1; print("path", {k: f"{len(g)} ({len(g)/len(K):.0%}) avg {g.net.mean():+.2f}" for k, g in (("never worked (<+1 before −3), loser", K[~w & (K.net <= 0)]), ("gave back (≥+1, loser)", K[w & (K.net <= 0)]), ("captured", K[K.net > 0]))}, K.why.value_counts(normalize=True).round(2).to_dict())
        # DCR slot-capped 5
        for inv in (.1, .5):
            Z = K.sort_values("m"); op, r = [], {}
            for m, du, x in zip(Z.m, Z.dur, Z.net):
                op = [o for o in op if o > m]
                if len(op) < 5: ex = m + (du + 3) * MIN; op.append(ex); r[ex // DAY] = r.get(ex // DAY, 0) + x * .24375 * inv * 5 / 100
            s = pd.Series(r).sort_index(); eq = (1 + s).cumprod(); n = 94; print(f"  size {inv}, max 5 open: DCR {(eq.iloc[-1] ** (1 / n) - 1) * 100:+.2f} %/trade-day, max DD {((eq / eq.cummax()) - 1).min():.0%}")
        for lab, key in (("BTC 4 h", "btc4h"),):
            pass


def btc():
    X = load()
    for nm in ("02", "1"):
        B = X[(X.band == nm) & X.S & (X.eat >= EAT[nm]) & (X.ask >= ASK[nm])]; K = ctrl(X, one(B), nm); days = np.sort(K.day.unique()); rng = np.random.default_rng(3)
        print(f"\n# BTC — {NM[nm]}; day units ({len(days)} days). Δ = trade minus random entry of the same coin and day")
        for col, bins in (("btc1h", [-99, -.5, 0, .5, 99]), ("btc4h", [-99, -2, -1, 0, 1, 99]), ("btc12h", [-99, -2, 0, 2, 99]), ("btc24h", [-99, -4, -2, 0, 2, 99]), ("btcday", [-99, -2, 0, 2, 99]), ("btcema", [-99, 0, 99]), ("btctrend", [-2, 0, 2]), ("breadth", [-1, 25, 40, 60, 101]), ("open15", [-1, 5, 15, 40, 99999])):
            K["k"] = pd.cut(K[col], bins); out = []
            for b, g in K.groupby("k"): 
                if len(g) < 5: continue
                dm = g.groupby("day").net.mean(); out.append(f"{b}: n {len(g)} / {g.day.nunique()} d · {(g.net>0).mean():.0%} · {g.net.mean():+.2f} · random {g.c.mean():+.2f} · Δ {(g.net-g.c).mean():+.2f} · day-mean {dm.mean():+.2f}")
            # day rotation p of sign split: net (pos − neg)
            s = K.sort_values("m"); pos = (s[col] > (0 if col.startswith("btc") else s[col].median())).values; y = s.net.values; dd = s.day.values; st = np.unique(dd, return_index=True)[1]; ob = y[pos].mean() - y[~pos].mean() if 0 < pos.sum() < len(pos) else np.nan; nul = [(lambda z: z[pos].mean() - z[~pos].mean())(np.roll(y, -k)) for k in st[1:]]
            print(f"\n{col}: sign split up−down {ob:+.2f}, day-rotation p {(np.abs(nul) >= abs(ob)).mean():.2f}"); print("  " + "\n  ".join(out))


def mk(K, VAR):
    """variable → boolean cut dictionary (median split, top / bottom quintile, sign)"""
    cuts = {}
    for v in VAR:
        x = K[v].astype(float)
        if x.notna().mean() < .8 or x.nunique() < 3: continue
        q = x.quantile([.2, .5, .8]).values; cuts[v + " top 20 %"] = (x >= q[2]).values; cuts[v + " bottom 20 %"] = (x <= q[0]).values; cuts[v + " high half"] = (x > q[1]).values
        if (x < 0).any() and (x > 0).any(): cuts[v + " > 0"] = (x > 0).values
    return cuts


VAR = "hole eat ask med bid bid_norm wall bid1 askbid persist sudden r5 r15 r1h r4h r24 rng60 offhi qv5 buy5 share5 share60 qv60 volr qv24 fund hour open15 frenzy vr btc1h btc4h btc12h btc24h btcday btctrend btcema breadth".split()


def tst(M, y):
    """M: bool cells × n, y: n → t of cell vs rest"""
    n = M.sum(1); s = M @ y; s2 = M @ (y * y); N, S, S2 = len(y), y.sum(), (y * y).sum(); a = s / n; b = (S - s) / (N - n); va = (s2 - n * a * a) / (n - 1); vb = (S2 - s2 - (N - n) * b * b) / (N - n - 1); return (a - b) / np.sqrt(va / n + vb / (N - n)), a, b, n


def wl():
    X = load()
    for nm, lay in (("02", "all"), ("1", "all")):
        B = X[(X.band == nm) & X.S & (X.eat >= EAT[nm]) & (X.ask >= ASK[nm])]; K = ctrl(X, one(B), nm).sort_values("m").reset_index(drop=True); K["worked"] = np.where(K.reach >= 1, 1., 0.); mid = np.sort(K.bl.unique())[len(K.bl.unique()) // 2]
        des = (K.bl < mid).values; print(f"\n# W/L — {NM[nm]} layer all: n {len(K)}, DESIGN {des.sum()} / HOLDOUT {(~des).sum()}; net {K.net[des].mean():+.2f} / {K.net[~des].mean():+.2f}")
        for lab in ("net", "worked"):
            y = K[lab].values.astype(float)
            res = {}
            cs = mk(K[des].reset_index(drop=True), VAR); Kd = K[des]; qn = {}
            # thresholds from DESIGN only, applied to all
            names, Mall = [], []
            for v in VAR:
                x = K[v].astype(float).values; xd = x[des]
                if np.isfinite(xd).mean() < .8 or len(np.unique(xd[np.isfinite(xd)])) < 3: continue
                q = np.nanquantile(xd, [.2, .5, .8]); names += [v + " top20", v + " bot20", v + " high½"]; Mall += [x >= q[2], x <= q[0], x > q[1]]
                if (xd < 0).any() and (xd > 0).any(): names.append(v + " >0"); Mall.append(x > 0)
            Mall = np.array(Mall, float)
            def evaluate(Mf, nms, tag, minn):
                Md, Mh = Mf[:, des], Mf[:, ~des]; ok = (Md.sum(1) >= minn) & ((len(Md[0]) - Md.sum(1)) >= minn); Md, Mh, nm2 = Md[ok], Mh[ok], [n for n, o in zip(nms, ok) if o]; yd, yh = y[des], y[~des]
                t, a, b, n = tst(Md, yd); dd = K.day.values[des]; st = np.unique(dd, return_index=True)[1][1:]; mx = np.array([np.nanmax(np.abs(tst(Md, np.roll(yd, -k))[0])) for k in st]); fam = (mx >= np.nanmax(np.abs(t))).mean()
                th, ah, bh, nh = tst(Mh, yh); sh = np.unique(K.day.values[~des], return_index=True)[1][1:]; Th = np.array([tst(Mh, np.roll(yh, -k))[0] for k in sh]); o = np.argsort(-np.abs(t))[:8]
                print(f"\n[{lab} · {tag}] tests {len(t)}; DESIGN family p of the best {fam:.2f}; DESIGN 95 % null max |t| {np.quantile(mx,.95):.1f}")
                for i in o: print(f"  {nm2[i]}: DESIGN {a[i]:+.2f} vs {b[i]:+.2f} (n {n[i]:.0f}, t {t[i]:+.1f}, fam p {(mx >= abs(t[i])).mean():.2f}) | HOLDOUT {ah[i]:+.2f} vs {bh[i]:+.2f} (n {nh[i]:.0f}, p {(np.abs(Th[:, i]) >= abs(th[i])).mean():.2f}{'' if np.sign(th[i]) == np.sign(t[i]) else ' ✗ sign'})")
                # cells with a positive mean in both halves
                if lab == "net":
                    p = [(nm2[i], a[i], n[i], ah[i], nh[i]) for i in range(len(nm2)) if a[i] > 0 and ah[i] > 0]; print(f"  cells with mean net > 0 in BOTH halves: {len(p)} of {len(nm2)}; best by the weaker half: {sorted(p, key=lambda z: -min(z[1], z[3]))[:5]}")
            evaluate(Mall, names, "1D", 60)
            # 2D median quadrants
            hv = [(v, np.nan_to_num(K[v].astype(float).values, nan=np.nan)) for v in VAR if np.isfinite(K[v].astype(float).values[des]).mean() >= .8 and len(np.unique(K[v].astype(float).values[des])) >= 3]; md = {v: np.nanmedian(x[des]) for v, x in hv}; nm3, M3 = [], []
            for (v1, x1), (v2, x2) in itertools.combinations(hv, 2):
                for s1, s2 in itertools.product((1, 0), (1, 0)): nm3.append(f"{v1} {'high' if s1 else 'low'} ∧ {v2} {'high' if s2 else 'low'}"); M3.append(((x1 > md[v1]) == s1) & ((x2 > md[v2]) == s2) & np.isfinite(x1) & np.isfinite(x2))
            evaluate(np.array(M3, np.float32), nm3, "2D quadrants", 60)


if __name__ == "__main__": {"main": main, "btc": btc, "wl": wl}[sys.argv[1]]()
