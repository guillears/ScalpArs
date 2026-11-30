#!/usr/bin/env python3
"""BTC 4 h <= -2 % slice of the ask-vacuum histories (post-hoc, descriptive): day CI, same-bucket random minutes, first-5-slots, halves, and how often 4 sampled days look like the seen ones."""
import importlib.util, os, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore"); R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sp = importlib.util.spec_from_file_location("Q", os.path.join(R, "scripts", "ASK_VACUUM_BT_2026-11-30_report.py")); Q = importlib.util.module_from_spec(sp); sp.loader.exec_module(Q); MIN = 60000
Y = Q.load(); X = pd.read_pickle(os.path.join(Q.D, "deep_enr.pkl")); P = X[X.S]; rl = (P.mv <= 40) | (P.vr <= 15); Dd = (P.eat >= 3.64) & (P.ask >= 6000)
sets = {"deep D · ALL": (Q.one(P[Dd]), X[~X.S]), "deep D · RECORDER-LIKE": (Q.one(P[Dd & rl]), X[~X.S & ((X.mv <= 40) | (X.vr <= 15))]), "0.2 % all · ALL": (Q.one(Y[(Y.band == "02") & Y.S & (Y.eat >= 5.94) & (Y.ask >= 1983)]), Y[(Y.band == "02") & ~Y.S])}
def cap(K, n=5):
    op, k = [], []
    for m, d in zip(K.m.values, K.dur.values):
        op = [o for o in op if o > m]; k.append(len(op) < n)
        if k[-1]: op.append(m + (d + 3) * MIN)
    return K[np.array(k, bool)]
for nm, (K, C) in sets.items():
    print("\n##", nm); C = C.drop_duplicates(["pair", "m"])
    for lab, f in (("BTC 4 h ≤ −2", lambda x: x.btc4h <= -2), ("BTC 4 h ≤ −2 and daily up trend" , None),):
        if f is None: continue
        g, c = K[f(K)].sort_values("m"), C[f(C)]; a = Q.ci(g.net.values, g.day); dm = g.groupby("day").net.mean(); cm = c.groupby("day").net.mean(); j = (dm - cm).dropna(); e = Q.ci(j.values, j.index); ds = g.groupby("day").net.sum()
        print(f"{lab}: {len(g)} trades · {g.day.nunique()} days · {(g.net>0).mean():.0%} · {g.net.mean():+.2f} day-CI {a[0]:+.2f} … {a[1]:+.2f} | days + {(dm>0).sum()}/{len(dm)} · day-mean {dm.mean():+.2f} | random same bucket {c.net.mean():+.2f} (n {len(c)}, days + {(cm>0).sum()}/{len(cm)}) | paired Δ {j.mean():+.2f} ({e[0]:+.2f} … {e[1]:+.2f}) | without best day {g[g.day!=ds.idxmax()].net.mean():+.2f} | without best 2 {g[~g.day.isin(ds.nlargest(2).index)].net.mean():+.2f} | halves {g[g.bl<23].net.mean():+.2f} / {g[g.bl>=23].net.mean():+.2f} | slip .20 {g.net20.mean():+.2f}")
        k = cap(g); dk = k.groupby("day").net.mean(); ci = Q.ci(k.net.values, k.day); print(f"  first 5 slots only: {len(k)} · {(k.net>0).mean():.0%} · {k.net.mean():+.2f} day-CI {ci[0]:+.2f} … {ci[1]:+.2f} · days + {(dk>0).sum()}/{len(dk)} · without best day {k[k.day!=k.groupby('day').net.sum().idxmax()].net.mean():+.2f}")
    b = K.groupby("bl").net.agg(["size", "sum"]); r = [(b["sum"].iloc[i:i+2].sum() / b["size"].iloc[i:i+2].sum(), b["size"].iloc[i:i+2].sum()) for i in range(len(b) - 1)]; v = np.array([x for x, n in r if n >= 10]); print(f"4-sampled-day stretches (2 neighbouring blocks): {len(v)}; ≥ +1.85: {(v >= 1.85).mean():.0%}; ≥ +1.0: {(v >= 1).mean():.0%}; > 0: {(v > 0).mean():.0%}; worst {v.min():+.2f}, best {v.max():+.2f}; trades per stretch median {np.median([n for x, n in r]):.0f}")
# which of the 20 are recalled by D and their result, vs D trades the recorder did not have
z = pd.read_pickle(os.path.join(Q.D, "seen_z2.pkl")); z = z[z.sl & z.deep]; S = pd.read_pickle(os.path.join(Q.D, "deep_seen.pkl")); S = S[(S.tag == "S") & (S.eat >= 3.64) & (S.ask >= 6000)]
h = [any((S.pair == p) & ((S.m - m).abs() <= 3 * MIN)) for p, m in zip(z.pair, z.minute)]; print("\nthe 20: recalled by D", sum(h), z[h].net24.mean().round(2), "| not recalled", (~np.array(h)).sum(), z[~np.array(h)].net24.mean().round(2))
