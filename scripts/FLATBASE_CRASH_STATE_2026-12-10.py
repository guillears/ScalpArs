#!/usr/bin/env python3
"""FLATBASE × MARKET_CRASH (DL 693) + path decomposition of the 38 real today's-stack fills (research only, no bot change).
PREREG: reports/FLATBASE_CRASH_STATE_2026-12-10_PREREG.md (written before any result). Report: reports/FLATBASE_CRASH_STATE_2026-12-10.md.

Cohorts (today's stack):
  master  = KEPT_LIST_FLATBASE_2026-11-21 MASTER 17 (MASTER_POOL stack_pct; entry = the modelled confirm entry of FLATBASE_ENTRY_TIMING sim.pkl,
            the convention stack_pct uses) + DL 692's 3 re-admitted higher-high skips (ARK / LIGHT / BARD: net = FLATBASE_SL_GRID_1113 SL10,
            entry = the real fill) → 20 · 95 % · +4.19.
  B28     = BATCH28 today_stack FLATBASE kept 15 (re-walked net) + the 3 B28 higher-high skips (ZKC / FLOCK / STABLE, shadow at the 5m open,
            re-walked here) → 18 · 61 % · −1.32.
  backtest = FLATBASE_NOPROGRESS_STOP_2026-11-27_data/base.csv src BT (545; price TP +5 / stop +10 / 72 h era).
Crash state = services/market_crash.py rule on closed 1h bars (study version of BATCH28_CRASH_MULTI, recomputed on the 2024-01 → 12-09 BTC / ETH
1h series for warm-up; parity vs crash_multi_state.pkl printed). R1 = state at entry, R2 = ON in any of the 24 closed hours before entry.
Usage: venv/bin/python -I scripts/FLATBASE_CRASH_STATE_2026-12-10.py"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
import scout_fb_net_tp_653 as FB  # noqa: E402
import path_labels as PL  # noqa: E402
from services import distribution as DI  # noqa: E402

D28 = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
OUT = os.path.join(R, "reports", "FLATBASE_CRASH_STATE_2026-12-10_data")
os.makedirs(OUT, exist_ok=True)
HR, DAY, BAR = 3_600_000, 86_400_000, 300_000
X = 0.2 * 0.24375 * 5            # one size 0.2 → fraction of the account per fill (× net % / 100)
rng = np.random.default_rng(1210)
NB = 10_000
ms = lambda s: int(pd.Timestamp(str(s)[:19]).value // 10**6)
P = []                            # printed lines → also saved to OUT/tables.txt


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    P.append(s)


# ───────────────────────── cohorts
m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False)
kl = pd.read_csv(os.path.join(R, "reports", "KEPT_LIST_FLATBASE_2026-11-21.csv"))
kl = kl[kl.block == "MASTER"]
m["k"] = m.opened_at.astype(str).str[:19]
M = m[m.entry_strategy == "FLATBASE_SHORT"].merge(kl[["pair", "k"]], on=["pair", "k"]).drop_duplicates(["pair", "k"])
sim = pd.read_pickle(os.path.join(R, "reports", "FLATBASE_ENTRY_TIMING_2026-11-26_data", "sim.pkl"))
sim = sim[(sim.src == "MASTER") & (sim["var"] == "LIVE")]
rows = []
used = set()
for r in M.itertuples():
    t0 = ms(r.opened_at)
    c = sim[(sim.pair == r.pair) & (sim.ep_t >= t0 - HR) & (sim.ep_t <= t0 + 2 * DAY)]
    c = c[~c.index.isin(used)].sort_values("ep_t")
    assert len(c), (r.pair, r.opened_at)
    s = c.iloc[0]
    used.add(s.name)
    rows.append(dict(src="master", era=r.era, pair=r.pair, te=int(s.te), E=float(s.E), net=float(r.stack_pct), tx_model=int(s.tx), real_te=t0,
                     kind="kept (modelled confirm entry)"))
GRID = dict(ARKUSDT=4.94, LIGHTUSDT=4.94, BARDUSDT=-10.09)        # FLATBASE_SL_GRID_1113_rows.csv SL10 (the DL 671 / 692 "−10.1 / +4.9 / +4.9")
for r in m[(m.entry_strategy == "FLATBASE_SHORT") & m.pair.isin(list(GRID)) & ~m.stack_keep.astype(bool)].itertuples():
    rows.append(dict(src="master", era=r.era, pair=r.pair, te=ms(r.opened_at), E=float(r.entry_price), net=GRID[r.pair], tx_model=np.nan,
                     real_te=ms(r.opened_at), kind="HH re-admitted (real fill)"))
o = pd.read_csv(os.path.join(R, "reports", "BASELINE28_batch1117-1209_orders.csv"), low_memory=False)
o = o[(o.entry_strategy == "FLATBASE_SHORT") & (o.status == "CLOSED")]
o["k"] = o.opened_at.str[:19]
T = pd.read_csv(os.path.join(D28, "today_stack.csv"))
T = T[(T.s == "FLATBASE_SHORT") & T.blk.isna()]
T["k"] = pd.to_datetime(T.op, format="mixed").dt.strftime("%Y-%m-%dT%H:%M:%S")
T["clm"] = [ms(x) for x in pd.to_datetime(T.cl, format="mixed")]
Bq = o.merge(T[["pair", "k", "net", "clm"]], on=["pair", "k"])
for r in Bq.itertuples():
    rows.append(dict(src="B28", era="B28", pair=r.pair, te=ms(r.opened_at), E=float(r.entry_price), net=float(r.net), tx_model=np.nan, real_te=ms(r.opened_at),
                     kind="kept (real fill)"))
for p, t in (("ZKCUSDT", "2026-11-19 03:55"), ("FLOCKUSDT", "2026-11-24 03:55"), ("STABLEUSDT", "2026-12-04 15:55")):
    w = FB.walk_fill(p, ms(t), None, entry="open")
    k = (p, ms(t) // BAR * BAR)
    E = float(FB._PATHS[k][1][int(np.searchsorted(FB._PATHS[k][0], k[1]))])
    rows.append(dict(src="B28", era="B28", pair=p, te=ms(t), E=E, net=float(w["NTP_PSL_net"]), tx_model=ms(t) + float(w["NTP_PSL_hold"]) * HR,
                     real_te=ms(t), kind="HH re-admitted (shadow at the 5m open)"))
F = pd.DataFrame(rows)

# re-walk every real cohort row on today's exit from its own entry (path + close time + REACH); parity vs the cohort net
wk = []
for r in F.itertuples():
    ent = "open" if "shadow" in r.kind else "fill"
    w = FB.walk_fill(r.pair, r.te, None if ent == "open" else r.E, entry=ent)
    if not isinstance(w, dict):
        wk.append(dict(w_net=np.nan, w_why=str(w), w_hold=np.nan, reach=np.nan, best72=np.nan))
        continue
    b0 = r.te // BAR * BAR + (0 if ent == "open" else BAR)
    t, oo, h, l, c = FB._PATHS[(r.pair, b0)][:5]
    i0 = int(np.searchsorted(t, b0))
    j = int(np.searchsorted(t, b0 + 72 * HR))                       # exit-independent: the 72 h path from the entry bar
    fav = (1 - l[i0:j] / r.E) * 100
    adv = (h[i0:j] / r.E - 1) * 100
    hit = np.flatnonzero(adv >= 10.0)                                 # the +10 % price stop (gross)
    reach = float(np.max(fav[:hit[0] + 1])) if len(hit) else float(np.max(fav))   # REACH = best move our way before the stop / 72 h
    wk.append(dict(w_net=float(w["NTP_PSL_net"]), w_why=w["NTP_PSL_why"], w_hold=float(w["NTP_PSL_hold"]), reach=reach, best72=float(np.max(fav))))
F = pd.concat([F.reset_index(drop=True), pd.DataFrame(wk)], axis=1)
F["tx"] = np.where(F.tx_model.notna(), F.tx_model, F.te + F.w_hold * HR)
# ⚠ parity note: BATCH28_TODAY_STACK_2026-12-09 set the Flatbase close as te + NTP_PSL_hold × 60 000 (hold is in HOURS) → its FB closes sit minutes
# after entry; here every B28 close = entry + the walk hold in hours (the net is unchanged, w_net == net)
dx = (F.src == "B28") & ~F.kind.str.contains("shadow")
say_later = f"B28 close-time parity: today_stack.csv FB closes are {int((dx).sum())} fills at entry + hold MINUTES (hold is hours) — corrected here"
F["W"] = F.net > 0

say("## 0 · Reproduction")
for s, g in F.groupby("src", sort=False):
    say(f"{s}: {len(g)} · {g.W.mean():.0%} · {g.net.mean():+.2f} %/fill · Σ {g.net.sum():+.1f}")
sw = F[np.sign(F.w_net) != np.sign(F.net)]
say(f"re-walk parity (today's exit from each row's own entry): sign agrees {len(F) - len(sw)} / {len(F)}; disagree: "
    + (", ".join(f"{a} {b} cohort {c:+.1f} vs walk {d:+.1f}" for a, b, c, d in zip(sw.src, sw.pair, sw.net, sw.w_net)) or "none"))

B = pd.read_csv(os.path.join(R, "reports", "FLATBASE_NOPROGRESS_STOP_2026-11-27_data", "base.csv"))
B = B[B.src == "BT"].copy()
B = B.assign(src="backtest", era=pd.to_datetime(B.te, unit="ms").dt.strftime("%Y-H") + np.where(pd.to_datetime(B.te, unit="ms").dt.month <= 6, "1", "2"))
B["W"] = B.net > 0
say(say_later)
say(f"backtest: {len(B)} · {B.W.mean():.0%} · {B.net.mean():+.2f} %/fill (exit era: price TP +5 / stop +10 / 72 h)")

# ───────────────────────── crash state (study version of services/market_crash.py)
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
b = pd.read_pickle(os.path.join(D28, "btc_1h_2024hl.pkl")).drop_duplicates("t").set_index("t").sort_index()
e = pd.read_pickle(os.path.join(D28, "eth_1h_2024hl.pkl")).drop_duplicates("t").set_index("t").sort_index().reindex(b.index).ffill()
d = pd.read_pickle(os.path.join(D28, "btc_1d_2023.pkl")).drop_duplicates("t").set_index("t").sort_index()
d["bear"] = ema(d.c, 50) < ema(d.c, 200)
b["c1"] = (b.c / b.h.rolling(24).max() - 1) * 100 <= -5
b["c2"] = b.c < ema(b.c, 50)
jd = np.clip(np.searchsorted(d.index.values, (b.index.values // DAY) * DAY - DAY, side="right") - 1, 0, len(d) - 1)
b["c3"] = d.bear.values[jd]
rv = np.log(b.c).diff().rolling(24).std() * np.sqrt(24)
b["c4"] = rv >= 2 * rv.rolling(720).median()
b["c5"] = (e.c / e.h.rolling(24).max() - 1) * 100 <= -5
b["crash"] = b.c1 & b.c2 & b.c3 & (b.c4 | b.c5)
ref = pd.read_pickle(os.path.join(D28, "crash_multi_state.pkl"))
ov = ref.index[ref.index >= ms("2025-01-15")]
mis = int((b.crash.reindex(ov).fillna(False).values != ref.crash.reindex(ov).values).sum())
say(f"crash state parity vs crash_multi_state.pkl (2025-01-15 → 12-09, {len(ov):,} h): {mis} mismatches · ON {b.crash.mean():.1%} of hours since 2024-01")
t_h = b.index.values
on = b.crash.values
wid = np.full(len(on), -1)
n = -1
prev = -10**18
for i, (ti, x) in enumerate(zip(t_h, on)):
    if x:
        if ti - prev > 6 * HR:
            n += 1
        wid[i] = n
        prev = ti
say(f"crash episodes (gaps ≤ 6 h merged) 2024-01 → 2026-12-09: {n + 1}")


def state(te):
    te = np.asarray(te, "int64")
    i = np.clip(np.searchsorted(t_h, (te // HR) * HR - HR, side="right") - 1, 0, len(t_h) - 1)   # the bar CLOSED at the entry hour
    r1 = on[i]
    w1 = np.where(r1, wid[i], -1)
    r2 = np.zeros(len(te), bool)
    w2 = np.full(len(te), -1)
    for k, ii in enumerate(i):
        seg = slice(max(ii - 23, 0), ii + 1)
        if on[seg].any():
            r2[k] = True
            w2[k] = wid[seg][on[seg]][-1]
    return r1, w1, r2, w2


D1 = [[int(t), r.c, r.h, r.c, r.c] for t, r in d.iterrows()]
for df in (F, B):
    a1, b1, a2, b2 = state(df.te.values)
    df["R1"], df["ep1"], df["R2"], df["ep2"] = a1, b1, a2, b2
    df["day"] = (df.te // DAY).astype("int64")
    df["dd30"] = [DI.btc_dd30(D1, int(t)) for t in df.te]
    df["FB_CRASH"] = df.dd30.astype(float) <= -20
B["tx"] = B.tx.astype("int64")
F.to_csv(os.path.join(OUT, "cohort_real.csv"), index=False)
B[["pair", "te", "tx", "net", "era", "R1", "ep1", "R2", "ep2", "dd30", "FB_CRASH"]].to_csv(os.path.join(OUT, "cohort_bt.csv"), index=False)

# ───────────────────────── statistics
REAL = F
w_, l_ = REAL.net[REAL.W].mean(), -REAL.net[~REAL.W].mean()
BE = l_ / (w_ + l_)
say(f"\nsleeve breakeven WR on the 38 real kept fills: avg win {w_:+.2f} · avg loss {-l_:+.2f} → BE {BE:.1%}")
bw, bl = B.net[B.W].mean(), -B.net[~B.W].mean()
say(f"backtest breakeven WR: {bl / (bw + bl):.1%}")


def clusters(df, rd):
    ep = df[f"ep{rd[1]}"].values
    return np.where(df[rd].values, "E" + ep.astype(str), "D" + df.day.astype(str).values)


def boot_mean(net, cl):
    u = pd.Series(net).groupby(cl)
    S, N = u.sum().values, u.size().values
    k = len(S)
    if k == 0:
        return np.nan, np.nan, np.nan
    idx = rng.integers(0, k, (NB, k))
    mu = S[idx].sum(1) / N[idx].sum(1)
    return np.percentile(mu, 5), np.percentile(mu, 95), (mu < 0).mean()


def boot_diff(df, rd):
    cl = clusters(df, rd)
    z = df[rd].values
    if z.sum() == 0 or (~z).sum() == 0:
        return np.nan, np.nan
    a = pd.Series(df.net.values[z]).groupby(cl[z])
    c = pd.Series(df.net.values[~z]).groupby(cl[~z])
    Sa, Na, Sc, Nc = a.sum().values, a.size().values, c.sum().values, c.size().values
    ia = rng.integers(0, len(Sa), (NB, len(Sa)))
    ic = rng.integers(0, len(Sc), (NB, len(Sc)))
    dd = Sa[ia].sum(1) / Na[ia].sum(1) - Sc[ic].sum(1) / Nc[ic].sum(1)
    return np.percentile(dd, 5), np.percentile(dd, 95)


def null_p(df, rd):
    """labels permuted over clusters (crash episodes + non-crash days), one-sided: P(null diff ≤ observed)."""
    cl = clusters(df, rd)
    z = df[rd].values
    if z.sum() == 0 or (~z).sum() == 0:
        return np.nan, np.nan
    g = pd.DataFrame(dict(cl=cl, net=df.net.values, z=z)).groupby("cl").agg(S=("net", "sum"), N=("net", "size"), z=("z", "first"))
    S, N, Z = g.S.values, g.N.values, g.z.values
    obs = S[Z].sum() / N[Z].sum() - S[~Z].sum() / N[~Z].sum()
    k = Z.sum()
    cnt = 0
    for _ in range(NB):
        pz = np.zeros(len(S), bool)
        pz[rng.choice(len(S), k, replace=False)] = True
        if S[pz].sum() / N[pz].sum() - S[~pz].sum() / N[~pz].sum() <= obs + 1e-12:
            cnt += 1
    return obs, cnt / NB


def cell(g):
    return f"{len(g)} · {g.W.mean():.0%} · {g.net.mean():+.2f} · Σ {g.net.sum():+.1f}" if len(g) else "0"


def conc(g):
    L = g[g.net < 0]
    if not len(L):
        return "no loss"
    by = L.groupby("pair").net.sum().sort_values()
    return f"top pair {by.index[0]} {by.iloc[0] / L.net.sum():.0%} of the loss"


SRC = [("master", F[F.src == "master"]), ("B28", F[F.src == "B28"]), ("real (master + B28)", F), ("backtest", B)]
bar_rows = []
for rd in ("R1", "R2"):
    say(f"\n## {rd} — {'crash state at entry' if rd == 'R1' else 'crash ON in any of the 24 h before entry'}")
    say("| source | crash: N · WR · avg % · Σ | crash episodes (positive) | not crash: N · WR · avg % · Σ | crash avg 90 % CI (episode bootstrap) | P(avg < 0) | diff crash − rest 90 % CI | null p (one-sided) | concentration |")
    say("|---|---|---|---|---|---|---|---|---|")
    for name, g in SRC:
        z = g[rd].values
        cg, ng = g[z], g[~z]
        eps = cg.groupby(f"ep{rd[1]}").net.sum()
        lo, hi, pneg = boot_mean(cg.net.values, cg[f"ep{rd[1]}"].values)
        dlo, dhi = boot_diff(g, rd)
        obs, p = null_p(g, rd)
        top_ep = (cg[cg.net < 0].groupby(f"ep{rd[1]}").net.sum().min() / cg.net[cg.net < 0].sum()) if (cg.net < 0).any() else np.nan
        say(f"| {name} | {cell(cg)} | {len(eps)} ({int((eps > 0).sum())}) | {cell(ng)} | {lo:+.2f} … {hi:+.2f} | {pneg:.2f} | "
            f"{dlo:+.2f} … {dhi:+.2f} | {p:.3f} (×2 family {min(1, 2 * p):.3f}) | {conc(cg)}; top episode {top_ep:.0%} of the loss |"
            if len(cg) else f"| {name} | 0 | 0 | {cell(ng)} | – | – | – | – | – |")
        if len(cg):
            bw_ = (cg.W.mean() < BE) if name != "backtest" else (cg.W.mean() < bl / (bw + bl))
            bar_rows.append(dict(read=rd, source=name, N=len(cg), WR=cg.W.mean(), avg=cg.net.mean(), windows=len(eps),
                                 b1=bool(bw_), b2=bool(hi < 0), b3=bool(len(eps) >= 8 and (np.nan_to_num(top_ep) < 0.5)), b4=bool(len(cg) >= 15)))
say("\n## Locked expectancy bar on the blocked cohort (① WR < BE · ② 95 % one-sided bootstrap avg < 0 · ③ ≥ 8 windows, none ≥ 50 % of the loss · ④ N ≥ 15)")
say("| read | source | N | WR | avg % | windows | ① | ② | ③ | ④ | pass |")
say("|---|---|---|---|---|---|---|---|---|---|---|")
for r in bar_rows:
    ok = r["b1"] and r["b2"] and r["b3"] and r["b4"]
    say(f"| {r['read']} | {r['source']} | {r['N']} | {r['WR']:.0%} | {r['avg']:+.2f} | {r['windows']} | {'✓' if r['b1'] else '✗'} | {'✓' if r['b2'] else '✗'} | "
        f"{'✓' if r['b3'] else '✗'} | {'✓' if r['b4'] else '✗'} | {'PASS' if ok else 'fail'} |")


# ───────────────────────── before → after (one size 0.2)
def path(g, d0, d1):
    D = pd.date_range(d0, d1)
    cl = pd.to_datetime(g.tx.astype("int64"), unit="ms").dt.normalize()
    r = (g.net.values * X / 100)
    r = pd.Series(r, index=cl.values).groupby(level=0).sum().reindex(D).fillna(0)
    eq = np.r_[1, (1 + r.values).cumprod()]
    return (eq[-1] ** (1 / len(D)) - 1) * 100, (eq / np.maximum.accumulate(eq) - 1).min() * 100, r.min() * 100


allm = m.assign(o=pd.to_datetime(m.opened_at.astype(str).str[:19], errors="coerce"), c=pd.to_datetime(m.closed_at.astype(str).str[:19], errors="coerce"))
span = allm.groupby("era").agg(d0=("o", "min"), d1=("c", "max"))
blocks = []
for era in sorted(F[F.src == "master"].era.unique()):
    blocks.append((f"master {era}", F[(F.src == "master") & (F.era == era)], span.loc[era, "d0"].normalize(), span.loc[era, "d1"].normalize()))
blocks.append(("B28", F[F.src == "B28"], pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-09")))
bd0 = pd.to_datetime(B.te.min(), unit="ms").normalize()
bd1 = pd.to_datetime(B.tx.max(), unit="ms").normalize()
blocks.append(("backtest", B, bd0, bd1))
say("\n## Before → after (block the read; one size 0.2, DCR-cal %/day over every calendar day, max DD %, worst day %) · ⚠ B28 in-sample")
say("| block | days | before N · avg · DCR · DD · worst | after R1 | after R2 | after FB_CRASH (rejected DL 652) |")
say("|---|---|---|---|---|---|")
for name, g, d0, d1 in blocks:
    nd = (d1 - d0).days + 1
    out = [f"{len(g)} · {g.net.mean():+.2f} · {path(g, d0, d1)[0]:+.3f} · {path(g, d0, d1)[1]:.1f} · {path(g, d0, d1)[2]:.1f}"]
    for rd in ("R1", "R2", "FB_CRASH"):
        k = g[~g[rd].astype(bool)]
        a, dd, wd = path(k, d0, d1)
        out.append(f"{len(k)} · {k.net.mean():+.2f} · {a:+.3f} · {dd:.1f} · {wd:.1f}" if len(k) else "0")
    say(f"| {name} | {nd} | " + " | ".join(out) + " |")

say("\n## Winners each rule would cut (blocked W / blocked total)")
say("| source | R1 | R2 | FB_CRASH |")
say("|---|---|---|---|")
for name, g in SRC:
    say(f"| {name} | " + " | ".join(f"{int((g[rd].astype(bool) & g.W).sum())} W / {int(g[rd].astype(bool).sum())} (Σ {g.net[g[rd].astype(bool)].sum():+.1f})" for rd in ("R1", "R2", "FB_CRASH")) + " |")

say("\n## Leave-one-out on the blocked fills (Σ Δ net % of blocking = − Σ blocked)")
import review_math as RMx  # noqa: E402
for name, g in SRC:
    for rd in ("R1", "R2"):
        z = g[g[rd].astype(bool)]
        if len(z):
            say(f"- {name} {rd}: " + RMx.loo_text(list(-z.net.values), [f"{p} {pd.to_datetime(t, unit='ms'):%m-%d}" for p, t in zip(z.pair, z.te)]))

# per half-year in the backtest (consistency)
say("\n## Backtest per half-year: crash (R1 | R2) vs rest")
say("| half | N | R1 crash | R2 crash | rest (R2 off) |")
say("|---|---|---|---|---|")
for h, g in B.groupby("era"):
    say(f"| {h} | {len(g)} | {cell(g[g.R1])} | {cell(g[g.R2])} | {cell(g[~g.R2])} |")

# ───────────────────────── path decomposition (38 real fills, today's exit)
say("\n## Path decomposition (scripts/path_labels.py on 1m; booked = today's-stack net; +1 % before −10 % within 24 h)")
fr = pd.DataFrame(dict(entry_strategy="FLATBASE_SHORT", pair=F.pair, direction="SHORT", entry_price=F.E,
                       opened_at=pd.to_datetime(F.te, unit="ms").dt.strftime("%Y-%m-%dT%H:%M:%S"),
                       closed_at=pd.to_datetime(F.tx.astype("int64"), unit="ms").dt.strftime("%Y-%m-%dT%H:%M:%S"),
                       pnl_percentage=F.net, close_reason=np.where(F.net < 0, "STOP_LOSS", "FRENZY_TP")))
notes = []
PL.label_frame(fr, fetch=True, notes=notes)          # only to fetch missing 1m windows (budgeted); facts recomputed below WITHOUT the shared cache
for x in notes:                                      # (its key has no entry price: a stale entry for MEME 12-02 was found and bypassed)
    say("  note:", x)
import scout_willy_timecap as WT  # noqa: E402
Y = PL.stop_y("FLATBASE_SHORT", PL._stop_table(exports_key=tuple(PL._exports())))[0]
gl, ll, rl = [], [], []
for r in fr.itertuples():
    te_, tc_ = PL._ms(r.opened_at), PL._ms(r.closed_at)
    fa = PL.label_from_bars(WT.load_1m(r.pair), te_, tc_, r.entry_price, "SHORT", r.pnl_percentage, PL.ENTRY_X, Y, stopped=r.pnl_percentage < 0)
    gl.append(PL.finish(fa, r.pnl_percentage)["group"]); ll.append(fa["label"]); rl.append(fa["reach"])
F["group"], F["label"], F["reach24"] = gl, ll, rl
say(f"(Y = {Y:g} % gross, {PL.ENTRY_X:g} % = WORKED; 24 h horizon for the entry label)")
F["acct"] = F.net * X
say("| group | master N · acct % (one size 0.2) | B28 N · acct % |")
say("|---|---|---|")
for gname in PL.GROUPS:
    a, c = F[(F.src == "master") & (F.group == gname)], F[(F.src == "B28") & (F.group == gname)]
    if len(a) or len(c):
        say(f"| {gname} | {len(a)} · {a.acct.sum():+.2f} | {len(c)} · {c.acct.sum():+.2f} |")
for s in ("master", "B28"):
    g = F[F.src == s]
    el = g.acct[g.group.isin(["NEVER_WORKED", "STOPPED_RECOVERED", "DRIFT_LOSS"])].sum()
    xl = g.acct[g.group == "GAVE_BACK"].sum()
    say(f"{s}: entry-side loss {el:+.2f} acct % · exit-side (GAVE_BACK) {xl:+.2f} · next study (DL 406): {PL.next_study(el, xl)}")
say("\nREACH (best gross move our way before the +10 % stop, 5m, over the whole hold) — median [min … max]")
say("| source | winners | losers | losers reaching ≥ +1 / ≥ +2.5 / ≥ +4 % |")
say("|---|---|---|---|")
for s in ("master", "B28"):
    g = F[F.src == s]
    W_, L_ = g.reach[g.W], g.reach[~g.W]
    q = lambda v: f"{v.median():+.1f} [{v.min():+.1f} … {v.max():+.1f}]" if len(v) else "–"
    say(f"| {s} | {len(W_)} · {q(W_)} | {len(L_)} · {q(L_)} | {int((L_ >= 1).sum())} / {int((L_ >= 2.5).sum())} / {int((L_ >= 4).sum())} |")
say("Losers' REACH by crash state (R2): " + " · ".join(f"{'crash' if k else 'no crash'} {len(g)} · median {g.reach.median():+.1f}" for k, g in F[~F.W].groupby("R2")))
F.to_csv(os.path.join(OUT, "cohort_real.csv"), index=False)
with open(os.path.join(OUT, "tables.txt"), "w") as f:
    f.write("\n".join(P) + "\n")
