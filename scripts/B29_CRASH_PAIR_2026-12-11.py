#!/usr/bin/env python3
"""B29 — coin-level (pair) separators INSIDE the BTC bear-crash state, FLATBASE_SHORT + DISTRIBUTION_SHORT. Research only, NO bot change.

Pre-registration: reports/B29_CRASH_PAIR_2026-12-11_PREREG.md (theory, variables, directions, cut rule) — written before any outcome.
Stages:  build  → 1h klines (coin + BTC futures, cached) + features for every fill, NO outcomes read
         quant  → cuts = median of each sleeve's NON-crash fills (outcome-blind), appended to the PREREG addendum
         run    → every read (hypotheses, real batch, outside-crash, exploratory 1D/2D vs a day-block shift null, survivors)
Network (build only): Binance fapi /fapi/v1/klines 1h (limit 1000 = weight 5), reads x-mbx-used-weight-1m, pauses above 900,
stops on 418 / 429; delisted symbols fall back to data.binance.vision monthly 1h klines; missing daily metrics files are fetched
from data.binance.vision (static archive, no API weight).
Inputs: FB reports/B29_FB_PARITY_2026-12-11_data/backtest_extended.csv (mode TODAY) · DIST reports/B29_DIST_PARITY_2026-12-11_data/
selected_rows.csv (kept) + its rows/*.pkl (stamped OI / funding / coin vars) · FB real reports/B29_FB_WL_2026-12-11_data/cohort.csv ·
DIST real reports/B29_DIST_WL_2026-12-11_data/kept_fills_summary.csv + reports/B29_DIST_3D_2026-12-11_data/real_fills_features.csv ·
state reports/B29_SHORT_CRASH_PAUSE_2026-12-11_data/btc_state_daily.csv.
Output: reports/B29_CRASH_PAIR_2026-12-11.md + reports/B29_CRASH_PAIR_2026-12-11_data/.
"""
import glob, io, json, os, sys, time, zipfile
import urllib.request, urllib.error
import numpy as np, pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(R, "reports", "B29_CRASH_PAIR_2026-12-11_data"); os.makedirs(D, exist_ok=True)
KD = os.path.join(D, "k1h"); os.makedirs(KD, exist_ok=True)
MD_NEW = os.path.join(D, "metrics"); os.makedirs(MD_NEW, exist_ok=True)
MD_OLD = os.path.join(R, "reports", "POST_FRENZY_WL_data", "metrics")
PREREG = os.path.join(R, "reports", "B29_CRASH_PAIR_2026-12-11_PREREG.md")
DAY, HR, MIN = 86_400_000, 3_600_000, 60_000
SF = 0.24375
X = dict(FB=.2 * SF * 5, DIST=.5 * SF * 5)
BE = dict(FB=67.0, DIST=35.0)          # breakeven WR of all kept fills (B29_SHORT_CRASH_PAUSE)
RNG = np.random.default_rng(20261211)
UA = {"User-Agent": "research-client/1.0"}

# ── fills ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def load_fills():
    st = pd.read_csv(os.path.join(R, "reports", "B29_SHORT_CRASH_PAUSE_2026-12-11_data", "btc_state_daily.csv"))
    st["d"] = (pd.to_datetime(st.day).astype("datetime64[ms]").astype("int64") // DAY).astype(int)
    paused = set(st.d[st.paused.astype(str) == "True"])
    fb = pd.read_csv(os.path.join(R, "reports", "B29_FB_PARITY_2026-12-11_data", "backtest_extended.csv"))
    fb = fb[fb["mode"] == "TODAY"]
    A = pd.DataFrame(dict(sleeve="FB", src="bt", pair=fb.pair, te=fb.te.astype("int64"), tx=fb.tx.astype("int64"), net=fb.net,
                          key=fb.key, fund=fb.funding_rate_pct))
    ds = pd.read_csv(os.path.join(R, "reports", "B29_DIST_PARITY_2026-12-11_data", "selected_rows.csv"))
    ds = ds[ds.kept.astype(bool)]
    B = pd.DataFrame(dict(sleeve="DIST", src="bt", pair=ds.pair, te=ds.entry_ms.astype("int64"),
                          tx=ds.LIVE_x.fillna(ds.entry_ms + DAY).astype("int64"), net=ds.net, key=ds.pair + "|" + ds.entry_ms.astype(str)))
    c = pd.read_csv(os.path.join(R, "reports", "B29_FB_WL_2026-12-11_data", "cohort.csv"))
    C = pd.DataFrame(dict(sleeve="FB", src=np.where(c.src == "batch", "real", "master"), pair=c.pair, te=c.te.astype("int64"),
                          tx=(c.te + c.w_hold.fillna(0) * HR).astype("int64"), net=c.net, key=c.pair + "|" + c.te.astype(str),
                          fund=c.entry_funding_rate * 100))
    k = pd.read_csv(os.path.join(R, "reports", "B29_DIST_WL_2026-12-11_data", "kept_fills_summary.csv"))
    tms = lambda s: pd.to_datetime(s).astype("datetime64[ms]").astype("int64")
    E = pd.DataFrame(dict(sleeve="DIST", src="real", pair=k.pair, te=tms(k.opened_at), tx=tms(k.closed_at), net=k.net))
    E["key"] = E.pair + "|" + E.te.astype(str)
    F = pd.concat([A, B, C, E], ignore_index=True)
    F["te_day"] = (F.te // DAY).astype(int); F["tx_day"] = (F.tx // DAY).astype(int)
    F["crash"] = F.te_day.isin(paused)
    return F, paused

# ── klines ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
class Budget:
    def __init__(self): self.n = 0
    def get(self, url):
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers=UA)
                with urllib.request.urlopen(req, timeout=30) as r:
                    w = int(r.headers.get("x-mbx-used-weight-1m", "0") or 0)
                    body = r.read()
                if w > 900:
                    time.sleep(61 - time.time() % 60)
                self.n += 1
                return json.loads(body)
            except urllib.error.HTTPError as e:
                if e.code in (418, 429):
                    raise SystemExit(f"STOP: HTTP {e.code} from Binance — budget exceeded, rerun later")
                if e.code == 400:
                    return None                     # invalid symbol (delisted) → archive fallback
                time.sleep(2 + attempt * 3)
            except Exception:
                time.sleep(2 + attempt * 3)
        return None
BUD = Budget()

def vision_month(pair, ym, interval="1h"):
    url = f"https://data.binance.vision/data/futures/um/monthly/klines/{pair}/{interval}/{pair}-{interval}-{ym}.zip"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        x = pd.read_csv(z.open(z.namelist()[0]), header=None)
        if not str(x.iloc[0, 0]).isdigit(): x = x.iloc[1:]
        x = x.iloc[:, [0, 1, 2, 3, 4, 7]].astype(float); x.columns = ["open_time", "o", "h", "l", "c", "qv"]
        x["open_time"] = x.open_time.astype("int64"); return x
    except Exception:
        return None

def fetch_span(pair, a, b):
    rows = []; t = a; dead = False
    while t < b:
        js = BUD.get(f"https://fapi.binance.com/fapi/v1/klines?symbol={pair}&interval=1h&startTime={t}&endTime={b}&limit=1000")
        if js is None: dead = True; break
        if not js: break
        rows += [[int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7])] for r in js]
        t = int(js[-1][0]) + HR
        if len(js) < 1000: break
    x = pd.DataFrame(rows, columns=["open_time", "o", "h", "l", "c", "qv"])
    if dead or len(x) == 0 or x.open_time.min() > a + 48 * HR:
        mons = pd.period_range(pd.to_datetime(a, unit="ms"), pd.to_datetime(b, unit="ms"), freq="M")
        parts = [p for p in (vision_month(pair, str(m)) for m in mons) if p is not None]
        if parts: x = pd.concat([x] + parts)
    return x

def need_spans(T, pre=740 * HR):
    T = sorted(T); sp = []
    for t in T:
        a, b = t - pre, t
        if sp and a <= sp[-1][1] + 24 * HR: sp[-1][1] = max(sp[-1][1], b)
        else: sp.append([a, b])
    return sp

def klines(pair, T):
    fn = os.path.join(KD, f"{pair}.csv"); dn = os.path.join(KD, f"{pair}.done.json")
    have = pd.read_csv(fn) if os.path.exists(fn) else pd.DataFrame(columns=["open_time", "o", "h", "l", "c", "qv"])
    done = json.load(open(dn)) if os.path.exists(dn) else []
    new = []
    for a, b in need_spans(T):
        if any(a >= x and b <= y for x, y in done): continue
        new.append(fetch_span(pair, a, b)); done.append([a, b])
    if new:
        have = pd.concat([have] + new).drop_duplicates("open_time").sort_values("open_time")
        have.to_csv(fn, index=False); json.dump(done, open(dn, "w"))
    have = have.astype(dict(open_time="int64", o=float, h=float, l=float, c=float, qv=float))
    return have.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)

# ── features (one code path, backtest + real) ─────────────────────────────────────────────────────────────────────────────────────
def beta(y, x):
    if len(x) < 20 or np.var(x) <= 0: return np.nan
    return float(np.polyfit(x, y, 1)[0])

def feats(K, B, te):
    """K coin 1h, B btc 1h (indexed by open_time). closed bars only: open_time + 1h ≤ te."""
    k = K[K.open_time + HR <= te]
    if len(k) < 200 or te - (k.open_time.iloc[-1] + HR) > 2 * HR: return {}
    k = k.iloc[-722:]
    b = B.reindex(k.open_time.values)
    c, h, l, qv = k.c.values, k.h.values, k.l.values, k.qv.values
    bc, bh = b.c.values, b.h.values
    n = len(c); o = {}
    def ret(a, lag): return (a[-1] / a[-1 - lag] - 1) * 100 if n > lag and a[-1 - lag] > 0 else np.nan
    for lag, nm in ((24, "24"), (168, "7d"), (720, "30d")):
        o[f"coin_r{nm}"] = ret(c, lag); o[f"btc_r{nm}"] = ret(bc, lag)
        o[f"rs{nm}"] = o[f"coin_r{nm}"] - o[f"btc_r{nm}"]
    w = slice(max(0, n - 720), n)
    o["coin_dd30"] = (c[-1] / np.nanmax(h[w]) - 1) * 100
    o["btc_dd30h"] = (bc[-1] / np.nanmax(bh[w]) - 1) * 100
    o["ddx"] = o["coin_dd30"] - o["btc_dd30h"]
    lo, hi = np.nanmin(l[w]), np.nanmax(h[w])
    o["pos30"] = (c[-1] - lo) / (hi - lo) if hi > lo else np.nan
    o["bounce7d"] = (c[-1] / np.nanmin(l[-168:]) - 1) * 100
    o["btc_bounce7d"] = (bc[-1] / np.nanmin(b.l.values[-168:]) - 1) * 100
    o["vol24"] = float(np.nansum(qv[-24:]))
    rc = np.diff(np.log(c[-169:])) * 100; rb = np.diff(np.log(bc[-169:])) * 100
    ok = np.isfinite(rc) & np.isfinite(rb); rc, rb = rc[ok], rb[ok]
    o["beta_up1h"] = beta(rc[rb > 0], rb[rb > 0]); o["beta_dn1h"] = beta(rc[rb < 0], rb[rb < 0])
    o["beta1h"] = beta(rc, rb)
    o["corr7d"] = float(np.corrcoef(rc, rb)[0, 1]) if len(rc) > 30 else np.nan
    o["vol7d"] = float(np.std(rc)) if len(rc) > 30 else np.nan
    o["idio7d"] = float(np.std(rc - o["beta1h"] * rb)) if np.isfinite(o["beta1h"]) else np.nan
    # 4h bars on UTC 4h boundaries, 14 days
    kk = pd.DataFrame(dict(t=k.open_time.values // (4 * HR), c=c, bc=bc)).iloc[-336:]
    g = kk.groupby("t").last()
    if len(g) > 40:
        r4 = np.diff(np.log(g.c.values)) * 100; b4 = np.diff(np.log(g.bc.values)) * 100
        ok = np.isfinite(r4) & np.isfinite(b4); r4, b4 = r4[ok], b4[ok]
        o["beta_up4h"] = beta(r4[b4 > 0], b4[b4 > 0]) if (b4 > 0).sum() >= 12 else np.nan
    else:
        o["beta_up4h"] = np.nan
    o["btc_rsi1h"] = rsi(bc[-200:])
    o["coin_rsi1h"] = rsi(c[-200:])
    return o

def rsi(a, n=14):
    d = np.diff(a); up = np.where(d > 0, d, 0.0); dn = np.where(d < 0, -d, 0.0)
    if len(d) < n + 1: return np.nan
    au, ad = up[:n].mean(), dn[:n].mean()
    for i in range(n, len(d)):
        au = (au * (n - 1) + up[i]) / n; ad = (ad * (n - 1) + dn[i]) / n
    return 100.0 if ad == 0 else 100 - 100 / (1 + au / ad)

def metrics_file(pair, day):
    for dd in (MD_OLD, MD_NEW):
        fp = os.path.join(dd, f"{pair}.{day}.csv")
        if os.path.exists(fp): return fp
    fp = os.path.join(MD_NEW, f"{pair}.{day}.csv"); miss = fp + ".missing"
    if os.path.exists(miss): return None
    url = f"https://data.binance.vision/data/futures/um/daily/metrics/{pair}/{pair}-metrics-{day}.zip"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        open(fp, "wb").write(z.read(z.namelist()[0])); return fp
    except Exception:
        open(miss, "w").write(""); return None

def oi_aligned(pair, T):
    """OI change at T from the daily metrics files, rows with create_time ≤ T − 5 min only (the B29_FB_3D aligned read)."""
    parts = []
    for dd in (1, 0):
        fp = metrics_file(pair, pd.to_datetime(T - dd * DAY, unit="ms").strftime("%Y-%m-%d"))
        if fp:
            try:
                x = pd.read_csv(fp)
                if "create_time" in x.columns: parts.append(x)
            except Exception:
                pass
    out = dict(oi24=np.nan, oi4=np.nan)
    if not parts: return out
    x = pd.concat(parts); x["ts"] = pd.to_datetime(x.create_time).astype("datetime64[ms]").astype("int64")
    x = x.sort_values("ts").drop_duplicates("ts"); x = x[x.ts <= T - 5 * MIN]
    if not len(x) or T - x.iloc[-1].ts > 2 * HR: return out
    cur = x.iloc[-1]; oi = x.set_index("ts").sum_open_interest_value.astype(float)
    for hrs, key in ((24, "oi24"), (4, "oi4")):
        prev = oi[oi.index <= cur.ts - hrs * HR]
        if len(prev) and cur.ts - hrs * HR - prev.index[-1] <= HR and prev.iloc[-1] > 0:
            out[key] = (cur.sum_open_interest_value / prev.iloc[-1] - 1) * 100
    return out

COIN = ["rs24", "rs7d", "rs30d", "ddx", "pos30", "beta_up1h", "beta_up4h", "beta_dn1h", "vol24", "corr7d", "bounce7d",
        "coin_r24", "coin_r7d", "coin_r30d", "coin_dd30", "beta1h", "vol7d", "idio7d", "coin_rsi1h", "fund", "oi_chg"]
MARKET = ["btc_r24", "btc_r7d", "btc_dd30h", "btc_bounce7d", "btc_rsi1h"]

def build():
    F, _ = load_fills()
    btcT = sorted(F.te.tolist())
    Bk = klines("BTCUSDT", btcT).set_index("open_time")
    rows = []; pairs = sorted(F.pair.unique())
    for i, p in enumerate(pairs):
        G = F[F.pair == p]
        K = klines(p, G.te.tolist())
        for j, r in G.iterrows():
            rows.append(dict(idx=j, **feats(K, Bk, int(r.te))))
        if i % 25 == 0: print(f"  klines {i}/{len(pairs)} · requests {BUD.n}", flush=True)
    Fe = pd.DataFrame(rows).set_index("idx")
    F = F.join(Fe)
    # crowding legs: FB backtest stamped funding + OI 24 h from the aligned metrics read (features.pkl where present, else rebuilt);
    # DIST backtest stamped fund_last / oi_chg4h (its rows); real DIST from the B29_DIST_3D rebuild; real FB funding stamp + aligned OI.
    fp = pd.read_pickle(os.path.join(R, "reports", "B29_FB_3D_2026-12-11_data", "features.pkl"))[["key", "oi_chg_24h"]]
    F = F.merge(fp, on="key", how="left")
    rp = pd.concat([pd.read_pickle(f)[["pair", "entry_ms", "oi_chg4h", "fund_last"]]
                    for f in glob.glob(os.path.join(R, "reports", "B29_DIST_PARITY_2026-12-11_data", "rows", "*.pkl"))]).drop_duplicates(["pair", "entry_ms"])
    rp["key"] = rp.pair + "|" + rp.entry_ms.astype(str)
    F = F.merge(rp[["key", "oi_chg4h", "fund_last"]], on="key", how="left")
    rr = pd.read_csv(os.path.join(R, "reports", "B29_DIST_3D_2026-12-11_data", "real_fills_features.csv"))
    rr["te"] = pd.to_datetime(rr.opened_at).astype("datetime64[ms]").astype("int64"); rr["key"] = rr.pair + "|" + rr.te.astype(str)
    F = F.merge(rr[["key", "oi_chg4h", "fund_last"]].rename(columns={"oi_chg4h": "oi4_r", "fund_last": "fund_r"}), on="key", how="left")
    F["fund"] = np.where(F.sleeve == "DIST", F.fund_last.fillna(F.fund_r), F.fund)
    F["oi_chg"] = np.where(F.sleeve == "DIST", F.oi_chg4h.fillna(F.oi4_r), F.oi_chg_24h)
    miss = (F.sleeve == "FB") & F.oi_chg.isna()
    for j in F.index[miss]:
        F.loc[j, "oi_chg"] = oi_aligned(F.pair[j], int(F.te[j]))["oi24"]
    F = F.drop(columns=["oi_chg_24h", "oi_chg4h", "fund_last", "oi4_r", "fund_r"])
    # exploratory-only stamped coin vars (DIST rows; market-wide excluded per screen_vars)
    sv = pd.read_csv(os.path.join(R, "reports", "B29_DIST_3D_2026-12-11_data", "screen_vars.csv"))
    cv = [v for v, m in zip(sv["var"], sv.market_wide) if not m and v not in ("fund_last", "oi_chg4h", "vol24")]
    rp2 = pd.concat([pd.read_pickle(f) for f in glob.glob(os.path.join(R, "reports", "B29_DIST_PARITY_2026-12-11_data", "rows", "*.pkl"))])
    cv = [v for v in cv if v in rp2.columns]
    rp2 = rp2[["pair", "entry_ms"] + cv].drop_duplicates(["pair", "entry_ms"]); rp2["key"] = rp2.pair + "|" + rp2.entry_ms.astype(str)
    F = F.merge(rp2.drop(columns=["pair", "entry_ms"]).add_prefix("st_").rename(columns={"st_key": "key"}), on="key", how="left")
    F.drop(columns=["net"]).to_csv(os.path.join(D, "features_no_outcome.csv"), index=False)
    F.to_pickle(os.path.join(D, "features.pkl"))
    print(f"build done · {len(F)} fills · Binance requests {BUD.n}")

# ── quant: cuts from NON-crash fills (outcome-blind) ──────────────────────────────────────────────────────────────────────────────
HYP = [("H1a held up vs BTC 24 h", "rs24", "high", 0.0), ("H1b held up vs BTC 7 d", "rs7d", "high", 0.0),
       ("H1c held up vs BTC 30 d", "rs30d", "high", 0.0), ("H2a crashed more than BTC", "ddx", "low", None),
       ("H2b near its 30-day low", "pos30", "low", None), ("H3a squeezed on BTC up bars (1 h)", "beta_up1h", "high", 1.0),
       ("H3b squeezed on BTC up bars (4 h)", "beta_up4h", "high", 1.0), ("H3c does not follow BTC down", "beta_dn1h", "low", None),
       ("H5 thin coin", "vol24", "low", None), ("H6 idiosyncratic coin", "corr7d", "low", 0.5), ("H7 relief rally on the coin", "bounce7d", "high", None)]

def quant():
    F = pd.read_csv(os.path.join(D, "features_no_outcome.csv"))
    cuts = {}
    for s in ("FB", "DIST"):
        N = F[(F.sleeve == s) & (F.src == "bt") & ~F.crash]
        cuts[s] = {v: float(N[v].median()) for v in COIN + MARKET if v in N}
        cuts[s].update({f"{v}__t1": float(N[v].quantile(1 / 3)) for v in COIN + MARKET if v in N})
        cuts[s].update({f"{v}__t2": float(N[v].quantile(2 / 3)) for v in COIN + MARKET if v in N})
        for v in [c for c in F.columns if c.startswith("st_")]:
            cuts[s][v] = float(N[v].median()); cuts[s][f"{v}__t1"] = float(N[v].quantile(1 / 3)); cuts[s][f"{v}__t2"] = float(N[v].quantile(2 / 3))
    json.dump(cuts, open(os.path.join(D, "cuts.json"), "w"), indent=1)
    txt = open(PREREG).read()
    if "Frozen cuts (non-crash medians)" not in txt:
        L = ["", f"Frozen cuts (non-crash medians), written {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC by `quant`, before `run`:", "",
             "| variable | FB cut | DIST cut | theory cut |", "|---|---|---|---|"]
        for nm, v, side, th in HYP:
            L.append(f"| {v} ({nm}, zone {side}) | {cuts['FB'][v]:.4g} | {cuts['DIST'][v]:.4g} | {'' if th is None else th} |")
        L.append("| H4 crowding | funding < 0 ∧ OI change > 0 | same | sign rule |")
        open(PREREG, "a").write("\n".join(L) + "\n")
    print("quant done")

# ── stats helpers ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def nwa(x):
    x = np.asarray(x, float)
    return f"{len(x)} · {(x > 0).mean():.0%} · {x.mean():+.2f}" if len(x) else "0"

def boot_delta(net, day, z, n=4000):
    net, day, z = np.asarray(net, float), np.asarray(day), np.asarray(z, bool)
    if z.sum() == 0 or (~z).sum() == 0: return (np.nan, np.nan)
    u = np.unique(day); I = [np.where(day == d)[0] for d in u]
    sz = np.array([net[i][z[i]].sum() for i in I]); cz = np.array([z[i].sum() for i in I])
    sr = np.array([net[i][~z[i]].sum() for i in I]); cr = np.array([(~z[i]).sum() for i in I])
    k = RNG.integers(0, len(u), (n, len(u)))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = sz[k].sum(1) / cz[k].sum(1) - sr[k].sum(1) / cr[k].sum(1)
    d = d[np.isfinite(d)]
    return tuple(np.percentile(d, (5, 95))) if len(d) else (np.nan, np.nan)

def boot_mean(net, day, n=4000, q=(2.5, 97.5)):
    net, day = np.asarray(net, float), np.asarray(day)
    if len(net) == 0: return (np.nan, np.nan)
    u = np.unique(day); I = [np.where(day == d)[0] for d in u]
    s = np.array([net[i].sum() for i in I]); c = np.array([len(i) for i in I])
    k = RNG.integers(0, len(u), (n, len(u))); m = s[k].sum(1) / c[k].sum(1)
    return tuple(np.percentile(m, q))

def dcr(tx_day, net, x, days):
    days = np.asarray(sorted(set(days)))
    r = pd.Series(np.asarray(net, float) * x / 100).groupby(np.asarray(tx_day, int)).sum().reindex(days).fillna(0).values
    e = np.cumprod(1 + r); return ((e[-1] ** (1 / len(days)) - 1) * 100) if e[-1] > 0 else -100.0

def zone(G, v, side, cut):
    x = G[v].astype(float)
    z = (x > cut) if side == "high" else (x <= cut)
    return z.where(x.notna(), other=np.nan)

def welch(y, m):
    a, b = y[m], y[~m]
    if len(a) < 2 or len(b) < 2: return 0.0
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return (a.mean() - b.mean()) / se if se > 0 else 0.0

def episodes(paused):
    days = sorted(paused); mer = []
    for d in days:
        if mer and d - mer[-1][1] <= 4: mer[-1][1] = d
        else: mer.append([d, d])
    return mer

def fd(d): return pd.Timestamp(int(d) * DAY, unit="ms").strftime("%Y-%m-%d")

# ── run ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def run():
    F = pd.read_pickle(os.path.join(D, "features.pkl"))
    _, paused = load_fills()
    cuts = json.load(open(os.path.join(D, "cuts.json")))
    EP = episodes(paused)
    def ep_of(d):
        for a, b in EP:
            if a <= d <= b: return f"{fd(a)}"
        return None
    F["ep"] = F.te_day.map(ep_of)
    L = []
    out = lambda s="": (L.append(s), print(s))
    out("# B29 — coin-level separators INSIDE the BTC bear crash: FLATBASE_SHORT · DISTRIBUTION_SHORT (2026-12-11)")
    out()
    out("Research only, no bot / config change. Pre-registration (theory, variables, directions, cut rule, frozen cuts) written before "
        "any outcome: `reports/B29_CRASH_PAIR_2026-12-11_PREREG.md`. Script `scripts/B29_CRASH_PAIR_2026-12-11.py` (build · quant · run). "
        "Data `reports/B29_CRASH_PAIR_2026-12-11_data/`.")
    out()
    # coverage
    out("## 0 · Coverage (share of fills with the variable)")
    out()
    out("| variable | FB bt crash | FB bt non-crash | FB real batch | DIST bt crash | DIST bt non-crash | DIST real batch |")
    out("|---|---|---|---|---|---|---|")
    cells = {(s, w): F[(F.sleeve == s) & (F.src == ("bt" if w != "real" else "real")) & ((F.crash) if w == "crash" else (~F.crash) if w == "non" else True)]
             for s in ("FB", "DIST") for w in ("crash", "non", "real")}
    for v in COIN + MARKET:
        out(f"| {v} | " + " | ".join(f"{cells[(s, w)][v].notna().mean():.0%} of {len(cells[(s, w)])}" for s in ("FB", "DIST") for w in ("crash", "non", "real")) + " |")
    out()
    res_all = {}
    for s in ("FB", "DIST"):
        C = cells[(s, "crash")].copy(); N_ = cells[(s, "non")].copy(); Rl = cells[(s, "real")].copy()
        out(f"## {'1' if s == 'FB' else '2'} · {'FLATBASE_SHORT' if s == 'FB' else 'DISTRIBUTION_SHORT'}")
        out()
        out(f"Crash cell (backtest, today's stack): {nwa(C.net)} on {C.te_day.nunique()} days, {C.ep.nunique()} episodes · breakeven WR {BE[s]:.0f} % · "
            f"non-crash {nwa(N_.net)} · real batch {nwa(Rl.net)} ({int(Rl.crash.sum())} of {len(Rl)} in the cell).")
        out()
        out("Per episode (backtest crash cell): " + " · ".join(f"{e} {nwa(g.net)}" for e, g in C.groupby("ep")))
        out()
        out("### Pre-registered hypotheses (zone = predicted LOSER; cut = non-crash median, frozen)")
        out()
        out("| # | var · zone | cut | crash: zone | crash: rest | Δ avg (90 % day CI) | days z / r | real batch zone · rest | agree | outside crash zone · rest (Δ CI) | theory cut: crash zone · rest |")
        out("|---|---|---|---|---|---|---|---|---|---|---|")
        hrows = []
        hyps = HYP + [("H4 crowded shorts", "H4", "conj", None)]
        for nm, v, side, th in hyps:
            def Z(G):
                if v == "H4":
                    z = (G.fund < 0) & (G.oi_chg > 0); return z.where(G.fund.notna() & G.oi_chg.notna(), other=np.nan)
                return zone(G, v, side, cuts[s][v])
            zc, zn, zr = Z(C), Z(N_), Z(Rl)
            mc = zc.notna(); zcb = zc[mc].astype(bool)
            lo, hi = boot_delta(C.net[mc], C.te_day[mc], zcb)
            dz = C.net[mc][zcb].mean() - C.net[mc][~zcb].mean() if zcb.any() and (~zcb).any() else np.nan
            mn = zn.notna(); znb = zn[mn].astype(bool)
            lo2, hi2 = boot_delta(N_.net[mn], N_.te_day[mn], znb, n=2000)
            mr = zr.notna(); zrb = zr[mr].astype(bool)
            rz, rr_ = Rl.net[mr][zrb], Rl.net[mr][~zrb]
            agree = "–" if not len(rz) or not len(rr_) else ("yes" if (rz.mean() - rr_.mean()) < 0 and dz < 0 else
                                                            "no (bt wrong way)" if dz >= 0 else "no")
            tcut = ""
            if th is not None:
                zt = zone(C, v, side, th); mt = zt.notna(); ztb = zt[mt].astype(bool)
                tcut = f"{nwa(C.net[mt][ztb])} · {nwa(C.net[mt][~ztb])}"
            cutx = "sign" if v == "H4" else f"{cuts[s][v]:.3g}"
            out(f"| {nm.split()[0]} | {v} {side} | {cutx} | {nwa(C.net[mc][zcb])} | {nwa(C.net[mc][~zcb])} | {dz:+.2f} ({lo:+.2f} … {hi:+.2f}) | "
                f"{C.te_day[mc][zcb].nunique()} / {C.te_day[mc][~zcb].nunique()} | {nwa(rz)} · {nwa(rr_)} | {agree} | "
                f"{nwa(N_.net[mn][znb])} · {nwa(N_.net[mn][~znb])} ({lo2:+.2f} … {hi2:+.2f}) | {tcut} |")
            hrows.append(dict(sleeve=s, hyp=nm, var=v, side=side, dz=dz, lo=lo, hi=hi, nz=int(zcb.sum()), agree=agree,
                              real_dz=(rz.mean() - rr_.mean()) if len(rz) and len(rr_) else np.nan,
                              out_dz=N_.net[mn][znb].mean() - N_.net[mn][~znb].mean()))
        out()
        pd.DataFrame(hrows).to_csv(os.path.join(D, f"hyp_{s}.csv"), index=False)
        res_all[s] = dict(h=pd.DataFrame(hrows))
        # ── exploratory screen ──
        st = [c for c in F.columns if c.startswith("st_")] if s == "DIST" else []
        VARS = [v for v in COIN + st if C[v].notna().mean() >= 0.8 and N_[v].notna().mean() >= 0.8]
        MV = [v for v in MARKET if C[v].notna().mean() >= 0.8]
        Cs = C.sort_values("te").reset_index(drop=True)
        y = Cs.net.values.astype(float); n = len(y)
        masks, names = [], []
        def add(m, nm_):
            m = np.asarray(m, bool)
            if m.sum() >= 8 and (~m).sum() >= 8: masks.append(m); names.append(nm_)
        def lev(v):
            x = Cs[v].values.astype(float); fin = np.isfinite(x)
            md, t1, t2 = cuts[s][v], cuts[s][f"{v}__t1"], cuts[s][f"{v}__t2"]
            return {f"{v}≤med": fin & (x <= md), f"{v}>med": fin & (x > md), f"{v}≤t1": fin & (x <= t1), f"{v}>t2": fin & (x > t2)}
        LV = {v: lev(v) for v in VARS + MV}
        for v in VARS:
            for k_, m in LV[v].items(): add(m, k_)
        n1 = len(masks)
        allv = VARS + MV
        for i, a in enumerate(allv):
            for b in allv[i + 1:]:
                if a in MV and b in MV: continue
                for ka in (f"{a}≤med", f"{a}>med"):
                    for kb in (f"{b}≤med", f"{b}>med"):
                        add(LV[a][ka] & LV[b][kb], f"{ka} ∧ {kb}")
        M = np.array(masks, float)
        def tstats(Y):           # Y: (S, n) — POOLED-variance t (a Welch t explodes on all-TP cells whose variance is 0)
            nz = M.sum(1)[:, None]; nr = n - nz
            s1 = M @ Y.T; s2 = M @ (Y ** 2).T
            t1, t2 = Y.sum(1)[None, :], (Y ** 2).sum(1)[None, :]
            mz, mr = s1 / nz, (t1 - s1) / nr
            ssz = s2 - nz * mz ** 2; ssr = (t2 - s2) - nr * mr ** 2
            sp = (ssz + ssr) / (n - 2)
            se = np.sqrt(np.maximum(sp * (1 / nz + 1 / nr), 1e-12))
            return (mz - mr) / se
        T0 = tstats(y[None, :])[:, 0]
        # null: day-block shuffled labels — the time-ordered outcome vector is cut into its day blocks, the blocks are put in a random
        # order and laid back onto the fills (keeps same-day clustering; 1,000 distinct draws, unlike a circular shift with ~35)
        bounds = np.r_[0, np.where(np.diff(Cs.te_day.values) != 0)[0] + 1, n]
        blocks = [y[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
        S = 1000
        Yn = np.array([np.concatenate([blocks[i] for i in RNG.permutation(len(blocks))]) for _ in range(S)])
        Tn = np.concatenate([tstats(Yn[i:i + 100]) for i in range(0, S, 100)], axis=1)
        def fam(T, sel):
            Tt = T[sel]
            return (np.abs(Tt) >= 2).sum(0), (Tt <= -2).sum(0), np.abs(Tt).max(0)
        out(f"### Exploratory screen (flagged: every coin variable 1D + every pair incl. coin × BTC-market, inside the crash cell; {n1} 1D + {len(masks) - n1} 2D cells with ≥ 8 fills per side; {len(VARS)} coin vars + {len(MV)} market vars; null = {S} day-block shuffled-label draws, pooled-variance t)")
        out()
        out("| family | observed | null mean | null 95th | P(null ≥ obs) |")
        out("|---|---|---|---|---|")
        survivors = []
        for fname, sel in (("1D", np.arange(len(masks)) < n1), ("2D", np.arange(len(masks)) >= n1)):
            if sel.sum() == 0: continue
            o_all, o_los, o_max = fam(T0[:, None], sel); nl_all, nl_los, nl_max = fam(Tn, sel)
            for lab, ob, nl in ((f"{fname} cells |t| ≥ 2", o_all[0], nl_all), (f"{fname} LOSER cells t ≤ −2", o_los[0], nl_los),
                                (f"{fname} max |t|", o_max[0], nl_max)):
                out(f"| {lab} | {ob:.2f} | {nl.mean():.2f} | {np.percentile(nl, 95):.2f} | {(nl >= ob).mean():.2f} |")
        out()
        # per-cell family-wise p (max-stat over ALL cells) for the strongest loser cells
        mx = np.abs(Tn).max(0)
        order = np.argsort(T0)[:8]
        out("Strongest LOSER cells (zone worse than rest) — family-wise p = share of null draws whose max |t| over all cells ≥ this |t|:")
        out()
        out("| cell | zone | rest | t | family-wise p | days in zone | real batch zone · rest |")
        out("|---|---|---|---|---|---|---|")
        for j in order:
            m = masks[j]; nm_ = names[j]
            # real batch on the same cell
            def cellmask(G, nm_=nm_):
                mm = np.ones(len(G), bool); ok = np.ones(len(G), bool)
                for part in nm_.split(" ∧ "):
                    v, op = (part.split("≤")[0], "≤") if "≤" in part else (part.split(">")[0], ">")
                    lv = part[len(v) + 1:]; key_ = v if lv == "med" else f"{v}__{lv}"
                    x = G[v].values.astype(float) if v in G else np.full(len(G), np.nan)
                    ok &= np.isfinite(x); mm &= (x <= cuts[s][key_]) if op == "≤" else (x > cuts[s][key_])
                return mm, ok
            rm, rok = cellmask(Rl)
            pfw = (mx >= abs(T0[j])).mean()
            out(f"| {nm_} | {nwa(y[m])} | {nwa(y[~m])} | {T0[j]:+.2f} | {pfw:.2f} | {Cs.te_day[m].nunique()} | "
                f"{nwa(Rl.net.values[rm & rok])} · {nwa(Rl.net.values[~rm & rok])} |")
            survivors.append(dict(cell=nm_, t=T0[j], p_fw=pfw, mask=m, cellmask=cellmask))
        out()
        out("Strongest WINNER cells (zone better than rest; a block would be the REST) — same family-wise p:")
        out()
        out("| cell | zone | rest | t | family-wise p | days in zone |")
        out("|---|---|---|---|---|---|")
        for j in np.argsort(-T0)[:3]:
            m = masks[j]
            out(f"| {names[j]} | {nwa(y[m])} | {nwa(y[~m])} | {T0[j]:+.2f} | {(mx >= abs(T0[j])).mean():.2f} | {Cs.te_day[m].nunique()} |")
        out()
        res_all[s].update(surv=survivors, Cs=Cs, C=C, N=N_, R=Rl)
        # ── survivor pipeline on the top loser cell + any pre-registered hypothesis that agreed ──
        out("### Survivor reads (locked bar, DCR one size, episodes, LOO, haircut) — top exploratory loser cell + every pre-registered zone that agreed in direction")
        out()
        cand = [(survivors[0]["cell"], survivors[0]["cellmask"], "exploratory top")]
        for h in hrows:
            if h["agree"] == "yes":
                v, side = h["var"], h["side"]
                def cm(G, v=v, side=side):
                    if v == "H4":
                        z = (G.fund < 0) & (G.oi_chg > 0); return z.values, (G.fund.notna() & G.oi_chg.notna()).values
                    x = G[v].values.astype(float)
                    return ((x > cuts[s][v]) if side == "high" else (x <= cuts[s][v])), np.isfinite(x)
                cand.append((f"{h['hyp']} ({v} {side})", cm, "pre-registered"))
        out("| candidate | kind | blocked crash cohort | WR vs BE | 95 % day CI avg | days · max day / pair share of loss | bar | per-episode avg (zone) | LOO avg range | pre-batch crash zone (cut winners?) | DCR crash days before → after | DCR all bt days | DCR real batch | haircut Δ DCR all days |")
        out("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        allbt = F[(F.sleeve == s) & (F.src == "bt")]
        for nm_, cm, kind in cand:
            m, ok = cm(C); m = m & ok; Z_ = C[m]
            lo, hi = boot_mean(Z_.net, Z_.te_day)
            neg = Z_[Z_.net < 0]; tl = -neg.net.sum()
            dsh = (-neg.groupby("te_day").net.sum()).max() / tl if tl > 0 else np.nan
            psh = (-neg.groupby("pair").net.sum()).max() / tl if tl > 0 else np.nan
            wr = (Z_.net > 0).mean() * 100 if len(Z_) else np.nan
            bar = (wr < BE[s]) and (hi < 0) and (Z_.te_day.nunique() >= 8) and (dsh < .5) and (psh < .5) and (len(Z_) >= 15)
            pe = " · ".join(f"{e[5:]} {g.net.mean():+.1f}({len(g)})" for e, g in Z_.groupby("ep"))
            loo = [np.delete(Z_.net.values, i).mean() for i in range(len(Z_))] if len(Z_) > 1 else [np.nan]
            pre = Z_[Z_.te < pd.Timestamp("2026-11-18").value // 10**6]
            cdays = sorted(set(C.te_day) | set(C.tx_day))
            b1 = dcr(C.tx_day, C.net, X[s], cdays); a1 = dcr(C.tx_day[~m], C.net[~m], X[s], cdays)
            ma, oka = cm(allbt); ma = ma & oka & allbt.crash.values
            adays = range(int(allbt.te_day.min()), int(allbt.tx_day.max()) + 1)
            b2 = dcr(allbt.tx_day, allbt.net, X[s], adays); a2 = dcr(allbt.tx_day[~ma], allbt.net[~ma], X[s], adays)
            mr, okr = cm(Rl); mr = mr & okr & Rl.crash.values
            rdays = range(pd.Timestamp("2026-11-18").value // 10**6 // DAY, pd.Timestamp("2026-12-11").value // 10**6 // DAY + 1)
            b3 = dcr(Rl.tx_day, Rl.net, X[s], rdays); a3 = dcr(Rl.tx_day[~mr], Rl.net[~mr], X[s], rdays)
            out(f"| {nm_} | {kind} | {nwa(Z_.net)} | {wr:.0f} % vs {BE[s]:.0f} % | {lo:+.2f} … {hi:+.2f} | {Z_.te_day.nunique()} · {dsh:.0%} / {psh:.0%} | "
                f"{'PASS' if bar else 'fail'} | {pe} | {min(loo):+.2f} … {max(loo):+.2f} | {nwa(pre.net)} | {b1:+.3f} → {a1:+.3f} | "
                f"{b2:+.3f} → {a2:+.3f} | {b3:+.3f} → {a3:+.3f} ({int(mr.sum())} blocked) | {(a2 - b2) * .5:+.3f} … {(a2 - b2) * .7:+.3f} |")
        out()
    out("## 3 · Crash × coin interaction (pre-registered zones that agreed in direction): Δ(zone − rest) in the crash minus Δ outside, 90 % day-block CI; terciles of the non-crash fills")
    out()
    out("| sleeve | var · zone | Δ crash | Δ outside | interaction (90 % CI) | crash terciles low · mid · high (N · avg) | outside terciles | real batch terciles |")
    out("|---|---|---|---|---|---|---|---|")
    for s in ("FB", "DIST"):
        for _, h in res_all[s]["h"].iterrows():
            if h["agree"] != "yes" or h["var"] == "H4": continue
            v, side = h["var"], h["side"]
            G = F[(F.sleeve == s) & (F.src == "bt")].dropna(subset=[v])
            z = ((G[v] > cuts[s][v]) if side == "high" else (G[v] <= cuts[s][v])).values
            net, c, dd = G.net.values, G.crash.values, G.te_day.values
            def dlt(ii):
                a, b = ii[c[ii]], ii[~c[ii]]
                f = lambda q: net[q][z[q]].mean() - net[q][~z[q]].mean()
                return f(a), f(b)
            u = np.unique(dd); I = {d_: np.where(dd == d_)[0] for d_ in u}
            bs = []
            for _ in range(2000):
                ii = np.concatenate([I[d_] for d_ in RNG.choice(u, len(u))])
                with np.errstate(all="ignore"):
                    a, b = dlt(ii)
                if np.isfinite(a - b): bs.append(a - b)
            a0, b0 = dlt(np.arange(len(G)))
            t1, t2 = cuts[s][f"{v}__t1"], cuts[s][f"{v}__t2"]
            def terc(H):
                x = H[v].values.astype(float); g = [(x <= t1), (x > t1) & (x <= t2), (x > t2)]
                return " · ".join(f"{int(m_.sum())} · {H.net.values[m_].mean():+.2f}" if m_.sum() else "0" for m_ in g)
            Rl = F[(F.sleeve == s) & (F.src == "real")]
            out(f"| {s} | {v} {side} | {a0:+.2f} | {b0:+.2f} | {a0 - b0:+.2f} ({np.percentile(bs, 5):+.2f} … {np.percentile(bs, 95):+.2f}) | "
                f"{terc(G[G.crash])} | {terc(G[~G.crash])} | {terc(Rl)} |")
    out()
    open(os.path.join(D, "tables.md"), "w").write("\n".join(L) + "\n")
    print("run done")

if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "run"
    {"build": build, "quant": quant, "run": run}[st]()
