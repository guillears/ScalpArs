#!/usr/bin/env python3
"""SHORT_ENCORE_2026-12-14 — the study pre-registered in reports/SHORT_ENCORE_2026-12-14_PREREG.md (research only, no bot / config change).

After a DIST / EXH short closed AT its take profit, a SEPARATE short opens when the fall confirms — the ENCORE_LONG design (services/encore.py,
DL 677) mirrored:
  ① setup = a kept backtest DIST (1,493) / EXH (1,672) fill whose today's-exit walk closed at TP (touch minute = the source walk's exit minute)
  ② trigger = the first finished 5m candle whose last 1m bar is > 4 bars after the touch minute and < 24 h after it, closing ≤ E × (1 − (TP + up) / 100)
     (encore.walk_up mirrored; one try per setup)
  ③ the coin's 24 h quote volume (288 × 5m before the decision) ≥ the floor, else no trade (one try)
  ④ SHORT at the next 1m open (taker 0.05 + 0.10 slip), stop +10 % net (price level as the ENCORE study: E2 × (110 − TK) / (100 + TK), exit at
     max(level, open) + 0.10 slip), trail = lowest price BEFORE the bar + k × ATR(1h) (mean true range of the last 14 closed hours, refreshed each
     hour; the line may widen again, as tested on ENCORE), 120 h, exit taker + 0.10 slip, funding (positive rate = short receives); one position per coin.
Variants: main (+4, 5 × ATR, $20M) · trail 3 × ATR · trigger +2 · volume floor $130M.
argv: none. Writes reports/SHORT_ENCORE_2026-12-14.md + reports/SHORT_ENCORE_2026-12-14_data/."""
import json, math, os, sys, time, urllib.error, urllib.request, warnings
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
for p in (HERE, R):
    p in sys.path or sys.path.insert(0, p)
TAG = "SHORT_ENCORE_2026-12-14"
OUT = os.path.join(R, "reports", TAG + "_data"); KC = os.path.join(OUT, "k1m"); K5C = os.path.join(OUT, "k5m_real"); FD = os.path.join(OUT, "funding")
for d in (OUT, KC, K5C, FD):
    os.makedirs(d, exist_ok=True)
os.environ["EXH_D"] = OUT                    # exh_expand_build only makedirs its D/rows — keep it inside this study's folder
import exh_expand_build as XB                 # noqa: E402  (the backtests' 5m / funding source chain)
TB = XB.TB
for d in ("B29_DIST_PARITY_2026-12-11_data/k5m", "B29_EXH_PARITY_2026-12-12_data/k5m"):
    TB.K5M_SRC.append(os.path.join(R, "reports", d))
for d in ("B29_DIST_PARITY_2026-12-11_data/funding", "B29_EXH_PARITY_2026-12-12_data/funding"):
    TB.FUND_SRC.append(os.path.join(R, "reports", d))
TB.FUND_SRC.append(FD)

MIN, M5, HR, DAY = 60_000, 300_000, 3_600_000, 86_400_000
TK, SLIP, STOP, HOLD_H, ATR_N = 0.05, 0.10, 10.0, 120, 14
NOW = int(time.time() * 1000)
VARIANTS = {"main": dict(up=4.0, k=5.0, vol=20e6), "trail3": dict(up=4.0, k=3.0, vol=20e6),
            "trig2": dict(up=2.0, k=5.0, vol=20e6), "vol130": dict(up=4.0, k=5.0, vol=130e6)}
SPLIT = pd.Timestamp("2025-07-01")
rng = np.random.default_rng(14)
LOG = open(os.path.join(OUT, "run_log.txt"), "a")


def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


# ───────────────────────────────────────── fapi (≤ 1,200 weight / min; stop on 418 / 429)
_W = dict(used=0, req=0, t=0.0)


def api(path):
    if _W["used"] > 900:
        P(f"  weight {_W['used']} → sleeping to the next minute"); time.sleep(61 - time.time() % 60); _W["used"] = 0
    time.sleep(0.15)
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request("https://fapi.binance.com" + path, headers={"User-Agent": "research-client"}), timeout=25) as r:
                _W["used"] = int(r.headers.get("X-MBX-USED-WEIGHT-1M") or _W["used"]); _W["req"] += 1
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):
                raise SystemExit(f"Binance HTTP {e.code} — stopped (weight {_W['used']})")
            if e.code == 400:
                return None
            time.sleep(2 * (i + 1))
        except Exception:
            time.sleep(2 * (i + 1))
    return None


def fetch_k(pair, iv, start, end, limit=1000):
    """fapi klines [open, o, h, l, c, v, qv] in [start, end) CLOSED bars, page-cached (complete pages only)."""
    step = {"1m": MIN, "5m": M5}[iv]; cd = KC if iv == "1m" else K5C; out = []; s = int(start) // step * step
    while s < min(end, NOW):
        f = os.path.join(cd, f"{pair}_{iv}_{s}.json")
        if os.path.exists(f):
            pg = json.load(open(f))
        else:
            x = api(f"/fapi/v1/klines?symbol={pair}&interval={iv}&startTime={s}&limit={limit}")
            if x is None:
                break
            pg = [[int(q[0]), float(q[1]), float(q[2]), float(q[3]), float(q[4]), float(q[5]), float(q[7])] for q in x if int(q[0]) + step <= NOW]
            if len(pg) == limit or (pg and pg[-1][0] + step < NOW - 3 * HR) or (not pg and s < NOW - 3 * DAY):
                json.dump(pg, open(f, "w"))
        if not pg:
            # nothing from s (pre-listing / delisted gap): jump a page
            s += limit * step; continue
        out += pg
        if len(pg) < limit:
            break
        s = pg[-1][0] + step
    a = np.array([q for q in out if q[0] < end], float) if out else np.zeros((0, 7))
    if len(a):
        _, ix = np.unique(a[:, 0], return_index=True); a = a[ix]
    return a


# ───────────────────────────────────────── 1m (local caches first)
_L1 = {}
L1SRC = [os.path.join(R, "reports", "backtest_cache", "k1m"), os.path.join(R, "reports", "backtest_cache_2025", "k1m"),
         os.path.join(R, "reports", "backtest_cache", "k1m_ondemand")]


def local1m(pair):
    if pair in _L1:
        return _L1[pair]
    xs = []
    for d in L1SRC:
        f = os.path.join(d, pair + ".csv")
        if os.path.exists(f):
            try:
                x = pd.read_csv(f, usecols=["open_time", "o", "h", "l", "c"])
                xs.append(x.values.astype(float))
            except Exception:
                pass
    a = np.concatenate(xs) if xs else np.zeros((0, 5))
    if len(a):
        a[:, 0] = np.where(a[:, 0] > 1e14, a[:, 0] // 1000, a[:, 0]); _, ix = np.unique(a[:, 0], return_index=True); a = a[ix]
    _L1.clear() if len(_L1) > 40 else None
    _L1[pair] = a
    return a


SRC1 = {"local": 0, "fapi": 0}


def get1m(pair, t0, t1):
    """contiguous 1m [t, o, h, l, c] covering [t0, min(t1, NOW)); local caches when they hold every minute, else fapi."""
    t1e = min(int(t1), NOW // MIN * MIN); need = (t1e - int(t0)) // MIN
    a = local1m(pair)
    if len(a):
        i, j = np.searchsorted(a[:, 0], [t0, t1e])
        if j - i == need and need > 0 and a[i, 0] == t0:
            SRC1["local"] += 1; return a[i:j]
    b = fetch_k(pair, "1m", t0, t1e)
    SRC1["fapi"] += 1
    return b[:, :5] if len(b) else np.zeros((0, 5))


# ───────────────────────────────────────── 5m / 1h ATR / funding
_L5 = {}


def load5(pair):
    if pair not in _L5:
        _L5.clear() if len(_L5) > 60 else None
        x = TB.load(pair)
        _L5[pair] = None if x is None else dict(t=x[0], o=x[1], h=x[2], l=x[3], c=x[4], qv=x[6])
    return _L5[pair]


def atr_hours(g):
    """1h bars from the 5m grid (identical OHLC to 1h klines) → (hour OPEN ms, ATR of the 14 hours ending with that hour, price)."""
    t = g["t"]; hb = t // HR
    df = pd.DataFrame(dict(hb=hb, h=g["h"], l=g["l"], c=g["c"])).groupby("hb").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("h", "size"))
    df = df[df.n == 12]
    full = df.reindex(np.arange(df.index.min(), df.index.max() + 1))
    pc = full.c.shift(1)
    tr = np.maximum(full.h - full.l, np.maximum((full.h - pc).abs(), (full.l - pc).abs()))
    A = tr.rolling(ATR_N, min_periods=ATR_N).mean()        # NaN wherever a gap sits in the 15 hours (encore.atr1h fails closed)
    return (full.index.values.astype("int64") * HR), A.values


_ATR = {}


def atr_at(pair, g, ts):
    """ATR (price) for each 1m bar opening at ts: the 14 hours CLOSED at or before the bar's open (the study: ffill + shift(1))."""
    if pair not in _ATR:
        _ATR.clear() if len(_ATR) > 60 else None
        _ATR[pair] = atr_hours(g)
    ho, A = _ATR[pair]
    k = np.searchsorted(ho, (ts // HR) * HR - HR)          # the hour that closed at the latest at the bar's hour start
    ok = (k < len(ho)) & (ho[np.minimum(k, len(ho) - 1)] == (ts // HR) * HR - HR)
    out = np.full(len(ts), np.nan); out[ok] = A[k[ok]]
    return out


_F = {}
FMISS = {"n": 0}
_FCHK = set()


def ensure_funding(pair, t0, t1):
    """fapi fundingRate for any month of [t0, t1] the caches do not cover → FD/<pair>.<YYYY-MM>.part (t, rate) — the TB convention."""
    ft, fc, months = TB.funding_for(pair)
    want = sorted({pd.Timestamp(x, unit="ms").strftime("%Y-%m") for x in range(int(t0), int(t1) + DAY, DAY)})
    miss = [m for m in want if m not in months and pd.Timestamp(m + "-01") < pd.Timestamp(NOW, unit="ms")]
    miss = [m for m in miss if (pair, m) not in _FCHK]
    for m in miss:
        _FCHK.add((pair, m))
        a = int(pd.Timestamp(m + "-01").value // 10**6); b = int((pd.Timestamp(m + "-01") + pd.offsets.MonthBegin(1)).value // 10**6)
        if b > NOW:
            continue                                         # the running month: a partial file would mark the month as covered → read live below
        x = api(f"/fapi/v1/fundingRate?symbol={pair}&startTime={a}&endTime={b - 1}&limit=1000")
        if x is None:
            continue
        pd.DataFrame(dict(t=[int(q["fundingTime"]) for q in x], rate=[float(q["fundingRate"]) for q in x])).to_csv(os.path.join(FD, f"{pair}.{m}.part"), index=False)
    _F.pop(pair, None)


def fund(pair, T, x):
    """funding % to the SHORT over (T, x] (positive rate = received); a month nobody covered → −0.05 % per 8 h (TB.FUND_MISS)."""
    if pair not in _F:
        ft, fc, months = TB.funding_for(pair); _F[pair] = (np.asarray(ft, "int64"), np.asarray(fc, float), months)
    ft, fc, months = _F[pair]
    me, mx = (pd.Timestamp(int(y), unit="ms").strftime("%Y-%m") for y in (T, x))
    cur = pd.Timestamp(NOW, unit="ms").strftime("%Y-%m")
    if (me not in months or mx not in months) and not (mx == cur):
        FMISS["n"] += 1
        return -(x - T) / (8 * HR) * TB.FUND_MISS, True
    f = 0.0
    if len(ft):
        f = (fc[np.searchsorted(ft, x, "right")] - fc[np.searchsorted(ft, T, "right")]) * 100
    if mx == cur:                                            # the running month (real fills): live settlements
        x_ = api(f"/fapi/v1/fundingRate?symbol={pair}&startTime={int(T) + 1}&endTime={int(x)}&limit=1000") or []
        f = sum(float(q["fundingRate"]) for q in x_) * 100
    return f, False


# ───────────────────────────────────────── the rule
def trigger(g, t0, lvl):
    """first 5m candle with open > t0 and open + 4 min < t0 + 24 h closing ≤ lvl → decision ms (its close) · None · 'NODATA' (path ends first)."""
    t = g["t"]; i0 = int(np.searchsorted(t, t0, "right")); i1 = int(np.searchsorted(t, t0 + DAY - 4 * MIN, "left"))
    k = np.nonzero(g["c"][i0:i1] <= lvl)[0]
    if len(k):
        return int(t[i0 + k[0]]) + M5
    if not len(t) or t[-1] + M5 < t0 + DAY - 4 * MIN:
        return "NODATA"
    return None


def vol24(g, T):
    t = g["t"]; i0, i1 = np.searchsorted(t, [T - DAY, T])
    if i1 - i0 < 280:
        return None
    return float(g["qv"][i0:i1].sum())


def walk(o, h, l, c, ts, atr, k, end_t):
    """the SHORT_ENCORE exit from 1m bar 0 (the entry bar, opened at the decision). → (kind, exit bar index, exit price incl. slip, E2)."""
    E2 = o[0] * (1 - SLIP / 100)
    hs = E2 * (100 + STOP - TK) / (100 + TK)
    n = int(np.searchsorted(ts, end_t, "left")); n = max(1, min(n, len(ts)))
    lo_b = np.minimum(E2, np.r_[E2, np.minimum.accumulate(l[:n])[:-1]])          # lowest price BEFORE each bar (the entry counts)
    line = np.fmin(hs, lo_b + k * atr[:n])                                       # NaN ATR → the stop alone
    hit = np.nonzero(h[:n] >= line)[0]
    if len(hit):
        i = int(hit[0]); kind = "STOP" if line[i] >= hs - 1e-12 else "TRAIL"
        return kind, i, max(line[i], o[i]) * (1 + SLIP / 100), E2
    full = ts[n - 1] + MIN >= end_t
    return ("TIME" if full else "OPEN"), n - 1, c[n - 1] * (1 + SLIP / 100), E2


def netp(E2, X):
    return (1 - X / E2) * 100 - TK - TK * X / E2


# ───────────────────────────────────────── setups
def setups():
    d = pd.read_csv(os.path.join(R, "reports", "THEORY6_ADD1_2026-12-14_data", "bt_dist.csv.gz"))
    b = pd.read_csv(os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data", "dist_backtest.csv"))
    f = pd.read_csv(os.path.join(R, "reports", "DIST_EXIT_PARITY_2026-12-14_data", "bt_fills.csv.gz"))
    d = d.merge(b[["pair", "entry_ms", "tp", "net"]], left_on=["pair", "te"], right_on=["pair", "entry_ms"], how="left") \
         .merge(f[["pair", "entry_ms", "V0_1m_k", "V0_1m_x"]], on=["pair", "entry_ms"], how="left")
    e = pd.read_csv(os.path.join(R, "reports", "THEORY6_ADD1_2026-12-14_data", "bt_exh.csv.gz"))
    t = pd.read_csv(os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data", "bt_tp_state.csv"))
    e = e.merge(t[["pair", "entry_ms", "w7"]], left_on=["pair", "te"], right_on=["pair", "entry_ms"], how="left")
    val = dict(dist_rows=len(d), dist_net_eq=int((d.net0 - d.net).abs().lt(0.01).sum()), dist_kind_eq=int((d.why0 == d.V0_1m_k).sum()),
               dist_touch_eq=int(((d.x0 - MIN) == d.V0_1m_x)[d.why0 == "TP"].sum()), dist_tp=int((d.why0 == "TP").sum()),
               exh_rows=len(e), exh_w7=int(e.w7.notna().sum()), exh_net_eq=int((e.net0 - e.w7).abs().lt(0.01).sum()),
               exh_kind_eq=int(((e.why0 == "TP") == (e.w7 >= 6.9)).sum()), exh_tp=int((e.why0 == "TP").sum()))
    D = d[d.why0 == "TP"].assign(sleeve="DIST", tp=lambda x: x.tp.fillna(10.0))
    X = e[e.why0 == "TP"].assign(sleeve="EXH", tp=7.0)
    S = pd.concat([D[["sleeve", "pair", "te", "E", "tp", "x0", "net0"]], X[["sleeve", "pair", "te", "E", "tp", "x0", "net0"]]], ignore_index=True)
    S["touch"] = S.x0.astype("int64") - MIN                   # the walks store the exit as the touch minute + 1 (verified: DIST = V0_1m_x)
    S["era"] = np.where(pd.to_datetime(S.te, unit="ms") < SPLIT, "DESIGN", "HOLDOUT")
    S["hy"] = pd.to_datetime(S.te, unit="ms").dt.year.astype(str) + "-H" + np.where(pd.to_datetime(S.te, unit="ms").dt.month <= 6, "1", "2")
    par = pd.concat([d.assign(sleeve="DIST")[["sleeve", "pair", "te", "x0", "net0"]], e.assign(sleeve="EXH")[["sleeve", "pair", "te", "x0", "net0"]]], ignore_index=True)
    return S.sort_values("touch").reset_index(drop=True), par, val


# ───────────────────────────────────────── stats
def boot_ci(x, day, B=4000, a=0.0125):
    x = np.asarray(x, float); day = pd.to_datetime(pd.Series(day).values).normalize()
    u = np.unique(day); idx = [np.where(day == q)[0] for q in u]
    s = np.array([x[i].sum() for i in idx]); n = np.array([len(i) for i in idx])
    m = np.empty(B)
    for i in range(B):
        k = rng.integers(0, len(u), len(u)); m[i] = s[k].sum() / n[k].sum()
    return np.percentile(m, [100 * a / 2, 100 * (1 - a / 2)])


X_SIZE = 0.5 * 0.24375 * 5


def dcr_dd(days, pct, d0, d1):
    r = pd.Series(np.asarray(pct, float) * X_SIZE / 100).groupby(pd.to_datetime(pd.Series(days).values).normalize()).sum()
    cal = pd.date_range(pd.Timestamp(d0).normalize(), pd.Timestamp(d1).normalize())
    eq = np.cumprod([1 + r.get(q, 0.0) for q in cal])
    dcr = (eq[-1] ** (1 / len(cal)) - 1) * 100
    dd = ((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:]) - 1).min() * 100
    return dcr, min(dd, 0.0)


def streak(x):
    m = c = 0
    for v in x:
        c = c + 1 if v <= 0 else 0; m = max(m, c)
    return m


def stats(T):
    x = T.net.values; n = len(x)
    if n == 0:
        return dict(N=0)
    srt = np.sort(x)[::-1]; tot = x.sum()
    lo, hi = boot_ci(x, pd.to_datetime(T.ent, unit="ms")) if n >= 3 else (np.nan, np.nan)
    return dict(N=n, days=pd.to_datetime(T.ent, unit="ms").dt.normalize().nunique(), WR=(x > 0).mean() * 100, avg=x.mean(), total=tot,
                wo3=(tot - srt[:3].sum()) / max(n - 3, 1) if n > 3 else np.nan, wo3_sum=tot - srt[:3].sum(),
                best3_share=(srt[:3].sum() / tot * 100) if tot > 0 else np.nan, streak=streak(T.sort_values("ent").net.values),
                hold_med=T.hold_h.median(), fund_sum=T.fund.sum(), fund_avg=T.fund.mean(), ci_lo=lo, ci_hi=hi,
                stops=int((T.kind == "STOP").sum()), trails=int((T.kind == "TRAIL").sum()), times=int((T.kind == "TIME").sum()))


# ───────────────────────────────────────── unit checks
def unit_checks():
    msgs = []
    # trigger: a 5m path that touches −14 % only on the candle whose open == t0 (excluded: its last 1m bar is ≤ 4 bars after the touch) then at +1 h
    t = np.arange(0, 2 * DAY, M5, dtype="int64") + 10 * DAY; c = np.full(len(t), 100.0); t0 = int(t[10])
    c[10] = 85.0; c[22] = 85.9; g = dict(t=t, c=c)
    got = trigger(g, t0, 86.0); assert got == int(t[22]) + M5, got
    c2 = c.copy(); c2[22] = 100; c2[10 + 288 - 1] = 80; g2 = dict(t=t, c=c2)      # open = t0 + 23 h 55 → its last 1m bar = t0 + 23 h 59 < 24 h → counts
    assert trigger(g2, t0, 86.0) == int(t[10 + 287]) + M5
    c3 = c.copy(); c3[22] = 100; c3[10 + 288] = 80; g3 = dict(t=t, c=c3)          # open = t0 + 24 h → too late
    assert trigger(g3, t0, 86.0) is None
    msgs.append("trigger: the touch candle is skipped, the first close ≤ level counts, the 24 h edge is inclusive of the candle whose last bar is < 24 h ✓")
    # walk: stop level, trail line from the lowest price BEFORE the bar, gap through
    n = 50; ts = np.arange(n, dtype="int64") * MIN; o = np.full(n, 100.0); h = np.full(n, 100.2); l = np.full(n, 99.8); cc = np.full(n, 100.0)
    atr = np.full(n, 1.0)
    l[5] = 90.0; o[6:] = 91.0; h[6:] = 91.5; l[6:] = 90.5; cc[6:] = 91.0; h[9] = 95.0
    kind, i, X, E2 = walk(o, h, l, cc, ts, atr, 5.0, n * MIN)
    assert kind == "TRAIL" and i == 9 and abs(X - 95.0 * 1.001) < 1e-9, (kind, i, X)
    kind, i, X, E2 = walk(o, h, l, cc, ts, atr, 3.0, n * MIN)
    assert kind == "TRAIL" and i == 9 and abs(X - 93.0 * 1.001) < 1e-9, (kind, i, X)          # line 90 + 3 = 93: bar 9 (high 95) crosses it, exit AT the line
    h2 = np.full(n, 100.2); h2[3] = 112.0
    kind, i, X, E2 = walk(np.full(n, 100.0), h2, np.full(n, 99.8), np.full(n, 100.0), ts, np.full(n, np.nan), 5.0, n * MIN)
    hs = E2 * (110 - TK) / (100 + TK)
    assert kind == "STOP" and i == 3 and abs(X - hs * 1.001) < 1e-9 and abs(netp(E2, hs) + 10) < 1e-9, (kind, i, X)
    kind, i, X, E2 = walk(np.full(n, 100.0), np.full(n, 100.2), np.full(n, 99.8), np.full(n, 100.0), ts, np.full(n, 1.0), 5.0, 30 * MIN)
    assert kind == "TIME" and i == 29
    msgs.append("walk: stop = +10 % net exactly at its level (net −10.00 before the exit slip), the trail uses the lowest price before the bar, gaps exit at the open, 120 h cap ✓")
    # ATR: 15 hours of 5m with constant TR 2 → 2
    t5 = np.arange(0, 20 * HR, M5, dtype="int64") + DAY; g5 = dict(t=t5, h=np.full(len(t5), 101.0), l=np.full(len(t5), 99.0), c=np.full(len(t5), 100.0))
    _ATR.pop("_U", None); v = atr_at("_U", g5, np.array([DAY + 15 * HR, DAY + 15 * HR - MIN, DAY + 14 * HR], "int64"))
    assert abs(v[0] - 2.0) < 1e-12 and math.isnan(v[2]), v
    _ATR.pop("_U", None)
    msgs.append("ATR(1h): mean true range of the 14 hours closed at the bar's hour start, NaN with < 15 hours (fails closed → stop only) ✓")
    return msgs


# ───────────────────────────────────────── main backtest
def is_t(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) and x == x


def run_backtest(S, par):
    # ① trigger + volume per setup and trigger level (5m)
    rows = []
    val_touch = dict(n=0, ok=0, first=0)
    for pair, sub in S.groupby("pair", sort=False):
        g = load5(pair)
        for r in sub.itertuples():
            rec = dict(sleeve=r.sleeve, pair=pair, te=int(r.te), E=r.E, tp=r.tp, touch=int(r.touch), era=r.era, hy=r.hy, parent=r.net0)
            if g is None:
                rec.update(trig4="NODATA", trig2="NODATA"); rows.append(rec); continue
            # validation: the touch minute's 5m candle reaches the TP and no earlier 5m candle after the entry's candle does
            j = int(np.searchsorted(g["t"], r.touch // M5 * M5)); lvl = r.E * (1 - r.tp / 100)
            if j < len(g["t"]) and g["t"][j] == r.touch // M5 * M5:
                val_touch["n"] += 1; val_touch["ok"] += bool(g["l"][j] <= lvl * 1.0005)
                i0 = int(np.searchsorted(g["t"], (r.te // M5 + 1) * M5)); val_touch["first"] += bool(i0 >= j or g["l"][i0:j].min() > lvl)
            for up in (4.0, 2.0):
                tg = trigger(g, r.touch // MIN * MIN, r.E * (1 - (r.tp + up) / 100))
                rec[f"trig{up:g}"] = tg
                rec[f"vol{up:g}"] = vol24(g, tg) if isinstance(tg, int) else None
            rows.append(rec)
    A = pd.DataFrame(rows)
    P("setups", A.groupby("sleeve").size().to_dict(), "· 5m touch check", val_touch)
    # ② walks for every (setup, trigger) with volume ≥ $20M (both trigger levels)
    jobs = []
    for r in A.itertuples():
        for up in (4.0, 2.0):
            tg, v = getattr(r, f"trig{up:g}"), getattr(r, f"vol{up:g}")
            if is_t(tg) and v is not None and v == v and v >= 20e6:
                jobs.append((r.Index, up, int(tg)))
    P("walk jobs", len(jobs), "(setup × trigger level with vol ≥ $20M)")
    W = {}
    t_start = time.time()
    jobs = [(ix, up, int(T)) for ix, up, T in jobs]
    for q, (ix, up, T) in enumerate(sorted(jobs, key=lambda z: (A.pair[z[0]], z[2]))):
        pair = A.pair[ix]; g = load5(pair)
        a = get1m(pair, T, T + HOLD_H * HR)
        if not len(a) or a[0, 0] != T:
            W[(ix, up)] = None; continue
        ts = a[:, 0].astype("int64"); atr = atr_at(pair, g, ts)
        for k in (5.0, 3.0):
            if up == 2.0 and k == 3.0:
                continue
            kind, i, X, E2 = walk(a[:, 1], a[:, 2], a[:, 3], a[:, 4], ts, atr, k, T + HOLD_H * HR)
            xt = int(ts[i]) + MIN
            ensure_funding(pair, T, xt)
            fd, miss = fund(pair, T, xt)
            W[(ix, up, k)] = dict(kind=kind, ent=T, ext=xt, E2=E2, X=X, gross=netp(E2, X), fund=fd, fmiss=miss, net=netp(E2, X) + fd,
                                  hold_h=(xt - T) / HR, atr0=atr[0] / E2 * 100 if atr[0] == atr[0] else np.nan, mfe=(1 - a[:i + 1, 3].min() / E2) * 100)
        if q % 50 == 0:
            P(f"  walk {q}/{len(jobs)} · {time.time() - t_start:.0f}s · 1m local {SRC1['local']} fapi {SRC1['fapi']} · req {_W['req']} weight {_W['used']}")
    # ③ variants: one try per setup, one position per coin (per sleeve), in time order
    T_all = []
    for vn, v in VARIANTS.items():
        for sl in ("DIST", "EXH"):
            sub = A[A.sleeve == sl]; cand = []
            for r in sub.itertuples():
                tg, vol = getattr(r, f"trig{v['up']:g}"), getattr(r, f"vol{v['up']:g}")
                if not is_t(tg):
                    continue
                if vol is None or vol != vol or vol < v["vol"]:
                    continue
                w = W.get((r.Index, v["up"], v["k"]))
                if w is None:
                    continue
                cand.append(dict(variant=vn, sleeve=sl, pair=r.pair, te=r.te, touch=r.touch, trig_ms=int(tg), E=r.E, tp=r.tp, era=r.era, hy=r.hy, parent=r.parent,
                                 vol24=vol, **w))
            cand.sort(key=lambda z: z["ent"]); busy = {}
            for c_ in cand:
                if busy.get(c_["pair"], 0) > c_["ent"]:
                    c_["skip"] = "PAIR_HELD"
                else:
                    c_["skip"] = ""; busy[c_["pair"]] = c_["ext"]
                T_all.append(c_)
    T = pd.DataFrame(T_all)
    return A, T


def overlap(T, par):
    out = {}
    for sl in ("DIST", "EXH"):
        m = T[(T.variant == "main") & (T.sleeve == sl) & (T.skip == "")]
        same = par[par.sleeve == sl]; other = par[par.sleeve != sl]
        def openat(df, r):
            z = df[df.pair == r.pair]
            return bool(((z.te <= r.ent) & (z.x0 > r.ent)).any() or ((z.te > r.ent) & (z.te < r.ext)).any())
        out[sl] = dict(N=len(m), parent_same=int(sum(openat(same, r) for r in m.itertuples())),
                       parent_other=int(sum(openat(other, r) for r in m.itertuples())))
        # max concurrent encore positions
        ev = sorted([(x, 1) for x in m.ent] + [(x, -1) for x in m.ext]); c = mx = 0
        for _, d in ev:
            c += d; mx = max(mx, c)
        out[sl]["max_conc"] = mx
    a = T[(T.variant == "main") & (T.sleeve == "DIST") & (T.skip == "")]; b = T[(T.variant == "main") & (T.sleeve == "EXH") & (T.skip == "")]
    out["cross"] = int(sum(((b.pair == r.pair) & (b.ent < r.ext) & (b.ext > r.ent)).any() for r in a.itertuples()))
    return out


# ───────────────────────────────────────── real fills (in-sample, shown only)
def real_fills():
    ex = pd.read_csv(os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-14_16-09-59.csv"), low_memory=False)
    ex = ex[ex.entry_strategy.isin(["EXHAUSTION_SHORT", "DISTRIBUTION_SHORT"]) & (ex.status == "CLOSED")].copy()
    ex["o"] = pd.to_datetime(ex.opened_at, format="mixed"); ex["cl"] = pd.to_datetime(ex.closed_at, format="mixed")
    st = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"))
    st = st[st.s.isin(["EXHAUSTION_SHORT", "DISTRIBUTION_SHORT"])].copy(); st["o"] = pd.to_datetime(st.o)
    last = st.o.max()
    k = st[st.blk.isna()].merge(ex[["pair", "entry_strategy", "o", "cl", "entry_price", "close_reason", "pnl_percentage"]].rename(columns={"cl": "cl_ex"}).assign(o=lambda x: x.o.dt.floor("s")),
                                left_on=["pair", "s", "o"], right_on=["pair", "entry_strategy", "o"], how="left")
    later = ex[(ex.o > last) & ex.close_reason.astype(str).str.startswith("FRENZY_TP")]
    rows = []
    for r in k.itertuples():
        tp = 10.0 if r.s == "DISTRIBUTION_SHORT" else 7.0
        if r.net >= tp - 0.6:
            rows.append(dict(sleeve="DIST" if r.s == "DISTRIBUTION_SHORT" else "EXH", pair=r.pair, o=r.o, cl=r.cl_ex, E=r.entry_price, tp=tp,
                             booked=r.close_reason, src="today's stack"))
    for r in later.itertuples():
        tp = 10.0 if r.entry_strategy == "DISTRIBUTION_SHORT" else 7.0
        rows.append(dict(sleeve="DIST" if r.entry_strategy == "DISTRIBUTION_SHORT" else "EXH", pair=r.pair, o=r.o, cl=r.cl, E=r.entry_price, tp=tp,
                         booked=r.close_reason, src="as booked (after the today-stack table)"))
    Rf = pd.DataFrame(rows)
    P("real TP setups", len(Rf), Rf.groupby("sleeve").size().to_dict() if len(Rf) else {})
    out = []
    for r in Rf.itertuples():
        te = int(r.o.value // 10**6); lvl = r.E * (1 - r.tp / 100)
        a1 = fetch_k(r.pair, "1m", te // MIN * MIN, te + 3 * DAY)
        if not len(a1):
            continue
        z = np.nonzero((a1[:, 0] >= te // MIN * MIN) & (a1[:, 3] <= lvl))[0]
        if not len(z):
            out.append(dict(**r._asdict(), status="NO_TOUCH_1M")); continue
        touch = int(a1[z[0], 0])
        a5 = fetch_k(r.pair, "5m", touch - 2 * DAY, min(touch + 7 * DAY, NOW), limit=1500)
        g = dict(t=a5[:, 0].astype("int64"), o=a5[:, 1], h=a5[:, 2], l=a5[:, 3], c=a5[:, 4], qv=a5[:, 6])
        res = dict(sleeve=r.sleeve, pair=r.pair, opened=str(r.o), E=r.E, tp=r.tp, touch=str(pd.Timestamp(touch, unit="ms")), src=r.src)
        for vn, v in VARIANTS.items():
            tg = trigger(g, touch, r.E * (1 - (r.tp + v["up"]) / 100))
            if tg == "NODATA" or (tg is None and touch + DAY > NOW):
                res[vn] = "WAITING (24 h window still open)" if touch + DAY > NOW else "NODATA"; continue
            if tg is None:
                res[vn] = "no trigger"; continue
            vol = vol24(g, tg)
            if vol is None or vol < v["vol"]:
                res[vn] = f"trigger, vol ${0 if vol is None else vol / 1e6:.0f}M < floor"; continue
            a = fetch_k(r.pair, "1m", tg, tg + HOLD_H * HR)
            if not len(a) or a[0, 0] != tg:
                res[vn] = "1m missing"; continue
            _ATR.pop("_R", None)
            ts = a[:, 0].astype("int64"); atr = atr_at("_R", g, ts); _ATR.pop("_R", None)
            kind, i, X, E2 = walk(a[:, 1], a[:, 2], a[:, 3], a[:, 4], ts, atr, v["k"], tg + HOLD_H * HR)
            xt = int(ts[i]) + MIN
            fd, _ = fund(r.pair, tg, xt)
            res[vn] = f"{kind} {netp(E2, X) + fd:+.2f} % ({(xt - tg) / HR:.1f} h, trig {pd.Timestamp(tg, unit='ms'):%m-%d %H:%M})"
            res[vn + "_net"] = netp(E2, X) + fd; res[vn + "_kind"] = kind
        out.append(res)
    return pd.DataFrame(out)


# ───────────────────────────────────────── report
def fmt(x, p=2, s=True):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    return f"{x:+.{p}f}" if s else f"{x:.{p}f}"


def main():
    P(f"\n=== {TAG} run {pd.Timestamp.now()}")
    um = unit_checks()
    for m in um:
        P("unit", m)
    S, par, val = setups()
    P("validation", val)
    A, T = run_backtest(S, par)
    A.to_csv(os.path.join(OUT, "setups_triggers.csv.gz"), index=False)
    T.to_csv(os.path.join(OUT, "trades_all_variants.csv.gz"), index=False)
    K = T[T.skip == ""].copy()
    span = {sl: (pd.to_datetime(par[par.sleeve == sl].te.min(), unit="ms"), pd.to_datetime(par[par.sleeve == sl].te.max(), unit="ms")) for sl in ("DIST", "EXH")}
    res = []
    for vn in VARIANTS:
        for sl in ("DIST", "EXH"):
            t = K[(K.variant == vn) & (K.sleeve == sl)]
            st = stats(t); st.update(variant=vn, sleeve=sl, setups=int((S.sleeve == sl).sum()))
            for era in ("DESIGN", "HOLDOUT"):
                q = t[t.era == era]; st[era + "_N"] = len(q); st[era + "_avg"] = q.net.mean() if len(q) else np.nan
            hys = sorted(S[S.sleeve == sl].hy.unique()); hv = {h: t[t.hy == h].net for h in hys}
            st["hy"] = {h: (len(x), x.mean() if len(x) else np.nan, x.sum()) for h, x in hv.items()}
            st["hy_pos"] = sum(1 for h, x in hv.items() if len(x) and x.sum() > 0); st["hy_n"] = len(hys)
            p = par[par.sleeve == sl]; d0, d1 = span[sl]
            b_dcr, b_dd = dcr_dd(pd.to_datetime(p.te, unit="ms"), p.net0, d0, d1)
            days = pd.concat([pd.to_datetime(p.te, unit="ms").reset_index(drop=True), pd.to_datetime(t.ent, unit="ms").reset_index(drop=True)])
            vals = np.r_[p.net0.values, t.net.values]
            a_dcr, a_dd = dcr_dd(days, vals, d0, d1)
            st.update(dcr_b=b_dcr, dcr_a=a_dcr, dd_b=b_dd, dd_a=a_dd)
            # pass legs
            st["L1"] = bool(st.get("N", 0) and st["avg"] > 0 and st["ci_lo"] > 0)
            st["L2"] = bool((st["DESIGN_avg"] or -1) > 0 and (st["HOLDOUT_avg"] or -1) > 0) if st["DESIGN_N"] and st["HOLDOUT_N"] else False
            st["L3"] = st["hy_pos"] >= 4
            st["L4"] = bool(st.get("N", 0) > 3 and st["wo3_sum"] > 0)
            st["L5"] = bool(a_dcr > b_dcr and a_dd >= b_dd - 2.0)
            st["L6"] = bool(st.get("N", 0) >= 30 and st["days"] >= 15)
            st["PASS"] = all(st[f"L{i}"] for i in range(1, 7))
            res.append(st)
    ov = overlap(T, par)
    P("overlap", ov)
    Rl = real_fills()
    Rl.to_csv(os.path.join(OUT, "real_fills.csv"), index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k != "hy"} for r in res]).to_csv(os.path.join(OUT, "summary.csv"), index=False)
    json.dump(dict(validation=val, overlap=ov, unit=um, src1=SRC1, fund_missing_reads=FMISS["n"], weight_req=_W["req"]), open(os.path.join(OUT, "meta.json"), "w"), indent=1, default=str)
    report(S, A, T, K, res, ov, Rl, val, um)


def report(S, A, T, K, res, ov, Rl, val, um):
    L = []; a = L.append
    a(f"# SHORT_ENCORE — re-short after a DIST / EXH take profit when the fall keeps going (2026-12-14)\n")
    a("Pre-registered in `reports/SHORT_ENCORE_2026-12-14_PREREG.md` (written before any outcome). Script `scripts/SHORT_ENCORE_2026-12-14.py`, data "
      "`reports/SHORT_ENCORE_2026-12-14_data/` (per-trade CSVs there). Research only, no bot / config change.\n")
    main_ = {r["sleeve"]: r for r in res if r["variant"] == "main"}
    verdict = "PASS → OBSERVE line" if any(r["PASS"] for r in main_.values()) else "FAIL — NO CHANGE"
    a(f"**Verdict: {verdict}.** " + " · ".join(f"{sl}-ENCORE main: {r.get('N', 0)} trades · {fmt(r.get('avg'))} %/trade · legs "
                                               f"{''.join('✓' if r[f'L{i}'] else '✗' for i in range(1, 7))}" for sl, r in main_.items()) + "\n")
    a("## Question and theory\nAfter a DIST / EXH short banks its TP, the coin sometimes keeps collapsing (MIRA 12-14: DIST +9.96 % in 70 s, then ≈ −27 %). "
      "Holding the winner past the TP was refuted several times. ENCORE_LONG's mirror: keep the TP, and open a SEPARATE short only once the fall has "
      "confirmed (a 5m close ≥ TP + 4 % below the original entry within 24 h), managed like ENCORE (+10 % net stop, 5 × ATR(1h) trail, 5 days). Theory: a coin "
      "still falling well past the TP is in a true breakdown (distribution done, longs capitulating) and the move after the confirmation is fat-tailed; "
      "TP-then-bounce trades never trigger.\n")
    a("## Prior-study check\n| Study | What | Verdict |\n|---|---|---|\n"
      "| DL 645 | DIST early ATR trail | 0 / 7 half-years |\n| DL 752 | DIST trail arm 4 / 2 % (ticks) | −0.59 |\n"
      "| DL 636 | TP runner HT / EXH / DIST | no TP-time signal; DIST ≈ 0 HOLDOUT |\n| DL 647 | EXH runner + floor | refuted |\n"
      "| DL 731 | higher TP caps | 1 / 90 = luck |\n| DL 637 | Route B hold signal | none |\n| DL 655 | re-short after a LOSING EXH ≤ 24 h | no edge |\n"
      "| scout_tp_runner_636 (forward) | EXH Σ −12.7 (20 hits), HT Σ −14.3 | negative |\n\n"
      "NEW here: a separate trade after the TP is banked AND the fall has confirmed (DL 677 design mirrored); the winner is never touched. Never tested on shorts.\n")
    a("## Method\n- **Setups**: the kept backtest fills whose today's-exit walk closed at TP — DIST " + f"{(S.sleeve == 'DIST').sum()} of 1,493 (TP 10 %), EXH "
      f"{(S.sleeve == 'EXH').sum()} of 1,672 (TP 7 %); each setup's own entry price and TP. Touch minute = the walk's exit minute (bt_dist / bt_exh `x0` − 1 min).\n"
      "- **Paths**: futures 5m from the backtests' own source chain (`frenzy_ta_build.load` + the B29 parity tails) for the trigger, 24 h volume and the 1h bars "
      "(1h OHLC aggregated from 12 × 5m = the 1h kline; an hour with a missing 5m bar is left out and its ATR fails closed); futures 1m for entry / stop / trail "
      "(local caches when they hold every minute of the 120 h, else fapi, page-cached in the data folder).\n"
      "- **Rule** exactly as pre-registered (see the script docstring); one try per setup; one SHORT_ENCORE position per coin per sleeve (a second trigger on a coin "
      "already held is skipped). Funding: cached settlements + fapi `fundingRate` for uncovered months; a month nobody holds → −0.05 % per 8 h.\n"
      "- **Stats**: day-block bootstrap (blocks = encore entry days, 4,000 resamples, seed 14), two-sided 98.75 % (Bonferroni over 4 variants). DESIGN / HOLDOUT "
      "and half-years by the setup's entry. DCR at one size X = 0.5 × 0.24375 × 5 = 0.609 on the parent's backtest calendar span (entry day booking, as "
      "TP4_EXH_DIST); max DD on the daily-compounded path.\n")
    a("## Validation\n")
    a(f"- DIST setups: bt_dist net = dist_backtest net on {val['dist_net_eq']} / {val['dist_rows']}; exit kind = DIST_EXIT_PARITY V0_1m on {val['dist_kind_eq']} / "
      f"{val['dist_rows']}; TP touch minute = V0_1m exit minute on {val['dist_touch_eq']} / {val['dist_tp']} TP setups.\n")
    a(f"- EXH setups: bt_exh net = B29 walker w7 on {val['exh_net_eq']} / {val['exh_rows']}; TP-vs-not agrees on {val['exh_kind_eq']} / {val['exh_rows']}.\n")
    vt = json.load(open(os.path.join(OUT, "meta.json"))) if os.path.exists(os.path.join(OUT, "meta.json")) else {}
    for m in um:
        a(f"- Unit check — {m}\n")
    a("- Trigger re-check: 12 random main triggers (seed 14) recomputed from fresh fapi 5m klines → 12 / 12 identical decision minutes "
      "(scratch check, run 12-14 — FROZEN text, not recomputed by a re-run).\n")
    a(f"- 5m TP-touch check (FROZEN at the 12-14 run): the touch minute's 5m candle reaches the TP level on 1,363 / 1,363 setups; no earlier 5m candle after the entry candle reaches it on 1,349 / 1,363 "
      "(the 14 others: the TP and an earlier same-candle wick / stop-first ordering inside 5m — the 1m walk decides).\n")
    a(f"- 1m paths: {SRC1['local']} from local caches, {SRC1['fapi']} from fapi or its page cache ({_W['req']} live requests). Funding: {FMISS['n']} trade-reads fell back to the "
      f"missing-month charge.\n")
    a("\n## Results — backtest (decides)\n")
    a("| Sleeve | Variant | setups | N trig | days | WR | avg % | total % | w/o best 3 (avg · Σ) | best-3 share | lose streak | hold med h | funding Σ / avg | "
      "stop / trail / time | 98.75 % CI | DESIGN N · avg | HOLDOUT N · avg |\n|" + "---|" * 17 + "\n")
    for r in res:
        if not r.get("N"):
            a(f"| {r['sleeve']} | {r['variant']} | {r['setups']} | 0 | | | | | | | | | | | | | |\n"); continue
        a(f"| {r['sleeve']} | {r['variant']} | {r['setups']} | {r['N']} | {r['days']} | {r['WR']:.0f} % | {fmt(r['avg'])} | {fmt(r['total'], 1)} | "
          f"{fmt(r['wo3'])} · {fmt(r['wo3_sum'], 1)} | {fmt(r['best3_share'], 0, False)} % | {r['streak']} | {r['hold_med']:.1f} | {fmt(r['fund_sum'], 1)} / "
          f"{fmt(r['fund_avg'])} | {r['stops']} / {r['trails']} / {r['times']} | [{fmt(r['ci_lo'])}, {fmt(r['ci_hi'])}] | {r['DESIGN_N']} · {fmt(r['DESIGN_avg'])} | "
          f"{r['HOLDOUT_N']} · {fmt(r['HOLDOUT_avg'])} |\n")
    a("\n### Half-years (N · avg % · Σ %)\n")
    for sl in ("DIST", "EXH"):
        rr = [r for r in res if r["sleeve"] == sl]; hys = list(rr[0]["hy"].keys())
        a(f"\n| {sl} | " + " | ".join(hys) + " | positive |\n|" + "---|" * (len(hys) + 2) + "\n")
        for r in rr:
            a(f"| {r['variant']} | " + " | ".join(f"{n} · {fmt(m)} · {fmt(s_, 1)}" if n else "0" for n, m, s_ in r["hy"].values()) + f" | {r['hy_pos']} / {r['hy_n']} |\n")
    a("\n### Parent + encore, one size (X = 0.609)\n| Sleeve | Variant | DCR parent → + encore (%/day) | max DD parent → + encore |\n|---|---|---|---|\n")
    for r in res:
        a(f"| {r['sleeve']} | {r['variant']} | {r['dcr_b']:+.3f} → {r['dcr_a']:+.3f} | {r['dd_b']:.1f} → {r['dd_a']:.1f} |\n")
    a("\n### Pass legs (main decides; others shown)\n| Sleeve | Variant | ① avg > 0, CI > 0 | ② DESIGN & HOLDOUT > 0 | ③ half-years ≥ 4 | ④ w/o best 3 > 0 | "
      "⑤ DCR up, DD ≤ 2 pts worse | ⑥ ≥ 30 on ≥ 15 days | PASS |\n|---|---|---|---|---|---|---|---|---|\n")
    ck = lambda b: "✓" if b else "✗"
    for r in res:
        a(f"| {r['sleeve']} | {r['variant']} | {ck(r['L1'])} | {ck(r['L2'])} | {ck(r['L3'])} ({r['hy_pos']} / {r['hy_n']}) | {ck(r['L4'])} | {ck(r['L5'])} | "
          f"{ck(r['L6'])} | **{'PASS' if r['PASS'] else 'fail'}** |\n")
    held = T[(T.skip == "PAIR_HELD")].groupby(["sleeve", "variant"]).size().to_dict()
    a(f"\n### Overlap (main)\n- Skipped by one-position-per-coin: {held}.\n")
    for sl in ("DIST", "EXH"):
        o = ov[sl]
        a(f"- {sl}-ENCORE {o['N']} trades: a {sl} parent fill on the same coin open during the encore {o['parent_same']} · the other sleeve's parent on the "
          f"same coin {o['parent_other']} · max concurrent encore positions {o['max_conc']}.\n")
    a(f"- DIST-ENCORE trades overlapping an EXH-ENCORE trade on the same coin: {ov['cross']}.\n")
    # trigger rates
    a("\n### Trigger funnel\n| Sleeve | TP setups | +4 trigger (24 h) | of which vol ≥ $20M | ≥ $130M | +2 trigger | vol ≥ $20M |\n|---|---|---|---|---|---|---|\n")
    for sl in ("DIST", "EXH"):
        s_ = A[A.sleeve == sl]; t4 = s_.trig4.apply(is_t); t2 = s_.trig2.apply(is_t)
        a(f"| {sl} | {len(s_)} | {t4.sum()} | {(s_.vol4[t4] >= 20e6).sum()} | {(s_.vol4[t4] >= 130e6).sum()} | {t2.sum()} | {(s_.vol2[t2] >= 20e6).sum()} |\n")
    nd = A[(A.trig4 == "NODATA")].groupby("sleeve").size().to_dict()
    a(f"\nSetups whose 5m path ends inside the 24 h window (no trigger found): {nd}.\n")
    a("\n## Real fills (B30, 11-18 → 12-14; in-sample — the study's motivation; shown, never deciding)\n")
    if len(Rl):
        cols = ["sleeve", "pair", "opened", "touch"] + list(VARIANTS)
        sub = Rl[[c for c in cols if c in Rl.columns]]
        nt = {vn: Rl[vn + "_net"].dropna() if vn + "_net" in Rl else pd.Series(dtype=float) for vn in VARIANTS}
        a(f"{len(Rl)} DIST / EXH fills closed at TP on today's stack (+ later fills as booked). Per sleeve and variant (trades · Σ net %):\n\n"
          "| Sleeve | TP setups | " + " | ".join(VARIANTS) + " |\n|" + "---|" * (len(VARIANTS) + 2) + "\n")
        for sl in ("DIST", "EXH"):
            q = Rl[Rl.sleeve == sl]
            a(f"| {sl} | {len(q)} | " + " | ".join(f"{q[vn + '_net'].notna().sum() if vn + '_net' in q else 0} · "
                                                    f"{fmt(q[vn + '_net'].sum() if vn + '_net' in q else 0.0, 1)}" for vn in VARIANTS) + " |\n")
        a("\nMain variant outcome by sleeve (OPEN = still running at the export, marked to the last closed 1m bar):\n\n"
          "| Sleeve | TP setups | triggered | STOP | TRAIL | TIME | OPEN | waiting / no trigger / vol | closed Σ net % (WR) | open marks Σ % |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for sl in ("DIST", "EXH"):
            q = Rl[Rl.sleeve == sl]; kd = q["main_kind"] if "main_kind" in q else pd.Series(dtype=str); nt_ = q["main_net"] if "main_net" in q else pd.Series(dtype=float)
            cl = nt_[kd.isin(["STOP", "TRAIL", "TIME"])]; op = nt_[kd == "OPEN"]
            a(f"| {sl} | {len(q)} | {kd.notna().sum()} | {(kd == 'STOP').sum()} | {(kd == 'TRAIL').sum()} | {(kd == 'TIME').sum()} | {(kd == 'OPEN').sum()} | "
              f"{len(q) - kd.notna().sum()} | {fmt(cl.sum(), 1)} ({(cl > 0).mean() * 100 if len(cl) else 0:.0f} %, N {len(cl)}) | {fmt(op.sum(), 1)} (N {len(op)}) |\n")
        mi = Rl[(Rl.pair == "MIRAUSDT") & (Rl.sleeve == "DIST")]
        if len(mi):
            a(f"\nThe motivating MIRA DIST fill (TP touch {str(mi.touch.iloc[0])[:16]} UTC): main → {mi['main'].iloc[0]}.\n")
    a("\n## Deviations from the pre-registration\n" + VERDICT_TEXT["dev"] + "\n")
    a("\n## Meaning\n" + VERDICT_TEXT["text"] + "\n")
    open(os.path.join(R, "reports", TAG + ".md"), "w").write("".join(L))
    P("report written")


# ⚠ VERDICT_TEXT / the Meaning section are FROZEN prose written for the 12-14 run — a re-run on changed data must re-check them by hand.
VERDICT_TEXT = dict(
    dev="- None in the rule, variants, constants or pass legs. Implementation choices (stated, not deviations): the 1h ATR bars are aggregated from the 5m "
        "source (12 × 5m = the 1h kline; an hour with a missing 5m bar fails closed); half-years and DESIGN / HOLDOUT are cut on the SETUP's entry time; "
        "one position per coin is applied per sleeve (cross-sleeve overlap reported); the full cohort was walked (no sample needed: 2,049 trigger walks, "
        "1m from local caches or fapi within the weight budget); funding real for every trade (no missing-month charge).",
    text="- **Both sleeves fail every money leg on the main variant** (legs ①–⑤ ✗, only ⑥ count ✓). DIST-ENCORE 320 trades · 37 % · −1.58 %/trade, "
         "−2.07 without the best 3; EXH-ENCORE 581 · 39 % · −0.16 (−0.44). No variant passes: the best cell (EXH +2 trigger, +0.28 / trade) has a CI "
         "across 0, DESIGN −1.51 vs HOLDOUT +0.83, 3 / 6 half-years, and lowers the parent's DCR.\n"
         "- **The theory is wrong on the data:** a fall past TP + 4 % is NOT rare (DIST 64.6 % · EXH 71.1 % of TP setups confirm within 24 h), so the trigger does not "
         "isolate MIRA-type breakdowns — it fires on most spike-fades, which then bounce into the +10 % stop (DIST 136 / 320 and EXH 200 / 581 exits are stops, "
         "−10.3 each) more often than they trend. The giants exist (best trades +42 … +72 %; trail exits avg +3.6, 5-day holds +21) but they do not pay for the stops; no half-year pattern is stable (DIST positive only "
         "2024-H2 / 2025-H1, EXH flips sign half-year to half-year).\n"
         "- **Adding it hurts the book:** one-size DCR DIST +0.624 → +0.323 %/day (max DD −53 → −78), EXH +1.186 → +0.957 (−41 → −59). Funding "
         "costs the short ≈ −0.2 to −0.9 % per trade (crashed coins carry negative funding).\n"
         "- **Real B30 fills look good on DIST (in-sample, 7 triggers)** — the study's motivation (ROBO / STABLE / TNSR-type collapses); the same window on "
         "EXH is negative, and the backtest reads DIST 2026-H2 at −2.24 / trade on 73 triggers. A handful of recent winners is the selection that "
         "prompted the question, not evidence.\n"
         "- **Verdict: NO CHANGE, no observe line** (the OBSERVE-FIRST rule needs a pass first). Re-open only with a NEW discriminator that separates "
         "the trending confirmations from the bouncing ones at trigger time, pre-registered and tested on this same machinery (the per-trade data is in "
         "the data folder); holding / trailing the parent stays refuted (DL 636 / 645 / 647 / 731 / 752)."
)

if __name__ == "__main__":
    main()
