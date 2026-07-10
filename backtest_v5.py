"""
v5 — Per-timeframe confluence ablation.
Question: which confluence earns its place at each timeframe (5m vs 15m entry,
4H/Daily as bias)? Ladder per mark/TF:
  sweep-only -> +BOS -> +BOS+FVG retrace -> +discount-zone filter
each in trend regimes: any / 4H up / 4H+Daily aligned, killzone-only vs all-day.
Data: 3yr S&P CFD (2020-09 -> 2023-09), same as v4. Windows are TIME-matched
across TFs (60min BOS window, 60min fill window, 2h management).
"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
ET = "America/New_York"

def load_csv(p):
    df = pd.read_csv(p, sep="\t", parse_dates=["Time"]).rename(
        columns={"Time": "ts", "Open": "open", "High": "high", "Low": "low", "Close": "close"})
    df = df[["ts", "open", "high", "low", "close"]].set_index("ts")
    df.index = df.index.tz_localize("UTC").tz_convert(ET)
    return df.dropna()

print("Loading 3yr history ...")
m5 = load_csv("data/USA500IDXUSD_M5.csv")
h1 = load_csv("data/USA500IDXUSD_H1.csv")
d1 = load_csv("data/USA500IDXUSD_D1.csv")
d1.index = d1.index.normalize()

h4 = h1.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
h4["ema"] = h4["close"].ewm(span=50, adjust=False).mean(); h4["ep"] = h4["ema"].shift(6)
h4["t4"] = np.where((h4["close"] > h4["ema"]) & (h4["ema"] > h4["ep"]), 1,
            np.where((h4["close"] < h4["ema"]) & (h4["ema"] < h4["ep"]), -1, 0))
d1["ema"] = d1["close"].ewm(span=20, adjust=False).mean()
d1["tD"] = np.where(d1["close"] > d1["ema"], 1, -1)

def mp(base, src, col):
    s = src[[col]].copy(); s.index = s.index + pd.Timedelta(seconds=1)
    return pd.merge_asof(base.sort_index(), s.sort_index(),
                         left_index=True, right_index=True, direction="backward")[col]

# Session levels from 5m precision regardless of entry TF
m5["et_date"] = m5.index.normalize(); m5["hm"] = m5.index.hour + m5.index.minute / 60.0
dates = sorted(m5["et_date"].unique())
levels = {}
for i, d in enumerate(dates):
    day = m5[m5["et_date"] == d]; prev = m5[m5["et_date"] == dates[i - 1]] if i > 0 else None
    ap = prev[prev["hm"] >= 20.0] if prev is not None else None; at = day[day["hm"] < 2.0]
    parts = [x for x in [ap, at] if x is not None and len(x)]
    asia = pd.concat(parts) if parts else day.iloc[0:0]
    lon = day[(day["hm"] >= 2.0) & (day["hm"] < 5.0)]
    levels[d] = {"asia_h": asia["high"].max() if len(asia) else np.nan,
                 "asia_l": asia["low"].min() if len(asia) else np.nan,
                 "london_h": lon["high"].max() if len(lon) else np.nan,
                 "london_l": lon["low"].min() if len(lon) else np.nan}

def prep(df):
    df = df.copy()
    df["t4"] = mp(df, h4, "t4").values
    df["tD"] = mp(df, d1, "tD").values
    df["up"] = df["t4"] == 1
    df["aup"] = (df["t4"] == 1) & (df["tD"] == 1)
    df["dn"] = df["t4"] == -1
    df["adn"] = (df["t4"] == -1) & (df["tD"] == -1)
    df["et_date"] = df.index.normalize(); df["hm"] = df.index.hour + df.index.minute / 60.0
    # 120-bar dealing range -> discount when close below midpoint
    df["dr_mid"] = (df["high"].rolling(120, min_periods=20).max()
                    + df["low"].rolling(120, min_periods=20).min()) / 2.0
    df["disc"] = df["close"] < df["dr_mid"]
    return df.reset_index(drop=False)

m15 = m5.set_index("ts" if "ts" in m5.columns else m5.index.name or "index") if False else None
m15 = m5[["open", "high", "low", "close"]].resample("15min").agg(
    {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
TFS = {"5m": (prep(m5[["open", "high", "low", "close"]]), 12, 12, 24),
       "15m": (prep(m15), 4, 4, 8)}   # bos_win, fill_win, fwd  (time-matched: 60m/60m/2h)
TICK = 0.25
LB_MIN = 30  # micro-swing lookback in minutes

def in_kz(hm): return (2.0 <= hm < 5.0) or (8.5 <= hm < 11.5)

def sim(tf, level_key, direction, trend="any", mode="bos_fvg", kz=True, disc=False, R=2.0):
    bars, bos_win, fill_win, FWD = TFS[tf]
    lb = max(2, int(LB_MIN / (5 if tf == "5m" else 15)))
    n = len(bars)
    H = bars["high"].values; L = bars["low"].values; C = bars["close"].values
    out = []; swept = set()
    for idx in range(lb + 1, n - FWD - fill_win):
        r = bars.iloc[idx]
        if kz and not in_kz(r["hm"]): continue
        if trend == "up" and not r["up"]: continue
        if trend == "aup" and not r["aup"]: continue
        if trend == "dn" and not r["dn"]: continue
        if trend == "adn" and not r["adn"]: continue
        lv = levels.get(r["et_date"], {}); level = lv.get(level_key, np.nan)
        if np.isnan(level): continue
        if level_key.startswith("asia") and r["hm"] < 2.0: continue
        if level_key.startswith("london") and r["hm"] < 5.0: continue
        if direction == +1: pen = L[idx - 1] >= level and L[idx] < level
        else:               pen = H[idx - 1] <= level and H[idx] > level
        if not pen: continue
        key = (r["et_date"], level_key)
        if key in swept: continue
        swept.add(key)
        if disc:
            ok = bars["disc"].values[idx] if direction == +1 else not bars["disc"].values[idx]
            if not ok: continue
        if direction == +1:
            ext = L[idx]
            if mode == "sweep":
                entry = C[idx]; stop = L[idx] - 2 * TICK; risk = entry - stop
                if risk <= 0: continue
                tgt = entry + R * risk; o = None
                for k in range(idx + 1, min(idx + 1 + FWD, n)):
                    if L[k] <= stop: o = -1.0; break
                    if H[k] >= tgt: o = R; break
                if o is None: o = (C[min(idx + FWD, n - 1)] - entry) / risk
                out.append(o); continue
            micro = H[idx - lb:idx].max(); ej = None
            for j in range(idx + 1, min(idx + 1 + bos_win, n)):
                ext = min(ext, L[j])
                if C[j] > micro: ej = j; break
            if ej is None: continue
            if mode == "bos":
                entry = C[ej]; stop = ext - 2 * TICK; risk = entry - stop
                if risk <= 0: continue
                tgt = entry + R * risk; o = None
                for k in range(ej + 1, min(ej + 1 + FWD, n)):
                    if L[k] <= stop: o = -1.0; break
                    if H[k] >= tgt: o = R; break
                if o is None: o = (C[min(ej + FWD, n - 1)] - entry) / risk
                out.append(o); continue
            fvg = None
            for a in range(max(idx, 1), ej - 1):
                if L[a + 2] > H[a]: fvg = (H[a], L[a + 2])
            if fvg is None: continue
            entry = (fvg[0] + fvg[1]) / 2.0; stop = ext - 2 * TICK; risk = entry - stop
            if risk <= 0: continue
            tgt = entry + R * risk; o = None
            for f in range(ej + 1, min(ej + 1 + fill_win, n)):
                if L[f] <= entry:
                    for k in range(f, min(f + FWD, n)):
                        if L[k] <= stop: o = -1.0; break
                        if H[k] >= tgt: o = R; break
                    if o is None: o = (C[min(f + FWD, n - 1)] - entry) / risk
                    break
            if o is not None: out.append(o)
        else:
            ext = H[idx]
            if mode == "sweep":
                entry = C[idx]; stop = H[idx] + 2 * TICK; risk = stop - entry
                if risk <= 0: continue
                tgt = entry - R * risk; o = None
                for k in range(idx + 1, min(idx + 1 + FWD, n)):
                    if H[k] >= stop: o = -1.0; break
                    if L[k] <= tgt: o = R; break
                if o is None: o = (entry - C[min(idx + FWD, n - 1)]) / risk
                out.append(o); continue
            micro = L[idx - lb:idx].min(); ej = None
            for j in range(idx + 1, min(idx + 1 + bos_win, n)):
                ext = max(ext, H[j])
                if C[j] < micro: ej = j; break
            if ej is None: continue
            if mode == "bos":
                entry = C[ej]; stop = ext + 2 * TICK; risk = stop - entry
                if risk <= 0: continue
                tgt = entry - R * risk; o = None
                for k in range(ej + 1, min(ej + 1 + FWD, n)):
                    if H[k] >= stop: o = -1.0; break
                    if L[k] <= tgt: o = R; break
                if o is None: o = (entry - C[min(ej + FWD, n - 1)]) / risk
                out.append(o); continue
            fvg = None
            for a in range(max(idx, 1), ej - 1):
                if H[a + 2] < L[a]: fvg = (L[a], H[a + 2])
            if fvg is None: continue
            entry = (fvg[0] + fvg[1]) / 2.0; stop = ext + 2 * TICK; risk = stop - entry
            if risk <= 0: continue
            tgt = entry - R * risk; o = None
            for f in range(ej + 1, min(ej + 1 + fill_win, n)):
                if H[f] >= entry:
                    for k in range(f, min(f + FWD, n)):
                        if H[k] >= stop: o = -1.0; break
                        if L[k] <= tgt: o = R; break
                    if o is None: o = (entry - C[min(f + FWD, n - 1)]) / risk
                    break
            if o is not None: out.append(o)
    return out

def row(t):
    if not t: return "n=0".rjust(36)
    a = np.array(t)
    return f"n={len(t):>4} win {100 * (a > 0).mean():3.0f}% avg {a.mean():+.2f}R tot {a.sum():+7.1f}R"

print(f"5m bars: {len(TFS['5m'][0])}   15m bars: {len(TFS['15m'][0])}")
print("\n================ CONFLUENCE LADDER (Asia-low LONG, killzone-only) ================")
print(f"{'TF / ladder step':34} {'ANY trend':>38} {'4H up':>38} {'4H+D up':>38}")
for tf in ["5m", "15m"]:
    for mode, name in [("sweep", "sweep only"), ("bos", "sweep+BOS"),
                       ("bos_fvg", "sweep+BOS+FVG"), ]:
        print(f"{tf:>4} {name:28}  {row(sim(tf,'asia_l',+1,'any',mode)):>38} {row(sim(tf,'asia_l',+1,'up',mode)):>38} {row(sim(tf,'asia_l',+1,'aup',mode)):>38}")
    print(f"{tf:>4} {'+ discount zone':28}  {row(sim(tf,'asia_l',+1,'any','bos_fvg',disc=True)):>38} {row(sim(tf,'asia_l',+1,'up','bos_fvg',disc=True)):>38} {row(sim(tf,'asia_l',+1,'aup','bos_fvg',disc=True)):>38}")

print("\n================ KILLZONE VALUE (full ladder, 4H up) ================")
for tf in ["5m", "15m"]:
    print(f"{tf:>4} killzone-only : {row(sim(tf,'asia_l',+1,'up','bos_fvg',kz=True))}")
    print(f"{tf:>4} all hours     : {row(sim(tf,'asia_l',+1,'up','bos_fvg',kz=False))}")

print("\n================ LONDON LOW (full ladder) ================")
for tf in ["5m", "15m"]:
    print(f"{tf:>4} London-low LONG 4H up : {row(sim(tf,'london_l',+1,'up','bos_fvg'))}")
    print(f"{tf:>4} London-low LONG 4H+D  : {row(sim(tf,'london_l',+1,'aup','bos_fvg'))}")

print("\n================ SHORTS RE-CHECK (full ladder, with trend) ================")
for tf in ["5m", "15m"]:
    print(f"{tf:>4} Asia-high SHORT 4H dn   : {row(sim(tf,'asia_h',-1,'dn','bos_fvg'))}")
    print(f"{tf:>4} Asia-high SHORT 4H+D dn : {row(sim(tf,'asia_h',-1,'adn','bos_fvg'))}")
    print(f"{tf:>4} London-high SHORT 4H dn : {row(sim(tf,'london_h',-1,'dn','bos_fvg'))}")

print("\n================ TREND-FILTER VALUE (5m full ladder, Asia low) ================")
print(f"  no trend filter : {row(sim('5m','asia_l',+1,'any','bos_fvg'))}")
print(f"  4H only         : {row(sim('5m','asia_l',+1,'up','bos_fvg'))}")
print(f"  4H + Daily      : {row(sim('5m','asia_l',+1,'aup','bos_fvg'))}")
print("\nDone.")
