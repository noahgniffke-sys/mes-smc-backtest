"""
Session-Sweep Backtest on 3yr S&P CFD data (USA500IDXUSD, 2020-09 -> 2023-09).
Covers 2021 bull, 2022 bear, 2023 recovery -> validates uptrend AND downtrend.
Same logic as backtest.py; only the data loader changed (CSV in UTC -> ET).
"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np

ET = "America/New_York"

def load_csv(path):
    df = pd.read_csv(path, sep="\t", parse_dates=["Time"])
    df = df.rename(columns={"Time":"ts","Open":"open","High":"high","Low":"low","Close":"close"})
    df = df[["ts","open","high","low","close"]].set_index("ts")
    df.index = df.index.tz_localize("UTC").tz_convert(ET)
    return df.dropna()

print("Loading 3yr S&P CFD history ...")
m5 = load_csv("data/USA500IDXUSD_M5.csv")
h1 = load_csv("data/USA500IDXUSD_H1.csv")
d1 = load_csv("data/USA500IDXUSD_D1.csv")
d1.index = d1.index.normalize()

# ---- 4H trend from 1H ----
h4 = h1.resample("4h").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
h4["ema"] = h4["close"].ewm(span=50, adjust=False).mean()
h4["ema_prev"] = h4["ema"].shift(6)
h4["trend4h"] = np.where((h4["close"] > h4["ema"]) & (h4["ema"] > h4["ema_prev"]), 1,
                np.where((h4["close"] < h4["ema"]) & (h4["ema"] < h4["ema_prev"]), -1, 0))
d1["ema"] = d1["close"].ewm(span=20, adjust=False).mean()
d1["trendD"] = np.where(d1["close"] > d1["ema"], 1, -1)

def map_trend(base, src, col):
    s = src[[col]].copy(); s.index = s.index + pd.Timedelta(seconds=1)
    return pd.merge_asof(base.sort_index(), s.sort_index(), left_index=True, right_index=True, direction="backward")[col]

m5["trend4h"] = map_trend(m5, h4, "trend4h").values
m5["trendD"]  = map_trend(m5, d1, "trendD").values
m5["uptrend"]   = (m5["trend4h"]==1)
m5["downtrend"] = (m5["trend4h"]==-1)
m5["aligned_up"]   = (m5["trend4h"]==1) & (m5["trendD"]==1)
m5["aligned_down"] = (m5["trend4h"]==-1) & (m5["trendD"]==-1)

# ---- per-day session levels (ET) ----
m5["et_date"] = m5.index.normalize()
m5["hm"] = m5.index.hour + m5.index.minute/60.0
dates = sorted(m5["et_date"].unique())

levels = {}
for i, d in enumerate(dates):
    day = m5[m5["et_date"]==d]
    prev = m5[m5["et_date"]==dates[i-1]] if i>0 else None
    asia_part_prev = prev[prev["hm"]>=20.0] if prev is not None else None
    asia_part_today = day[day["hm"]<2.0]
    asia_parts = [x for x in [asia_part_prev, asia_part_today] if x is not None and len(x)]
    asia = pd.concat(asia_parts) if asia_parts else day.iloc[0:0]
    london = day[(day["hm"]>=2.0)&(day["hm"]<5.0)]
    lv = {}
    lv["asia_h"]   = asia["high"].max() if len(asia) else np.nan
    lv["asia_l"]   = asia["low"].min()  if len(asia) else np.nan
    lv["london_h"] = london["high"].max() if len(london) else np.nan
    lv["london_l"] = london["low"].min()  if len(london) else np.nan
    lv["pdh"]      = prev["high"].max() if prev is not None and len(prev) else np.nan
    lv["pdl"]      = prev["low"].min()  if prev is not None and len(prev) else np.nan
    levels[d] = lv

bars = m5.reset_index(drop=False).rename(columns={"index":"ts"})
n = len(bars)
TICK = 0.25
FWD = 24
RECL = 6
def in_kz(hm):  return (2.0<=hm<5.0) or (8.5<=hm<11.5)

def classify(idx, level, direction):
    seg = bars.iloc[idx+1:idx+1+FWD]
    if len(seg)<6: return None
    if direction==+1:
        sweep_low = bars["low"].iloc[idx]
        recl = seg["close"].iloc[:RECL].max() > level
        mfe = seg["high"].max() - level
        mae = level - seg["low"].min()
        net_up = seg["close"].iloc[min(11,len(seg)-1)] > level
        if recl and net_up and mfe>mae: return "REV"
        if seg["low"].min() < sweep_low - 2 and not recl: return "CONT"
        return "CHOP"
    else:
        sweep_high = bars["high"].iloc[idx]
        recl = seg["close"].iloc[:RECL].min() < level
        mfe = level - seg["low"].min()
        mae = seg["high"].max() - level
        net_dn = seg["close"].iloc[min(11,len(seg)-1)] < level
        if recl and net_dn and mfe>mae: return "REV"
        if seg["high"].max() > sweep_high + 2 and not recl: return "CONT"
        return "CHOP"

def run_event(level_key, direction, trend_col):
    res=[]; swept=set()
    for idx in range(1, n-FWD):
        r=bars.iloc[idx]
        if not in_kz(r["hm"]) or not r[trend_col]: continue
        lv=levels.get(r["et_date"],{}); level=lv.get(level_key,np.nan)
        if np.isnan(level): continue
        if level_key.startswith("asia") and r["hm"]<2.0: continue
        if level_key.startswith("london") and r["hm"]<5.0: continue
        if direction==+1: pen = r["low"]<level and bars["low"].iloc[idx-1]>=level
        else:             pen = r["high"]>level and bars["high"].iloc[idx-1]<=level
        if not pen: continue
        key=(r["et_date"],level_key)
        if key in swept: continue
        swept.add(key)
        c=classify(idx, level, direction)
        if c: res.append(c)
    return res

def pct(res):
    if not res: return "n=0"
    s=pd.Series(res); v=s.value_counts(); tot=len(s)
    return f"n={tot:>4} | REV {100*v.get('REV',0)/tot:4.0f}% | CONT {100*v.get('CONT',0)/tot:4.0f}% | CHOP {100*v.get('CHOP',0)/tot:4.0f}%"

def sim(level_key, trend_col, direction, R=2.0, lb=6, win=12):
    trades=[]; swept=set()
    for idx in range(lb+1, n-FWD):
        r=bars.iloc[idx]
        if not in_kz(r["hm"]) or not r[trend_col]: continue
        lv=levels.get(r["et_date"],{}); level=lv.get(level_key,np.nan)
        if np.isnan(level): continue
        if level_key.startswith("asia") and r["hm"]<2.0: continue
        if level_key.startswith("london") and r["hm"]<5.0: continue
        if direction==+1: pen = bars["low"].iloc[idx-1]>=level and r["low"]<level
        else:             pen = bars["high"].iloc[idx-1]<=level and r["high"]>level
        if not pen: continue
        key=(r["et_date"],level_key)
        if key in swept: continue
        swept.add(key)
        if direction==+1:
            ext=r["low"]; micro=bars["high"].iloc[idx-lb:idx].max(); entry=None
            for j in range(idx+1,min(idx+1+win,n)):
                ext=min(ext,bars["low"].iloc[j])
                if bars["close"].iloc[j]>micro: entry=bars["close"].iloc[j]; ej=j; break
            if entry is None: continue
            stop=ext-2*TICK; risk=entry-stop
            if risk<=0: continue
            tgt=entry+R*risk; out=None
            for k in range(ej+1,min(ej+1+FWD,n)):
                if bars["low"].iloc[k]<=stop: out=-1.0; break
                if bars["high"].iloc[k]>=tgt: out=R; break
            if out is None: out=(bars["close"].iloc[min(ej+FWD,n-1)]-entry)/risk
        else:
            ext=r["high"]; micro=bars["low"].iloc[idx-lb:idx].min(); entry=None
            for j in range(idx+1,min(idx+1+win,n)):
                ext=max(ext,bars["high"].iloc[j])
                if bars["close"].iloc[j]<micro: entry=bars["close"].iloc[j]; ej=j; break
            if entry is None: continue
            stop=ext+2*TICK; risk=stop-entry
            if risk<=0: continue
            tgt=entry-R*risk; out=None
            for k in range(ej+1,min(ej+1+FWD,n)):
                if bars["high"].iloc[k]>=stop: out=-1.0; break
                if bars["low"].iloc[k]<=tgt: out=R; break
            if out is None: out=(entry-bars["close"].iloc[min(ej+FWD,n-1)])/risk
        trades.append(out)
    return trades

print(f"\nData: 5m {len(m5)} bars  {m5.index.min().date()} -> {m5.index.max().date()}  ({len(dates)} ET days)")
print(f"Regime (4H): uptrend {100*m5['uptrend'].mean():.0f}% | downtrend {100*m5['downtrend'].mean():.0f}% | neutral {100*(m5['trend4h']==0).mean():.0f}%")

print("\n================ OUTCOME MATRIX (3yr, real overnight data) ================")
print("\n--- UPTREND (4H up) : LOW sweeps -> expect REV up ---")
print(f"  Asia LOW swept     : {pct(run_event('asia_l',+1,'uptrend'))}")
print(f"  London LOW swept   : {pct(run_event('london_l',+1,'uptrend'))}")
print(f"  Prev-Day LOW swept : {pct(run_event('pdl',+1,'uptrend'))}")
print(f"  (ctrl) HIGH swept  : {pct(run_event('asia_h',-1,'uptrend')+run_event('london_h',-1,'uptrend'))}")
print("\n--- UPTREND + DAILY ALIGNED ---")
print(f"  Asia LOW swept     : {pct(run_event('asia_l',+1,'aligned_up'))}")
print(f"  London LOW swept   : {pct(run_event('london_l',+1,'aligned_up'))}")
print("\n--- DOWNTREND (4H down) : HIGH sweeps -> expect REV down (mirror) ---")
print(f"  Asia HIGH swept    : {pct(run_event('asia_h',-1,'downtrend'))}")
print(f"  London HIGH swept  : {pct(run_event('london_h',-1,'downtrend'))}")
print(f"  Prev-Day HIGH swept: {pct(run_event('pdh',-1,'downtrend'))}")
print(f"  (ctrl) LOW swept   : {pct(run_event('asia_l',+1,'downtrend')+run_event('london_l',+1,'downtrend'))}")

print("\n================ STRATEGY SIM (sweep -> BOS -> entry, stop beyond sweep, 2R) ================")
for label,lk,tc,dr in [("LONG  Asia-low, 4H up","asia_l","uptrend",+1),
                       ("LONG  Asia-low, 4H+D up","asia_l","aligned_up",+1),
                       ("LONG  London-low, 4H up","london_l","uptrend",+1),
                       ("SHORT Asia-high, 4H dn","asia_h","downtrend",-1),
                       ("SHORT Asia-high, 4H+D dn","asia_h","aligned_down",-1),
                       ("SHORT London-high, 4H dn","london_h","downtrend",-1)]:
    t=sim(lk,tc,dr)
    if t:
        a=np.array(t); print(f"  {label:26} | trades={len(t):>4} | win {100*(a>0).mean():4.0f}% | avg {a.mean():+.2f}R | total {a.sum():+6.1f}R")
    else:
        print(f"  {label:26} | n=0")
print("\n(2R target: win>33% => positive expectancy.)")
