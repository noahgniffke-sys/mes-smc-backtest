"""
MES/ES Session-Sweep Backtest
Tests the hypothesis: in an uptrend, an Asia/London LOW swept during London/NY
killzone is usually a FAKEOUT that reverses UP. Entry = sweep -> 5m BOS -> long.

Methodology:
  Trend  : 4H EMA(50) slope + price; Daily EMA(20). No lookahead (state known at bar t).
  Levels : Asia & London session H/L, prior-day H/L, computed per ET trading day.
  Sweep  : first penetration of a level by a 5m wick inside a killzone window.
  Outcome: REV (reclaim + net up) / CONT (keeps going) / CHOP, over next 2h.
  Strategy sim: sweep -> 5m BOS up -> enter, stop below sweep low, target 2R.
All times converted to America/New_York. MES tick = 0.25.
"""
import warnings; warnings.filterwarnings("ignore")
import yfinance as yf
import pandas as pd
import numpy as np

ET = "America/New_York"

def get(interval, period):
    df = yf.download("ES=F", period=period, interval=interval, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open","High","Low","Close"]].copy()
    df.columns = ["open","high","low","close"]
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(ET)
    return df.dropna()

print("Downloading ES=F ...")
m5  = get("5m", "60d")
h1  = get("1h", "730d")
d1  = get("1d", "730d")
d1.index = d1.index.normalize()

# ---- 4H trend from 1H (no lookahead: state at each bar uses only closed history) ----
h4 = h1.resample("4h").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
h4["ema"] = h4["close"].ewm(span=50, adjust=False).mean()
h4["ema_prev"] = h4["ema"].shift(6)
h4["trend4h"] = np.where((h4["close"] > h4["ema"]) & (h4["ema"] > h4["ema_prev"]), 1,
                np.where((h4["close"] < h4["ema"]) & (h4["ema"] < h4["ema_prev"]), -1, 0))

d1["ema"] = d1["close"].ewm(span=20, adjust=False).mean()
d1["trendD"] = np.where(d1["close"] > d1["ema"], 1, -1)

# map trend onto 5m bars via merge_asof (last CLOSED higher-tf bar at/just-before)
def map_trend(base, src, col):
    s = src[[col]].copy(); s.index = s.index + pd.Timedelta(seconds=1)  # only use bar after it closed
    return pd.merge_asof(base.sort_index(), s.sort_index(), left_index=True, right_index=True, direction="backward")[col]

m5["trend4h"] = map_trend(m5, h4, "trend4h").values
d_for_map = d1.copy(); d_for_map.index = d_for_map.index.tz_localize(ET) if d_for_map.index.tz is None else d_for_map.index
m5["trendD"]  = map_trend(m5, d_for_map, "trendD").values
m5["uptrend"]   = (m5["trend4h"]==1)
m5["downtrend"] = (m5["trend4h"]==-1)
m5["aligned_up"]   = (m5["trend4h"]==1) & (m5["trendD"]==1)
m5["aligned_down"] = (m5["trend4h"]==-1) & (m5["trendD"]==-1)

# ---- per-day session levels (ET). Asia = prior 20:00->00:00 ; London KZ 02:00-05:00 ; NY AM 08:30-11:30
m5["et_date"] = m5.index.normalize()
m5["hm"] = m5.index.hour + m5.index.minute/60.0
dates = sorted(m5["et_date"].unique())

levels = {}   # date -> dict of levels
day_high_low = {}
for i, d in enumerate(dates):
    day = m5[m5["et_date"]==d]
    prev = m5[m5["et_date"]==dates[i-1]] if i>0 else None
    asia_part_prev = prev[prev["hm"]>=20.0] if prev is not None else None
    asia_part_today = day[day["hm"]<2.0]   # 00:00-02:00 spillover
    asia_parts = [x for x in [asia_part_prev, asia_part_today] if x is not None and len(x)]
    asia = pd.concat(asia_parts) if asia_parts else day.iloc[0:0]
    london = day[(day["hm"]>=2.0)&(day["hm"]<5.0)]
    pd_prev = prev
    lv = {}
    lv["asia_h"]   = asia["high"].max() if len(asia) else np.nan
    lv["asia_l"]   = asia["low"].min()  if len(asia) else np.nan
    lv["london_h"] = london["high"].max() if len(london) else np.nan
    lv["london_l"] = london["low"].min()  if len(london) else np.nan
    lv["pdh"]      = pd_prev["high"].max() if pd_prev is not None and len(pd_prev) else np.nan
    lv["pdl"]      = pd_prev["low"].min()  if pd_prev is not None and len(pd_prev) else np.nan
    levels[d] = lv

# ---- sweep detection + outcome classification ----
# killzones where a sweep "counts": London 02:00-05:00, NY AM 08:30-11:30
def in_kz(hm):  return (2.0<=hm<5.0) or (8.5<=hm<11.5)

bars = m5.reset_index(drop=False).rename(columns={"index":"ts"})
n = len(bars)
TICK = 0.25
FWD = 24      # 2h outcome window on 5m
RECL = 6      # 30m reclaim window

def classify(idx, level, direction):
    """direction=+1 means LOW sweep (expect reversal UP); -1 means HIGH sweep (reversal DOWN)."""
    seg = bars.iloc[idx+1:idx+1+FWD]
    if len(seg)<6: return None
    if direction==+1:
        sweep_low = bars["low"].iloc[idx]
        recl = seg["close"].iloc[:RECL].max() > level
        mfe = seg["high"].max() - level     # up move (reversal favorable)
        mae = level - seg["low"].min()      # further down (continuation)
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

def run_event(level_key, direction, trend_col, require_first=True):
    """Scan for first penetration of a level within a killzone, under given trend filter."""
    res = []
    swept_today = set()
    for idx in range(1, n-FWD):
        r = bars.iloc[idx]
        if not in_kz(r["hm"]): continue
        if not r[trend_col]: continue
        lv = levels.get(r["et_date"], {})
        level = lv.get(level_key, np.nan)
        if np.isnan(level): continue
        key = (r["et_date"], level_key)
        # don't sweep a level during the session that forms it
        if level_key.startswith("asia") and r["hm"]<2.0: continue
        if level_key.startswith("london") and r["hm"]<5.0: continue
        if direction==+1:
            pen = r["low"] < level and bars["low"].iloc[idx-1] >= level
        else:
            pen = r["high"] > level and bars["high"].iloc[idx-1] <= level
        if not pen: continue
        if require_first and key in swept_today: continue
        swept_today.add(key)
        c = classify(idx, level, direction)
        if c: res.append(c)
    return res

def pct(res):
    if not res: return "n=0"
    s = pd.Series(res); v = s.value_counts()
    tot = len(s)
    return f"n={tot:>3} | REV {100*v.get('REV',0)/tot:4.0f}% | CONT {100*v.get('CONT',0)/tot:4.0f}% | CHOP {100*v.get('CHOP',0)/tot:4.0f}%"

print(f"\nData: 5m {len(m5)} bars  {m5.index.min().date()} -> {m5.index.max().date()}  ({len(dates)} ET days)")
up_share = 100*m5['uptrend'].mean(); dn_share=100*m5['downtrend'].mean()
print(f"Regime (4H): uptrend {up_share:.0f}% of bars | downtrend {dn_share:.0f}% | aligned-up {100*m5['aligned_up'].mean():.0f}%")

print("\n================ OUTCOME MATRIX (real ES data) ================")
print("\n--- UPTREND (4H up) : LOW sweeps -> expect REV up if hypothesis holds ---")
print(f"  Asia LOW swept       : {pct(run_event('asia_l',+1,'uptrend'))}")
print(f"  London LOW swept     : {pct(run_event('london_l',+1,'uptrend'))}")
print(f"  Prev-Day LOW swept   : {pct(run_event('pdl',+1,'uptrend'))}")
print(f"  (control) HIGH swept : {pct(run_event('asia_h',-1,'uptrend')+run_event('london_h',-1,'uptrend'))}  <- expect CONT up, REV here = bad")

print("\n--- UPTREND + DAILY ALIGNED : LOW sweeps ---")
print(f"  Asia LOW swept       : {pct(run_event('asia_l',+1,'aligned_up'))}")
print(f"  London LOW swept     : {pct(run_event('london_l',+1,'aligned_up'))}")

print("\n--- DOWNTREND (4H down) : HIGH sweeps -> expect REV down (mirror) ---")
print(f"  Asia HIGH swept      : {pct(run_event('asia_h',-1,'downtrend'))}")
print(f"  London HIGH swept    : {pct(run_event('london_h',-1,'downtrend'))}")
print(f"  Prev-Day HIGH swept  : {pct(run_event('pdh',-1,'downtrend'))}")

# ---- STRATEGY SIM: sweep -> 5m BOS up -> long, stop below sweep low, target 2R ----
def sim_long(level_key, trend_col, R=2.0, bos_lookback=6, bos_window=12):
    trades=[]
    swept=set()
    for idx in range(bos_lookback+1, n-FWD):
        r=bars.iloc[idx]
        if not in_kz(r["hm"]) or not r[trend_col]: continue
        lv=levels.get(r["et_date"],{}); level=lv.get(level_key,np.nan)
        if np.isnan(level): continue
        if level_key.startswith("asia") and r["hm"]<2.0: continue
        if bars["low"].iloc[idx-1]>=level and r["low"]<level:
            key=(r["et_date"],level_key)
            if key in swept: continue
            swept.add(key)
            sweep_low=r["low"]
            micro_high=bars["high"].iloc[idx-bos_lookback:idx].max()
            # look for BOS: close above micro_high within window
            entry=None
            for j in range(idx+1, min(idx+1+bos_window,n)):
                if bars["low"].iloc[j] < sweep_low: sweep_low=bars["low"].iloc[j]  # track deeper sweep
                if bars["close"].iloc[j] > micro_high:
                    entry=bars["close"].iloc[j]; ent_idx=j; break
            if entry is None: continue
            stop=sweep_low - 2*TICK
            risk=entry-stop
            if risk<=0: continue
            target=entry + R*risk
            outcome=None
            for k in range(ent_idx+1, min(ent_idx+1+FWD,n)):
                if bars["low"].iloc[k]<=stop: outcome=-1.0; break
                if bars["high"].iloc[k]>=target: outcome=R; break
            if outcome is None:
                outcome=(bars["close"].iloc[min(ent_idx+FWD,n-1)]-entry)/risk
            trades.append(outcome)
    return trades

print("\n================ STRATEGY SIM: sweep -> 5m BOS -> long (stop below sweep, 2R target) ================")
for label, lk, tc in [("Asia-low sweep, 4H up","asia_l","uptrend"),
                      ("Asia-low sweep, 4H+D up","asia_l","aligned_up"),
                      ("London-low sweep, 4H up","london_l","uptrend")]:
    t=sim_long(lk,tc)
    if t:
        a=np.array(t); wr=100*(a>0).mean(); exp=a.mean()
        print(f"  {label:28} | trades={len(t):>3} | win {wr:4.0f}% | avg {exp:+.2f}R | total {a.sum():+.1f}R")
    else:
        print(f"  {label:28} | n=0")
print("\n(2R target, win rate >40% => positive expectancy. Small samples flagged by trade count.)")
