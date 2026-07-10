"""
v4 — Faithful ICT confluence entry off the 4 session marks.
Model:  tap liquidity beyond mark (SWEEP) -> displacement BOS that LEAVES AN FVG
        -> enter on the RETRACE into the FVG -> stop beyond sweep -> 2R.
This is the real ICT entry (sweep + BOS + FVG), not just a single BOS.
Compares each mark in ANY / WITH-trend / COUNTER-trend regimes vs v3 (BOS-only).
Data: 3yr S&P CFD overnight (2020-09 -> 2023-09).
"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
ET="America/New_York"
def load_csv(p):
    df=pd.read_csv(p,sep="\t",parse_dates=["Time"]).rename(columns={"Time":"ts","Open":"open","High":"high","Low":"low","Close":"close"})
    df=df[["ts","open","high","low","close"]].set_index("ts"); df.index=df.index.tz_localize("UTC").tz_convert(ET)
    return df.dropna()
print("Loading 3yr history ...")
m5=load_csv("data/USA500IDXUSD_M5.csv"); h1=load_csv("data/USA500IDXUSD_H1.csv"); d1=load_csv("data/USA500IDXUSD_D1.csv")
d1.index=d1.index.normalize()
h4=h1.resample("4h").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
h4["ema"]=h4["close"].ewm(span=50,adjust=False).mean(); h4["ep"]=h4["ema"].shift(6)
h4["t4"]=np.where((h4["close"]>h4["ema"])&(h4["ema"]>h4["ep"]),1,np.where((h4["close"]<h4["ema"])&(h4["ema"]<h4["ep"]),-1,0))
d1["ema"]=d1["close"].ewm(span=20,adjust=False).mean(); d1["tD"]=np.where(d1["close"]>d1["ema"],1,-1)
def mp(base,src,col):
    s=src[[col]].copy(); s.index=s.index+pd.Timedelta(seconds=1)
    return pd.merge_asof(base.sort_index(),s.sort_index(),left_index=True,right_index=True,direction="backward")[col]
m5["t4"]=mp(m5,h4,"t4").values
m5["tD"]=mp(m5,d1,"tD").values
m5["uptrend"]=(m5["t4"]==1); m5["downtrend"]=(m5["t4"]==-1)
m5["aup"]=(m5["t4"]==1)&(m5["tD"]==1); m5["adn"]=(m5["t4"]==-1)&(m5["tD"]==-1)
m5["et_date"]=m5.index.normalize(); m5["hm"]=m5.index.hour+m5.index.minute/60.0
dates=sorted(m5["et_date"].unique())
levels={}
for i,d in enumerate(dates):
    day=m5[m5["et_date"]==d]; prev=m5[m5["et_date"]==dates[i-1]] if i>0 else None
    ap=prev[prev["hm"]>=20.0] if prev is not None else None; at=day[day["hm"]<2.0]
    parts=[x for x in [ap,at] if x is not None and len(x)]; asia=pd.concat(parts) if parts else day.iloc[0:0]
    lon=day[(day["hm"]>=2.0)&(day["hm"]<5.0)]
    levels[d]={"asia_h":asia["high"].max() if len(asia) else np.nan,"asia_l":asia["low"].min() if len(asia) else np.nan,
               "london_h":lon["high"].max() if len(lon) else np.nan,"london_l":lon["low"].min() if len(lon) else np.nan}
bars=m5.reset_index(drop=False); n=len(bars); TICK=0.25; FWD=24
H=bars["high"].values; L=bars["low"].values; C=bars["close"].values
def in_kz(hm): return (2.0<=hm<5.0) or (8.5<=hm<11.5)

def sim(level_key, direction, trend, R=2.0, lb=6, bos_win=12, fill_win=12):
    out=[]; swept=set()
    for idx in range(lb+1, n-FWD-fill_win):
        r=bars.iloc[idx]
        if not in_kz(r["hm"]): continue
        if trend=="up" and not r["uptrend"]: continue
        if trend=="down" and not r["downtrend"]: continue
        if trend=="aup" and not r["aup"]: continue
        if trend=="adn" and not r["adn"]: continue
        lv=levels.get(r["et_date"],{}); level=lv.get(level_key,np.nan)
        if np.isnan(level): continue
        if level_key.startswith("asia") and r["hm"]<2.0: continue
        if level_key.startswith("london") and r["hm"]<5.0: continue
        if direction==+1: pen=L[idx-1]>=level and L[idx]<level
        else:             pen=H[idx-1]<=level and H[idx]>level
        if not pen: continue
        key=(r["et_date"],level_key)
        if key in swept: continue
        swept.add(key)
        if direction==+1:
            ext=L[idx]; micro=H[idx-lb:idx].max(); ej=None
            for j in range(idx+1,min(idx+1+bos_win,n)):
                ext=min(ext,L[j])
                if C[j]>micro: ej=j; break
            if ej is None: continue
            # find a bullish FVG in the displacement leg [idx, ej]: low[a+2] > high[a]
            fvg=None
            for a in range(max(idx,1), ej-1):
                if L[a+2] > H[a]:
                    fvg=(H[a], L[a+2])  # gap zone (low edge, high edge)
            if fvg is None: continue
            entry=(fvg[0]+fvg[1])/2.0   # FVG midpoint
            stop=ext-2*TICK; risk=entry-stop
            if risk<=0: continue
            tgt=entry+R*risk
            # wait for retrace into FVG, then resolve
            o=None
            for f in range(ej+1, min(ej+1+fill_win,n)):
                if L[f]<=entry:           # filled
                    for k in range(f, min(f+FWD,n)):
                        if L[k]<=stop: o=-1.0; break
                        if H[k]>=tgt: o=R; break
                    if o is None: o=(C[min(f+FWD,n-1)]-entry)/risk
                    break
            if o is not None: out.append(o)
        else:
            ext=H[idx]; micro=L[idx-lb:idx].min(); ej=None
            for j in range(idx+1,min(idx+1+bos_win,n)):
                ext=max(ext,H[j])
                if C[j]<micro: ej=j; break
            if ej is None: continue
            fvg=None
            for a in range(max(idx,1), ej-1):
                if H[a+2] < L[a]:
                    fvg=(L[a], H[a+2])
            if fvg is None: continue
            entry=(fvg[0]+fvg[1])/2.0
            stop=ext+2*TICK; risk=stop-entry
            if risk<=0: continue
            tgt=entry-R*risk
            o=None
            for f in range(ej+1, min(ej+1+fill_win,n)):
                if H[f]>=entry:
                    for k in range(f, min(f+FWD,n)):
                        if H[k]>=stop: o=-1.0; break
                        if L[k]<=tgt: o=R; break
                    if o is None: o=(entry-C[min(f+FWD,n-1)])/risk
                    break
            if o is not None: out.append(o)
    return out

def row(t):
    if not t: return "   n=0"
    a=np.array(t); return f"n={len(t):>4}  win {100*(a>0).mean():4.0f}%  avg {a.mean():+.2f}R  tot {a.sum():+6.1f}R"
print(f"\nData: {len(m5)} 5m bars, {m5.index.min().date()}->{m5.index.max().date()}")
print("\n=== ICT CONFLUENCE ENTRY: sweep -> BOS+FVG -> retrace into FVG -> 2R ===")
print(f"{'Mark / direction':28} {'ANY regime':>34} {'WITH trend':>34} {'COUNTER trend':>34}")
specs=[("Asia LOW  -> LONG","asia_l",+1,"up","down"),
       ("Asia HIGH -> SHORT","asia_h",-1,"down","up"),
       ("London LOW  -> LONG","london_l",+1,"up","down"),
       ("London HIGH -> SHORT","london_h",-1,"down","up")]
for name,lk,dr,wt,ct in specs:
    print(f"{name:28} {row(sim(lk,dr,'any')):>34} {row(sim(lk,dr,wt)):>34} {row(sim(lk,dr,ct)):>34}")
print("\nWITH-trend = long-off-low in uptrend / short-off-high in downtrend.")
print("COUNTER  = long-off-low in downtrend / short-off-high in uptrend.")

print("\n=== BEST SETUP — Asia-low LONG, 4H-only vs 4H+Daily aligned ===")
print(f"  4H uptrend only      : {row(sim('asia_l',+1,'up'))}")
print(f"  4H + Daily aligned   : {row(sim('asia_l',+1,'aup'))}")
