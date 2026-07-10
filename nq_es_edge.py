"""
NQ (Nasdaq) <-> ES (S&P) intermarket edge probe for the A+ long setup.
Three tests: (1) intraday correlation + lead-lag, (2) 4H-trend agreement
(is an NQ-up filter redundant with the ES 4H filter?), (3) 3yr daily —
do NQ agreements/divergences shift the ES long edge? Data: yfinance.
"""
import warnings; warnings.filterwarnings("ignore")
import yfinance as yf, pandas as pd, numpy as np


def get(sym, period, interval):
    d = yf.download(sym, period=period, interval=interval, progress=False, auto_adjust=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    if d.index.tz is None:
        d.index = d.index.tz_localize("UTC")
    d.index = d.index.tz_convert("UTC")
    return d


print("=" * 66)
print("TEST 1 — INTRADAY CORRELATION & LEAD-LAG (1-min, last ~7 sessions)")
es1 = get("ES=F", "7d", "1m")["Close"]
nq1 = get("NQ=F", "7d", "1m")["Close"]
df = pd.concat([es1.rename("ES"), nq1.rename("NQ")], axis=1).dropna()
res = df.pct_change().dropna()
print(f"aligned 1-min bars: {len(res)}")
print(f"contemporaneous return correlation ES~NQ: {res['ES'].corr(res['NQ']):.3f}")
print("\ncross-correlation  corr(ES_t , NQ_(t-k))   [k>0 => NQ LEADS ES]:")
best = (0, -1)
for k in range(-5, 6):
    c = res["ES"].corr(res["NQ"].shift(k))
    if c > best[1]:
        best = (k, c)
    tag = "<== contemporaneous" if k == 0 else ("NQ leads" if k > 0 else "ES leads")
    print(f"  k={k:+d} min   {c:+.3f}   {'#' * int(max(0,c) * 45):45} {tag}")
print(f"  -> peak correlation at lag k={best[0]:+d} min. If peak is k=0, there is NO usable lead.")

print("\n" + "=" * 66)
print("TEST 2 — 4H TREND AGREEMENT (is 'NQ 4H-up too' redundant?) last 60d")


def h4_up(sym):
    h = get(sym, "60d", "1h")
    h4 = h.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    ema = h4["Close"].ewm(span=50, adjust=False).mean()
    return (h4["Close"] > ema).rename(sym)


es4, nq4 = h4_up("ES=F"), h4_up("NQ=F")
ag = pd.concat([es4, nq4], axis=1).dropna()
agree = (ag["ES=F"] == ag["NQ=F"]).mean()
es_up = ag["ES=F"]
both = ag["ES=F"] & ag["NQ=F"]
print(f"4H candles compared: {len(ag)}")
print(f"ES & NQ 4H trend AGREE: {100*agree:.0f}% of all candles")
pct = 100 * both.sum() / max(1, es_up.sum())
print(f"When ES 4H is UP, NQ 4H is ALSO up: {pct:.0f}% of the time")
print("  -> ~95%+ means requiring NQ-up too removes almost nothing = REDUNDANT.")

print("\n" + "=" * 66)
print("TEST 3 — 3-YEAR DAILY: does NQ agreement/divergence shift the ES long edge?")
esd, nqd = get("ES=F", "3y", "1d"), get("NQ=F", "3y", "1d")
esd["up"] = esd["Close"] > esd["Close"].ewm(span=20, adjust=False).mean()
nqd["up"] = nqd["Close"] > nqd["Close"].ewm(span=20, adjust=False).mean()
d = pd.concat([esd["Close"].rename("esc"), esd["up"].rename("es"), nqd["up"].rename("nq")], axis=1).dropna()
d["fwd"] = d["esc"].pct_change().shift(-1)  # next-day ES return


def stat(x):
    return f"n={len(x):>4}  next-day avg {100*x.mean():+.3f}%  win {100*(x>0).mean():.0f}%"


print(f"ES daily-UP, all days        : {stat(d[d['es']]['fwd'].dropna())}")
print(f"ES UP + NQ UP   (agree)      : {stat(d[d['es'] & d['nq']]['fwd'].dropna())}")
print(f"ES UP + NQ DOWN (divergence) : {stat(d[d['es'] & ~d['nq']]['fwd'].dropna())}")
print("  -> if 'agree' beats 'divergence' clearly, NQ confirmation has signal.")

print("\nDone.")
