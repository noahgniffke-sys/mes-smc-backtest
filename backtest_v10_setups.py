"""
v10 — ALTERNATIVE SETUP test on the validated A+ entry model.
Holds the entry MODEL fixed (sweep + BOS + FVG retrace, 5m, LONGS only, 4H-up,
killzone-only, R=3) and varies the SWEPT LIQUIDITY / entry-confirmation. Reuses
v5's exact pipeline (levels/TFS/in_kz) by importing it muted (like v6/v8/v9). The
setup loop is copied verbatim from v5's sim() long bos_fvg branch; only the level
source, sweep-timing filter, discount filter, and (config 5) the entry model vary.

Configs (all 5m, asia_l base unless noted; LONG; 4H-up; KZ; R=3):
  1 baseline    Asia-low sweep + BOS + FVG               (must reproduce v5: n=22, 77%, +1.06R)
  2 pdl         Prior-DAY-low sweep (prior ET cal day low)
  3 london_l    London-low sweep (v5: ~breakeven; re-confirm)
  4 pwl         Prior-WEEK-low sweep (prior ISO week low)
  5 ob          Asia-low sweep + BOS + ORDER-BLOCK entry (last down-close candle
                before BOS; zone=[low,high]; entry=close of first bar that taps top)
  6 session     Asia-low sweep TIMED to London session (decision bar hm in [2,5))
                vs any-time (baseline is the any-time reference)
  7 discount    Asia-low sweep AND price in 4H discount (v5 dealing-range disc filter)

SANITY GATE: the copied loop for config 1 must reproduce bt5.sim(...) exactly and
config 7 must reproduce bt5.sim(...,disc=True); else stop.

Stop for ALL entries = post-sweep extreme (min low sweep->BOS) - 2 ticks (v5).
FVG limit fills manage from the fill bar inclusive (v5 bos_fvg). OB close-entries
manage from the NEXT bar (close-based; the fill bar's intrabar range already
elapsed before entry) — same treatment v8 used for its close-based entries.
"""
import sys, io, importlib.util, json, os
import numpy as np
import pandas as pd

# ---- import v5 (runs its pipeline) with prints muted, exactly like v6/v8/v9 ----
_o = sys.stdout
sys.stdout = io.StringIO()
spec = importlib.util.spec_from_file_location("bt5", "backtest_v5.py")
bt5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bt5)
sys.stdout = _o

sim = bt5.sim
TFS = bt5.TFS
levels = bt5.levels
in_kz = bt5.in_kz
TICK = bt5.TICK
LB_MIN = bt5.LB_MIN
m5 = bt5.m5

YEARS = 3.0
SCRATCH = "/private/tmp/claude-501/-Users-noahgniffke/e9d3a6ca-739c-465d-8389-e4e6d6d79238/scratchpad"

bars, BOS_WIN, FILL_WIN, FWD = TFS["5m"]
N = len(bars)
O = bars["open"].values
H = bars["high"].values
L = bars["low"].values
C = bars["close"].values
DISC = bars["disc"].values
LB = max(2, int(LB_MIN / 5))

# ---- prior-DAY low (completed ET calendar day) — mirrors v9's pdh ----
day_low = m5.groupby("et_date")["low"].min()
pdl = day_low.shift(1).to_dict()          # date -> prior day's low

# ---- prior-WEEK low (completed ISO week) ----
_tmp = m5[["low"]].copy()
_tmp["wk"] = _tmp.index.tz_localize(None).to_period("W")
weekly_low = _tmp.groupby("wk")["low"].min()
prior_week_low = weekly_low.shift(1)      # week period -> prior week's low


def lvl_asia(d):    return levels.get(d, {}).get("asia_l", np.nan)
def lvl_london(d):  return levels.get(d, {}).get("london_l", np.nan)
def lvl_pdl(d):     return pdl.get(d, np.nan)
def lvl_pwl(d):
    p = pd.Timestamp(d).tz_localize(None).to_period("W")
    v = prior_week_low.get(p, np.nan)
    return np.nan if v is None else v


def run(level_source, entry_model="fvg", guard=None, sweep_window=None,
        disc=False, R=3.0):
    """v5 long bos_fvg loop, copied; level/entry/timing/disc parametrized.
    guard        = min hm before the level is 'complete' (asia 2.0, london 5.0)
    sweep_window = (lo,hi) hm window the sweep bar must fall in (config 6)
    entry_model  = 'fvg' (v5) or 'ob' (order-block close entry)
    """
    out = []; swept = set()
    for idx in range(LB + 1, N - FWD - FILL_WIN):
        r = bars.iloc[idx]
        hm = r["hm"]
        if not in_kz(hm): continue
        if not r["up"]: continue
        d = r["et_date"]
        level = level_source(d)
        if level is None or np.isnan(level): continue
        if guard is not None and hm < guard: continue
        if sweep_window is not None and not (sweep_window[0] <= hm < sweep_window[1]):
            continue
        if not (L[idx - 1] >= level and L[idx] < level): continue   # sweep
        if d in swept: continue
        swept.add(d)
        if disc and not DISC[idx]: continue
        # --- BOS search (verbatim v5) ---
        ext = L[idx]
        micro = H[idx - LB:idx].max(); ej = None
        for j in range(idx + 1, min(idx + 1 + BOS_WIN, N)):
            ext = min(ext, L[j])
            if C[j] > micro: ej = j; break
        if ej is None: continue
        stop = ext - 2 * TICK

        if entry_model == "fvg":
            # --- continuation FVG (verbatim v5: last bullish FVG in [idx, ej)) ---
            fvg = None
            for a in range(max(idx, 1), ej - 1):
                if L[a + 2] > H[a]: fvg = (H[a], L[a + 2])
            if fvg is None: continue
            entry = (fvg[0] + fvg[1]) / 2.0; risk = entry - stop
            if risk <= 0: continue
            tgt = entry + R * risk; o = None
            for f in range(ej + 1, min(ej + 1 + FILL_WIN, N)):
                if L[f] <= entry:                       # limit fill, manage from f
                    for k in range(f, min(f + FWD, N)):
                        if L[k] <= stop: o = -1.0; break
                        if H[k] >= tgt: o = R; break
                    if o is None: o = (C[min(f + FWD, N - 1)] - entry) / risk
                    break
            if o is not None: out.append(o)

        else:  # entry_model == "ob"
            # last down-close candle before the BOS, in [idx, ej)
            ob_top = None
            for b in range(idx, ej):
                if C[b] < O[b]: ob_top = H[b]
            if ob_top is None: continue
            fbar = None
            for f in range(ej + 1, min(ej + 1 + FILL_WIN, N)):
                if L[f] <= ob_top: fbar = f; break      # taps the OB zone top
            if fbar is None: continue
            entry = C[fbar]; risk = entry - stop        # close-based entry
            if risk <= 0: continue
            tgt = entry + R * risk; o = None
            for k in range(fbar + 1, min(fbar + 1 + FWD, N)):   # manage from NEXT bar
                if L[k] <= stop: o = -1.0; break
                if H[k] >= tgt: o = R; break
            if o is None: o = (C[min(fbar + FWD, N - 1)] - entry) / risk
            out.append(o)
    return out


def max_dd_r(rmults):
    """Max peak-to-trough drawdown (in R) over the chronological equity curve."""
    if len(rmults) == 0: return 0.0
    eq = np.concatenate([[0.0], np.cumsum(rmults)])
    peak = np.maximum.accumulate(eq)
    return float((peak - eq).max())


def stats(t):
    a = np.array(t) if t else np.array([])
    n = len(a)
    if n == 0: return (0, 0.0, 0.0, 0.0, "n/a", 0.0)
    win = 100.0 * (a > 0).sum() / n
    gains = a[a > 0].sum(); losses = -a[a < 0].sum()
    pf = "inf" if losses == 0 else f"{gains / losses:.2f}"
    return (n, round(win, 1), round(float(a.mean()), 3),
            round(float(a.sum()), 1), pf, round(max_dd_r(a), 1))


# =================== SANITY GATE ===================
ref1 = sim("5m", "asia_l", +1, trend="up", mode="bos_fvg", kz=True, R=3.0)
mine1 = run(lvl_asia, guard=2.0, R=3.0)
m1 = (len(ref1) == len(mine1)) and np.allclose(sorted(ref1), sorted(mine1))
ref7 = sim("5m", "asia_l", +1, trend="up", mode="bos_fvg", kz=True, disc=True, R=3.0)
mine7 = run(lvl_asia, guard=2.0, disc=True, R=3.0)
m7 = (len(ref7) == len(mine7)) and np.allclose(sorted(ref7), sorted(mine7))
print(f"SANITY config1 vs v5.sim        : match={m1}  (n {len(ref1)} vs {len(mine1)})")
print(f"SANITY config7 vs v5.sim disc   : match={m7}  (n {len(ref7)} vs {len(mine7)})")
SANITY_OK = bool(m1 and m7)
if not SANITY_OK:
    print("SANITY FAILED — copied loop diverges from v5 engine. Stopping.")
    sys.exit(1)

# =================== RUN CONFIGS ===================
CONFIGS = [
    ("baseline_asia_l", dict(level_source=lvl_asia,   guard=2.0)),
    ("pdl",             dict(level_source=lvl_pdl,     guard=None)),
    ("london_l",        dict(level_source=lvl_london,  guard=5.0)),
    ("pwl",             dict(level_source=lvl_pwl,     guard=None)),
    ("ob_entry",        dict(level_source=lvl_asia,    guard=2.0, entry_model="ob")),
    ("session_timed",   dict(level_source=lvl_asia,    guard=2.0, sweep_window=(2.0, 5.0))),
    ("discount",        dict(level_source=lvl_asia,    guard=2.0, disc=True)),
]

print(f"\n{'config':18} {'n':>4} {'win%':>6} {'avgR':>7} {'totR':>7} {'PF':>6} {'maxDD_R':>8}")
rows = []
for name, kw in CONFIGS:
    t = run(R=3.0, **kw)
    n, win, avg, tot, pf, dd = stats(t)
    path = os.path.join(SCRATCH, f"rmults_{name}.json")
    with open(path, "w") as fh:
        json.dump([float(x) for x in t], fh)
    print(f"{name:18} {n:>4} {win:>6.1f} {avg:>+7.3f} {tot:>+7.1f} {pf:>6} {dd:>8.1f}")
    rows.append((name, n, win, avg, tot, pf, dd, path))

print("\nDone.")
