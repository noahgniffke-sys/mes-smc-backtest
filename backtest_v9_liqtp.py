"""
v9 — Liquidity-targeted take-profit test on the validated A+ base
(5m Asia-low sweep + BOS + FVG entry, LONGS only, 4H-up, killzone, v5 engine).

Question: does aiming the TP at actual liquidity pools (PDH, completed Asia high,
completed London high, last confirmed swing high) beat a blind fixed R target?
Schemes:
  FIXED 1R/2R/3R           reference (3R must reproduce the validated baseline)
  CRUDE-LIQ                nearest pool strictly above entry, any distance
                           (pool closer than entry+1 tick => SKIP the trade)
  LIQ-FLOOR minR           nearest pool with distance in [minR*risk, 6*risk];
                           none => SKIP
  LIQ-FB minR              same, but none => fall back to fixed 3R
  LIQ-FRONT 1.5            LIQ-FB 1.5 with target 2 ticks (0.5 pt) in FRONT of pool

Entry/stop/fill/exit mechanics copied EXACTLY from v5's long bos_fvg branch
(stop checked before target on the same bar, exit walk starts on the fill bar,
FWD timeout exits at close). Sanity check asserts the copied loop reproduces
bt5.sim(...) for fixed 3R before any variant is reported.

Liquidity levels are walk-forward (no lookahead):
  pdh       = prior ET calendar day's high (fully completed day)
  asia_h    = v5's completed Asia-session high (valid once hm >= 2.0; all
              killzone bars satisfy this)
  london_h  = v5's London-session high, used only when the decision bar's
              hm >= 5.0 (session completed)
  swing_h   = most recent pivot-8 high, usable only 8 bars after the pivot
Target is chosen at the BOS bar (ej), when the FVG limit order is placed.
"""
import sys, io, importlib.util
import numpy as np
import pandas as pd

# ---- import v5 (runs its pipeline) with prints muted, exactly like v6 ----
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
PIVLEN = 8
MAXR = 6.0

bars, BOS_WIN, FILL_WIN, FWD = TFS["5m"]
N = len(bars)
H = bars["high"].values
L = bars["low"].values
C = bars["close"].values
HM = bars["hm"].values
DATES = bars["et_date"].values
LB = max(2, int(LB_MIN / 5))

# ---- prior-day high (completed calendar day, from m5) ----
day_high = m5.groupby("et_date")["high"].max()
pdh = day_high.shift(1).to_dict()          # date -> prior day's high

# ---- confirmed swing highs, walk-forward (pivot len 8, confirmed after 8 bars) ----
# is_pivot[p]: H[p] strictly greater than the 8 highs on each side.
is_pivot = np.zeros(N, dtype=bool)
for p in range(PIVLEN, N - PIVLEN):
    hp = H[p]
    if hp > H[p - PIVLEN:p].max() and hp > H[p + 1:p + 1 + PIVLEN].max():
        is_pivot[p] = True
# last_swing[j] = most recent pivot high value confirmed as of bar j (p + 8 <= j)
last_swing = np.full(N, np.nan)
cur = np.nan
for j in range(N):
    p = j - PIVLEN
    if p >= 0 and is_pivot[p]:
        cur = H[p]
    last_swing[j] = cur


def liq_candidates(ej, d):
    """Liquidity pool prices known at decision bar ej for sweep-day d."""
    lv = levels.get(d, {})
    cands = [pdh.get(d, np.nan), lv.get("asia_h", np.nan)]
    if HM[ej] >= 5.0:                      # London session completed
        cands.append(lv.get("london_h", np.nan))
    cands.append(last_swing[ej])
    return [c for c in cands if not np.isnan(c)]


# ---- pass 1: collect setups (v5's long bos_fvg loop, copied exactly, target-free) ----
# setup = (ej, f, entry, stop, risk, date); f = fill bar (first bar with L <= entry)
setups = []
swept = set()
for idx in range(LB + 1, N - FWD - FILL_WIN):
    r = bars.iloc[idx]
    if not in_kz(r["hm"]): continue
    if not r["up"]: continue
    lv = levels.get(r["et_date"], {}); level = lv.get("asia_l", np.nan)
    if np.isnan(level): continue
    if r["hm"] < 2.0: continue
    pen = L[idx - 1] >= level and L[idx] < level
    if not pen: continue
    key = (r["et_date"], "asia_l")
    if key in swept: continue
    swept.add(key)
    ext = L[idx]
    micro = H[idx - LB:idx].max(); ej = None
    for j in range(idx + 1, min(idx + 1 + BOS_WIN, N)):
        ext = min(ext, L[j])
        if C[j] > micro: ej = j; break
    if ej is None: continue
    fvg = None
    for a in range(max(idx, 1), ej - 1):
        if L[a + 2] > H[a]: fvg = (H[a], L[a + 2])
    if fvg is None: continue
    entry = (fvg[0] + fvg[1]) / 2.0; stop = ext - 2 * TICK; risk = entry - stop
    if risk <= 0: continue
    f = None
    for k in range(ej + 1, min(ej + 1 + FILL_WIN, N)):
        if L[k] <= entry: f = k; break
    if f is None: continue
    setups.append((ej, f, entry, stop, risk, r["et_date"]))


def exit_r(f, entry, stop, risk, tgt):
    """v5's exact exit walk: stop-first on same bar, FWD timeout at close."""
    for k in range(f, min(f + FWD, N)):
        if L[k] <= stop: return -1.0
        if H[k] >= tgt: return (tgt - entry) / risk
    return (C[min(f + FWD, N - 1)] - entry) / risk


def run(scheme, R_fixed=3.0, minR=None, fallback=False, front=0.0):
    """Returns (outcomes list, n_skipped, n_fallback)."""
    out, skipped, fell = [], 0, 0
    for ej, f, entry, stop, risk, d in setups:
        if scheme == "fixed":
            tgt = entry + R_fixed * risk
        else:
            cands = [c for c in liq_candidates(ej, d) if c > entry]
            if scheme == "crude":
                cands = [c for c in cands if c >= entry + TICK]  # <1 tick => skip
                if not cands: skipped += 1; continue
                tgt = min(cands)
            else:  # floor / fallback / front
                qual = [c for c in cands
                        if minR * risk <= (c - entry) <= MAXR * risk]
                if qual:
                    tgt = min(qual) - front
                elif fallback:
                    tgt = entry + 3.0 * risk; fell += 1
                else:
                    skipped += 1; continue
        out.append(exit_r(f, entry, stop, risk, tgt))
    return out, skipped, fell


def stats(t):
    a = np.array(t) if t else np.array([])
    n = len(a)
    if n == 0: return (0, 0.0, 0.0, 0.0, 0.0)
    win = 100.0 * (a > 0).sum() / n
    gains = a[a > 0].sum(); losses = -a[a < 0].sum()
    pf = (gains / losses) if losses > 0 else float("inf")
    return (n, win, a.mean(), a.sum(), pf)


# ---- SANITY CHECK: copied loop must reproduce bt5.sim at fixed 3R ----
ref = sim("5m", "asia_l", +1, trend="up", mode="bos_fvg", kz=True, R=3.0)
mine, _, _ = run("fixed", R_fixed=3.0)
rn, rw, ra, rt, rpf = stats(ref)
mn, mw, ma, mt, mpf = stats(mine)
print(f"SANITY  bt5.sim 3R : n={rn} win={rw:.1f}% avg={ra:+.3f}R tot={rt:+.1f}R")
print(f"SANITY  copied  3R : n={mn} win={mw:.1f}% avg={ma:+.3f}R tot={mt:+.1f}R")
match = (rn == mn) and np.allclose(sorted(ref), sorted(mine))
print(f"SANITY  exact match: {match}")
if not match:
    print("SANITY FAILED — copied loop diverges from v5 engine. Stopping.")
    sys.exit(1)

CONFIGS = [
    ("FIXED-1R",        dict(scheme="fixed", R_fixed=1.0)),
    ("FIXED-2R",        dict(scheme="fixed", R_fixed=2.0)),
    ("FIXED-3R",        dict(scheme="fixed", R_fixed=3.0)),
    ("CRUDE-LIQ",       dict(scheme="crude")),
    ("LIQ-FLOOR-1.0",   dict(scheme="floor", minR=1.0)),
    ("LIQ-FLOOR-1.5",   dict(scheme="floor", minR=1.5)),
    ("LIQ-FLOOR-2.0",   dict(scheme="floor", minR=2.0)),
    ("LIQ-FB-1.0",      dict(scheme="floor", minR=1.0, fallback=True)),
    ("LIQ-FB-1.5",      dict(scheme="floor", minR=1.5, fallback=True)),
    ("LIQ-FRONT-1.5",   dict(scheme="floor", minR=1.5, fallback=True, front=0.5)),
]

print(f"\nFilled A+ setups over {YEARS:.0f}yr: {len(setups)}")
print(f"\n{'config':16} {'n':>4} {'win%':>6} {'avgR':>7} {'totR':>8} {'R/yr':>7} {'PF':>6} {'skip':>5} {'fb':>4}")
results = []
for name, kw in CONFIGS:
    t, sk, fb = run(**kw)
    n, win, avg, tot, pf = stats(t)
    pfs = "inf" if pf == float("inf") else f"{pf:.2f}"
    print(f"{name:16} {n:>4} {win:>6.1f} {avg:>+7.2f} {tot:>+8.1f} {tot/YEARS:>7.2f} {pfs:>6} {sk:>5} {fb:>4}")
    results.append((name, n, win, avg, tot, tot / YEARS, pfs, sk, fb))

print("\nDone.")
