"""
v12 — AGGRESSIVE EXIT / PROFIT-EXTRACTION study on the validated A+ base
(5m Asia-low sweep + BOS + continuation-FVG entry, LONGS only, 4H-up, killzone).

Fixed setup = v5 baseline. We vary ONLY how much we squeeze from each winner:
  1 BASELINE-3R   fixed +3R target (reference; must reproduce v5.sim exactly)
  2 FIXED-4R      fixed +4R
  3 FIXED-5R      fixed +5R
  4 FIXED-6R      fixed +6R
  5 RUNNER        no target; after +2R arm a structure trail: ratchet stop under
                  each confirmed 5m higher-low (2-bar pivot low - 2 ticks); flat by EOD
  6 RUNNER-HARD   same trail, armed only after +3R (more room first)
  7 HALF-RUNNER   50% off at +3R, 50% rides the structure trail; blended campaign R
  8 COMBINED-LOOSE  frequency play: contFVG OR IFVG-inversion OR IFVG-retest (first to
                  fire), fixed +3R -- reproduced from v8 (more trades, lower per-trade R)

WINDOWS (documented, intentional):
  Fixed-target configs (1-4, 8) use the validated 24-bar (2h) management window,
  exactly as v5/v6/v8 -- a target either fills or you are wrong quickly, so 2h is
  the right horizon and it is what the sanity gate reproduces.
  Runner configs (5,6,7) are managed bar-by-bar to the END of the fill bar's ET
  calendar day. The structure trail is the real exit; EOD is only a flat-by-close
  backstop. No overnight hold => no gap lookahead.

NO LOOKAHEAD: walk bars chronologically after entry; on each bar the STOP is checked
before the target/arm; a pivot low at p is only usable at bar p+PIV (its confirmation
bar), and the ratcheted stop only applies to subsequent bars.

Entry/stop/fill mechanics for setups are copied EXACTLY from v5's long bos_fvg branch;
a sanity check asserts the copied setups pass reproduces bt5.sim(...) at fixed 3R
before any variant is reported.
"""
import sys, io, importlib.util, json, os
import numpy as np

# ---- import v5 muted (like v6/v8/v9). Gives the exact engine + pipeline. ----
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

YEARS = 3.0
MAX_FVGS = 20  # for COMBINED-LOOSE IFVG tracking (v8)
PIV = 2  # 2-bar pivot low = "confirmed 5m higher-low" for the structure trail
BUF = 2 * TICK  # stop buffer, same as v5

bars, BOS_WIN, FILL_WIN, FWD = TFS["5m"]
N = len(bars)
H = bars["high"].values
L = bars["low"].values
C = bars["close"].values
HM = bars["hm"].values
DATES = bars["et_date"].values
LB = max(2, int(LB_MIN / 5))

OUTDIR = ("/private/tmp/claude-501/-Users-noahgniffke/"
          "e9d3a6ca-739c-465d-8389-e4e6d6d79238/scratchpad")
os.makedirs(OUTDIR, exist_ok=True)

# ---- confirmed 2-bar pivot lows (for the structure trail), strict ----
is_piv_low = np.zeros(N, dtype=bool)
for p in range(PIV, N - PIV):
    lp = L[p]
    if lp < L[p - PIV:p].min() and lp < L[p + 1:p + 1 + PIV].min():
        is_piv_low[p] = True

# ---- pass 1: collect setups (v5 long bos_fvg loop, copied EXACTLY, target-free) ----
# setup = (ej, f, entry, stop, risk, date); f = first bar with L <= entry (fill bar)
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


# ---------- COMBINED-LOOSE frequency entry model (copied verbatim from v8) ----------
def sim8_comb_loose(R=3.0):
    """5m asia_l LONG, trend=up, kz=True. contFVG OR IFVG-inversion OR IFVG-retest,
    first to fire. Setup loop copied from v5 sim() long branch (see v8)."""
    tf = "5m"
    _bars, bos_win, fill_win, _FWD = TFS[tf]
    lb = max(2, int(LB_MIN / 5))
    n = len(_bars)
    _H = _bars["high"].values; _L = _bars["low"].values; _C = _bars["close"].values
    out = []; swept_l = set()
    for idx in range(lb + 1, n - _FWD - fill_win):
        r = _bars.iloc[idx]
        if not in_kz(r["hm"]): continue
        if not r["up"]: continue
        lv = levels.get(r["et_date"], {}); level = lv.get("asia_l", np.nan)
        if np.isnan(level): continue
        if r["hm"] < 2.0: continue
        pen = _L[idx - 1] >= level and _L[idx] < level
        if not pen: continue
        key = (r["et_date"], "asia_l")
        if key in swept_l: continue
        swept_l.add(key)
        ext = _L[idx]
        micro = _H[idx - lb:idx].max(); ej = None
        for j in range(idx + 1, min(idx + 1 + bos_win, n)):
            ext = min(ext, _L[j])
            if _C[j] > micro: ej = j; break
        if ej is None: continue
        stop = ext - 2 * TICK
        # continuation FVG (last bullish FVG in [idx, ej))
        cont_bar = None; fvg_mid = None
        fvg = None
        for a in range(max(idx, 1), ej - 1):
            if _L[a + 2] > _H[a]: fvg = (_H[a], _L[a + 2])
        if fvg is not None:
            fvg_mid = (fvg[0] + fvg[1]) / 2.0
            for ff in range(ej + 1, min(ej + 1 + fill_win, n)):
                if _L[ff] <= fvg_mid: cont_bar = ff; break
        # IFVG inversion / retest (bearish FVGs after sweep bar)
        ifvg_bar = None; ifvg_price = None
        fvgs = []; end = min(ej + 1 + fill_win, n)
        for b in range(idx + 1, end):
            for g in fvgs:
                if g["done"]: continue
                if not g["inv"]:
                    if _C[b] > g["top"]:
                        g["inv"] = True; g["inv_bar"] = b
                        if b > ej:                       # inversion entry
                            ifvg_bar = b; ifvg_price = _C[b]; g["done"] = True
                else:
                    if (b > g["inv_bar"] and _L[b] <= g["top"]
                            and _C[b] >= (g["top"] + g["bot"]) / 2.0):
                        if b > ej:                       # retest entry
                            ifvg_bar = b; ifvg_price = _C[b]; g["done"] = True
            if ifvg_bar is not None: break
            if b >= 2 and _H[b] < _L[b - 2]:
                fvgs.append({"top": _L[b - 2], "bot": _H[b],
                             "inv": False, "inv_bar": None, "done": False})
                if len(fvgs) > MAX_FVGS: fvgs.pop(0)
        cands = []
        if cont_bar is not None: cands.append((cont_bar, 0, "fvg"))
        if ifvg_bar is not None: cands.append((ifvg_bar, 1, "close"))
        if not cands: continue
        ebar, _, kind = min(cands)
        if kind == "fvg":
            entry = fvg_mid; risk = entry - stop
            if risk <= 0: continue
            tgt = entry + R * risk; o = None
            for k in range(ebar, min(ebar + _FWD, n)):
                if _L[k] <= stop: o = -1.0; break
                if _H[k] >= tgt: o = R; break
            if o is None: o = (_C[min(ebar + _FWD, n - 1)] - entry) / risk
            out.append(o)
        else:
            entry = ifvg_price; risk = entry - stop
            if risk <= 0: continue
            tgt = entry + R * risk; o = None
            for k in range(ebar + 1, min(ebar + 1 + _FWD, n)):
                if _L[k] <= stop: o = -1.0; break
                if _H[k] >= tgt: o = R; break
            if o is None: o = (_C[min(ebar + _FWD, n - 1)] - entry) / risk
            out.append(o)
    return out


# ---------- exit engines ----------
def fixed_exit(f, entry, stop, risk, Rmult):
    """v5's exact fixed-target walk: stop-first same bar, 24-bar timeout at close."""
    tgt = entry + Rmult * risk
    for k in range(f, min(f + FWD, N)):
        if L[k] <= stop: return -1.0
        if H[k] >= tgt: return Rmult
    return (C[min(f + FWD, N - 1)] - entry) / risk


def runner_exit(f, entry, stop0, risk, arm_mult):
    """No target. After +arm_mult R, ratchet stop under each confirmed higher-low.
    Flat by end of the fill bar's ET day."""
    stop = stop0
    armed = False
    last_sl = None            # value of most recent post-entry confirmed pivot low
    d = DATES[f]
    close_px = C[f]
    k = f
    while k < N and DATES[k] == d:
        close_px = C[k]
        if L[k] <= stop:                       # stop-first (no lookahead)
            return (stop - entry) / risk
        if not armed and H[k] >= entry + arm_mult * risk:
            armed = True
        p = k - PIV                            # pivot confirmed exactly at bar k
        if p >= f and is_piv_low[p]:
            last_sl = L[p]
        if armed and last_sl is not None:      # ratchet up only
            cand = last_sl - BUF
            if cand > stop: stop = cand
        k += 1
    return (close_px - entry) / risk           # EOD timeout at close


def half_runner_exit(f, entry, stop0, risk):
    """50% fixed +3R, 50% structure runner (armed +2R). Blended campaign R,
    normalized to the initial 1R risk. Managed to end of ET day."""
    tgtA = entry + 3.0 * risk
    A_open = B_open = True
    A_r = B_r = None
    stopB = stop0; armedB = False; last_sl = None
    d = DATES[f]
    close_px = C[f]
    k = f
    while k < N and DATES[k] == d and (A_open or B_open):
        close_px = C[k]
        if A_open:                             # A: stop-first then +3R target
            if L[k] <= stop0:
                A_r = (stop0 - entry) / risk; A_open = False
            elif H[k] >= tgtA:
                A_r = 3.0; A_open = False
        if B_open and L[k] <= stopB:           # B: trailing stop (stop-first)
            B_r = (stopB - entry) / risk; B_open = False
        if B_open and not armedB and H[k] >= entry + 2.0 * risk:
            armedB = True
        p = k - PIV
        if p >= f and is_piv_low[p]:
            last_sl = L[p]
        if B_open and armedB and last_sl is not None:
            cand = last_sl - BUF
            if cand > stopB: stopB = cand
        k += 1
    if A_open: A_r = (close_px - entry) / risk  # EOD timeout
    if B_open: B_r = (close_px - entry) / risk
    return 0.5 * A_r + 0.5 * B_r


# ---------- runners over the setups ----------
def run_fixed(Rmult):
    return [fixed_exit(f, e, s, rk, Rmult) for (ej, f, e, s, rk, d) in setups]

def run_runner(arm_mult):
    return [runner_exit(f, e, s, rk, arm_mult) for (ej, f, e, s, rk, d) in setups]

def run_half():
    return [half_runner_exit(f, e, s, rk) for (ej, f, e, s, rk, d) in setups]


# ---------- stats ----------
def max_dd(rmults):
    """Largest peak-to-trough decline of the chronological cumulative-R curve.
    Returned as a negative number (0.0 if never underwater)."""
    cum = 0.0; peak = 0.0; dd = 0.0
    for x in rmults:
        cum += x
        if cum > peak: peak = cum
        dd = min(dd, cum - peak)
    return dd

def stats(t):
    a = np.array(t, dtype=float) if t else np.array([])
    n = len(a)
    if n == 0:
        return dict(n=0, win=0.0, avg=0.0, tot=0.0, pf="n/a", dd=0.0,
                    mx=0.0, p90=0.0)
    win = 100.0 * (a > 0).sum() / n
    gains = a[a > 0].sum(); losses = -a[a < 0].sum()
    pf = "inf" if losses <= 0 else f"{gains / losses:.2f}"
    return dict(n=n, win=win, avg=a.mean(), tot=a.sum(), pf=pf,
                dd=max_dd(t), mx=a.max(), p90=float(np.percentile(a, 90)))

def write_r(key, t):
    path = os.path.join(OUTDIR, f"rmults_{key}.json")
    with open(path, "w") as fh:
        json.dump([round(float(x), 6) for x in t], fh)
    return path


# ---- SANITY: copied setups pass @ fixed 3R must reproduce bt5.sim(...) ----
ref = sim("5m", "asia_l", +1, trend="up", mode="bos_fvg", kz=True, R=3.0)
mine = run_fixed(3.0)
rs = stats(ref); ms = stats(mine)
print(f"SANITY bt5.sim 3R : n={rs['n']} win={rs['win']:.1f}% avg={rs['avg']:+.3f}R "
      f"tot={rs['tot']:+.1f}R PF={rs['pf']}")
print(f"SANITY copied  3R : n={ms['n']} win={ms['win']:.1f}% avg={ms['avg']:+.3f}R "
      f"tot={ms['tot']:+.1f}R PF={ms['pf']}")
SANE = (rs['n'] == ms['n']) and np.allclose(sorted(ref), sorted(mine))
tgt_ok = (ms['n'] in (21, 22, 23)) and (76.0 <= ms['win'] <= 79.0)
print(f"SANITY exact match vs engine: {SANE}   target-band(n~22,77.3%): {tgt_ok}")
if not SANE:
    print("SANITY FAILED — copied setups diverge from v5 engine. Stopping.")
    sys.exit(1)

print(f"\nFilled A+ setups over {YEARS:.0f}yr: {len(setups)}")

# ---- run all configs ----
RESULTS = []  # (name, key, rmults, statsdict)

def add(name, key, t):
    st = stats(t); p = write_r(key, t)
    RESULTS.append((name, key, t, st, p))
    return st

add("1 BASELINE-3R", "baseline_3r", mine)
add("2 FIXED-4R",    "fixed_4r",    run_fixed(4.0))
add("3 FIXED-5R",    "fixed_5r",    run_fixed(5.0))
add("4 FIXED-6R",    "fixed_6r",    run_fixed(6.0))
add("5 RUNNER(+2R)", "runner_2r",   run_runner(2.0))
add("6 RUNNER-HARD(+3R)", "runner_hard_3r", run_runner(3.0))
add("7 HALF-RUNNER", "half_runner", run_half())
add("8 COMBINED-LOOSE-3R", "combined_loose_3r", sim8_comb_loose(R=3.0))

# ---- report ----
print(f"\n{'config':22} {'n':>3} {'win%':>6} {'avgR':>7} {'totR':>8} {'R/yr':>6} "
      f"{'PF':>6} {'maxDD':>7} {'maxR':>6} {'p90R':>6}")
for name, key, t, st, p in RESULTS:
    print(f"{name:22} {st['n']:>3} {st['win']:>6.1f} {st['avg']:>+7.3f} "
          f"{st['tot']:>+8.1f} {st['tot']/YEARS:>6.1f} {str(st['pf']):>6} "
          f"{st['dd']:>+7.1f} {st['mx']:>+6.1f} {st['p90']:>+6.1f}")

print("\nPer-trade R arrays written:")
for name, key, t, st, p in RESULTS:
    print(f"  {name:22} -> {p}")
print("\nDone.")
