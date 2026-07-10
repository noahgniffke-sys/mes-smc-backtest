"""
v13 — PYRAMIDING / ADD-TO-WINNERS on the validated A+ base
(5m Asia-low sweep + BOS + FVG entry, LONGS only, 4H-up, killzone, v5 engine).

Question: does adding equal units as a winner develops actually raise total R
enough to justify the extra heat (bigger losers when an add gets stopped) and the
trail whipsaw, or does it wash out?

Each SETUP = one CAMPAIGN. Every unit is 1 equal contract. All P&L is normalized
to the INITIAL 1R risk of the FIRST unit (1R = entry - base_stop, in points), so a
pyramided campaign can exceed the single-unit max (e.g. +5R). Setup collection is
copied VERBATIM from v9's pass-1 (which is v5's long bos_fvg loop), so the entry/
stop/fill mechanics are identical to the validated engine. Config 1 (single unit,
+3R) must reproduce bt5.sim exactly (sanity gate) before any variant is trusted.

NO LOOKAHEAD:
  * We walk bars chronologically from the fill bar f.
  * An add fills only on a LATER bar whose HIGH actually reaches the add level.
  * On each bar the STOP is checked BEFORE the target/add (stop-first, v5 convention).
  * A stop we RAISE ourselves (breakeven-lock or structure trail) goes live on the
    NEXT bar, never re-tested on the bar it was raised (no within-bar reversal peek).
  * The structure trail only uses pivot lows CONFIRMED as of the current bar
    (pivot at bar p is usable at bar p+PIVLEN_TRAIL) and formed at/after the fill.

CONFIGS (campaign-level):
  1 BASELINE      1 unit, fixed +3R target                (reference; == bt5.sim)
  2 ADD-1         base + 2nd unit @ +1R; lock combined stop to base ENTRY;
                  target the stack @ +3R
  3 ADD-1-RUNNER  same add @ +1R, lock to entry, then RUN on a structure trail
                  (no fixed target)
  4 ADD-2-LADDER  base + @+1R + @+2R; combined stop follows PRIOR STRUCTURE (trail),
                  run on trail (max aggression)
  5 ADD-1-NOLOCK  add @ +1R but the 2nd unit's stop STAYS at the ORIGINAL stop
                  (no breakeven lock); target the stack @ +3R  (riskier)

Horizon: fixed-target configs (1,2,5) use the baseline management window FWD=24
bars (2h). Pure-trail runners (3,4) get an extended TRAIL_BARS=72 bars (6h) so the
runner has room to work — this is flagged; it is an exit-design choice, not a
change to the setup.
"""
import sys, io, importlib.util, json
import numpy as np

# ---- import v5 (runs its pipeline) with prints muted, exactly like v6/v9 ----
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
SCRATCH = ("/private/tmp/claude-501/-Users-noahgniffke/"
           "e9d3a6ca-739c-465d-8389-e4e6d6d79238/scratchpad")

bars, BOS_WIN, FILL_WIN, FWD = TFS["5m"]
N = len(bars)
H = bars["high"].values
L = bars["low"].values
C = bars["close"].values
LB = max(2, int(LB_MIN / 5))
BUF = 2 * TICK

PIVLEN_TRAIL = 3          # 5m swing-low pivot for the structure trail (~3 bars/side)
TRAIL_BARS = 72           # extended horizon for pure-trail runners (configs 3,4)

# ---- confirmed swing-low pivots (used only after PIVLEN_TRAIL bars: no lookahead)
is_piv_low = np.zeros(N, dtype=bool)
for p in range(PIVLEN_TRAIL, N - PIVLEN_TRAIL):
    lp = L[p]
    if lp < L[p - PIVLEN_TRAIL:p].min() and lp < L[p + 1:p + 1 + PIVLEN_TRAIL].min():
        is_piv_low[p] = True

# ---- pass 1: collect A+ setups (v9's loop, copied exactly) ----
# setup = (f, entry, stop, risk); f = fill bar (first bar with L <= entry)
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
    setups.append((f, entry, stop, risk))


def run_campaign(f, entry, base_stop, risk, adds, lock, target_R, trail, maxbars):
    """Walk one campaign bar-by-bar. Returns (campaign_R, add_count).

    adds     : ascending list of R-multiples at which to add 1 equal unit (buy-stop).
    lock     : "entry" -> raise combined stop to base entry on each add (breakeven);
               "none"  -> adds do not move the stop (trail/original stop governs).
    target_R : fixed stack target in R, or None for a pure trail.
    trail    : if True, raise combined stop to confirmed post-entry swing lows.
    maxbars  : management horizon (bars from fill).
    """
    cur_stop = base_stop
    unit_entries = [entry]
    add_levels = [entry + m * risk for m in adds]   # ascending
    ai = 0
    add_count = 0
    tgt = (entry + target_R * risk) if target_R is not None else None
    end = min(f + maxbars, N)
    tclose_idx = min(f + maxbars, N - 1)
    exit_price = None
    for k in range(f, end):
        # 1) STOP first, using the stop live at the START of this bar (no lookahead)
        if L[k] <= cur_stop:
            exit_price = cur_stop
            break
        # 2) ADDs: fill any add level the bar's HIGH reached (buy-stop), in order
        while ai < len(add_levels) and H[k] >= add_levels[ai]:
            unit_entries.append(add_levels[ai])
            add_count += 1
            ai += 1
            if lock == "entry":
                cur_stop = max(cur_stop, entry)   # breakeven lock (next-bar effect)
        # 3) TARGET (stack) — above the adds, so a same-bar add+target is a clean win
        if tgt is not None and H[k] >= tgt:
            exit_price = tgt
            break
        # 4) structure TRAIL (raises stop for NEXT bar only)
        if trail:
            p = k - PIVLEN_TRAIL
            if p >= f and is_piv_low[p]:
                cand = L[p] - BUF
                if cand > cur_stop:
                    cur_stop = cand
    if exit_price is None:
        exit_price = C[tclose_idx]
    camp_r = sum((exit_price - ue) / risk for ue in unit_entries)
    return camp_r, add_count


CONFIGS = [
    # name, adds, lock, target_R, trail, maxbars
    ("1 BASELINE-1u-3R",  [],        "none",  3.0,  False, FWD),
    ("2 ADD-1-lock-3R",   [1.0],     "entry", 3.0,  False, FWD),
    ("3 ADD-1-RUNNER",    [1.0],     "entry", None, True,  TRAIL_BARS),
    ("4 ADD-2-LADDER",    [1.0, 2.0],"none",  None, True,  TRAIL_BARS),
    ("5 ADD-1-NOLOCK-3R", [1.0],     "none",  3.0,  False, FWD),
]
KEYS = {
    "1 BASELINE-1u-3R":  "config1_baseline",
    "2 ADD-1-lock-3R":   "config2_add1",
    "3 ADD-1-RUNNER":    "config3_add1_runner",
    "4 ADD-2-LADDER":    "config4_add2_ladder",
    "5 ADD-1-NOLOCK-3R": "config5_add1_nolock",
}


def stats(t):
    a = np.array(t) if t else np.array([])
    n = len(a)
    if n == 0: return (0, 0.0, 0.0, 0.0, float("inf"), 0.0)
    win = 100.0 * (a > 0).sum() / n
    gains = a[a > 0].sum(); losses = -a[a < 0].sum()
    pf = (gains / losses) if losses > 0 else float("inf")
    # max drawdown of the chronological equity curve (peak-to-trough, in R)
    eq = np.cumsum(a); peak = np.maximum.accumulate(eq)
    max_dd = float((peak - eq).max())
    return (n, win, float(a.mean()), float(a.sum()), pf, max_dd)


# ================= SANITY GATE: config 1 must reproduce bt5.sim =================
ref = sim("5m", "asia_l", +1, trend="up", mode="bos_fvg", kz=True, R=3.0)
c1 = [run_campaign(f, e, s, rk, [], "none", 3.0, False, FWD)[0]
      for (f, e, s, rk) in setups]
rn, rw, ra, rt, rpf, _ = stats(ref)
mn, mw, ma, mt, mpf, _ = stats(c1)
exact = (rn == mn) and np.allclose(sorted(ref), sorted(c1))
print(f"SANITY  bt5.sim baseline : n={rn} win={rw:.1f}% avg={ra:+.3f}R tot={rt:+.1f}R PF={rpf:.2f}")
print(f"SANITY  v13 config-1     : n={mn} win={mw:.1f}% avg={ma:+.3f}R tot={mt:+.1f}R PF={mpf:.2f}")
print(f"SANITY  exact match      : {exact}")
if not exact:
    print("SANITY FAILED — config-1 diverges from v5 engine. Stopping.")
    sys.exit(1)

print(f"\nFilled A+ campaigns over {YEARS:.0f}yr: {len(setups)}")
print(f"Trail: pivot-{PIVLEN_TRAIL} swing lows, buffer {BUF} pt; runner horizon "
      f"{TRAIL_BARS} bars ({TRAIL_BARS*5//60}h) vs fixed-target horizon {FWD} bars.\n")

hdr = (f"{'config':20} {'n':>3} {'win%':>6} {'avgR':>7} {'totR':>8} "
       f"{'R/yr':>7} {'PF':>6} {'maxDD':>7} {'add%':>6} {'rmults_path'}")
print(hdr)
print("-" * len(hdr))

TABLE = []
for name, adds, lock, tgtR, trail, mb in CONFIGS:
    rs, addc = [], 0
    for (f, e, s, rk) in setups:
        cr, ac = run_campaign(f, e, s, rk, adds, lock, tgtR, trail, mb)
        rs.append(cr); addc += (1 if ac > 0 else 0)
    n, win, avg, tot, pf, mdd = stats(rs)
    add_rate = 100.0 * addc / n if n else 0.0
    key = KEYS[name]
    path = f"{SCRATCH}/rmults_{key}.json"
    with open(path, "w") as fh:
        json.dump([round(float(x), 6) for x in rs], fh)
    pfs = "inf" if pf == float("inf") else f"{pf:.2f}"
    print(f"{name:20} {n:>3} {win:>6.1f} {avg:>+7.3f} {tot:>+8.1f} "
          f"{tot/YEARS:>7.2f} {pfs:>6} {mdd:>7.2f} {add_rate:>5.0f}% {path}")
    TABLE.append((name, key, n, win, avg, tot, pfs, mdd, add_rate, path))

print("\nDone.")
