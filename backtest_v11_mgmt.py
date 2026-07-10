"""
v11 — TRADE-MANAGEMENT / EXIT backtest on the validated A+ base
(5m Asia-low sweep + BOS + FVG entry, LONGS only, 4H-up, killzone, v5 engine).

The SETUP is frozen = the validated baseline. We vary ONLY how the trade is
MANAGED after entry. Entry/stop/fill are collected by copying v5's long bos_fvg
loop verbatim (identical to v9, which is sanity-checked to reproduce bt5.sim).

Every management scheme walks the price path bar-by-bar from the fill bar `f`,
with NO lookahead, using v5's convention on each bar:
    1. check the CURRENT stop first  (L[k] <= stop)   -> exit
    2. then check targets / partials (H[k] >= level)  -> exit / partial
    3. then update the stop (arm BE / trail) for the NEXT bar
Any stop move made on bar k only takes effect from bar k+1 (pessimistic
"low-first" intrabar assumption, exactly matching v5's stop-before-target rule),
so no rule ever uses information beyond the current bar.

All 8 configs run over the SAME frozen setups and the SAME FWD=24-bar (2h)
management window, so the ONLY variable is the exit logic (a clean A/B).

Configs:
  1 fixed3r                BASELINE fixed 3R, hard stop (reproduces v5)
  2 fixed2r                fixed 2R, hard stop
  3 be_1r                  breakeven-at-1R, target 3R
  4 be_1p5r                breakeven-at-1.5R, target 3R
  5 partial_2r_r4r         50% at +2R + BE, runner 50% to +4R (blended R)
  6 partial_1p5r_liq       50% at +1.5R + BE, runner 50% to next liquidity pool
                           (v9 pool logic; floor 1.5R, cap 6R, fallback 3R)
  7 trail_struct           structure trail below each confirmed 5m higher-low,
                           no fixed target (pivot len 3)
  8 trail_struct_arm1r     same, but only ARM the trail after +1R is reached
"""
import sys, io, json, importlib.util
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
m5 = bt5.m5

YEARS = 3.0
PIVLEN_H = 8          # v9 pivot len for swing-high liquidity pools
MAXR = 6.0            # liquidity pool distance cap (risk multiples)
PL_TRAIL = 3          # pivot len for the structure trail (5m higher-lows)
SCRATCH = ("/private/tmp/claude-501/-Users-noahgniffke/"
           "e9d3a6ca-739c-465d-8389-e4e6d6d79238/scratchpad")

bars, BOS_WIN, FILL_WIN, FWD = TFS["5m"]
N = len(bars)
H = bars["high"].values
L = bars["low"].values
C = bars["close"].values
HM = bars["hm"].values
LB = max(2, int(LB_MIN / 5))

# ---- prior-day high (completed calendar day) ----
day_high = m5.groupby("et_date")["high"].max()
pdh = day_high.shift(1).to_dict()

# ---- confirmed swing highs for liquidity pools (v9 verbatim) ----
is_piv_h = np.zeros(N, dtype=bool)
for p in range(PIVLEN_H, N - PIVLEN_H):
    hp = H[p]
    if hp > H[p - PIVLEN_H:p].max() and hp > H[p + 1:p + 1 + PIVLEN_H].max():
        is_piv_h[p] = True
last_swing = np.full(N, np.nan)
cur = np.nan
for j in range(N):
    p = j - PIVLEN_H
    if p >= 0 and is_piv_h[p]:
        cur = H[p]
    last_swing[j] = cur


def liq_candidates(ej, d):
    lv = levels.get(d, {})
    cands = [pdh.get(d, np.nan), lv.get("asia_h", np.nan)]
    if HM[ej] >= 5.0:
        cands.append(lv.get("london_h", np.nan))
    cands.append(last_swing[ej])
    return [c for c in cands if not np.isnan(c)]


# ---- pass 1: collect frozen setups (v5's long bos_fvg loop, copied exactly) ----
# setup = (ej, f, entry, stop, risk, date); f = fill bar (first bar L<=entry)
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

# chronological by entry (fill bar)
setups.sort(key=lambda s: s[1])


# ================= MANAGEMENT WALKS (bar-by-bar, no lookahead) =================
def is_pivot_low(p, PL):
    if p - PL < 0 or p + PL >= N:
        return False
    lp = L[p]
    return lp < L[p - PL:p].min() and lp < L[p + 1:p + 1 + PL].min()


def mgmt_fixed(ej, f, entry, stop, risk, tgt_R):
    tgt = entry + tgt_R * risk
    for k in range(f, min(f + FWD, N)):
        if L[k] <= stop: return -1.0, "stop"
        if H[k] >= tgt:  return tgt_R, "target"
    return (C[min(f + FWD, N - 1)] - entry) / risk, "timeout"


def mgmt_breakeven(ej, f, entry, stop, risk, arm_R, tgt_R):
    arm_px = entry + arm_R * risk
    tgt = entry + tgt_R * risk
    cur = stop; armed = False
    for k in range(f, min(f + FWD, N)):
        if L[k] <= cur:                       # 1. stop first (current stop)
            if armed:
                return (cur - entry) / risk, "be_scratch"   # ~0R
            return -1.0, "stop"
        if H[k] >= tgt:                        # 2. target
            return tgt_R, "target"
        if not armed and H[k] >= arm_px:       # 3. arm BE (next bar)
            armed = True; cur = entry
    r = (C[min(f + FWD, N - 1)] - entry) / risk
    return r, ("timeout_armed" if armed else "timeout")


def mgmt_partial(ej, f, entry, stop, risk, p_R, runner_px):
    """50% at +p_R (then stop->BE), runner 50% to runner_px. Returns blended R."""
    p_px = entry + p_R * risk
    cur = stop; first = False
    for k in range(f, min(f + FWD, N)):
        if L[k] <= cur:                        # 1. stop first
            if not first:
                return (cur - entry) / risk, "stop_pre"     # whole -1R
            runner_R = (cur - entry) / risk                 # runner at BE (~0)
            return 0.5 * p_R + 0.5 * runner_R, "runner_be"
        if not first and H[k] >= p_px:         # 2a. partial fills -> BE next bar
            first = True; cur = entry
        if first and H[k] >= runner_px:        # 2b. runner target (same bar ok)
            runner_R = (runner_px - entry) / risk
            return 0.5 * p_R + 0.5 * runner_R, "both"
    cclose = C[min(f + FWD, N - 1)]; tR = (cclose - entry) / risk
    if not first:
        return tR, "timeout_pre"
    return 0.5 * p_R + 0.5 * tR, "timeout_runner"


def mgmt_trail(ej, f, entry, stop, risk, PL, arm_R=None):
    """Trail stop below each confirmed higher-low. No fixed target."""
    cur = stop
    armed = arm_R is None
    arm_px = entry + (arm_R or 0.0) * risk
    for k in range(f, min(f + FWD, N)):
        if L[k] <= cur:                        # 1. stop first
            return (cur - entry) / risk, "trail_stop"
        if not armed and H[k] >= arm_px:       # 2. arm the trail
            armed = True
        if armed:                              # 3. confirm pivot low, trail up
            p = k - PL
            if is_pivot_low(p, PL):
                newstop = L[p] - 2 * TICK
                if newstop > cur:
                    cur = newstop
    return (C[min(f + FWD, N - 1)] - entry) / risk, "trail_timeout"


def runner_liq_target(ej, entry, risk, d):
    cands = [c for c in liq_candidates(ej, d) if c > entry]
    qual = [c for c in cands if 1.5 * risk <= (c - entry) <= MAXR * risk]
    if qual:
        return min(qual), False
    return entry + 3.0 * risk, True


# ---- runners over the frozen setups ----
def run_fixed(tgt_R):
    rs, reasons = [], []
    for ej, f, e, s, rk, d in setups:
        o, why = mgmt_fixed(ej, f, e, s, rk, tgt_R); rs.append(o); reasons.append(why)
    return rs, reasons


def run_be(arm_R):
    rs, reasons = [], []
    for ej, f, e, s, rk, d in setups:
        o, why = mgmt_breakeven(ej, f, e, s, rk, arm_R, 3.0); rs.append(o); reasons.append(why)
    return rs, reasons


def run_partial_fixed(p_R, runner_R):
    rs, reasons = [], []
    for ej, f, e, s, rk, d in setups:
        o, why = mgmt_partial(ej, f, e, s, rk, p_R, e + runner_R * rk); rs.append(o); reasons.append(why)
    return rs, reasons


def run_partial_liq(p_R):
    rs, reasons, fb = [], [], 0
    for ej, f, e, s, rk, d in setups:
        px, is_fb = runner_liq_target(ej, e, rk, d); fb += int(is_fb)
        o, why = mgmt_partial(ej, f, e, s, rk, p_R, px); rs.append(o); reasons.append(why)
    return rs, reasons, fb


def run_trail(PL, arm_R=None):
    rs, reasons = [], []
    for ej, f, e, s, rk, d in setups:
        o, why = mgmt_trail(ej, f, e, s, rk, PL, arm_R); rs.append(o); reasons.append(why)
    return rs, reasons


# ================= STATS =================
def stats(t):
    a = np.array(t) if t else np.array([])
    n = len(a)
    if n == 0: return (0, 0.0, 0.0, 0.0, 0.0, 0.0)
    win = 100.0 * (a > 0).sum() / n
    gains = a[a > 0].sum(); losses = -a[a < 0].sum()
    pf = (gains / losses) if losses > 0 else float("inf")
    return (n, win, a.mean(), a.sum(), pf, max_dd(a))


def max_dd(a):
    eq = 0.0; peak = 0.0; mdd = 0.0
    for x in a:
        eq += x
        if eq > peak: peak = eq
        if peak - eq > mdd: mdd = peak - eq
    return mdd


def dump(key, rs):
    path = f"{SCRATCH}/rmults_{key}.json"
    with open(path, "w") as fh:
        json.dump([round(float(x), 6) for x in rs], fh)
    return path


# ================= SANITY GATE =================
ref = sim("5m", "asia_l", +1, trend="up", mode="bos_fvg", kz=True, R=3.0)
mine, _ = run_fixed(3.0)
rn, rw, ra, rt, rpf, _ = stats(ref)
mn, mw, ma, mt, mpf, _ = stats(mine)
print(f"SANITY  bt5.sim 3R    : n={rn} win={rw:.1f}% avg={ra:+.3f}R tot={rt:+.1f}R PF={rpf:.2f}")
print(f"SANITY  v11 fixed3r   : n={mn} win={mw:.1f}% avg={ma:+.3f}R tot={mt:+.1f}R PF={mpf:.2f}")
match = (rn == mn) and np.allclose(sorted(ref), sorted(mine))
print(f"SANITY  exact match   : {match}")
if not match:
    print("SANITY FAILED — copied loop diverges from v5 engine. Stopping.")
    sys.exit(1)

print(f"\nFrozen A+ setups over {YEARS:.0f}yr: {len(setups)}   management window FWD={FWD} bars (2h)")

# ================= RUN ALL 8 CONFIGS =================
r1, why1 = run_fixed(3.0)
r2, why2 = run_fixed(2.0)
r3, why3 = run_be(1.0)
r4, why4 = run_be(1.5)
r5, why5 = run_partial_fixed(2.0, 4.0)
r6, why6, fb6 = run_partial_liq(1.5)
r7, why7 = run_trail(PL_TRAIL, arm_R=None)
r8, why8 = run_trail(PL_TRAIL, arm_R=1.0)

CONFIGS = [
    ("fixed3r",            "1 BASELINE fixed 3R",          r1, why1),
    ("fixed2r",            "2 fixed 2R",                   r2, why2),
    ("be_1r",              "3 breakeven@1R, tgt 3R",       r3, why3),
    ("be_1p5r",            "4 breakeven@1.5R, tgt 3R",     r4, why4),
    ("partial_2r_r4r",     "5 50%@2R+BE, runner->4R",      r5, why5),
    ("partial_1p5r_liq",   "6 50%@1.5R+BE, runner->liq",   r6, why6),
    ("trail_struct",       "7 structure trail (PL3)",      r7, why7),
    ("trail_struct_arm1r", "8 struct trail, arm@1R (PL3)", r8, why8),
]

print(f"\n{'key / config':30} {'n':>3} {'win%':>6} {'avgR':>7} {'totR':>8} "
      f"{'R/yr':>6} {'PF':>6} {'maxDD':>6}  notes")
table = []
for key, name, rs, reasons in CONFIGS:
    n, win, avg, tot, pf, mdd = stats(rs)
    pfs = "inf" if pf == float("inf") else f"{pf:.2f}"
    path = dump(key, rs)
    # scheme-specific notes
    note = ""
    if key in ("be_1r", "be_1p5r"):
        sc = sum(1 for w in reasons if w == "be_scratch")
        st = sum(1 for w in reasons if w == "stop")
        tg = sum(1 for w in reasons if w == "target")
        note = f"scratch={sc} loss={st} tgt={tg}"
    elif key == "partial_2r_r4r":
        both = sum(1 for w in reasons if w == "both")
        rbe = sum(1 for w in reasons if w == "runner_be")
        sp = sum(1 for w in reasons if w == "stop_pre")
        note = f"both={both} runnerBE={rbe} fullStop={sp}"
    elif key == "partial_1p5r_liq":
        both = sum(1 for w in reasons if w == "both")
        rbe = sum(1 for w in reasons if w == "runner_be")
        sp = sum(1 for w in reasons if w == "stop_pre")
        note = f"both={both} runnerBE={rbe} fullStop={sp} liqFallback={fb6}"
    elif key.startswith("trail"):
        pos = sum(1 for x in rs if x > 0)
        note = f"trailStop/timeout pos={pos}"
    print(f"{key:30} {n:>3} {win:>6.1f} {avg:>+7.3f} {tot:>+8.1f} "
          f"{tot/YEARS:>6.1f} {pfs:>6} {mdd:>6.2f}  {note}")
    table.append((key, name, n, win, avg, tot, pfs, mdd, path))

# ---- trail pivot-length sensitivity (transparency; not in structured table) ----
print("\n---- structure-trail pivot-length sensitivity ----")
for PL in (2, 3, 4):
    a7, _ = run_trail(PL, arm_R=None); s7 = stats(a7)
    a8, _ = run_trail(PL, arm_R=1.0);  s8 = stats(a8)
    print(f"  PL={PL}  trail        n={s7[0]:>3} win {s7[1]:5.1f}% avg {s7[2]:+.3f}R "
          f"tot {s7[3]:+6.1f}R PF {('inf' if s7[4]==float('inf') else f'{s7[4]:.2f}')} maxDD {s7[5]:.2f}")
    print(f"  PL={PL}  trail arm@1R  n={s8[0]:>3} win {s8[1]:5.1f}% avg {s8[2]:+.3f}R "
          f"tot {s8[3]:+6.1f}R PF {('inf' if s8[4]==float('inf') else f'{s8[4]:.2f}')} maxDD {s8[5]:.2f}")

print("\nR-mult JSON files:")
for key, name, n, win, avg, tot, pfs, mdd, path in table:
    print(f"  {key:22} -> {path}")

print("\nDone.")
