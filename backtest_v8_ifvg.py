"""
v8 — IFVG (Inverse Fair Value Gap) entry-model test on the validated A+ base.
Base: 5m, Asia-low sweep, LONGS only, 4H-up trend, killzone-only. Reuses v5's
exact pipeline (levels/TFS) by importing it muted (like v6). The setup loop is
copied verbatim from v5's sim() long branch; only the ENTRY model varies:

  base       sweep + BOS + continuation-FVG retrace (v5 validated — sanity check)
  inv        sweep + BOS + IFVG-inversion entry (bearish FVG closed through upward)
  ret        sweep + BOS + IFVG-retest entry (after inversion, low re-enters zone,
             close >= zone midpoint -> enter at that close)
  comb       base OR ret, whichever fires first
  comb_loose base OR inv OR ret, whichever fires first

Bearish FVG at bar i: high[i] < low[i-2]; zone = [high[i], low[i-2]].
Tracked from the bar after the sweep, max 20 active (oldest dropped).
Inversion = later close > zone top. Retest = after inversion bar, low <= zone top
and close >= zone midpoint. IFVG entries only valid AFTER the BOS bar (ej), within
v5's fill window (12 bars); management window FWD (24 bars) — same as v5.
Stop for ALL entries = post-sweep extreme (min low, sweep bar -> BOS bar) - 2 ticks,
exactly as v5. Close-based entries manage from the NEXT bar (v5 'bos'-mode style);
continuation-FVG limit fills manage from the fill bar (v5 'bos_fvg' style).
"""
import sys, io, importlib.util
import numpy as np

# import v5 (runs its pipeline) with its prints muted
_o = sys.stdout
sys.stdout = io.StringIO()
spec = importlib.util.spec_from_file_location("bt5", "backtest_v5.py")
bt5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bt5)
sys.stdout = _o

levels = bt5.levels
in_kz = bt5.in_kz
TICK = bt5.TICK
LB_MIN = bt5.LB_MIN
YEARS = 3.0
MAX_FVGS = 20


def sim8(config, R=3.0):
    """5m asia_l LONG, trend=up, kz=True. Setup loop copied from v5 sim()."""
    tf = "5m"
    bars, bos_win, fill_win, FWD = bt5.TFS[tf]
    lb = max(2, int(LB_MIN / 5))
    n = len(bars)
    H = bars["high"].values; L = bars["low"].values; C = bars["close"].values
    out = []; swept = set()
    for idx in range(lb + 1, n - FWD - fill_win):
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
        # --- BOS search (verbatim v5) ---
        ext = L[idx]
        micro = H[idx - lb:idx].max(); ej = None
        for j in range(idx + 1, min(idx + 1 + bos_win, n)):
            ext = min(ext, L[j])
            if C[j] > micro: ej = j; break
        if ej is None: continue
        stop = ext - 2 * TICK

        # --- continuation FVG (verbatim v5: last bullish FVG in [idx, ej)) ---
        cont_bar = None; fvg_mid = None
        if config in ("base", "comb", "comb_loose"):
            fvg = None
            for a in range(max(idx, 1), ej - 1):
                if L[a + 2] > H[a]: fvg = (H[a], L[a + 2])
            if fvg is not None:
                fvg_mid = (fvg[0] + fvg[1]) / 2.0
                for f in range(ej + 1, min(ej + 1 + fill_win, n)):
                    if L[f] <= fvg_mid:
                        cont_bar = f; break

        # --- IFVG tracking: bearish FVGs formed after the sweep bar ---
        ifvg_bar = None; ifvg_price = None
        want_inv = config in ("inv", "comb_loose")
        want_ret = config in ("ret", "comb", "comb_loose")
        if want_inv or want_ret:
            fvgs = []
            end = min(ej + 1 + fill_win, n)
            for b in range(idx + 1, end):
                for g in fvgs:
                    if g["done"]: continue
                    if not g["inv"]:
                        if C[b] > g["top"]:
                            g["inv"] = True; g["inv_bar"] = b
                            if want_inv and b > ej:
                                ifvg_bar = b; ifvg_price = C[b]; g["done"] = True
                    else:
                        if (b > g["inv_bar"] and L[b] <= g["top"]
                                and C[b] >= (g["top"] + g["bot"]) / 2.0):
                            if want_ret and b > ej:
                                ifvg_bar = b; ifvg_price = C[b]; g["done"] = True
                if ifvg_bar is not None: break
                if b >= 2 and H[b] < L[b - 2]:
                    fvgs.append({"top": L[b - 2], "bot": H[b],
                                 "inv": False, "inv_bar": None, "done": False})
                    if len(fvgs) > MAX_FVGS: fvgs.pop(0)

        # --- pick first-firing entry (tie -> continuation limit fill, intrabar) ---
        cands = []
        if cont_bar is not None: cands.append((cont_bar, 0, "fvg"))
        if ifvg_bar is not None: cands.append((ifvg_bar, 1, "close"))
        if not cands: continue
        ebar, _, kind = min(cands)

        if kind == "fvg":
            # verbatim v5 bos_fvg management: from fill bar inclusive
            entry = fvg_mid; risk = entry - stop
            if risk <= 0: continue
            tgt = entry + R * risk; o = None
            f = ebar
            for k in range(f, min(f + FWD, n)):
                if L[k] <= stop: o = -1.0; break
                if H[k] >= tgt: o = R; break
            if o is None: o = (C[min(f + FWD, n - 1)] - entry) / risk
            out.append(o)
        else:
            # close-based entry, v5 'bos'-mode management: from next bar
            entry = ifvg_price; risk = entry - stop
            if risk <= 0: continue
            tgt = entry + R * risk; o = None
            e = ebar
            for k in range(e + 1, min(e + 1 + FWD, n)):
                if L[k] <= stop: o = -1.0; break
                if H[k] >= tgt: o = R; break
            if o is None: o = (C[min(e + FWD, n - 1)] - entry) / risk
            out.append(o)
    return out


def stats(t):
    a = np.array(t) if t else np.array([])
    n = len(a)
    if n == 0: return (0, 0.0, 0.0, 0.0, 0.0, "n/a")
    win = 100.0 * (a > 0).sum() / n
    avg = a.mean(); tot = a.sum()
    gains = a[a > 0].sum(); losses = -a[a < 0].sum()
    pf = "inf" if losses == 0 else f"{gains / losses:.2f}"
    return (n, win, avg, tot, tot / YEARS, pf)


def prow(name, t):
    n, win, avg, tot, ryr, pf = stats(t)
    print(f"{name:38} n={n:>3} win {win:5.1f}% avg {avg:+.3f}R tot {tot:+7.1f}R "
          f"R/yr {ryr:+5.1f} PF {pf}")
    return stats(t)


# ---- SANITY: v5 engine baseline vs copied loop must match ----
ref = bt5.sim("5m", "asia_l", +1, trend="up", mode="bos_fvg", kz=True, R=3.0)
mine = sim8("base", R=3.0)
rn, rw, ra = len(ref), 100 * (np.array(ref) > 0).mean(), np.array(ref).mean()
print(f"SANITY v5.sim baseline : n={rn} win {rw:.1f}% avg {ra:+.3f}R")
prow("SANITY copied-loop base R=3", mine)
match = (len(ref) == len(mine)) and np.allclose(sorted(ref), sorted(mine))
print(f"SANITY exact match: {match}")

print("\n================ IFVG CONFIGS (5m asia_l LONG, 4H-up, KZ, R=3) ================")
for cfg, name in [("base", "1 base: sweep+BOS+contFVG"),
                  ("inv", "2 IFVG-inversion entry"),
                  ("ret", "3 IFVG-retest entry"),
                  ("comb", "4 COMBINED: contFVG or IFVG-retest"),
                  ("comb_loose", "5 COMBINED-LOOSE: 1 or 2 or 3")]:
    prow(f"{name} R=3", sim8(cfg, R=3.0))

print("\n================ SECONDARY: configs 3/4/5 at R=1, R=2 ================")
for R in (1.0, 2.0):
    for cfg, name in [("ret", "3 IFVG-retest"),
                      ("comb", "4 COMBINED"),
                      ("comb_loose", "5 COMBINED-LOOSE")]:
        prow(f"{name} R={R:.0f}", sim8(cfg, R=R))

print("\nDone.")
