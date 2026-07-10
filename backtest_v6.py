"""
v6 — R:R sweep + 5m vs 15m, on the validated A+ setup (sweep + BOS + FVG, killzone-only,
4H-trend aligned). Reuses v5's EXACT engine (sim/levels/TFS) by importing it with output
suppressed, so the trade logic is identical and only the analysis differs.
Data: 3yr S&P (2020-09 -> 2023-09).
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
sim = bt5.sim

YEARS = 3.0  # data span


def stats(t):
    a = np.array(t) if t else np.array([])
    n = len(a)
    if n == 0:
        return (0, 0.0, 0.0, 0.0, 0.0)
    win = 100.0 * (a > 0).sum() / n
    avg = a.mean()
    tot = a.sum()
    gains = a[a > 0].sum()
    losses = -a[a < 0].sum()
    pf = (gains / losses) if losses > 0 else float("inf")
    return (n, win, avg, tot, pf)


RS = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]


def sweep(title, tf, level, direction, trend, mode):
    print(f"\n================ {title} ================")
    print(f"{'R:R':>5} {'n':>4} {'win%':>6} {'avgR(exp)':>10} {'totR':>8} {'R/yr':>7} {'PF':>6}")
    best = None
    for R in RS:
        t = sim(tf, level, direction, trend=trend, mode=mode, kz=True, R=R)
        n, win, avg, tot, pf = stats(t)
        pfs = "inf" if pf == float("inf") else f"{pf:.2f}"
        print(f"{R:>5} {n:>4} {win:>6.0f} {avg:>+10.2f} {tot:>+8.1f} {tot/YEARS:>7.1f} {pfs:>6}")
        if n >= 8 and (best is None or avg > best[1]):
            best = (R, avg, win, n)
    if best:
        print(f"  -> best expectancy: {best[0]}R  ({best[1]:+.2f}R/trade, {best[2]:.0f}% win, n={best[3]})")


# ---- 5m: the validated A+ long, 4H-up and 4H+Daily ----
sweep("5m  Asia-low LONG, sweep+BOS+FVG, 4H-up",  "5m", "asia_l", +1, "up",  "bos_fvg")
sweep("5m  Asia-low LONG, sweep+BOS+FVG, 4H+D",   "5m", "asia_l", +1, "aup", "bos_fvg")

# ---- 15m: same setup (FVG) + the more frequent BOS-only (for chart-reading accuracy) ----
sweep("15m Asia-low LONG, sweep+BOS+FVG, 4H-up",  "15m", "asia_l", +1, "up",  "bos_fvg")
sweep("15m Asia-low LONG, sweep+BOS,     4H-up",  "15m", "asia_l", +1, "up",  "bos")
sweep("15m Asia-low LONG, sweep+BOS,     4H+D",   "15m", "asia_l", +1, "aup", "bos")

print("\nDone.")
