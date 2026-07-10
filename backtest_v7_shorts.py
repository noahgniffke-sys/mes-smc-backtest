"""
v7 — Trend-aligned SHORTS check (the exact mirror of the winning A+ long).
Question: does high-sweep + BOS + FVG, in a CONFIRMED 4H (and 4H+Daily) DOWNTREND,
killzone-only, have a real edge at 3R like the long does? Reuses v5's exact engine.
Data: 3yr S&P (2020-09 -> 2023-09), includes the 2022 bear.
"""
import sys, io, importlib.util
import numpy as np

# import v5 (runs its pipeline) with prints muted, reuse its sim()
_o = sys.stdout
sys.stdout = io.StringIO()
spec = importlib.util.spec_from_file_location("bt5", "backtest_v5.py")
bt5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bt5)
sys.stdout = _o
sim = bt5.sim

YEARS = 3.0
RS = [2.0, 2.5, 3.0, 4.0]


def stats(t):
    a = np.array(t) if t else np.array([])
    n = len(a)
    if n == 0:
        return (0, 0.0, 0.0, 0.0, 0.0)
    win = 100.0 * (a > 0).sum() / n
    gains = a[a > 0].sum(); losses = -a[a < 0].sum()
    pf = (gains / losses) if losses > 0 else float("inf")
    return (n, win, a.mean(), a.sum(), pf)


def sweep(title, tf, level, direction, trend, mode):
    print(f"\n== {title} ==")
    print(f"{'R:R':>5} {'n':>4} {'win%':>6} {'avgR':>8} {'totR':>8} {'R/yr':>7} {'PF':>6}")
    for R in RS:
        n, win, avg, tot, pf = stats(sim(tf, level, direction, trend=trend, mode=mode, kz=True, R=R))
        pfs = "inf" if pf == float("inf") else f"{pf:.2f}"
        print(f"{R:>5} {n:>4} {win:>6.0f} {avg:>+8.2f} {tot:>+8.1f} {tot/YEARS:>7.1f} {pfs:>6}")


print("=" * 70)
print("BASELINE — the winning A+ LONG (what we're comparing against)")
sweep("5m Asia-LOW LONG, sweep+BOS+FVG, 4H-UP",          "5m", "asia_l",  +1, "up",  "bos_fvg")
sweep("5m Asia-LOW LONG, sweep+BOS+FVG, 4H+Daily-UP",    "5m", "asia_l",  +1, "aup", "bos_fvg")

print("\n" + "=" * 70)
print("THE QUESTION — TREND-ALIGNED SHORTS (mirror setup, only when 4H/Daily DOWN)")
sweep("5m Asia-HIGH SHORT, sweep+BOS+FVG, 4H-DOWN",        "5m", "asia_h",   -1, "dn",  "bos_fvg")
sweep("5m Asia-HIGH SHORT, sweep+BOS+FVG, 4H+Daily-DOWN",  "5m", "asia_h",   -1, "adn", "bos_fvg")
sweep("5m London-HIGH SHORT, sweep+BOS+FVG, 4H-DOWN",      "5m", "london_h", -1, "dn",  "bos_fvg")

print("\n" + "=" * 70)
print("TREND-ALIGNED SHORTS — looser entry (sweep+BOS only = more samples)")
sweep("5m Asia-HIGH SHORT, sweep+BOS, 4H-DOWN",            "5m", "asia_h",   -1, "dn",  "bos")
sweep("5m Asia-HIGH SHORT, sweep+BOS, 4H+Daily-DOWN",      "5m", "asia_h",   -1, "adn", "bos")

print("\nDone.")
