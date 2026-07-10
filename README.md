# MES SMC Backtest Suite

Python research suite backtesting Smart Money Concept (SMC / ICT) intraday strategies on MES (Micro E-mini S&P 500) futures — liquidity sweeps, break of structure, inversion fair value gaps (IFVG), and session-flow models — iterated across 13+ strategy versions.

## What's here

- `backtest.py`, `backtest_hist.py` — base engine: session detection, sweep/BOS/FVG logic, R-multiple accounting
- `backtest_v3`–`v5` — Asia-low sweep → BOS → FVG long model, per-timeframe ablation
- `backtest_v6`–`v9` — shorts testing, IFVG entries, liquidity-target take-profits
- `backtest_v10`–`v13` — setup classification, trade management variants, aggression tuning, pyramiding
- `nq_es_edge.py` — NQ/ES relative-strength edge check

Key validated finding: Asia-low sweep → BOS → FVG entry on the 5-minute chart produced a 77–79% win rate at 2R over a 3-year sample; the FVG requirement is the edge, 15m works for structure only, and short setups underperform.

## Data

Market data is not redistributed (vendor licensing). Scripts pull from `yfinance` or expect local OHLCV CSVs in `data/` (5m/1H/1D S&P 500 index bars).

## Run

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python backtest_v5.py
```

## TradingView indicators

The companion Pine Script indicator suite built from this research (session-flow grader, nested sweep model) is available at [SessionFlow Trading on Whop](https://whop.com/sessionflow-trading).

*Research code for personal study — not financial advice.*
