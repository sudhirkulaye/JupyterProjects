# quant_calls

Quantitative trade and investment calls from the weekly Yahoo consensus, MOSL / AMBIT broker reports (with
analyst track records), price / volume / technicals, result dates and Screener quarterly results. Built
2026-12-20 for Sudhir; runs on HPSpectre. The Java consensus pages (/public/consensus) are separate and untouched.

**Division of work.** The Python prepares clean data, backtests every signal, ranks candidates and scores past
calls. Claude makes the calls in the monthly review (second-last weekend of each month), reading the screens,
the learning store and the charts, and records them in `calls/call_log.csv`.

## Folders

Code: here (git). Data: `05ResearchAndAnalysis\StockInvestments\CoworkProject\ResearchIntelligence\QuantCalls\` (next to QualCalls; moved from YahooConsensus\QuantCalls on 2026-12-25)

| Folder | What |
|---|---|
| `data\` | rebuilt caches (pickles), `consensus_flags_summary.csv`, `consensus_flagged_rows.csv` (data issues) |
| `external\` | NSE downloads: `delivery_YYYY.csv`, `fo_YYYY.csv` (futures OI, put/call OI), `fo_lots_*.csv` (F&O list), `shareholding.csv` |
| `backtest\` | signal ICs, quintiles, broker event study, result drift, composite test, findings report |
| `learning\` | the evolving knowledge: `knowledge.json` (weights, base rates), `notes.md` (lessons), `analyst_scores*.csv`, `signal_ic_history.csv`, `stock_suitability.csv` |
| `screens\` | `YYYYMMDD_trade_long.csv`, `_trade_short_fno.csv`, `_invest_long.csv`, `_all_signals.csv` |
| `calls\` | `call_log.csv` (input), `current_calls.csv` (Output 1), `call_scorecard.csv` + `scorecard_summary.csv` (Output 2) |
| `memos\` | `YYYYMM_memo.md`, one per monthly review |

## Commands

```
python run.py monthly        # prepare + download + backtest + score + screen (~5 min)
python run.py prepare [--full]
python run.py download
python run.py backtest
python run.py screen [--date 2026-12-18]
python run.py score  [--date 2026-12-18]
```

## Sources (all read only)

- MySQL `timelineofwealth` via `DataBaseAccess\db_config.py`: `nse_price_history` (BSE where no NSE),
  `stock_universe`, `subindustry`, `index_valuation` (NIFTY). Open/high/low/volume rows that do not bracket the
  adjusted close are rescaled by close/last (raw) price.
- `WeeklyConsensus\YYYYMMDD_YahooConsensus.csv` (same rows as `YahooConsensusHistory.csv`, which is never touched).
- `QuarterResultsScreenerExcels\DBInsert\AnalystViewTracker.xlsx` [AnalystsReco], `ResultTracker.xlsx` (FYyyQn sheets).
- Screener workbooks `QuarterResultsScreenerExcels\yyyyQn\TICKER_FYyyQn.xlsx`, sheet Data Sheet (newest folder per stock).
- `03DailyData\IndexData\ind_close_all_*.csv` (sector indices), `03DailyData\BonusSplitIPO\nse_corporate_actions.csv`.

## Consensus cleaning

Rows are put on the DB's adjusted price basis (Yahoo price vs DB close, snapped to a clean split/bonus ratio);
EPS steps matching a real NSE split/bonus are rescaled; flags: `stale` (TP and EPS unchanged 8+ weeks),
`fy_relabel` (Yahoo shifted fiscal-year labels; revisions are not measured across it), `eps_jump` (>35 % weekly
EPS move with no corporate action; excluded from revisions), `few_analysts` (<3), `no_price`, `price_mismatch`.

## Monthly review runbook

The full operating manual (judgment step, assessment framework, how learning feeds back) is
`QuantCalls\PROCESS.md`. Short version:


1. `python run.py monthly`; read `learning\notes.md` (standing rules first), `knowledge.json`, the screens.
2. Trade calls: new ones as the evidence allows (0-5), fresh each month.
3. Investment calls are a standing coverage list (Sudhir 2026-12-20): review every open one; keep, revise the
   target (edit `target` in `call_log.csv`, reason in `action_note`), or close it (`close_reason`
   THESIS_BROKEN or quant logic gone, with `closed_date`/`closed_price`). Add a new one only on a fresh signal.
   Aim for a growing list the master project can build a portfolio from.
4. Existing fund holdings: only when Sudhir asks. First ask him for the latest holdings and weights; never
   reuse an old `calls\holdings.csv`. Overwrite it with his list, rerun `python run.py screen` (writes
   `calls\holdings_signals.csv`), then refresh `calls\holdings_opinion.csv` (HOLD / PARTIAL_REDUCE / FULL_EXIT,
   confidence, data sufficiency, evidence, levels). Not scored. Say plainly when data is insufficient.
5. `python run.py score`, write `memos\YYYYMM_memo.md` (standard sections: regime, new calls, open-call
   review, passed over, existing holdings opinion only when Sudhir asked for it, scorecard, learning), add a dated entry to `learning\notes.md`.

## Rules

TRADE: +-12 % within 40 trading days, stop 6 %. INVEST: +25 % within 15 months (ideal 12), stop -15 % or thesis
break. First touch on the day's high/low; a day touching both counts as the stop. Entry = next trading day close.
