# qual_calls

Qualitative trade and investment calls for Sudhir: Claude works as a sell-side analyst who specialises in
qualitative factors (story, critical factors, moat, catalysts, analyst-by-name signals, expectations priced in) and
builds its own FY28-29 numbers and target prices. Built 2026-12-20/21 on HPSpectre, alongside `quant_calls`.

**Division of work.** Python prepares facts (analyst scorecard by name, shortlist, daily delta, call scoring).
Claude reads the shortlist and sources, writes thesis packs and calls. The operating manual is
`ResearchIntelligence\QualCalls\FRAMEWORK.md` — read it before every run.

## Folders

Code: here. Data: `CoworkProject\ResearchIntelligence\QualCalls\`
(`analysts\`, `screens\`, `calls\`, `theses\`, `thesis_log\`, `memos\`, `learning\`, `data\`, `state.json`).

## Commands

```
python run.py monthly      # after quant_calls monthly: analysts + shortlist + score
python run.py daily        # results-season days: what is new + score
python run.py weekly       # end of results season: analysts + shortlist + delta + score
python run.py analysts | screen | delta | score | refresh-quant
```

## Sources (read only)

- `ResearchIntelligence\AnalystVeiwInsight.xlsx` — MOSL Emails, Ambit Emails, ConsolidatedView, Economy, Sector.
- `QuarterResultsScreenerExcels\DBInsert\AnalystViewTracker.xlsx` [AnalystsReco] — via `quant_calls.brokers`.
- quant_calls caches in `YahooConsensus\QuantCalls\data` (prices, consensus, result dates, universe);
  prices topped up from MySQL (`DataBaseAccess\db_config.py`) for days after the cache. `refresh-quant` rebuilds them.
- PDFs: `ResearchReports\CompanyResearchReports\FY*Q*`, `MacroEconomy`, `Sector`; extracts in `KnowledgeBase\stocks`.
- Web search for news, other brokers, management commentary.

## Rules (agreed 2026-12-20)

INVEST: own TP (>= +25 %), 15-month horizon, no price stop; -15 % triggers a written thesis review; FAIL on thesis
break or 15 months without target. TRADE: rare; +12 % in 40 trading days yardstick with 6 % stop; Claude may exit
earlier. Investment calls are a standing coverage list (10-15 names), maintained monthly, not reissued.
