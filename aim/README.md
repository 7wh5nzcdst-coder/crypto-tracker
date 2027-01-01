# AIM shorting (paper trading only)

A separate app from the crypto tracker: its own rules, pretend account, tables and page (`docs/aim`, served at `/aim/`).

- `engine.py`: the rules, in trading time. Used by both the back-test and the live account. Tests in `test_engine.py`.
- `rules.json`: the starting rules. `tickers.csv`: AIM shares to choose from (Barclays' FTSE AIM All-Share pages, incomplete after page 29).
- `yahoo.py`: prices, read fresh each run and never stored. There is no bid and ask, so the spread is a rough estimate (`likely_spread`).
- `run.py`: one update, started by `.github/workflows/aim.yml` every 15 minutes in market hours.
- `supabase/aim.sql`: tables and the two functions the page can call.
