# AIM tracker (paper trading only)

A separate app from the crypto tracker, with a buying and a shorting account. Its own rules, tables and page (`docs/aim`, served at `/aim/`).

- `engine.py`: the rules, in trading time. Used by both the back-test and the live accounts. Tests in `test_engine.py`.
- `rules.json`: the starting rules of each side. An account keeps the rules it started with until it is started again.
- `tickers.csv`: AIM shares to choose from (Barclays' FTSE AIM All-Share pages, incomplete after page 29).
- `yahoo.py`: prices, read fresh each run and never stored. There is no bid and ask, so the spread is a rough estimate (`likely_spread`).
- `run.py`: one update of both accounts, started by `.github/workflows/aim.yml` every 15 minutes in market hours.
- `supabase/aim.sql`: tables and the `app_aim_*` functions the page can call.
