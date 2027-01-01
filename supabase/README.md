# Alerts (Supabase project crypto-tracker)

- `functions/alerts`: sends the push alerts, for the buying and the shorting recommender. Deployed with JWT checking off; it checks its own secret.
- A pg_cron job `push-alerts` calls it every 5 minutes.
- Tables `push_config`, `push_subs`, `push_sent` have row level security and no policies.
- The page can only call `app_summary`, `app_short_summary` (see `app_short_summary.sql`), `app_price_path` (see `app_price_path.sql`), `app_runs` and `app_run` (past runs, see `app_runs.sql`), `app_close` (needs a PIN, see `app_close.sql`), `app_vapid_key`, `app_subscribe` and `app_unsubscribe`.

The database objects were created as migrations `push_alerts` and `push_alerts_schedule`.
Migration `app_summary_current_rules` added `rules` (the thresholds in force) to `app_summary`.
Migration `app_summary_choice` added `choice` (the question asked when no rules pass the safety checks) and `checks_relaxed` to both summaries.
Migration `app_peak` (see `app_peak.sql`) added `peak` (coins held at once, the stake and the question about raising it) to both summaries, and made `app_open_values` use each position's own stake.
Migration `app_open_values` (see `app_open_values.sql`) added starting and current values to each open position in both summaries.
Migration `app_curve_times` (see `app_curve_times.sql`) added `curve_min` (the time of each chart point) to both summaries.
Migration `app_summary_last_search` added `search` (time and outcome of the last re-tune).

The AIM shorting app has its own objects in `aim.sql` (see `aim/README.md`).
