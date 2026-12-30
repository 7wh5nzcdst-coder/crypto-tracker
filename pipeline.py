"""
What runs after every data collection:

  1. The automatic recommender advances (re-tunes if due, trades its virtual account,
     checks the abort rule).
  2. The shorting copy of the recommender does the same with its own virtual account,
     if it has been started.
  3. Raw 5-minute data older than 48 hours is rolled into permanent summaries and deleted.

Each part is isolated, so a failure in one never stops the other, or the collector.
Set POST_COLLECT=0 to skip both.
"""

import traceback


def post_collect(engine, now=None, log=print):
    from auto_recommender import SharedCloses, SharedSpreads, SqlAutoStore, sql_loaders, sql_universe, step
    from retention import SqlStore, roll_up

    out = {}
    load_close, load_spreads = sql_loaders(engine)
    # both recommenders use one read of the prices, spreads and coin list
    load_close, load_spreads, load_universe = SharedCloses(load_close), SharedSpreads(load_spreads), sql_universe(engine)
    try:
        out["auto"] = step(SqlAutoStore(engine), load_close, load_spreads, now=now, log=log,
                           load_universe=load_universe)
    except Exception:
        log("automation step failed (collection is unaffected):\n" + traceback.format_exc())
        out["auto"] = "error"
    try:
        out["short"] = step(SqlAutoStore(engine, "short"), load_close, load_spreads, now=now,
                            log=lambda m: log(f"shorting: {m}"), load_universe=load_universe)
    except Exception:
        log("shorting step failed (everything else is unaffected):\n" + traceback.format_exc())
        out["short"] = "error"
    try:
        out["retention"] = roll_up(SqlStore(engine), now=now, log=log)
    except Exception:
        log("48-hour roll-up failed (nothing was deleted):\n" + traceback.format_exc())
        out["retention"] = "error"
    return out
