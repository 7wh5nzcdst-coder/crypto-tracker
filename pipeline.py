"""
What runs after every data collection:

  1. The automatic recommender advances (re-tunes if due, trades its virtual account,
     checks the abort rule).
  2. Raw 5-minute data older than 48 hours is rolled into permanent summaries and deleted.

Each part is isolated, so a failure in one never stops the other, or the collector.
Set POST_COLLECT=0 to skip both.
"""

import traceback


def post_collect(engine, now=None, log=print):
    from auto_recommender import SqlAutoStore, sql_loaders, step
    from retention import SqlStore, roll_up

    out = {}
    try:
        load_close, load_spreads = sql_loaders(engine)
        out["auto"] = step(SqlAutoStore(engine), load_close, load_spreads, now=now, log=log)
    except Exception:
        log("automation step failed (collection is unaffected):\n" + traceback.format_exc())
        out["auto"] = "error"
    try:
        out["retention"] = roll_up(SqlStore(engine), now=now, log=log)
    except Exception:
        log("48-hour roll-up failed (nothing was deleted):\n" + traceback.format_exc())
        out["retention"] = "error"
    return out
