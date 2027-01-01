"""
Automatic recommender. Run `python auto_recommender.py` after every data collection.

Each run:
  1. If a re-tune is due, searches the last 48 hours of 5-minute data for the thresholds
     most likely to end in a net profit after spread (see paper_trading.optimise), and
     switches to them only if they are clearly better than the ones in use.
     If nothing holds up on the unseen test slice, it alerts you, with any checks that could be
     relaxed, and the rules in force carry on. With no_edge_action set to stand_aside they carry on
     for choice_wait_hours only, and then it stops opening trades unless you choose otherwise.
  2. Advances a funded virtual account over the new bars, using whichever thresholds
     are in force. Trades and equity are stored permanently, because raw bars older
     than 48 hours are deleted.
  3. Checks the abort rule: if the reserve falls below a set percent, it stops (and, if
     you choose, sells everything).

Manual overrides: pause / resume, abort now, restart, lock your own parameters, change
the re-tune interval, abort threshold and more. Everything is logged to auto_events.

There are two of these, each with its own settings, reserve and trades:
  * the original, which buys rising coins (tables auto_*)
  * the shorting copy, which sells borrowed coins after a big rise and buys them back later
    (tables short_*, settings SHORT_DEFAULTS). It does nothing until start_short is called.
"""

import json
import math
import os
from dataclasses import replace

import numpy as np
import pandas as pd

from paper_trading import (
    BTC_PAIRS, CHECKS_ONLY, SPACE, Params, advance_account, apply_follow, gbp_factor, new_account, note_loss, optimise, pick_universe,
    score_params, set_places,
)

HISTORY_HOURS = 2    # earlier bars read on each update
MAX_RISE_BARS = HISTORY_HOURS * 12      # so a rise can be measured over at most this many bars

DEFAULTS = {
    "status": "stopped",             # running | paused | buying_stopped | aborted | stopped
    "started_at": None, "run_id": 0,
    "reserve": 100.0,
    "slots": 0,                      # coins held at once; 0 = work it out from the first recommendation
    "slots_resolved": 0,
    "peak_ask": None,                # the open question: raise the number of coins held at once? (see _ask_peak)
    "peak_snooze": None,             # after "keep it", don't ask again before this time
    "peak_done_n": 0,                # the last answer or change already applied
    "slots_margin_pct": 10.0,        # extra slots on top of the expected peak
    "retune_every_hours": 24.0,
    "train_share": 70, "min_trades": 30, "require_positive": True, "effort": 400,
    "require_significant": True,     # average return must be above zero even at the pessimistic end of its 95% range
    "min_test_trades": 20,           # trades needed on the unseen test slice for a recommendation to count
    "entry_delay": 1, "fee_pct": 0.0, "default_spread_pct": 0.5,
    "follow_mode": "all",            # all | only | except: which coins the recommender looks at
    "follow_coins": [],              # the coins picked for "only" or "except"
    "min_price": 0.00001, "low": 0.0005, "high": 1000000.0, "max_flat": 40,
    "min_volume": 50000.0,           # a coin must have traded this much over the last 24 hours, in its own quote currency, before a new trade; 0 = off
    "min_improvement_day": 0.1,      # a new set must earn this many more % of the reserve a day
    "no_edge_action": "keep",        # keep | stand_aside: what happens when no recommendation holds up and you don't choose
    "ask_first": True,               # alert you when no rules pass, with any checks that could be relaxed (see _ask)
    "choice_wait_hours": 1.0,        # with stand_aside: how long the rules in force carry on while waiting for an answer
    "choice": None,                  # the open question and its options
    "strict_checks": None,           # the checks as they were before the first relaxation, to go back to
    "blend_on": True,                # fold each new recommendation into a running weighted blend (see blend_update)
    "blend_max_n": 30,               # n stops rising here, so each new recommendation keeps at least 1/(max+1) of the weight; 0 = no limit
    "blend": None,                   # {"n": recommendations so far, "vals": blended numbers}
    # two separate rules, each measured against the starting reserve ("start") or the highest reserve reached ("peak"); 0 = off
    "stop_buy_pct": 90.0,            # stop buying if equity falls below this %; open positions keep running to their own exits
    "stop_buy_basis": "start",
    "sell_all_pct": 80.0,            # sell everything and stop if equity falls below this %
    "sell_all_basis": "start",
    "abort_ts": None, "abort_reason": "",
    "buy_stop_ts": None, "buy_stop_reason": "",
    "lock_params": False, "manual_params": None, "manual_pending": False,
    "force_retune": False, "last_retune_at": None,
    "universe": [], "last_suggestion": None,
    "side": "long", "borrow_pct": 0.0,   # see SHORT_DEFAULTS
    "big_loss_pct": 20.0, "big_loss_wait_min": 0,   # leave a coin alone this long after losing more than this % net on it (0 = off)
    "twice_within_min": 6 * 60, "twice_wait_min": 0,   # leave a coin alone this long after two losses this close together (0 = off)
    "stop_wait_min": 0,              # minutes to leave a coin alone after a close in WAIT_AFTER (0 = off)
}

# Thresholds the shorting copy starts with, tested on a year of Binance prices (December 2025 to
# November 2026). They are locked because 48 hours rarely holds enough 10% rises to search on.
SHORT_PARAMS = {
    "min_streak": 1, "min_gain": 10.0, "max_gain": 1000.0,
    "take_profit": 0.0, "stop_loss": 20.0, "exit_after_non_rises": 0, "max_hold": 36,
}
SHORT_DEFAULTS = {
    **DEFAULTS, "side": "short",
    "borrow_pct": 0.02,              # of the position, at opening and every 4 hours (about Kraken's margin fee)
    "stop_wait_min": 60, "big_loss_wait_min": 24 * 60, "twice_wait_min": 24 * 60,
    "slots": 20,                     # the loss on a short has no limit, so keep each position a small part of the reserve
    "lock_params": True, "manual_params": SHORT_PARAMS,
}


# ------------------------------------------------------------- weighting of recommendations
_BLEND_NUM = list(SPACE)
OBJECTIVE = "checkpoints_no_btc"      # the kind of rules searched for. A run last tuned for another kind re-tunes on its next update
_BLEND_INT = ("min_streak", "check_bars", "step_bars")


def blend_span_text(max_n, retune_every_hours):
    """What a cap on n equals in time: max_n re-tunes at one re-tune every retune_every_hours."""
    if not max_n:
        return "no limit, so the blend keeps averaging every recommendation ever made"
    hours = max_n * float(retune_every_hours)
    span = f"{hours:g} hours" if hours < 48 else f"{hours / 24:.1f} days".replace(".0 days", " days")
    return f"{max_n} re-tunes x {float(retune_every_hours):g} h = {span}"


def blend_update(state, new_vals, max_n=0):
    """Fold one new recommendation into the running blend.

    With n recommendations already counted, the blend becomes
        old x n/(n+1)  +  new x 1/(n+1)
    and n goes up by one. The first recommendation has n = 0, so it is taken as it is;
    the second counts 1/2 old and 1/2 new, the third 2/3 and 1/3, and so on, which is a
    plain average of every recommendation so far.
    """
    st = state or {"n": 0, "vals": {}}
    n = int(st["n"])
    if max_n and n > max_n:
        n = int(max_n)                                  # the cap was lowered after n had grown past it
    w_old, w_new = n / (n + 1), 1 / (n + 1)
    vals = {k: (float(st["vals"][k]) * w_old + float(new_vals[k]) * w_new) if n and k in st["vals"] else float(new_vals[k])
            for k in _BLEND_NUM}
    n_next = min(n + 1, int(max_n)) if max_n else n + 1  # at the cap n stays put: old x max/(max+1) + new x 1/(max+1)
    return {"n": n_next, "count": int(st.get("count", st["n"])) + 1, "vals": vals}


def blend_params(state):
    """The blend as usable thresholds: whole numbers where a count is needed."""
    v = state["vals"]
    out = {k: (int(round(v[k])) if k in _BLEND_INT else round(float(v[k]), 4)) for k in _BLEND_NUM}
    for k in _BLEND_INT:
        out[k] = max(1, out[k])
    return out


def abort_rules(s):
    """(stop_buy_pct, stop_buy_basis, sell_all_pct, sell_all_basis) for a stored settings dict.

    Runs started before the two rules were separated hold one rule (abort_floor_pct /
    abort_basis / abort_action); it is read as a sell-everything rule, or as a
    stop-buying rule if its action was stop_new.
    """
    if "stop_buy_pct" in s or "sell_all_pct" in s:
        return (float(s.get("stop_buy_pct", 0) or 0), s.get("stop_buy_basis", "start"),
                float(s.get("sell_all_pct", 0) or 0), s.get("sell_all_basis", "start"))
    pct, basis = float(s.get("abort_floor_pct", 0) or 0), s.get("abort_basis", "start")
    if s.get("abort_action", "close_all") == "stop_new":
        return pct, basis, 0.0, "start"
    return 0.0, "start", pct, basis


def _utc(x=None):
    x = pd.Timestamp.now(tz="UTC") if x is None else pd.Timestamp(x)
    return x.tz_localize("UTC") if x.tzinfo is None else x.tz_convert("UTC")


def _iso(x=None):
    return _utc(x).isoformat()


def _py(v):
    if isinstance(v, dict):
        return {k: _py(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_py(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


TRADE_COLS = ["coin", "entry_ts", "exit_ts", "entry_px", "exit_px", "stake", "gross_pct", "spread_pct",
              "net_pct", "pnl_gbp", "reason", "source", "streak", "signal_gain_pct"]


# --------------------------------------------------------------------------- stores
def with_defaults(s):
    """Saved settings, plus the default of any setting added since they were saved."""
    if s is None:
        return None
    s = {**json.loads(json.dumps(SHORT_DEFAULTS if s.get("side") == "short" else DEFAULTS)), **s}
    if s["blend"] and not set(_BLEND_NUM) <= set(s["blend"]["vals"]):
        s["blend"] = None                       # a weighting of the older kind of rules can't be shown or added to
    return s


class MemoryAutoStore:
    """In-memory store with the same interface as SqlAutoStore (used for tests)."""

    def __init__(self):
        self.settings, self.account, self._events, self._trades, self._equity = None, None, [], {}, {}

    def get_settings(self):
        return with_defaults(None if self.settings is None else json.loads(json.dumps(self.settings)))

    def put_settings(self, s):
        self.settings = json.loads(json.dumps(_py(s)))

    def get_account(self):
        return None if self.account is None else json.loads(json.dumps(self.account))

    def put_account(self, a):
        self.account = None if a is None else json.loads(json.dumps(_py(a)))

    def add_event(self, kind, payload, ts=None):
        self._events.append({"n": len(self._events) + 1, "ts": _iso(ts), "kind": kind, "payload": json.loads(json.dumps(_py(payload)))})

    def events(self):
        return [dict(e) for e in self._events]

    def last_event(self, kind):
        return next((e for e in reversed(self.events()) if e["kind"] == kind), None)

    def close_requests(self):
        return {(e["payload"]["coin"], e["payload"]["entry_ts"]): e["ts"] for e in reversed(self.events()) if e["kind"] == "close"}

    def rules_since(self, after):
        ev = [e for e in self.events() if e["kind"] == "set_params"]
        first = max((e["n"] for e in ev if pd.Timestamp(e["ts"]) <= after), default=0)
        return [e for e in ev if e["n"] >= first]

    def run_has_rules(self):
        ev = self.events()
        first = max((i for i, e in enumerate(ev) if e["kind"] == "start"), default=0)
        return any(e["kind"] == "set_params" and e["payload"].get("params") for e in ev[first:])

    def add_trades(self, run, trades):
        for t in trades:
            self._trades.setdefault((run, t["coin"], t["entry_ts"]), _py(t))

    def trades(self, run):
        rows = [v for k, v in self._trades.items() if k[0] == run]
        return pd.DataFrame(rows, columns=TRADE_COLS) if rows else pd.DataFrame(columns=TRADE_COLS)

    def add_equity(self, run, points):
        for ts, eq, n_open in points:
            self._equity[(run, ts)] = (eq, n_open)

    def equity(self, run):
        rows = sorted((k[1], v[0], v[1]) for k, v in self._equity.items() if k[0] == run)
        df = pd.DataFrame(rows, columns=["ts", "equity", "open_positions"])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return df


class SqlAutoStore:
    """Postgres (or SQLite) store. Timestamps are kept as ISO text so both behave the same.

    prefix names the set of tables: "auto" for the original recommender, "short" for the shorting copy.
    """

    def __init__(self, engine, prefix="auto"):
        from sqlalchemy import text as sql
        if prefix not in ("auto", "short"):
            raise ValueError(f"unknown recommender: {prefix}")
        self.engine, self.prefix = engine, prefix
        self.text = lambda q: sql(q.replace("auto_", f"{prefix}_"))
        text = self.text
        ddl = [
            "CREATE TABLE IF NOT EXISTS auto_settings (key TEXT PRIMARY KEY, value TEXT)",
            "CREATE TABLE IF NOT EXISTS auto_events (n INTEGER, ts TEXT, kind TEXT, payload TEXT)",
            "CREATE TABLE IF NOT EXISTS auto_trades (run INTEGER, coin TEXT, entry_ts TEXT, exit_ts TEXT, "
            "entry_px DOUBLE PRECISION, exit_px DOUBLE PRECISION, stake DOUBLE PRECISION, gross_pct DOUBLE PRECISION, "
            "spread_pct DOUBLE PRECISION, net_pct DOUBLE PRECISION, pnl_gbp DOUBLE PRECISION, reason TEXT, source TEXT, "
            "streak INTEGER, signal_gain_pct DOUBLE PRECISION, PRIMARY KEY (run, coin, entry_ts))",
            "CREATE TABLE IF NOT EXISTS auto_equity (run INTEGER, ts TEXT, equity DOUBLE PRECISION, "
            "open_positions INTEGER, PRIMARY KEY (run, ts))",
        ]
        with engine.begin() as conn:
            for d in ddl:
                conn.execute(text(d))
            if prefix != "auto" and engine.dialect.name == "postgresql":
                # keep the new tables private: without this the Home Screen page's public key could read them
                for (t,) in conn.execute(text(
                        "SELECT relname FROM pg_class WHERE relnamespace = 'public'::regnamespace AND NOT relrowsecurity "
                        "AND relname IN ('auto_settings', 'auto_events', 'auto_trades', 'auto_equity')")).fetchall():
                    conn.execute(text(f"ALTER TABLE public.{t} ENABLE ROW LEVEL SECURITY"))

    def _get(self, key):
        with self.engine.begin() as conn:
            row = conn.execute(self.text("SELECT value FROM auto_settings WHERE key = :k"), {"k": key}).fetchone()
        return None if row is None else json.loads(row[0])

    def _put(self, key, value):
        with self.engine.begin() as conn:
            if value is None:
                conn.execute(self.text("DELETE FROM auto_settings WHERE key = :k"), {"k": key})
            else:
                conn.execute(
                    self.text("INSERT INTO auto_settings (key, value) VALUES (:k, :v) "
                              "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value"),
                    {"k": key, "v": json.dumps(_py(value))},
                )

    def get_settings(self):
        return with_defaults(self._get("settings"))

    def put_settings(self, s):
        self._put("settings", s)

    def get_account(self):
        return self._get("account")

    def put_account(self, a):
        self._put("account", a)

    def add_event(self, kind, payload, ts=None):
        with self.engine.begin() as conn:
            conn.execute(
                self.text("INSERT INTO auto_events (n, ts, kind, payload) "
                          "SELECT COALESCE(MAX(n), 0) + 1, :ts, :kind, :payload FROM auto_events"),
                {"ts": _iso(ts), "kind": kind, "payload": json.dumps(_py(payload))},
            )

    def events(self):
        with self.engine.begin() as conn:
            rows = conn.execute(self.text("SELECT n, ts, kind, payload FROM auto_events ORDER BY n")).fetchall()
        return [{"n": r[0], "ts": r[1], "kind": r[2], "payload": json.loads(r[3])} for r in rows]

    def last_event(self, kind):
        with self.engine.begin() as conn:
            r = conn.execute(self.text("SELECT n, ts, kind, payload FROM auto_events WHERE kind = :k ORDER BY n DESC LIMIT 1"),
                             {"k": kind}).fetchone()
        return None if r is None else {"n": r[0], "ts": r[1], "kind": r[2], "payload": json.loads(r[3])}

    def close_requests(self):
        """{(coin, entry_ts): when} for the positions you asked to close by hand (the latest 500)."""
        with self.engine.begin() as conn:
            rows = conn.execute(self.text("SELECT ts, payload FROM auto_events WHERE kind = 'close' ORDER BY n DESC LIMIT 500")).fetchall()
        return {(p["coin"], p["entry_ts"]): ts for ts, p in ((r[0], json.loads(r[1])) for r in rows)}

    def rules_since(self, after):
        """The rule changes that matter from `after` on, without reading the whole event log."""
        when = "CAST(ts AS timestamptz)" if self.engine.dialect.name == "postgresql" else "ts"
        with self.engine.begin() as conn:
            rows = conn.execute(self.text(
                "SELECT n, ts, kind, payload FROM auto_events WHERE kind = 'set_params' AND n >= "
                f"COALESCE((SELECT MAX(n) FROM auto_events WHERE kind = 'set_params' AND {when} <= :a), 0) ORDER BY n"),
                {"a": _iso(after)}).fetchall()
        return [{"n": r[0], "ts": r[1], "kind": r[2], "payload": json.loads(r[3])} for r in rows]

    def run_has_rules(self):
        """Whether any thresholds have been set since the current run started."""
        with self.engine.begin() as conn:
            n = conn.execute(self.text(
                "SELECT COUNT(*) FROM auto_events WHERE kind = 'set_params' AND payload NOT LIKE '{\"params\": null%' "
                "AND n >= COALESCE((SELECT MAX(n) FROM auto_events WHERE kind = 'start'), 0)")).scalar()
        return n > 0

    def add_trades(self, run, trades):
        with self.engine.begin() as conn:
            for t in trades:
                conn.execute(
                    self.text("INSERT INTO auto_trades (run, " + ", ".join(TRADE_COLS) + ") VALUES (:run, "
                              + ", ".join(":" + c for c in TRADE_COLS) + ") ON CONFLICT (run, coin, entry_ts) DO NOTHING"),
                    {"run": run, **_py({c: t.get(c) for c in TRADE_COLS})},
                )

    def trades(self, run):
        with self.engine.begin() as conn:
            rows = conn.execute(
                self.text("SELECT " + ", ".join(TRADE_COLS) + " FROM auto_trades WHERE run = :r ORDER BY exit_ts"), {"r": run}
            ).fetchall()
        return pd.DataFrame([tuple(r) for r in rows], columns=TRADE_COLS)

    def add_equity(self, run, points):
        rows = [{"r": run, "t": ts, "e": float(eq), "o": int(n_open)} for ts, eq, n_open in points]
        if not rows:
            return
        with self.engine.begin() as conn:
            conn.execute(
                self.text("INSERT INTO auto_equity (run, ts, equity, open_positions) VALUES (:r, :t, :e, :o) "
                          "ON CONFLICT (run, ts) DO UPDATE SET equity = EXCLUDED.equity, open_positions = EXCLUDED.open_positions"),
                rows)

    def equity(self, run):
        with self.engine.begin() as conn:
            rows = conn.execute(
                self.text("SELECT ts, equity, open_positions FROM auto_equity WHERE run = :r ORDER BY ts"), {"r": run}
            ).fetchall()
        df = pd.DataFrame([tuple(r) for r in rows], columns=["ts", "equity", "open_positions"])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return df


# ------------------------------------------------------------------- data loaders
def read_closes(engine, since=None, coins=None):
    """Closes on a complete 5-minute grid, one column per coin (gaps left empty).

    Supabase's free plan limits how much is read each month. So Postgres sends one packed line per coin
    instead of a row for every price, which is about a fifth of the size.
    """
    from sqlalchemy import text
    where, args = [], {}
    if since is not None:
        where.append("ts >= :c")
        args["c"] = _iso(since)
    if coins is not None:
        names = {f"p{i}": c for i, c in enumerate(sorted(coins))}
        where.append(f"product IN ({', '.join(':' + k for k in names) or 'NULL'})")
        args.update(names)
    cond = " WHERE " + " AND ".join(where) if where else ""
    if engine.dialect.name != "postgresql":
        with engine.begin() as conn:
            rows = conn.execute(text("SELECT product, ts, close FROM crypto_5m" + cond), args).fetchall()
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame([tuple(r) for r in rows], columns=["product", "ts", "close"])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        wide = df.pivot_table(index="ts", columns="product", values="close", aggfunc="last")
        return wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="5min"))
    base = (_utc(since) if since is not None else _utc() - pd.Timedelta(days=3)).floor("5min")
    args["b"] = int(base.timestamp())
    with engine.begin() as conn:
        rows = conn.execute(text(
            "SELECT product, string_agg(CAST(CAST((EXTRACT(EPOCH FROM ts) - :b) / 300 AS integer) AS text) || ' ' || "
            "CAST(close AS text), ' ') FROM crypto_5m" + cond + (" AND" if where else " WHERE") + " close IS NOT NULL GROUP BY product"),
            args).fetchall()
        whole = since is None and coins is not None and conn.execute(text("SELECT MIN(ts), MAX(ts) FROM crypto_5m")).fetchone()
    if not rows:
        return pd.DataFrame()
    packed = {r[0]: np.array(r[1].split(" "), dtype=float).reshape(-1, 2) for r in rows}
    lo, hi = int(min(v[:, 0].min() for v in packed.values())), int(max(v[:, 0].max() for v in packed.values()))
    if whole:                                    # a selection of coins still covers the whole stored period
        lo, hi = (int((_utc(t) - base) / pd.Timedelta("5min")) for t in whole)
    names = sorted(packed)
    grid = np.full((hi - lo + 1, len(names)), np.nan)
    for k, c in enumerate(names):
        grid[packed[c][:, 0].astype(int) - lo, k] = packed[c][:, 1]
    index = pd.date_range(base + lo * pd.Timedelta("5min"), periods=hi - lo + 1, freq="5min")
    return pd.DataFrame(grid, index=index, columns=pd.Index(names, name="product"))


def sql_loaders(engine):
    """(load_close, load_spreads) reading the raw 48-hour tables and the permanent summaries."""
    from sqlalchemy import text

    def load_close(days=None, since=None, coins=None, seed=()):
        """coins limits which pairs are read. seed pairs (ones held) start from their last earlier
        price, so a coin with no trades inside the window still has a value."""
        cutoff = _utc(since) if since is not None else _utc() - pd.Timedelta(days=days) if days is not None else None
        wide = read_closes(engine, cutoff, coins)
        if not len(wide):
            return wide
        earlier = {}
        with engine.begin() as conn:
            for coin in (seed if cutoff is not None else ()):
                if coin in wide.columns and not pd.isna(wide[coin].iloc[0]):
                    continue
                row = conn.execute(text("SELECT close FROM crypto_5m WHERE product = :p AND ts < :c "
                                        "ORDER BY ts DESC LIMIT 1"), {"p": coin, "c": _iso(cutoff)}).fetchone()
                if row:
                    earlier[coin] = row[0]
        for coin, price in earlier.items():
            wide.loc[wide.index[0], coin] = price
        wide = wide.ffill()
        return _wait_for_kraken(engine, wide)

    def load_spreads(coins=None):
        return sql_spread_average(engine, coins)

    return load_close, load_spreads


class SharedCloses:
    """Lets both recommenders use one read of the price table, to stay inside the monthly data allowance.

    The first caller gets exactly what load_close returns. A later call only reads the coins that are
    still missing for its period.
    """

    def __init__(self, load_close):
        self.load, self.frame, self.since, self.coins = load_close, None, None, None

    def __call__(self, days=None, since=None, coins=None, seed=()):
        if days is not None:
            return self.load(days=days, since=since, coins=coins, seed=seed)
        since = _utc(since) if since is not None else None
        have = (self.frame is not None and len(self.frame) and (self.coins is None or coins is not None)
                and (self.since is None or (since is not None and self.since <= since)))
        if not have:
            wide = self.load(since=since, coins=coins, seed=seed)
            self.frame, self.since, self.coins = wide, since, None if coins is None else set(coins)
            return wide
        if coins is None:
            return self.frame
        want = set(coins)
        part = self.frame if since is None else self.frame[self.frame.index >= since]
        blank = {c for c in seed if c not in part.columns or not len(part) or pd.isna(part[c].iloc[0])} if since is not None else set()
        missing = blank | (want - self.coins if self.coins is not None else set())
        part = part[[c for c in part.columns if c in want and c not in missing]]
        if missing:
            extra = self.load(since=since, coins=missing, seed=blank)
            if extra is not None and len(extra):
                extra = extra[extra.index <= part.index.max()] if len(part) else extra
                part = pd.concat([part, extra], axis=1).sort_index().ffill()
                part = part[sorted(part.columns)]
        return part


class SharedSpreads:
    """One read of the average spreads for both recommenders, and only for the coins they need."""

    def __init__(self, load_spreads):
        self.load, self.known, self.coins = load_spreads, {}, set()

    def __call__(self, coins=None):
        if self.coins is not None:
            if coins is None:
                self.known, self.coins = self.load(), None
            elif set(coins) - self.coins:
                missing = set(coins) - self.coins
                self.known.update(self.load(missing))
                self.coins |= missing
        return self.known


def sql_universe(engine):
    """load_universe(settings): the coins that pass the filters, worked out inside the database.

    Same answer as _universe on the full 48 hours, without reading every price, and also drops coins that
    traded less than min_volume over the last 24 hours, in the currency they are priced in.
    """
    from sqlalchemy import text
    seen = []                                    # both recommenders use one read

    def load_universe(s):
        q = ("WITH x AS (SELECT product, ts, close, close * volume AS traded, LAG(close) OVER (PARTITION BY product ORDER BY ts) AS prev, "
             "ROW_NUMBER() OVER (PARTITION BY product ORDER BY ts) AS a, "
             "ROW_NUMBER() OVER (PARTITION BY product ORDER BY ts DESC) AS z FROM crypto_5m) "
             "SELECT product, MIN(ts), MAX(ts), MAX(CASE WHEN a = 1 THEN close END), MAX(CASE WHEN z = 1 THEN close END), "
             "SUM(CASE WHEN close <> prev THEN 1 ELSE 0 END), SUM(CASE WHEN ts >= :day THEN traded ELSE 0 END) FROM x GROUP BY product")
        if not seen:
            with engine.begin() as conn:
                seen.append(conn.execute(text(q), {"day": _iso(_utc() - pd.Timedelta(hours=24))}).fetchall())
        rows = seen[0]
        if not rows:
            return []
        d = pd.DataFrame([tuple(r) for r in rows], columns=["coin", "t0", "t1", "first", "last", "moved", "traded"]).set_index("coin")
        d["t0"] = pd.to_datetime(d["t0"], utc=True)
        end, step5 = pd.to_datetime(d["t1"], utc=True).max(), pd.Timedelta("5min")
        bars = (end - d["t0"].min()) / step5 + 1
        d["flat"] = ((end - d["t0"]) / step5 - d["moved"]) / bars * 100     # a bar with no trades counts as unchanged
        last = pd.DataFrame([d["last"]])
        rate = pd.Series({c: gbp_factor(last, str(c).rsplit("-", 1)[-1]) if not str(c).endswith("-GBP") else 1.0 for c in d.index})
        gbp = d["last"] * rate
        ok = ((d["first"] >= s["min_price"]) & (d["last"] >= s["min_price"]) & (gbp >= s["low"]) & (gbp <= s["high"])
              & (d["flat"] <= s["max_flat"]) & ~d.index.isin(BTC_PAIRS)
              & (d["traded"].astype(float).fillna(0) >= float(s.get("min_volume") or 0)))
        return apply_follow(sorted(d.index[ok]), s.get("follow_mode", "all"), s.get("follow_coins", []))

    return load_universe


def _wait_for_kraken(engine, wide, max_lag="30min"):
    """Hold back the newest bars until the Kraken and Binance jobs have them too, so their coins
    are not read as unchanged. A job more than max_lag behind (stopped) is not waited for.
    """
    from sqlalchemy import text
    last = wide.index.max()
    for table in ("kraken_state", "binance_state"):
        try:
            with engine.begin() as conn:
                row = conn.execute(text(f"SELECT value FROM {table} WHERE key = 'state'")).fetchone()
            until = _utc(json.loads(row[0])["until"])
        except Exception:                              # that job has never run
            continue
        if last >= until and last - until < pd.Timedelta(max_lag):
            wide = wide[wide.index < until]
    return wide


def _spread_totals(engine):
    """{coin: [sum, count]} over ALL history: recent snapshots plus the hourly summaries."""
    from sqlalchemy import text
    tot = {}
    queries = [
        "SELECT product, SUM(spread_pct), COUNT(*) FROM crypto_spread GROUP BY product",
        "SELECT product, SUM(avg_spread_pct * spread_samples), SUM(spread_samples) FROM crypto_hourly "
        "WHERE spread_samples > 0 GROUP BY product",
    ]
    for q in queries:
        try:
            with engine.begin() as conn:
                for prod, ssum, n in conn.execute(text(q)).fetchall():
                    if n and ssum is not None:
                        a = tot.setdefault(prod, [0.0, 0])
                        a[0] += float(ssum)
                        a[1] += int(n)
        except Exception:
            pass                                          # table not created yet
    return tot


def sql_spread_average(engine, coins=None):
    """{coin: average spread %} over all history, added up in the database. coins limits which are read."""
    from sqlalchemy import text
    names = {f"p{i}": c for i, c in enumerate(sorted(coins))} if coins is not None else {}
    pick = f" AND product IN ({', '.join(':' + k for k in names) or 'NULL'})" if coins is not None else ""
    q = ("SELECT product, SUM(total) / SUM(n) FROM ("
         f"SELECT product, SUM(spread_pct) AS total, CAST(COUNT(*) AS DOUBLE PRECISION) AS n FROM crypto_spread WHERE spread_pct IS NOT NULL{pick} GROUP BY product "
         "UNION ALL SELECT product, SUM(avg_spread_pct * spread_samples), CAST(SUM(spread_samples) AS DOUBLE PRECISION) FROM crypto_hourly "
         f"WHERE spread_samples > 0{pick} GROUP BY product) q GROUP BY product")
    try:
        with engine.begin() as conn:
            return {p: float(v) for p, v in conn.execute(text(q), names).fetchall() if v is not None}
    except Exception:                                     # a table is not created yet
        pass
    return {k: v[0] / v[1] for k, v in _spread_totals(engine).items() if v[1]}


def sql_spread_table(engine):
    tot = _spread_totals(engine)
    return pd.DataFrame([(k, v[0] / v[1], v[1]) for k, v in tot.items() if v[1]],
                        columns=["product", "avg_spread_pct", "samples"])


# ---------------------------------------------------------------------- helpers
def build_schedule(events):
    out = []
    for e in events:
        if e["kind"] == "set_params":
            pl = e["payload"]
            out.append((pd.Timestamp(e["ts"]), Params.from_dict(pl["params"]) if pl.get("params") else None, list(pl.get("universe", []))))
    return sorted(out, key=lambda r: r[0])


def active_payload(events):
    last = None
    for e in events:
        if e["kind"] == "set_params":
            last = e["payload"]
    return last


def _min_price_filter(close, min_price):
    keep = (close.bfill().iloc[0] >= min_price) & (close.iloc[-1] >= min_price)
    return close.loc[:, keep]


def _universe(close, s):
    return apply_follow(pick_universe(_min_price_filter(close, s["min_price"]), s["low"], s["high"], s["max_flat"]),
                        s.get("follow_mode", "all"), s.get("follow_coins", []))


def _set_params(store, now, params, universe, source, **extra):
    store.add_event("set_params", {"params": params.to_dict() if params is not None else None,
                                    "universe": list(universe), "source": source, **extra}, now)


# ---------------------------------------------------------------------- overrides
def start(store, overrides=None, now=None):
    """Begin (or begin again) with a fresh reserve. Settings not given keep their defaults."""
    now, prev = _utc(now), store.get_settings() or {}
    s = {**DEFAULTS, **{k: v for k, v in prev.items() if k in DEFAULTS and k not in ("status",)}, **(overrides or {})}
    done = store.last_event("peak_choice")
    s.update(peak_ask=None, peak_snooze=None, peak_done_n=done["n"] if done else 0)
    s.update(status="running", started_at=_iso(now), run_id=int(prev.get("run_id", 0)) + 1, abort_ts=None,
             abort_reason="", last_retune_at=None, force_retune=False, blend=None, choice=None, slots_resolved=0 if not s["slots"] else s["slots_resolved"])
    store.put_settings(s)
    store.put_account(None)
    store.add_event("start", {"run_id": s["run_id"], "reserve": s["reserve"]}, now)
    _set_params(store, now, None, [], "start")
    return s


restart = start


def start_short(store, overrides=None, now=None):
    """Begin (or begin again) the shorting copy with a fresh reserve."""
    prev = store.get_settings() or {}
    keep = {k: v for k, v in prev.items() if k in DEFAULTS and k != "status"}
    s = {**SHORT_DEFAULTS, **keep, **(overrides or {}), "side": "short", "universe": []}
    s["manual_pending"] = bool(s["lock_params"] and s["manual_params"])
    return start(store, {k: v for k, v in s.items() if k != "run_id"}, now)


def pause(store, now=None):
    now, s = _utc(now), store.get_settings()
    if s and s["status"] == "running":
        s["status"] = "paused"
        store.put_settings(s)
        store.add_event("pause", {}, now)
        _set_params(store, now, None, [], "pause", resume_to=active_payload(store.events()))
    return s


def resume(store, now=None):
    now, s = _utc(now), store.get_settings()
    if s and s["status"] == "paused":
        s["status"] = "running"
        store.put_settings(s)
        pay = None
        for e in reversed(store.events()):
            if e["kind"] == "set_params" and e["payload"].get("source") == "pause":
                pay = e["payload"].get("resume_to")
                break
        store.add_event("resume", {}, now)
        if pay and pay.get("params"):
            _set_params(store, now, Params.from_dict(pay["params"]), pay.get("universe", []), "resume")
    return s


def abort_now(store, now=None, reason="manual abort"):
    now, s = _utc(now), store.get_settings()
    if s and s["status"] in ("running", "paused", "buying_stopped"):
        s.update(status="aborted", abort_ts=_iso(now), abort_reason=reason)
        store.put_settings(s)
        store.add_event("abort", {"reason": reason, "manual": True}, now)
    return s


def close_position(store, coin, entry_ts, now=None):
    """Ask for one open position to be closed. The next update closes it at the first price saved after this moment."""
    s, acct = store.get_settings(), store.get_account()
    if not s or s["status"] in ("stopped", "aborted") or not acct:
        return False
    if not any(o["coin"] == coin and o["entry_ts"] == entry_ts for o in acct["open"]):
        return False
    if (coin, entry_ts) not in store.close_requests():
        store.add_event("close", {"coin": coin, "entry_ts": entry_ts}, _utc(now))
    return True


def resume_buying(store, now=None):
    """Start buying again after the stop-buying rule tripped. The rule stays off until equity is back above its level."""
    now, s = _utc(now), store.get_settings()
    if s and s["status"] == "buying_stopped":
        s["status"] = "running"
        store.put_settings(s)
        acct = store.get_account()
        if acct:
            acct["buy_stopped"], acct["buy_override"] = None, True
            store.put_account(acct)
        store.add_event("resume_buying", {}, now)
    return s


def stop(store, now=None):
    s = store.get_settings()
    if s:
        s["status"] = "stopped"
        store.put_settings(s)
        store.add_event("stop", {}, now)
    return s


def set_manual(store, params, now=None):
    """Use your own thresholds and stop re-tuning until you unlock."""
    s = store.get_settings()
    s.update(lock_params=True, manual_params=params.to_dict(), manual_pending=True, choice=None)
    store.put_settings(s)
    store.add_event("lock", {"params": params.to_dict()}, now)
    return s


def unlock(store, now=None):
    s = store.get_settings()
    s.update(lock_params=False, manual_params=None, manual_pending=False, force_retune=True)
    store.put_settings(s)
    store.add_event("unlock", {}, now)
    return s


# ------------------------------------------------------- asking before standing aside
CHECKS = ("min_trades", "min_test_trades", "require_significant")
RELAX_LABELS = {"trades": "Accept fewer trades", "certainty": "Accept a less certain profit", "both": "Accept both"}


def relaxations(s):
    """Looser versions of the safety checks. A profit on average, in both periods, is always still required."""
    now = {"min_trades": int(s["min_trades"]), "min_test_trades": int(s["min_test_trades"]),
           "require_significant": bool(s["require_significant"])}
    strict = s.get("strict_checks") or now       # halved once only, however often you relax them
    fewer = {"min_trades": min(now["min_trades"], max(10, strict["min_trades"] // 2)),
             "min_test_trades": min(now["min_test_trades"], max(5, strict["min_test_trades"] // 2))}
    out = {"trades": {**now, **fewer}, "certainty": {**now, "require_significant": False},
           "both": {**now, **fewer, "require_significant": False}}
    seen = [now]
    return {k: v for k, v in out.items() if not (v in seen or seen.append(v))}


def _clock(ts):
    return _utc(ts).tz_convert("Europe/London").strftime("%H:%M")


def failed_short(row, need):
    """The failed checks in as few words as possible, for the phone alert."""
    low_n = [f"{row[a]} of {need[b]}" for a, b in (("train_trades", "min_trades"), ("test_trades", "min_test_trades")) if row[a] < need[b]]
    out = [f"too few trades ({' and '.join(low_n)})"] if low_n else []
    if need["require_significant"] and not (row["train_net_low_95_%"] or 0) > 0:
        out.append("profit could be luck")
    if row["test_trades"] and row["test_net_%"] <= 0:
        out.append("lost money on held-back prices")
    return out


def failed_checks(row, need):
    """Which safety checks a set of thresholds failed, in plain words, with the figures."""
    out = []
    if row["train_trades"] < need["min_trades"]:
        out.append(f"too few trades to judge ({row['train_trades']}, needs {need['min_trades']})")
    if need["require_significant"] and not (row["train_net_low_95_%"] or 0) > 0:
        out.append(f"the profit could be luck (the cautious estimate is {row['train_net_low_95_%'] or 0:+.2f}% a trade, needs to be above 0)")
    if row["test_trades"] < need["min_test_trades"]:
        out.append(f"too few trades on the held-back prices ({row['test_trades']}, needs {need['min_test_trades']})")
    if row["test_trades"] and row["test_net_%"] <= 0:
        out.append(f"it lost money on the held-back prices ({row['test_net_%']:+.2f}% a trade)")
    return out


def span(bars):
    m = int(bars) * 5
    return f"{m} min" if m < 60 else f"{m / 60:.3g} hour{'s' if m != 60 else ''}"


def check_text(v, side="long"):
    """The profit checkpoints in words, or "" if the rules don't use them."""
    if not v.get("check_bars"):
        return ""
    out = f"after {span(v['check_bars'])} unless it is up at least {v['check_profit']:g}% after costs"
    if v.get("step_bars"):
        out += f", then every {span(v['step_bars'])} unless it gained at least another {v['step_profit']:g}%"
    return out


def rule_text(v, side="long"):
    """A set of thresholds in one short line."""
    n = int(v["min_streak"])
    gain = f"{v['min_gain']:g}% or more" if v["max_gain"] >= 100 else f"{v['min_gain']:g}% to {v['max_gain']:g}%"
    out = [f"{v['take_profit']:g}% profit" if v.get("take_profit") else "",
           f"{v['stop_loss']:g}% {'rise' if side == 'short' else 'fall'}" if v["stop_loss"] else "",
           f"{int(v['exit_after_non_rises']) * 5} min without a {'fall' if side == 'short' else 'rise'}" if v.get("exit_after_non_rises") else "",
           f"any time after {span(v['count_from'])} once under {v['count_share']:g}% of its price moves were {'falls' if side == 'short' else 'rises'}" if v.get("count_from") else "",
           span(v["max_hold"]) if v.get("max_hold") else ""]
    checks = check_text(v, side)
    rise = f"a rise of {gain} within {span(v['rise_bars'])}" if v.get("rise_bars") else f"{n} rise{'s' if n != 1 else ''} in a row adding {gain}"
    return (f"{'short' if side == 'short' else 'buy'} after {rise}; "
            f"{'buy back' if side == 'short' else 'sell'} at " + " or ".join(x for x in out if x)
            + (f"; or {checks}" if checks and any(out) else checks))


def _ask(store, s, found, near, checks, now, in_force):
    """No rules passed: recommend the most promising ones, say which checks they failed, and ask.

    The question goes in s["choice"]. A new one is also logged as an "ask" event, which becomes a phone alert.
    """
    need, side = {k: s[k] for k in CHECKS}, s.get("side", "long")

    def option(k, row):
        vals = {x: row[x] for x in SPACE}
        low = dict(checks.get(k) or need)                   # relax only the checks these thresholds failed
        if row["train_trades"] >= need["min_trades"]:
            low["min_trades"] = need["min_trades"]
        if row["test_trades"] >= need["min_test_trades"]:
            low["min_test_trades"] = need["min_test_trades"]
        if (row["train_net_low_95_%"] or 0) > 0:
            low["require_significant"] = need["require_significant"]
        return {"key": k, "label": RELAX_LABELS.get(k), "checks": low, "vals": vals, "row": row,
                "rule": rule_text(vals, side), "failed": failed_checks(row, need)}

    options = []
    for k, row in found.items():
        if row and not any(o["vals"] == {x: row[x] for x in SPACE} for o in options):
            options.append(option(k, row))
    # the one to recommend: as few checks relaxed as possible, then the highest return a day
    options.sort(key=lambda o: (o["key"] == "both", -o["row"]["train_return_per_day_%"]))
    content = {"options": options, "near": option("near", near) if near and not options else None, "searched_at": _iso(now)}
    old, keep = s.get("choice"), s["no_edge_action"] == "keep"
    if old and (old.get("deadline") or not in_force or keep):   # the same question: newer options, same deadline, no second alert
        s["choice"] = _py({**old, **content, **({"deadline": None} if keep else {})})
        return
    deadline = _iso(now + pd.Timedelta(hours=float(s["choice_wait_hours"]))) if in_force and not keep else None
    s["choice"] = _py({"id": _iso(now), "asked_at": _iso(now), "deadline": deadline, "done_n": 0, **content})
    act = "shorting" if side == "short" else "buying"
    best = options[0] if options else content["near"]
    if best:
        why = failed_short(best["row"], need)
        body = f"The best averaged {best['row']['train_net_%']:+.2f}% a trade but failed: {', '.join(why)}. "
        body += (f"Relax {'that' if len(why) == 1 else 'those'}? " if options else "" if keep and in_force else "I wouldn't relax that. ")
    else:
        body = "" if keep and in_force else "Nothing came close, so there is nothing to relax. "
    if keep and in_force:
        body += "The current rules carry on unless you do." if options else "There is nothing safe to switch to, so the current rules carry on."
    else:
        body += f"Choose by {_clock(deadline)} or new {act} stops." if in_force else f"It isn't {act} for now."
    title = ("Shorting: no" if side == "short" else "No") + " rules passed the safety checks"
    store.add_event("ask", {"id": s["choice"]["id"], "deadline": deadline, "title": title, "body": body,
                            "options": [o["key"] for o in options]}, now)


def choose(store, key, now=None):
    """Answer the open question: an option's key, "keep" (until the next search) or "aside". Applied on the next run.

    Kept as an event, so a run in progress can't overwrite it. It carries the option as it was shown.
    """
    c = (store.get_settings() or {}).get("choice")
    if not c:
        return None
    opt = next((o for o in c["options"] if o["key"] == key), None)
    if opt is None and key not in ("keep", "aside"):
        raise ValueError(f"unknown option: {key}")
    pick = {"id": c["id"], "key": key, "option": opt}
    store.add_event("choice", pick, now)
    return pick


def pending_pick(store, s):
    """Your answer, if it has not been applied yet."""
    c, e = s.get("choice"), store.last_event("choice")
    return e if c and e and e["payload"]["id"] == c["id"] and e["n"] > int(c.get("done_n") or 0) else None


def restore_checks(store):
    """Put the safety checks back as they were before they were relaxed. Used from the next search."""
    s = store.get_settings()
    if s.get("strict_checks"):
        s.update(**s["strict_checks"], strict_checks=None)
        store.put_settings(s)
        store.add_event("checks_restored", {k: s[k] for k in CHECKS})
    return s


def _aside(store, s, now):
    """Stand aside. The options stay open, so the checks can still be relaxed later."""
    _set_params(store, now, None, [], "aside")
    s["choice"] = {**s["choice"], "deadline": None}
    if s.get("last_suggestion"):
        s["last_suggestion"] = {**s["last_suggestion"], "decision": "stand_aside"}


def _apply_pick(store, s, pick, now):
    key, opt = pick["payload"]["key"], pick["payload"].get("option")
    if key == "keep":
        s["choice"] = None
    elif key == "aside":
        s["choice"]["done_n"] = pick["n"]
        if (active_payload(store.events()) or {}).get("params"):
            _aside(store, s, now)
    else:
        if not s.get("strict_checks"):
            s["strict_checks"] = {k: s[k] for k in CHECKS}
        s.update(**opt["checks"])
        s["blend"] = blend_update(None, opt["vals"]) if s.get("blend_on", True) and set(SPACE) <= set(opt["vals"]) else None     # the weighting starts again from these
        params = Params.from_dict({**_base_params(s).to_dict(), **opt["vals"], "max_reserve": 0.0})
        _set_params(store, now, params, s["universe"], "relaxed", relaxed=key, peak_coins=opt["row"]["peak_coins"])
        if not s["slots"] and not s["slots_resolved"]:
            s["slots_resolved"] = max(1, math.ceil(opt["row"]["peak_coins"] * (1 + s["slots_margin_pct"] / 100)))
        s["choice"] = None
        if s.get("last_suggestion"):
            s["last_suggestion"] = {**s["last_suggestion"], "decision": "relaxed"}
    store.put_settings(s)


def waits(s):
    """The waits before opening a coin again after it went the wrong way or lost a lot, as thresholds."""
    bars = {k: math.ceil(float(s.get(k + "_min") or 0) / 5) for k in ("stop_wait", "big_loss_wait", "twice_within", "twice_wait")}
    return {**bars, "big_loss": float(s.get("big_loss_pct") or 0)}


def _base_params(s):
    return Params(**CHECKS_ONLY, entry_delay=int(s["entry_delay"]), fee_pct=float(s["fee_pct"]), default_spread_pct=float(s["default_spread_pct"]),
                  side=s.get("side", "long"), borrow_pct=float(s.get("borrow_pct", 0.0)),
                  **waits(s))


# ------------------------------------------------- the most coins held at once, and the stake
PEAK_SNOOZE_HOURS = 24


def choose_peak(store, to, now=None):
    """Set the most coins held at once, or answer the open question. to=None keeps it. Applied on the next run.

    Kept as an event, so a run in progress can't overwrite it.
    """
    if to is not None and not 1 <= int(to) <= 1000:
        raise ValueError("choose between 1 and 1000 coins")
    q = (store.get_settings() or {}).get("peak_ask")
    pick = {"id": q["id"] if q else None, "to": None if to is None else int(to)}
    store.add_event("peak_choice", pick, now)
    return pick


def pending_peak(store, s):
    """Your latest answer or change, if it has not been applied yet."""
    e = store.last_event("peak_choice")
    return e if e and e["n"] > int(s.get("peak_done_n") or 0) else None


def _apply_peak(store, s, acct, now, log):
    """Bring the account's places up to date with your answer. Saves the settings if they change."""
    if acct is not None and "peak_held" not in acct:      # a run from before peaks were counted: set its places to its peak
        eq = store.equity(int(s["run_id"]))
        peak = max(int(eq["open_positions"].max()) if len(eq) else 0, len(acct["open"]))
        acct["peak_held"], was = peak, acct["slots"]
        if 1 <= peak < was:
            set_places(acct, peak)
            store.add_event("peak_set", {"from": was, "to": peak}, now)
            log(f"most coins held at once: {was} to {peak}")
        elif acct.get("blocked") and peak >= was:
            acct["turned_away"] = {"ts": acct["last_ts"], "coins": [], "want": was + 1}
        s["slots"] = acct["slots"]
        store.put_settings(s)
    e = pending_peak(store, s)
    if e:
        to, was = e["payload"]["to"], int(s["slots"] or s["slots_resolved"] or 0)
        s.update(peak_done_n=e["n"], peak_ask=None,
                 peak_snooze=_iso(now + pd.Timedelta(hours=PEAK_SNOOZE_HOURS)) if to is None else None)
        if to is not None and to != was:
            s["slots"] = to
            store.add_event("peak_set", {"from": was, "to": to}, now)
            log(f"most coins held at once: {was} to {to}")
        store.put_settings(s)
        if acct is not None:
            acct["turned_away"] = None
    slots = int(s["slots"] or s["slots_resolved"] or 0)
    if acct is not None and slots >= 1:
        set_places(acct, slots)
    return slots


def _ask_peak(store, s, acct, now):
    """Every place was full and another coin qualified: ask whether to raise the peak. Nothing changes without an answer."""
    t, q = acct.get("turned_away"), s.get("peak_ask")
    if not t or s["status"] != "running" or pending_peak(store, s):
        return False
    if q and q["want"] >= t["want"]:
        return False
    if not q and s.get("peak_snooze") and pd.Timestamp(t["ts"]) < pd.Timestamp(s["peak_snooze"]):
        return False
    slots, want, reserve = acct["slots"], t["want"], acct["reserve"]
    opts = sorted({min(want, math.ceil(slots * 1.25)), want})       # a modest rise, and room for every coin turned away
    s["peak_ask"] = {"id": q["id"] if q else _iso(now), "at": t["ts"], "coins": t["coins"], "want": want, "slots": slots,
                     "options": [{"to": n, "stake": reserve / n} for n in opts]}
    store.put_settings(s)
    if q:                                                 # the same question with a higher number: no second alert
        return True
    short = s.get("side") == "short"
    store.add_event("peak_ask", {
        "id": s["peak_ask"]["id"], "title": ("Shorting: all" if short else "All") + f" {slots} places are full",
        "body": f"Another coin qualified but there was no room. Raise the peak to {opts[0]}? "
                f"Each new stake would go from £{reserve / slots:.2f} to £{reserve / opts[0]:.2f}. It stays at {slots} unless you say yes."}, now)
    return True


COPIED = ("borrow_pct", "stop_wait_min", "big_loss_pct", "big_loss_wait_min", "twice_within_min", "twice_wait_min",
          "entry_delay", "fee_pct", "default_spread_pct")


def update_settings(store, **kv):
    s = store.get_settings()
    new = {k: v for k, v in kv.items() if k in DEFAULTS}
    if (s.get("side") == "short" and s["status"] == "running" and s["lock_params"] and s["manual_params"]
            and any(k in new and new[k] != s.get(k) for k in COPIED)):
        s["manual_pending"] = True                 # locked thresholds carry a copy of these, so write them out again
    s.update(new)
    store.put_settings(s)
    return s


# ------------------------------------------------------------------------ re-tune
def _retune(store, s, close, spreads, now, suggest_only=False):
    close = _min_price_filter(close, s["min_price"])
    coins = _universe(close, {**s, "min_price": 0.0})        # close is already filtered by minimum price above
    if not coins:                                             # nothing left to follow: say so instead of searching an empty set
        s.update(last_retune_at=_iso(now), force_retune=False, universe=[],
                 last_suggestion=_py({"vals": None, "row": None, "decision": "no_coins_to_follow", "at": _iso(now)}))
        store.put_settings(s)
        store.add_event("retune", {"decision": "no_coins_to_follow", "tested": 0, "eligible": 0, "recommended": None,
                                   "recommended_row": None, "current_score": None, "coins": 0, "bars": len(close)}, now)
        return "no_coins_to_follow"
    split_i = int(len(close) * s["train_share"] / 100)
    slots = int(s["slots"] or s["slots_resolved"] or 0)
    if s.get("objective") != OBJECTIVE:           # recommendations from an older kind of search don't carry over
        s["blend"], s["objective"] = None, OBJECTIVE
    base = _base_params(s)
    ask = not suggest_only and bool(s.get("ask_first", True))
    checks = relaxations(s) if ask else {}
    res = optimise(close, spreads, coins, base, split_i, n_random=int(s["effort"]), min_trades=int(s["min_trades"]),
                   require_positive=bool(s["require_positive"]), require_significant=bool(s["require_significant"]),
                   min_test_trades=int(s["min_test_trades"]), slots=slots, relaxed=checks)
    rows = res["rows"]
    good = rows[rows["holds_up"]] if len(rows) else rows
    rec = None if good.empty else _py(good.iloc[0].to_dict())
    sched = build_schedule(store.rules_since(now))
    cur = sched[-1][1] if sched else None
    cur_score = None
    if cur is not None:
        sc = score_params(close, spreads, coins, cur, split_i, int(s["min_trades"]), bool(s["require_positive"]),
                          bool(s["require_significant"]), slots=slots)
        cur_score = sc["score"]

    decision, vals = "kept", None
    if rec is None:
        decision = "no_recommendation"
        if ask:
            _ask(store, s, _py(res["relaxed"]), _py(res["near"]), checks, now, cur is not None)
            if cur is not None:
                decision = "asking" if s["no_edge_action"] == "stand_aside" else "kept_none_passed"
        elif not suggest_only and cur is not None and s["no_edge_action"] == "keep":
            decision = "kept_none_passed"
        elif not suggest_only and cur is not None and s["no_edge_action"] == "stand_aside":
            _set_params(store, now, None, [], "aside")
            decision = "stand_aside"
    else:
        s["choice"] = None                        # rules pass again, so there is nothing left to ask
        vals = {k: rec[k] for k in SPACE}
        if s.get("blend_on", True) and not suggest_only:
            # every valid recommendation counts: n goes up and the blend moves by 1/(n+1)
            state = blend_update(s.get("blend"), vals, int(s.get("blend_max_n", 30) or 0))
            bvals = blend_params(state)
            s["blend"] = state
            same = cur is not None and all(getattr(cur, k) == bvals[k] for k in SPACE)
            bp = Params.from_dict({**base.to_dict(), **bvals, "max_reserve": 0.0})
            sc = score_params(close, spreads, coins, bp, split_i, int(s["min_trades"]), bool(s["require_positive"]),
                              bool(s["require_significant"]), slots=slots)
            if same:
                decision = "kept_same"
            elif sc["score"] is None:
                decision = "blend_not_viable"          # the blend itself fails the safeguards on this data: keep what is running
            else:
                _set_params(store, now, bp, coins, "auto", train_return_per_day=sc["score"],
                            test_net_pct=sc["test"].get("mean"), peak_coins=rec["peak_coins"],
                            blended=True, blend_n=state["n"], blend_count=state["count"], raw_recommendation=vals)
                decision = "adopted"
                if not s["slots"] and not s["slots_resolved"]:
                    s["slots_resolved"] = max(1, math.ceil(rec["peak_coins"] * (1 + s["slots_margin_pct"] / 100)))
            vals = {**vals, "_blended": bvals, "_n": state["n"], "_count": state["count"]}
        else:
            same = cur is not None and all(getattr(cur, k) == vals[k] for k in SPACE)
            improvement = rec["train_return_per_day_%"] - (cur_score if cur_score is not None else -1e9)
            if suggest_only:
                decision = "suggestion_only"
            elif same:
                decision = "kept_same"
            elif cur is None or cur_score is None or improvement >= s["min_improvement_day"]:
                params = Params.from_dict({**base.to_dict(), **vals, "max_reserve": 0.0})
                _set_params(store, now, params, coins, "auto", train_return_per_day=rec["train_return_per_day_%"],
                            test_net_pct=rec["test_net_%"], peak_coins=rec["peak_coins"])
                decision = "adopted"
                if not s["slots"] and not s["slots_resolved"]:
                    s["slots_resolved"] = max(1, math.ceil(rec["peak_coins"] * (1 + s["slots_margin_pct"] / 100)))
            else:
                decision = "kept_current_close_enough"
    s.update(last_retune_at=_iso(now), force_retune=False, universe=coins,
             last_suggestion=_py({"vals": vals, "row": rec, "decision": decision, "at": _iso(now)}))
    store.put_settings(s)
    store.add_event("retune", {"decision": decision, "tested": res["tested"], "eligible": res["eligible"],
                               "recommended": vals, "recommended_row": rec, "current_score": cur_score, "coins": len(coins),
                               "bars": len(close)}, now)
    return decision


# --------------------------------------------------------------------------- step
def manual_params(s):
    """Your own thresholds, with the direction and costs taken from the settings when shorting."""
    p = Params.from_dict(s["manual_params"])
    p.rise_bars = min(int(p.rise_bars), MAX_RISE_BARS)
    if s.get("side") == "short":
        p = replace(p, side="short", borrow_pct=float(s["borrow_pct"]), **waits(s))
        p.entry_delay, p.fee_pct, p.default_spread_pct = int(s["entry_delay"]), float(s["fee_pct"]), float(s["default_spread_pct"])
        if not p.stop_loss:                  # a short is never held without one
            p.stop_loss = SHORT_PARAMS["stop_loss"]
    return p


def step(store, load_close, load_spreads, now=None, force_retune=False, log=print, load_universe=None):
    """One automatic update. Safe to call as often as you like.

    load_universe(settings) finds the coins to follow without reading every price. When it is given,
    the shorting copy's locked thresholds also get a fresh list of coins every retune_every_hours.
    """
    now, s = _utc(now), store.get_settings()
    if s is None:
        return {"state": "not_configured"}
    if s["status"] == "stopped":
        return {"state": "stopped"}
    acct = store.get_account()
    if s["status"] == "aborted" and acct and acct.get("aborted") and not acct["open"]:
        return {"state": "aborted"}                                   # nothing left to do

    out = {"state": s["status"], "decision": None}
    close_full = None

    def load_full():
        """All stored prices, for the coins that could pass the filters."""
        if load_universe is None:
            return load_close()
        # a little wider than the real filters, which are then applied to the prices themselves
        near = load_universe({**s, "min_price": 0.0, "low": s["low"] / 2, "high": s["high"] * 2,
                              "max_flat": s["max_flat"] + 3, "follow_mode": "all"})
        return load_close(coins=set(near) | set(BTC_PAIRS))

    running = s["status"] == "running"
    if running and s.get("choice"):
        pick = pending_pick(store, s)
        if pick:
            _apply_pick(store, s, pick, now)
            log(f"your choice: {pick['payload']['key']}")
    last = s.get("last_retune_at")
    overdue = last is None or (now - pd.Timestamp(last)).total_seconds() / 3600 >= s["retune_every_hours"]
    due = running and not s["lock_params"] and (force_retune or s["force_retune"] or overdue or s.get("objective") != OBJECTIVE)

    # Locked thresholds carry over a restart: apply them if this run has had no rules yet.
    # (start_short already asks for that itself.)
    short = s.get("side") == "short"
    if running and not short and s["lock_params"] and s["manual_params"] and not s["manual_pending"]:
        s["manual_pending"] = not store.run_has_rules()

    if s["manual_pending"] and s["manual_params"] and s["status"] != "aborted":
        if short and load_universe is not None:
            coins = load_universe(s)
            s["universe_at"], s["universe_min_volume"] = _iso(now), s["min_volume"]
        else:
            close_full = load_full()
            coins = s["universe"] or _universe(close_full, s)
        _set_params(store, now, manual_params(s), coins, "manual")
        s["manual_pending"], s["universe"] = False, list(coins)
        if not s["slots"] and not s["slots_resolved"]:
            s["slots_resolved"] = max(1, math.ceil(max(4, len(coins) // 4)))
        store.put_settings(s)
    elif short and load_universe is not None and running and s["lock_params"] and s["manual_params"]:
        at = s.get("universe_at")
        if (at is None or s.get("universe_min_volume") != s["min_volume"]
                or (now - pd.Timestamp(at)).total_seconds() / 3600 >= s["retune_every_hours"]):
            coins = load_universe(s)
            if set(coins) != set(s["universe"]):
                _set_params(store, now, manual_params(s), coins, "manual")
            s.update(universe=list(coins), universe_at=_iso(now), universe_min_volume=s["min_volume"])
            store.put_settings(s)
    if due or (running and s["lock_params"] and force_retune):
        close_full = close_full if close_full is not None else load_full()
        if close_full is not None and len(close_full):
            out["decision"] = _retune(store, s, close_full, load_spreads(), now, suggest_only=bool(s["lock_params"]))
            s = store.get_settings()
            log(f"re-tune: {out['decision']}")
    waiting = (s.get("choice") or {}).get("deadline")
    if waiting and s["no_edge_action"] == "keep":                     # asked before the default became keeping the rules
        s["choice"]["deadline"] = waiting = None
        store.put_settings(s)
    if running and waiting and now >= pd.Timestamp(waiting):
        if pending_pick(store, s) is None:                            # an answer given during this run is applied on the next one
            _aside(store, s, now)
            store.put_settings(s)
            log("no answer in time: standing aside")

    acct = store.get_account()
    slots = _apply_peak(store, s, acct, now, log)
    sched = build_schedule(store.rules_since(pd.Timestamp((acct and acct["last_ts"]) or s["started_at"])))
    if acct is None and slots >= 1 and any(p is not None for _, p, _ in sched):
        acct = new_account(s["reserve"], slots, s["started_at"])
    if acct is None:
        out["state"] = s["status"]
        return out

    if "losses" not in acct or any(len(x) < 3 for x in acct["losses"].values()):   # an account from before these were noted
        acct["losses"] = {}
        for r in store.trades(int(s["run_id"])).sort_values("exit_ts").itertuples():
            if r.net_pct < 0:
                note_loss(acct["losses"], r.coin, r.exit_ts, float(r.net_pct))

    # Read only what this update can use: coins held, coins that could be bought on the new bars,
    # and the Bitcoin prices that give the exchange rates, with enough earlier bars to measure a run of rises.
    after = pd.Timestamp(acct["last_ts"] or acct["start_ts"])
    held = {o["coin"] for o in acct["open"]}
    buyable = set()
    if not (acct.get("buy_stopped") or acct.get("aborted")):
        for k, (_, p, universe) in enumerate(sched):
            if p is not None and (k + 1 == len(sched) or sched[k + 1][0] > after):
                buyable.update(universe)
    need = held | buyable | set(BTC_PAIRS)
    close = close_full
    if close is None:
        close = load_close(since=after - pd.Timedelta(hours=HISTORY_HOURS), coins=need, seed=held)
    elif load_universe is not None and need - set(close.columns):
        close = load_close(coins=need)
    if close is None or not len(close):
        return out
    if acct["last_ts"] and pd.Timestamp(acct["last_ts"]) < close.index[0] - pd.Timedelta(minutes=5):
        store.add_event("data_gap", {"from": acct["last_ts"], "to": close.index[0].isoformat()}, now)
    stop_pct, stop_basis, sell_pct, sell_basis = abort_rules(s)
    acct2, trades, points = advance_account(
        acct, close, load_spreads(held | buyable), sched, sell_pct, sell_basis, "close_all",
        forced_abort_ts=s["abort_ts"], stop_buy_pct=stop_pct, stop_buy_basis=stop_basis,
        close_asked=store.close_requests() if held else None,
    )
    run = int(s["run_id"])
    store.add_trades(run, trades)
    store.add_equity(run, points)
    store.put_account(acct2)                                          # commit last, so a crash just repeats safely
    bs = acct2.get("buy_stopped")
    if bs and not acct.get("buy_stopped") and s["status"] in ("running", "paused"):
        s.update(status="buying_stopped", buy_stop_ts=bs["ts"], buy_stop_reason=bs["reason"])
        store.put_settings(s)
        store.add_event("buy_stop", {"reason": bs["reason"], "equity": bs["equity"], "floor": bs["floor"]}, now)
        log(f"STOP BUYING: {bs['reason']}")
    if acct2["aborted"] and s["status"] != "aborted":
        s.update(status="aborted", abort_ts=acct2["aborted"]["ts"], abort_reason=acct2["aborted"]["reason"])
        store.put_settings(s)
        store.add_event("abort", {"reason": acct2["aborted"]["reason"], "equity": acct2["aborted"]["equity"],
                                  "floor": acct2["aborted"]["floor"], "manual": False}, now)
        log(f"ABORT: {acct2['aborted']['reason']}")
    if _ask_peak(store, s, acct2, now):
        log(f"every place is full: asking about raising the peak to {s['peak_ask']['want']}")
    out.update(state=s["status"], new_trades=len(trades), equity=points[-1][1] if points else None)
    return out


def main():
    from sqlalchemy import create_engine
    engine = create_engine(os.environ["DATABASE_URL"])
    load_close, load_spreads = sql_loaders(engine)
    print(step(SqlAutoStore(engine), load_close, load_spreads))


if __name__ == "__main__":
    main()
