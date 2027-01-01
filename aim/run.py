"""
One update of the AIM shorting paper account. Started by .github/workflows/aim.yml during London market hours.

  python aim/run.py            needs DATABASE_URL and the objects in supabase/aim.sql
"""
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from engine import Rules, advance, likely_spread, net_return, new_account
from yahoo import fetch, grid, pounds

HERE = Path(__file__).parent
RESERVE = 100.0
STOP_SHORTING_AT, CLOSE_ALL_AT = 0.6, 0.4       # shares of the starting reserve, as in the crypto app
DEFAULT = json.loads((HERE / "rules.json").read_text())


def iso(t):
    return datetime.fromtimestamp(int(t), timezone.utc).isoformat()


def share_list():
    with open(HERE / "tickers.csv", newline="") as f:
        return {r["ticker"]: r["name"] for r in csv.DictReader(f)}


def watchlist(names, rules, log=print):
    """Once a day: shares whose average turnover over the last month is high enough, with that turnover in pounds."""
    out = {}
    for k, (ts, c, v, meta) in fetch(list(names), "1d", "1mo", log=log).items():
        if (meta.get("regularMarketTime") or 0) < time.time() - 7 * 86400:
            continue                                         # suspended or no longer on AIM
        today = ts // 86400 == int(time.time()) // 86400
        c, v = c[~today], v[~today]
        if len(c) >= 10:
            t = float(np.mean(c * v) * pounds(meta))
            if t >= rules.min_turnover:
                out[k] = round(t)
    return out


def points(ts, close, a, b, most=60):
    at = np.flatnonzero((ts >= a) & (ts <= b) & np.isfinite(close))
    if len(at) > most:
        at = at[np.unique(np.linspace(0, len(at) - 1, most).round().astype(int))]
    return [[int(ts[i]), round(float(close[i]), 6)] for i in at]


def update(state, requests, names, data, watch, now):
    """Pure part: returns (settings, account, closed trades, account values)."""
    s, acct = state.get("settings") or {}, state.get("account")
    for action, arg in requests:
        if action == "restart":
            s, acct = {"run": s.get("run", 0), "reserve": float(arg)}, None
        elif action == "pause" and s.get("status") == "running":
            s["status"] = "paused"
        elif action == "resume" and s.get("status") in ("paused", "stopped shorting"):
            s["status"], s["stopped_why"] = "running", None
            s["ignore_floor"] = True                       # resumed by hand below the limit
    if acct is None:
        s.update(run=s.get("run", 0) + 1, status="running", stopped_why=None, started_at=iso(now), ignore_floor=False,
                 reserve=s.get("reserve", RESERVE), rules=DEFAULT)
        acct = {**new_account(s["reserve"]), "last_ts": None}
    rules = Rules.of(s["rules"])
    tickers, ts, day, bar, close, _ = grid(data)
    closed_bar = ts + 300 <= now                            # never act on a bar that is still forming
    ts, day, bar, close = ts[closed_bar], day[closed_bar], bar[closed_bar], close[closed_bar]
    if acct["last_ts"] is None and len(ts):
        acct["last_ts"] = int(ts[-1])                       # a new account starts from now, not from old prices
    for action, arg in requests:
        if action == "close" and any(p["ticker"] == arg for p in acct["open"]):
            acct["closing"][arg] = "manual close"
    turnover = np.array([watch.get(k, 0) for k in tickers], float)
    spreads = likely_spread(turnover)
    done, curve = advance(acct, tickers, ts, day, bar, close, turnover, spreads, rules, entries=s["status"] == "running")
    col = {k: i for i, k in enumerate(tickers)}
    for d in done:
        d.update(name=names.get(d["ticker"], ""), path=points(ts, close[:, col[d["ticker"]]], d["entry_ts"], d["exit_ts"]))
    for p in acct["open"]:
        p["name"] = names.get(p["ticker"], "")
        if p["ticker"] in col:
            x = close[:, col[p["ticker"]]]
            p["path"] = points(ts, x, p["entry_ts"], ts[-1])
            p["now_px"] = float(x[-1])
            p["now_net"] = float(100 * net_return(p["entry_px"], x[-1], p["spread"], int(day[-1]) - p["day"], rules))
        p["closing"] = acct["closing"].get(p["ticker"])
    worth = curve[-1][1] if curve else None
    if worth is not None and not s.get("ignore_floor"):
        if worth <= CLOSE_ALL_AT * s["reserve"] and s["status"] != "stopped":
            s.update(status="stopped", stopped_why=f"The account fell to £{worth:.2f}")
            acct["closing"].update({p["ticker"]: "account limit" for p in acct["open"]})
            acct["pending"] = []
        elif worth <= STOP_SHORTING_AT * s["reserve"] and s["status"] == "running":
            s.update(status="stopped shorting", stopped_why=f"The account fell to £{worth:.2f}")
    s.update(checked_at=iso(now), latest_data=iso(ts[-1]) if len(ts) else s.get("latest_data"), watched=len(watch))
    return s, acct, done, curve


def main():
    from sqlalchemy import create_engine, text
    db, now = create_engine(os.environ["DATABASE_URL"]), int(time.time())
    with db.connect() as c:
        state = dict(c.execute(text("select key, value from aim_state")).all())
        reqs = c.execute(text("select n, action, arg from aim_requests where done_at is null order by n")).all()
    names, today = share_list(), datetime.now(timezone.utc).date().isoformat()
    rules = Rules.of((state.get("settings") or {}).get("rules") or DEFAULT)
    wl = state.get("watch") or {}
    if wl.get("day") != today or wl.get("min") != rules.min_turnover:
        found = watchlist(names, rules)
        if len(found) < 20 and wl.get("shares"):             # a bad download must not empty the list
            print(f"only {len(found)} shares found, keeping yesterday's list")
            found = wl["shares"]
        wl = {"day": today, "min": rules.min_turnover, "shares": found}
    held = [p["ticker"] for p in (state.get("account") or {}).get("open", [])]
    data = fetch(sorted(set(wl["shares"]) | set(held)))
    if not data:
        raise SystemExit("No prices were returned")
    s, acct, done, curve = update(state, [(a, b) for _, a, b in reqs], names, data, wl["shares"], now)
    put = text("insert into aim_state values (:k, cast(:v as jsonb)) on conflict (key) do update set value = excluded.value")
    with db.begin() as c:                                    # all or nothing, so a crash just repeats safely
        for k, v in (("settings", s), ("account", acct), ("watch", wl)):
            c.execute(put, {"k": k, "v": json.dumps(v)})
        for d in done:
            c.execute(text("insert into aim_trades values (:r, :t, :a, :b, :n, :p, :w, cast(:d as jsonb)) on conflict do nothing"),
                      {"r": s["run"], "t": d["ticker"], "a": iso(d["entry_ts"]), "b": iso(d["exit_ts"]), "n": d["net_pct"],
                       "p": d["pnl_gbp"], "w": d["reason"], "d": json.dumps(d)})
        if curve:
            c.execute(text("insert into aim_equity values (:r, :t, :e, :o) on conflict (run, ts) do update set equity = excluded.equity, open_count = excluded.open_count"),
                      [{"r": s["run"], "t": iso(t), "e": e, "o": o} for t, e, o in curve])
        if reqs:
            c.execute(text("update aim_requests set done_at = now() where n = any(:n)"), {"n": [r[0] for r in reqs]})
    print(f"{s['status']}: {len(data)} shares, {len(curve)} new bars, {len(done)} closed, {len(acct['open'])} open")


if __name__ == "__main__":
    main()
