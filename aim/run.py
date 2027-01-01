"""
One update of the two AIM paper accounts, buying ("long") and shorting ("short"). Started by .github/workflows/aim.yml during London market hours.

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
STOP_OPENING_AT, CLOSE_ALL_AT = 0.6, 0.4       # shares of the starting reserve, as in the crypto app
SIDES = ("long", "short")
GONE_DAYS = 12                                   # longer than any run of bank holidays
DEFAULT = json.loads((HERE / "rules.json").read_text())


def iso(t):
    return datetime.fromtimestamp(int(t), timezone.utc).isoformat()


def share_list():
    with open(HERE / "tickers.csv", newline="") as f:
        return {r["ticker"]: r["name"] for r in csv.DictReader(f)}


def watchlist(names, least, log=print):
    """Once a day: shares whose average turnover over the last month is high enough, with that turnover in pounds."""
    out = {}
    for k, (ts, c, v, meta) in fetch(list(names), "1d", "1mo", log=log).items():
        if (meta.get("regularMarketTime") or 0) < time.time() - 7 * 86400:
            continue                                         # suspended or no longer on AIM
        today = ts // 86400 == int(time.time()) // 86400
        c, v = c[~today], v[~today]
        if len(c) >= 10:
            t = float(np.mean(c * v) * pounds(meta))
            if t >= least:
                out[k] = round(t)
    return out


def points(ts, close, a, b, most=60):
    at = np.flatnonzero((ts >= a) & (ts <= b) & np.isfinite(close))
    if len(at) > most:
        at = at[np.unique(np.linspace(0, len(at) - 1, most).round().astype(int))]
    return [[int(ts[i]), round(float(close[i]), 6)] for i in at]


def join(old, new, most=160):
    """Add newer prices to a position's price path, which outlives the few days Yahoo is asked for. Halved when it gets long."""
    out = old + [x for x in new if not old or x[0] > old[-1][0]]
    while len(out) > most:
        out = out[:1] + out[1:-1:2] + out[-1:]
    return out


def update(state, requests, names, data, watch, now, side="short"):
    """Pure part, for one account: returns (settings, account, closed trades, account values, events)."""
    s, acct, events = state.get(f"{side}_settings") or {}, state.get(f"{side}_account"), []
    for action, arg in requests:
        if action == "restart":
            s, acct = {"run": s.get("run", 0), "reserve": float(arg)}, None
        elif action == "pause" and s.get("status") == "running":
            s["status"] = "paused"
            events.append(("pause", None))
        elif action == "resume" and s.get("status") in ("paused", "no new trades"):
            s["status"], s["stopped_why"] = "running", None
            s["ignore_floor"] = True                       # resumed by hand below the limit
            events.append(("resume", None))
    if acct is None:
        s.update(run=s.get("run", 0) + 1, status="running", stopped_why=None, started_at=iso(now), ignore_floor=False,
                 reserve=s.get("reserve", RESERVE), rules=DEFAULT[side], rules_since=iso(now))
        acct = {**new_account(s["reserve"]), "last_ts": None}
        events.append(("start", f"{s['reserve']:g}"))   # the page reads the reserve from here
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
    col = {k: i for i, k in enumerate(tickers)}
    paths = {p["ticker"]: p.pop("path", []) for p in acct["open"]}
    done, curve = advance(acct, tickers, ts, day, bar, close, turnover, likely_spread(turnover), rules, entries=s["status"] == "running")
    for p in [x for x in acct["open"] if now - x["last"] > GONE_DAYS * 86400]:     # suspended or left AIM: count it at its last price
        net = float(net_return(p["entry_px"], p["prev"], p["spread"], int((p["last"] - p["entry_ts"]) // 86400), rules))
        acct["open"].remove(p)
        acct["closing"].pop(p["ticker"], None)
        acct["realised"] += p["stake"] * net
        done.append({"ticker": p["ticker"], "entry_ts": p["entry_ts"], "exit_ts": p["last"], "entry_px": p["entry_px"], "exit_px": p["prev"],
                     "net_pct": net * 100, "pnl_gbp": p["stake"] * net, "stake": p["stake"], "reason": "no prices", "spread_pct": p["spread"] * 100,
                     "gain_pct": p["gain"], "nights": 0, "bars": p["bars"], "rules": rules.to_dict()})
    for d in done:
        new = points(ts, close[:, col[d["ticker"]]], d["entry_ts"], d["exit_ts"]) if d["ticker"] in col else []
        d.update(name=names.get(d["ticker"], ""), path=join(paths.get(d["ticker"], []), new))
    for p in acct["open"]:
        p["name"] = names.get(p["ticker"], "")
        old = [x for x in paths.get(p["ticker"], []) if x[0] >= p["entry_ts"]]
        p["path"] = old
        if p["ticker"] in col:
            x = close[:, col[p["ticker"]]]
            p["path"] = join(old, points(ts, x, p["entry_ts"], ts[-1]))
            p["now_px"], p["now_ts"] = float(x[-1]), int(p["last"])
            p["now_net"] = float(100 * net_return(p["entry_px"], x[-1], p["spread"], int(day[-1]) - p["day"], rules))
        p["closing"] = acct["closing"].get(p["ticker"])
    worth = curve[-1][1] if curve else None
    s["most_open"] = max([s.get("most_open") or 0] + [c[2] for c in curve])
    if worth is not None and not s.get("ignore_floor"):
        if worth <= CLOSE_ALL_AT * s["reserve"] and s["status"] != "stopped":
            s.update(status="stopped", stopped_why=f"The account fell to £{worth:.2f}")
            acct["closing"].update({p["ticker"]: "account limit" for p in acct["open"]})
            acct["pending"] = []
            events.append(("abort", s["stopped_why"]))
        elif worth <= STOP_OPENING_AT * s["reserve"] and s["status"] == "running":
            s.update(status="no new trades", stopped_why=f"The account fell to £{worth:.2f}")
            events.append(("buy_stop", s["stopped_why"]))
    s.update(checked_at=iso(now), latest_data=iso(ts[-1]) if len(ts) else s.get("latest_data"), watched=len(watch))
    return s, acct, done, curve, events


def main():
    from sqlalchemy import create_engine, text
    db, now = create_engine(os.environ["DATABASE_URL"]), int(time.time())
    with db.connect() as c:
        state = dict(c.execute(text("select key, value from aim_state")).all())
        reqs = c.execute(text("select n, side, action, arg from aim_book_requests where done_at is null order by n")).all()
    names, today = share_list(), datetime.now(timezone.utc).date().isoformat()
    least = min(Rules.of((state.get(f"{x}_settings") or {}).get("rules") or DEFAULT[x]).min_turnover for x in SIDES)
    wl = state.get("watch") or {}
    if wl.get("day") != today or wl.get("min") != least:
        found = watchlist(names, least)
        if len(found) < 10 and wl.get("shares"):             # a bad download must not empty the list
            print(f"only {len(found)} shares found, keeping yesterday's list")
            found = wl["shares"]
        wl = {"day": today, "min": least, "shares": found}
    held = [p["ticker"] for x in SIDES for p in (state.get(f"{x}_account") or {}).get("open", [])]
    data = fetch(sorted(set(wl["shares"]) | set(held)))
    if not data:
        raise SystemExit("No prices were returned")
    put = text("insert into aim_state values (:k, cast(:v as jsonb)) on conflict (key) do update set value = excluded.value")
    with db.begin() as c:                                    # all or nothing, so a crash just repeats safely
        c.execute(put, {"k": "watch", "v": json.dumps(wl)})
        for side in SIDES:
            s, acct, done, curve, events = update(state, [(a, b) for _, x, a, b in reqs if x == side], names, data, wl["shares"], now, side)
            c.execute(put, {"k": f"{side}_settings", "v": json.dumps(s)})
            c.execute(put, {"k": f"{side}_account", "v": json.dumps(acct)})
            for d in done:
                c.execute(text("insert into aim_book_trades (side, run, ticker, entry_ts, exit_ts, net_pct, pnl_gbp, reason, detail) "
                               "values (:s, :r, :t, :a, :b, :n, :p, :w, cast(:d as jsonb)) on conflict do nothing"),
                          {"s": side, "r": s["run"], "t": d["ticker"], "a": iso(d["entry_ts"]), "b": iso(d["exit_ts"]), "n": d["net_pct"],
                           "p": d["pnl_gbp"], "w": d["reason"], "d": json.dumps(d)})
            if curve:
                c.execute(text("insert into aim_book_values (side, run, ts, equity, open_count) values (:s, :r, :t, :e, :o) "
                               "on conflict (side, run, ts) do update set equity = excluded.equity, open_count = excluded.open_count"),
                          [{"s": side, "r": s["run"], "t": iso(t), "e": e, "o": o} for t, e, o in curve])
            for kind, reason in events:
                c.execute(text("insert into aim_events (side, run, ts, kind, reason) values (:s, :r, :t, :k, :w)"),
                          {"s": side, "r": s["run"], "t": iso(now), "k": kind, "w": reason})
            print(f"{side} {s['status']}: {len(data)} shares, {len(curve)} new bars, {len(done)} closed, {len(acct['open'])} open")
        if reqs:
            c.execute(text("update aim_book_requests set done_at = now() where n = any(:n)"), {"n": [r[0] for r in reqs]})


if __name__ == "__main__":
    main()
