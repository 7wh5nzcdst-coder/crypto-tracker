"""
Paper-trading engine for shorting AIM shares (pretend money only, no orders are ever placed).

Differences from the crypto engine, because shares aren't traded round the clock:
  * Time is counted in trading bars of 5 minutes (102 a day, 08:00 to 16:30 London). Nights and
    weekends don't count, but the jump in price across them does.
  * The spread is charged on every trade and is much wider than on crypto.
  * A daily borrowing charge applies to each night a short is held.

The back-test and the live app both call advance(), so they can't disagree about the rules.
"""
from dataclasses import asdict, dataclass, fields

import numpy as np

BAR_MIN, DAY_BARS = 5, 102


@dataclass
class Rules:
    rise_pct: float = 10.0        # short after a rise of at least this much ...
    rise_bars: int = 6            # ... within this many trading bars (the previous close counts as a bar)
    stop_pct: float = 15.0        # buy back if the price rises this much more
    count_from: int = 18          # from this many bars on, buy back once falls are under count_share of its moves
    count_share: float = 50.0
    max_hold: int = 72            # buy back after this many bars
    flat_at_close: bool = False   # never hold overnight
    last_entry_bar: int = 96      # no new shorts in the last half hour of the day
    wait_bars: int = 12           # wait before shorting the same share again after a bad close
    delay: int = 1                # bars between seeing a signal and the trade
    min_turnover: float = 50000   # average pounds traded a day, over earlier days only
    max_spread_pct: float = 5.0   # skip shares with a wider spread than this
    default_spread_pct: float = 3.0
    borrow_pct_year: float = 10.0
    places: int = 6

    def to_dict(self):
        return asdict(self)

    @classmethod
    def of(cls, d):
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in known})


def likely_spread(turnover):
    """
    Rough quoted spread (a fraction) from average pounds traded a day, as the free price feed has no bid and ask.
    Fitted by eye to 19 real quotes: about 10% at 100,000 a day, 3% at 1 million and 1% at 10 million.
    """
    return np.clip(0.10 * (np.maximum(turnover, 1) / 1e5) ** -0.5, 0.005, 0.60)


def net_return(entry, px, spread, nights, r):
    """Gain of a short as a share of its stake: sold at the bid, bought back at the ask, less borrowing."""
    return (1 - spread / 2) - px / entry * (1 + spread / 2) - r.borrow_pct_year / 100 * nights / 365


def new_account(reserve=100.0):
    return {"reserve": reserve, "realised": 0.0, "open": [], "pending": [], "closing": {}, "last_ts": None, "blocked": {}}


def value(acct, last, r, days):
    """Account value if every open short were bought back at the latest prices."""
    v = acct["reserve"] + acct["realised"]
    for p in acct["open"]:
        px = last.get(p["ticker"], p["entry_px"])
        v += p["stake"] * net_return(p["entry_px"], px, p["spread"], days - p["day"], r)
    return v


def advance(acct, tickers, ts, day, bar, close, turnover, spreads, r, entries=True):
    """
    Process every bar after acct["last_ts"].
      ts: unix seconds of each bar; day: calendar day number; bar: position within the trading day.
      close[t, i]: last traded price, carried forward (nan before the first trade).
      turnover[i] or turnover[t, i]: average pounds a day over EARLIER days.
      spreads[i] or spreads[t, i]: fraction, nan when unknown.
    Returns (closed trades, account values as [ts, value, open count]).
    """
    T, N = close.shape
    idx = {k: i for i, k in enumerate(tickers)}
    done, curve = [], []
    start = 0 if acct["last_ts"] is None else int(np.searchsorted(ts, acct["last_ts"], side="right"))
    for t in range(start, T):
        c = close[t]
        spr = spreads[t] if spreads.ndim == 2 else spreads
        held = {p["ticker"] for p in acct["open"]}

        # 1. buy back positions whose exit was decided on an earlier bar, at this bar's price
        keep = []
        for p in acct["open"]:
            i = idx.get(p["ticker"])
            why = acct["closing"].get(p["ticker"])
            if i is None or not np.isfinite(c[i]) or not why or p["last"] >= ts[t]:
                keep.append(p)
                continue
            net = float(net_return(p["entry_px"], c[i], p["spread"], int(day[t] - p["day"]), r))
            pnl = p["stake"] * net
            acct["realised"] += pnl
            acct["closing"].pop(p["ticker"])
            if why in ("stop loss", "count turned"):
                acct["blocked"][p["ticker"]] = r.wait_bars
            done.append({"ticker": p["ticker"], "entry_ts": p["entry_ts"], "exit_ts": int(ts[t]), "entry_px": p["entry_px"],
                         "exit_px": float(c[i]), "net_pct": net * 100, "pnl_gbp": pnl, "stake": p["stake"], "reason": why,
                         "spread_pct": p["spread"] * 100, "gain_pct": p["gain"], "nights": int(day[t] - p["day"]),
                         "bars": p["bars"] + 1, "rules": r.to_dict()})
        acct["open"] = keep

        # 2. open shorts that were signalled `delay` bars ago
        later = []
        for q in acct["pending"]:
            q["wait"] -= 1
            if q["wait"] > 0:
                later.append(q)
                continue
            i = idx.get(q["ticker"])
            if i is None or not np.isfinite(c[i]) or len(acct["open"]) >= r.places or q["ticker"] in {p["ticker"] for p in acct["open"]}:
                continue
            funds = acct["reserve"] + min(0.0, acct["realised"])
            stake = min(acct["reserve"] / r.places, funds - sum(p["stake"] for p in acct["open"]))
            if stake <= 0.01:
                continue
            sp = spr[i] if np.isfinite(spr[i]) else r.default_spread_pct / 100
            acct["open"].append({"ticker": q["ticker"], "entry_ts": int(ts[t]), "entry_px": float(c[i]), "day": int(day[t]),
                                 "spread": float(sp), "stake": float(stake), "gain": q["gain"], "bars": 0, "ups": 0, "downs": 0,
                                 "prev": float(c[i]), "last": int(ts[t])})
        acct["pending"] = later

        # 3. check the exits of everything held
        for p in acct["open"]:
            i = idx.get(p["ticker"])
            if i is None or not np.isfinite(c[i]) or p["last"] >= ts[t]:
                continue
            p["bars"] += 1
            p["last"] = int(ts[t])
            p["ups"] += bool(c[i] > p["prev"])
            p["downs"] += bool(c[i] < p["prev"])
            p["prev"] = float(c[i])
            moves = p["ups"] + p["downs"]
            if p["ticker"] in acct["closing"]:
                continue
            if c[i] >= p["entry_px"] * (1 + r.stop_pct / 100):
                acct["closing"][p["ticker"]] = "stop loss"
            elif r.flat_at_close and bar[t] >= DAY_BARS - 2:
                acct["closing"][p["ticker"]] = "end of day"
            elif r.count_from and p["bars"] >= r.count_from and moves and p["downs"] < r.count_share / 100 * moves:
                acct["closing"][p["ticker"]] = "count turned"
            elif r.max_hold and p["bars"] >= r.max_hold:
                acct["closing"][p["ticker"]] = "max hold"

        # 4. look for new signals: a real move on this bar that takes the price rise_pct above its recent low
        acct["blocked"] = {k: v - 1 for k, v in acct["blocked"].items() if v > 1}
        if entries and t >= r.rise_bars and bar[t] <= r.last_entry_bar:
            past = close[t - r.rise_bars:t]
            with np.errstate(all="ignore"):
                low = np.where(np.isfinite(past).any(0), np.nanmin(np.where(np.isfinite(past), past, np.inf), axis=0), np.nan)
                gain = (c / low - 1) * 100
                turn = turnover[t] if turnover.ndim == 2 else turnover
                sp = np.where(np.isfinite(spr), spr, r.default_spread_pct / 100)
                hit = (gain >= r.rise_pct) & (c > close[t - 1]) & (turn >= r.min_turnover) & (sp * 100 <= r.max_spread_pct)
            busy = held | {p["ticker"] for p in acct["open"]} | {q["ticker"] for q in acct["pending"]} | set(acct["blocked"])
            for i in np.flatnonzero(hit)[np.argsort(-gain[np.flatnonzero(hit)])]:
                if tickers[i] not in busy:
                    acct["pending"].append({"ticker": tickers[i], "gain": float(gain[i]), "wait": r.delay, "ts": int(ts[t])})
        last = {p["ticker"]: c[idx[p["ticker"]]] for p in acct["open"] if p["ticker"] in idx and np.isfinite(c[idx[p["ticker"]]])}
        curve.append([int(ts[t]), float(value(acct, last, r, int(day[t]))), len(acct["open"])])
        acct["last_ts"] = int(ts[t])
    return done, curve
