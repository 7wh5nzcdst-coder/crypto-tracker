"""
Paper-trading engine (virtual money only, no orders are ever placed).

A strategy = entry thresholds + exit thresholds + costs.
  * BUY £1 of every coin whose latest bar satisfies all entry thresholds.
  * HOLD until the FIRST exit threshold is hit.
  * Costs: you buy at the ask and sell at the bid, so each round trip loses
    about one average spread (per coin), plus an optional fee per side.
  * Reserve: the running count of coins held at once x £1 is the cash you
    would need to have available to fund every position.

Prices in the database are bar closes (treated as the mid price). Real fills
will differ, especially for thinly traded coins.
"""

import copy
import math
from dataclasses import asdict, dataclass, fields

import numpy as np
import pandas as pd

BTC = "BTC-GBP"


BTC_PAIRS = ("BTC-GBP", "BTC-USD", "BTC-EUR", "BTC-USDC")    # references, never traded


def gbp_factor(close, quote="USD"):
    """What one unit of `quote` is worth in pounds, from the two Bitcoin prices (1 if either is missing)."""
    quote = "USD" if quote in ("USDC", "USDT") else quote  # dollar stablecoins
    other = f"BTC-{quote}"
    if BTC in close.columns and other in close.columns:
        r = (close[BTC] / close[other]).dropna()
        if len(r):
            return float(r.iloc[-1])
    return 1.0


def gbp_rates(close):
    """Per column: the multiplier that turns that pair's price into pounds."""
    quotes = [str(c).rsplit("-", 1)[-1] for c in close.columns]
    fx = {q: gbp_factor(close, q) for q in ("USD", "EUR", "USDC", "USDT")}
    return pd.Series([fx.get(q, 1.0) for q in quotes], index=close.columns)
BAR_MIN = 5
STAKE = 1.0                      # £ invested in each coin per trade

TRADE_COLUMNS = [
    "coin", "entry_i", "exit_i", "entry_ts", "exit_ts", "hold_bars",
    "streak", "signal_gain_pct", "gross_pct", "spread_pct", "net_pct",
    "reason", "open",
]


@dataclass
class Params:
    # --- entry: buy when ALL are true (measured at the close of a bar)
    min_streak: int = 4              # rising bars in a row
    min_gain: float = 0.5            # % gained so far during the streak
    max_gain: float = 5.0            # skip streaks already up more than this %
    entry_delay: int = 0             # bars to wait after the signal before buying
    rise_bars: int = 0               # 0 = the gain is over an unbroken run of rises. Otherwise it is measured from the lowest
                                     # price in this many bars before, dips allowed, and min_streak is not used
    # --- exit: sell at the FIRST of these (0 = switched off)
    take_profit: float = 3.0         # % NET gain since buying, after spread and fees
    stop_loss: float = 2.0           # % loss since buying
    exit_after_non_rises: int = 1    # bars in a row that fail to rise
    max_hold: int = 36               # bars (36 x 5 min = 3 hours)
    # --- or let winners run: profit checkpoints in place of take_profit, exit_after_non_rises and max_hold
    check_bars: int = 0              # bars to the first check (0 = no checkpoints)
    check_profit: float = 0.0        # sell at the first check unless the NET gain is at least this %
    step_bars: int = 0               # then check again every this many bars...
    step_profit: float = 0.0         # ...and sell unless it gained at least this many more % NET since the last check
    # --- or by counting moves: after count_from bars, close as soon as fewer than count_share % of the price moves since
    #     opening went the position's way. Only their direction counts, not their size; unchanged bars are ignored
    count_from: int = 0              # 0 = off
    count_share: float = 50.0
    # --- after a close for a reason in WAIT_AFTER, leave that coin alone for this many bars before opening it again (0 = off)
    stop_wait: int = 0
    # --- after losing more than big_loss % NET on a coin, however it closed, leave it alone for big_loss_wait bars (0 = off)
    big_loss: float = 0.0
    big_loss_wait: int = 0
    # --- after two closes at any NET loss on a coin within twice_within bars, leave it alone for twice_wait bars (0 = off)
    twice_within: int = 0
    twice_wait: int = 0
    # --- universe
    min_price: float = 0.0           # skip coins priced below this £ now or at the start of the data (0 = off)
    # --- reserve cap (0 = no limit)
    max_reserve: float = 0.0         # most £ in play at once; with £1 per coin = max coins held
    # --- costs
    fee_pct: float = 0.0             # per side, on top of the spread
    default_spread_pct: float = 0.5  # used for coins with no spread data yet
    # --- direction
    side: str = "long"               # long = buy then sell; short = sell borrowed coins, then buy them back
    borrow_pct: float = 0.0          # shorts only: % of the position charged at opening and again every 4 hours

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_dict(self):
        return asdict(self)


WAIT_AFTER = ("stop loss", "count turned")   # the price went the wrong way: too far, or in most of its moves
ROLLOVER_BARS = 48               # 4 hours between borrowing charges


def position_value(entry, px, sp, fee, side="long", borrow_pct=0.0, bars=0):
    """What £1 in a position is worth if closed at mid price px, after spread, fees and borrowing.

    long   bought at the ask, sold at the bid.
    short  sold at the bid, bought back at the ask. The loss has no floor: if the price more than
           doubles the value goes below zero, so a short can lose more than its stake.
    """
    if side == "short":
        borrow = borrow_pct / 100 * (1 + bars // ROLLOVER_BARS)
        return 1 + (1 - sp / 2) * (1 - fee) - px * (1 + sp / 2) * (1 + fee) / entry - borrow
    return px * (1 - sp / 2) * (1 - fee) / (entry * (1 + sp / 2) * (1 + fee))


def price_gain(entry, px, side="long"):
    """% the price has moved in the position's favour (negative = against it)."""
    move = (px / entry - 1) * 100
    return -move if side == "short" else move


def _stalled(now, before, side="long"):
    """The bar failed to move in the position's favour."""
    return not (now < before if side == "short" else now > before)


def check_due(p, bars):
    """Is there a profit check on this bar? bars = bars since buying."""
    return p.check_bars > 0 and (bars == p.check_bars or (bars > p.check_bars and p.step_bars > 0
                                                          and (bars - p.check_bars) % p.step_bars == 0))


def failed_check(p, bars, net, last):
    """Why to sell at a profit check, or None to keep going. last = NET % gain at the check before."""
    if bars == p.check_bars:
        return None if net >= p.check_profit else "missed first target"
    return None if net >= last + p.step_profit else "missed next target"


def note_loss(losses, coin, when, net):
    """Remember a coin's latest losing close as [when, net %, when the one before it was]."""
    losses[coin] = [when, net, losses[coin][0] if coin in losses else None]


def loss_wait(p, lost, now):
    """Is this coin still being left alone because of its latest losses?"""
    if not lost:
        return False
    at, bar = pd.Timestamp(lost[0]), pd.Timedelta(minutes=5)
    big = p.big_loss_wait and lost[1] < -p.big_loss and now < at + p.big_loss_wait * bar
    twice = (p.twice_wait and len(lost) > 2 and lost[2] is not None and at - pd.Timestamp(lost[2]) <= p.twice_within * bar
             and now < at + p.twice_wait * bar)
    return bool(big or twice)


def count_move(tally, now, before, side="long"):
    """Add one bar to tally = [moves the position's way, moves against it]."""
    if now != before and now == now and before == before:
        tally[0 if (now < before) == (side == "short") else 1] += 1


def count_failed(p, bars, tally):
    """Most of the moves since opening went against the position."""
    n = tally[0] + tally[1]
    return p.count_from > 0 and bars >= p.count_from and n > 0 and tally[0] * 100 < p.count_share * n - 1e-9


def _long_only(p):
    if p.side != "long":
        raise ValueError("this replay only supports buying; shorts run through fast_trades and advance_account")
    if p.rise_bars or p.count_from:
        raise ValueError("this replay doesn't support a rise within a set time or counting moves")


def pick_universe(close, low, high, max_flat, min_price=0.0):
    """Coins whose current price is in range and that trade often enough.

    min_price  also drops a coin priced below this £ now OR at the start of the
               data (0 = off).
    """
    flat = (close.diff() == 0).mean() * 100
    # the price limits are in pounds, so foreign-currency prices are converted before comparing
    rate = gbp_rates(close)
    last = close.iloc[-1] * rate
    first = close.bfill().iloc[0] * rate
    return [
        c for c in close.columns
        if low <= last[c] <= high and flat[c] <= max_flat and c not in BTC_PAIRS
        and (min_price <= 0 or (last[c] >= min_price and first[c] >= min_price))
    ]


def _streak(c):
    """streak[i] = rising bars in a row ending at price index i."""
    d = np.diff(c)
    ups = d > 0
    idx = np.arange(len(d))
    run = idx - np.maximum.accumulate(np.where(~ups, idx, -1))
    return np.concatenate(([0], run)).astype(int)


def find_trades(close, coins, spreads, p):
    """Every trade the rules would have made, bar by bar across all coins.

    One open position per coin. If a maximum reserve is set, a qualifying coin
    is turned away when every slot (reserve / £1) is already in use; when
    several qualify on the same bar, the longest streak is funded first.
    Turned-away signals are listed in result.attrs["blocked_entries"].
    """
    _long_only(p)
    ts = close.index
    n_bars = len(close)
    max_slots = int(p.max_reserve // STAKE) if p.max_reserve and p.max_reserve > 0 else 0

    series, by_bar = {}, {}
    for coin in coins:
        c = close[coin].to_numpy(float)
        if len(c) < 3:
            continue
        streak = _streak(c)
        i = np.arange(len(c))
        start = i - streak
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = (c / c[start] - 1) * 100
        cond = (streak >= p.min_streak) & (gain >= p.min_gain) & (gain <= p.max_gain)
        cond &= ~np.isnan(gain)
        series[coin] = (c, streak, gain)
        for sig in np.flatnonzero(cond):
            e = int(sig) + p.entry_delay
            if e <= n_bars - 1:
                by_bar.setdefault(e, []).append((coin, int(sig)))

    fee = p.fee_pct / 100
    free = dict.fromkeys(series, 0)
    delta = np.zeros(n_bars + 2)
    occ, ptr, rows, blocked = 0, 0, [], []
    for e in sorted(by_bar):
        while ptr < e:                       # positions that ended before this bar
            ptr += 1
            occ += int(delta[ptr])
        cands = sorted(by_bar[e], key=lambda cs: (-series[cs[0]][1][cs[1]], cs[0]))
        for coin, sig in cands:
            if sig < free[coin]:
                continue
            if max_slots and occ >= max_slots:
                blocked.append(e)
                continue
            c, streak, gain = series[coin]
            s_ = spreads.get(coin, p.default_spread_pct) / 100
            entry = c[e]
            nonrise, exit_i, reason, last = 0, None, "open", 0.0
            for t in range(e + 1, len(c)):
                ret = (c[t] / entry - 1) * 100
                net_ret = ((c[t] * (1 - s_ / 2) * (1 - fee)) / (entry * (1 + s_ / 2) * (1 + fee)) - 1) * 100
                nonrise = 0 if c[t] > c[t - 1] else nonrise + 1
                if p.stop_loss and ret <= -p.stop_loss:
                    exit_i, reason = t, "stop loss"
                elif p.take_profit and net_ret >= p.take_profit:
                    exit_i, reason = t, "take profit"
                elif p.exit_after_non_rises and nonrise >= p.exit_after_non_rises:
                    exit_i, reason = t, "streak broke"
                elif p.max_hold and t - e >= p.max_hold:
                    exit_i, reason = t, "max hold"
                elif check_due(p, t - e):
                    why, last = failed_check(p, t - e, net_ret, last), net_ret
                    if why:
                        exit_i, reason = t, why
                if exit_i is not None:
                    break
            if exit_i is None:
                exit_i, reason = len(c) - 1, "open"
            free[coin] = len(c) if reason == "open" else exit_i + 1
            occ += 1
            delta[exit_i + 1] -= 1
            net = (c[exit_i] * (1 - s_ / 2) * (1 - fee)) / (entry * (1 + s_ / 2) * (1 + fee)) - 1
            rows.append(
                {
                    "coin": coin, "entry_i": int(e), "exit_i": int(exit_i),
                    "entry_ts": ts[e], "exit_ts": ts[exit_i],
                    "hold_bars": int(exit_i - e), "streak": int(streak[sig]),
                    "signal_gain_pct": float(gain[sig]),
                    "gross_pct": (c[exit_i] / entry - 1) * 100,
                    "spread_pct": s_ * 100, "net_pct": net * 100,
                    "reason": reason, "open": reason == "open",
                }
            )
    df = pd.DataFrame(rows, columns=TRADE_COLUMNS)
    df.attrs["blocked_entries"] = blocked
    return df


def concurrency(close, trades, fee_pct):
    """Per bar: coins held at once (= £ reserve in use) and cumulative P&L.

    A position counts from its buy bar to its sell bar inclusive, so the
    reserve is never understated when one sale and one purchase share a bar.
    """
    if trades.empty:
        return None
    n = len(close)
    fee = fee_pct / 100
    delta = np.zeros(n + 1)
    pnl = np.zeros(n)
    const = np.zeros(n + 1)
    arrays = {}
    for tr in trades.itertuples():
        c = arrays.setdefault(tr.coin, close[tr.coin].to_numpy(float))
        s = tr.spread_pct / 100
        delta[tr.entry_i] += 1
        delta[tr.exit_i + 1] -= 1
        seg = c[tr.entry_i: tr.exit_i + 1]
        ratio = seg * (1 - s / 2) * (1 - fee) / (c[tr.entry_i] * (1 + s / 2) * (1 + fee))
        pnl[tr.entry_i: tr.exit_i + 1] += STAKE * (ratio - 1)
        if not tr.open:
            const[tr.exit_i + 1] += STAKE * tr.net_pct / 100
    return pd.DataFrame(
        {
            "open_positions": np.cumsum(delta)[:n],
            "pnl_gbp": pnl + np.cumsum(const)[:n],
        },
        index=close.index,
    )


def summarise_trades(t):
    """Expected return per trade, from CLOSED trades only."""
    closed = t[~t["open"]]
    n = len(closed)
    if n == 0:
        return None
    net = closed["net_pct"]
    sd = net.std(ddof=1) if n > 1 else float("nan")
    return {
        "trades": n,
        "open": int(t["open"].sum()),
        "win_rate": 100 * (net > 0).mean(),
        "gross_mean": closed["gross_pct"].mean(),
        "spread_cost": closed["spread_pct"].mean(),
        "net_mean": net.mean(),
        "net_median": net.median(),
        "ci95": 1.96 * sd / np.sqrt(n) if n > 1 else float("nan"),
        "best": net.max(),
        "worst": net.min(),
        "avg_hold_min": closed["hold_bars"].mean() * BAR_MIN,
    }


def by_coin(t):
    c = t[~t["open"]]
    if c.empty:
        return pd.DataFrame()
    return (
        c.groupby("coin")
        .agg(
            trades=("net_pct", "size"),
            win_rate=("net_pct", lambda s: 100 * (s > 0).mean()),
            avg_gross=("gross_pct", "mean"),
            avg_spread=("spread_pct", "mean"),
            avg_net=("net_pct", "mean"),
        )
        .round(3)
        .sort_values("avg_net", ascending=False)
    )


FOLLOW_MODES = {"all": "All coins that pass the filters", "only": "Only the coins I pick", "except": "All coins except the ones I pick"}


def apply_follow(coins, mode="all", picked=()):
    """Narrow a list of coins to the ones to follow.

    all     every coin in the list
    only    just the picked coins (picked coins that no longer pass the filters are skipped)
    except  every coin in the list apart from the picked ones
    """
    picked = set(picked or ())
    if mode == "only":
        return [c for c in coins if c in picked]
    if mode == "except":
        return [c for c in coins if c not in picked]
    return list(coins)


def evaluate(close, spreads, cfg, since=None, until=None):
    """Run a strategy config: {"params", "low", "high", "max_flat"}.

    until  pretend the data ends here (the rules never see later bars), which
           lets you test the same rules on an earlier window.
    since  only count trades bought at or after this time (earlier bars are
           still used for streak context).
    """
    if until is not None:
        close = close[close.index <= until]
    p = Params.from_dict(cfg["params"])
    coins = pick_universe(close, cfg["low"], cfg["high"], cfg["max_flat"], p.min_price)
    fol = cfg.get("follow") or {}
    coins = apply_follow(coins, fol.get("mode", "all"), fol.get("coins", []))
    trades = find_trades(close, coins, spreads, p)
    blocked = trades.attrs.get("blocked_entries", [])
    if since is not None:
        blocked = [e for e in blocked if close.index[e] >= since]
    if since is not None and not trades.empty:
        trades = trades[trades["entry_ts"] >= since].reset_index(drop=True)
    conc = concurrency(close, trades, p.fee_pct)
    if conc is not None and since is not None:
        conc = conc[conc.index >= since]
    out = {
        "params": p, "coins": len(coins), "trades": trades, "conc": conc,
        "stats": summarise_trades(trades) if not trades.empty else None,
        "open_positions": trades[trades["open"]] if not trades.empty else trades,
        "window_start": since if since is not None else close.index[0],
        "window_end": close.index[-1],
        "blocked": len(blocked),
        "capped_at": int(p.max_reserve // STAKE) if p.max_reserve and p.max_reserve > 0 else 0,
        "uncapped": None,
    }
    if out["capped_at"]:                       # what the same rules do with no cap
        free_cfg = {**cfg, "params": {**cfg["params"], "max_reserve": 0.0}}
        unc = evaluate(close, spreads, free_cfg, since=since)
        out["uncapped"] = {
            "peak": unc.get("peak", 0), "total_pnl": unc.get("total_pnl", 0.0),
            "trades": (unc["stats"] or {}).get("trades", 0),
            "net_mean": (unc["stats"] or {}).get("net_mean"),
        }
    if conc is not None and len(conc):
        peak = int(conc["open_positions"].max())
        out.update(
            peak=peak,
            peak_at=conc["open_positions"].idxmax(),
            current=int(conc["open_positions"].iloc[-1]),
            average=float(conc["open_positions"].mean()),
            total_pnl=float(conc["pnl_gbp"].iloc[-1]),
            return_on_reserve=(100 * float(conc["pnl_gbp"].iloc[-1]) / (peak * STAKE)) if peak else float("nan"),
        )
    return out


def _compound(reserve, growth, steps, cap):
    """Final reserve and profit set aside, when growth stops at cap (None = no cap)."""
    if growth <= 0:
        return 0.0, 0.0
    if not cap or growth <= 1:
        return reserve * growth ** steps, 0.0
    if cap <= reserve:                  # no room to grow: all profit is set aside
        return reserve, steps * reserve * (growth - 1)
    reach = math.log(cap / reserve) / math.log(growth)     # steps needed to hit the cap
    if steps <= reach:
        return reserve * growth ** steps, 0.0
    return cap, (steps - reach) * cap * (growth - 1)


def plan_reserve(res, reserve, buffer_pct, period_hours, reinvest_hours=None, max_reserve=None, slots=None):
    """Turn a result (backtest or live) into a funded plan for a real reserve.

    slots  = expected peak coins held at once, plus the safety margin, rounded up
    stake  = reserve / slots, the same £ in every coin
    The expected profit scales this run's average net return per trade by the
    stake and by how many trades are expected in the period (trades per hour
    in the measured window x period). Its range reflects uncertainty in the
    average return only, not in the number of trades or the peak.

    reinvest_hours  None = fixed stake (profit is not reinvested).
                    A number = the reserve is re-divided across the same number
                    of coins every that many hours, so stakes grow with profit
                    (and shrink with losses). 0 = after every single trade.
    max_reserve     with compounding, the reserve stops growing at this £ and any
                    profit above it is set aside (None or 0 = no ceiling).
    slots           a fixed number of coins to hold at once; None works it out
                    from the expected peak plus the safety margin.
    """
    st_ = res.get("stats")
    if st_ is None or not res.get("peak"):
        return None
    window_h = max((res["window_end"] - res["window_start"]).total_seconds() / 3600, 1e-9)
    slots = int(slots) if slots else int(np.ceil(res["peak"] * (1 + buffer_pct / 100)))
    stake = reserve / slots
    trades = st_["trades"] / window_h * period_hours
    per = trades * stake / 100
    ci = st_["ci95"] if st_["ci95"] == st_["ci95"] else float("nan")
    expected = per * st_["net_mean"]
    gross = per * st_["gross_mean"]
    floor = -reserve                      # you cannot lose more than the reserve

    comp = {}
    if reinvest_hours is not None:
        rate = st_["trades"] / window_h                     # trades per hour
        step_h = reinvest_hours if reinvest_hours > 0 else (1 / rate if rate else float("inf"))
        n_step = rate * step_h                              # trades per reinvestment step
        steps = period_hours / step_h if step_h else 0.0

        def final(mean_pct):
            growth = max(1 + n_step * (mean_pct / 100) / slots, 0.0)
            return _compound(reserve, growth, steps, max_reserve)

        mean, lo_, hi_ = st_["net_mean"], st_["net_mean"] - ci, st_["net_mean"] + ci
        (f_mid, aside), (f_lo, a_lo), (f_hi, a_hi) = final(mean), final(lo_), final(hi_)
        growth_mid = 1 + n_step * (mean / 100) / slots
        reach = (
            math.log(max_reserve / reserve) / math.log(growth_mid) * step_h
            if max_reserve and max_reserve > reserve and growth_mid > 1 and step_h != float("inf")
            else None
        )
        comp = {
            "compound_final_reserve": f_mid,
            "compound_set_aside": aside,
            "compound_net": f_mid + aside - reserve,
            "compound_low": f_lo + a_lo - reserve,
            "compound_high": f_hi + a_hi - reserve,
            "compound_return_on_reserve": 100 * (f_mid + aside - reserve) / reserve if reserve else float("nan"),
            "compound_final_stake": f_mid / slots,
            "cap_reached_after_hours": reach if reach is not None and reach <= period_hours else None,
            "reinvest_steps": steps,
        }
    return {
        **comp,
        "slots": slots,
        "peak_with_margin": res["peak"] * (1 + buffer_pct / 100),
        "stake": stake,
        "window_hours": window_h,
        "expected_trades": trades,
        "expected_net": max(expected, floor),
        "expected_net_uncapped": expected,
        "capped": expected < floor,
        "net_low": max(per * (st_["net_mean"] - ci), floor),
        "net_high": max(per * (st_["net_mean"] + ci), floor),
        "expected_gross": gross,
        "expected_costs": gross - expected,
        "expected_return_on_reserve": 100 * max(expected, floor) / reserve if reserve else float("nan"),
        "window_repeat_net": max(res["total_pnl"] * stake * period_hours / window_h, floor),
        "thin_data": st_["trades"] < 30,
    }


# ====================================================================
# Parameter search: which thresholds most often end in a net profit?
# ====================================================================
SPACE = {
    "min_streak": [2, 3, 4, 5, 6, 8],
    "min_gain": [0.0, 0.25, 0.5, 1.0, 2.0],
    "max_gain": [2.0, 5.0, 10.0, 100.0],
    "stop_loss": [1.0, 2.0, 3.0, 5.0],
    "check_bars": [3, 6, 12, 24],
    "check_profit": [0.0, 0.5, 1.0, 2.0],
    "step_bars": [3, 6, 12, 24],
    "step_profit": [0.0, 0.25, 0.5, 1.0],
}


# Shorts: bigger rises to sell into, and always a stop loss, because a short's loss has no floor.
SHORT_SPACE = {
    "min_streak": [1, 2, 3, 5],
    "min_gain": [3.0, 5.0, 7.0, 10.0, 15.0],
    "max_gain": [20.0, 50.0, 1000.0],
    "stop_loss": [5.0, 10.0, 15.0, 20.0],
    "check_bars": [6, 12, 24, 36],
    "check_profit": [0.0, 1.0, 2.0, 3.0],
    "step_bars": [6, 12, 24, 36],
    "step_profit": [0.0, 0.5, 1.0, 2.0],
}

# Searched rules close by the stop loss and the profit checkpoints alone, so the older exits are switched off.
CHECKS_ONLY = {"take_profit": 0.0, "exit_after_non_rises": 0, "max_hold": 0}


def search_space(side="long"):
    return SHORT_SPACE if side == "short" else SPACE


def wilson_lower(k, n, z=1.96):
    """Lower end of the 95% range for a proportion (guards against small samples)."""
    if n == 0:
        return 0.0
    p_ = k / n
    d = 1 + z * z / n
    centre = (p_ + z * z / (2 * n)) / d
    half = z * math.sqrt(p_ * (1 - p_) / n + z * z / (4 * n * n)) / d
    return centre - half


def prepare(close, coins):
    """Per-coin arrays computed once, so thousands of parameter sets can be tried quickly."""
    cache = {}
    for coin in coins:
        c = close[coin].to_numpy(float)
        if len(c) < 3:
            continue
        streak = _streak(c)
        start = np.arange(len(c)) - streak
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = (c / c[start] - 1) * 100
        cache[coin] = {"c": c, "streak": streak, "gain": gain, "valid": ~np.isnan(gain)}
    return cache


def rise_from_low(c, bars):
    """% each price is above the lowest price of the bars before it (nan until a price exists)."""
    low = c.copy()
    for k in range(1, min(int(bars), len(c) - 1) + 1):
        low[k:] = np.fmin(low[k:], c[:-k])
    with np.errstate(divide="ignore", invalid="ignore"):
        return (c / low - 1) * 100


def entry_signal(d, p):
    """(bars where the opening rules are met, % gain they were judged on) for one coin of prepare()."""
    if p.rise_bars:
        key = ("rise", int(p.rise_bars))
        if key not in d:
            d[key] = rise_from_low(d["c"], p.rise_bars)
        gain = d[key]
        return (gain >= p.min_gain) & (gain <= p.max_gain), gain
    cond = (d["streak"] >= p.min_streak) & (d["gain"] >= p.min_gain) & (d["gain"] <= p.max_gain) & d["valid"]
    return cond, d["gain"]


def fast_trades(cache, spreads, p):
    """Same trades as find_trades with no reserve cap, but returned as arrays and much faster."""
    E, X, G, NET, OPEN = [], [], [], [], []
    fee = p.fee_pct / 100
    for coin, d in cache.items():
        c, n = d["c"], len(d["c"])
        cond = entry_signal(d, p)[0]
        cands = np.flatnonzero(cond)
        if not len(cands):
            continue
        sp = spreads.get(coin, p.default_spread_pct) / 100
        k, lost_at = 0, None
        while k < len(cands):
            e = int(cands[k]) + p.entry_delay
            if e > n - 1:
                break
            entry = c[e]
            nonrise, exit_i, reason, last, tally = 0, None, "open", 0.0, [0, 0]
            for t in range(e + 1, n):
                count_move(tally, c[t], c[t - 1], p.side)
                ret = price_gain(entry, c[t], p.side)
                net_ret = (position_value(entry, c[t], sp, fee, p.side, p.borrow_pct, t - e) - 1) * 100
                nonrise = nonrise + 1 if _stalled(c[t], c[t - 1], p.side) else 0
                if p.stop_loss and ret <= -p.stop_loss:
                    exit_i, reason = t, "stop loss"
                elif p.take_profit and net_ret >= p.take_profit:
                    exit_i, reason = t, "take profit"
                elif p.exit_after_non_rises and nonrise >= p.exit_after_non_rises:
                    exit_i, reason = t, "streak broke"
                elif count_failed(p, t - e, tally):
                    exit_i, reason = t, "count turned"
                elif p.max_hold and t - e >= p.max_hold:
                    exit_i, reason = t, "max hold"
                elif check_due(p, t - e):
                    why, last = failed_check(p, t - e, net_ret, last), net_ret
                    if why:
                        exit_i, reason = t, why
                if exit_i is not None:
                    break
            if exit_i is None:
                exit_i, reason = n - 1, "open"
            net = position_value(entry, c[exit_i], sp, fee, p.side, p.borrow_pct, exit_i - e) - 1
            E.append(e); X.append(exit_i); G.append(price_gain(entry, c[exit_i], p.side))
            NET.append(net * 100); OPEN.append(reason == "open")
            free = n if reason == "open" else exit_i + 1
            if reason in WAIT_AFTER:
                free = max(free, exit_i + p.stop_wait - p.entry_delay)
            if p.big_loss_wait and reason != "open" and net * 100 < -p.big_loss:
                free = max(free, exit_i + p.big_loss_wait - p.entry_delay)
            if reason != "open" and net < 0:
                if p.twice_wait and lost_at is not None and exit_i - lost_at <= p.twice_within:
                    free = max(free, exit_i + p.twice_wait - p.entry_delay)
                lost_at = exit_i
            k = int(np.searchsorted(cands, free))
    return {
        "e": np.array(E, dtype=int), "x": np.array(X, dtype=int), "gross": np.array(G),
        "net": np.array(NET), "open": np.array(OPEN, dtype=bool),
    }


def _arr_stats(t, mask):
    sel = mask & ~t["open"]
    n = int(sel.sum())
    if n == 0:
        return {"n": 0, "wins": 0, "win": float("nan"), "mean": float("nan"), "sd": float("nan"),
                "avg_win": float("nan"), "avg_loss": float("nan")}
    net = t["net"][sel]
    wins = int((net > 0).sum())
    return {
        "n": n, "wins": wins, "win": 100 * wins / n, "mean": float(net.mean()),
        "sd": float(net.std(ddof=1)) if n > 1 else float("nan"),
        "avg_win": float(net[net > 0].mean()) if wins else float("nan"),
        "avg_loss": float(net[net <= 0].mean()) if wins < n else float("nan"),
    }


def _significant(st):
    """Average net return is above zero even at the pessimistic end of its 95% range."""
    return st["n"] > 1 and st["sd"] == st["sd"] and st["mean"] - 1.96 * st["sd"] / math.sqrt(st["n"]) > 0


def return_per_day(t, split_i, slots=0):
    """Probability-weighted return on the reserve, in % per day, over the training period.

    Expected net return per trade (chance of a win x average win + chance of a loss x average loss),
    times the number of trades a day, divided by the number of stakes the reserve must be split into
    (the most coins held at once, or the account's fixed number of slots if that is larger).
    """
    st = _arr_stats(t, t["e"] < split_i)
    if st["n"] < 2 or split_i <= 0:
        return None
    sel = (t["e"] < split_i) & ~t["open"]
    held = np.zeros(int(t["x"][sel].max()) + 2)
    np.add.at(held, t["e"][sel], 1)
    np.add.at(held, t["x"][sel] + 1, -1)
    stakes = max(int(np.cumsum(held).max()), int(slots), 1)
    p_win = st["wins"] / st["n"]
    expected = ((p_win * st["avg_win"] if st["wins"] else 0.0)
                + ((1 - p_win) * st["avg_loss"] if st["wins"] < st["n"] else 0.0))
    return float(expected * st["n"] / (split_i / 288) / stakes)


def optimise(close, spreads, coins, base, split_i, n_random=300, min_trades=30,
             require_positive=True, seed=7, top=10, progress=None,
             require_significant=False, min_test_trades=10, slots=0, relaxed=None):
    """Search for thresholds that maximise the probability-weighted return over time, after costs.

    Candidates are scored on the TRAINING period (entries before bar split_i) by
    return_per_day. min_trades, the significance check and the unseen test period guard
    against a lucky handful of trades winning. They must have at least min_trades training trades, and (optionally)
    a positive average net return. The best are then shown on the TEST period
    (entries from split_i onward), which the search never used for scoring.

    relaxed: other versions of the checks, {name: {min_trades, min_test_trades, require_significant}}.
    If nothing holds up, "relaxed" in the result gives the best thresholds each of them would accept (or None),
    and "near" the best-earning thresholds of all, even if they failed on the unseen data.
    """
    cache = prepare(close, coins)
    space = search_space(base.side)
    keys = list(space)
    rng = np.random.default_rng(seed)
    seen = {}

    def run(vals):
        key = tuple(vals[k] for k in keys)
        if key in seen:
            return seen[key]
        p = Params.from_dict({**base.to_dict(), **CHECKS_ONLY, **vals, "max_reserve": 0.0})
        t = fast_trades(cache, spreads, p)
        tr = _arr_stats(t, t["e"] < split_i)
        te = _arr_stats(t, t["e"] >= split_i)
        ok = (tr["n"] >= min_trades and (not require_positive or tr["mean"] > 0)
              and (not require_significant or _significant(tr)))
        raw = return_per_day(t, split_i, slots)
        seen[key] = {"vals": vals, "train": tr, "test": te, "raw": raw, "score": raw if ok else None}
        return seen[key]

    total = n_random + 2 * 3 * 2 * len(keys)
    done = 0

    def tick():
        nonlocal done
        done += 1
        if progress and done % 5 == 0:
            progress(min(done / total, 1.0))

    while len(seen) < n_random:
        v = {k: space[k][int(rng.integers(len(space[k])))] for k in keys}
        if v["max_gain"] > v["min_gain"]:
            run(v)
            tick()

    for _ in range(2):                                   # refine: nudge one setting at a time
        best = sorted((r for r in seen.values() if r["score"] is not None),
                      key=lambda r: -r["score"])[:3]
        for r in best:
            for k in keys:
                i = space[k].index(r["vals"][k])
                for step in (-1, 1):
                    if 0 <= i + step < len(space[k]):
                        v = {**r["vals"], k: space[k][i + step]}
                        if v["max_gain"] > v["min_gain"]:
                            run(v)
                            tick()

    ranked = sorted((r for r in seen.values() if r["score"] is not None), key=lambda r: -r["score"])

    def describe(rank, r, need_test):
        p = Params.from_dict({**base.to_dict(), **CHECKS_ONLY, **r["vals"], "max_reserve": 0.0})
        t = fast_trades(cache, spreads, p)
        n_bars = len(close)
        delta = np.zeros(n_bars + 2)
        np.add.at(delta, t["e"], 1)
        np.add.at(delta, t["x"] + 1, -1)
        peak = int(np.cumsum(delta)[:n_bars].max()) if len(t["e"]) else 0
        tr, te = r["train"], r["test"]
        holds = te["n"] >= need_test and te["mean"] > 0
        return {
            "rank": rank, **r["vals"],
            "train_trades": tr["n"], "train_win_%": round(tr["win"], 1),
            "train_return_per_day_%": round(r["raw"], 3),
            "train_win_lower_95_%": round(100 * wilson_lower(tr["wins"], tr["n"]), 1), "train_net_%": round(tr["mean"], 3),
            "train_net_low_95_%": round(tr["mean"] - 1.96 * tr["sd"] / math.sqrt(tr["n"]), 3) if tr["n"] > 1 else None,
            "avg_win_%": round(tr["avg_win"], 3), "avg_loss_%": round(tr["avg_loss"], 3),
            "test_trades": te["n"], "test_win_%": round(te["win"], 1) if te["n"] else None,
            "test_net_%": round(te["mean"], 3) if te["n"] else None,
            "peak_coins": peak, "holds_up": holds,
        }

    rows = [describe(rank, r, min_test_trades) for rank, r in enumerate(ranked[:top], 1)]
    options, near = {}, None
    if relaxed and not any(r["holds_up"] for r in rows):
        for name, c in relaxed.items():
            fit = sorted((r for r in seen.values() if r["raw"] is not None and r["train"]["n"] >= c["min_trades"]
                          and r["train"]["mean"] > 0 and (not c["require_significant"] or _significant(r["train"]))),
                         key=lambda r: -r["raw"])[:top]          # the same rule as above: only the best few are checked on unseen data
            options[name] = next((d for d in (describe(k, r, c["min_test_trades"]) for k, r in enumerate(fit, 1))
                                  if d["holds_up"]), None)
        fit = [r for r in seen.values() if r["raw"] is not None and r["train"]["n"] >= 10 and r["train"]["mean"] > 0]
        near = describe(1, max(fit, key=lambda r: r["raw"]), min_test_trades) if fit else None
    return {
        "rows": pd.DataFrame(rows), "tested": len(seen), "relaxed": options, "near": near,
        "eligible": sum(1 for r in seen.values() if r["score"] is not None),
    }


# ====================================================================
# Funded virtual account: switches parameters over time, has a reserve,
# and can abort if the reserve falls too far.
# ====================================================================
def _scan_exit(c, e, p, sp=0.0):
    """First exit threshold hit after buying on bar e. Returns (exit bar, reason).

    sp is the coin's spread as a fraction. Take profit is measured NET of the spread
    and fee (buy at the ask, sell at the bid); stop loss is measured on the price move.
    """
    _long_only(p)
    entry, nonrise, n, fee, last = c[e], 0, len(c), p.fee_pct / 100, 0.0
    for t in range(e + 1, n):
        ret = (c[t] / entry - 1) * 100
        net_ret = ((c[t] * (1 - sp / 2) * (1 - fee)) / (entry * (1 + sp / 2) * (1 + fee)) - 1) * 100
        nonrise = 0 if c[t] > c[t - 1] else nonrise + 1
        if p.stop_loss and ret <= -p.stop_loss:
            return t, "stop loss"
        if p.take_profit and net_ret >= p.take_profit:
            return t, "take profit"
        if p.exit_after_non_rises and nonrise >= p.exit_after_non_rises:
            return t, "streak broke"
        if p.max_hold and t - e >= p.max_hold:
            return t, "max hold"
        if check_due(p, t - e):
            why, last = failed_check(p, t - e, net_ret, last), net_ret
            if why:
                return t, why
    return n - 1, "open"


def score_params(close, spreads, coins, p, split_i, min_trades=30, require_positive=True, require_significant=False,
                 slots=0):
    """Score one parameter set the same way optimise() scores its candidates."""
    t = fast_trades(prepare(close, coins), spreads, p)
    tr = _arr_stats(t, t["e"] < split_i)
    te = _arr_stats(t, t["e"] >= split_i)
    ok = (tr["n"] >= min_trades and (not require_positive or tr["mean"] > 0)
          and (not require_significant or _significant(tr)))
    return {"train": tr, "test": te, "score": return_per_day(t, split_i, slots) if ok else None}


def run_account(close, spreads, schedule, start_ts, reserve, slots, floor_pct=0.0,
                basis="start", action="close_all", forced_abort_ts=None,
                stop_buy_pct=0.0, stop_buy_basis="start"):
    """Replay a funded virtual account bar by bar.

    schedule  [(from_time, Params or None, [coins])]: the rules in force from each time.
              None = stand aside (no new buys). A position keeps the exit rules it was
              bought under, even after the rules change.
    reserve   starting £; each position is reserve / slots.
    floor_pct abort when equity (cash plus open positions valued at the bid) falls below
              this % of the starting reserve (basis "start") or of the highest equity so
              far (basis "peak"). 0 = no abort rule.
    action    "close_all" sells everything at the abort bar; "stop_new" only stops buying.
    stop_buy_pct / stop_buy_basis   a SEPARATE, milder rule: stop buying (open positions keep
              running to their own exits) when equity falls below this % of the starting
              reserve or of the highest equity so far. 0 = off. The sell-everything rule
              (floor_pct) takes priority if both trip on the same bar.
    forced_abort_ts  replay a recorded abort at this time instead of re-testing the rule.
    """
    ts, n = close.index, len(close)

    def bar_at(x):
        x = pd.Timestamp(x)
        x = x.tz_localize("UTC") if x.tzinfo is None else x
        return int(ts.searchsorted(x.tz_convert(ts.tz) if ts.tz is not None else x))

    out = {"trades": pd.DataFrame(columns=TRADE_COLUMNS + ["stake", "pnl_gbp"]),
           "equity": pd.Series(dtype=float), "aborted": None, "buy_stopped": None, "blocked": 0, "stake": 0.0,
           "reserve": reserve, "final_equity": reserve, "peak_equity": reserve}
    start_i = bar_at(start_ts)
    if n == 0 or start_i >= n or slots < 1:
        return out
    stake = reserve / slots
    out["stake"] = stake

    sched = sorted(schedule, key=lambda r: pd.Timestamp(r[0]))
    segs = []
    for k, (sts, p, uni) in enumerate(sched):
        a = max(bar_at(sts), start_i)
        b = bar_at(sched[k + 1][0]) if k + 1 < len(sched) else n
        if p is not None and a < min(b, n):
            segs.append((a, min(b, n), p, [c for c in uni if c in close.columns]))

    cache = prepare(close, sorted({c for _, _, _, u in segs for c in u}))
    by_bar = {}
    for si, (a, b, p, uni) in enumerate(segs):
        for coin in uni:
            d = cache.get(coin)
            if d is None:
                continue
            cond = entry_signal(d, p)[0]
            cond[:a] = False                         # the rule only acts on bars after it was set
            for sig in np.flatnonzero(cond):
                e = int(sig) + p.entry_delay
                if e < b and e <= n - 1:
                    by_bar.setdefault(e, []).append((coin, int(sig), si))

    def mark(pos, t):
        sp, fee = pos["sp"], pos["fee"]
        return pos["c"][t] * (1 - sp / 2) * (1 - fee) / (pos["entry"] * (1 + sp / 2) * (1 + fee))

    free, open_pos, rows, equity = {}, [], [], []
    realised, peak_eq, blocked, aborted, buy_stopped = 0.0, reserve, 0, None, None
    forced = pd.Timestamp(forced_abort_ts) if forced_abort_ts is not None else None

    def finish(pos, t, reason, is_open=False):
        nonlocal realised
        net = (mark(pos, t) - 1) * 100
        if not is_open:
            realised += stake * net / 100
        rows.append({
            "coin": pos["coin"], "entry_i": pos["e"], "exit_i": t, "entry_ts": ts[pos["e"]], "exit_ts": ts[t],
            "hold_bars": t - pos["e"], "streak": pos["streak"], "signal_gain_pct": pos["gain"],
            "gross_pct": (pos["c"][t] / pos["entry"] - 1) * 100, "spread_pct": pos["sp"] * 100,
            "net_pct": net, "reason": reason, "open": is_open, "stake": stake,
            "pnl_gbp": stake * net / 100,
        })

    for t in range(start_i, n):
        still = []
        for pos in open_pos:                          # 1. sales due on this bar
            if pos["x"] == t and not pos["is_open"]:
                finish(pos, t, pos["why"])
            else:
                still.append(pos)
        open_pos = still

        if aborted is None and (floor_pct > 0 or forced is not None):   # 2. sell-everything rule, on equity before new buys
            eq_now = reserve + realised + sum(stake * (mark(p_, t) - 1) for p_ in open_pos)
            level = floor_pct / 100 * (reserve if basis == "start" else peak_eq)
            hit = (ts[t] >= (forced.tz_convert(ts.tz) if ts.tz is not None and forced.tzinfo else forced)) if forced is not None else eq_now < level
            if hit:
                aborted = {"ts": ts[t], "bar": t, "equity": eq_now, "floor": level,
                           "reason": ("recorded abort" if forced is not None else
                                      f"equity £{eq_now:,.2f} fell below {floor_pct:g}% of the "
                                      f"{'starting reserve' if basis == 'start' else 'highest reserve reached'} (£{level:,.2f})")}
                if action == "close_all":
                    for pos in open_pos:
                        finish(pos, t, "abort", is_open=(t == n - 1 and False))
                    open_pos = []

        if aborted is None and buy_stopped is None and stop_buy_pct > 0:   # 2b. stop-buying rule
            eq_now = reserve + realised + sum(stake * (mark(p_, t) - 1) for p_ in open_pos)
            level = stop_buy_pct / 100 * (reserve if stop_buy_basis == "start" else peak_eq)
            if eq_now < level:
                buy_stopped = {"ts": ts[t], "bar": t, "equity": eq_now, "floor": level,
                               "reason": f"equity £{eq_now:,.2f} fell below {stop_buy_pct:g}% of the "
                                         f"{'starting reserve' if stop_buy_basis == 'start' else 'highest reserve reached'} (£{level:,.2f})"}

        if aborted is None and buy_stopped is None:   # 3. new buys
            cands = sorted(by_bar.get(t, []), key=lambda r: (-cache[r[0]]["streak"][r[1]], r[0]))
            for coin, sig, si in cands:
                if sig < free.get(coin, 0):
                    continue
                if len(open_pos) >= slots:
                    blocked += 1
                    continue
                p = segs[si][2]
                c = cache[coin]["c"]
                x, why = _scan_exit(c, t, p, spreads.get(coin, p.default_spread_pct) / 100)
                free[coin] = n if why == "open" else x + 1
                open_pos.append({
                    "coin": coin, "e": t, "x": x, "why": why, "is_open": why == "open", "c": c,
                    "entry": c[t], "sp": spreads.get(coin, p.default_spread_pct) / 100, "fee": p.fee_pct / 100,
                    "streak": int(cache[coin]["streak"][sig]), "gain": float(entry_signal(cache[coin], p)[1][sig]),
                })

        eq = reserve + realised + sum(stake * (mark(p_, t) - 1) for p_ in open_pos)   # 4. value at the bid
        equity.append(eq)
        peak_eq = max(peak_eq, eq)

    for pos in open_pos:                              # still held at the last bar
        finish(pos, n - 1, "open", is_open=True)
    trades = pd.DataFrame(rows, columns=TRADE_COLUMNS + ["stake", "pnl_gbp"])
    out.update(
        trades=trades, equity=pd.Series(equity, index=ts[start_i:]), aborted=aborted, buy_stopped=buy_stopped, blocked=blocked,
        final_equity=equity[-1], peak_equity=peak_eq, start_i=start_i,
    )
    return out


# ====================================================================
# Live version of the funded account. It keeps its own state, because raw
# bars are only stored for 48 hours and an old account cannot be replayed.
# ====================================================================
def new_account(reserve, slots, start_ts):
    start = pd.Timestamp(start_ts)
    start = start.tz_localize("UTC") if start.tzinfo is None else start
    return {
        "reserve": float(reserve), "slots": int(slots), "start_ts": start.isoformat(), "last_ts": None,
        "realised": 0.0, "peak_eq": float(reserve), "open": [], "free_ts": {}, "aborted": None, "blocked": 0,
        "buy_stopped": None, "buy_override": False,
        "peak_held": 0,          # most coins held at once so far
        "turned_away": None,     # {"ts", "coins", "want"}: coins that qualified while every place was full
    }


def set_places(acct, slots):
    """Change how many coins the account may hold at once. New stakes are reserve / slots; coins held keep theirs."""
    for pos in acct["open"]:
        pos.setdefault("stake", acct["reserve"] / acct["slots"])
    if int(slots) != acct["slots"]:
        acct["slots"], acct["turned_away"] = int(slots), None


def advance_account(acct, close, spreads, schedule, floor_pct=0.0, basis="start",
                    action="close_all", forced_abort_ts=None, stop_buy_pct=0.0, stop_buy_basis="start",
                    close_asked=None):
    """Process every bar after acct["last_ts"] and return (account, closed_trades, equity_points).

    Rules with side "short" sell borrowed coins and buy them back; everything else works the same.
    close must include some bars BEFORE the first new bar (2 hours is plenty) so streaks
    and gains can be measured. Open positions keep the exit rules and the stake they were bought with.
    A new stake is reserve / slots, and is only placed if the money is not already in other coins.
    close_asked = {(coin, entry_ts): when} closes those positions at the first price saved after that moment.
    The input account is not modified.
    """
    acct = copy.deepcopy(acct)
    ts, n = close.index, len(close)

    def bar_at(x, side="left"):
        x = pd.Timestamp(x)
        x = x.tz_localize("UTC") if x.tzinfo is None else x
        return int(ts.searchsorted(x.tz_convert(ts.tz) if ts.tz is not None else x, side=side))

    start_i = bar_at(acct["start_ts"])
    i0 = start_i if acct["last_ts"] is None else bar_at(acct["last_ts"], "right")
    if n == 0 or i0 >= n or acct["slots"] < 1:
        return acct, [], []
    i0 = max(i0, 1)
    stake = acct["reserve"] / acct["slots"]
    reserve = acct["reserve"]
    for pos in acct["open"]:
        pos.setdefault("stake", stake)

    sched = sorted(schedule, key=lambda r: pd.Timestamp(r[0]))
    segs = []
    for k, (sts, p, uni) in enumerate(sched):
        a = max(bar_at(sts), start_i)
        b = bar_at(sched[k + 1][0]) if k + 1 < len(sched) else n
        if p is not None and a < min(b, n):
            segs.append((a, min(b, n), p, [c for c in uni if c in close.columns]))
    need = sorted({c for _, _, _, u in segs for c in u} | {o["coin"] for o in acct["open"] if o["coin"] in close.columns})
    cache = prepare(close, need)
    by_bar = {}
    for si, (a, b, p, uni) in enumerate(segs):
        for coin in uni:
            d = cache.get(coin)
            if d is None:
                continue
            cond = entry_signal(d, p)[0]
            cond[:a] = False
            for sig in np.flatnonzero(cond):
                e = int(sig) + p.entry_delay
                if i0 <= e < b and e <= n - 1:
                    by_bar.setdefault(e, []).append((coin, int(sig), si))

    def mark(pos, t):
        c = cache.get(pos["coin"])
        if c is None:
            return pos.get("last_mark", 1.0)
        q = pos["params"]
        pos["last_mark"] = position_value(pos["entry_px"], c["c"][t], pos["sp"], pos["fee"],
                                          q.get("side", "long"), q.get("borrow_pct", 0.0), pos["held"])
        return pos["last_mark"]

    new_trades, points = [], []
    forced = pd.Timestamp(forced_abort_ts) if forced_abort_ts is not None else None
    # a bar is stamped with its start and its close is 5 minutes later, so this never uses a price from before the request
    asked = {k: bar_at(pd.Timestamp(v) - pd.Timedelta(minutes=5), "right") for k, v in (close_asked or {}).items()}

    def finish(pos, t, why):
        net = (mark(pos, t) - 1) * 100
        acct["realised"] += pos["stake"] * net / 100
        acct["free_ts"][pos["coin"]] = ts[t].isoformat()
        if why in WAIT_AFTER:
            acct.setdefault("stop_ts", {})[pos["coin"]] = ts[t].isoformat()
        if net < 0:
            note_loss(acct.setdefault("losses", {}), pos["coin"], ts[t].isoformat(), net)
        c = cache[pos["coin"]]["c"]
        new_trades.append({
            "coin": pos["coin"], "entry_ts": pos["entry_ts"], "exit_ts": ts[t].isoformat(),
            "entry_px": pos["entry_px"], "exit_px": float(c[t]), "stake": pos["stake"],
            "gross_pct": price_gain(pos["entry_px"], c[t], pos["params"].get("side", "long")), "spread_pct": pos["sp"] * 100,
            "net_pct": net, "pnl_gbp": pos["stake"] * net / 100, "reason": why, "source": pos["source"],
            "streak": pos["streak"], "signal_gain_pct": pos["gain"],
        })

    for t in range(i0, n):
        still = []
        for pos in acct["open"]:                                   # 1. exit rules on this bar
            c = cache.get(pos["coin"])
            if c is None:
                still.append(pos)
                continue
            c = c["c"]
            pos["held"] += 1
            q, why = pos["params"], None
            side = q.get("side", "long")
            pos["nonrise"] = pos["nonrise"] + 1 if _stalled(c[t], c[t - 1], side) else 0
            count_move(pos.setdefault("tally", [0, 0]), c[t], c[t - 1], side)
            rule = Params.from_dict(q)
            ret = price_gain(pos["entry_px"], c[t], side)
            if q["stop_loss"] and ret <= -q["stop_loss"]:
                why = "stop loss"
            elif q["take_profit"] and (mark(pos, t) - 1) * 100 >= q["take_profit"]:
                why = "take profit"
            elif q["exit_after_non_rises"] and pos["nonrise"] >= q["exit_after_non_rises"]:
                why = "streak broke"
            elif count_failed(rule, pos["held"], pos["tally"]):
                why = "count turned"
            elif q["max_hold"] and pos["held"] >= q["max_hold"]:
                why = "max hold"
            elif check_due(rule, pos["held"]):
                net = (mark(pos, t) - 1) * 100
                why, pos["check_net"] = failed_check(rule, pos["held"], net, pos.get("check_net", 0.0)), net
            if t >= asked.get((pos["coin"], pos["entry_ts"]), n):
                why = "manual close"
            if why:
                finish(pos, t, why)
            else:
                still.append(pos)
        acct["open"] = still

        if acct["aborted"] is None and (floor_pct > 0 or forced is not None):   # 2. sell-everything rule
            eq_now = reserve + acct["realised"] + sum(p_["stake"] * (mark(p_, t) - 1) for p_ in acct["open"])
            level = floor_pct / 100 * (reserve if basis == "start" else acct["peak_eq"])
            if forced is not None:
                hit = ts[t] >= (forced.tz_convert(ts.tz) if ts.tz is not None and forced.tzinfo else forced)
            else:
                hit = eq_now < level
            if hit:
                acct["aborted"] = {
                    "ts": ts[t].isoformat(), "equity": float(eq_now), "floor": float(level),
                    "reason": ("recorded abort" if forced is not None else
                               f"equity £{eq_now:,.2f} fell below {floor_pct:g}% of the "
                               f"{'starting reserve' if basis == 'start' else 'highest reserve reached'} (£{level:,.2f})"),
                }
                if action == "close_all":
                    for pos in acct["open"]:
                        finish(pos, t, "abort")
                    acct["open"] = []

        if acct["aborted"] is None and acct.get("buy_stopped") is None and stop_buy_pct > 0:   # 2b. stop-buying rule
            eq_now = reserve + acct["realised"] + sum(p_["stake"] * (mark(p_, t) - 1) for p_ in acct["open"])
            level = stop_buy_pct / 100 * (reserve if stop_buy_basis == "start" else acct["peak_eq"])
            if acct.get("buy_override"):                           # you pressed Resume buying: rule re-arms once equity is back above its level
                if eq_now >= level:
                    acct["buy_override"] = False
            elif eq_now < level:
                acct["buy_stopped"] = {
                    "ts": ts[t].isoformat(), "equity": float(eq_now), "floor": float(level),
                    "reason": f"equity £{eq_now:,.2f} fell below {stop_buy_pct:g}% of the "
                              f"{'starting reserve' if stop_buy_basis == 'start' else 'highest reserve reached'} (£{level:,.2f})",
                }

        if acct["aborted"] is None and acct.get("buy_stopped") is None:   # 3. new buys
            held, turned = {o["coin"] for o in acct["open"]}, []
            for coin, sig, si in sorted(by_bar.get(t, []), key=lambda r: (-cache[r[0]]["streak"][r[1]], r[0])):
                if coin in held or (coin in acct["free_ts"] and ts[sig] <= pd.Timestamp(acct["free_ts"][coin]).tz_convert(ts.tz)):
                    continue
                wait, stopped = segs[si][2].stop_wait, acct.get("stop_ts", {}).get(coin)
                if wait and stopped and ts[t] < pd.Timestamp(stopped) + pd.Timedelta(minutes=5 * wait):
                    continue                                       # it went the wrong way too recently
                if loss_wait(segs[si][2], acct.get("losses", {}).get(coin), ts[t]):
                    continue                                       # it lost too much, or twice, too recently
                if len(acct["open"]) >= acct["slots"]:
                    acct["blocked"] += 1
                    if coin not in turned:
                        turned.append(coin)
                    continue
                if sum(o["stake"] for o in acct["open"]) + stake > reserve + max(0.0, acct["realised"]) + 1e-6:
                    continue                                       # there is a place, but the money is still in coins with larger stakes
                q = segs[si][2]
                d = cache[coin]
                acct["open"].append({
                    "coin": coin, "entry_ts": ts[t].isoformat(), "entry_px": float(d["c"][t]), "params": q.to_dict(),
                    "sp": spreads.get(coin, q.default_spread_pct) / 100, "fee": q.fee_pct / 100,
                    "nonrise": 0, "held": 0, "streak": int(d["streak"][sig]), "gain": float(entry_signal(d, q)[1][sig]),
                    "source": "auto", "stake": stake,
                })
                held.add(coin)
            if turned:
                want = max(len(acct["open"]) + len(turned), (acct.get("turned_away") or {}).get("want", 0))
                acct["turned_away"] = {"ts": ts[t].isoformat(), "coins": turned, "want": want}
        acct["peak_held"] = max(acct.get("peak_held", 0), len(acct["open"]))

        eq = reserve + acct["realised"] + sum(p_["stake"] * (mark(p_, t) - 1) for p_ in acct["open"])   # 4. value at the bid
        points.append((ts[t].isoformat(), float(eq), len(acct["open"])))
        acct["peak_eq"] = max(acct["peak_eq"], eq)
    acct["last_ts"] = ts[n - 1].isoformat()
    return acct, new_trades, points
