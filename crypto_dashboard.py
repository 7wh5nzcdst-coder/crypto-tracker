"""
Crypto 5-minute tracker.

Run locally:  streamlit run crypto_dashboard.py
Needs:        DATABASE_URL env var (or Streamlit secret) for the database
              that crypto_to_db.py writes to.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text

import auto_recommender as auto
import retention
from paper_trading import (
    FOLLOW_MODES, STAKE, Params, apply_follow, by_coin, evaluate, fast_trades, gbp_rates, optimise, pick_universe, plan_reserve,
    position_value, prepare,
)

st.set_page_config(page_title="Crypto 5-minute tracker", layout="wide")
BAR_MIN = 5
BTC = "BTC-GBP"


def db_url():
    return os.environ.get("DATABASE_URL") or st.secrets["DATABASE_URL"]


@st.cache_resource
def get_engine():
    return create_engine(db_url())


@st.cache_data(ttl=120)
def load_closes(days):
    """Return a wide table of closes on a complete 5-minute grid.

    Missing candles (no trades in that 5 minutes) are filled forward, so they
    count as 'no change', never as a rise.
    """
    close = auto.read_closes(get_engine(), since=pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days))
    if close.empty:
        return None
    close = close.ffill()
    # show foreign-currency pairs in pounds; one rate for the whole window, so percentage moves are unchanged
    close = close * gbp_rates(close)
    close.index = close.index.tz_convert("Europe/London")
    return close


def longest(col):
    a = col.to_numpy()
    if len(a) == 0:
        return 0
    idx = np.arange(len(a))
    reset = np.maximum.accumulate(np.where(~a, idx, -1))
    return int((idx - reset).max())


def window_stats(close, n):
    w = close.iloc[-(n + 1):].dropna(axis=1)      # drop coins listed mid-window
    d = w.diff().iloc[1:]
    ups, downs, flats = d > 0, d < 0, d == 0
    streak = ups.iloc[::-1].astype(int).cumprod().sum()
    gain = pd.Series(
        {c: (w[c].iloc[-1] / w[c].iloc[-1 - int(streak[c])] - 1) * 100 for c in w.columns}
    )
    if BTC in close.columns and not close[BTC].iloc[-(n + 1):].isna().any():
        b = close[BTC].iloc[-(n + 1):]
        btc_gain = pd.Series(
            {c: (b.iloc[-1] / b.iloc[-1 - int(streak[c])] - 1) * 100 for c in w.columns}
        )
    else:
        btc_gain = pd.Series(np.nan, index=w.columns)
    return pd.DataFrame(
        {
            "up_bars": ups.sum(),
            "down_bars": downs.sum(),
            "flat_%": (100 * flats.mean()).round(0),
            "up_%": (100 * ups.mean()).round(0),
            "current_up_streak": streak,
            "current_streak_gain_%": gain.round(2),
            "btc_change_same_period_%": btc_gain.round(2),
            "longest_up_streak": ups.apply(longest, axis=0),
            "window_change_%": ((w.iloc[-1] / w.iloc[0] - 1) * 100).round(2),
            "last_price_gbp": w.iloc[-1],
        }
    )


def btc_relations(close, n_ret, step):
    """How each coin's returns relate to Bitcoin's.

    step = bars per return (1 = 5 min, 3 = 15 min, 12 = 1 hour).
    btc_corr         correlation of returns (1 = move together, 0 = unrelated,
                     negative = opposite)
    btc_beta         typical % move of the coin per 1% move in Bitcoin
    btc_lead_corr    coin's return vs Bitcoin's return one interval EARLIER
                     (clearly above 0 suggests the coin follows Bitcoin)
    same_direction_% share of intervals, where both moved, that moved the same way
    """
    if BTC not in close.columns:
        return None
    c = close.iloc[(len(close) - 1) % step::step]
    r = c.pct_change(fill_method=None).iloc[1:]
    r = r.replace([np.inf, -np.inf], np.nan).iloc[-n_ret:]
    b = r[BTC]
    out = pd.DataFrame(
        {
            "btc_corr": r.corrwith(b),
            "btc_beta": r.apply(lambda col: col.cov(b)) / b.var(),
            "btc_lead_corr": r.apply(lambda col: col.corr(b.shift(1))),
        }
    )
    sgn = np.sign(r).mul(np.sign(b), axis=0)
    moved = (sgn != 0) & sgn.notna()
    out["same_direction_%"] = 100 * (sgn > 0).sum() / moved.sum().replace(0, np.nan)
    return out.round(2)


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return centre - half, centre + half


@st.cache_data(ttl=300)
def transitions(_close, stamp, max_k):
    """One row per 5-minute change with:
    streak     up-streak before the bar (capped at max_k)
    gain_pct   % gained so far during that streak
    next_pct   % change of this bar
    further_pct  % the price rises from here before the streak breaks
                 (0 if this bar is not a rise)
    m30_pct      % change over the next 30 minutes (6 bars)
    h1_pct       % change over the next hour (12 bars)
    """
    parts = []
    btc = (
        _close[BTC].to_numpy(dtype=float)
        if BTC in _close.columns
        else np.full(len(_close), np.nan)
    )
    for p in _close.columns:
        c = _close[p].to_numpy(dtype=float)
        n = len(c) - 1
        if n < 2:
            continue
        d = np.diff(c)
        ups = d > 0
        idx = np.arange(n)
        run = idx - np.maximum.accumulate(np.where(~ups, idx, -1))
        before = np.concatenate(([0], run[:-1]))      # ups in a row before bar
        runr = idx - np.maximum.accumulate(np.where(~ups[::-1], idx, -1))
        fwd = runr[::-1]                              # ups in a row from this bar
        start = idx - before
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = (c[idx] / c[start] - 1) * 100
            nxt = (c[idx + 1] / c[idx] - 1) * 100
            further = (c[idx + fwd] / c[idx] - 1) * 100
            btc_gain = (btc[idx] / btc[start] - 1) * 100
        further = np.where(idx + fwd >= n, np.nan, further)   # run may still be going
        ahead = {}
        for name, bars in (("m30_pct", 6), ("h1_pct", 12)):   # NaN where that much time hasn't passed yet
            v = np.full(n, np.nan)
            if n >= bars:
                with np.errstate(divide="ignore", invalid="ignore"):
                    v[: n - bars + 1] = (c[bars : n + 1] / c[: n - bars + 1] - 1) * 100
            ahead[name] = v
        valid = ~np.isnan(d) & ~np.isnan(gain)
        parts.append(
            pd.DataFrame(
                {
                    "product": p,
                    "streak": np.minimum(before, max_k)[valid],
                    "bar": idx[valid].astype("int32"),
                    "gain_pct": gain[valid].astype("float32"),
                    "next_pct": nxt[valid].astype("float32"),
                    "further_pct": further[valid].astype("float32"),
                    "m30_pct": ahead["m30_pct"][valid].astype("float32"),
                    "h1_pct": ahead["h1_pct"][valid].astype("float32"),
                    "btc_gain_pct": btc_gain[valid].astype("float32"),
                    "up": ups[valid].astype(int),
                    "flat": (d == 0)[valid].astype(int),
                }
            )
        )
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def similar(t_up, x):
    """Observations whose streak gain was within about +/-25% of x."""
    band = max(abs(x) * 0.25, 0.05)
    return t_up[(t_up["gain_pct"] >= x - band) & (t_up["gain_pct"] <= x + band)]


def summarise(sub):
    if sub.empty:
        return None
    nxt = sub["next_pct"]
    fur = sub["further_pct"].dropna()
    rises = nxt[nxt > 0]
    cont = fur[fur > 0]
    ahead = {}
    for name in ("m30", "h1"):
        v = sub[f"{name}_pct"].dropna()
        ahead.update({f"{name}_n": len(v), f"{name}_p_up": 100 * (v > 0).mean() if len(v) else np.nan,
                      f"{name}_mean": v.mean(), f"{name}_median": v.median()})
    return {
        **ahead,
        "n": len(sub),
        "p_up": 100 * sub["up"].mean(),
        "next_median": nxt.median(),
        "next_mean": nxt.mean(),
        "next_p25": nxt.quantile(0.25),
        "next_p75": nxt.quantile(0.75),
        "rise_median": rises.median() if len(rises) else np.nan,
        "further_median": fur.median() if len(fur) else np.nan,
        "further_mean": fur.mean() if len(fur) else np.nan,
        "cont_median": cont.median() if len(cont) else np.nan,
    }


# ------------------------------------------------- paper trading helpers
@st.cache_data(ttl=300)
def load_spreads(days):
    """Average bid/ask spread per coin over ALL history: recent snapshots plus the hourly summaries."""
    return auto.sql_spread_table(get_engine())


STRATEGY_SQL = (
    "CREATE TABLE IF NOT EXISTS paper_strategy ("
    "name TEXT PRIMARY KEY, params TEXT NOT NULL, "
    "started_at TIMESTAMPTZ NOT NULL DEFAULT now())"
)


def load_strategies():
    with get_engine().begin() as conn:
        conn.execute(text(STRATEGY_SQL))
        return pd.read_sql(
            text("SELECT name, params, started_at FROM paper_strategy ORDER BY started_at"),
            conn,
        )


def save_strategy(name, cfg):
    """Start a live paper tracker. The start time is fixed when it is first saved."""
    with get_engine().begin() as conn:
        conn.execute(text(STRATEGY_SQL))
        res = conn.execute(
            text(
                "INSERT INTO paper_strategy (name, params) VALUES (:n, :p) "
                "ON CONFLICT (name) DO NOTHING"
            ),
            {"n": name, "p": json.dumps(cfg)},
        )
    return res.rowcount == 1


def delete_strategy(name):
    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM paper_strategy WHERE name = :n"), {"n": name})


@st.cache_resource
def get_auto_store(prefix="auto"):
    return auto.SqlAutoStore(get_engine(), prefix)


def _uk(ts):
    return pd.to_datetime(ts, utc=True).tz_convert("Europe/London")


def _follow_widgets(prefix, candidates, d_mode, d_coins, area=None):
    """Coins-to-follow controls. Returns (mode, picked coins)."""
    box = area or st
    modes = list(FOLLOW_MODES)
    mode = box.radio("Coins to follow", modes, index=modes.index(d_mode) if d_mode in modes else 0,
                     format_func=FOLLOW_MODES.get, key=f"{prefix}_fmode")
    picked = []
    if mode != "all":
        opts = sorted(set(candidates) | set(d_coins))
        picked = box.multiselect(
            "Pick coins", opts, default=[c for c in d_coins if c in opts], key=f"{prefix}_fcoins",
            help="The list shows coins that pass your price and trading filters now. A picked coin that later stops "
            "passing them is skipped until it does again.")
    n_eff = len(apply_follow(candidates, mode, picked))
    box.caption(f"{n_eff} of {len(candidates)} coins would be followed right now.")
    return mode, picked


def money(v):
    return f"{'-' if v < 0 else ''}£{abs(v):,.2f}"


def render_planner(res, key, reserve=None, margin=None, slots=None):
    """Spread a real reserve across the expected peak number of coins."""
    st.markdown("**Reserve planner: what would my reserve earn?**")
    c1, c2, c3, c4 = st.columns(4)
    if reserve is None:
        reserve = c1.number_input("Your reserve (£)", 1.0, 10000000.0, 100.0, 10.0, key=f"{key}_res")
    else:
        c1.metric("Your reserve", money(reserve), help="Set in the test settings above.")
    if margin is None:
        margin = c2.number_input("Safety margin over expected peak (%)", 0.0, 200.0, 10.0, 5.0, key=f"{key}_margin")
    elif slots:
        c2.metric("Coins held at once", slots, help="You chose this number in the test settings, so no safety margin is added.")
    else:
        c2.metric("Safety margin", f"{margin:g}%", help="Set in the test settings above.")
    length = c3.number_input("Period length", 1, 1000, 24, key=f"{key}_len")
    unit = c4.selectbox("Period unit", ["hours", "days"], key=f"{key}_unit")
    hours = length * (24 if unit == "days" else 1)
    handling_options = {
        "Fixed stake (profit not reinvested)": None,
        "Compounded: resize stakes after every trade": 0,
        "Compounded: resize stakes every hour": 1,
        "Compounded: resize stakes every day": 24,
    }
    handling = st.selectbox(
        "Profit handling",
        list(handling_options),
        key=f"{key}_handling",
        help="Compounded means profit (or loss) is added to the reserve and re-divided equally "
        "across the same number of coins, so every stake grows or shrinks with the reserve.",
    )
    reinvest = handling_options[handling]
    ceiling = 0.0
    if reinvest is not None:
        ceiling = st.number_input(
            "Maximum reserve for compounding (£, 0 = no limit)", 0.0, 1000000000.0, 0.0, 10.0,
            key=f"{key}_ceiling",
            help="The reserve stops growing at this amount. Once reached, stakes stay level and any "
            "further profit is set aside instead of reinvested.",
        )
    plan = plan_reserve(
        res, reserve, margin, hours, reinvest_hours=reinvest,
        max_reserve=ceiling if reinvest is not None and ceiling > 0 else None, slots=slots or None,
    )
    if plan is None:
        st.info("Needs at least one closed trade in this run before a plan can be worked out.")
        return
    m = st.columns(4)
    m[0].metric(
        "Coins you can hold at once", plan["slots"],
        help=(f"You chose {slots} coins." if slots else
              f"Expected peak of {res['peak']} coins plus {margin:g}% = {plan['peak_with_margin']:.1f}, rounded up."),
    )
    m[1].metric("Stake per coin", money(plan["stake"]), help="Your reserve divided equally across those coins.")
    m[2].metric(f"Expected trades in {length} {unit}", f"{plan['expected_trades']:.0f}")
    if reinvest is None and plan["capped"]:
        st.warning(
            f"At this loss rate the strategy would use up the whole reserve before {length} {unit} "
            f"are over (uncapped it would lose {money(-plan['expected_net_uncapped'])}), so the loss is "
            "shown as the full reserve."
        )
    if reinvest is None:
        m[3].metric(
            f"Expected net profit / loss in {length} {unit}", money(plan["expected_net"]),
            delta=f"{plan['expected_return_on_reserve']:+.2f}% of reserve",
        )
        st.caption(
            f"Range from uncertainty in the average return per trade alone: "
            f"{money(plan['net_low'])} to {money(plan['net_high'])}. "
            f"Before costs the strategy would earn {money(plan['expected_gross'])}; spread and fees take "
            f"{money(plan['expected_costs'])}. If the measured window repeated exactly, the result would be "
            f"{money(plan['window_repeat_net'])}."
        )
    else:
        m[3].metric(
            f"Expected net profit / loss in {length} {unit} (compounded)", money(plan["compound_net"]),
            delta=f"{plan['compound_return_on_reserve']:+.2f}% of reserve",
        )
        st.caption(
            f"Reserve would go from {money(reserve)} to about {money(plan['compound_final_reserve'])}, "
            f"and the stake per coin from {money(plan['stake'])} to about {money(plan['compound_final_stake'])}. "
            f"Range from uncertainty in the average return alone: {money(plan['compound_low'])} to "
            f"{money(plan['compound_high'])}. Without compounding the same period would give "
            f"{money(plan['expected_net'])}, so reinvesting changes the result by "
            f"{money(plan['compound_net'] - plan['expected_net'])}. Losses compound too: a negative "
            "average return shrinks the reserve faster the longer the period."
        )
        if ceiling > 0:
            if ceiling <= reserve:
                st.caption("The ceiling is not above your starting reserve, so nothing is reinvested and all profit is set aside.")
            elif plan["cap_reached_after_hours"] is not None:
                st.caption(
                    f"The reserve reaches the {money(ceiling)} ceiling after about "
                    f"{plan['cap_reached_after_hours'] / 24:.1f} days. From then on stakes stay level and "
                    f"{money(plan['compound_set_aside'])} of profit is set aside; it is included in the net figure above."
                )
            else:
                st.caption(f"The reserve does not reach the {money(ceiling)} ceiling within this period.")
        st.caption(
            "Compounding assumes the same average return per trade holds as stakes grow. Bigger stakes in "
            "thinly traded coins move the price against you, so treat long compounded projections as an "
            "upper bound."
        )
    st.caption(
        f"Based on {plan['window_hours']:.0f} hours of results. Trades per hour and the peak number of coins "
        "held will change from day to day, so check a few windows. If more coins qualify at once than your "
        "slots, the extra signals cannot be funded. Coinbase also sets a minimum order size per coin, and "
        "larger stakes in thinly traded coins will move the price against you."
    )
    if plan["thin_data"]:
        st.warning("Fewer than 30 closed trades in this window, so the average return is very uncertain.")


def render_results(res):
    """Show one paper-trading run (backtest or live)."""
    trades, s = res["trades"], res["stats"]
    if trades.empty:
        st.info("No trades matched these criteria in this window. Try loosening the entry thresholds.")
        return
    st.caption(
        f"{res['coins']} coins eligible. Window: {res['window_start']:%d %b %H:%M} "
        f"to {res['window_end']:%d %b %H:%M} UK time. £{STAKE:.0f} is invested in each coin bought."
    )

    st.markdown("**Reserve you would need**")
    r = st.columns(4)
    r[0].metric(
        "Peak coins held at once", res["peak"],
        help=f"At the busiest moment ({res['peak_at']:%d %b %H:%M}) this many positions "
        f"were open together. The reserve needed is this number x £{STAKE:.0f}.",
    )
    r[1].metric("Reserve needed", f"£{res['peak'] * STAKE:,.0f}")
    r[2].metric("Held right now", res["current"])
    r[3].metric("Average held at once", f"{res['average']:.1f}")

    if res.get("capped_at"):
        u = res["uncapped"] or {}
        st.warning(
            f"Reserve cap in force: at most {res['capped_at']} coins (£{res['capped_at'] * STAKE:,.0f}) held at once. "
            f"{res['blocked']} qualifying signal-bar(s) were turned away because every slot was full "
            "(a coin still qualifying on the next bar counts again). "
            f"With no cap, the same rules would have peaked at {u.get('peak', 0)} coins and made "
            f"{'-' if u.get('total_pnl', 0) < 0 else '+'}£{abs(u.get('total_pnl', 0)):.2f} on £1 stakes "
            f"({u.get('trades', 0)} closed trades) versus "
            f"{'-' if res['total_pnl'] < 0 else '+'}£{abs(res['total_pnl']):.2f} with the cap."
        )
    st.markdown("**Expected return per £1 trade, after spread and fees**")
    if s is None:
        st.info(f"{len(trades)} position(s) bought, none sold yet, so no return figures yet.")
    else:
        m = st.columns(5)
        m[0].metric("Closed trades", s["trades"])
        m[1].metric("Win rate", f"{s['win_rate']:.0f}%")
        m[2].metric("Expected net return", f"{s['net_mean']:+.3f}%")
        m[3].metric("Average gross move", f"{s['gross_mean']:+.3f}%")
        m[4].metric("Average spread cost", f"-{s['spread_cost']:.3f}%")
        ci = s["ci95"]
        st.caption(
            f"Mean net return per trade {s['net_mean']:+.3f}%"
            + (f", 95% range {s['net_mean'] - ci:+.3f}% to {s['net_mean'] + ci:+.3f}%" if ci == ci else "")
            + f". Median {s['net_median']:+.3f}%, best {s['best']:+.2f}%, worst {s['worst']:+.2f}%, "
            f"average hold {s['avg_hold_min']:.0f} minutes. If the range includes 0, "
            "the strategy has not shown an edge over its costs."
        )
        t = st.columns(3)
        t[0].metric("Total profit / loss", f"{'-' if res['total_pnl'] < 0 else '+'}£{abs(res['total_pnl']):.2f}")
        t[1].metric("Return on peak reserve", f"{res['return_on_reserve']:+.2f}%")
        t[2].metric("Still open", s["open"])

    st.markdown("**Running total of coins held at once** (each is £1 of reserve in use)")
    st.line_chart(res["conc"]["open_positions"])
    st.markdown("**Cumulative profit / loss (£)**")
    st.line_chart(res["conc"]["pnl_gbp"])

    closed = trades[~trades["open"]]
    if not closed.empty:
        a, b = st.columns(2)
        a.markdown("**Why positions were sold**")
        a.dataframe(
            closed.groupby("reason")
            .agg(trades=("net_pct", "size"), avg_net_pct=("net_pct", "mean"))
            .round(3),
            use_container_width=True,
        )
        b.markdown("**Result by coin**")
        b.dataframe(by_coin(trades), use_container_width=True)

    op = res["open_positions"]
    if not op.empty:
        st.markdown("**Open positions now**")
        o = op[["coin", "entry_ts", "hold_bars", "streak", "signal_gain_pct", "net_pct"]].copy()
        o["hold_minutes"] = o.pop("hold_bars") * 5
        st.dataframe(
            o.rename(columns={"entry_ts": "bought", "net_pct": "unrealised_net_%"}).round(
                {"signal_gain_pct": 3, "unrealised_net_%": 3}
            ),
            use_container_width=True,
        )
    if not closed.empty:
        with st.expander("Trade log (latest 200)"):
            lg = closed.sort_values("exit_ts", ascending=False).head(200).copy()
            lg["hold_minutes"] = lg["hold_bars"] * 5
            st.dataframe(
                lg[["coin", "entry_ts", "exit_ts", "hold_minutes", "gross_pct", "spread_pct", "net_pct", "reason"]].round(
                    {"gross_pct": 3, "spread_pct": 3, "net_pct": 3}
                ),
                use_container_width=True,
            )


# ------------------------------------------------------------------ sidebar
st.title("Crypto 5-minute tracker (prices in pounds)")

days = st.sidebar.slider(
    "Days of raw history to load", 1, 2, 2,
    help=f"Raw 5-minute data is kept for {retention.KEEP_HOURS} hours only. Older history is in the History archive tab.",
)
close = load_closes(days)
if close is None:
    st.warning("No data in the database yet. Run crypto_to_db.py first.")
    st.stop()

# Remove coins worth less than the minimum, now or at the start of the loaded data
MIN_PRICE_OPTIONS = {
    "1 penny (£0.01)": 0.01,
    "1/10 penny (£0.001)": 0.001,
    "1/100 penny (£0.0001)": 0.0001,
    "1/1000 penny (£0.00001)": 0.00001,
}
def _manual_min(box, key, floor, start_value, on_default=False):
    """Optional typed-in minimum price in £. Returns the value, or None when the box is not ticked.

    A value below `floor` (the sidebar minimum) is raised to it, because a tab or a run can only be stricter.
    """
    if not box.checkbox("Type my own minimum price", value=bool(on_default), key=f"{key}_man",
                        help="Use any price you like instead of one of the four steps. It stays as you set it."):
        return None
    v = box.number_input("Minimum price (£)", min_value=0.0, value=float(max(start_value, 0.0)), step=0.0001,
                         format="%.8f", key=f"{key}_manv")
    if v < floor:
        box.caption(f"Raised to £{floor:.8f}, the sidebar minimum.")
        v = floor
    return float(v)


MIN_PRICE = MIN_PRICE_OPTIONS[
    st.sidebar.select_slider(
        "Exclude coins priced below",
        options=list(MIN_PRICE_OPTIONS),
        value="1/1000 penny (£0.00001)",
        help="A coin is removed everywhere if its current price OR its price at "
        "the start of the loaded history is below this.",
    )
]
_sb_manual = _manual_min(st.sidebar, "sb_minp", 0.0, MIN_PRICE)
if _sb_manual is not None:
    MIN_PRICE = _sb_manual


def _preset_opts():
    """The four steps at or above the sidebar minimum, plus the sidebar minimum itself if it is a typed-in value."""
    opts = {k: v for k, v in MIN_PRICE_OPTIONS.items() if v >= MIN_PRICE}
    if MIN_PRICE not in opts.values():
        opts[f"Sidebar minimum (£{MIN_PRICE:g})"] = MIN_PRICE
    return dict(sorted(opts.items(), key=lambda kv: -kv[1]))
_start_price = close.bfill().iloc[0]
_now_price = close.iloc[-1]
_keep = (_start_price >= MIN_PRICE) & (_now_price >= MIN_PRICE)
if (~_keep).any():
    st.sidebar.caption(f"{int((~_keep).sum())} coin(s) excluded for price below £{MIN_PRICE:.6f}.")
close = close.loc[:, _keep]
if close.shape[1] == 0:
    st.warning("No coins left after the minimum-price filter.")
    st.stop()

WINDOWS = {"1 hour": 12, "3 hours": 36, "6 hours": 72, "12 hours": 144, "24 hours": 288}
win_label = st.sidebar.selectbox("Ranking window (latest)", list(WINDOWS), index=2)
n_bars = min(WINDOWS[win_label], len(close) - 1)
low = st.sidebar.number_input(
    "Show coins priced at least (£)", 0.0, 1000000.0, 0.0005, step=0.0001, format="%.6f"
)
high = st.sidebar.number_input(
    "Show coins priced at most (£)", 0.0, 1000000.0, 1000000.0, step=1.0, format="%.4f"
)
max_flat = st.sidebar.slider(
    "Ignore coins with more than this % of unchanged bars", 0, 100, 40
)
streak_target = st.sidebar.slider("Highlight up-streak of at least (bars)", 2, 12, 4)
CORR_WINDOWS = {"6 hours": 72, "24 hours": 288, "3 days": 864, "All loaded": None}
CORR_STEPS = {"5 minutes": 1, "15 minutes": 3, "1 hour": 12}
corr_window = st.sidebar.selectbox("Bitcoin correlation window", list(CORR_WINDOWS), index=1)
corr_step_label = st.sidebar.selectbox(
    "Correlation interval", list(CORR_STEPS), index=1,
    help="Longer intervals reduce distortion from coins that trade only occasionally.",
)
corr_step = CORR_STEPS[corr_step_label]
corr_bars = CORR_WINDOWS[corr_window] or len(close)
corr_n_ret = max(corr_bars // corr_step, 2)

stats = window_stats(close, n_bars)
stats = stats[
    (stats["last_price_gbp"] >= low)
    & (stats["last_price_gbp"] <= high)
    & (stats["flat_%"] <= max_flat)
]
st.caption(
    f"Latest bar: {close.index[-1]:%d %b %Y %H:%M} UK time. "
    f"Each bar = {BAR_MIN} minutes; a streak of 6 = 30 minutes of rises."
)

rel = btc_relations(close, corr_n_ret, corr_step)
if rel is None:
    st.sidebar.warning(f"{BTC} not found in the database, so Bitcoin columns are hidden.")
elif corr_n_ret < 20:
    st.sidebar.warning("Few observations in this window; correlations are unreliable.")

tab1, tab2, tab3, tab4, short_main, tab5 = st.tabs(
    ["Consistency ranking", "Single coin", "Continuation odds", "Paper trading", "Shorting", "History archive"]
)

# --------------------------------------------------------------------- tab 1
with tab1:
    view = st.radio(
        "Show",
        ["Highlighted streaks", "Most consistent risers", "Most consistent fallers"],
        horizontal=True,
    )
    if view == "Highlighted streaks":
        table = stats[stats["current_up_streak"] >= streak_target].sort_values(
            ["current_up_streak", "up_%"], ascending=False
        )
    elif view == "Most consistent risers":
        table = stats.sort_values(["up_%", "longest_up_streak"], ascending=False)
    else:
        table = stats.sort_values("up_%", ascending=True)

    table = table.copy()
    table["streak_minutes"] = table["current_up_streak"] * BAR_MIN
    if rel is not None:
        table = table.join(rel)
        st.caption(
            f"Bitcoin columns use {corr_step_label} returns over the last {corr_window.lower()}. "
            "btc_corr: 1 = moves with Bitcoin, 0 = unrelated, negative = opposite. "
            "btc_beta: coin's % move per 1% Bitcoin move. btc_lead_corr well above 0 "
            "suggests the coin follows Bitcoin a moment later. "
            "btc_change_same_period_% is Bitcoin's move over the same time as the coin's streak: "
            "a coin rising while Bitcoin is flat or falling is moving on its own."
        )
    st.write(f"{len(table)} coins")

    def shade(row):
        colour = (
            "background-color: #c8f7c5"
            if row["current_up_streak"] >= streak_target
            else ""
        )
        return [colour] * len(row)

    st.dataframe(table.style.apply(shade, axis=1), use_container_width=True)

# --------------------------------------------------------------------- tab 2
with tab2:
    pick = st.selectbox("Product", sorted(close.columns))
    span = st.radio(
        "Range", ["Last 6 hours", "Last 24 hours", "All loaded days"], horizontal=True
    )
    bars = {"Last 6 hours": 72, "Last 24 hours": 288}.get(span, len(close))
    s = close[[pick]].iloc[-bars:].rename(columns={pick: "close_gbp"}).copy()
    s["change_gbp"] = s["close_gbp"].diff()
    s["change_%"] = (s["close_gbp"].pct_change() * 100).round(3)
    s["direction"] = s["change_gbp"].apply(
        lambda x: "up" if x > 0 else ("down" if x < 0 else "")
    )
    st.line_chart(s["close_gbp"])
    if rel is not None and pick != BTC and pick in rel.index:
        r0 = rel.loc[pick]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Correlation with Bitcoin", f"{r0['btc_corr']:.2f}")
        m2.metric("Beta (move per 1% BTC)", f"{r0['btc_beta']:.2f}")
        m3.metric("Follows BTC one interval later", f"{r0['btc_lead_corr']:.2f}")
        m4.metric("Moves same direction", f"{r0['same_direction_%']:.0f}%")
        st.caption(
            f"Based on {corr_step_label} returns over the last {corr_window.lower()}. "
            "Both lines below start at 100 so you can compare their paths."
        )
        both = close[[pick, BTC]].iloc[-bars:]
        st.line_chart(both / both.iloc[0] * 100)
        cs = close[[pick, BTC]].iloc[(len(close) - 1) % corr_step::corr_step]
        rr = cs.pct_change(fill_method=None)
        roll = rr[pick].rolling(max(12, 288 // corr_step)).corr(rr[BTC])
        st.caption("Rolling correlation with Bitcoin (24-hour window)")
        st.line_chart(roll.iloc[-max(bars // corr_step, 2):])
    st.dataframe(s.iloc[::-1], use_container_width=True)

# --------------------------------------------------------------------- tab 4
with tab4:
    sp = load_spreads(days)
    spreads = dict(zip(sp["product"], sp["avg_spread_pct"]))
    st.caption(
        f"Virtual trading only: no real orders are placed. £{STAKE:.0f} is invested in every coin "
        "that meets your entry criteria and held until one of your closing rules is met. "
        "Costs: you buy at the ask and sell at the bid, so each round trip loses roughly "
        "one average spread for that coin. View 3 finds and re-tunes the thresholds by itself on a virtual reserve as new data arrives. View 1 shows the thresholds it is using now, exactly as it holds them, and predicts how they would perform. View 2 follows a recommendation live. The Shorting tab is a separate copy that bets on falls."
    )
    cand_all = sorted(pick_universe(close, low, high, max_flat, MIN_PRICE))     # coins that can be followed right now
    bt_tab, live_tab, auto_tab = st.tabs(["1. Recommender", "2. Live paper tracker", "3. Automatic recommender"])

    # ------------------------------------------------------- recommender
    with bt_tab:
        st.caption(
            "These are the thresholds the Automatic recommender (view 3) is using now, exactly as it holds them. They are not "
            "rounded or fitted to the search grid: after weighting, a value such as a 5.67% gain cap or a 3.25% take profit is "
            "shown as it is. To change them, change that view's settings. The coins, minimum price and costs come from there too."
        )
        a_store = get_auto_store()
        a_set = a_store.get_settings()
        a_evs = a_store.events() if a_set else []
        real = [e for e in a_evs if e["kind"] == "set_params" and (e["payload"] or {}).get("params")]
        if not a_set or a_set["status"] == "stopped":
            st.info("The automatic recommender is not running. Start it in view 3 and its thresholds appear here.")
        elif not real:
            st.info("The automatic recommender has not found thresholds that hold up yet. It tries at its first re-tune, then every "
                    f"{a_set['retune_every_hours']:g} hours. This view fills in as soon as it adopts some.")
        else:
            ev0 = real[-1]
            pay = ev0["payload"]
            P = Params.from_dict(pay["params"])
            t_set = _uk(ev0["ts"])
            latest_ev = [e for e in a_evs if e["kind"] == "set_params"][-1]["payload"]
            hrs_since = (close.index[-1] - t_set).total_seconds() / 3600
            if not latest_ev.get("params"):
                st.warning(f"The recommender is not buying right now ({latest_ev.get('source', 'stood aside')}). "
                           "These are the last thresholds it used.")
            src = pay.get("source", "auto")
            how = ("your own locked thresholds" if src == "manual" else
                   (f"a weighted blend of {pay.get('blend_n')} recommendation{'s' if pay.get('blend_n') != 1 else ''} "
                    f"({pay.get('blend_count', pay.get('blend_n'))} counted so far)" if pay.get("blended") else "the latest search result"))
            st.success(f"In use since {t_set:%d %b %H:%M} (run {a_set['run_id']}): {how}.")
            tbl = pd.DataFrame([{
                "": "In use",
                "streak ≥ (bars)": None if P.rise_bars else P.min_streak, "rise within (bars)": P.rise_bars, "gain from %": P.min_gain, "gain to %": P.max_gain, "Bitcoin": P.btc_filter,
                "take profit % (net)": P.take_profit, "stop loss %": P.stop_loss, "non-rise bars": P.exit_after_non_rises,
                "max hold (bars)": P.max_hold, "first check (bars)": P.check_bars, "profit by then %": P.check_profit,
                "then every (bars)": P.step_bars, "extra profit each time %": P.step_profit, "wait (bars)": P.entry_delay, "min coin price £": P.min_price,
                "fee % per side": P.fee_pct, "assumed spread %": P.default_spread_pct,
            }])
            raw = pay.get("raw_recommendation")
            if raw:
                tbl = pd.concat([tbl, pd.DataFrame([{
                    "": "Latest raw search result", "streak ≥ (bars)": raw["min_streak"], "gain from %": raw["min_gain"],
                    "gain to %": raw["max_gain"], "Bitcoin": raw["btc_filter"], "take profit % (net)": raw.get("take_profit", 0),
                    "stop loss %": raw["stop_loss"], "non-rise bars": raw.get("exit_after_non_rises", 0), "max hold (bars)": raw.get("max_hold", 0),
                    "first check (bars)": raw.get("check_bars", 0), "profit by then %": raw.get("check_profit", 0),
                    "then every (bars)": raw.get("step_bars", 0), "extra profit each time %": raw.get("step_profit", 0)}])],
                    ignore_index=True)
            st.dataframe(tbl, use_container_width=True, hide_index=True)
            m = st.columns(4)
            if pay.get("train_return_per_day") is not None:
                m[0].metric("Weighted return per day when adopted", f"{pay['train_return_per_day']:+.2f}%")
            if pay.get("test_net_pct") is not None:
                m[1].metric("Net return/trade on its test slice", f"{pay['test_net_pct']:+.3f}%")
            if pay.get("peak_coins") is not None:
                m[2].metric("Peak coins held at once", int(pay["peak_coins"]))
            fm_ = a_set.get("follow_mode", "all")
            fc_ = a_set.get("follow_coins", [])
            m[3].metric("Coins followed", len(pay.get("universe") or []),
                        help="all coins that pass the filters" if fm_ == "all" else
                        (f"only {', '.join(fc_)}" if fm_ == "only" else f"all except {', '.join(fc_)}"))

            st.markdown("**Your reserve**")
            r1, r2, r3 = st.columns(3)
            reserve_in = r1.number_input("Reserve (£)", 1.0, 1000000000.0, float(a_set["reserve"]), 10.0, key="rc_reserve",
                                         help="Money you would set aside. The test itself uses £1 per coin; the planner scales it.")
            margin_in = r2.number_input("Safety margin over the expected peak (%)", 0.0, 200.0, float(a_set["slots_margin_pct"]), 5.0,
                                        key="rc_margin", help="Used when you leave the number of coins at 0.")
            slots_in = int(r3.number_input(
                "Coins held at once (0 = expected peak plus margin)", 0, 1000, int(a_set["slots"] or a_set.get("slots_resolved") or 0),
                key="rc_slots", help="A number here is also the most coins held together."))
            use_adopted = hrs_since >= 6
            predict_on = st.radio(
                "Predict performance on", ["adopted", "all"], index=0 if use_adopted else 1, key="rc_predict", horizontal=True,
                format_func=lambda v: (f"Since these thresholds were adopted, {hrs_since:.1f} h ago (out of sample)" if v == "adopted"
                                       else "All loaded history (flattering)"))
            cfg = {
                "params": {**P.to_dict(), "max_reserve": float(slots_in)},
                "low": a_set["low"], "high": a_set["high"], "max_flat": a_set["max_flat"],
                "follow": {"mode": fm_, "coins": list(fc_)},
                "reserve": float(reserve_in), "margin": float(margin_in), "slots": int(slots_in),
            }
            res = evaluate(close, spreads, cfg, since=t_set if predict_on == "adopted" else None)
            st.subheader("Predicted performance")
            if predict_on == "adopted":
                st.caption(f"Measured from {t_set:%d %b %H:%M}, after the thresholds were chosen, so the data is out of sample. "
                           + ("" if use_adopted else "They were adopted under 6 hours ago, so there may be very few trades. "))
            else:
                st.caption("Measured on all loaded history, including the part the thresholds were tuned on, so it flatters them.")
            if hrs_since < 6 and predict_on == "adopted":
                st.warning("Adopted under 6 hours ago: expect very few trades and a wide range.")
            render_results(res)
            st.divider()
            render_planner(res, "rc", reserve=float(reserve_in), margin=float(margin_in), slots=int(slots_in) or None)

            st.divider()
            st.markdown("**Follow these thresholds live.** Starts a live paper tracker from now, with the values above.")
            name = st.text_input("Name for this strategy", key="rc_name")
            if st.button("Start live tracking from now with these thresholds", key="rc_track"):
                if not name.strip():
                    st.error("Give the strategy a name first.")
                else:
                    snap = res["stats"] or {}
                    cfg_save = {**cfg, "backtest": {
                        "trades": snap.get("trades"), "win_rate": snap.get("win_rate"),
                        "net_mean": snap.get("net_mean"), "peak": res.get("peak"),
                        "window": "since adopted" if predict_on == "adopted" else "all loaded history"}}
                    if save_strategy(name.strip(), cfg_save):
                        st.success("Saved. See the Live paper tracker view. Tracking starts from this moment.")
                    else:
                        st.error("A tracker with that name already exists. Choose another name or stop the old one first.")

    # ------------------------------------------------------------ live
    with live_tab:
        st.caption(
            "Each tracker applies its saved criteria to every new 5-minute bar from the moment you "
            "started it. Nothing is edited after the fact, so it shows how the rules would really have "
            "done. Prices are still bar closes, so use \"wait bars before buying\" for a more cautious test."
        )
        if st.button("Refresh data now"):
            st.cache_data.clear()
            st.rerun()
        strategies = load_strategies()
        if strategies.empty:
            st.info("No live trackers yet. Find a recommendation in the Recommender view, then start one.")
        for _, row in strategies.iterrows():
            cfg2 = json.loads(row["params"])
            started = pd.Timestamp(row["started_at"])
            started = (started.tz_localize("UTC") if started.tzinfo is None else started).tz_convert("Europe/London")
            res2 = evaluate(close, spreads, cfg2, since=started)
            if started < close.index[0]:
                st.warning(
                    f"{row['name']} started {started:%d %b %H:%M}, but raw data older than {close.index[0]:%d %b %H:%M} has "
                    "been rolled into summaries, so its trades before then cannot be replayed. The figures below cover "
                    "the last 48 hours only. The Automation tab keeps its own permanent record.")
            with st.expander(f"{row['name']}  (tracking since {started:%d %b %Y %H:%M})", expanded=True):
                bt = cfg2.get("backtest") or {}
                lv = res2["stats"] or {}
                st.markdown("**Backtest said vs what is happening live**")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "": ["Backtest when saved", "Live since start"],
                            "closed trades": [bt.get("trades"), lv.get("trades", 0)],
                            "win rate %": [bt.get("win_rate"), lv.get("win_rate")],
                            "expected net return per trade %": [bt.get("net_mean"), lv.get("net_mean")],
                            "peak coins held at once": [bt.get("peak"), res2.get("peak")],
                        }
                    ).round(3),
                    use_container_width=True, hide_index=True,
                )
                if bt.get("window"):
                    st.caption(f"Backtest window: {bt['window']}.")
                render_results(res2)
                render_planner(res2, f"lv_{row['name']}", reserve=cfg2.get("reserve"), margin=cfg2.get("margin"),
                               slots=cfg2.get("slots") or None)
                st.write("Criteria:", cfg2["params"])
                if st.button("Stop and delete this tracker", key=f"stop_{row['name']}"):
                    delete_strategy(row["name"])
                    st.rerun()

# --------------------------------------------------------------------- tab 5 (history archive, below)
ABORT_BASIS = {"start": "the starting reserve", "peak": "the highest reserve reached so far"}
NO_EDGE = {"stand_aside": "Stand aside (no new buys)", "keep": "Keep the current thresholds"}


def _auto_form(prefix, d, fresh, short=False):
    """Settings widgets. fresh=True also shows the settings that only apply to a new run."""
    out = {}
    c1, c2, c3 = st.columns(3)
    if fresh:
        out["reserve"] = c1.number_input("Starting reserve (£)", 1.0, 1e9, float(d["reserve"]), 10.0, key=f"{prefix}_reserve")
        out["slots"] = int(c1.number_input(
            "Coins held at once (0 = work it out from the first recommendation)", 0, 1000, int(d["slots"]), key=f"{prefix}_slots"))
        out["slots_margin_pct"] = c1.number_input(
            "Safety margin over the expected peak (%)", 0.0, 200.0, float(d["slots_margin_pct"]), 5.0, key=f"{prefix}_margin")
        _mp = _preset_opts()
        _stored = d.get("min_price")
        _typed = _stored is not None and _stored not in _mp.values() and _stored >= MIN_PRICE
        _cur = _stored if _stored in _mp.values() else MIN_PRICE
        out["min_price"] = _mp[c1.selectbox(
            "Minimum coin price", list(_mp), index=list(_mp.values()).index(_cur), key=f"{prefix}_minprice_{MIN_PRICE}",
            help="Coins priced below this now, or at the start of the data, are never traded. Fixed for the "
            "whole run, so use Restart to change it.")]
        _m = _manual_min(c1, f"{prefix}_minp", MIN_PRICE, _stored if _typed else out["min_price"], on_default=_typed)
        if _m is not None:
            out["min_price"] = _m
    out["stop_buy_pct"] = c2.number_input(
        "Rule 1: stop opening shorts if the reserve falls below (%)" if short else "Rule 1: stop buying if the reserve falls below (%)", 0.0, 100.0, float(d["stop_buy_pct"]), 1.0, key=f"{prefix}_stopbuy",
        help="0 switches this rule off. Nothing new is bought, but open positions keep running to their own exits. "
        "Equity counts cash plus open positions valued at the bid.")
    out["stop_buy_basis"] = c2.selectbox(
        "...of", list(ABORT_BASIS), index=list(ABORT_BASIS).index(d["stop_buy_basis"]),
        format_func=ABORT_BASIS.get, key=f"{prefix}_stopbuy_basis")
    out["sell_all_pct"] = c2.number_input(
        "Rule 2: buy everything back if the reserve falls below (%)" if short else "Rule 2: sell everything if the reserve falls below (%)", 0.0, 100.0, float(d["sell_all_pct"]), 1.0, key=f"{prefix}_sellall",
        help="0 switches this rule off. Every open position is sold at the bid and the run ends.")
    out["sell_all_basis"] = c2.selectbox(
        "...of ", list(ABORT_BASIS), index=list(ABORT_BASIS).index(d["sell_all_basis"]),
        format_func=ABORT_BASIS.get, key=f"{prefix}_sellall_basis")
    if (out["stop_buy_pct"] and out["sell_all_pct"] and out["stop_buy_basis"] == out["sell_all_basis"]
            and out["stop_buy_pct"] <= out["sell_all_pct"]):
        c2.warning("Rule 1 should sit above rule 2, otherwise it never trips first.")
    out["retune_every_hours"] = c3.number_input(
        "Re-tune every (hours)", 1.0, 720.0, float(d["retune_every_hours"]), 1.0, key=f"{prefix}_retune")
    out["min_improvement_day"] = c3.number_input(
        "New thresholds must earn more per day by (% of reserve)", 0.0, 50.0, min(float(d["min_improvement_day"]), 50.0), 0.05,
        key=f"{prefix}_improve",
        help="Stops it flip-flopping between near-identical thresholds. Measured on the probability-weighted return per day.")
    out["blend_on"] = c3.checkbox(
        "Weight each new recommendation against the earlier ones", bool(d.get("blend_on", True)), key=f"{prefix}_blend",
        help="Each valid recommendation raises a count n. The thresholds in use become the old blend x n/(n+1) plus the new "
             "recommendation x 1/(n+1), so after 3 recommendations each counts one third. The count starts again at Restart. "
             "When this is on, the 'must beat the current ones by' box is not used; the blend is adopted if it still passes the safeguards.")
    out["blend_max_n"] = int(c3.number_input(
        "Maximum n for the weighting (0 = no limit)", 0, 1000, int(d.get("blend_max_n", 30)), 1, key=f"{prefix}_blendmax",
        disabled=not out["blend_on"],
        help="n stops rising at this value, so every new recommendation keeps at least 1/(n+1) of the weight and older ones fade "
             "away. With no limit the blend slowly stops reacting to new data."))
    if out["blend_on"]:
        c3.caption("Limit: " + auto.blend_span_text(out["blend_max_n"], out["retune_every_hours"]) + ".")
    out["no_edge_action"] = c3.selectbox(
        "If no recommendation holds up", list(NO_EDGE), index=list(NO_EDGE).index(d["no_edge_action"]),
        format_func=NO_EDGE.get, key=f"{prefix}_noedge")
    out["ask_first"] = c3.checkbox(
        "Alert me when no rules pass", bool(d.get("ask_first", True)), key=f"{prefix}_ask",
        help="When no rules pass the safety checks, you get a phone alert with the most promising ones and the checks they failed. "
             "With no answer it does what you chose above: keeps the current rules, or stands aside after the hours below.")
    out["choice_wait_hours"] = c3.number_input(
        "Hours to wait for my answer", 0.25, 48.0, float(d.get("choice_wait_hours", 1.0)), 0.25, key=f"{prefix}_askwait",
        disabled=not out["ask_first"] or out["no_edge_action"] == "keep")
    with st.expander("Search safeguards and costs"):
        e1, e2, e3 = st.columns(3)
        out["min_trades"] = int(e1.number_input("Minimum trades in the tuning period", 10, 5000, int(d["min_trades"]), 10, key=f"{prefix}_mint"))
        out["min_test_trades"] = int(e1.number_input("Minimum trades in the unseen test period", 5, 5000, int(d["min_test_trades"]), 5, key=f"{prefix}_mintest"))
        out["require_positive"] = e2.checkbox("Average net return must be positive", bool(d["require_positive"]), key=f"{prefix}_pos")
        out["require_significant"] = e2.checkbox(
            "...and still positive at the pessimistic end of its 95% range", bool(d["require_significant"]), key=f"{prefix}_sig")
        efforts = [150, 400, 1000]
        out["effort"] = int(e2.selectbox("Search effort", efforts, index=efforts.index(d["effort"]) if d["effort"] in efforts else 1, key=f"{prefix}_effort"))
        out["entry_delay"] = int(e3.selectbox("Wait this many bars before shorting" if short else "Wait this many bars before buying", [0, 1, 2], index=int(d["entry_delay"]), key=f"{prefix}_delay"))
        out["fee_pct"] = e3.number_input("Trading fee per side (%)", 0.0, 5.0, float(d["fee_pct"]), 0.05, key=f"{prefix}_fee")
        if short:
            out["borrow_pct"] = e3.number_input(
                "Borrowing charge (% at opening and every 4 hours)", 0.0, 5.0, float(d["borrow_pct"]), 0.01, key=f"{prefix}_borrow")
        out["default_spread_pct"] = e3.number_input("Assumed spread if no data (%)", 0.0, 10.0, float(d["default_spread_pct"]), 0.05, key=f"{prefix}_dsp")
    with st.expander("Coins to follow"):
        out["follow_mode"], out["follow_coins"] = _follow_widgets(
            prefix, cand_all, d.get("follow_mode", "all"), list(d.get("follow_coins", [])))
        st.caption("A change applies from the next re-tune (press Re-tune on next run to apply it at once). "
                   "Positions already open keep running to their own exits.")
    return out


def _short_replay(s):
    """What the shorting rules in use would have done on the loaded prices."""
    cfg = {**auto.SHORT_DEFAULTS, **(s or {})}
    used = None
    if s and s["status"] != "stopped":
        used = next((e["payload"] for e in reversed(get_auto_store("short").events())
                     if e["kind"] == "set_params" and e["payload"].get("params")), None)
    if used:
        p, coins = Params.from_dict(used["params"]), [c for c in used["universe"] if c in close.columns]
    else:
        p = auto.manual_params({**cfg, "manual_params": cfg["manual_params"] or auto.SHORT_PARAMS})
        coins = apply_follow(pick_universe(close, low, high, max_flat, MIN_PRICE), cfg["follow_mode"], cfg["follow_coins"])
    t = fast_trades(prepare(close, coins), spreads, p)
    done = t["net"][~t["open"]]
    st.markdown(f"**{'The rules in use' if used else 'The starting rules'}, replayed on the prices loaded now**")
    c = st.columns(4)
    c[0].metric("Coins watched", len(coins))
    c[1].metric("Shorts closed", len(done), help=f"{int(t['open'].sum())} more would still be open")
    c[2].metric("Win rate", f"{100 * (done > 0).mean():.0f}%" if len(done) else "–")
    c[3].metric("Average net return per short", f"{done.mean():+.2f}%" if len(done) else "–")
    st.caption(f"{(close.index[-1] - close.index[0]).total_seconds() / 3600:.0f} hours of prices, after spread, fees and borrowing, "
               "with no limit on how many coins are held at once. That is a short test, so expect it to swing a lot from day to day.")


def _choice_view(prefix, store, s, short):
    """The question asked when no rules pass the safety checks, and the way back to the original checks."""
    act = "shorting" if short else "buying"
    c = s.get("choice")
    if c and s["status"] == "running":
        with st.container(border=True):
            st.markdown("**No rules passed the safety checks**")
            pick = auto.pending_pick(store, s)
            if pick:
                k = pick["payload"]["key"]
                st.success({"keep": "You chose to keep the current rules until the next search.", "aside": "You chose to stand aside."}.get(
                    k, "You chose to relax the checks.") + " It applies on the next run, within about 5 minutes.")
            in_force = bool((auto.active_payload(store.events()) or {}).get("params"))
            carry = in_force and not c.get("deadline")
            if carry:
                st.write("The current rules carry on until a search finds better ones. You don't need to do anything.")
            elif c.get("deadline"):
                st.write(f"The current rules carry on until **{_uk(c['deadline']):%H:%M}**. With no answer by then, new {act} stops.")
            else:
                st.write(f"It isn't {act} at the moment. You can still relax the checks to start it.")
            opts = c["options"]
            for i, o in enumerate(opts or ([c["near"]] if c.get("near") else [])):
                r = o["row"]
                st.markdown(("**Most promising:** " if i == 0 else "**Another option:** ") + o["rule"] + ".")
                st.markdown(f"- Tuning period: {r['train_trades']} trades, averaging {r['train_net_%']:+.2f}% after costs, {r['train_win_%']:.0f}% won\n"
                            f"- Held-back prices: {r['test_trades']} trades"
                            + (f", averaging {r['test_net_%']:+.2f}%" if r["test_trades"] else "")
                            + "\n- **Failed:** " + "; ".join(o["failed"]))
                if opts:
                    k = o["checks"]
                    st.caption(f"Relaxing sets the checks to at least {k['min_trades']} trades in tuning and {k['min_test_trades']} on held-back prices, and "
                               + ("still needs a profit that is unlikely to be luck." if k["require_significant"] else "accepts a profit that could be luck.")
                               + " It stays that way for later searches until you change it back.")
                    if st.button(f"Yes, relax {'that check' if len(o['failed']) == 1 else 'those checks'} and use these rules",
                                 type="primary" if i == 0 else "secondary", key=f"{prefix}_pick_{o['key']}"):
                        auto.choose(store, o["key"])
                        st.rerun()
            if not opts:
                st.write("No rules made money in both periods, even with the checks relaxed, so there is nothing safe to switch to.")
            if in_force:
                k1, k2 = st.columns(2)
                if not carry and k1.button("Keep the current rules until the next search", key=f"{prefix}_pick_keep"):
                    auto.choose(store, "keep")
                    st.rerun()
                if (k1 if carry else k2).button("Stand aside now", key=f"{prefix}_pick_aside"):
                    auto.choose(store, "aside")
                    st.rerun()
    if s.get("strict_checks"):
        was = s["strict_checks"]
        st.warning(f"The safety checks are relaxed: at least {s['min_trades']} trades in tuning and {s['min_test_trades']} on held-back prices"
                   + (", and a profit that could be luck is accepted." if was["require_significant"] and not s["require_significant"] else "."))
        if st.button("Go back to the original checks", key=f"{prefix}_strict"):
            auto.restore_checks(store)
            st.rerun()


def _peak_view(prefix, store, s, acct, slots, reserve, short):
    """The most coins held at once, the stake it gives, and the question asked when every place is full."""
    q, e = s.get("peak_ask"), auto.pending_peak(store, s)
    held = acct.get("peak_held", 0) if acct else 0
    if e:
        to = e["payload"]["to"]
        st.success((f"You chose to keep the peak at {slots}." if to is None else f"You set the peak to {to}.")
                   + " It applies on the next run, within about 5 minutes.")
    elif q and s["status"] == "running":
        with st.container(border=True):
            st.markdown(f"**All {slots} places are full**")
            st.write(f"At {_uk(q['at']):%d %b %H:%M} another coin qualified but there was no room. Raise the peak? "
                     "A higher peak means a smaller stake in each new coin. Coins you already hold keep their stake, "
                     "so extra places open up as those are closed.")
            cols = st.columns(len(q["options"]) + 1)
            for i, o in enumerate(q["options"]):
                if cols[i].button(f"Raise to {o['to']} ({money(o['stake'])} each)", type="primary" if i == 0 else "secondary", key=f"{prefix}_peak_{i}"):
                    auto.choose_peak(store, o["to"])
                    st.rerun()
            if cols[-1].button(f"Keep it at {slots}", key=f"{prefix}_peak_keep"):
                auto.choose_peak(store, None)
                st.rerun()
            st.caption(f"It stays at {slots} unless you raise it. If you keep it, you won't be asked again for {auto.PEAK_SNOOZE_HOURS} hours.")
    with st.expander("Coins held at once and the stake"):
        st.write(f"The reserve is split across the peak: {money(reserve)} / {slots} = **{money(reserve / slots)}** for each new coin. "
                 f"The most held at once in this run is **{held}**.")
        to = st.number_input("Peak (most coins held at once)", 1, 1000, slots, key=f"{prefix}_peak_to")
        if st.button("Change the peak", disabled=int(to) == slots, key=f"{prefix}_peak_set"):
            auto.choose_peak(store, int(to))
            st.rerun()


def _recommender_view(prefix, short=False):
    """One automatic recommender: the original (buys rising coins) or the shorting copy."""
    store = get_auto_store("short" if short else "auto")
    s = store.get_settings()
    begin = auto.start_short if short else auto.start
    sell_all = "Buy everything back" if short else "Sell everything"
    st.caption(
        "A separate recommender that bets on falls. After a big rise it sells coins it has borrowed, then buys them back "
        "later, so it gains if the price drops. It has its own virtual reserve, trades and rules, and runs after every data "
        "collection (about every 5 minutes). The Paper trading tab is not affected. Virtual money only; no real orders are placed."
        if short else
        "The recommender runs by itself after every data collection (about every 5 minutes): it re-tunes the "
        "thresholds when due, trades a virtual reserve with whichever thresholds currently hold up, and has two "
        "separate safety rules: stop buying at one level, sell everything at a lower one. This tab only shows it and sends it instructions. Changes take "
        "effect on its next run, so allow up to about 5 minutes. Virtual money only; no real orders are placed."
    )
    if short:
        st.caption(
            "A short can lose more than its stake, because a price can rise without limit. Prices are checked every 5 minutes, "
            "so a sudden jump can go well past the stop loss. It assumes every coin can be borrowed; many of the smaller ones can't be in real life."
        )
    if short:
        results, rules_box = st.tabs(["1. Shorting dashboard", "2. Shorting recommender"])
        history = results
    else:
        results, rules_box, history = st.container(), st.container(), st.container()
    fresh_defaults = {**(auto.SHORT_DEFAULTS if short else auto.DEFAULTS), **(s or {})}
    if s:
        (fresh_defaults["stop_buy_pct"], fresh_defaults["stop_buy_basis"],
         fresh_defaults["sell_all_pct"], fresh_defaults["sell_all_basis"]) = auto.abort_rules(s)

    if s is None or s["status"] == "stopped":
        with rules_box:
            name = "shorting recommender" if short else "automatic recommender"
            st.info(f"The {name} is not running." if s is None else f"The {name} is stopped.")
            if short:
                results.info("Nothing to show yet. Start it in the Shorting recommender view.")
            if short and s is None:
                p0 = auto.SHORT_PARAMS
                st.write(
                    f"It starts with fixed thresholds, which did well on a year of Binance prices: short a coin that has risen "
                    f"{p0['min_gain']:g}% or more without a pause, and buy it back after {p0['max_hold'] * BAR_MIN / 60:g} hours, "
                    f"or sooner if it rises another {p0['stop_loss']:g}%. You can change them once it is running.")
            form = _auto_form(f"{prefix}_new", fresh_defaults, fresh=True, short=short)
            st.caption(
                f"It will use the sidebar's price filters at the moment you start: £{low:g} to £{high:g}, at most "
                f"{max_flat}% unchanged bars. The minimum coin price is the one chosen above."
            )
            if st.button(f"Start {name}", type="primary", key=f"{prefix}_start"):
                begin(store, {**form, "low": low, "high": high, "max_flat": max_flat})
                st.rerun()
    else:
        run_id = int(s["run_id"])
        acct = store.get_account()
        eq = store.equity(run_id)
        trades_a = store.trades(run_id)
        reserve = float(s["reserve"])
        slots = int(s["slots"] or s["slots_resolved"] or 0)
        equity_now = float(eq["equity"].iloc[-1]) if len(eq) else reserve
        peak_eq = float(acct["peak_eq"]) if acct else reserve
        stop_pct, stop_basis, sell_pct, sell_basis = auto.abort_rules(s)
        stop_level = stop_pct / 100 * (reserve if stop_basis == "start" else peak_eq)
        sell_level = sell_pct / 100 * (reserve if sell_basis == "start" else peak_eq)

        with results:
            if s["status"] == "running":
                st.success(f"Running since {_uk(s['started_at']):%d %b %H:%M} (run {run_id}).")
            elif s["status"] == "paused":
                st.warning(f"Paused: no new coins are {'shorted' if short else 'bought'}; open positions still run to their own exits.")
            elif s["status"] == "buying_stopped":
                st.warning(
                    f"{'Shorting' if short else 'Buying'} stopped at {_uk(s['buy_stop_ts']):%d %b %H:%M}: {s['buy_stop_reason']}. Open positions still run "
                    "to their own exits, and the sell-everything rule is still watching. Press Resume to carry on.")
            elif s["status"] == "aborted":
                st.error(f"Aborted at {_uk(s['abort_ts']):%d %b %H:%M}: {s['abort_reason']}")
            m = st.columns(4) + st.columns(4) if short else st.columns(8)
            m[0].metric("Reserve now (equity)", money(equity_now), delta=f"{100 * (equity_now / reserve - 1):+.2f}%")
            m[1].metric("Starting reserve", money(reserve))
            m[2].metric("Highest reserve", money(peak_eq))
            m[3].metric(
                "Stop-shorting level" if short else "Stop-buying level", money(stop_level) if stop_pct > 0 else "off",
                help=f"{stop_pct:g}% of {ABORT_BASIS[stop_basis]}")
            m[4].metric(
                "Buy-back level" if short else "Sell-everything level", money(sell_level) if sell_pct > 0 else "off",
                help=f"{sell_pct:g}% of {ABORT_BASIS[sell_basis]}")
            m[5].metric("Coins held / peak", f"{len(acct['open']) if acct else 0} / {slots or '–'}",
                        help=f"Most held at once in this run: {acct.get('peak_held', 0) if acct else 0}. The peak is the most it may hold.")
            m[6].metric("Stake per new coin", money(reserve / slots) if slots else "–", help="The starting reserve divided by the peak.")
            m[7].metric("Number of trades", len(trades_a) + (len(acct["open"]) if acct else 0),
                        help=f"{'Shorts opened' if short else 'Buys made'} in this run: {len(trades_a)} closed and {len(acct['open']) if acct else 0} still open")
            if not slots:
                st.info("Waiting for the first recommendation that holds up; the number of coins to hold is worked out from it.")

            if len(eq):
                ch = eq.assign(ts=eq["ts"].dt.tz_convert("Europe/London")).set_index("ts")[["equity"]].rename(columns={"equity": "Reserve (equity)"})
                for _lab, _pct, _basis in (("Stop-shorting level" if short else "Stop-buying level", stop_pct, stop_basis),
                                           ("Buy-back level" if short else "Sell-everything level", sell_pct, sell_basis)):
                    if _pct > 0:
                        ch[_lab] = (
                            reserve * _pct / 100 if _basis == "start"
                            else np.maximum(ch["Reserve (equity)"].cummax(), reserve) * _pct / 100
                        )
                st.line_chart(ch)

        with rules_box:
            _choice_view(prefix, store, s, short)
            if slots:
                _peak_view(prefix, store, s, acct, slots, reserve, short)
            st.markdown("**Controls**")
            b1, b2, b3, b4 = st.columns(4)
            if s["status"] == "running" and b1.button("Pause (stop new shorts)" if short else "Pause (stop new buys)", key=f"{prefix}_pause"):
                auto.pause(store)
                st.rerun()
            if s["status"] == "paused" and b1.button("Resume", key=f"{prefix}_resume"):
                auto.resume(store)
                st.rerun()
            if s["status"] == "buying_stopped" and b1.button("Resume shorting" if short else "Resume buying", key=f"{prefix}_resume_buy"):
                auto.resume_buying(store)
                st.rerun()
            if s["status"] in ("running", "paused", "buying_stopped"):
                sure = b2.checkbox("Confirm abort", key=f"{prefix}_abort_sure")
                if b2.button(f"Abort now ({sell_all.lower()})", disabled=not sure, key=f"{prefix}_abort"):
                    auto.abort_now(store)
                    st.rerun()
            if s["status"] in ("running", "paused", "buying_stopped") and b3.button("Re-tune on next run", key=f"{prefix}_retune"):
                auto.update_settings(store, force_retune=True)
                st.rerun()
            if b4.button("Stop completely", key=f"{prefix}_stop"):
                auto.stop(store)
                st.rerun()
            if s["status"] == "aborted":
                st.caption(f"An abort {'buys everything back' if short else 'sells everything'} at the next bar and nothing more is {'shorted' if short else 'bought'}. Restart below for a fresh reserve.")
            elif s["status"] in ("running", "paused", "buying_stopped"):
                st.caption("Abort, pause and resume are applied by the job on its next run, within about 5 minutes. "
                           "After resuming, that rule stays off until the reserve is back above its level.")

            with st.expander("Thresholds in force and the last re-tune", expanded=True):
                st.caption(f"Minimum coin price: £{float(s['min_price']):.5f}. It was fixed when this run started; use Restart to change it.")
                events = store.events()
                pay = auto.active_payload(events)
                set_at = next((e["ts"] for e in reversed(events) if e["kind"] == "set_params"), None)
                if not pay or not pay.get("params"):
                    src = (pay or {}).get("source", "start")
                    st.write({"start": "Not yet: waiting for the first recommendation.", "aside": "Standing aside: no recommendation held up on the unseen test period.",
                              "pause": "Paused."}.get(src, "No thresholds in force."))
                else:
                    p_ = pay["params"]
                    st.write(
                        f"Source: **{pay.get('source')}** (set {_uk(set_at):%d %b %H:%M}). {'Short' if short else 'Buy'} when a coin has risen "
                        + (f"{p_['min_gain']:g}% to {p_['max_gain']:g}% above its lowest price of the last {auto.span(p_['rise_bars'])}" if p_.get("rise_bars") else
                           f"at least {p_['min_streak']} bars in a row, gaining {p_['min_gain']:g}% to {p_['max_gain']:g}%")
                        + f", Bitcoin: {p_['btc_filter']}. "
                        + (f"{'Buy back' if short else 'Sell'} at any time on a {p_['stop_loss']:g}% loss, or {auto.check_text(p_)}." if p_.get("check_bars") else
                        f"{'Buy back' if short else 'Sell'} at the first of: take profit {p_['take_profit']:g}% net of costs, stop loss {p_['stop_loss']:g}%, "
                        f"{p_['exit_after_non_rises']} non-{'falling' if short else 'rising'} bar(s), or {p_['max_hold']} bars (0 = off).")
                    )
                _fm = s.get("follow_mode", "all"); _fc = s.get("follow_coins", [])
                st.caption("Following: " + ("all coins that pass the filters" if _fm == "all" else
                           (f"only {', '.join(_fc) or 'no coins'}" if _fm == "only" else f"all coins except {', '.join(_fc) or 'none'}"))
                           + f". {len(s.get('universe') or [])} coins in the current universe.")
                bl = s.get("blend")
                if s.get("blend_on", True) and bl and bl.get("n"):
                    n_ = int(bl["n"])
                    cap_ = int(s.get("blend_max_n", 30) or 0)
                    n_use = min(n_, cap_) if cap_ else n_
                    st.caption(f"Weighting: {int(bl.get('count', n_))} recommendation{'s' if int(bl.get('count', n_)) != 1 else ''} counted, n = {n_use}"
                               f"{' (at the limit)' if cap_ and n_use >= cap_ else ''}. The next one will count 1/{n_use + 1} and "
                               f"the blend so far {n_use}/{n_use + 1}. Limit: {auto.blend_span_text(cap_, s['retune_every_hours'])}.")
                    _raw = ((s.get("last_suggestion") or {}).get("vals") or {})
                    _bl = auto.blend_params(bl)
                    st.dataframe(pd.DataFrame({"setting": list(_bl), "blend now": list(_bl.values()),
                                               "latest recommendation": [_raw.get(k) for k in _bl]}),
                                 use_container_width=True, hide_index=True)
                ls = s.get("last_suggestion")
                if ls:
                    st.caption(f"Last re-tune {_uk(ls['at']):%d %b %H:%M}: {ls['decision'].replace('_', ' ')}.")
                    if ls.get("row"):
                        st.dataframe(pd.DataFrame([ls["row"]]), use_container_width=True, hide_index=True)

            with st.expander("Use my own thresholds (stops automatic re-tuning)"):
                if s["lock_params"]:
                    st.warning("Your own thresholds are locked in; automatic re-tuning only makes suggestions.")
                    if st.button("Unlock and re-tune on next run", key=f"{prefix}_unlock"):
                        auto.unlock(store)
                        st.rerun()
                mp = s["manual_params"] or (auto.SHORT_PARAMS if short else {})
                q1, q2, q3 = st.columns(3)
                windowed = short and st.radio(
                    "Measure the rise", ["window", "run"], index=0 if mp.get("rise_bars") else 1, horizontal=True, key=f"{prefix}_m_rise",
                    format_func={"window": "Within a set time, dips allowed", "run": "Over rises in a row, without a pause"}.get) == "window"
                m_rise = 0 if not windowed else q1.number_input(
                    "Rise within (minutes)", 5, auto.MAX_RISE_BARS * BAR_MIN, int(mp.get("rise_bars") or 12) * BAR_MIN, 5, key=f"{prefix}_m_window")
                m_streak = 1 if windowed else q1.number_input("Rising streak of at least (bars)", 1, 30, int(mp.get("min_streak", 4)), key=f"{prefix}_m_streak")
                m_min = q1.number_input("Rise of at least (%)" if windowed else "Streak gain so far at least (%)", 0.0, 100.0, float(mp.get("min_gain", 0.5)), 0.1, key=f"{prefix}_m_min")
                m_max = q1.number_input("...and no more than (%)", 0.0, 1000.0, float(mp.get("max_gain", 5.0)), 0.5, key=f"{prefix}_m_max")
                m_btc = q2.selectbox("Bitcoin over the same period", ["any", "rising", "not_rising"],
                                     index=["any", "rising", "not_rising"].index(mp.get("btc_filter", "any")), key=f"{prefix}_m_btc")
                m_kind = st.radio("How trades close", ["checks", "fixed"], index=0 if not mp or mp.get("check_bars") else 1, horizontal=True, key=f"{prefix}_m_kind",
                                  format_func={"checks": "Stop loss and profit checks (lets winners run)", "fixed": "Fixed target and time limit"}.get)
                checks_on = m_kind == "checks"
                if checks_on:
                    k1, k2 = st.columns(2)
                    m_a = k1.number_input("First check after (minutes)", 5, 2880, int(mp.get("check_bars") or (36 if short else 12)) * BAR_MIN, 5, key=f"{prefix}_m_a")
                    m_y = k1.number_input("Close then unless profit after costs is at least (%)", 0.0, 100.0, float(mp["check_profit"] if mp.get("check_bars") else 1.0), 0.25, key=f"{prefix}_m_y")
                    m_c = k2.number_input("Then check again every (minutes)", 5, 2880, int(mp.get("step_bars") or (24 if short else 12)) * BAR_MIN, 5, key=f"{prefix}_m_c")
                    m_b = k2.number_input("Close then unless it gained at least another (%)", 0.0, 100.0, float(mp["step_profit"] if mp.get("check_bars") else 0.5), 0.25, key=f"{prefix}_m_b")
                m_tp = 0.0 if checks_on else q2.number_input("Take profit (% net of spread and fees, 0 = off)", 0.0, 100.0, float(mp.get("take_profit", 3.0)), 0.5, key=f"{prefix}_m_tp")
                m_sl = q2.number_input("Stop loss (% rise since shorting)" if short else "Stop loss (%)" if checks_on else "Stop loss (%, 0 = off)", 0.5 if short or checks_on else 0.0, 100.0, float(mp.get("stop_loss", 2.0)), 0.5, key=f"{prefix}_m_sl")
                m_nr = 0 if checks_on else q3.number_input("Non-falling bars in a row (0 = off)" if short else "Non-rising bars in a row (0 = off)", 0, 12, int(mp.get("exit_after_non_rises", 1)), key=f"{prefix}_m_nr")
                m_hold = 0 if checks_on else q3.number_input("Maximum hold (bars, 0 = off)", 0, 600, int(mp.get("max_hold", 36)), key=f"{prefix}_m_hold")
                if st.button("Lock these thresholds", key=f"{prefix}_lock"):
                    auto.set_manual(store, Params(
                        rise_bars=int(round(m_rise / BAR_MIN)), min_streak=int(m_streak), min_gain=float(m_min), max_gain=float(m_max), btc_filter=m_btc,
                        take_profit=float(m_tp), stop_loss=float(m_sl), exit_after_non_rises=int(m_nr), max_hold=int(m_hold),
                        check_bars=int(round(m_a / BAR_MIN)) if checks_on else 0, check_profit=float(m_y) if checks_on else 0.0,
                        step_bars=int(round(m_c / BAR_MIN)) if checks_on else 0, step_profit=float(m_b) if checks_on else 0.0,
                        entry_delay=int(s["entry_delay"]), fee_pct=float(s["fee_pct"]), default_spread_pct=float(s["default_spread_pct"]),
                    ))
                    st.rerun()

            with st.expander("Settings (apply from the next run)"):
                new = _auto_form(f"{prefix}_set", fresh_defaults, fresh=False, short=short)
                if st.button("Save settings", key=f"{prefix}_save"):
                    auto.update_settings(store, **new)
                    st.success("Saved. They apply from the next run.")
            with st.expander("Restart with a fresh reserve"):
                st.caption("Starts a new run with new money. The old run's trades and equity are kept as a record.")
                form2 = _auto_form(f"{prefix}_re", fresh_defaults, fresh=True, short=short)
                if st.button("Restart", key=f"{prefix}_restart"):
                    begin(store, {**form2, "low": low, "high": high, "max_flat": max_flat})
                    st.rerun()

        with history:
            st.markdown("**Trades**")
            closed_a = trades_a
            if len(closed_a):
                win = 100 * (closed_a["net_pct"] > 0).mean()
                tt = st.columns(4)
                tt[0].metric("Closed trades", len(closed_a))
                tt[1].metric("Win rate", f"{win:.0f}%")
                tt[2].metric("Average net return per trade", f"{closed_a['net_pct'].mean():+.3f}%")
                tt[3].metric("Profit / loss from trades", money(closed_a["pnl_gbp"].sum()))
                lg = closed_a.sort_values("exit_ts", ascending=False).head(100)
                st.dataframe(lg[["coin", "entry_ts", "exit_ts", "stake", "gross_pct", "spread_pct", "net_pct", "pnl_gbp", "reason", "source"]].round(4),
                             use_container_width=True, hide_index=True)
            else:
                st.write("No closed trades yet.")
            if acct and acct["open"]:
                st.markdown("**Open positions**")
                op = pd.DataFrame(acct["open"])
                with get_engine().connect() as conn:
                    px = dict(conn.execute(text("SELECT DISTINCT ON (product) product, close FROM crypto_5m WHERE product = ANY(:c) "
                                                "AND close IS NOT NULL ORDER BY product, ts DESC"), {"c": list(op["coin"])}).fetchall())
                stakes = [o.get("stake", acct["reserve"] / acct["slots"]) for o in acct["open"]]
                op["latest price"] = op["coin"].map(px)
                op["starting value £"] = [round(x, 2) for x in stakes]
                op["value now £"] = [round(x * position_value(o["entry_px"], px[o["coin"]], o["sp"], o["fee"], o["params"].get("side", "long"),
                                                                  o["params"].get("borrow_pct", 0.0), o["held"]), 2) if o["coin"] in px else None
                                     for o, x in zip(acct["open"], stakes)]
                st.dataframe(op[["coin", "entry_ts", "starting value £", "value now £", "entry_px", "latest price", "held", "streak", "gain"]].rename(
                    columns={"held": "bars held", "gain": "signal gain %"}).round(5), use_container_width=True, hide_index=True)
                st.caption("Value now is what the position would be worth if closed at the coin's latest price, after costs.")
                if s["status"] in ("running", "paused", "buying_stopped"):
                    asked = store.close_requests()
                    going = [o["coin"] for o in acct["open"] if (o["coin"], o["entry_ts"]) in asked]
                    if going:
                        st.info(f"Closing {', '.join(going)} at the next price, usually within half an hour.")
                    left = {f"{o['coin']} (since {_uk(o['entry_ts']):%d %b %H:%M})": o for o in acct["open"] if o["coin"] not in going}
                    if left:
                        x1, x2 = st.columns([3, 1], vertical_alignment="bottom")
                        pick = x1.selectbox("Close a coin by hand", list(left), index=None, placeholder="Choose a coin", key=f"{prefix}_close_pick")
                        if x2.button("Close it", disabled=pick is None, key=f"{prefix}_close"):
                            auto.close_position(store, left[pick]["coin"], left[pick]["entry_ts"])
                            st.rerun()
                        st.caption("It closes at the first price saved after you press the button, so the result can differ from the value above.")
            with st.expander("PIN for closing coins from your phone"):
                st.write("Your Home Screen page can be opened by anyone with its address, so closing a coin there needs this PIN. "
                         "One PIN covers both buying and shorting. Setting a new one replaces the old one.")
                pin = st.text_input("New PIN (6 to 12 digits)", type="password", max_chars=12, key=f"{prefix}_pin")
                if st.button("Save PIN", disabled=not pin, key=f"{prefix}_pin_save"):
                    if pin.isascii() and pin.isdigit() and len(pin) >= 6:
                        with get_engine().begin() as conn:
                            conn.execute(text("SELECT app_set_pin(:p)"), {"p": pin})
                        st.success("PIN saved. Your phone asks for it the first time you close a coin.")
                    else:
                        st.error("Use 6 to 12 digits, with nothing else.")

            with st.expander("Event log"):
                ev = store.events()
                if ev:
                    st.dataframe(pd.DataFrame(
                        [{"time": _uk(e["ts"]), "event": e["kind"], "detail": str({k: v for k, v in e["payload"].items() if k != "recommended_row"})[:220]} for e in reversed(ev)]
                    ), use_container_width=True, hide_index=True)
    if short:
        with rules_box:
            _short_replay(s)


with auto_tab:
    _recommender_view("au")
with short_main:
    _recommender_view("sh", short=True)


# --------------------------------------------------------------------- tab 7
@st.cache_data(ttl=300)
def load_archive():
    try:
        with get_engine().connect() as conn:
            stats = pd.read_sql(text("SELECT k, gbucket, btc, band, n, ups, flats, sum_next, n_further, sum_further FROM streak_stats"), conn)
            cov = pd.read_sql(text("SELECT MIN(hour) AS first_hour, MAX(hour) AS last_hour, COUNT(*) AS rows_, COUNT(DISTINCT product) AS coins FROM crypto_hourly"), conn)
        return stats, cov.iloc[0].to_dict()
    except Exception:
        return None, None


@st.cache_data(ttl=300)
def load_hourly(product):
    with get_engine().connect() as conn:
        return pd.read_sql(text(
            "SELECT hour, open, high, low, close, volume, up_bars, down_bars, flat_bars, max_up_streak, ret_pct, avg_spread_pct "
            "FROM crypto_hourly WHERE product = :p ORDER BY hour"), conn, params={"p": product})


with tab5:
    st.caption(
        f"Raw 5-minute data is kept for {retention.KEEP_HOURS} hours only. Before it is deleted it is rolled into two "
        "permanent summaries, shown here: running totals of what happened after rising streaks, and one row per coin "
        "per hour. The most recent 48 hours are not in the summaries yet; the Continuation odds tab covers those."
    )
    arch, cov = load_archive()
    if arch is None or arch.empty:
        st.info("The archive is empty. It fills once data is more than 48 hours old and the job has run its roll-up.")
    else:
        st.write(
            f"{int(arch['n'].sum()):,} five-minute moves summarised across {int(cov['coins'])} coins "
            f"({int(cov['rows_']):,} hourly rows, {str(cov['first_hour'])[:16]} to {str(cov['last_hour'])[:16]} UTC)."
        )
        a1, a2, a3 = st.columns(3)
        btc_pick = a1.radio("Bitcoin over the same period", ["Any", "Rising", "Not rising"], horizontal=True, key="ar_btc")
        band_names = ["under £0.0001", "£0.0001 to £0.001", "£0.001 to £0.01", "£0.01 to £0.1", "£0.1 to £1", "£1 to £10", "over £10"]
        band_pick = a2.multiselect("Price bands", band_names, default=band_names, key="ar_band")
        metric = a3.selectbox("Cells show", ["Chance next bar rises (%)", "Average next bar move (%)", "Average further gain (%)", "Number of cases"], key="ar_metric")
        min_n = st.number_input("Hide cells with fewer cases than", 1, 1000000, 200, key="ar_min")

        f = arch.copy()
        if btc_pick != "Any":
            f = f[f["btc"] == (1 if btc_pick == "Rising" else 0)]
        f = f[f["band"].isin([band_names.index(b) for b in band_pick])]
        g = f.groupby(["k", "gbucket"]).sum(numeric_only=True)
        gain_labels = ["0 to 0.25%", "0.25 to 0.5%", "0.5 to 1%", "1 to 2%", "2 to 3%", "3 to 5%", "5 to 10%", "10%+"]
        base = f[f["k"] == 0]
        base_p = 100 * base["ups"].sum() / base["n"].sum() if base["n"].sum() else float("nan")
        vals = pd.DataFrame(index=[("no streak" if k == 0 else f"{k}{'+' if k == retention.MAX_K else ''} bars") for k in range(retention.MAX_K + 1)], columns=gain_labels, dtype=float)
        for (k, gb), r in g.iterrows():
            if r["n"] < min_n:
                continue
            v = {"Chance next bar rises (%)": 100 * r["ups"] / r["n"], "Average next bar move (%)": r["sum_next"] / r["n"],
                 "Average further gain (%)": (r["sum_further"] / r["n_further"]) if r["n_further"] else np.nan,
                 "Number of cases": r["n"]}[metric]
            vals.iloc[int(k), int(gb)] = v
        centre, scale = {"Chance next bar rises (%)": (base_p, 6.0), "Average next bar move (%)": (0.0, 0.05), "Average further gain (%)": (0.0, 0.1)}.get(metric, (None, None))

        def shade_arch(v):
            if pd.isna(v) or centre is None:
                return ""
            x = max(-1.0, min(1.0, (v - centre) / scale))
            return f"background-color: rgba({'19,128,61' if x >= 0 else '192,57,43'},{0.12 + 0.5 * abs(x):.2f})"

        sty = vals.style
        sty = (sty.map if hasattr(sty, "map") else sty.applymap)(shade_arch)
        st.write(f"Rows = rising bars in a row so far, columns = % gained so far in the streak. Baseline chance of a rise after no streak: {base_p:.1f}%.")
        st.dataframe(sty.format("{:,.0f}" if metric == "Number of cases" else "{:.3f}" if "move" in metric or "gain" in metric else "{:.1f}", na_rep=""), use_container_width=True)
        st.caption("Averages only: the summaries keep counts and totals, so medians (used elsewhere) cannot be recovered. Further gain excludes streaks still running when summarised.")

        st.markdown("**One coin, hour by hour**")
        with get_engine().connect() as conn:
            plist = pd.read_sql(text("SELECT DISTINCT product FROM crypto_hourly ORDER BY product"), conn)["product"].tolist()
        pick_a = st.selectbox("Coin", plist, key="ar_coin")
        hh = load_hourly(pick_a)
        if len(hh):
            hh["hour"] = pd.to_datetime(hh["hour"], utc=True).dt.tz_convert("Europe/London")
            st.line_chart(hh.set_index("hour")["close"])
            tbl_h = hh.sort_values("hour", ascending=False).head(200)
            tbl_h = tbl_h.assign(hour=tbl_h["hour"].dt.strftime("%d %b %H:%M")).round(5)
            st.dataframe(tbl_h, use_container_width=True, hide_index=True)


# --------------------------------------------------------------------- tab 3
with tab3:
    st.caption(
        "Using all loaded history: when a coin has risen k bars in a row, how "
        "often did the next 5 minutes also rise?"
    )
    max_k = st.slider("Longest streak to show", 2, 12, 6)
    ignore_flat = st.checkbox(
        "Ignore bars with no price change (no trades, or an unchanged price)",
        value=True,
    )
    tab_opts = _preset_opts()
    if len(tab_opts) > 1:
        tab_min = tab_opts[
            st.select_slider(
                "Exclude coins priced below (this tab)",
                options=list(tab_opts),
                value=next(k for k, v in tab_opts.items() if v == MIN_PRICE),
                help="Applies to everything on this tab. It can only be stricter "
                "than the sidebar setting. A coin is excluded if its current price "
                "OR its starting price is below this.",
            )
        ]
    else:
        tab_min = MIN_PRICE
        st.caption("Minimum price is already at the sidebar maximum of 1 penny.")
    _tm = _manual_min(st, "tab_minp", MIN_PRICE, tab_min)
    if _tm is not None:
        tab_min = _tm

    t = transitions(close, str(close.index[-1]), max_k)
    if t.empty:
        st.info("Not enough history yet.")
        st.stop()

    flat_share = 100 * t.groupby("product")["flat"].mean()
    last_price = close.iloc[-1]
    eligible = [
        p
        for p in close.columns
        if low <= last_price[p] <= high
        and last_price[p] >= tab_min
        and _start_price[p] >= tab_min
        and flat_share.get(p, 100) <= max_flat
    ]
    t = t[t["product"].isin(eligible)]
    if ignore_flat:
        t = t[t["flat"] == 0]

    if t.empty:
        st.info("No coins match the filters.")
    else:
        agg = t.groupby("streak").agg(n=("up", "size"), ups=("up", "sum"))
        agg["P(next bar up) %"] = (100 * agg["ups"] / agg["n"]).round(1)
        bounds = [wilson(r.ups, r.n) for r in agg.itertuples()]
        agg["95% low %"] = [round(100 * b[0], 1) for b in bounds]
        agg["95% high %"] = [round(100 * b[1], 1) for b in bounds]
        if 0 in agg.index:
            agg["vs 0-streak (pts)"] = (
                agg["P(next bar up) %"] - agg.loc[0, "P(next bar up) %"]
            ).round(1)
        agg.index = [
            f"{k}{'+' if k == max_k else ''} up bar(s) in a row" for k in agg.index
        ]
        agg = agg.rename(columns={"n": "observations", "ups": "next bar rose"})
        st.write(f"{len(eligible)} coins included")
        st.dataframe(agg, use_container_width=True)
        st.bar_chart(agg["P(next bar up) %"])
        st.caption(
            "If the 95% range is wide or overlaps the 0-streak figure, the "
            "pattern is not reliable. Many coins move together with Bitcoin, "
            "so observations are not fully independent."
        )

        st.subheader(f"Coins on a rising streak now (last {win_label})")
        pooled = t.groupby("streak").agg(n=("up", "size"), ups=("up", "sum"))
        own = t.groupby(["product", "streak"]).agg(n=("up", "size"), ups=("up", "sum"))
        t_up = t[t["streak"] >= 1]
        out = []
        for p, r in stats[stats["current_up_streak"] >= 1].iterrows():
            if p not in eligible:
                continue
            k = min(int(r["current_up_streak"]), max_k)
            if k not in pooled.index:
                continue
            pn, pu = pooled.loc[k, "n"], pooled.loc[k, "ups"]
            try:
                on, ou = own.loc[(p, k), "n"], own.loc[(p, k), "ups"]
            except KeyError:
                on, ou = 0, 0
            sm = summarise(similar(t_up, float(r["current_streak_gain_%"])))
            out.append(
                {
                    "product": p,
                    "streak_gain_%": r["current_streak_gain_%"],
                    "typical_next_bar_%": round(sm["next_median"], 3) if sm else None,
                    "typical_further_gain_%": round(sm["further_median"], 3) if sm else None,
                    "similar_n": sm["n"] if sm else 0,
                    "avg_next_30m_%": round(sm["m30_mean"], 3) if sm else None,
                    "avg_next_1h_%": round(sm["h1_mean"], 3) if sm else None,
                    "btc_corr": rel.loc[p, "btc_corr"] if rel is not None and p in rel.index else None,
                    "btc_change_same_period_%": r["btc_change_same_period_%"],
                    "current_up_streak": int(r["current_up_streak"]),
                    "all_coins_P_up_%": round(100 * pu / pn, 1),
                    "all_coins_n": int(pn),
                    "this_coin_P_up_%": round(100 * ou / on, 1) if on else None,
                    "this_coin_n": int(on),
                    "last_price_gbp": r["last_price_gbp"],
                }
            )
        if out:
            st.dataframe(
                pd.DataFrame(out).sort_values(
                    ["current_up_streak", "all_coins_P_up_%"], ascending=False
                ),
                use_container_width=True,
            )
        else:
            st.write("No coins currently on a rising streak.")

        # ---------------------------------------------------------------
        st.subheader("How far does a streak go? Size of the next move")
        st.caption(
            "Takes every past moment when a coin had already risen about X% "
            "in its current streak, and measures (1) the very next 5-minute "
            "move and (2) how much further the price rose before the streak "
            "broke (0 if it broke immediately). Medians are shown because a few "
            "huge moves distort averages."
        )

        c1, c2 = st.columns(2)
        x = c1.number_input("Gain so far in the streak (%)", 0.01, 100.0, 1.0, 0.1)
        min_len = c2.slider("Minimum streak length (bars)", 1, max_k, 1)
        sub = similar(t_up[t_up["streak"] >= min_len], x)
        sm = summarise(sub)
        if sm is None:
            st.info("No past streaks with a similar gain in the loaded history.")
        else:
            if sm["n"] < 30:
                st.warning(f"Only {sm['n']} similar cases, so treat this as a rough guide.")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Similar past cases", f"{sm['n']:,}")
            m2.metric("Chance next bar rises", f"{sm['p_up']:.1f}%")
            m3.metric("Typical next bar (median)", f"{sm['next_median']:+.3f}%")
            m4.metric("Typical further gain (median)", f"{sm['further_median']:+.3f}%")
            st.write(
                f"Half of the next-bar moves fell between {sm['next_p25']:+.3f}% and "
                f"{sm['next_p75']:+.3f}%. When the next bar did rise, the typical rise "
                f"was {sm['rise_median']:.3f}%, and streaks that carried on added a "
                f"median of {sm['cont_median']:.3f}% before breaking."
            )
            st.markdown("**Over the next 30 minutes and hour**")
            every = summarise(t_up)
            ahead_rows = []
            for label, key in (("Next 30 minutes", "m30"), ("Next hour", "h1")):
                ahead_rows.append(
                    {
                        "period": label,
                        "cases": sm[f"{key}_n"],
                        "chance price is higher %": round(sm[f"{key}_p_up"], 1),
                        "average change %": round(sm[f"{key}_mean"], 3),
                        "typical (median) change %": round(sm[f"{key}_median"], 3),
                        "average after any streak %": round(every[f"{key}_mean"], 3),
                    }
                )
            st.dataframe(pd.DataFrame(ahead_rows), use_container_width=True, hide_index=True)
            st.caption(
                "Change in price from the moment the streak looked like this to 30 minutes or an hour later, "
                "whether or not the streak carried on. Spread and fees are not taken off. Neighbouring cases "
                "overlap in time, so there is less independent evidence than the case count suggests."
            )
            if rel is not None:
                cmp_rows = []
                for label, mask in [
                    ("All similar cases", pd.Series(True, index=sub.index)),
                    ("Bitcoin also rose over the same period", sub["btc_gain_pct"] > 0),
                    ("Bitcoin flat or fell over the same period", sub["btc_gain_pct"] <= 0),
                ]:
                    sb = summarise(sub[mask])
                    if sb:
                        cmp_rows.append(
                            {
                                "Condition": label,
                                "cases": sb["n"],
                                "P(next up) %": round(sb["p_up"], 1),
                                "next bar median %": round(sb["next_median"], 3),
                                "further gain median %": round(sb["further_median"], 3),
                            }
                        )
                st.markdown("**Does Bitcoin matter?**")
                st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True)
                st.caption(
                    "If the rows are similar, the streak behaves the same whatever "
                    "Bitcoin is doing. Large differences with plenty of cases mean "
                    "Bitcoin's direction is worth checking before you read a streak."
                )

        st.markdown("**By size of gain so far**")
        edges = [0, 0.25, 0.5, 1, 2, 5, 10, np.inf]
        rows = []
        for lo_e, hi_e in zip(edges[:-1], edges[1:]):
            sub_b = t_up[(t_up["gain_pct"] > lo_e) & (t_up["gain_pct"] <= hi_e)]
            sm_b = summarise(sub_b)
            if sm_b is None:
                continue
            rows.append(
                {
                    "gain so far (%)": f"{lo_e:g} to {'more' if hi_e == np.inf else format(hi_e, 'g')}",
                    "cases": sm_b["n"],
                    "P(next up) %": round(sm_b["p_up"], 1),
                    "next bar median %": round(sm_b["next_median"], 3),
                    "next bar 25th-75th %": f"{sm_b['next_p25']:+.2f} to {sm_b['next_p75']:+.2f}",
                    "further gain median %": round(sm_b["further_median"], 3),
                    "further gain mean %": round(sm_b["further_mean"], 3),
                    "average next 30 min %": round(sm_b["m30_mean"], 3),
                    "average next hour %": round(sm_b["h1_mean"], 3),
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

        # ---------------------------------------------------------------
        st.subheader("Does price level change the pattern?")
        st.caption(
            "Coins grouped by their current price. Compares how often the next "
            "bar rises, and how big the move is, after a streak versus after no "
            "streak. Each band uses only the coins left after the filters above."
        )
        band_k = st.slider("Streak length to compare (bars)", 1, max_k, min(3, max_k))
        edges_p = [0, 0.0001, 0.001, 0.01, 0.1, 1, 10, np.inf]
        labels_p = [
            "under £0.0001", "£0.0001 to £0.001", "£0.001 to £0.01",
            "£0.01 to £0.1", "£0.1 to £1", "£1 to £10", "over £10",
        ]
        band_of = pd.cut(last_price[eligible], bins=edges_p, labels=labels_p, right=False)
        t_b = t.assign(band=t["product"].map(band_of).astype(object))
        rows_b = []
        for lbl in labels_p:
            tb = t_b[t_b["band"] == lbl]
            base = tb[tb["streak"] == 0]
            hit = tb[tb["streak"] >= band_k]
            if len(base) == 0 or len(hit) == 0:
                continue
            p0, p1 = 100 * base["up"].mean(), 100 * hit["up"].mean()
            rows_b.append(
                {
                    "price band": lbl,
                    "coins": int(tb["product"].nunique()),
                    "cases after streak": len(hit),
                    "P(up) after no streak %": round(p0, 1),
                    f"P(up) after {band_k}+ ups %": round(p1, 1),
                    "difference (pts)": round(p1 - p0, 1),
                    "next bar median %": round(hit["next_pct"].median(), 3),
                    "further gain median %": round(hit["further_pct"].median(), 3),
                }
            )
        if rows_b:
            st.dataframe(pd.DataFrame(rows_b), use_container_width=True)
        else:
            st.info("Not enough cases in any price band for this streak length.")

        # ---------------------------------------------------------------
        st.subheader("Streak length x gain so far: where do future gains become more likely?")
        st.caption(
            "Compares combinations such as '5% over 3 bars' against '10% over 8 bars'. "
            "Each cell uses every past moment that matched, then measures what the NEXT 5-minute "
            "bar did. Streaks longer than 24 bars are counted as 24."
        )
        g1, g2, g3 = st.columns(3)
        gmode = g1.radio("Cells show", ["At least (threshold)", "Within band"], horizontal=True)
        gmetric = g2.selectbox(
            "Measure",
            [
                "Chance next bar rises (%)",
                "Typical next bar move (median %)",
                "Typical further gain (median %)",
                "Average change over next 30 minutes (%)",
                "Average change over next hour (%)",
                "Number of cases",
            ],
        )
        gmin = g3.number_input("Hide cells with fewer cases than", 1, 100000, 50)

        tg = transitions(close, str(close.index[-1]), 24)
        tg = tg[tg["product"].isin(eligible) & (tg["streak"] >= 1)]
        if ignore_flat:
            tg = tg[tg["flat"] == 0]
        if len(tg) == 0:
            st.info("No streaks in the filtered data yet.")
        else:
            kk = tg["streak"].to_numpy()
            gg = tg["gain_pct"].to_numpy()
            uu = tg["up"].to_numpy()
            nx = tg["next_pct"].to_numpy()
            fu = tg["further_pct"].to_numpy()
            bb = tg["bar"].to_numpy()
            a30 = tg["m30_pct"].to_numpy()
            a60 = tg["h1_pct"].to_numpy()

            def mean_of(v):
                v = v[~np.isnan(v)]
                return float(v.mean()) if len(v) else np.nan
            half = np.median(bb)
            K = [1, 2, 3, 4, 5, 6, 8, 10, 12]
            G = [0.25, 0.5, 1, 2, 3, 5, 10]

            def cell(ki, gi):
                k0, g0 = K[ki], G[gi]
                if gmode.startswith("At least"):
                    m = (kk >= k0) & (gg >= g0)
                else:
                    k1 = K[ki + 1] if ki + 1 < len(K) else 10**6
                    g1_ = G[gi + 1] if gi + 1 < len(G) else 10**9
                    m = (kk >= k0) & (kk < k1) & (gg >= g0) & (gg < g1_)
                n_ = int(m.sum())
                if n_ == 0:
                    return None
                f_ = fu[m]
                f_ = f_[~np.isnan(f_)]
                return {
                    "m": m, "n": n_, "p": 100 * uu[m].mean(),
                    "next": float(np.median(nx[m])),
                    "further": float(np.median(f_)) if len(f_) else np.nan,
                    "m30": mean_of(a30[m]), "h1": mean_of(a60[m]),
                }

            cells = {(ki, gi): cell(ki, gi) for ki in range(len(K)) for gi in range(len(G))}
            base_p = 100 * uu.mean()
            pick_key, centre, scale, fmt = {
                "Chance next bar rises (%)": ("p", base_p, 6.0, "{:.1f}"),
                "Typical next bar move (median %)": ("next", 0.0, 0.05, "{:.3f}"),
                "Typical further gain (median %)": ("further", 0.0, 0.1, "{:.3f}"),
                "Average change over next 30 minutes (%)": ("m30", 0.0, 0.3, "{:.3f}"),
                "Average change over next hour (%)": ("h1", 0.0, 0.5, "{:.3f}"),
                "Number of cases": ("n", None, None, "{:,.0f}"),
            }[gmetric]

            def colname(gi):
                if gmode.startswith("At least"):
                    return f">= {G[gi]:g}%"
                hi = f"-{G[gi + 1]:g}%" if gi + 1 < len(G) else "+"
                return f"{G[gi]:g}{hi}"

            def rowname(ki):
                if gmode.startswith("At least"):
                    return f">= {K[ki]} bars"
                hi = f"-{K[ki + 1] - 1}" if ki + 1 < len(K) else "+"
                return f"{K[ki]}{hi} bars"

            table = pd.DataFrame(
                [
                    [
                        (cells[(ki, gi)][pick_key] if cells[(ki, gi)] and cells[(ki, gi)]["n"] >= gmin else np.nan)
                        for gi in range(len(G))
                    ]
                    for ki in range(len(K))
                ],
                index=[rowname(ki) for ki in range(len(K))],
                columns=[colname(gi) for gi in range(len(G))],
            )

            def shade_cell(v):
                if pd.isna(v) or centre is None:
                    return ""
                x = max(-1.0, min(1.0, (v - centre) / scale))
                rgb = "19,128,61" if x >= 0 else "192,57,43"
                return f"background-color: rgba({rgb},{0.12 + 0.5 * abs(x):.2f})"

            sty = table.style
            sty = (sty.map if hasattr(sty, "map") else sty.applymap)(shade_cell)
            st.write(
                f"Rows = streak length so far, columns = % gained so far in the streak. "
                f"Baseline chance of a rise after any streak: {base_p:.1f}%. "
                f"Blank = fewer than {gmin} cases."
            )
            st.dataframe(sty.format(fmt, na_rep=""), use_container_width=True)

            rows_best = []
            for (ki, gi), c_ in cells.items():
                if not c_ or c_["n"] < gmin:
                    continue
                e_ = c_["m"] & (bb < half)
                l_ = c_["m"] & (bb >= half)
                rows_best.append(
                    {
                        "combination": f"{rowname(ki)} and {colname(gi)}",
                        "cases": c_["n"],
                        "P(next up) %": round(c_["p"], 1),
                        "next bar median %": round(c_["next"], 3),
                        "further gain median %": round(c_["further"], 3),
                        "average next 30 min %": round(c_["m30"], 3),
                        "average next hour %": round(c_["h1"], 3),
                        "P(up) earlier half %": round(100 * uu[e_].mean(), 1) if e_.sum() >= 10 else None,
                        "P(up) later half %": round(100 * uu[l_].mean(), 1) if l_.sum() >= 10 else None,
                        "later-half cases": int(l_.sum()),
                    }
                )
            if rows_best:
                st.markdown("**Best combinations by typical next-bar move**")
                st.dataframe(
                    pd.DataFrame(rows_best).sort_values("next bar median %", ascending=False).head(10),
                    use_container_width=True, hide_index=True,
                )
                st.caption(
                    "Checking 60+ combinations will always turn up some lucky winners. Trust a "
                    "combination only if it has plenty of cases and the earlier-half and later-half "
                    "results agree. Then test it in the Paper trading tab on days you did not use "
                    "to choose it."
                )
