"""python -m pytest aim/test_engine.py"""
import copy
import json

import numpy as np

from yahoo import same_unit
from engine import DAY_BARS, Rules, advance, new_account


def market(paths, days=3):
    T = DAY_BARS * days
    day = np.repeat(np.arange(days) + 739000, DAY_BARS)
    bar = np.tile(np.arange(DAY_BARS), days)
    ts = (day - 719163) * 86400 + 28800 + bar * 300
    C = np.full((T, len(paths)), 100.0)
    for i, f in enumerate(paths):
        for at, px in f:
            C[at:, i] = px
    return [f"S{i}" for i in range(len(paths))], ts, day, bar, C, np.full(len(paths), 1e6), np.full(len(paths), 0.02)


def run(m, r, a=None):
    a = a or new_account()
    d, c = advance(a, *m, r)
    return a, d, c


def test_short_then_time_limit():
    a, d, c = run(market([[(10, 112), (20, 100)]]), Rules(count_from=0, max_hold=30, borrow_pct_year=0))
    assert len(d) == 1 and d[0]["reason"] == "max hold"
    assert d[0]["entry_px"] == 112 and d[0]["exit_px"] == 100
    want = .99 - 100 / 112 * 1.01
    assert abs(d[0]["net_pct"] - want * 100) < 1e-9
    assert abs(c[-1][1] - (100 + 100 / 6 * want)) < 1e-9


def test_stop_fills_at_the_next_price_not_the_limit():
    _, d, _ = run(market([[(10, 112), (20, 130), (21, 150)]]), Rules(count_from=0))
    assert d[0]["reason"] == "stop loss" and d[0]["exit_px"] == 150


def test_overnight_jump_counts_as_a_rise_and_end_of_day_closes():
    m = market([[(DAY_BARS, 115)]])
    _, d, _ = run(m, Rules(count_from=0, max_hold=500, flat_at_close=True))
    assert d[0]["entry_ts"] == m[1][DAY_BARS + 1] and d[0]["exit_ts"] == m[1][2 * DAY_BARS - 1] and d[0]["nights"] == 0


def test_filters():
    m = list(market([[(10, 112)]]))
    assert not run(m, Rules(max_spread_pct=1.5))[1] and not run(m, Rules(min_turnover=2e6))[1]


def test_places_limit():
    a, _, c = run(market([[(10, 112)]] * 9), Rules(places=4, count_from=0, max_hold=9999))
    assert len(a["open"]) == 4 and max(x[2] for x in c) == 4


def test_running_in_pieces_gives_the_same_result():
    rng = np.random.default_rng(1)
    m = list(market([[]] * 30, days=8))
    steps = rng.normal(0, .004, m[4].shape) + (rng.random(m[4].shape) < .002) * .13
    m[4] = 100 * np.exp(np.cumsum(steps, axis=0))
    r = Rules()
    whole, d, c = run(m, r)
    acct, dd, cc = new_account(), [], []
    for end in list(range(40, len(m[1]), 37)) + [len(m[1])]:
        acct = json.loads(json.dumps(copy.deepcopy(acct)))            # as stored between runs
        x, y = advance(acct, m[0], m[1][:end], m[2][:end], m[3][:end], m[4][:end], m[5], m[6], r)
        dd += x
        cc += y
    assert len(d) > 20 and d == dd and c == cc
    assert abs(c[-1][1] - 100 - sum(x["pnl_gbp"] for x in d)) < 20
    assert all(type(x[k]) in (int, float, str, dict) for x in d for k in x) and all(type(v) in (int, float) for p in c for v in p)   # the database refuses numpy numbers


def test_buying_after_a_fall_rides_a_gain_and_closes_when_it_gives_some_back():
    r = Rules(side="long", after="fall", count_from=0, stop_pct=10, trail_pct=20, max_hold=9999)
    _, d, _ = run(market([[(10, 88), (20, 150), (30, 130), (40, 119), (41, 118)]]), r)
    assert d[0]["entry_px"] == 88 and d[0]["reason"] == "gave back" and d[0]["exit_px"] == 118
    assert abs(d[0]["net_pct"] - (118 / 88 * .99 - 1.01) * 100) < 1e-9
    _, d, _ = run(market([[(10, 88), (20, 79), (21, 70)]]), r)
    assert d[0]["reason"] == "stop loss" and d[0]["exit_px"] == 70


def test_short_gives_back():
    _, d, _ = run(market([[(10, 112), (20, 80), (30, 97)]]), Rules(count_from=0, trail_pct=20, max_hold=9999))
    assert d[0]["reason"] == "gave back" and d[0]["net_pct"] > 0


def test_pounds_and_pence_mixed_up():
    assert np.allclose(same_unit(np.array([9.0, 9.1, .091, .09, 9.0])), [9, 9.1, 9.1, 9, 9])
