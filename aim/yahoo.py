"""
Prices for AIM shares from Yahoo's public chart service (unofficial, free, about 15 minutes delayed).
Nothing is stored in the database: each run fetches the last few days again, which also fills any gap.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import requests

API = "https://query1.finance.yahoo.com/v8/finance/chart/"
UK = ZoneInfo("Europe/London")
_lock, _next = threading.Lock(), [0.0]


def _get(ticker, interval, span, pause):
    for attempt in range(4):
        with _lock:
            wait = _next[0] - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _next[0] = time.monotonic() + pause
        r = requests.get(API + ticker + ".L", params={"interval": interval, "range": span}, timeout=20,
                         headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code == 429:
            time.sleep(5 * 2 ** attempt)
            continue
        if r.status_code in (400, 404, 422):
            return None                                   # not listed any more, or no such period
        r.raise_for_status()
        return r.json()["chart"]["result"]
    raise RuntimeError("Yahoo is limiting requests")


def parse(result):
    """(timestamps, close, volume, meta) with empty bars removed. Prices stay in the quoted unit (pence)."""
    if not result or not result[0].get("timestamp"):
        return None
    q = result[0]["indicators"]["quote"][0]
    ts = np.array(result[0]["timestamp"], dtype=np.int64)
    c = np.array([np.nan if x is None else x for x in q["close"]], float)
    v = np.array([0 if x is None else x for x in q["volume"]], float)
    ok = np.isfinite(c) & (c > 0)
    return ts[ok], same_unit(c[ok]), v[ok], result[0]["meta"]


def fetch(tickers, interval="5m", span="5d", workers=4, pause=0.15, log=print):
    out, failed = {}, []

    def one(k):
        try:
            return k, parse(_get(k, interval, span, pause)), None
        except Exception as exc:
            return k, None, str(exc)[:80]
    with ThreadPoolExecutor(workers) as pool:
        for k, got, err in pool.map(one, tickers):
            if got is not None:
                out[k] = got
            elif err:
                failed.append((k, err))
    if failed:
        log(f"{len(failed)} of {len(tickers)} failed, first: {failed[0]}")
    return out


def same_unit(c):
    """Yahoo sometimes switches a share between pence and pounds for a few days. Undo those jumps of 100 times."""
    r = c[1:] / c[:-1]
    step = np.where((r > 60) & (r < 160), 0.01, np.where((r > 1 / 160) & (r < 1 / 60), 100.0, 1.0))
    f = np.concatenate([[1.0], np.cumprod(step)])
    return c * f / f[-1]                                   # in the unit of the latest price


def pounds(meta):
    """Yahoo quotes most London shares in pence (GBp)."""
    return 0.01 if meta.get("currency") in ("GBp", "GBX") else 1.0


def grid(data, minutes=5):
    """Put every share on one trading-time grid. Returns ts, day, bar, close (carried forward), pounds traded per bar."""
    names = sorted(data)
    step = minutes * 60
    every = np.unique(np.concatenate([d[0] // step * step for d in data.values()]))
    local = [datetime.fromtimestamp(int(t), UK) for t in every]
    mins = np.array([d.hour * 60 + d.minute - 480 for d in local])
    good = (mins >= 0) & (mins < 510)
    every, mins = every[good], mins[good]
    day = np.array([d.toordinal() for d, g in zip(local, good) if g])
    C, V = np.full((len(every), len(names)), np.nan), np.zeros((len(every), len(names)))
    for i, k in enumerate(names):
        t, c, v, meta = data[k]
        at = np.searchsorted(every, t // step * step)
        ok = (at < len(every))
        ok[ok] = every[at[ok]] == (t[ok] // step * step)
        C[at[ok], i] = c[ok]                              # the later of two bars wins
        np.add.at(V[:, i], at[ok], c[ok] * v[ok] * pounds(meta))
    have = np.where(np.isfinite(C), np.arange(len(every))[:, None], -1)
    have = np.maximum.accumulate(have, axis=0)
    C = np.where(have >= 0, np.take_along_axis(C, np.maximum(have, 0), axis=0), np.nan)
    return names, every, day, mins // minutes, C, V
