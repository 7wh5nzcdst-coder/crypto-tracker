"""
Keep only 48 hours of raw 5-minute data. Before anything is deleted, it is rolled
into permanent summaries so the history stays available as a reference.

Two summaries are kept for ever:

  crypto_hourly   one row per coin per hour: open / high / low / close, volume,
                  rising / falling / unchanged 5-minute bars, longest rising
                  streak, the hour's return, and the average bid/ask spread.

  streak_stats    running totals of "what happened on the NEXT 5-minute bar after
                  a coin had risen k bars in a row, having gained g% so far", split
                  by whether Bitcoin was also rising and by the coin's price band.
                  Counts and sums only, so averages and chances of a rise can be
                  worked out for all history, but medians cannot.

Rolling happens one hour at a time, in order, carrying each coin's current streak
across hour boundaries, so the totals equal what one pass over all the raw data
would have produced. A transaction either rolls an hour up AND deletes its raw rows
or does neither, and re-running is safe.
"""

import json

import numpy as np
import pandas as pd

KEEP_HOURS = 48
MAX_K = 12
GAIN_EDGES = [0, 0.25, 0.5, 1, 2, 3, 5, 10]            # gain bucket g: gain >= GAIN_EDGES[g]
BAND_EDGES = [0, 1e-4, 1e-3, 1e-2, 0.1, 1, 10]          # price band b: price >= BAND_EDGES[b]
EXTRA_BARS = 72                                        # bars read past a chunk to see the next move
BTC = "BTC-GBP"
BAR = pd.Timedelta(minutes=5)


def gain_bucket(g):
    return int(np.clip(np.searchsorted(GAIN_EDGES, g, side="right") - 1, 0, len(GAIN_EDGES) - 1))


def price_band(px):
    return int(np.clip(np.searchsorted(BAND_EDGES, px, side="right") - 1, 0, len(BAND_EDGES) - 1))


def _runs(ups):
    """Rising bars in a row ending at each bar (0 where the bar did not rise)."""
    idx = np.arange(len(ups))
    return idx - np.maximum.accumulate(np.where(~ups, idx, -1))


def rollup_chunk(candles, spreads, a, b, carry, last_data_ts=None):
    """Summarise bars in [a, b) for every coin that traded in them.

    candles  DataFrame(product, ts, open, high, low, close, volume) covering
             [a, b + EXTRA_BARS bars); the extra bars are used only to see what
             happened after the last bars of the chunk.
    carry    {coin: {"close", "streak", "start", "bstart"}} from the previous chunk.
    Returns (hourly_rows, stats_delta, new_carry).
    """
    carry = {k: dict(v) for k, v in carry.items()}
    L = int((b - a) / BAR)
    if candles.empty or L <= 0:
        return [], {}, carry
    end_ts = last_data_ts if last_data_ts is not None else candles["ts"].max()
    grid = pd.date_range(a, min(b + EXTRA_BARS * BAR, end_ts), freq="5min")
    if len(grid) < 2:
        return [], {}, carry
    chunk_cols = set(candles.loc[(candles["ts"] >= a) & (candles["ts"] < b), "product"])
    if not chunk_cols:
        return [], {}, carry

    close_w = candles.pivot_table(index="ts", columns="product", values="close", aggfunc="last").reindex(grid)

    def series(coin):
        s = close_w[coin].copy() if coin in close_w.columns else pd.Series(np.nan, index=grid)
        first = carry.get(coin, {}).get("close", np.nan)
        arr = np.concatenate(([first], s.to_numpy(float)))      # arr[0] is the previous bar's close
        return pd.Series(arr).ffill().to_numpy(), int(np.argmax(~np.isnan(arr))) if (~np.isnan(arr)).any() else None

    btc_arr, _ = series(BTC) if BTC in set(close_w.columns) | set(carry) else (None, None)
    spreads = spreads if spreads is not None else pd.DataFrame(columns=["product", "ts", "spread_pct"])
    hourly, stats, new_carry = [], {}, carry
    raw_by_coin = {k: g for k, g in candles[(candles["ts"] >= a) & (candles["ts"] < b)].groupby("product")}

    for coin in sorted(chunk_cols):
        p, first_valid = series(coin)
        if first_valid is None:
            continue
        m = len(p) - 1                                            # last index (p has m + 1 entries)
        c0 = carry.get(coin)
        if c0 is None:                                            # first time seen: start fresh at its first price
            p = np.where(np.arange(len(p)) < first_valid, p[first_valid], p)
            c0 = {"close": p[0], "streak": 0, "start": p[0], "bstart": btc_arr[0] if btc_arr is not None else np.nan}
        jmin = max(first_valid, 1)
        d = np.diff(p)
        ups = d > 0
        run = np.concatenate(([0], _runs(ups)))                  # run[i]: rising bars ending at index i
        idx = np.arange(len(p))
        unbroken = run == idx                                    # rising since index 0, so the carry applies
        streak = np.where(unbroken, c0["streak"] + idx, run)
        start_px = np.where(unbroken, c0["start"], p[np.maximum(idx - run, 0)])
        if btc_arr is not None and len(btc_arr) == len(p):
            btc_start = np.where(unbroken, c0.get("bstart", np.nan), btc_arr[np.maximum(idx - run, 0)])
            btc_gain = (btc_arr / btc_start - 1) * 100
        else:
            btc_gain = np.full(len(p), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = (p / start_px - 1) * 100
        # how long the rise continues from each bar (needs the extra bars)
        revrun = _runs(ups[::-1])[::-1]
        fwd = np.concatenate((revrun, [0]))                      # rising bars in a row starting at each bar

        # ---------- running totals of what happens next
        js = np.arange(jmin, min(L, m - 1) + 1)                  # bars in the chunk whose next bar exists
        if len(js):
            k = np.minimum(streak[js], MAX_K).astype(int)
            gb = np.where(k == 0, 0, np.clip(np.searchsorted(GAIN_EDGES, gain[js], side="right") - 1, 0, len(GAIN_EDGES) - 1))
            bt = (btc_gain[js] > 0).astype(int)
            band = np.clip(np.searchsorted(BAND_EDGES, p[js], side="right") - 1, 0, len(BAND_EDGES) - 1)
            nxt = (p[js + 1] / p[js] - 1) * 100
            further = (p[np.minimum(js + fwd[js], m)] / p[js] - 1) * 100
            censored = js + fwd[js] >= m                         # the rise may still be going
            for kk, gg, bb, bd, nx, fu, ce in zip(k, gb, bt, band, nxt, further, censored):
                row = stats.setdefault((int(kk), int(gg), int(bb), int(bd)), [0, 0, 0, 0.0, 0, 0.0])
                row[0] += 1
                row[1] += int(nx > 0)
                row[2] += int(nx == 0)
                row[3] += float(nx)
                if not ce:
                    row[4] += 1
                    row[5] += float(fu)

        # ---------- hourly summary
        raw = raw_by_coin.get(coin)
        sp = spreads[spreads["product"] == coin] if len(spreads) else spreads
        if raw is not None:
            for h in pd.date_range(a, b - pd.Timedelta(hours=1), freq="1h"):
                lo = int((h - a) / BAR) + 1                       # index in p of the first bar of the hour
                hi = lo + 12
                if hi - 1 > m or hi > len(p):
                    continue
                hr = raw[(raw["ts"] >= h) & (raw["ts"] < h + pd.Timedelta(hours=1))]
                if hr.empty:
                    continue
                dh = np.diff(p[lo - 1:hi])
                srows = sp[(sp["ts"] >= h) & (sp["ts"] < h + pd.Timedelta(hours=1))] if len(sp) else sp
                prev = p[lo - 1]
                hourly.append({
                    "product": coin, "hour": h.isoformat(), "candles": int(len(hr)),
                    "open": float(hr.sort_values("ts")["open"].iloc[0]), "high": float(hr["high"].max()),
                    "low": float(hr["low"].min()), "close": float(p[hi - 1]), "volume": float(hr["volume"].sum()),
                    "up_bars": int((dh > 0).sum()), "down_bars": int((dh < 0).sum()), "flat_bars": int((dh == 0).sum()),
                    "max_up_streak": int(np.max(streak[lo:hi])),
                    "ret_pct": float((p[hi - 1] / prev - 1) * 100) if prev else None,
                    "avg_spread_pct": float(srows["spread_pct"].mean()) if len(srows) else None,
                    "spread_samples": int(len(srows)),
                })
        new_carry[coin] = {
            "close": float(p[L]), "streak": int(streak[L]), "start": float(start_px[L]),
            "bstart": float(btc_start[L]) if btc_arr is not None and len(btc_arr) == len(p) and not np.isnan(btc_start[L]) else None,
        }
    return hourly, stats, new_carry


# [other databases, Postgres]
WATERMARK_SQL = ("SELECT json_extract(value, '$.watermark') FROM retention_state WHERE key = 'state'",
                 "SELECT CAST(value AS json)->>'watermark' FROM retention_state WHERE key = 'state'")


class MemoryStore:
    """In-memory stand-in with the same interface as SqlStore (used for tests)."""

    def __init__(self, candles, spreads=None):
        self.candles_df = candles.copy()
        self.spreads_df = spreads.copy() if spreads is not None else pd.DataFrame(columns=["product", "ts", "spread_pct"])
        self.hourly, self.stats, self._state = {}, {}, {"watermark": None, "carry": {}}

    def state(self):
        return json.loads(json.dumps(self._state))

    def watermark(self):
        return self._state["watermark"]

    def oldest_ts(self):
        return self.candles_df["ts"].min() if len(self.candles_df) else None

    def candles(self, a, b):
        d = self.candles_df
        return d[(d["ts"] >= a) & (d["ts"] < b)].copy()

    def spreads(self, a, b):
        d = self.spreads_df
        return d[(d["ts"] >= a) & (d["ts"] < b)].copy()

    def commit(self, hourly_rows, stats_delta, carry, watermark, prune_before):
        for r in hourly_rows:
            self.hourly[(r["product"], r["hour"])] = r
        for key, v in stats_delta.items():
            cur = self.stats.setdefault(key, [0, 0, 0, 0.0, 0, 0.0])
            for i in range(6):
                cur[i] += v[i]
        self._state = {"watermark": watermark, "carry": json.loads(json.dumps(carry))}
        pb = pd.Timestamp(prune_before)
        self.candles_df = self.candles_df[self.candles_df["ts"] >= pb]
        self.spreads_df = self.spreads_df[self.spreads_df["ts"] >= pb]


def roll_up(store, now=None, keep_hours=KEEP_HOURS, chunk_hours=24, log=print):
    """Summarise and delete everything older than keep_hours (whole hours only)."""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    boundary = (now - pd.Timedelta(hours=keep_hours)).floor("h")
    mark = store.watermark()
    if mark and pd.Timestamp(mark) >= boundary:                  # nothing is old enough yet
        return {"hours_rolled": 0, "hourly_rows": 0, "watermark": pd.Timestamp(mark)}
    st = store.state()
    wm = pd.Timestamp(st["watermark"]) if st["watermark"] else None
    if wm is None:
        oldest = store.oldest_ts()
        if oldest is None:
            return {"hours_rolled": 0}
        wm = pd.Timestamp(oldest).floor("h")
    carry, rolled, rows_n = st["carry"], 0, 0
    while wm < boundary:
        end = min(wm + pd.Timedelta(hours=chunk_hours), boundary)
        candles = store.candles(wm, end + EXTRA_BARS * BAR)
        spreads = store.spreads(wm, end)
        hourly, delta, carry = rollup_chunk(candles, spreads, wm, end, carry)
        store.commit(hourly, delta, carry, end.isoformat(), end)
        rolled += int((end - wm) / pd.Timedelta(hours=1))
        rows_n += len(hourly)
        wm = end
    if rolled:
        log(f"Rolled {rolled} hour(s) into summaries ({rows_n} hourly rows); raw data now starts {wm:%d %b %H:%M} UTC")
    return {"hours_rolled": rolled, "hourly_rows": rows_n, "watermark": wm}


class SqlStore:
    """Postgres (or SQLite) version of the roll-up store. One transaction per chunk."""

    def __init__(self, engine):
        from sqlalchemy import text
        self.engine, self.text = engine, text
        ddl = [
            "CREATE TABLE IF NOT EXISTS retention_state (key TEXT PRIMARY KEY, value TEXT)",
            "CREATE TABLE IF NOT EXISTS crypto_hourly (product TEXT NOT NULL, hour TEXT NOT NULL, candles INTEGER, "
            "open DOUBLE PRECISION, high DOUBLE PRECISION, low DOUBLE PRECISION, close DOUBLE PRECISION, volume DOUBLE PRECISION, "
            "up_bars INTEGER, down_bars INTEGER, flat_bars INTEGER, max_up_streak INTEGER, ret_pct DOUBLE PRECISION, "
            "avg_spread_pct DOUBLE PRECISION, spread_samples INTEGER, PRIMARY KEY (product, hour))",
            "CREATE TABLE IF NOT EXISTS streak_stats (k INTEGER, gbucket INTEGER, btc INTEGER, band INTEGER, n BIGINT, "
            "ups BIGINT, flats BIGINT, sum_next DOUBLE PRECISION, n_further BIGINT, sum_further DOUBLE PRECISION, "
            "PRIMARY KEY (k, gbucket, btc, band))",
        ]
        with engine.begin() as conn:
            for d in ddl:
                conn.execute(text(d))

    def _rows(self, sql, params):
        with self.engine.begin() as conn:
            return [tuple(r) for r in conn.execute(self.text(sql), params).fetchall()]

    def state(self):
        rows = self._rows("SELECT value FROM retention_state WHERE key = 'state'", {})
        return json.loads(rows[0][0]) if rows else {"watermark": None, "carry": {}}

    def watermark(self):
        """How far the summaries go, without reading the rest of the saved state (about 80 KB)."""
        rows = self._rows(WATERMARK_SQL[self.engine.dialect.name == "postgresql"], {})
        return rows[0][0] if rows else None

    def oldest_ts(self):
        rows = self._rows("SELECT MIN(ts) FROM crypto_5m", {})
        return None if not rows or rows[0][0] is None else pd.to_datetime(rows[0][0], utc=True)

    def candles(self, a, b):
        rows = self._rows("SELECT product, ts, open, high, low, close, volume FROM crypto_5m WHERE ts >= :a AND ts < :b",
                          {"a": a.isoformat(), "b": b.isoformat()})
        df = pd.DataFrame(rows, columns=["product", "ts", "open", "high", "low", "close", "volume"])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return df

    def spreads(self, a, b):
        try:
            rows = self._rows("SELECT product, ts, spread_pct FROM crypto_spread WHERE ts >= :a AND ts < :b",
                              {"a": a.isoformat(), "b": b.isoformat()})
        except Exception:
            rows = []
        df = pd.DataFrame(rows, columns=["product", "ts", "spread_pct"])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return df

    def commit(self, hourly_rows, stats_delta, carry, watermark, prune_before):
        t = self.text
        cols = ["product", "hour", "candles", "open", "high", "low", "close", "volume", "up_bars", "down_bars",
                "flat_bars", "max_up_streak", "ret_pct", "avg_spread_pct", "spread_samples"]
        with self.engine.begin() as conn:
            if hourly_rows:                     # one batched statement, not one round trip per row
                conn.execute(t("INSERT INTO crypto_hourly (" + ", ".join(cols) + ") VALUES (" + ", ".join(":" + c for c in cols)
                               + ") ON CONFLICT (product, hour) DO UPDATE SET " + ", ".join(f"{c} = EXCLUDED.{c}" for c in cols[2:])),
                             list(hourly_rows))
            stats = [{"k": k, "g": g, "b": b, "band": band, "n": v[0], "u": v[1], "f": v[2], "sn": v[3], "nf": v[4], "sf": v[5]}
                     for (k, g, b, band), v in stats_delta.items()]
            if stats:
                conn.execute(t(
                    "INSERT INTO streak_stats (k, gbucket, btc, band, n, ups, flats, sum_next, n_further, sum_further) "
                    "VALUES (:k, :g, :b, :band, :n, :u, :f, :sn, :nf, :sf) ON CONFLICT (k, gbucket, btc, band) DO UPDATE SET "
                    "n = streak_stats.n + EXCLUDED.n, ups = streak_stats.ups + EXCLUDED.ups, flats = streak_stats.flats + EXCLUDED.flats, "
                    "sum_next = streak_stats.sum_next + EXCLUDED.sum_next, n_further = streak_stats.n_further + EXCLUDED.n_further, "
                    "sum_further = streak_stats.sum_further + EXCLUDED.sum_further"), stats)
            conn.execute(t("INSERT INTO retention_state (key, value) VALUES ('state', :v) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value"),
                         {"v": json.dumps({"watermark": watermark, "carry": carry})})
            pb = pd.Timestamp(prune_before).isoformat()
            conn.execute(t("DELETE FROM crypto_5m WHERE ts < :p"), {"p": pb})
            try:
                conn.execute(t("DELETE FROM crypto_spread WHERE ts < :p"), {"p": pb})
            except Exception:
                pass
