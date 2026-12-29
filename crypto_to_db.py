"""
Collect 5-minute candles for every online Coinbase GBP and USD pair, plus EUR or USDC pairs for coins that have neither, and upsert them
into a hosted Postgres database.

Environment variables:
    DATABASE_URL     postgresql://user:password@host:5432/dbname   (required)
    LOOKBACK_HOURS   how far back to fetch each run (default 2).
                     Set to 48 once to fill the 48-hour raw window, then unset.

No Coinbase API key is needed (public endpoints).
Candle format from Coinbase: [time, low, high, open, close, volume].
Coinbase publishes no candle for a 5-minute period with no trades, so gaps
are normal for thinly traded coins; the dashboard treats them as "no change".

Each run also records the best bid and ask for every coin (crypto_spread table).

After collecting, pipeline.post_collect() advances the automatic recommender and rolls
raw data older than 48 hours into permanent summaries (then deletes it). Backfills
(LOOKBACK_HOURS=48) are fine: the older part is summarised on the same run. Set
POST_COLLECT=0 to skip that step.
The paper-trading tab averages these to estimate the cost of buying then selling.
"""

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests
from sqlalchemy import create_engine, text

API = "https://api.exchange.coinbase.com"
GRANULARITY = 300                      # seconds = 5 minutes
MAX_CANDLES = 290                      # API limit is 300 per request
QUOTES = ("GBP", "USD")               # every pair in these
EXTRA_QUOTES = ("EUR", "USDC")        # only for coins with no GBP or USD pair; first match wins
INTERVAL = 0.13                        # at most ~8 requests a second (Coinbase allows 10)
WORKERS = 8
_lock, _next = threading.Lock(), [0.0]
LOOKBACK_HOURS = float(os.environ.get("LOOKBACK_HOURS", "2"))

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS crypto_5m (
    product  TEXT        NOT NULL,
    ts       TIMESTAMPTZ NOT NULL,
    open     DOUBLE PRECISION,
    high     DOUBLE PRECISION,
    low      DOUBLE PRECISION,
    close    DOUBLE PRECISION,
    volume   DOUBLE PRECISION,
    PRIMARY KEY (product, ts)
);
"""

UPSERT_SQL = """
INSERT INTO crypto_5m (product, ts, open, high, low, close, volume)
VALUES (:product, :ts, :open, :high, :low, :close, :volume)
ON CONFLICT (product, ts) DO UPDATE SET
    open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low,
    close = EXCLUDED.close, volume = EXCLUDED.volume;
"""


CREATE_SPREAD_SQL = """
CREATE TABLE IF NOT EXISTS crypto_spread (
    product     TEXT        NOT NULL,
    ts          TIMESTAMPTZ NOT NULL,
    bid         DOUBLE PRECISION,
    ask         DOUBLE PRECISION,
    spread_pct  DOUBLE PRECISION,
    PRIMARY KEY (product, ts)
);
"""

UPSERT_SPREAD_SQL = """
INSERT INTO crypto_spread (product, ts, bid, ask, spread_pct)
VALUES (:product, :ts, :bid, :ask, :spread_pct)
ON CONFLICT (product, ts) DO UPDATE SET
    bid = EXCLUDED.bid, ask = EXCLUDED.ask, spread_pct = EXCLUDED.spread_pct;
"""


def throttle():
    """Share one request budget between all the download threads."""
    with _lock:
        wait = _next[0] - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _next[0] = time.monotonic() + INTERVAL


def get(url, params=None):
    for attempt in range(6):
        throttle()
        r = requests.get(
            url,
            params=params,
            timeout=20,
            headers={"User-Agent": "crypto-5m-collector"},
        )
        if r.status_code == 429:           # rate limited: back off and retry
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Rate limited too many times: {url}")


def quoted_products():
    products = get(f"{API}/products")
    return choose_pairs(products)


def choose_pairs(products):
    live = [p for p in products if p.get("status") == "online" and not p.get("trading_disabled")]
    base = lambda p: p["id"].rsplit("-", 1)[0]
    chosen = {p["id"] for p in live if p.get("quote_currency") in QUOTES}
    have = {base(p) for p in live if p["id"] in chosen}
    for quote in EXTRA_QUOTES:
        for p in live:
            if p.get("quote_currency") == quote and base(p) not in have:
                chosen.add(p["id"])
                have.add(base(p))
    chosen |= {p["id"] for p in live if p["id"] == "BTC-EUR"}      # needed to convert EUR prices to pounds
    return sorted(chosen)


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_candles(product, start, end):
    rows = []
    span = timedelta(seconds=GRANULARITY * MAX_CANDLES)
    cur = start
    while cur < end:
        nxt = min(cur + span, end)
        data = get(
            f"{API}/products/{product}/candles",
            {"granularity": GRANULARITY, "start": iso(cur), "end": iso(nxt)},
        )
        rows.extend(data)
        cur = nxt
    return rows


def summarised_until(engine):
    """Bars before this time were rolled into summaries and deleted; do not re-insert them."""
    try:
        with engine.connect() as conn:
            row = conn.execute(text("SELECT value FROM retention_state WHERE key = 'state'")).fetchone()
        wm = json.loads(row[0]).get("watermark") if row else None
        return datetime.fromisoformat(wm) if wm else None
    except Exception:                          # table not created yet
        return None


def main():
    now = datetime.now(timezone.utc)
    # Only store CLOSED 5-minute bars: end at the latest 5-minute boundary
    end_ts = int(now.timestamp()) // GRANULARITY * GRANULARITY
    end = datetime.fromtimestamp(end_ts, timezone.utc)
    start = end - timedelta(hours=LOOKBACK_HOURS)

    products = quoted_products()
    counts = {q: sum(p.endswith("-" + q) for p in products) for q in QUOTES + EXTRA_QUOTES}
    print(f"{len(products)} products {counts}; {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC")

    def one(pid):
        candles, spread = [], None
        try:
            for t, low, high, op, close, vol in fetch_candles(pid, start, end):
                if start.timestamp() <= t < end_ts:
                    candles.append({
                        "product": pid, "ts": datetime.fromtimestamp(t, timezone.utc),
                        "open": op, "high": high, "low": low, "close": close, "volume": vol,
                    })
        except Exception as exc:               # keep going if one coin fails
            print(f"  skipped {pid}: {exc}")
        try:                                   # best bid / ask right now
            tk = get(f"{API}/products/{pid}/ticker")
            bid, ask = float(tk["bid"]), float(tk["ask"])
            if bid > 0 and ask >= bid:
                spread = {"product": pid, "ts": end, "bid": bid, "ask": ask,
                          "spread_pct": (ask - bid) / ((ask + bid) / 2) * 100}
        except Exception as exc:
            print(f"  no spread for {pid}: {exc}")
        return candles, spread

    records, spread_rows = {}, []
    with ThreadPoolExecutor(WORKERS) as pool:
        for i, (candles, spread) in enumerate(pool.map(one, products), 1):
            records.update({(r["product"], r["ts"]): r for r in candles})
            if spread:
                spread_rows.append(spread)
            if i % 50 == 0:
                print(f"  {i}/{len(products)} done")

    rows = list(records.values())
    if not rows:
        print("No candles returned.")
        return

    engine = create_engine(os.environ["DATABASE_URL"],
                           executemany_mode="values_plus_batch", executemany_batch_page_size=500)
    wm = summarised_until(engine)
    if wm is not None:                         # older bars were already summarised and deleted
        before = len(rows)
        rows = [r for r in rows if r["ts"] >= wm]
        spread_rows = [r for r in spread_rows if r["ts"] >= wm]
        if before != len(rows):
            print(f"Skipped {before - len(rows)} candles older than {wm:%Y-%m-%d %H:%M} UTC (already summarised)")
    with engine.begin() as conn:
        conn.execute(text(CREATE_SQL))
        conn.execute(text(CREATE_SPREAD_SQL))
        for i in range(0, len(rows), 5000):
            conn.execute(text(UPSERT_SQL), rows[i:i + 5000])
        if spread_rows:
            conn.execute(text(UPSERT_SPREAD_SQL), spread_rows)
    print(f"Upserted {len(rows)} candles and {len(spread_rows)} spread snapshots")

    if os.environ.get("POST_COLLECT", "1") != "0":
        from pipeline import post_collect
        post_collect(engine)


if __name__ == "__main__":
    main()
