"""
Collect 5-minute prices from Kraken's public API for coins Coinbase does not list.

Runs as its own job (.github/workflows/kraken_5m.yml). It writes to the same tables as
crypto_to_db.py, one pair per coin (GBP, else USD, else EUR). The first run fills 48 hours;
later runs top up from where the last one finished. No API key is needed.

The roll-up and the recommender stay in the Coinbase job. kraken_state records how far this
job has got, so the recommender can wait for Kraken prices before trading on them.
"""

import json
import os
import time
from datetime import datetime, timedelta, timezone

import requests
from sqlalchemy import create_engine, text

import crypto_to_db as cb

API = "https://api.kraken.com/0/public"
INTERVAL = 1.1                                   # seconds between requests (Kraken's public limit is about 1 a second)
QUOTES = ("GBP", "USD", "EUR")                   # first match wins
ALIASES = {"XBT": "BTC", "XDG": "DOGE"}          # Kraken's names -> Coinbase's
NOT_COINS = {"GBP", "USD", "EUR", "AUD", "CAD", "CHF", "JPY", "AED", "USDT", "USDC", "DAI", "PYUSD", "USDG", "USDE",
             "USDQ", "USDR", "USD1", "TUSD", "FDUSD", "RLUSD", "AUSD", "EURT", "EURC", "EURR", "EURQ", "GBPT", "TGBP"}

STATE_SQL = "CREATE TABLE IF NOT EXISTS kraken_state (key TEXT PRIMARY KEY, value TEXT)"
_next = [0.0]


def get(path, params=None):
    for attempt in range(6):
        wait = _next[0] - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _next[0] = time.monotonic() + INTERVAL
        r = requests.get(f"{API}/{path}", params=params, timeout=30, headers={"User-Agent": "crypto-5m-collector"})
        if r.status_code != 429:
            r.raise_for_status()
            body = r.json()
            errors = body.get("error") or []
            if not errors:
                return body["result"]
            if not any("Rate limit" in e or "Too many" in e for e in errors):
                raise RuntimeError(", ".join(errors))
        time.sleep(3 * 2 ** attempt)             # rate limited: back off and retry
    raise RuntimeError(f"Rate limited too many times: {path}")


def choose_pairs(asset_pairs, coinbase_bases):
    """{product id: Kraken pair key} for coins Coinbase does not have."""
    best = {}
    for key, info in asset_pairs.items():
        if "/" not in info.get("wsname", "") or info.get("status", "online") != "online":
            continue
        base, quote = (ALIASES.get(x, x) for x in info["wsname"].split("/"))
        if quote not in QUOTES or base in NOT_COINS or base in coinbase_bases:
            continue
        rank = QUOTES.index(quote)
        if base not in best or rank < best[base][0]:
            best[base] = (rank, f"{base}-{quote}", key)
    return {pid: key for _, pid, key in sorted(best.values(), key=lambda x: x[1])}


def read_state(engine):
    with engine.begin() as conn:
        conn.execute(text(STATE_SQL))
        row = conn.execute(text("SELECT value FROM kraken_state WHERE key = 'state'")).fetchone()
    return json.loads(row[0]) if row else {}


def main():
    engine = create_engine(os.environ["DATABASE_URL"],
                           executemany_mode="values_plus_batch", executemany_batch_page_size=500)
    state = read_state(engine)
    end_ts = int(datetime.now(timezone.utc).timestamp()) // 300 * 300      # closed 5-minute bars only
    end = datetime.fromtimestamp(end_ts, timezone.utc)
    start = end - timedelta(hours=48)
    if state.get("until"):                       # top up, with a little overlap
        start = max(start, datetime.fromisoformat(state["until"]) - timedelta(minutes=30))
    wm = cb.summarised_until(engine)
    if wm is not None:
        start = max(start, wm)                   # older bars are already summarised and deleted

    listed = cb.get(f"{cb.API}/products")
    bases = {p["id"].rsplit("-", 1)[0] for p in listed if p.get("status") == "online" and not p.get("trading_disabled")}
    pairs = choose_pairs(get("AssetPairs"), bases)
    print(f"{len(pairs)} Kraken coins not on Coinbase; {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC")

    rows, failed = {}, 0
    for i, (pid, key) in enumerate(pairs.items(), 1):
        try:
            result = get("OHLC", {"pair": key, "interval": 5, "since": int(start.timestamp()) - 300})
            candles = next(v for k, v in result.items() if k != "last")
            for t, op, high, low, close, _vwap, vol, _count in candles:
                if start.timestamp() <= t < end_ts:
                    rows[(pid, t)] = {"product": pid, "ts": datetime.fromtimestamp(t, timezone.utc), "open": float(op),
                                      "high": float(high), "low": float(low), "close": float(close), "volume": float(vol)}
        except Exception as exc:                 # keep going if one coin fails
            failed += 1
            print(f"  skipped {pid}: {exc}")
        if i % 50 == 0:
            print(f"  {i}/{len(pairs)} done")
    if pairs and failed > len(pairs) / 2:
        raise SystemExit(f"Kraken failed for {failed} of {len(pairs)} coins; nothing saved")

    spreads = []
    try:                                         # one call returns every pair's best bid and ask
        ticks = get("Ticker")
        for pid, key in pairs.items():
            if key in ticks:
                bid, ask = float(ticks[key]["b"][0]), float(ticks[key]["a"][0])
                if bid > 0 and ask >= bid:
                    spreads.append({"product": pid, "ts": end, "bid": bid, "ask": ask,
                                    "spread_pct": (ask - bid) / ((ask + bid) / 2) * 100})
    except Exception as exc:
        print(f"  no spreads this run: {exc}")

    data = list(rows.values())
    with engine.begin() as conn:
        conn.execute(text(cb.CREATE_SQL))
        conn.execute(text(cb.CREATE_SPREAD_SQL))
        for i in range(0, len(data), 5000):
            conn.execute(text(cb.UPSERT_SQL), data[i:i + 5000])
        if spreads:
            conn.execute(text(cb.UPSERT_SPREAD_SQL), spreads)
        conn.execute(text("INSERT INTO kraken_state (key, value) VALUES ('state', :v) "
                          "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value"),
                     {"v": json.dumps({"until": end.isoformat(), "coins": len(pairs)})})
    print(f"Upserted {len(data)} candles and {len(spreads)} spread snapshots; {failed} coins skipped")


if __name__ == "__main__":
    main()
