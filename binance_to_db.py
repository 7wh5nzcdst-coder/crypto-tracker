"""
Collect 5-minute prices from Binance's public market-data address for coins that neither
Coinbase nor Kraken lists. No account or API key is needed.

Runs as its own job (.github/workflows/binance_5m.yml). USDT pairs only, and only coins with
at least MIN_TRADES trades in the last 24 hours. The first run fills 48 hours; later runs top
up. binance_state records how far it has got, so the recommender can wait for these prices.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine, text

import crypto_to_db as cb
import kraken_to_db as kr

API = "https://data-api.binance.vision/api/v3"   # Binance's market-data-only address
QUOTE = "USDT"
MIN_TRADES = 288                                 # an average of one trade per 5-minute bar

STATE_SQL = "CREATE TABLE IF NOT EXISTS binance_state (key TEXT PRIMARY KEY, value TEXT)"


def choose_pairs(symbols, activity, taken):
    """{product id: Binance symbol} for actively traded coins not already collected elsewhere."""
    out = {}
    for s in symbols:
        base = s["baseAsset"]
        if (s.get("status") != "TRADING" or s.get("quoteAsset") != QUOTE or base in taken or base in kr.NOT_COINS
                or activity.get(s["symbol"], 0) < MIN_TRADES):
            continue
        out[f"{base}-{QUOTE}"] = s["symbol"]
    return dict(sorted(out.items()))


def main():
    engine = create_engine(os.environ["DATABASE_URL"],
                           executemany_mode="values_plus_batch", executemany_batch_page_size=500)
    with engine.begin() as conn:
        conn.execute(text(STATE_SQL))
        row = conn.execute(text("SELECT value FROM binance_state WHERE key = 'state'")).fetchone()
    state = json.loads(row[0]) if row else {}

    end_ts = int(datetime.now(timezone.utc).timestamp()) // 300 * 300      # closed 5-minute bars only
    end = datetime.fromtimestamp(end_ts, timezone.utc)
    start = end - timedelta(hours=48)
    if state.get("until"):                       # top up, with a little overlap
        start = max(start, datetime.fromisoformat(state["until"]) - timedelta(minutes=30))
    wm = cb.summarised_until(engine)
    if wm is not None:
        start = max(start, wm)                   # older bars are already summarised and deleted

    listed = cb.get(f"{cb.API}/products")
    taken = {p["id"].rsplit("-", 1)[0] for p in listed if p.get("status") == "online" and not p.get("trading_disabled")}
    taken |= {pid.rsplit("-", 1)[0] for pid in kr.choose_pairs(kr.get("AssetPairs"), set())}
    activity = {t["symbol"]: int(t.get("count") or 0) for t in cb.get(f"{API}/ticker/24hr")}
    pairs = choose_pairs(cb.get(f"{API}/exchangeInfo")["symbols"], activity, taken)
    print(f"{len(pairs)} Binance coins not on Coinbase or Kraken; {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC")

    def one(item):
        pid, symbol = item
        try:
            data = cb.get(f"{API}/klines", {"symbol": symbol, "interval": "5m", "limit": 1000,
                                            "startTime": int(start.timestamp()) * 1000, "endTime": end_ts * 1000 - 1})
            return [{"product": pid, "ts": datetime.fromtimestamp(k[0] // 1000, timezone.utc), "open": float(k[1]),
                     "high": float(k[2]), "low": float(k[3]), "close": float(k[4]), "volume": float(k[5])}
                    for k in data if k[0] // 1000 < end_ts], None
        except Exception as exc:                 # keep going if one coin fails
            return [], f"{pid}: {exc}"

    data, failed = [], 0
    with ThreadPoolExecutor(cb.WORKERS) as pool:
        for rows, error in pool.map(one, pairs.items()):
            data.extend(rows)
            if error:
                failed += 1
                print(f"  skipped {error}")
    if pairs and failed > len(pairs) / 2:
        raise SystemExit(f"Binance failed for {failed} of {len(pairs)} coins; nothing saved")

    spreads = []
    try:                                         # one call returns every pair's best bid and ask
        ticks = {t["symbol"]: t for t in cb.get(f"{API}/ticker/bookTicker")}
        for pid, symbol in pairs.items():
            if symbol in ticks:
                bid, ask = float(ticks[symbol]["bidPrice"]), float(ticks[symbol]["askPrice"])
                if bid > 0 and ask >= bid:
                    spreads.append({"product": pid, "ts": end, "bid": bid, "ask": ask,
                                    "spread_pct": (ask - bid) / ((ask + bid) / 2) * 100})
    except Exception as exc:
        print(f"  no spreads this run: {exc}")

    with engine.begin() as conn:
        conn.execute(text(cb.CREATE_SQL))
        conn.execute(text(cb.CREATE_SPREAD_SQL))
        for i in range(0, len(data), 5000):
            conn.execute(text(cb.UPSERT_SQL), data[i:i + 5000])
        if spreads:
            conn.execute(text(cb.UPSERT_SPREAD_SQL), spreads)
        conn.execute(text("INSERT INTO binance_state (key, value) VALUES ('state', :v) "
                          "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value"),
                     {"v": json.dumps({"until": end.isoformat(), "coins": len(pairs)})})
    print(f"Upserted {len(data)} candles and {len(spreads)} spread snapshots; {failed} coins skipped")


if __name__ == "__main__":
    main()
