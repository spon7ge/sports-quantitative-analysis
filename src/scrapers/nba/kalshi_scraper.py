"""
Kalshi NBA scraper (team markets + player props)

Setup:
    pip install requests cryptography python-dotenv

Put your credentials in .env (or the environment):
    KALSHI_API_KEY_ID      -> API key ID (UUID)
    KALSHI_PRIVATE_KEY     -> PEM file path, PEM text, or base64 PKCS#8 key

Run:
    python kalshi_scraper.py                     # writes kalshi_nba.json
    python kalshi_scraper.py --out my.json --max-markets 50
"""

import argparse
import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

# ----------------------------- CONFIG ---------------------------------------
API_KEY_ID = os.getenv("KALSHI_API_KEY_ID", "YOUR_API_KEY_ID")
PRIVATE_KEY_PATH = os.getenv("KALSHI_PRIVATE_KEY", "kalshi_private_key.pem")

BASE_URL = "https://api.elections.kalshi.com"   # serves all Kalshi markets
API_PREFIX = "/trade-api/v2"

# Series discovery: any Sports series whose ticker starts with one of these.
NBA_PREFIXES = ("KXNBA",)
# Skip long-dated futures (championship, MVP, etc.). Set to [] to keep everything.
EXCLUDE_SERIES_CONTAINS = ("KXNBAMVP", "KXNBAROY", "KXNBADPOY", "KXNBAMIP",
                           "KXNBASIXTH", "KXNBACOY", "KXNBAEAST", "KXNBAWEST",
                           "KXNBAWINS", "KXNBAPLAYOFF", "KXNBAFINALSMVP")
# Fallback if discovery returns nothing (game winner, spread, total, player props)
FALLBACK_SERIES = ["KXNBAGAME", "KXNBASPREAD", "KXNBATOTAL",
                   "KXNBAPTS", "KXNBAREB", "KXNBAAST", "KXNBA3PT"]

ORDERBOOK_DEPTH = 10      # levels per side
TRADES_LIMIT = 20         # recent trades per market
WORKERS = 4               # parallel requests (keep low for rate limits)
# ----------------------------------------------------------------------------


def load_private_key(value: str):
    """Load a PEM file, PEM text, or base64 PKCS#8 private key.

    Kalshi issues either an RSA PEM file or an Ed25519 key. The env value may
    be the file path or the key itself.
    """
    text = value.strip().strip("'").strip('"')
    if "-----BEGIN" in text:
        return serialization.load_pem_private_key(text.encode(), password=None)

    path = Path(text).expanduser()
    if path.is_file():
        return serialization.load_pem_private_key(path.read_bytes(), password=None)

    compact = "".join(text.split())
    try:
        der = base64.b64decode(compact, validate=True)
    except Exception:
        der = b""
    if der.startswith(b"\x30"):
        try:
            return serialization.load_der_private_key(der, password=None)
        except ValueError:
            pass

    looks_like_path = text.endswith(".pem") or text.startswith(("/", ".", "~")) or "\\" in text
    if looks_like_path:
        raise FileNotFoundError(f"Kalshi private key file not found: {text}")
    raise ValueError(
        "KALSHI_PRIVATE_KEY must be a PEM file path, PEM text, or base64 PKCS#8 private key"
    )


class KalshiClient:
    def __init__(self, key_id, key_path):
        self.key_id = key_id
        self.private_key = load_private_key(key_path)
        self.session = requests.Session()

    def _sign(self, ts_ms, method, path):
        msg = f"{ts_ms}{method}{path}".encode()
        # Ed25519 signs the timestamp+method+path text directly. RSA keys use
        # RSA-PSS SHA-256, which is what Kalshi verifies for that key type.
        if isinstance(self.private_key, ed25519.Ed25519PrivateKey):
            sig = self.private_key.sign(msg)
        else:
            sig = self.private_key.sign(
                msg,
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                            salt_length=padding.PSS.DIGEST_LENGTH),
                hashes.SHA256(),
            )
        return base64.b64encode(sig).decode()

    def get(self, endpoint, params=None, retries=5):
        path = API_PREFIX + endpoint
        for attempt in range(retries):
            ts = str(int(time.time() * 1000))
            headers = {
                "KALSHI-ACCESS-KEY": self.key_id,
                "KALSHI-ACCESS-TIMESTAMP": ts,
                # signature uses the path WITHOUT query string
                "KALSHI-ACCESS-SIGNATURE": self._sign(ts, "GET", path),
            }
            r = self.session.get(BASE_URL + path, headers=headers, params=params, timeout=20)
            if r.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"Rate limited too many times on {endpoint}")

    def paginate(self, endpoint, key, params=None):
        params = dict(params or {})
        params.setdefault("limit", 1000)
        out = []
        while True:
            data = self.get(endpoint, params)
            out.extend(data.get(key, []))
            cursor = data.get("cursor")
            if not cursor:
                break
            params["cursor"] = cursor
        return out


# ------------------------------ helpers -------------------------------------
def to_dollars(m, base):
    """Read a price as dollars. Handles '<base>_dollars' or legacy cents '<base>'."""
    v = m.get(f"{base}_dollars")
    if v is not None:
        try:
            return float(v)
        except (TypeError, ValueError):
            pass
    v = m.get(base)
    if v is None:
        return None
    return round(float(v) / 100, 4)


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_time(s):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def normalize_levels(levels):
    """Orderbook levels -> [{'price': dollars, 'quantity': n}], best price first."""
    out = []
    for lvl in levels or []:
        if isinstance(lvl, (list, tuple)) and len(lvl) >= 2:
            price, qty = lvl[0], lvl[1]
            price = float(price)
            # cent ints (1-99) vs dollar strings ("0.5200")
            price = price / 100 if price > 1 else price
            out.append({"price": round(price, 4), "quantity": to_float(qty)})
    out.sort(key=lambda x: x["price"], reverse=True)
    return out[:ORDERBOOK_DEPTH]


def get_orderbook(client, ticker):
    try:
        data = client.get(f"/markets/{ticker}/orderbook", {"depth": ORDERBOOK_DEPTH})
    except Exception as e:
        return {"yes": [], "no": [], "error": str(e)}
    ob = data.get("orderbook_fp") or data.get("orderbook") or {}
    yes = ob.get("yes_dollars") or ob.get("yes") or []
    no = ob.get("no_dollars") or ob.get("no") or []
    return {"yes": normalize_levels(yes), "no": normalize_levels(no)}


def get_trades(client, ticker):
    try:
        data = client.get("/markets/trades", {"ticker": ticker, "limit": TRADES_LIMIT})
    except Exception as e:
        return [{"error": str(e)}]
    trades = []
    for t in data.get("trades", []):
        trades.append({
            "trade_id": t.get("trade_id"),
            "created_time": t.get("created_time"),
            "yes_price": to_dollars(t, "yes_price"),
            "no_price": to_dollars(t, "no_price"),
            "count": to_float(t.get("count_fp", t.get("count"))),
            "taker_side": t.get("taker_side"),
        })
    return trades


def build_record(client, m, scraped_at):
    ticker = m.get("ticker")
    last = to_dollars(m, "last_price")
    bid = to_dollars(m, "yes_bid")
    ask = to_dollars(m, "yes_ask")
    prev = to_dollars(m, "previous_price")
    vol = to_float(m.get("volume_24h_fp", m.get("volume_24h")))
    liq = to_dollars(m, "liquidity")
    oi = to_float(m.get("open_interest_fp", m.get("open_interest")))

    spread = round(ask - bid, 4) if ask is not None and bid is not None else None
    day_change = round(last - prev, 4) if last is not None and prev is not None else None
    day_change_pct = (round(day_change / prev * 100, 2)
                      if day_change is not None and prev else None)
    dollar_volume = round(vol * last, 2) if vol is not None and last is not None else None

    timer = m.get("settlement_timer_seconds")
    if timer is None:
        close = parse_time(m.get("close_time", ""))
        if close:
            timer = max(0, int((close - datetime.now(timezone.utc)).total_seconds()))

    return {
        "type": "market",
        "scraped_at": scraped_at,
        "market_info": {
            "ticker": ticker,
            "event_ticker": m.get("event_ticker"),
            "series_ticker": m.get("_series_ticker"),
            "title": m.get("title"),
            "subtitle": m.get("yes_sub_title") or m.get("subtitle"),
            "last_price": last,
            "yes_bid": bid,
            "yes_ask": ask,
            "bid_ask_spread": spread,
            "prev_day_price": prev,
            "day_change": day_change,
            "day_change_pct": day_change_pct,
            "volume_24h": vol,
            "dollar_volume": dollar_volume,
            "liquidity": liq,
            "open_interest": oi,
            "can_close_early": m.get("can_close_early"),
            "settlement_timer_seconds": timer,
        },
        "orderbook": get_orderbook(client, ticker),
        "recent_trades": get_trades(client, ticker),
    }


def discover_nba_series(client):
    try:
        series = client.get("/series", {"category": "Sports"}).get("series", [])
    except Exception as e:
        print(f"Series discovery failed ({e}); using fallback list")
        series = []
    tickers = []
    for s in series:
        t = s.get("ticker", "")
        if t.startswith(NBA_PREFIXES) and not any(x in t for x in EXCLUDE_SERIES_CONTAINS):
            tickers.append(t)
    return sorted(set(tickers)) or FALLBACK_SERIES


# -------------------------------- main --------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="kalshi_nba.json")
    ap.add_argument("--max-markets", type=int, default=0, help="0 = no limit")
    ap.add_argument("--status", default="open")
    args = ap.parse_args()

    client = KalshiClient(API_KEY_ID, PRIVATE_KEY_PATH)

    series_list = discover_nba_series(client)
    print(f"NBA series: {series_list}")

    markets = []
    for s in series_list:
        try:
            ms = client.paginate("/markets", "markets",
                                 {"series_ticker": s, "status": args.status})
        except Exception as e:
            print(f"  {s}: failed ({e})")
            continue
        for m in ms:
            m["_series_ticker"] = s
        print(f"  {s}: {len(ms)} markets")
        markets.extend(ms)

    if args.max_markets:
        markets = markets[: args.max_markets]

    scraped_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        records = list(pool.map(lambda m: build_record(client, m, scraped_at), markets))

    with open(args.out, "w") as f:
        json.dump(records, f, indent=2)
    print(f"Saved {len(records)} markets -> {args.out}")


if __name__ == "__main__":
    main()