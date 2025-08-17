#!/usr/bin/env python3
"""
Live tiny-money test script for Bybit using ccxt and dotenv.

This updated version loads API keys from a local .env (via python-dotenv) if present,
performs safety checks, and logs events. By default RUN_LIVE is False. To run live,
set RUN_LIVE=1 in the environment (or change the variable in the script) and ensure
BYBIT_TESTNET=0 for mainnet or 1 for testnet.

Usage:
  pip install ccxt python-dotenv
  Create a .env next to this script or set env vars BYBIT_API_KEY and BYBIT_API_SECRET.
  python live_small_test.py

CAUTION: Read the code and test on Bybit Testnet before using real funds.
"""

import os
import time
import json
from decimal import Decimal, ROUND_DOWN, getcontext
from pathlib import Path
from dotenv import load_dotenv
import ccxt
from datetime import datetime

getcontext().prec = 18
getcontext().rounding = ROUND_DOWN

# ----------------- CONFIG (defaults) -----------------
SYMBOL = os.getenv('SYMBOL', 'BTC/USDT')
ORDER_USDT = Decimal(os.getenv('ORDER_USDT', '10'))        # how many USDT to spend on the test buy (small sum)
MIN_ORDER_USDT = Decimal(os.getenv('MIN_ORDER_USDT', '10'))
TAKE_PROFIT_PCT = Decimal(os.getenv('TAKE_PROFIT_PCT', '0.02'))
STOP_LOSS_PCT = Decimal(os.getenv('STOP_LOSS_PCT', '-0.01'))

# Control: to actually place live orders set RUN_LIVE=1 in environment or change here
RUN_LIVE = os.getenv('RUN_LIVE', '0') == '1'

LOG_FILE = os.getenv('LIVE_LOG_FILE', 'live_test_log.json')

# Load .env from script directory (if present)
env_path = Path(__file__).resolve().parent / '.env'
if env_path.exists():
    load_dotenv(dotenv_path=env_path)

# Read keys from environment (either loaded from .env or actual env)
API_KEY = os.getenv('BYBIT_API_KEY')
API_SECRET = os.getenv('BYBIT_API_SECRET')
USE_TESTNET_ENV = os.getenv('BYBIT_TESTNET', '0') == '1'

# ----------------- Helper functions -----------------

def init_exchange():
    if not API_KEY or not API_SECRET:
        raise SystemExit("API keys not found in BYBIT_API_KEY / BYBIT_API_SECRET (check .env or env vars)")

    exchange = ccxt.bybit({
        'apiKey': API_KEY,
        'secret': API_SECRET,
        'enableRateLimit': True,
    })

    # sandbox/testnet
    if USE_TESTNET_ENV:
        try:
            exchange.set_sandbox_mode(True)
            print("Sandbox/testnet mode enabled (ccxt).")
        except Exception:
            print("Note: ccxt.bybit sandbox mode may not be available in this ccxt build.")

    exchange.load_markets()
    return exchange


def safe_decimal(x):
    return Decimal(str(x))


def truncate_amount(amount: Decimal, precision: int = 8) -> Decimal:
    fmt = Decimal(1).scaleb(-precision)
    return (amount // fmt) * fmt


def estimate_slippage_and_amount(exchange, symbol: str, usdt_amount: Decimal):
    ob = exchange.fetch_order_book(symbol, limit=50)
    asks = ob.get('asks', [])
    remaining_usdt = float(usdt_amount)
    accumulated_qty = 0.0
    weighted_sum = 0.0

    if not asks:
        return None, None, None

    for price, qty in asks:
        level_usdt = price * qty
        if remaining_usdt <= 0:
            break
        take_usdt = min(level_usdt, remaining_usdt)
        take_qty = take_usdt / price
        weighted_sum += take_qty * price
        accumulated_qty += take_qty
        remaining_usdt -= take_usdt

    if accumulated_qty == 0:
        return None, None, None
    avg_price = weighted_sum / accumulated_qty
    slippage_pct = (avg_price - asks[0][0]) / asks[0][0]
    return Decimal(str(avg_price)), Decimal(str(slippage_pct)), Decimal(str(accumulated_qty))


def place_market_buy(exchange, symbol: str, amount_usdt: Decimal):
    markets = exchange.markets
    market = markets.get(symbol)
    if not market:
        raise ValueError(f"Market {symbol} not available on exchange")

    est_price, est_slippage, est_qty = estimate_slippage_and_amount(exchange, symbol, amount_usdt)
    if est_price is None:
        raise RuntimeError("Orderbook empty / cannot estimate price")

    base_precision = market.get('precision', {}).get('amount', 8)
    qty = (amount_usdt / est_price).quantize(Decimal(1).scaleb(-base_precision))
    qty = truncate_amount(qty, precision=base_precision)

    print(f"Estimated avg price: {est_price:.2f}, estimated slippage: {float(est_slippage)*100:.3f}%, qty: {qty}")
    if not RUN_LIVE:
        print("DRY RUN: would place market buy for qty =", qty)
        return {'info': 'dry_run', 'avg_price_est': float(est_price), 'qty': float(qty), 'slippage_est': float(est_slippage)}

    try:
        print("Placing MARKET BUY order ...")
        order = exchange.create_market_buy_order(symbol, float(qty))
        return order
    except Exception as e:
        raise


def place_protective_orders(exchange, symbol: str, bought_price: Decimal, qty: Decimal):
    results = {'tp': None, 'sl': None}
    tp_price = (bought_price * (Decimal('1') + TAKE_PROFIT_PCT)).quantize(Decimal('0.01'))
    sl_price = (bought_price * (Decimal('1') + STOP_LOSS_PCT)).quantize(Decimal('0.01'))

    market = exchange.markets.get(symbol)
    base_precision = market.get('precision', {}).get('amount', 8)
    qty = truncate_amount(qty, precision=base_precision)

    try:
        if RUN_LIVE:
            print(f"Placing LIMIT SELL (TP) @ {tp_price} qty {qty}")
            tp_order = exchange.create_limit_sell_order(symbol, float(qty), float(tp_price))
            results['tp'] = tp_order
        else:
            results['tp'] = {'info': 'dry_run', 'tp_price': float(tp_price)}
    except Exception as e:
        results['tp'] = {'error': str(e)}

    try:
        if RUN_LIVE:
            print(f"Attempting conditional STOP-LOSS @ {sl_price} qty {qty}")
            params = {'stopPrice': float(sl_price)}
            sl_order = exchange.create_order(symbol, 'market', 'sell', float(qty), None, params)
            results['sl'] = sl_order
        else:
            results['sl'] = {'info': 'dry_run', 'sl_price': float(sl_price)}
    except Exception as e:
        results['sl'] = {'error': str(e)}

    return results


def log_event(ev: dict):
    ev['ts'] = datetime.utcnow().isoformat()
    try:
        with open(LOG_FILE, 'a') as f:
            f.write(json.dumps(ev) + "\n")
    except Exception:
        print("Warning: failed to write log file")


def main():
    print("LIVE small-money test script (updated with dotenv)")
    print("RUN_LIVE =", RUN_LIVE)
    exchange = init_exchange()

    if ORDER_USDT < MIN_ORDER_USDT:
        raise SystemExit(f"ORDER_USDT ({ORDER_USDT}) < MIN_ORDER_USDT ({MIN_ORDER_USDT}) - adjust config")

    balance = exchange.fetch_balance()
    usdt_balance = Decimal(str(balance.get('total', {}).get('USDT', 0) or balance.get('free', {}).get('USDT', 0)))
    print("USDT balance:", usdt_balance)
    if usdt_balance < ORDER_USDT:
        raise SystemExit("Insufficient USDT balance for the test order")

    est = estimate_slippage_and_amount(exchange, SYMBOL, ORDER_USDT)
    if est[0] is None:
        raise SystemExit("Can't estimate orderbook execution price (empty orderbook)")

    est_price, est_slippage, est_qty = est
    if est_slippage is not None and abs(est_slippage) > 0.05 and RUN_LIVE:
        raise SystemExit(f"Estimated slippage {float(est_slippage)*100:.2f}% > 5% — abort for safety")

    try:
        result = place_market_buy(exchange, SYMBOL, ORDER_USDT)
        log_event({'action': 'market_buy_attempt', 'symbol': SYMBOL, 'order_usdt': float(ORDER_USDT), 'result': result})
    except Exception as e:
        log_event({'action': 'market_buy_failed', 'symbol': SYMBOL, 'error': str(e)})
        raise

    if not RUN_LIVE:
        print("Dry-run complete. No live orders placed.")
        return

    try:
        filled_qty = Decimal(str(result.get('filled', result.get('amount', 0) or 0)))
        avg_price = Decimal(str(result.get('average', result.get('price', est_price))))
    except Exception:
        filled_qty = Decimal('0')
        avg_price = est_price

    print("Bought qty:", filled_qty, "avg price:", avg_price)

    try:
        protect = place_protective_orders(exchange, SYMBOL, avg_price, filled_qty)
        log_event({'action': 'protect_orders', 'symbol': SYMBOL, 'protect': protect})
        print("Protective orders result:", protect)
    except Exception as e:
        log_event({'action': 'protect_failed', 'error': str(e)})
        print("Failed to place protective orders:", e)

    log_event({'action': 'completed_test_trade', 'symbol': SYMBOL, 'bought_qty': float(filled_qty), 'avg_price': float(avg_price)})
    print("Test trade complete. Check log:", LOG_FILE)


if __name__ == "__main__":
    main()
