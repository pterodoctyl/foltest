import os
import time
import math
import json
import logging
from datetime import datetime, timedelta

import ccxt
import pandas as pd
import numpy as np
import talib as ta
import pandas_ta as pta
from scipy.signal import argrelextrema

# Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler("trading_bot.log"), logging.StreamHandler()]
)
logger = logging.getLogger("EnhancedBybitCCXT")

# Retry decorator for network calls
def retry_on_exception(retries=3, backoff=1.5, allowed_exceptions=(Exception,)):
    def decorator(fn):
        def wrapper(*args, **kwargs):
            attempt = 0
            while True:
                try:
                    return fn(*args, **kwargs)
                except allowed_exceptions as e:
                    attempt += 1
                    if attempt > retries:
                        logger.error(f"Function {fn.__name__} failed after {attempt} attempts: {e}")
                        raise
                    sleep_time = backoff ** attempt
                    logger.warning(f"Transient error in {fn.__name__}: {e}. Retrying in {sleep_time:.1f}s...")
                    time.sleep(sleep_time)
        return wrapper
    return decorator


class EnhancedBybitTradingBot:
    def __init__(self):
        self.api_key = os.getenv('BYBIT_API_KEY')
        self.api_secret = os.getenv('BYBIT_API_SECRET')
        if not self.api_key or not self.api_secret:
            raise ValueError('API keys not found in environment variables')

        # CCXT client (Bybit)
        self.client = ccxt.bybit({
            'apiKey': self.api_key,
            'secret': self.api_secret,
            'enableRateLimit': True,
        })

        # Enable sandbox if requested (demo mode on Bybit)
        if os.getenv('BYBIT_SANDBOX') == '1':
            try:
                self.client.set_sandbox_mode(True)
                logger.info('Sandbox mode enabled for Bybit (demo).')
            except Exception:
                logger.warning('Sandbox mode not supported by this ccxt/bybit version.')

        # Trading config
        self.symbol = 'BTC/USDT'  # ccxt symbol format
        self.timeframe = '5m'
        self.limit = 500

        # Strategy params
        self.initial_investment_percent = 0.95
        self.take_profit = 0.03
        self.stop_loss = -0.02
        self.trailing_stop_activation = 0.02
        self.trailing_stop_distance = 0.01

        # DCA params
        self.max_safety_orders = 8
        self.initial_safety_order_trigger = -0.018
        self.safety_order_count = 0

        # State
        self.balance = 0.0
        self.btc_balance = 0.0
        self.trade_history = []
        self.current_trade = None

        # Market info cache
        self.market_info = None

        # Initialize
        self.update_balance()
        self._load_market_info()

    @retry_on_exception(retries=4, backoff=1.5)
    def _load_market_info(self):
        markets = self.client.load_markets()
        if self.symbol in markets:
            self.market_info = markets[self.symbol]
            logger.info(f"Loaded market info for {self.symbol}")
        else:
            # Try to find a matching symbol (case-insensitive)
            for k in markets:
                if k.replace('-', '/').upper() == self.symbol.upper():
                    self.market_info = markets[k]
                    self.symbol = k
                    logger.info(f"Matched market symbol to {k}")
                    break
        if not self.market_info:
            logger.warning('Market info not found; minAmount/precision checks will be skipped')

    @retry_on_exception(retries=4, backoff=1.5)
    def update_balance(self):
        try:
            bal = self.client.fetch_balance()
            usdt = bal.get('USDT', {})
            btc = bal.get('BTC', {})
            # fallback to total/free fields
            self.balance = float(usdt.get('free') or usdt.get('total') or 0.0)
            self.btc_balance = float(btc.get('free') or btc.get('total') or 0.0)
            logger.info(f"Balance updated: USDT={self.balance:.2f}, BTC={self.btc_balance:.6f}")
        except Exception as e:
            logger.error(f"Failed to fetch balance: {e}")

    @retry_on_exception(retries=3, backoff=1.5)
    def get_historical_data(self, limit=None):
        limit = limit or self.limit
        try:
            ohlcv = self.client.fetch_ohlcv(self.symbol, timeframe=self.timeframe, limit=limit)
            df = pd.DataFrame(ohlcv, columns=['open_time', 'open', 'high', 'low', 'close', 'volume'])
            df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
            numeric_cols = ['open', 'high', 'low', 'close', 'volume']
            df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')
            df = df.sort_values('open_time').reset_index(drop=True)
            return df
        except Exception as e:
            logger.error(f"Error fetching OHLCV: {e}")
            return pd.DataFrame()

    def _round_qty(self, amount):
        # Round qty to market precision if available
        try:
            precision = self.market_info.get('precision', {}).get('amount')
            if precision is None:
                return amount
            return float(self.client.amount_to_precision(self.symbol, amount))
        except Exception:
            return amount

    @retry_on_exception(retries=3, backoff=1.5)
    def place_order(self, side, amount, order_type='market', params=None):
        params = params or {}
        try:
            qty = self._round_qty(amount)
            order = self.client.create_order(symbol=self.symbol, type=order_type, side=side.upper(), amount=qty, price=None, params=params)
            logger.info(f"Placed order {side} {qty} {self.symbol}, id={order.get('id')}")
            return order
        except Exception as e:
            logger.error(f"Failed to place order: {e}")
            return None

    @retry_on_exception(retries=4, backoff=1.5)
    def fetch_order(self, order_id):
        try:
            return self.client.fetch_order(order_id, symbol=self.symbol)
        except Exception as e:
            logger.error(f"fetch_order error: {e}")
            return None

    def wait_for_fill(self, order_id, timeout=30):
        start = time.time()
        while time.time() - start < timeout:
            order = self.fetch_order(order_id)
            if not order:
                time.sleep(1)
                continue
            status = (order.get('status') or '').lower()
            if status in ('closed', 'filled', 'done'):
                logger.info(f"Order {order_id} filled")
                return order
            if status in ('canceled', 'rejected'):
                logger.warning(f"Order {order_id} ended with status {status}")
                return order
            time.sleep(1)
        logger.warning(f"Timeout waiting for order {order_id} to fill")
        return None

    # ---------- Indicator calculations (patched) ----------
    def calculate_indicators(self, df):
        if df.empty or len(df) < 300:
            return df
        try:
            df = df.copy()
            df['ema_200'] = ta.EMA(df['close'], timeperiod=200)
            df['ema_50'] = ta.EMA(df['close'], timeperiod=50)
            df['ema_26'] = ta.EMA(df['close'], timeperiod=26)
            df['ema_12'] = ta.EMA(df['close'], timeperiod=12)
            df['ema_16'] = ta.EMA(df['close'], timeperiod=16)
            df['ema_5'] = ta.EMA(df['close'], timeperiod=5)
            df['ema_10'] = ta.EMA(df['close'], timeperiod=10)

            df['rsi'] = ta.RSI(df['close'], timeperiod=14)
            df['rsi_fast'] = ta.RSI(df['close'], timeperiod=4)
            df['rsi_slow'] = ta.RSI(df['close'], timeperiod=20)
            df['rsi_84'] = ta.RSI(df['close'], timeperiod=84)
            df['rsi_112'] = ta.RSI(df['close'], timeperiod=112)

            upper, middle, lower = ta.BBANDS(df['close'], timeperiod=20, nbdevup=2, nbdevdn=2)
            df['bb_upper'] = upper
            df['bb_middle'] = middle
            df['bb_lower'] = lower

            upper_40, middle_40, lower_40 = ta.BBANDS(df['close'], timeperiod=40, nbdevup=2, nbdevdn=2)
            df['bb_upper_40'] = upper_40
            df['bb_middle_40'] = middle_40
            df['bb_lower_40'] = lower_40

            df['ewo'] = self.calculate_ewo(df)

            # VWAP (typical price * volume rolling cumulative)
            tp = (df['high'] + df['low'] + df['close']) / 3
            df['vwap'] = (tp * df['volume']).cumsum() / df['volume'].cumsum()
            df['vwap_low'] = df['vwap'] - (df['vwap'].rolling(20).std() * 1)

            df['cti'] = pta.cti(df['close'], length=20)
            df['williams_r'] = self.williams_r(df)
            df['cmf'] = self.chaikin_money_flow(df)
            df['rmi'] = self.relative_momentum_index(df)

            # PMAX corrected initialization
            pm, pmx = self.pmax(df, period=9, multiplier=27, length=10, MAtype=1, src=3)
            df['pm'] = pm
            df['pmx'] = pmx

            ha = self.heikinashi(df)
            df['ha_open'] = ha['open']
            df['ha_close'] = ha['close']
            df['ha_high'] = ha['high']
            df['ha_low'] = ha['low']

            df['volume_mean_12'] = df['volume'].rolling(12).mean().shift(1)
            df['volume_mean_24'] = df['volume'].rolling(24).mean().shift(1)
            df['bb_delta'] = (df['bb_middle'] - df['bb_lower']).abs()
            df['closedelta'] = (df['close'] - df['close'].shift()).abs()
            df['tail'] = (df['ha_close'] - df['ha_low']).abs()
            df['bb_delta_cluc'] = (df['bb_middle_40'] - df['bb_lower_40']).abs()
            df['ha_closedelta'] = (df['ha_close'] - df['ha_close'].shift()).abs()

            # Derived features used in original signals
            df['sma_75'] = ta.SMA(df['close'], timeperiod=75)
            df['sup_level'] = df['low'].rolling(window=50, min_periods=1).min()  # naive support
            # rocr_1h: ratio of close to close n bars back (1 hour). Compute based on timeframe
            bars_per_hour = max(1, int(60 / int(self.timeframe.replace('m','')))) if 'm' in self.timeframe else 1
            df['rocr_1h'] = df['close'] / df['close'].shift(bars_per_hour) - 1

            # Percent changes used
            df['tpct_change_0'] = self.top_percent_change_dca(df, 0)
            df['tpct_change_1'] = self.top_percent_change_dca(df, 1)
            df['tcp_percent_4'] = self.top_percent_change_dca(df, 4)

            return df.dropna()
        except Exception as e:
            logger.error(f"Error calculating indicators: {e}")
            return df

    def calculate_ewo(self, df, sma1_length=5, sma2_length=35):
        sma1 = ta.EMA(df['close'], timeperiod=sma1_length)
        sma2 = ta.EMA(df['close'], timeperiod=sma2_length)
        return (sma1 - sma2) / df['close'] * 100

    def williams_r(self, dataframe, period=14):
        highest_high = dataframe['high'].rolling(window=period).max()
        lowest_low = dataframe['low'].rolling(window=period).min()
        return ((highest_high - dataframe['close']) / (highest_high - lowest_low)) * -100

    def chaikin_money_flow(self, dataframe, n=20):
        mfv = ((dataframe['close'] - dataframe['low']) - (dataframe['high'] - dataframe['close'])) / (dataframe['high'] - dataframe['low'])
        mfv = mfv.fillna(0.0)
        mfv *= dataframe['volume']
        cmf = (mfv.rolling(n, min_periods=0).sum() / dataframe['volume'].rolling(n, min_periods=0).sum())
        return cmf.replace([np.inf, -np.inf], np.nan).fillna(0)

    def relative_momentum_index(self, df, length=20, mom=5):
        delta = df['close'].diff(mom)
        up = delta.where(delta > 0, 0)
        down = -delta.where(delta < 0, 0)
        up_avg = up.ewm(alpha=1/length).mean()
        down_avg = down.ewm(alpha=1/length).mean()
        rmi = 100 * up_avg / (up_avg + down_avg)
        return rmi

    def heikinashi(self, df):
        ha_close = (df['open'] + df['high'] + df['low'] + df['close']) / 4
        ha_open = (df['open'].shift(1) + df['close'].shift(1)) / 2
        ha_open.iloc[0] = df['open'].iloc[0]
        ha_high = pd.concat([df['high'], ha_open, ha_close], axis=1).max(axis=1)
        ha_low = pd.concat([df['low'], ha_open, ha_close], axis=1).min(axis=1)
        return pd.DataFrame({'open': ha_open, 'close': ha_close, 'high': ha_high, 'low': ha_low})

    def top_percent_change_dca(self, dataframe, length):
        if length == 0:
            return (dataframe['open'] - dataframe['close']) / dataframe['close']
        else:
            return (dataframe['open'].rolling(length).max() - dataframe['close']) / dataframe['close']

    def pmax(self, df, period, multiplier, length, MAtype, src):
        # Use NaN initial values and robust loop
        if src == 1:
            masrc = df['close']
        elif src == 2:
            masrc = (df['high'] + df['low']) / 2
        else:
            masrc = (df['high'] + df['low'] + df['close'] + df['open']) / 4

        if MAtype == 1:
            mavalue = ta.EMA(masrc, timeperiod=length)
        elif MAtype == 4:
            mavalue = ta.SMA(masrc, timeperiod=length)
        else:
            mavalue = ta.EMA(masrc, timeperiod=length)

        atr = ta.ATR(df['high'], df['low'], df['close'], timeperiod=period)
        basic_ub = mavalue + (multiplier * atr)
        basic_lb = mavalue - (multiplier * atr)

        final_ub = np.full(len(df), np.nan)
        final_lb = np.full(len(df), np.nan)
        pm_arr = np.full(len(df), np.nan)

        for i in range(period, len(df)):
            if np.isnan(final_ub[i-1]):
                final_ub[i] = basic_ub.iloc[i]
            else:
                final_ub[i] = basic_ub.iloc[i] if (basic_ub.iloc[i] < final_ub[i-1] or mavalue.iloc[i-1] > final_ub[i-1]) else final_ub[i-1]

            if np.isnan(final_lb[i-1]):
                final_lb[i] = basic_lb.iloc[i]
            else:
                final_lb[i] = basic_lb.iloc[i] if (basic_lb.iloc[i] > final_lb[i-1] or mavalue.iloc[i-1] < final_lb[i-1]) else final_lb[i-1]

            if np.isnan(pm_arr[i-1]):
                pm_arr[i] = final_ub[i]  # seed value
            else:
                if pm_arr[i-1] == final_ub[i-1] and mavalue.iloc[i] <= final_ub[i]:
                    pm_arr[i] = final_ub[i]
                elif pm_arr[i-1] == final_ub[i-1] and mavalue.iloc[i] > final_ub[i]:
                    pm_arr[i] = final_lb[i]
                elif pm_arr[i-1] == final_lb[i-1] and mavalue.iloc[i] >= final_lb[i]:
                    pm_arr[i] = final_lb[i]
                elif pm_arr[i-1] == final_lb[i-1] and mavalue.iloc[i] < final_lb[i]:
                    pm_arr[i] = final_ub[i]
                else:
                    pm_arr[i] = pm_arr[i-1]

        pmx = np.where((~np.isnan(pm_arr)), np.where((mavalue < pm_arr), 'down', 'up'), np.nan)
        return pd.Series(pm_arr), pd.Series(pmx)

    # ---------- Signals (same logic, but ensure keys exist) ----------
    def dip_signal(self, row):
        return (
            row.get('rsi', 100) < 35 and
            row.get('close', 0) < row.get('bb_lower', np.inf) and
            row.get('ewo', 0) < -5.0 and
            row.get('volume', 0) > row.get('volume_mean_12', 0)
        )

    # DCA & sell logic
    def dca_strategy(self, row, current_profit):
        if not self.current_trade:
            return False
        if self.safety_order_count >= self.max_safety_orders:
            return False
        safety_order_step_scale = 1.2
        count_of_buys = self.safety_order_count
        safety_order_trigger = abs(self.initial_safety_order_trigger)
        if count_of_buys > 0 and safety_order_step_scale > 1:
            safety_order_trigger = abs(self.initial_safety_order_trigger) + (
                abs(self.initial_safety_order_trigger) * safety_order_step_scale * (
                    (math.pow(safety_order_step_scale, (count_of_buys - 1)) - 1) /
                    (safety_order_step_scale - 1)
                )
            )
        volume_condition = row.get('volume', 0) > row.get('volume_mean_12', 0)
        rsi_condition = row.get('rsi', 100) < 40
        bb_condition = row.get('close', 0) < row.get('bb_lower', np.inf)
        return (current_profit <= -safety_order_trigger and volume_condition and rsi_condition and bb_condition)

    def should_sell(self, row, buy_price):
        current_profit = (row['close'] - buy_price) / buy_price
        take_profit = current_profit > self.take_profit
        stop_loss = current_profit < self.stop_loss
        rsi_condition = row.get('rsi', 0) > 70
        bb_condition = row.get('close', 0) > row.get('bb_upper', np.inf)
        if self.current_trade and self.current_trade.get('max_profit') is not None:
            max_profit = self.current_trade['max_profit']
            if max_profit > self.trailing_stop_activation:
                trail_condition = (max_profit - current_profit) > self.trailing_stop_distance
                if trail_condition:
                    logger.info(f"Trailing stop triggered: Max profit {max_profit:.2%}, Current {current_profit:.2%}")
                    return True
        return (take_profit or stop_loss or rsi_condition or bb_condition)

    # ---------- Main loop ----------
    def run_bot(self):
        logger.info('Starting enhanced Bybit trading bot (ccxt)...')
        last_balance_log = time.time()
        while True:
            try:
                if time.time() - last_balance_log > 600:
                    self.update_balance()
                    last_balance_log = time.time()

                df = self.get_historical_data(limit=self.limit)
                if df.empty:
                    time.sleep(60)
                    continue

                df = self.calculate_indicators(df)
                if df.empty:
                    time.sleep(60)
                    continue

                current_row = df.iloc[-1]
                current_price = float(current_row['close'])

                # Update current trade profit tracking
                if self.btc_balance > 0 and self.current_trade:
                    buy_price = self.current_trade['buy_price']
                    current_profit = (current_price - buy_price) / buy_price
                    if 'max_profit' not in self.current_trade or current_profit > self.current_trade['max_profit']:
                        self.current_trade['max_profit'] = current_profit

                # BUY logic
                if self.balance > 10 and self.btc_balance < 0.0001:
                    buy_signal = (self.dip_signal(current_row))
                    if buy_signal:
                        buy_amount = self.balance * self.initial_investment_percent
                        btc_qty = buy_amount / current_price
                        order = self.place_order('buy', btc_qty)
                        if order:
                            filled = self.wait_for_fill(order.get('id'))
                            if filled and filled.get('status') in ('closed','filled'):
                                # update balances + state
                                self.update_balance()
                                bought_qty = float(filled.get('filled', btc_qty))
                                self.current_trade = {
                                    'buy_price': current_price,
                                    'buy_time': datetime.now(),
                                    'max_profit': 0.0,
                                    'safety_orders': 0
                                }
                                self.trade_history.append({'type': 'BUY', 'price': current_price, 'qty': bought_qty, 'amount': buy_amount, 'timestamp': datetime.now()})
                                logger.info(f"Initial BUY at {current_price:.2f}, Amount: {buy_amount:.2f} USDT")
                            else:
                                logger.warning('Order not filled immediately; check later')

                # SELL logic
                elif self.btc_balance > 0.0001 and self.current_trade:
                    buy_price = self.current_trade['buy_price']
                    if self.should_sell(current_row, buy_price):
                        order = self.place_order('sell', self.btc_balance)
                        if order:
                            filled = self.wait_for_fill(order.get('id'))
                            if filled and filled.get('status') in ('closed','filled'):
                                self.update_balance()
                                profit = (current_price - buy_price) * self.btc_balance
                                self.trade_history.append({'type': 'SELL', 'price': current_price, 'qty': self.btc_balance, 'amount': current_price * self.btc_balance, 'profit': profit, 'timestamp': datetime.now()})
                                logger.info(f"SELL at {current_price:.2f}, Profit: {profit:.2f} USDT")
                                self.current_trade = None
                                self.safety_order_count = 0

                # DCA logic
                elif self.btc_balance > 0.0001 and self.current_trade and self.balance > 10:
                    buy_price = self.current_trade['buy_price']
                    current_profit = (current_price - buy_price) / buy_price
                    if self.dca_strategy(current_row, current_profit):
                        dca_amount = self.balance * 0.20
                        btc_qty = dca_amount / current_price
                        order = self.place_order('buy', btc_qty)
                        if order:
                            filled = self.wait_for_fill(order.get('id'))
                            if filled and filled.get('status') in ('closed','filled'):
                                self.safety_order_count += 1
                                self.current_trade['safety_orders'] = self.safety_order_count
                                # recalc avg price using local state
                                total_invested = (buy_price * self.btc_balance) + (current_price * btc_qty)
                                new_btc_balance = self.btc_balance + btc_qty
                                new_avg_price = total_invested / new_btc_balance
                                self.current_trade['buy_price'] = new_avg_price
                                self.btc_balance = new_btc_balance
                                self.trade_history.append({'type': 'DCA', 'price': current_price, 'qty': btc_qty, 'amount': dca_amount, 'dca_count': self.safety_order_count, 'timestamp': datetime.now()})
                                logger.info(f"DCA #{self.safety_order_count} at {current_price:.2f}, New avg price: {new_avg_price:.2f}")

                # status log
                status = f"Price: {current_price:.2f} | Balance: {self.balance:.2f} USDT | BTC: {self.btc_balance:.6f}"
                if self.current_trade:
                    profit_pct = (current_price - self.current_trade['buy_price']) / self.current_trade['buy_price'] * 100
                    status += f" | Profit: {profit_pct:.2f}% | DCA: {self.safety_order_count}/{self.max_safety_orders}"
                logger.info(status)

                time.sleep(60)

            except Exception as e:
                logger.error(f"Critical error in main loop: {e}", exc_info=True)
                time.sleep(30)

    # Stats and persistence
    def show_stats(self):
        if not self.trade_history:
            logger.info('No trade history available')
            return
        total_profit = 0
        win_trades = 0
        lose_trades = 0
        dca_count = 0
        initial_balance = 1000
        print('\nEnhanced Trading Statistics:')
        print('='*80)
        for trade in self.trade_history:
            print(trade)
            if trade['type'] == 'SELL':
                profit_val = trade.get('profit', 0)
                total_profit += profit_val
                if profit_val >= 0:
                    win_trades += 1
                else:
                    lose_trades += 1
            elif trade['type'] == 'DCA':
                dca_count += 1
        win_rate = win_trades / (win_trades + lose_trades) * 100 if (win_trades+lose_trades)>0 else 0
        final_balance = initial_balance + total_profit
        print('='*80)
        print(f"Total Trades: {len(self.trade_history)}")
        print(f"Profitable Trades: {win_trades}, Losing Trades: {lose_trades}")
        print(f"Win Rate: {win_rate:.2f}%")
        print(f"DCA Operations: {dca_count}")
        print(f"Total Profit: {total_profit:+.2f} USDT")
        print(f"Initial Balance: {initial_balance:.2f} USDT")
        print(f"Final Balance: {final_balance:.2f} USDT")
        self.update_balance()
        print(f"\nCurrent Balance: {self.balance:.2f} USDT, BTC: {self.btc_balance:.6f}")

    def save_trade_history(self):
        if not self.trade_history:
            return
        filename = f"trade_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        try:
            serializable = []
            for t in self.trade_history:
                c = t.copy()
                c['timestamp'] = c['timestamp'].isoformat()
                serializable.append(c)
            with open(filename, 'w') as f:
                json.dump(serializable, f, indent=2)
            logger.info(f"Trade history saved to {filename}")
        except Exception as e:
            logger.error(f"Failed to save trade history: {e}")


if __name__ == '__main__':
    bot = EnhancedBybitTradingBot()
    try:
        bot.run_bot()
    except KeyboardInterrupt:
        print('\nBot stopped by user')
        bot.show_stats()
        bot.save_trade_history()
    except Exception as e:
        logger.critical(f"Fatal error: {e}", exc_info=True)
        bot.save_trade_history()
