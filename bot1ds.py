import os
import pandas as pd
import numpy as np
import talib as ta
import pandas_ta as pta
import requests
import hashlib
import hmac
import time
import json
import logging
import math
from datetime import datetime, timedelta
from scipy.signal import argrelextrema

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("trading_bot.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("BybitTradingBot")

class EnhancedBybitTradingBot:
    def __init__(self, simulate_mode=True):
        # Загрузка ключей из переменных окружения
        self.api_key = os.getenv("BYBIT_API_KEY", "")
        self.api_secret = os.getenv("BYBIT_API_SECRET", "")
        
        # Режимы работы
        self.simulate_mode = simulate_mode
        self.testing_phase = "BACKTEST" if simulate_mode else "LIVE"
        
        # Параметры аккаунта
        self.base_url = "https://api.bybit.com"
        self.symbol = "BTCUSDT"
        self.category = "spot"
        self.timeframe = "5"
        
        # Баланс
        self.balance = 100.0 if simulate_mode else 0.0
        self.btc_balance = 0.0
        self.initial_balance = self.balance
        self.total_fees = 0.0
        self.trade_history = []
        self.current_trade = None
        
        # Параметры риска
        self.min_order_size = 10  # Минимальный размер ордера в USDT
        self.max_position_percent = 0.5  # Макс. % баланса на одну позицию
        self.max_daily_loss = 0.05  # 5% от начального баланса
        self.max_daily_orders = 5
        self.daily_order_count = 0
        self.daily_start_balance = self.balance
        self.start_date = datetime.now().date()
        
        # Параметры стратегии
        self.initial_investment_percent = 0.3
        self.take_profit = 0.03
        self.stop_loss = -0.02
        self.trailing_stop_activation = 0.02
        self.trailing_stop_distance = 0.01
        self.safety_order_count = 0
        self.max_safety_orders = 3
        self.initial_safety_order_trigger = -0.018
        
        # Инициализация баланса в реальном режиме
        if not self.simulate_mode:
            self.update_balance()
            self.initial_balance = self.balance
            self.daily_start_balance = self.balance

    def generate_signature(self, params):
        """Генерация подписи для Bybit API"""
        param_str = ""
        if params:
            keys = sorted(params.keys())
            param_str = "&".join([f"{k}={params[k]}" for k in keys])
        
        timestamp = int(time.time() * 1000)
        sign_str = str(timestamp) + self.api_key + "5000" + param_str
        signature = hmac.new(
            bytes(self.api_secret, "latin-1"),
            bytes(sign_str, "latin-1"),
            digestmod=hashlib.sha256
        ).hexdigest()
        
        return signature, timestamp

    def send_request(self, method, endpoint, params=None, data=None):
        """Отправка запроса к Bybit API с повторными попытками"""
        if self.simulate_mode:
            return None
            
        max_retries = 3
        for attempt in range(max_retries):
            try:
                signature, timestamp = self.generate_signature(params)
                
                headers = {
                    "X-BAPI-API-KEY": self.api_key,
                    "X-BAPI-TIMESTAMP": str(timestamp),
                    "X-BAPI-SIGN": signature,
                    "X-BAPI-RECV-WINDOW": "5000"
                }
                
                url = f"{self.base_url}{endpoint}"
                
                if method == "GET":
                    response = self.session.get(url, params=params, headers=headers)
                elif method == "POST":
                    response = self.session.post(url, params=params, json=data, headers=headers)
                elif method == "DELETE":
                    response = self.session.delete(url, params=params, headers=headers)
                else:
                    raise ValueError("Unsupported HTTP method")
                
                response.raise_for_status()
                return response.json()
            except requests.exceptions.HTTPError as http_err:
                if response.status_code == 429:  # Rate limit
                    sleep_time = 2 ** attempt
                    logger.warning(f"Rate limit exceeded, retry in {sleep_time}s")
                    time.sleep(sleep_time)
                else:
                    logger.error(f"HTTP error: {http_err}")
                    return None
            except Exception as e:
                logger.error(f"Request error on attempt {attempt+1}: {e}")
                time.sleep(1)
                
        logger.error(f"Failed after {max_retries} attempts")
        return None

    def update_balance(self):
        """Обновление баланса счета"""
        if self.simulate_mode:
            return
            
        endpoint = "/v5/account/wallet-balance"
        params = {
            "accountType": "SPOT",
            "coin": "USDT"
        }
        
        response = self.send_request("GET", endpoint, params)
        if response and response.get("retCode") == 0:
            try:
                usdt_balance = next(
                    (item for item in response["result"]["list"][0]["coin"] if item["coin"] == "USDT"), 
                    None
                )
                if usdt_balance:
                    self.balance = float(usdt_balance["walletBalance"])
                
                btc_balance = next(
                    (item for item in response["result"]["list"][0]["coin"] if item["coin"] == "BTC"), 
                    None
                )
                if btc_balance:
                    self.btc_balance = float(btc_balance["walletBalance"])
                    
                # Отслеживание комиссий
                self.total_fees = sum(float(coin['totalFee']) for coin in response['result']['coin'])
                logger.info(f"Balance updated: USDT={self.balance:.2f}, BTC={self.btc_balance:.6f}, Fees: {self.total_fees:.4f} USDT")
            except (KeyError, IndexError, TypeError) as e:
                logger.error(f"Error parsing balance response: {e}")
        else:
            logger.error("Failed to get balance")

    def get_historical_data(self, limit=500):
        """Получение исторических данных с Bybit"""
        if self.simulate_mode:
            # Генерация тестовых данных
            dates = pd.date_range(end=datetime.now(), periods=limit, freq='5min')
            prices = np.cumsum(np.random.randn(limit)) + 50000
            df = pd.DataFrame({
                'open_time': dates,
                'open': prices,
                'high': prices + np.random.rand(limit) * 100,
                'low': prices - np.random.rand(limit) * 100,
                'close': prices,
                'volume': np.random.rand(limit) * 100
            })
            return df.sort_values('open_time', ascending=True).reset_index(drop=True)
        
        endpoint = "/v5/market/kline"
        params = {
            "category": self.category,
            "symbol": self.symbol,
            "interval": self.timeframe,
            "limit": str(limit)
        }
        
        response = self.send_request("GET", endpoint, params)
        if response and response.get("retCode") == 0:
            try:
                data = response["result"]["list"]
                df = pd.DataFrame(data, columns=[
                    'open_time', 'open', 'high', 'low', 'close', 'volume', 
                    'turnover'
                ])
                
                # Конвертация типов
                numeric_cols = ['open', 'high', 'low', 'close', 'volume']
                df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, axis=1)
                df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
                
                # Сортировка от старых к новым
                df = df.sort_values('open_time', ascending=True).reset_index(drop=True)
                return df
            except (KeyError, ValueError) as e:
                logger.error(f"Error parsing kline data: {e}")
        return pd.DataFrame()

    def calculate_indicators(self, df):
        """Расчет всех индикаторов"""
        if df.empty or len(df) < 100:
            return df
        
        try:
            # Основные индикаторы
            df['ema_200'] = ta.EMA(df['close'], timeperiod=200)
            df['ema_50'] = ta.EMA(df['close'], timeperiod=50)
            df['ema_26'] = ta.EMA(df['close'], timeperiod=26)
            df['ema_12'] = ta.EMA(df['close'], timeperiod=12)
            df['ema_16'] = ta.EMA(df['close'], timeperiod=16)
            df['ema_10'] = ta.EMA(df['close'], timeperiod=10)
            
            df['rsi'] = ta.RSI(df['close'], timeperiod=14)
            df['rsi_fast'] = ta.RSI(df['close'], timeperiod=4)
            df['rsi_slow'] = ta.RSI(df['close'], timeperiod=20)
            df['rsi_84'] = ta.RSI(df['close'], timeperiod=84)
            df['rsi_112'] = ta.RSI(df['close'], timeperiod=112)
            
            # Bollinger Bands
            upper, middle, lower = ta.BBANDS(df['close'], timeperiod=20, nbdevup=2, nbdevdn=2)
            df['bb_upper'] = upper
            df['bb_middle'] = middle
            df['bb_lower'] = lower
            
            upper_40, middle_40, lower_40 = ta.BBANDS(df['close'], timeperiod=40, nbdevup=2, nbdevdn=2)
            df['bb_upper_40'] = upper_40
            df['bb_middle_40'] = middle_40
            df['bb_lower_40'] = lower_40
            
            # EWO (Elliott Wave Oscillator)
            df['ewo'] = self.calculate_ewo(df)
            
            # VWAP
            df['vwap'] = (df['volume'] * (df['high'] + df['low'] + df['close']) / 3).cumsum() / df['volume'].cumsum()
            df['vwap_low'] = df['vwap'] - (df['vwap'].rolling(20).std() * 1)
            
            # CTI (Correlation Trend Indicator)
            df['cti'] = pta.cti(df["close"], length=20)
            
            # Williams %R
            df['williams_r'] = self.williams_r(df)
            
            # Chaikin Money Flow
            df['cmf'] = self.chaikin_money_flow(df)
            
            # RMI (Relative Momentum Index)
            df['rmi'] = self.relative_momentum_index(df)
            
            # PMAX
            df['pm'], df['pmx'] = self.pmax(df, period=9, multiplier=27, length=10, MAtype=1, src=3)
            
            # Heikin Ashi
            heikinashi = self.heikinashi(df)
            df['ha_open'] = heikinashi['open']
            df['ha_close'] = heikinashi['close']
            df['ha_high'] = heikinashi['high']
            df['ha_low'] = heikinashi['low']
            
            # Дополнительные индикаторы
            df['volume_mean_12'] = df['volume'].rolling(12).mean().shift(1)
            df['bb_delta'] = (df['bb_middle'] - df['bb_lower']).abs()
            df['closedelta'] = (df['close'] - df['close'].shift()).abs()
            df['tail'] = (df['ha_close'] - df['ha_low']).abs()
            df['bb_delta_cluc'] = (df['bb_middle_40'] - df['bb_lower_40']).abs()
            df['ha_closedelta'] = (df['ha_close'] - df['ha_close'].shift()).abs()
            
            # Процентные изменения
            df['tpct_change_0'] = self.top_percent_change_dca(df, 0)
            df['tpct_change_1'] = self.top_percent_change_dca(df, 1)
            df['tcp_percent_4'] = self.top_percent_change_dca(df, 4)
            
            # Добавлены недостающие индикаторы
            df['sma_75'] = ta.SMA(df['close'], timeperiod=75)
            df['sup_level'] = df['low'].rolling(window=50).min().shift(1)
            df['rocr_1h'] = ta.ROC(df['close'], timeperiod=12)
            
            return df.dropna()
        except Exception as e:
            logger.error(f"Error calculating indicators: {e}")
            return df

    # Реализация функций индикаторов
    def calculate_ewo(self, df, sma1_length=5, sma2_length=35):
        sma1 = ta.EMA(df['close'], timeperiod=sma1_length)
        sma2 = ta.EMA(df['close'], timeperiod=sma2_length)
        return (sma1 - sma2) / df['close'] * 100

    def williams_r(self, dataframe, period=14):
        highest_high = dataframe["high"].rolling(center=False, window=period).max()
        lowest_low = dataframe["low"].rolling(center=False, window=period).min()
        return ((highest_high - dataframe["close"]) / (highest_high - lowest_low)) * -100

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
        ha_high = df[['high', 'open', 'close']].max(axis=1)
        ha_low = df[['low', 'open', 'close']].min(axis=1)
        return pd.DataFrame({'open': ha_open, 'close': ha_close, 'high': ha_high, 'low': ha_low})

    def top_percent_change_dca(self, dataframe, length):
        if length == 0:
            return (dataframe['open'] - dataframe['close']) / dataframe['close']
        else:
            return (dataframe['open'].rolling(length).max() - dataframe['close']) / dataframe['close']

    def pmax(self, df, period, multiplier, length, MAtype, src):
        if src == 1:
            masrc = df["close"]
        elif src == 2:
            masrc = (df["high"] + df["low"]) / 2
        else:
            masrc = (df["high"] + df["low"] + df["close"] + df["open"]) / 4

        if MAtype == 1:
            mavalue = ta.EMA(masrc, timeperiod=length)
        elif MAtype == 4:
            mavalue = ta.SMA(masrc, timeperiod=length)
        else:
            mavalue = ta.EMA(masrc, timeperiod=length)

        atr = ta.ATR(df['high'], df['low'], df['close'], timeperiod=period)
        basic_ub = mavalue + (multiplier * atr)
        basic_lb = mavalue - (multiplier * atr)

        final_ub = np.zeros(len(df))
        final_lb = np.zeros(len(df))
        
        for i in range(period, len(df)):
            final_ub[i] = basic_ub[i] if (basic_ub[i] < final_ub[i-1] or mavalue[i-1] > final_ub[i-1]) else final_ub[i-1]
            final_lb[i] = basic_lb[i] if (basic_lb[i] > final_lb[i-1] or mavalue[i-1] < final_lb[i-1]) else final_lb[i-1]

        pm_arr = np.zeros(len(df))
        for i in range(period, len(df)):
            if pm_arr[i-1] == final_ub[i-1] and mavalue[i] <= final_ub[i]:
                pm_arr[i] = final_ub[i]
            elif pm_arr[i-1] == final_ub[i-1] and mavalue[i] > final_ub[i]:
                pm_arr[i] = final_lb[i]
            elif pm_arr[i-1] == final_lb[i-1] and mavalue[i] >= final_lb[i]:
                pm_arr[i] = final_lb[i]
            elif pm_arr[i-1] == final_lb[i-1] and mavalue[i] < final_lb[i]:
                pm_arr[i] = final_ub[i]
            else:
                pm_arr[i] = pm_arr[i-1]

        pmx = np.where((pm_arr > 0), np.where((mavalue < pm_arr), 'down', 'up'), np.nan)
        return pd.Series(pm_arr), pd.Series(pmx)

    # Сигналы покупки
    def nfinext44_signal(self, row):
        return (
            row['close'] < (row['ema_16'] * 0.982) and
            row['ewo'] < -10.0 and
            row['cti'] < -0.9 and
            row['close'] > (row['sup_level'] * 0.72)
        )

    def nfinext37_signal(self, row):
        return (
            row['close'] < (row['sma_75'] * 0.98) and
            row['ewo'] > 9.8 and
            row['rsi'] < 56.0 and
            row['cti'] < -0.7
        )

    def nfinext7_signal(self, row):
        return (
            (row['ema_26'] > row['ema_12']) and
            ((row['ema_26'] - row['ema_12']) > (row['open'] * 0.030)) and
            ((row['ema_26'].shift(1) - row['ema_12'].shift(1)) > (row['open'] / 100)) and
            row['cti'] < -0.89
        )

    def local_uptrend_signal(self, row):
        return (
            row['ema_26'] > row['ema_12'] and
            (row['ema_26'] - row['ema_12']) > (row['open'] * 0.025) and
            row['close'] < (row['bb_lower'] * 0.995) and
            row['closedelta'] > (row['close'] * 15.0 / 1000)
        )

    def vwap_signal(self, row):
        return (
            row['close'] < row['vwap_low'] and
            row['tcp_percent_4'] > 0.053 and
            row['cti'] < -0.8 and
            row['rsi'] < 35 and
            row['rsi_84'] < 60 and
            row['rsi_112'] < 60
        )

    def cluc_ha_signal(self, row):
        return (
            row['rocr_1h'] > 0.526 and
            row['bb_lower_40'].shift(1) > 0 and
            row['bb_delta_cluc'] > (row['ha_close'] * 0.049) and
            row['ha_closedelta'] > (row['ha_close'] * 0.017) and
            row['tail'] < (row['bb_delta_cluc'] * 1.146) and
            row['ha_close'] < row['bb_lower_40'].shift(1) and
            row['ha_close'] < row['ha_close'].shift(1)
        )

    def dip_signal(self, row):
        return (
            row['rsi'] < 35 and
            row['close'] < row['bb_lower'] and
            row['ewo'] < -5.0 and
            row['volume'] > row['volume_mean_12']
        )

    # DCA логика
    def dca_strategy(self, row, current_profit):
        if not self.current_trade:
            return False
            
        # Проверка условий для DCA
        if self.safety_order_count >= self.max_safety_orders:
            return False
            
        # Расчет триггера для следующего ордера
        safety_order_trigger = abs(self.initial_safety_order_trigger) * self.safety_order_count
        if safety_order_trigger == 0:
            safety_order_trigger = abs(self.initial_safety_order_trigger)
        
        # Дополнительные условия
        volume_condition = row['volume'] > row['volume_mean_12']
        rsi_condition = row['rsi'] < 40
        bb_condition = row['close'] < row['bb_lower']
        
        return (current_profit <= -safety_order_trigger and 
                volume_condition and rsi_condition and bb_condition)

    # Условия продажи
    def should_sell(self, row, buy_price):
        current_profit = (row['close'] - buy_price) / buy_price
        
        # Базовые условия
        take_profit = current_profit > self.take_profit
        stop_loss = current_profit < self.stop_loss
        
        # Условия по индикаторам
        rsi_condition = row['rsi'] > 70
        bb_condition = row['close'] > row['bb_upper']
        
        # Трейлинг-стоп
        if self.current_trade and self.current_trade.get('max_profit') is not None:
            max_profit = self.current_trade['max_profit']
            
            if max_profit > self.trailing_stop_activation:
                trail_condition = (max_profit - current_profit) > self.trailing_stop_distance
                if trail_condition:
                    logger.info(f"Trailing stop triggered: Max profit {max_profit:.2%}, Current {current_profit:.2%}")
                    return True
        
        return (take_profit or stop_loss or rsi_condition or bb_condition)

    # Расчет размера ордера
    def calculate_order_size(self, current_price, order_type="INITIAL"):
        """Расчет размера ордера с учетом рисков"""
        if order_type == "INITIAL":
            max_amount = self.balance * self.initial_investment_percent
        else:  # DCA order
            max_amount = self.balance * 0.15
            
        # Ограничение минимального размера
        if max_amount < self.min_order_size:
            return 0
            
        # Расчет количества BTC
        btc_qty = max_amount / current_price
        return min(btc_qty, self.balance / current_price)

    # Размещение ордера
    def place_order(self, side, qty, order_type="Market"):
        """Размещение ордера с симуляцией"""
        if self.simulate_mode:
            logger.info(f"SIMULATED {side} order: {qty:.6f} BTC")
            return f"simulated-order-{time.time()}"
        
        if qty <= 0:
            logger.warning("Invalid order quantity")
            return None
            
        endpoint = "/v5/order/create"
        data = {
            "category": self.category,
            "symbol": self.symbol,
            "side": side,
            "orderType": order_type,
            "qty": str(qty),
            "timeInForce": "GTC"
        }
        
        response = self.send_request("POST", endpoint, data=data)
        if response and response.get("retCode") == 0:
            order_id = response["result"].get("orderId")
            logger.info(f"Order placed: {side} {qty} {self.symbol}")
            return order_id
        else:
            logger.error(f"Failed to place order: {response}")
            return None

    # Основной цикл торговли
    def run_bot(self):
        logger.info(f"Starting trading bot in {self.testing_phase} mode...")
        last_balance_log = time.time()
        last_bar_time = None
        
        while True:
            try:
                # Проверка смены дня
                current_date = datetime.now().date()
                if current_date != self.start_date:
                    self.daily_order_count = 0
                    self.daily_start_balance = self.balance
                    self.start_date = current_date
                    logger.info("New trading day started")
                
                # Проверка дневных убытков
                if self.balance < self.daily_start_balance * (1 - self.max_daily_loss):
                    logger.critical(f"Max daily loss reached! Stopping bot.")
                    self.save_trade_history()
                    return
                
                # Обновление баланса
                if time.time() - last_balance_log > 600:
                    if not self.simulate_mode:
                        self.update_balance()
                    last_balance_log = time.time()
                
                # Получение данных
                df = self.get_historical_data(limit=500)
                if df.empty:
                    logger.warning("Empty data received, retrying in 60 seconds")
                    time.sleep(60)
                    continue
                    
                # Проверка нового бара
                current_bar_time = df.iloc[-1]['open_time']
                if last_bar_time and current_bar_time <= last_bar_time:
                    time.sleep(10)
                    continue
                last_bar_time = current_bar_time
                
                # Расчет индикаторов
                df = self.calculate_indicators(df)
                if df.empty:
                    logger.warning("No data after indicators calculation, retrying")
                    time.sleep(60)
                    continue
                    
                current_row = df.iloc[-1]
                current_price = current_row['close']
                
                # Обновление текущей сделки
                current_profit = 0
                if self.btc_balance > 0 and self.current_trade:
                    buy_price = self.current_trade['buy_price']
                    current_profit = (current_price - buy_price) / buy_price
                    
                    # Обновляем максимальную прибыль
                    if 'max_profit' not in self.current_trade or current_profit > self.current_trade['max_profit']:
                        self.current_trade['max_profit'] = current_profit
                
                # Логика покупки
                if (self.balance > self.min_order_size and 
                    self.btc_balance < 0.0001 and
                    self.daily_order_count < self.max_daily_orders):
                    
                    buy_signal = (
                        self.dip_signal(current_row) or 
                        self.cluc_ha_signal(current_row) or 
                        self.nfinext44_signal(current_row) or 
                        self.nfinext37_signal(current_row) or 
                        self.nfinext7_signal(current_row) or 
                        self.local_uptrend_signal(current_row) or 
                        self.vwap_signal(current_row)
                    )
                    
                    if buy_signal:
                        btc_qty = self.calculate_order_size(current_price)
                        if btc_qty > 0:
                            order_id = self.place_order("Buy", btc_qty)
                            if order_id:
                                # Обновление состояния
                                self.current_trade = {
                                    'buy_price': current_price,
                                    'buy_time': datetime.now(),
                                    'max_profit': 0.0,
                                    'safety_orders': 0
                                }
                                
                                if self.simulate_mode:
                                    self.balance -= btc_qty * current_price
                                    self.btc_balance += btc_qty
                                
                                # Запись в историю
                                self.trade_history.append({
                                    'type': 'BUY',
                                    'price': current_price,
                                    'qty': btc_qty,
                                    'amount': btc_qty * current_price,
                                    'timestamp': datetime.now(),
                                    'signal': 'Initial'
                                })
                                
                                self.daily_order_count += 1
                                logger.info(f"Initial BUY at {current_price:.2f}, Amount: {btc_qty * current_price:.2f} USDT")
                
                # Логика продажи
                elif self.btc_balance > 0.0001 and self.current_trade:
                    buy_price = self.current_trade['buy_price']
                    
                    if self.should_sell(current_row, buy_price):
                        # Размещение ордера на продажу
                        order_id = self.place_order("Sell", self.btc_balance)
                        if order_id:
                            # Расчет прибыли
                            profit = (current_price - buy_price) * self.btc_balance
                            
                            if self.simulate_mode:
                                self.balance += self.btc_balance * current_price
                                self.btc_balance = 0
                            
                            # Запись в историю
                            self.trade_history.append({
                                'type': 'SELL',
                                'price': current_price,
                                'qty': self.btc_balance,
                                'amount': current_price * self.btc_balance,
                                'profit': profit,
                                'timestamp': datetime.now()
                            })
                            
                            logger.info(f"SELL at {current_price:.2f}, Profit: {profit:.2f} USDT")
                            
                            # Сброс состояния
                            self.current_trade = None
                            self.safety_order_count = 0
                
                # Логика DCA
                elif (self.btc_balance > 0.0001 and 
                      self.current_trade and 
                      self.balance > self.min_order_size and
                      self.safety_order_count < self.max_safety_orders and
                      self.daily_order_count < self.max_daily_orders):
                    
                    buy_price = self.current_trade['buy_price']
                    current_profit = (current_price - buy_price) / buy_price
                    
                    if self.dca_strategy(current_row, current_profit):
                        btc_qty = self.calculate_order_size(current_price, "DCA")
                        if btc_qty > 0:
                            order_id = self.place_order("Buy", btc_qty)
                            if order_id:
                                # Обновление состояния
                                self.safety_order_count += 1
                                self.current_trade['safety_orders'] = self.safety_order_count
                                
                                if self.simulate_mode:
                                    self.balance -= btc_qty * current_price
                                    self.btc_balance += btc_qty
                                
                                # Пересчет средней цены
                                total_invested = (buy_price * self.btc_balance) + (current_price * btc_qty)
                                new_btc_balance = self.btc_balance + btc_qty
                                new_avg_price = total_invested / new_btc_balance
                                self.current_trade['buy_price'] = new_avg_price
                                self.btc_balance = new_btc_balance
                                
                                # Запись в историю
                                self.trade_history.append({
                                    'type': 'DCA',
                                    'price': current_price,
                                    'qty': btc_qty,
                                    'amount': btc_qty * current_price,
                                    'dca_count': self.safety_order_count,
                                    'timestamp': datetime.now()
                                })
                                
                                self.daily_order_count += 1
                                logger.info(f"DCA #{self.safety_order_count} at {current_price:.2f}, New avg price: {new_avg_price:.2f}")
                
                # Статус
                status = f"Price: {current_price:.2f} | Balance: {self.balance:.2f} USDT | BTC: {self.btc_balance:.6f}"
                if self.current_trade:
                    profit_pct = (current_price - self.current_trade['buy_price']) / self.current_trade['buy_price'] * 100
                    status += f" | Profit: {profit_pct:.2f}% | DCA: {self.safety_order_count}/{self.max_safety_orders}"
                
                logger.info(status)
                
                # Пауза перед следующей итерацией
                time.sleep(30)
                
            except Exception as e:
                logger.error(f"Critical error in main loop: {e}", exc_info=True)
                time.sleep(300)

    # Показать статистику
    def show_stats(self):
        if not self.trade_history:
            logger.info("No trade history available")
            return
        
        total_profit = 0
        win_trades = 0
        lose_trades = 0
        dca_count = 0
        
        print("\nEnhanced Trading Statistics:")
        print("=" * 80)
        print(f"{'Time':<25} | {'Type':<6} | {'Price':<10} | {'Amount BTC':<12} | {'Amount USDT':<12} | {'Profit':<10}")
        print("-" * 80)
        
        for trade in self.trade_history:
            trade_type = trade['type']
            timestamp = trade['timestamp'].strftime('%Y-%m-%d %H:%M:%S')
            price = f"{trade['price']:.2f}"
            btc_qty = f"{trade['qty']:.6f}" if 'qty' in trade else ""
            amount = f"{trade.get('amount', ''):.2f}"
            profit = ""
            
            if trade_type == 'SELL':
                profit_val = trade.get('profit', 0)
                profit = f"{profit_val:+.2f}"
                total_profit += profit_val
                
                if profit_val >= 0:
                    win_trades += 1
                    profit = f"\033[92m{profit}\033[0m"  # Зеленый
                else:
                    lose_trades += 1
                    profit = f"\033[91m{profit}\033[0m"  # Красный
            elif trade_type == 'DCA':
                dca_count += 1
                profit = f"DCA #{trade['dca_count']}"
            
            print(f"{timestamp:<25} | {trade_type:<6} | {price:<10} | {btc_qty:<12} | {amount:<12} | {profit:<10}")
        
        # Статистика
        win_rate = win_trades / (win_trades + lose_trades) * 100 if win_trades + lose_trades > 0 else 0
        roi = (total_profit / self.initial_balance) * 100
        
        print("=" * 80)
        print(f"Total Trades: {len(self.trade_history)}")
        print(f"Profitable Trades: {win_trades}, Losing Trades: {lose_trades}")
        print(f"Win Rate: {win_rate:.2f}%")
        print(f"DCA Operations: {dca_count}")
        print(f"Total Profit: {total_profit:+.2f} USDT")
        print(f"Initial Balance: {self.initial_balance:.2f} USDT")
        print(f"Final Balance: {self.balance:.2f} USDT")
        print(f"ROI: {roi:.2f}%")
        print(f"Total Fees: {self.total_fees:.4f} USDT")

    # Сохранение истории
    def save_trade_history(self):
        if not self.trade_history:
            return
            
        filename = f"trade_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        try:
            with open(filename, 'w') as f:
                serializable_history = []
                for trade in self.trade_history:
                    trade_copy = trade.copy()
                    trade_copy['timestamp'] = trade_copy['timestamp'].isoformat()
                    serializable_history.append(trade_copy)
                    
                json.dump(serializable_history, f, indent=2)
            logger.info(f"Trade history saved to {filename}")
            return True
        except Exception as e:
            logger.error(f"Failed to save trade history: {e}")
            return False

    # Бэктест
    def historical_backtest(self, days=7):
        logger.info(f"Starting {days}-day backtest...")
        self.simulate_mode = True
        self.testing_phase = "BACKTEST"
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        # Генерация исторических данных
        logger.info("Generating historical data...")
        df = self.get_historical_data(limit=days*288)  # 288 = 5мин * 24ч
        
        # Последовательная обработка
        logger.info("Running backtest...")
        for i in range(len(df)):
            if i < 300:  # Пропускаем начальные бары для расчета индикаторов
                continue
                
            current_row = df.iloc[i]
            self.process_bar(current_row)
        
        logger.info("Backtest completed")
        self.show_stats()
        self.save_trade_history()


if __name__ == "__main__":
    # Этап 1: Тестирование на истории
    bot = EnhancedBybitTradingBot(simulate_mode=True)
    bot.historical_backtest(days=7)
    
    # Этап 2: Симуляция в реальном времени
    if input("Run real-time simulation? (y/n): ").lower() == "y":
        bot = EnhancedBybitTradingBot(simulate_mode=True)
        bot.testing_phase = "SIMULATION"
        
        try:
            logger.info("Starting real-time simulation for 24 hours...")
            bot.run_bot()
        except KeyboardInterrupt:
            logger.info("Simulation stopped by user")
        finally:
            bot.show_stats()
            bot.save_trade_history()
    
    # Этап 3: Реальная торговля
    if input("Start LIVE trading? (y/n): ").lower() == "y":
        bot = EnhancedBybitTradingBot(simulate_mode=False)
        
        # Проверка API ключей
        if not bot.api_key or not bot.api_secret:
            logger.critical("API keys not found! Set BYBIT_API_KEY and BYBIT_API_SECRET environment variables.")
            exit(1)
        
        # Проверка баланса
        bot.update_balance()
        if bot.balance < 20:
            logger.critical("Insufficient balance! Minimum $20 required.")
            exit(1)
            
        logger.info(f"Starting LIVE trading with balance: {bot.balance:.2f} USDT")
        
        try:
            bot.run_bot()
        except KeyboardInterrupt:
            logger.info("Trading stopped by user")
        except Exception as e:
            logger.critical(f"Fatal error: {e}")
        finally:
            bot.show_stats()
            bot.save_trade_history()