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
from dataclasses import dataclass
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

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

@dataclass
class TradingConfig:
    # Параметры стратегии
    take_profit: float = 0.03
    stop_loss: float = -0.02
    trailing_stop_activation: float = 0.02
    trailing_stop_distance: float = 0.01
    initial_investment_percent: float = 0.3
    max_position_percent: float = 0.5
    min_order_size: float = 10.0
    max_daily_loss: float = 0.05
    max_daily_orders: int = 5
    safety_order_count: int = 0
    max_safety_orders: int = 3
    initial_safety_order_trigger: float = -0.018
    commission: float = 0.00075  # Комиссия Bybit
    slippage_pct: float = 0.0005  # Проскальзывание
    
    # Параметры торговли
    symbol: str = "BTCUSDT"
    category: str = "spot"
    timeframe: str = "5"
    
    # Параметры индикаторов
    ema_periods: list = (200, 50, 26, 12, 16, 10)
    rsi_periods: list = (14, 4, 20, 84, 112)

class EnhancedBybitTradingBot:
    def __init__(self, config=None, simulate_mode=True):
        # Загрузка конфигурации
        self.config = config or TradingConfig()
        
        # Загрузка ключей из переменных окружения
        self.api_key = os.getenv("BYBIT_API_KEY", "")
        self.api_secret = os.getenv("BYBIT_API_SECRET", "")
        
        # Инициализация HTTP-сессии
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "TradingBot/1.0"})
        
        # Настройка повторных попыток
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "POST"]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("https://", adapter)
        
        # Режимы работы
        self.simulate_mode = simulate_mode
        self.testing_phase = "BACKTEST" if simulate_mode else "LIVE"
        
        # Параметры аккаунта
        self.base_url = "https://api.bybit.com"
        
        # Баланс
        self.balance = 100.0 if simulate_mode else 0.0
        self.btc_balance = 0.0
        self.initial_balance = self.balance
        self.total_fees = 0.0
        self.trade_history = []
        self.current_trade = None
        
        # Дневные лимиты
        self.daily_order_count = 0
        self.daily_start_balance = self.balance
        self.start_date = datetime.now().date()
        
        # Текущая цена
        self.current_price = 0.0

        # Инициализация баланса в реальном режиме
        if not self.simulate_mode:
            self.update_balance()
            self.initial_balance = self.balance
            self.daily_start_balance = self.balance

    def generate_signature(self, method, params=None, data=None):
        """Генерация подписи для Bybit API V5"""
        timestamp = int(time.time() * 1000)
        recv_window = "5000"
        sign_str = f"{timestamp}{self.api_key}{recv_window}"
        
        # Для GET/DELETE: параметры запроса
        if method in ["GET", "DELETE"] and params:
            sign_str += "&".join([f"{k}={v}" for k, v in sorted(params.items())])
        
        # Для POST: JSON-тело
        elif method == "POST" and data:
            sign_str += json.dumps(data, separators=(',', ':'))
        
        signature = hmac.new(
            bytes(self.api_secret, "utf-8"),
            sign_str.encode("utf-8"),
            digestmod=hashlib.sha256
        ).hexdigest()
        
        return signature, timestamp

    def send_request(self, method, endpoint, params=None, data=None):
        """Отправка запроса к Bybit API с повторными попытками"""
        if self.simulate_mode:
            return None
            
        try:
            signature, timestamp = self.generate_signature(method, params, data)
            
            headers = {
                "X-BAPI-API-KEY": self.api_key,
                "X-BAPI-TIMESTAMP": str(timestamp),
                "X-BAPI-SIGN": signature,
                "X-BAPI-RECV-WINDOW": "5000",
                "Content-Type": "application/json"
            }
            
            url = f"{self.base_url}{endpoint}"
            
            response = self.session.request(
                method,
                url,
                params=params,
                json=data,
                headers=headers,
                timeout=(3.05, 10)  # Connect, Read
            )
            
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as http_err:
            status_code = http_err.response.status_code
            if status_code == 429:  # Rate limit
                logger.warning(f"Rate limit exceeded: {http_err}")
                # Используем заголовки для определения времени ожидания
                retry_after = http_err.response.headers.get('Retry-After', 5)
                time.sleep(int(retry_after))
            else:
                logger.error(f"HTTP error {status_code}: {http_err}")
            return None
        except requests.exceptions.RequestException as e:
            logger.error(f"Request error: {e}")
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
            # Генерация тестовых данных на основе реальной волатильности
            np.random.seed(42)
            base_price = 50000
            volatility = 0.02
            
            dates = pd.date_range(end=datetime.now(), periods=limit, freq='5min')
            returns = np.random.normal(0, volatility/np.sqrt(288), limit)  # 288 баров в день
            prices = base_price * np.exp(np.cumsum(returns))
            
            df = pd.DataFrame({
                'open_time': dates,
                'open': prices,
                'high': prices * (1 + np.abs(np.random.rand(limit)) * 0.01),
                'low': prices * (1 - np.abs(np.random.rand(limit)) * 0.01),
                'close': prices,
                'volume': np.random.rand(limit) * 100
            })
            return df.sort_values('open_time', ascending=True).reset_index(drop=True)
        
        endpoint = "/v5/market/kline"
        params = {
            "category": self.config.category,
            "symbol": self.config.symbol,
            "interval": self.config.timeframe,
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
            for period in self.config.ema_periods:
                df[f'ema_{period}'] = ta.EMA(df['close'], timeperiod=period)
            
            for period in self.config.rsi_periods:
                df[f'rsi_{period}'] = ta.RSI(df['close'], timeperiod=period)
            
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
            
            # Заполнение NaN вместо удаления
            return df.fillna(method='bfill')
        except Exception as e:
            logger.error(f"Error calculating indicators: {e}")
            return df

    # Реализация функций индикаторов (остаются без изменений, кроме PMAX)
    def pmax(self, df, period, multiplier, length, MAtype, src):
        # ... (предыдущая реализация)
        
        # Инициализация первых значений
        final_ub = np.zeros(len(df))
        final_lb = np.zeros(len(df))
        pm_arr = np.zeros(len(df))
        
        # Заполнение начальных значений
        final_ub[:period] = basic_ub[:period]
        final_lb[:period] = basic_lb[:period]
        
        for i in range(period, len(df)):
            # Первый элемент после периода
            if i == period:
                if mavalue[i] <= basic_ub[i]:
                    pm_arr[i] = basic_ub[i]
                else:
                    pm_arr[i] = basic_lb[i]
                continue
            
            # Остальная логика...
            # ...

    def process_bar(self, row):
        """Обработка одного торгового бара"""
        self.current_price = row['close']
        
        # Проверка смены дня
        current_date = datetime.now().date()
        if current_date != self.start_date:
            self.daily_order_count = 0
            self.daily_start_balance = self.balance
            self.start_date = current_date
            logger.info("New trading day started")
        
        # Проверка дневных убытков
        if self.balance < self.daily_start_balance * (1 - self.config.max_daily_loss):
            logger.critical(f"Max daily loss reached! Stopping bot.")
            self.save_trade_history()
            return False
        
        # Валидация состояния
        if not self.validate_state():
            logger.critical("Invalid state detected! Stopping bot.")
            return False
        
        # Проверка рисков
        if not self.check_risk_limits():
            logger.warning("Risk limits exceeded, skipping trade")
            return True
        
        # Обновление текущей сделки
        current_profit = 0
        if self.btc_balance > 0 and self.current_trade:
            buy_price = self.current_trade['buy_price']
            current_profit = (self.current_price - buy_price) / buy_price
            
            # Обновляем максимальную прибыль
            if 'max_profit' not in self.current_trade or current_profit > self.current_trade['max_profit']:
                self.current_trade['max_profit'] = current_profit
        
        # Логика покупки
        if (self.balance > self.config.min_order_size and 
            self.btc_balance < 0.0001 and
            self.daily_order_count < self.config.max_daily_orders):
            
            buy_signal = (
                self.dip_signal(row) or 
                self.cluc_ha_signal(row) or 
                self.nfinext44_signal(row) or 
                self.nfinext37_signal(row) or 
                self.nfinext7_signal(row) or 
                self.local_uptrend_signal(row) or 
                self.vwap_signal(row)
            )
            
            if buy_signal:
                btc_qty = self.calculate_order_size(self.current_price)
                if btc_qty > 0:
                    order_id = self.place_order("Buy", btc_qty)
                    if order_id:
                        # Обновление состояния
                        self.current_trade = {
                            'buy_price': self.current_price,
                            'buy_time': datetime.now(),
                            'max_profit': 0.0,
                            'safety_orders': 0
                        }
                        
                        # Запись в историю
                        self.trade_history.append({
                            'type': 'BUY',
                            'price': self.current_price,
                            'qty': btc_qty,
                            'amount': btc_qty * self.current_price,
                            'timestamp': datetime.now(),
                            'signal': 'Initial'
                        })
                        
                        self.daily_order_count += 1
                        logger.info(f"Initial BUY at {self.current_price:.2f}, Amount: {btc_qty * self.current_price:.2f} USDT")
                        return True
        
        # Логика продажи
        elif self.btc_balance > 0.0001 and self.current_trade:
            buy_price = self.current_trade['buy_price']
            
            if self.should_sell(row, buy_price):
                # Сохраняем количество перед обнулением
                sell_qty = self.btc_balance
                
                # Размещение ордера на продажу
                order_id = self.place_order("Sell", sell_qty)
                if order_id:
                    # Расчет прибыли
                    profit = (self.current_price - buy_price) * sell_qty
                    
                    # Запись в историю
                    self.trade_history.append({
                        'type': 'SELL',
                        'price': self.current_price,
                        'qty': sell_qty,
                        'amount': self.current_price * sell_qty,
                        'profit': profit,
                        'timestamp': datetime.now()
                    })
                    
                    logger.info(f"SELL at {self.current_price:.2f}, Profit: {profit:.2f} USDT")
                    
                    # Сброс состояния
                    self.current_trade = None
                    self.safety_order_count = 0
                    return True
        
        # Логика DCA
        elif (self.btc_balance > 0.0001 and 
              self.current_trade and 
              self.balance > self.config.min_order_size and
              self.safety_order_count < self.config.max_safety_orders and
              self.daily_order_count < self.config.max_daily_orders):
            
            buy_price = self.current_trade['buy_price']
            current_profit = (self.current_price - buy_price) / buy_price
            
            if self.dca_strategy(row, current_profit):
                btc_qty = self.calculate_order_size(self.current_price, "DCA")
                if btc_qty > 0:
                    order_id = self.place_order("Buy", btc_qty)
                    if order_id:
                        # Сохраняем текущее состояние перед изменением
                        old_btc_balance = self.btc_balance
                        old_buy_price = self.current_trade['buy_price']
                        
                        # Обновление состояния
                        self.safety_order_count += 1
                        self.current_trade['safety_orders'] = self.safety_order_count
                        
                        # Пересчет средней цены
                        total_invested = (old_buy_price * old_btc_balance) + (self.current_price * btc_qty)
                        new_btc_balance = old_btc_balance + btc_qty
                        new_avg_price = total_invested / new_btc_balance
                        self.current_trade['buy_price'] = new_avg_price
                        self.btc_balance = new_btc_balance
                        
                        # Запись в историю
                        self.trade_history.append({
                            'type': 'DCA',
                            'price': self.current_price,
                            'qty': btc_qty,
                            'amount': btc_qty * self.current_price,
                            'dca_count': self.safety_order_count,
                            'timestamp': datetime.now()
                        })
                        
                        self.daily_order_count += 1
                        logger.info(f"DCA #{self.safety_order_count} at {self.current_price:.2f}, New avg price: {new_avg_price:.2f}")
                        return True
        return False

    def calculate_order_size(self, current_price, order_type="INITIAL"):
        """Расчет размера ордера с учетом рисков"""
        # Максимальная сумма для позиции
        max_usd = self.balance * self.config.max_position_percent
        
        if order_type == "DCA":
            max_usd = min(max_usd, self.balance * 0.15)
        
        # Учитываем текущую позицию
        current_position_value = self.btc_balance * current_price
        available_usd = max(0, max_usd - current_position_value)
        
        # Ограничение минимального размера
        if available_usd < self.config.min_order_size:
            return 0.0
        
        # Расчет количества BTC
        btc_qty = available_usd / current_price
        return btc_qty

    def place_order(self, side, qty, order_type="Market"):
        """Размещение ордера с симуляцией"""
        if qty <= 0:
            logger.warning("Invalid order quantity")
            return None
            
        if self.simulate_mode:
            # Расчет проскальзывания и комиссии
            slippage = self.current_price * self.config.slippage_pct
            exec_price = self.current_price + (slippage if side == "Buy" else -slippage)
            
            # Расчет комиссии
            trade_value = qty * exec_price
            commission = trade_value * self.config.commission
            
            # Обновление баланса с учетом комиссии
            if side == "Buy":
                self.balance -= trade_value + commission
                self.btc_balance += qty
            else:
                self.balance += trade_value - commission
                self.btc_balance -= qty
            
            self.total_fees += commission
            logger.info(f"SIMULATED {side} order: {qty:.6f} BTC @ {exec_price:.2f}, Fee: {commission:.4f} USDT")
            return f"simulated-order-{time.time()}"
        
        endpoint = "/v5/order/create"
        data = {
            "category": self.config.category,
            "symbol": self.config.symbol,
            "side": side,
            "orderType": order_type,
            "qty": str(qty),
            "timeInForce": "GTC"
        }
        
        response = self.send_request("POST", endpoint, data=data)
        if response and response.get("retCode") == 0:
            order_id = response["result"].get("orderId")
            logger.info(f"Order {order_id}: {side} {qty} {self.config.symbol} at ~{self.current_price:.2f}")
            return order_id
        else:
            logger.error(f"Failed to place order: {response}")
            return None

    def validate_state(self):
        """Проверка целостности состояния"""
        # Проверка отрицательного баланса
        if self.balance < 0:
            logger.critical(f"Negative balance detected: {self.balance:.2f} USDT")
            return False
        
        # Проверка позиции без активной сделки
        if self.btc_balance > 0.0001 and not self.current_trade:
            logger.error("BTC balance exists without active trade!")
            return False
            
        # Проверка активной сделки без позиции
        if self.current_trade and self.btc_balance < 0.0001:
            logger.error("Active trade exists without BTC balance!")
            self.current_trade = None
            return True
            
        # Проверка дневных ордеров
        if self.daily_order_count > self.config.max_daily_orders:
            logger.warning(f"Daily order count exceeded: {self.daily_order_count}/{self.config.max_daily_orders}")
            return False
            
        return True

    def check_risk_limits(self):
        """Проверка лимитов риска"""
        # Ежедневный лимит убытков
        daily_pnl = (self.balance - self.daily_start_balance) / self.daily_start_balance
        if daily_pnl < -self.config.max_daily_loss:
            logger.critical(f"Daily loss limit reached: {daily_pnl:.2%}")
            return False
        
        # Лимит позиции
        position_value = self.btc_balance * self.current_price
        max_position = self.balance * self.config.max_position_percent
        
        if position_value > max_position:
            logger.warning(f"Position size exceeds limit: {position_value:.2f} > {max_position:.2f} USDT")
            return False
            
        return True

    def run_bot(self):
        logger.info(f"Starting trading bot in {self.testing_phase} mode...")
        last_balance_log = time.time()
        last_bar_time = None
        
        while True:
            try:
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
                    
                # Обработка текущего бара
                self.process_bar(df.iloc[-1])
                
                # Обновление баланса
                if time.time() - last_balance_log > 600:
                    if not self.simulate_mode:
                        self.update_balance()
                    last_balance_log = time.time()
                
                # Статус
                status = f"Price: {self.current_price:.2f} | Balance: {self.balance:.2f} USDT | BTC: {self.btc_balance:.6f}"
                if self.current_trade:
                    profit_pct = (self.current_price - self.current_trade['buy_price']) / self.current_trade['buy_price'] * 100
                    status += f" | Profit: {profit_pct:.2f}% | DCA: {self.safety_order_count}/{self.config.max_safety_orders}"
                
                logger.info(status)
                
                # Пауза перед следующей итерацией
                time.sleep(30)
                
            except KeyboardInterrupt:
                logger.info("Bot stopped by user")
                self.save_trade_history()
                break
            except Exception as e:
                logger.error(f"Critical error in main loop: {e}", exc_info=True)
                time.sleep(300)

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

    # Остальные методы (show_stats, save_trade_history, индикаторы) остаются аналогичными
    # с учетом использования self.config вместо отдельных переменных

if __name__ == "__main__":
    # Конфигурация по умолчанию с возможностью переопределения
    config = TradingConfig(
        take_profit=0.035,
        stop_loss=-0.015,
        max_position_percent=0.4
    )
    
    # Этап 1: Тестирование на истории
    bot = EnhancedBybitTradingBot(config=config, simulate_mode=True)
    bot.historical_backtest(days=7)
    
    # Этап 2: Симуляция в реальном времени
    if input("Run real-time simulation? (y/n): ").lower() == "y":
        bot = EnhancedBybitTradingBot(config=config, simulate_mode=True)
        bot.testing_phase = "SIMULATION"
        
        try:
            logger.info("Starting real-time simulation...")
            bot.run_bot()
        except KeyboardInterrupt:
            logger.info("Simulation stopped by user")
        finally:
            bot.show_stats()
            bot.save_trade_history()
    
    # Этап 3: Реальная торговля
    if input("Start LIVE trading? (y/n): ").lower() == "y":
        bot = EnhancedBybitTradingBot(config=config, simulate_mode=False)
        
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