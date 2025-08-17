
import pandas as pd
import numpy as np
import talib as ta
import pandas_ta as pta
from scipy.signal import argrelextrema
import requests
from datetime import datetime, timedelta
import time
import math

class EnhancedTradingBot:
    def __init__(self, api_key, api_secret):
        self.api_key = api_key
        self.api_secret = api_secret
        self.symbol = "BTCUSDT"
        self.timeframe = "5m"
        self.balance = 1000.0
        self.btc_balance = 0.0
        self.trade_history = []
        self.current_trade = None
        self.safety_order_count = 0
        self.max_safety_orders = 8
        self.initial_safety_order_trigger = -0.018
        
    def get_historical_data(self, limit=1000):
        """Получение исторических данных с Binance"""
        url = "https://api.binance.com/api/v3/klines"
        params = {
            'symbol': self.symbol,
            'interval': self.timeframe,
            'limit': limit
        }
        response = requests.get(url, params=params)
        data = response.json()
        
        df = pd.DataFrame(data, columns=[
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_asset_volume', 'trades',
            'taker_buy_base', 'taker_buy_quote', 'ignore'
        ])
        
        numeric_cols = ['open', 'high', 'low', 'close', 'volume']
        df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, axis=1)
        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
        
        return df

    def calculate_indicators(self, df):
        """Расчет всех индикаторов из исходного кода"""
        # Основные индикаторы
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
        df['volume_mean_24'] = df['volume'].rolling(24).mean().shift(1)
        df['bb_delta'] = (df['bb_middle'] - df['bb_lower']).abs()
        df['closedelta'] = (df['close'] - df['close'].shift()).abs()
        df['tail'] = (df['ha_close'] - df['ha_low']).abs()
        df['bb_delta_cluc'] = (df['bb_middle_40'] - df['bb_lower_40']).abs()
        df['ha_closedelta'] = (df['ha_close'] - df['ha_close'].shift()).abs()
        
        # Процентные изменения
        df['tpct_change_0'] = self.top_percent_change_dca(df, 0)
        df['tpct_change_1'] = self.top_percent_change_dca(df, 1)
        df['tcp_percent_4'] = self.top_percent_change_dca(df, 4)
        
        return df.dropna()

    # Реализация функций индикаторов из исходного кода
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

    # ДОПОЛНЕННЫЕ СТРАТЕГИИ ПОКУПКИ
    def nfinext44_signal(self, row):
        """Стратегия NFINext44"""
        return (
            row['close'] < (row['ema_16'] * 0.982) and
            row['ewo'] < -10.0 and
            row['cti'] < -0.9 and
            row['close'] > (row['sup_level'] * 0.72)
        )

    def nfinext37_signal(self, row):
        """Стратегия NFINext37"""
        return (
            row['close'] < (row['sma_75'] * 0.98) and
            row['ewo'] > 9.8 and
            row['rsi'] < 56.0 and
            row['cti'] < -0.7
        )

    def nfinext7_signal(self, row):
        """Стратегия NFINext7"""
        return (
            (row['ema_26'] > row['ema_12']) and
            ((row['ema_26'] - row['ema_12']) > (row['open'] * 0.030)) and
            ((row['ema_26'].shift(1) - row['ema_12'].shift(1)) > (row['open'] / 100)) and
            row['cti'] < -0.89
        )

    def local_uptrend_signal(self, row):
        """Локальный восходящий тренд"""
        return (
            row['ema_26'] > row['ema_12'] and
            (row['ema_26'] - row['ema_12']) > (row['open'] * 0.025) and
            row['close'] < (row['bb_lower'] * 0.995) and
            row['closedelta'] > (row['close'] * 15.0 / 1000)
        )

    def vwap_signal(self, row):
        """Сигнал VWAP"""
        return (
            row['close'] < row['vwap_low'] and
            row['tcp_percent_4'] > 0.053 and
            row['cti'] < -0.8 and
            row['rsi'] < 35 and
            row['rsi_84'] < 60 and
            row['rsi_112'] < 60
        )

    def cluc_ha_signal(self, row):
        """Сигнал ClucHA"""
        return (
            row['rocr_1h'] > 0.526 and
            row['bb_lower_40'].shift(1) > 0 and
            row['bb_delta_cluc'] > (row['ha_close'] * 0.049) and
            row['ha_closedelta'] > (row['ha_close'] * 0.017) and
            row['tail'] < (row['bb_delta_cluc'] * 1.146) and
            row['ha_close'] < row['bb_lower_40'].shift(1) and
            row['ha_close'] < row['ha_close'].shift(1)
        )

    # ДОПОЛНЕННЫЕ СТРАТЕГИИ ПРОДАЖИ
    def should_sell(self, row, buy_price):
        """Улучшенные условия для продажи"""
        current_profit = (row['close'] - buy_price) / buy_price
        
        # Базовые условия
        take_profit = current_profit > 0.03  # 3%
        stop_loss = current_profit < -0.02   # -2%
        
        # Условия по индикаторам
        rsi_condition = row['rsi'] > 70
        fisher_condition = row['fisher'] > 0.46
        bb_condition = row['close'] > row['bb_upper']
        deadfish_condition = self.deadfish_signal(row, current_profit)
        
        # Условия для трейлинг-стопа
        if self.current_trade and self.current_trade['max_profit'] is not None:
            trail_condition_1 = (current_profit > 0.02) and (current_profit < 0.04) and \
                               (self.current_trade['max_profit'] - current_profit > 0.03)
            trail_condition_2 = (current_profit > 0.04) and (current_profit < 0.25) and \
                               (self.current_trade['max_profit'] - current_profit > 0.015)
        else:
            trail_condition_1 = trail_condition_2 = False
        
        return (take_profit or stop_loss or rsi_condition or fisher_condition or 
                bb_condition or deadfish_condition or trail_condition_1 or trail_condition_2)

    def deadfish_signal(self, row, current_profit):
        """Сигнал Deadfish (затухание тренда)"""
        return (
            current_profit < -0.063 and
            row['close'] < row['ema_200'] and
            row['bb_width'] < 0.043 and
            row['close'] > (row['bb_middle'] * 0.954) and
            row['volume_mean_12'] < (row['volume_mean_24'] * 2.37) and
            row['cmf'] < 0.0
        )

    # DCA СТРАТЕГИЯ
    def dca_strategy(self, row, current_profit):
        """Стратегия усреднения (Dollar-Cost Averaging)"""
        if not self.current_trade:
            return False
            
        # Параметры DCA
        safety_order_step_scale = 1.2
        safety_order_volume_scale = 1.4
        count_of_buys = self.safety_order_count
        
        # Проверка условий для DCA
        if count_of_buys >= self.max_safety_orders:
            return False
            
        # Расчет триггера для следующего ордера
        safety_order_trigger = abs(self.initial_safety_order_trigger) * count_of_buys
        if safety_order_step_scale > 1:
            safety_order_trigger = abs(self.initial_safety_order_trigger) + \
                (abs(self.initial_safety_order_trigger) * safety_order_step_scale * 
                (math.pow(safety_order_step_scale, (count_of_buys - 1)) - 1) / 
                (safety_order_step_scale - 1))
        
        # Дополнительные условия
        volume_condition = row['volume'] > row['volume_mean_12']
        rsi_condition = row['rsi'] < 40
        bb_condition = row['close'] < row['bb_lower']
        
        return (current_profit <= -safety_order_trigger and 
                volume_condition and rsi_condition and bb_condition)

    # ОСНОВНАЯ ЛОГИКА ТОРГОВЛИ
    def run_bot(self):
        print("Запуск улучшенного торгового бота...")
        print(f"Начальный баланс: {self.balance:.2f} USDT")
        
        while True:
            try:
                df = self.get_historical_data(limit=500)
                df = self.calculate_indicators(df)
                current_row = df.iloc[-1]
                
                # Обновляем информацию о текущей сделке
                if self.btc_balance > 0 and self.current_trade:
                    current_price = current_row['close']
                    current_profit = (current_price - self.current_trade['buy_price']) / self.current_trade['buy_price']
                    
                    # Обновляем максимальную прибыль
                    if current_profit > self.current_trade['max_profit']:
                        self.current_trade['max_profit'] = current_profit
                
                # ПОКУПКА
                if self.btc_balance == 0:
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
                        buy_amount = self.balance * 0.95
                        buy_price = current_row['close']
                        self.btc_balance = buy_amount / buy_price
                        self.balance -= buy_amount
                        
                        self.current_trade = {
                            'buy_price': buy_price,
                            'buy_time': datetime.now(),
                            'max_profit': 0.0,
                            'safety_orders': 0
                        }
                        
                        trade = {
                            'type': 'BUY',
                            'price': buy_price,
                            'amount': self.btc_balance,
                            'timestamp': datetime.now(),
                            'balance': self.balance
                        }
                        self.trade_history.append(trade)
                        
                        print(f"\nПОКУПКА по {buy_price:.2f}")
                        print(f"Купили: {self.btc_balance:.6f} BTC")
                        print(f"Баланс: {self.balance:.2f} USDT")
                
                # ПРОДАЖА
                elif self.btc_balance > 0 and self.current_trade:
                    buy_price = self.current_trade['buy_price']
                    
                    if self.should_sell(current_row, buy_price):
                        sell_price = current_row['close']
                        sell_amount = self.btc_balance * sell_price
                        self.balance += sell_amount
                        
                        profit = (sell_price - buy_price) / buy_price * 100
                        trade = {
                            'type': 'SELL',
                            'price': sell_price,
                            'amount': sell_amount,
                            'profit': profit,
                            'timestamp': datetime.now(),
                            'balance': self.balance
                        }
                        self.trade_history.append(trade)
                        
                        print(f"\nПРОДАЖА по {sell_price:.2f}")
                        print(f"Прибыль: {profit:.2f}%")
                        print(f"Баланс: {self.balance:.2f} USDT")
                        
                        self.btc_balance = 0.0
                        self.current_trade = None
                        self.safety_order_count = 0
                
                # DCA - ДОКУПКА ПРИ ПАДЕНИИ
                elif self.btc_balance > 0 and self.current_trade:
                    current_profit = (current_row['close'] - self.current_trade['buy_price']) / self.current_trade['buy_price']
                    
                    if self.dca_strategy(current_row, current_profit):
                        dca_amount = self.balance * 0.20  # 20% оставшегося баланса
                        dca_price = current_row['close']
                        dca_btc = dca_amount / dca_price
                        
                        self.btc_balance += dca_btc
                        self.balance -= dca_amount
                        self.safety_order_count += 1
                        
                        # Пересчитываем среднюю цену покупки
                        total_invested = (self.current_trade['buy_price'] * (self.btc_balance - dca_btc)) + dca_price * dca_btc
                        self.current_trade['buy_price'] = total_invested / self.btc_balance
                        
                        trade = {
                            'type': 'DCA',
                            'price': dca_price,
                            'amount': dca_btc,
                            'dca_count': self.safety_order_count,
                            'timestamp': datetime.now(),
                            'balance': self.balance
                        }
                        self.trade_history.append(trade)
                        
                        print(f"\nДОКУПКА #{self.safety_order_count} по {dca_price:.2f}")
                        print(f"Докупили: {dca_btc:.6f} BTC")
                        print(f"Средняя цена: {self.current_trade['buy_price']:.2f}")
                        print(f"Баланс: {self.balance:.2f} USDT")
                
                # Статус
                status_msg = f"Цена: {current_row['close']:.2f} | Баланс: {self.balance:.2f} USDT | BTC: {self.btc_balance:.6f}"
                if self.current_trade:
                    current_profit = ((current_row['close'] - self.current_trade['buy_price']) / 
                                     self.current_trade['buy_price'] * 100)
                    status_msg += f" | Прибыль: {current_profit:.2f}% | DCA: {self.safety_order_count}/{self.max_safety_orders}"
                
                print(f"\r{status_msg}", end="")
                
                time.sleep(300)  # Пауза 5 минут
                
            except Exception as e:
                print(f"\nОшибка: {e}")
                time.sleep(60)

    # Вспомогательные функции
    def dip_signal(self, row):
        return (
            row['rsi'] < 35 and
            row['close'] < row['bb_lower'] and
            row['ewo'] < -5.0 and
            row['volume'] > row['volume_mean_12']
        )

    def show_stats(self):
        if not self.trade_history:
            print("Торговые операции отсутствуют")
            return
        
        print("\n\nРасширенная статистика торговли:")
        print("=" * 60)
        
        total_profit = self.balance - 1000
        win_trades = 0
        lose_trades = 0
        dca_count = 0
        
        for i, trade in enumerate(self.trade_history, 1):
            trade_type = trade['type']
            color = "\033[92m" if trade_type == 'BUY' else "\033[91m" if trade_type == 'SELL' else "\033[93m"
            reset = "\033[0m"
            
            if trade_type == 'DCA':
                dca_count += 1
                print(f"{i}. {color}DCA #{trade['dca_count']}{reset} по {trade['price']:.2f} | "
                      f"Сумма: {trade['amount']:.6f} BTC | "
                      f"Время: {trade['timestamp'].strftime('%m-%d %H:%M')}")
            else:
                profit_str = f" | Прибыль: {trade.get('profit', 0):.2f}%" if trade_type == 'SELL' else ""
                print(f"{i}. {color}{trade_type}{reset} по {trade['price']:.2f} | "
                      f"Сумма: {trade['amount']:.6f if trade_type == 'BUY' else trade['amount']:.2f} | "
                      f"Время: {trade['timestamp'].strftime('%m-%d %H:%M')}{profit_str}")
                
                if trade_type == 'SELL':
                    if trade.get('profit', 0) > 0:
                        win_trades += 1
                    else:
                        lose_trades += 1
        
        win_rate = win_trades / (win_trades + lose_trades) * 100 if (win_trades + lose_trades) > 0 else 0
        
        print("\nИтоги:")
        print(f"Начальный баланс: 1000.00 USDT")
        print(f"Конечный баланс: {self.balance:.2f} USDT")
        print(f"Общая прибыль: {total_profit:.2f} USDT ({total_profit/10:.2f}%)")
        print(f"Количество сделок: {len(self.trade_history)} ({win_trades} прибыльных, {lose_trades} убыточных)")
        print(f"Процент успешных сделок: {win_rate:.2f}%")
        print(f"Операций DCA: {dca_count}")


if __name__ == "__main__":
    bot = EnhancedTradingBot(api_key="YOUR_API_KEY", api_secret="YOUR_API_SECRET")
    
    try:
        bot.run_bot()
    except KeyboardInterrupt:
        print("\n\nРабота бота остановлена пользователем")
        bot.show_stats()