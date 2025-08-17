import pandas as pd
import numpy as np
import talib as ta
import pandas_ta as pta
import requests
import hashlib
import hmac
import time
import json
from datetime import datetime, timedelta

class BybitTradingBot:
    def __init__(self, api_key, api_secret):
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = "https://api.bybit.com"
        self.symbol = "BTCUSDT"
        self.category = "spot"  # spot, linear, inverse
        self.timeframe = "5"
        self.balance = None
        self.btc_balance = None
        self.trade_history = []
        self.current_trade = None
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})
        
        # Параметры стратегии
        self.initial_investment_percent = 0.95
        self.take_profit = 0.03  # 3%
        self.stop_loss = -0.02   # -2%
        self.max_safety_orders = 8
        self.initial_safety_order_trigger = -0.018
        
        # Инициализация баланса
        self.update_balance()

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
        """Отправка запроса к Bybit API"""
        signature, timestamp = self.generate_signature(params)
        
        headers = {
            "X-BAPI-API-KEY": self.api_key,
            "X-BAPI-TIMESTAMP": str(timestamp),
            "X-BAPI-SIGN": signature,
            "X-BAPI-RECV-WINDOW": "5000"
        }
        
        url = f"{self.base_url}{endpoint}"
        
        try:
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
        except Exception as e:
            print(f"API error: {e}")
            return None

    def update_balance(self):
        """Обновление баланса счета"""
        endpoint = "/v5/account/wallet-balance"
        params = {
            "accountType": "SPOT",
            "coin": "USDT"
        }
        
        response = self.send_request("GET", endpoint, params)
        if response and response["retCode"] == 0:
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
                
            print(f"Баланс обновлен: USDT={self.balance:.2f}, BTC={self.btc_balance:.6f}")
        else:
            print("Ошибка получения баланса")

    def get_historical_data(self, limit=500):
        """Получение исторических данных с Bybit"""
        endpoint = "/v5/market/kline"
        params = {
            "category": self.category,
            "symbol": self.symbol,
            "interval": self.timeframe,
            "limit": str(limit)
        }
        
        response = self.send_request("GET", endpoint, params)
        if response and response["retCode"] == 0:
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
            df = df.sort_values('open_time').reset_index(drop=True)
            return df
        return pd.DataFrame()

    def place_order(self, side, qty, order_type="Market"):
        """Размещение ордера на Bybit"""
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
        if response and response["retCode"] == 0:
            order_id = response["result"]["orderId"]
            print(f"Ордер размещен: {side} {qty} {self.symbol}")
            return order_id
        else:
            print(f"Ошибка размещения ордера: {response}")
            return None

    def calculate_indicators(self, df):
        """Расчет технических индикаторов"""
        if df.empty:
            return df
        
        # Основные индикаторы
        df['ema_200'] = ta.EMA(df['close'], timeperiod=200)
        df['ema_50'] = ta.EMA(df['close'], timeperiod=50)
        df['ema_26'] = ta.EMA(df['close'], timeperiod=26)
        df['ema_12'] = ta.EMA(df['close'], timeperiod=12)
        df['ema_16'] = ta.EMA(df['close'], timeperiod=16)
        
        df['rsi'] = ta.RSI(df['close'], timeperiod=14)
        df['rsi_fast'] = ta.RSI(df['close'], timeperiod=4)
        df['rsi_slow'] = ta.RSI(df['close'], timeperiod=20)
        
        # Bollinger Bands
        upper, middle, lower = ta.BBANDS(df['close'], timeperiod=20, nbdevup=2, nbdevdn=2)
        df['bb_upper'] = upper
        df['bb_middle'] = middle
        df['bb_lower'] = lower
        
        # EWO (Elliott Wave Oscillator)
        ema_fast = ta.EMA(df['close'], timeperiod=50)
        ema_slow = ta.EMA(df['close'], timeperiod=200)
        df['ewo'] = (ema_fast - ema_slow) / df['close'] * 100
        
        # Дополнительные индикаторы
        df['volume_mean_12'] = df['volume'].rolling(12).mean().shift(1)
        df['volume_mean_24'] = df['volume'].rolling(24).mean().shift(1)
        
        return df.dropna()

    def dip_signal(self, row):
        """Сигнал для покупки DIP"""
        return (
            row['rsi'] < 35 and
            row['close'] < row['bb_lower'] and
            row['ewo'] < -5.0 and
            row['volume'] > row['volume_mean_12']
        )

    def should_sell(self, buy_price, current_price):
        """Определение условий для продажи"""
        current_profit = (current_price - buy_price) / buy_price
        return current_profit >= self.take_profit or current_profit <= self.stop_loss

    def dca_strategy(self, buy_price, current_price, safety_order_count):
        """Стратегия усреднения (DCA)"""
        if safety_order_count >= self.max_safety_orders:
            return False
            
        current_profit = (current_price - buy_price) / buy_price
        return current_profit <= self.initial_safety_order_trigger * (safety_order_count + 1)

    def run_bot(self):
        """Основной цикл работы бота"""
        print("Запуск торгового бота для Bybit...")
        
        while True:
            try:
                # Обновляем баланс
                self.update_balance()
                
                # Получаем и обрабатываем данные
                df = self.get_historical_data(limit=500)
                if df.empty:
                    print("Ошибка получения данных. Повторная попытка через 1 минуту.")
                    time.sleep(60)
                    continue
                
                df = self.calculate_indicators(df)
                current_row = df.iloc[-1]
                current_price = current_row['close']
                
                # Логика для покупки
                if self.balance > 10 and self.btc_balance < 0.0001:
                    if self.dip_signal(current_row):
                        # Рассчитываем сумму для покупки
                        buy_amount = self.balance * self.initial_investment_percent
                        btc_qty = buy_amount / current_price
                        
                        # Размещаем ордер
                        order_id = self.place_order("Buy", btc_qty)
                        if order_id:
                            # Обновляем состояние
                            self.current_trade = {
                                'buy_price': current_price,
                                'buy_time': datetime.now(),
                                'safety_orders': 0,
                                'total_btc': btc_qty,
                                'total_cost': buy_amount
                            }
                            
                            # Записываем в историю
                            self.trade_history.append({
                                'type': 'BUY',
                                'price': current_price,
                                'qty': btc_qty,
                                'amount': buy_amount,
                                'timestamp': datetime.now()
                            })
                
                # Логика для продажи
                elif self.btc_balance > 0.0001 and self.current_trade:
                    buy_price = self.current_trade['buy_price']
                    
                    if self.should_sell(buy_price, current_price):
                        # Размещаем ордер на продажу
                        order_id = self.place_order("Sell", self.btc_balance)
                        if order_id:
                            # Рассчитываем прибыль
                            profit = (current_price - buy_price) * self.btc_balance
                            
                            # Записываем в историю
                            self.trade_history.append({
                                'type': 'SELL',
                                'price': current_price,
                                'qty': self.btc_balance,
                                'amount': current_price * self.btc_balance,
                                'profit': profit,
                                'timestamp': datetime.now()
                            })
                            
                            print(f"Продажа по {current_price:.2f}, Прибыль: {profit:.2f} USDT")
                            
                            # Сбрасываем состояние
                            self.current_trade = None
                
                # Логика для DCA (усреднения)
                elif self.btc_balance > 0.0001 and self.current_trade and self.balance > 10:
                    buy_price = self.current_trade['buy_price']
                    safety_count = self.current_trade['safety_orders']
                    
                    if self.dca_strategy(buy_price, current_price, safety_count):
                        # Рассчитываем сумму для докупки (20% от баланса)
                        dca_amount = self.balance * 0.20
                        btc_qty = dca_amount / current_price
                        
                        # Размещаем ордер
                        order_id = self.place_order("Buy", btc_qty)
                        if order_id:
                            # Обновляем состояние
                            self.current_trade['safety_orders'] += 1
                            self.current_trade['total_btc'] += btc_qty
                            self.current_trade['total_cost'] += dca_amount
                            
                            # Пересчитываем среднюю цену
                            new_avg_price = self.current_trade['total_cost'] / self.current_trade['total_btc']
                            self.current_trade['buy_price'] = new_avg_price
                            
                            # Записываем в историю
                            self.trade_history.append({
                                'type': 'DCA',
                                'price': current_price,
                                'qty': btc_qty,
                                'amount': dca_amount,
                                'dca_count': self.current_trade['safety_orders'],
                                'timestamp': datetime.now()
                            })
                            
                            print(f"DCA #{self.current_trade['safety_orders']} по {current_price:.2f}")
                
                # Статус
                status = f"Цена: {current_price:.2f} | Баланс: {self.balance:.2f} USDT | BTC: {self.btc_balance:.6f}"
                if self.current_trade:
                    profit_pct = (current_price - self.current_trade['buy_price']) / self.current_trade['buy_price'] * 100
                    status += f" | Прибыль: {profit_pct:.2f}% | DCA: {self.current_trade['safety_orders']}/{self.max_safety_orders}"
                
                print(f"\r{status}", end="")
                
                # Пауза перед следующей итерацией
                time.sleep(60)
                
            except Exception as e:
                print(f"\nОшибка: {e}")
                time.sleep(60)

    def show_stats(self):
        """Показать статистику торговли"""
        if not self.trade_history:
            print("Торговые операции отсутствуют")
            return
        
        total_profit = 0
        win_trades = 0
        lose_trades = 0
        dca_count = 0
        
        print("\nИстория сделок:")
        print("=" * 70)
        print(f"{'Время':<20} | {'Тип':<6} | {'Цена':<10} | {'Кол-во BTC':<12} | {'Сумма USDT':<12} | {'Прибыль':<10}")
        print("-" * 70)
        
        for trade in self.trade_history:
            trade_type = trade['type']
            timestamp = trade['timestamp'].strftime('%Y-%m-%d %H:%M')
            price = f"{trade['price']:.2f}"
            qty = f"{trade['qty']:.6f}"
            amount = f"{trade['amount']:.2f}"
            profit = ""
            
            if trade_type == 'SELL':
                profit_val = trade.get('profit', 0)
                profit = f"{profit_val:.2f}"
                total_profit += profit_val
                
                if profit_val >= 0:
                    win_trades += 1
                    profit = f"\033[92m+{profit_val:.2f}\033[0m"  # Зеленый цвет
                else:
                    lose_trades += 1
                    profit = f"\033[91m{profit_val:.2f}\033[0m"  # Красный цвет
            elif trade_type == 'DCA':
                dca_count += 1
                amount = f"{trade['amount']:.2f}"
                profit = f"DCA #{trade['dca_count']}"
            
            print(f"{timestamp:<20} | {trade_type:<6} | {price:<10} | {qty:<12} | {amount:<12} | {profit:<10}")
        
        # Статистика
        win_rate = win_trades / (win_trades + lose_trades) * 100 if win_trades + lose_trades > 0 else 0
        
        print("=" * 70)
        print(f"Всего сделок: {len(self.trade_history)}")
        print(f"Прибыльных: {win_trades}, Убыточных: {lose_trades}")
        print(f"Процент успешных сделок: {win_rate:.2f}%")
        print(f"Операций DCA: {dca_count}")
        print(f"Общая прибыль: {total_profit:.2f} USDT")
        
        # Текущий баланс
        self.update_balance()
        print(f"\nТекущий баланс: {self.balance:.2f} USDT, BTC: {self.btc_balance:.6f}")


if __name__ == "__main__":
    # Вставьте свои API-ключи от Bybit
    API_KEY = "ВАШ_API_KEY"
    API_SECRET = "ВАШ_API_SECRET"
    
    bot = BybitTradingBot(api_key=API_KEY, api_secret=API_SECRET)
    
    try:
        bot.run_bot()
    except KeyboardInterrupt:
        print("\nРабота бота остановлена пользователем")
        bot.show_stats()