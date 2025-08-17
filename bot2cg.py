from __future__ import annotations
import argparse
from dataclasses import dataclass, field
from decimal import Decimal, getcontext, ROUND_HALF_UP
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np
import talib as ta
import pandas_ta as pta
import math
import json
import logging
from datetime import datetime, timedelta

# Установим точность Decimal
getcontext().prec = 18
getcontext().rounding = ROUND_HALF_UP

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
logger = logging.getLogger("EnhancedBacktester")


@dataclass
class Config:
    symbol: str = "BTC/USDT"
    timeframe_minutes: int = 5
    initial_balance_usdt: Decimal = Decimal('1000')
    min_order_size_usdt: Decimal = Decimal('10')
    max_position_percent: Decimal = Decimal('0.5')  # max % of balance allowed for position

    # Fees & slippage
    taker_fee: Decimal = Decimal('0.001')  # 0.1%
    maker_fee: Decimal = Decimal('0.0008')
    slippage: Decimal = Decimal('0.001')  # 0.1% slippage on market fills

    # Strategy params
    initial_investment_pct: Decimal = Decimal('0.30')
    dca_investment_pct: Decimal = Decimal('0.15')
    take_profit: Decimal = Decimal('0.03')
    stop_loss: Decimal = Decimal('-0.02')
    trailing_stop_activation: Decimal = Decimal('0.02')
    trailing_stop_distance: Decimal = Decimal('0.01')
    max_safety_orders: int = 3
    initial_safety_order_trigger: Decimal = Decimal('-0.018')

    # Backtest / simulator options
    commission_from: str = 'taker'  # 'taker' or 'maker'
    verbose: bool = False


class Position:
    def __init__(self, entry_price: Decimal, qty: Decimal, timestamp: datetime):
        self.entry_price = entry_price  # средняя цена входа
        self.qty = qty  # количество BTC
        self.open_timestamp = timestamp
        self.max_unrealized_profit = Decimal('0')
        self.safety_orders = 0

    def unrealized_pnl(self, price: Decimal) -> Decimal:
        return (price - self.entry_price) * self.qty

    def unrealized_pnl_pct(self, price: Decimal) -> Decimal:
        if self.entry_price == 0:
            return Decimal('0')
        return (price - self.entry_price) / self.entry_price


class ExchangeSimulator:
    """Симулятор исполнения ордеров. Все ордера исполняются как marketпо цене close с учётом проскальзывания и комиссии."""
    def __init__(self, config: Config):
        self.config = config

    def execute_market_buy(self, price: Decimal, usdt_amount: Decimal) -> Dict[str, Any]:
        """Покупаем BTC на usdt_amount (USDT -> BTC)"""
        if usdt_amount <= 0:
            return {'success': False, 'error': 'amount <= 0'}

        # применяем проскальзывание: цена увеличивается
        slippage_price = price * (Decimal('1') + self.config.slippage)
        btc_qty = (usdt_amount / slippage_price).quantize(Decimal('0.00000001'))

        # комиссия в USDT
        fee_rate = getattr(self.config, f"{self.config.commission_from}_fee")
        fee_usdt = (usdt_amount * fee_rate).quantize(Decimal('0.00000001'))

        return {
            'success': True,
            'price': slippage_price,
            'qty': btc_qty,
            'fee_usdt': fee_usdt,
            'amount_usdt': usdt_amount
        }

    def execute_market_sell(self, price: Decimal, btc_qty: Decimal) -> Dict[str, Any]:
        """Продаём BTC -> получаем USDT"""
        if btc_qty <= 0:
            return {'success': False, 'error': 'qty <= 0'}

        slippage_price = price * (Decimal('1') - self.config.slippage)
        usdt_amount = (btc_qty * slippage_price).quantize(Decimal('0.00000001'))

        fee_rate = getattr(self.config, f"{self.config.commission_from}_fee")
        fee_usdt = (usdt_amount * fee_rate).quantize(Decimal('0.00000001'))

        return {
            'success': True,
            'price': slippage_price,
            'qty': btc_qty,
            'fee_usdt': fee_usdt,
            'amount_usdt': usdt_amount
        }


class Strategy:
    """Вынесенная логика сигналов. Пусть это будет портированная логика из вашего кода,
    но реализована аккуратно и на уровне одного бара (row)."""
    def __init__(self, config: Config):
        self.config = config

    @staticmethod
    def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Обязательные преобразования
        df['close'] = pd.to_numeric(df['close'])
        df['high'] = pd.to_numeric(df['high'])
        df['low'] = pd.to_numeric(df['low'])
        df['open'] = pd.to_numeric(df['open'])
        df['volume'] = pd.to_numeric(df['volume'])

        # EMA, RSI, BBANDS, EWO
        df['ema_200'] = ta.EMA(df['close'], timeperiod=200)
        df['ema_50'] = ta.EMA(df['close'], timeperiod=50)
        df['ema_26'] = ta.EMA(df['close'], timeperiod=26)
        df['ema_12'] = ta.EMA(df['close'], timeperiod=12)
        df['ema_16'] = ta.EMA(df['close'], timeperiod=16)
        df['ema_10'] = ta.EMA(df['close'], timeperiod=10)
        df['rsi'] = ta.RSI(df['close'], timeperiod=14)

        upper, mid, lower = ta.BBANDS(df['close'], timeperiod=20, nbdevup=2, nbdevdn=2)
        df['bb_upper'] = upper
        df['bb_middle'] = mid
        df['bb_lower'] = lower

        # simple ewo
        sma1 = ta.EMA(df['close'], timeperiod=5)
        sma2 = ta.EMA(df['close'], timeperiod=35)
        df['ewo'] = (sma1 - sma2) / df['close'] * 100

        # VWAP approximation
        df['vwap'] = (df['volume'] * (df['high'] + df['low'] + df['close']) / 3).cumsum() / df['volume'].cumsum()
        df['vwap_low'] = df['vwap'] - df['vwap'].rolling(20).std()

        df = df.fillna(method='bfill').fillna(method='ffill')
        return df

    def buy_signals(self, row: pd.Series) -> bool:
        # Простая стратегия для примера: комбинируем dip + vwap
        dip = (row['rsi'] < 35) and (row['close'] < row['bb_lower']) and (row['ewo'] < -5)
        vwap = (row['close'] < row['vwap_low']) and (row['rsi'] < 42)
        return dip or vwap

    def sell_signals(self, row: pd.Series, position: Position) -> bool:
        if position is None:
            return False
        current_profit = position.unrealized_pnl_pct(Decimal(str(row['close'])))
        # take profit / stop loss
        if current_profit >= self.config.take_profit:
            return True
        if current_profit <= self.config.stop_loss:
            return True
        # RSI or BB condition
        if row['rsi'] > 70 or row['close'] > row['bb_upper']:
            return True
        # trailing stop
        if position.max_unrealized_profit > self.config.trailing_stop_activation:
            # если снижение от max больше trailing_stop_distance
            cur = Decimal(str(position.unrealized_pnl_pct(Decimal(str(row['close'])))))
            if (position.max_unrealized_profit - cur) > self.config.trailing_stop_distance:
                return True
        return False


class BacktestEngine:
    def __init__(self, df: pd.DataFrame, config: Config, strategy: Strategy, exchange: ExchangeSimulator):
        self.df = df.reset_index(drop=True)
        self.config = config
        self.strategy = strategy
        self.exchange = exchange

        self.balance = config.initial_balance_usdt
        self.base_balance = config.initial_balance_usdt
        self.usdt_free = config.initial_balance_usdt
        self.btc_balance = Decimal('0')

        self.position: Optional[Position] = None
        self.trade_log: List[Dict[str, Any]] = []

        self.equity_curve: List[Dict[str, Any]] = []

    def run(self):
        logger.info("Preparing indicators...")
        self.df = self.strategy.calculate_indicators(self.df)
        logger.info("Starting backtest loop...")

        for idx in range(len(self.df)):
            row = self.df.iloc[idx]
            ts = pd.to_datetime(row['open_time']) if 'open_time' in row else None
            price = Decimal(str(row['close']))

            # Обновляем PnL
            if self.position:
                unreal = self.position.unrealized_pnl_pct(price)
                if unreal > self.position.max_unrealized_profit:
                    self.position.max_unrealized_profit = unreal

            # Проверка на продажу
            if self.position and self.strategy.sell_signals(row, self.position):
                self._execute_sell(price, ts, reason='signal')

            # Если нет позиции, проверяем на покупку
            if (not self.position) and self.strategy.buy_signals(row):
                # рассчитываем USDT на вход
                invest_usdt = (self.balance * self.config.initial_investment_pct).quantize(Decimal('0.01'))
                # ограничение по max_position_percent
                max_allowed = (self.balance * self.config.max_position_percent).quantize(Decimal('0.01'))
                invest_usdt = min(invest_usdt, max_allowed)

                if invest_usdt >= self.config.min_order_size_usdt:
                    self._execute_buy(price, invest_usdt, ts, reason='signal')

            # DCA logic: если есть позиция и текущее падение ниже триггера
            if self.position and self.position.safety_orders < self.config.max_safety_orders:
                cur_profit = self.position.unrealized_pnl_pct(price)
                # compute safety trigger absolute
                trigger = self.config.initial_safety_order_trigger * Decimal(str(max(1, self.position.safety_orders)))
                if cur_profit <= trigger:
                    dca_amount = (self.balance * self.config.dca_investment_pct).quantize(Decimal('0.01'))
                    if dca_amount >= self.config.min_order_size_usdt:
                        self._execute_buy(price, dca_amount, ts, reason='dca')

            # сохранение equity
            net_worth = (self.btc_balance * price) + self.usdt_free
            self.equity_curve.append({'ts': ts, 'net_worth': float(net_worth), 'btc': float(self.btc_balance), 'usdt': float(self.usdt_free)})

        logger.info("Backtest finished")
        return self._summary()

    def _execute_buy(self, price: Decimal, usdt_amount: Decimal, timestamp: Optional[datetime], reason: str):
        result = self.exchange.execute_market_buy(price, usdt_amount)
        if not result['success']:
            logger.warning(f"Buy failed: {result.get('error')}")
            return False

        btc_qty = result['qty']
        fee = result['fee_usdt']

        # снизим USDT
        self.usdt_free = (self.usdt_free - usdt_amount - fee).quantize(Decimal('0.01'))
        self.btc_balance = (self.btc_balance + btc_qty).quantize(Decimal('0.00000001'))

        # Если позиция уже была (DCA) — пересчитать entry price
        if not self.position:
            self.position = Position(entry_price=result['price'], qty=btc_qty, timestamp=timestamp or datetime.utcnow())
        else:
            # пересчёт усреднённой цены
            old_cost = self.position.entry_price * self.position.qty
            new_cost = (result['price'] * btc_qty)
            total_qty = (self.position.qty + btc_qty)
            new_avg = (old_cost + new_cost) / total_qty
            self.position.entry_price = new_avg.quantize(Decimal('0.01'))
            self.position.qty = total_qty.quantize(Decimal('0.00000001'))
            self.position.safety_orders += 1

        self.trade_log.append({
            'type': 'BUY',
            'price': float(result['price']),
            'qty': float(btc_qty),
            'usdt': float(usdt_amount),
            'fee': float(fee),
            'timestamp': timestamp,
            'reason': reason
        })

        if self.config.verbose:
            logger.info(f"BUY {btc_qty} @ {result['price']} for {usdt_amount} USDT (fee {fee}) reason={reason}")

        return True

    def _execute_sell(self, price: Decimal, timestamp: Optional[datetime], reason: str):
        assert self.position is not None

        btc_qty = self.position.qty
        result = self.exchange.execute_market_sell(price, btc_qty)
        if not result['success']:
            logger.warning(f"Sell failed: {result.get('error')}")
            return False

        received = result['amount_usdt']
        fee = result['fee_usdt']

        # сначала рассчитаем profit
        profit = (received - fee) - (self.position.entry_price * btc_qty)

        # обновим балансы
        self.usdt_free = (self.usdt_free + received - fee).quantize(Decimal('0.01'))
        self.btc_balance = Decimal('0')

        # лог сделки
        self.trade_log.append({
            'type': 'SELL',
            'price': float(result['price']),
            'qty': float(btc_qty),
            'usdt_received': float(received),
            'fee': float(fee),
            'profit': float(profit),
            'timestamp': timestamp,
            'reason': reason
        })

        if self.config.verbose:
            logger.info(f"SELL {btc_qty} @ {result['price']} -> received {received} fee {fee} profit {profit} reason={reason}")

        # сброс позиции
        self.position = None
        return True

    def _summary(self) -> Dict[str, Any]:
        final_net = self.equity_curve[-1]['net_worth'] if self.equity_curve else float(self.base_balance)
        total_profit = float(final_net - float(self.base_balance))
        wins = [t for t in self.trade_log if t['type'] == 'SELL' and t.get('profit', 0) > 0]
        losses = [t for t in self.trade_log if t['type'] == 'SELL' and t.get('profit', 0) <= 0]

        # drawdown
        equity = np.array([p['net_worth'] for p in self.equity_curve])
        peak = np.maximum.accumulate(equity)
        dd = (peak - equity) / peak
        max_dd = float(np.nanmax(dd)) if len(dd) > 0 else 0.0

        summary = {
            'start_balance': float(self.base_balance),
            'final_balance': float(final_net),
            'total_profit': total_profit,
            'trades': len([t for t in self.trade_log if t['type'] == 'SELL' or t['type'] == 'BUY']),
            'sell_trades': len([t for t in self.trade_log if t['type'] == 'SELL']),
            'buy_trades': len([t for t in self.trade_log if t['type'] == 'BUY']),
            'wins': len(wins),
            'losses': len(losses),
            'max_drawdown': max_dd,
            'equity_curve': self.equity_curve,
            'trade_log': self.trade_log
        }
        return summary


# Utility: generate synthetic data if user hasn't provided
def generate_synthetic_5m_data(bars: int = 288 * 7, start_price: float = 50000.0) -> pd.DataFrame:
    dates = pd.date_range(end=datetime.utcnow(), periods=bars, freq='5min')
    prices = np.cumsum(np.random.randn(bars)) + start_price
    high = prices + np.random.rand(bars) * 100
    low = prices - np.random.rand(bars) * 100
    openp = prices + np.random.randn(bars) * 10
    close = prices + np.random.randn(bars) * 5
    volume = np.random.rand(bars) * 100
    df = pd.DataFrame({'open_time': dates, 'open': openp, 'high': high, 'low': low, 'close': close, 'volume': volume})
    return df


def load_data(path: Optional[str]) -> pd.DataFrame:
    if not path:
        logger.warning("No data path provided, generating synthetic data...")
        return generate_synthetic_5m_data()
    df = pd.read_csv(path, parse_dates=['open_time'])
    return df


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', help='CSV file with OHLCV 5m bars', default=None)
    parser.add_argument('--verbose', action='store_true')
    ns = parser.parse_args(args=args)

    df = load_data(ns.data)
    config = Config()
    config.verbose = ns.verbose

    strategy = Strategy(config)
    exchange = ExchangeSimulator(config)
    engine = BacktestEngine(df, config, strategy, exchange)

    report = engine.run()

    # save report
    with open('backtest_report.json', 'w') as f:
        json.dump({k: v for k, v in report.items() if k not in ('equity_curve', 'trade_log')}, f, indent=2)

    pd.DataFrame(engine.equity_curve).to_csv('equity_curve.csv', index=False)
    pd.DataFrame(engine.trade_log).to_csv('trade_log.csv', index=False)

    logger.info('Backtest summary:')
    logger.info(json.dumps({k: report[k] for k in ('start_balance', 'final_balance', 'total_profit', 'max_drawdown', 'trades', 'wins', 'losses')}, indent=2))


if __name__ == '__main__':
    main()
