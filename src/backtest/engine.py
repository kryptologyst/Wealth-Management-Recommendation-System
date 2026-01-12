"""Backtesting framework for wealth management strategies."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

from ..utils.config import BacktestConfig
from ..models.evaluation import ModelEvaluator


@dataclass
class Trade:
    """Individual trade record."""
    
    timestamp: datetime
    symbol: str
    action: str  # 'buy', 'sell'
    quantity: float
    price: float
    value: float
    commission: float


@dataclass
class Position:
    """Portfolio position."""
    
    symbol: str
    quantity: float
    average_price: float
    current_price: float
    market_value: float
    unrealized_pnl: float


class Portfolio:
    """Portfolio management class."""
    
    def __init__(self, initial_capital: float = 100000.0):
        """Initialize portfolio.
        
        Args:
            initial_capital: Initial capital amount.
        """
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.portfolio_values: List[float] = []
        self.dates: List[datetime] = []
        
    def get_total_value(self, prices: Dict[str, float]) -> float:
        """Get total portfolio value.
        
        Args:
            prices: Current asset prices.
            
        Returns:
            Total portfolio value.
        """
        total_value = self.cash
        
        for symbol, position in self.positions.items():
            if symbol in prices:
                position.current_price = prices[symbol]
                position.market_value = position.quantity * position.current_price
                position.unrealized_pnl = position.market_value - (position.quantity * position.average_price)
                total_value += position.market_value
        
        return total_value
    
    def execute_trade(self, symbol: str, action: str, quantity: float, price: float, commission: float = 0.0) -> bool:
        """Execute a trade.
        
        Args:
            symbol: Asset symbol.
            action: Trade action ('buy' or 'sell').
            quantity: Trade quantity.
            price: Trade price.
            commission: Commission cost.
            
        Returns:
            True if trade executed successfully.
        """
        trade_value = quantity * price
        
        if action == 'buy':
            if trade_value + commission > self.cash:
                return False  # Insufficient cash
            
            self.cash -= trade_value + commission
            
            if symbol in self.positions:
                # Update existing position
                pos = self.positions[symbol]
                total_quantity = pos.quantity + quantity
                total_cost = (pos.quantity * pos.average_price) + trade_value
                pos.quantity = total_quantity
                pos.average_price = total_cost / total_quantity
            else:
                # Create new position
                self.positions[symbol] = Position(
                    symbol=symbol,
                    quantity=quantity,
                    average_price=price,
                    current_price=price,
                    market_value=trade_value,
                    unrealized_pnl=0.0
                )
        
        elif action == 'sell':
            if symbol not in self.positions or self.positions[symbol].quantity < quantity:
                return False  # Insufficient position
            
            self.cash += trade_value - commission
            
            pos = self.positions[symbol]
            pos.quantity -= quantity
            
            if pos.quantity <= 0:
                del self.positions[symbol]
        
        # Record trade
        trade = Trade(
            timestamp=datetime.now(),
            symbol=symbol,
            action=action,
            quantity=quantity,
            price=price,
            value=trade_value,
            commission=commission
        )
        self.trades.append(trade)
        
        return True
    
    def rebalance(self, target_weights: Dict[str, float], prices: Dict[str, float]) -> List[Trade]:
        """Rebalance portfolio to target weights.
        
        Args:
            target_weights: Target weight for each asset.
            prices: Current asset prices.
            
        Returns:
            List of executed trades.
        """
        total_value = self.get_total_value(prices)
        executed_trades = []
        
        for symbol, target_weight in target_weights.items():
            if symbol not in prices:
                continue
            
            target_value = total_value * target_weight
            current_value = self.positions.get(symbol, Position(symbol, 0, 0, prices[symbol], 0, 0)).market_value
            
            trade_value = target_value - current_value
            
            if abs(trade_value) > 0.01:  # Minimum trade threshold
                if trade_value > 0:
                    # Buy
                    quantity = trade_value / prices[symbol]
                    if self.execute_trade(symbol, 'buy', quantity, prices[symbol]):
                        executed_trades.append(self.trades[-1])
                else:
                    # Sell
                    quantity = abs(trade_value) / prices[symbol]
                    if self.execute_trade(symbol, 'sell', quantity, prices[symbol]):
                        executed_trades.append(self.trades[-1])
        
        return executed_trades


class Backtester:
    """Backtesting engine for wealth management strategies."""
    
    def __init__(self, config: BacktestConfig):
        """Initialize backtester.
        
        Args:
            config: Backtesting configuration.
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.evaluator = ModelEvaluator()
        
    def run_backtest(
        self,
        market_data: pd.DataFrame,
        strategy_weights: pd.DataFrame,
        initial_capital: float = None
    ) -> Dict[str, Any]:
        """Run backtest.
        
        Args:
            market_data: Market data with OHLCV.
            strategy_weights: Strategy weight matrix.
            initial_capital: Initial capital.
            
        Returns:
            Backtest results.
        """
        if initial_capital is None:
            initial_capital = self.config.initial_capital
        
        # Initialize portfolio
        portfolio = Portfolio(initial_capital)
        
        # Get unique dates
        dates = sorted(market_data['date'].unique())
        
        # Determine rebalancing frequency
        rebalance_freq = self._get_rebalance_frequency()
        
        portfolio_values = []
        portfolio_dates = []
        
        for i, date in enumerate(dates):
            # Get current prices
            current_data = market_data[market_data['date'] == date]
            prices = dict(zip(current_data['symbol'], current_data['close']))
            
            # Check if rebalancing is needed
            if i % rebalance_freq == 0 or i == 0:
                # Get strategy weights for this date
                if date in strategy_weights.index:
                    target_weights = strategy_weights.loc[date].to_dict()
                    target_weights = {k: v for k, v in target_weights.items() if not pd.isna(v)}
                    
                    # Rebalance portfolio
                    portfolio.rebalance(target_weights, prices)
            
            # Record portfolio value
            total_value = portfolio.get_total_value(prices)
            portfolio_values.append(total_value)
            portfolio_dates.append(date)
        
        # Create results
        portfolio_series = pd.Series(portfolio_values, index=portfolio_dates)
        
        # Calculate benchmark (equal weight for simplicity)
        benchmark_values = self._calculate_benchmark(market_data, initial_capital)
        
        # Evaluate performance
        results = self.evaluator.evaluate_backtest(portfolio_series, benchmark_values)
        
        # Add additional backtest information
        results.update({
            'portfolio': portfolio,
            'initial_capital': initial_capital,
            'final_value': portfolio_values[-1],
            'total_return': (portfolio_values[-1] - initial_capital) / initial_capital,
            'trades': portfolio.trades,
            'positions': portfolio.positions
        })
        
        return results
    
    def _get_rebalance_frequency(self) -> int:
        """Get rebalancing frequency in days."""
        freq_map = {
            'daily': 1,
            'weekly': 5,
            'monthly': 21,
            'quarterly': 63
        }
        return freq_map.get(self.config.rebalance_frequency, 21)
    
    def _calculate_benchmark(self, market_data: pd.DataFrame, initial_capital: float) -> pd.Series:
        """Calculate benchmark performance.
        
        Args:
            market_data: Market data.
            initial_capital: Initial capital.
            
        Returns:
            Benchmark value series.
        """
        # Simple equal-weight benchmark
        dates = sorted(market_data['date'].unique())
        benchmark_values = []
        
        for date in dates:
            current_data = market_data[market_data['date'] == date]
            if len(current_data) > 0:
                # Equal weight all assets
                equal_weight_return = current_data['returns'].mean()
                if len(benchmark_values) == 0:
                    benchmark_values.append(initial_capital * (1 + equal_weight_return))
                else:
                    benchmark_values.append(benchmark_values[-1] * (1 + equal_weight_return))
            else:
                benchmark_values.append(benchmark_values[-1] if benchmark_values else initial_capital)
        
        return pd.Series(benchmark_values, index=dates)
    
    def run_strategy_comparison(
        self,
        market_data: pd.DataFrame,
        strategies: Dict[str, pd.DataFrame]
    ) -> Dict[str, Any]:
        """Run backtest for multiple strategies.
        
        Args:
            market_data: Market data.
            strategies: Dictionary of strategy weight matrices.
            
        Returns:
            Comparison results.
        """
        results = {}
        
        for strategy_name, strategy_weights in strategies.items():
            self.logger.info(f"Running backtest for {strategy_name}")
            
            try:
                strategy_results = self.run_backtest(market_data, strategy_weights)
                results[strategy_name] = strategy_results
            except Exception as e:
                self.logger.error(f"Error running backtest for {strategy_name}: {e}")
                results[strategy_name] = None
        
        return results
    
    def calculate_transaction_costs(self, trades: List[Trade]) -> float:
        """Calculate total transaction costs.
        
        Args:
            trades: List of trades.
            
        Returns:
            Total transaction costs.
        """
        total_costs = 0.0
        
        for trade in trades:
            # Commission
            total_costs += trade.commission
            
            # Slippage (simplified model)
            slippage_cost = abs(trade.value) * self.config.slippage
            total_costs += slippage_cost
        
        return total_costs
    
    def generate_performance_report(self, results: Dict[str, Any]) -> pd.DataFrame:
        """Generate performance report.
        
        Args:
            results: Backtest results.
            
        Returns:
            Performance report DataFrame.
        """
        if 'finance_metrics' not in results:
            return pd.DataFrame()
        
        fm = results['finance_metrics']
        
        report_data = {
            'Metric': [
                'Initial Capital',
                'Final Value',
                'Total Return',
                'Annualized Return',
                'Volatility',
                'Sharpe Ratio',
                'Sortino Ratio',
                'Max Drawdown',
                'Calmar Ratio',
                'Hit Rate',
                'Total Trades',
                'Transaction Costs'
            ],
            'Value': [
                f"${results['initial_capital']:,.2f}",
                f"${results['final_value']:,.2f}",
                f"{results['total_return']:.2%}",
                f"{fm.annualized_return:.2%}",
                f"{fm.volatility:.2%}",
                f"{fm.sharpe_ratio:.3f}",
                f"{fm.sortino_ratio:.3f}",
                f"{fm.max_drawdown:.2%}",
                f"{fm.calmar_ratio:.3f}",
                f"{fm.hit_rate:.2%}",
                len(results['trades']),
                f"${self.calculate_transaction_costs(results['trades']):,.2f}"
            ]
        }
        
        return pd.DataFrame(report_data)
