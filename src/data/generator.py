"""Data generation and processing for wealth management recommendation system."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path
import logging

from ..utils.config import DataConfig


@dataclass
class UserProfile:
    """User profile data structure."""
    
    age: int
    income: float
    net_worth: float
    risk_tolerance: str  # 'Low', 'Medium', 'High'
    investment_horizon: str  # 'Short', 'Medium', 'Long'
    financial_goals: List[str]
    experience_level: str  # 'Beginner', 'Intermediate', 'Advanced'


class SyntheticDataGenerator:
    """Generate synthetic financial data for wealth management."""
    
    def __init__(self, config: DataConfig, random_seed: int = 42):
        """Initialize data generator.
        
        Args:
            config: Data configuration.
            random_seed: Random seed for reproducibility.
        """
        self.config = config
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        # Asset universe
        self.asset_universe = [
            'SPY', 'QQQ', 'IWM', 'EFA', 'EEM',  # Equity ETFs
            'TLT', 'IEF', 'SHY', 'LQD', 'HYG',  # Fixed Income
            'GLD', 'SLV', 'DBA', 'USO', 'UNG',  # Commodities
            'VNQ', 'REZ', 'XLF', 'XLK', 'XLE'   # REITs & Sectors
        ]
        
        # Risk tolerance mapping
        self.risk_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
        self.horizon_mapping = {'Short': 0, 'Medium': 1, 'Long': 2}
        self.experience_mapping = {'Beginner': 0, 'Intermediate': 1, 'Advanced': 2}
        
    def generate_user_profiles(self) -> pd.DataFrame:
        """Generate synthetic user profiles.
        
        Returns:
            DataFrame with user profile data.
        """
        n_samples = self.config.n_samples
        
        # Generate demographic data
        ages = np.random.normal(45, 15, n_samples).astype(int)
        ages = np.clip(ages, 18, 80)
        
        # Income correlated with age and education
        base_income = 30000 + ages * 1000
        income_noise = np.random.normal(0, 15000, n_samples)
        incomes = np.clip(base_income + income_noise, 20000, 500000)
        
        # Net worth correlated with income and age
        net_worth_multiplier = np.random.lognormal(0, 0.5, n_samples)
        net_worths = incomes * net_worth_multiplier * (ages / 45)
        net_worths = np.clip(net_worths, 1000, 10000000)
        
        # Risk tolerance (correlated with age and income)
        risk_scores = np.random.beta(2, 2, n_samples)
        risk_scores = risk_scores + (incomes - incomes.mean()) / incomes.std() * 0.1
        risk_scores = risk_scores - (ages - ages.mean()) / ages.std() * 0.1
        risk_tolerances = pd.cut(risk_scores, bins=3, labels=['Low', 'Medium', 'High'])
        
        # Investment horizon (correlated with age)
        horizon_scores = np.random.beta(1, 2, n_samples)
        horizon_scores = horizon_scores - (ages - ages.mean()) / ages.std() * 0.2
        investment_horizons = pd.cut(horizon_scores, bins=3, labels=['Short', 'Medium', 'Long'])
        
        # Experience level
        experience_levels = np.random.choice(
            ['Beginner', 'Intermediate', 'Advanced'],
            n_samples,
            p=[0.4, 0.4, 0.2]
        )
        
        # Financial goals
        goal_options = [
            'Retirement', 'Education', 'Home Purchase', 'Emergency Fund',
            'Wealth Building', 'Tax Optimization', 'Estate Planning'
        ]
        financial_goals = [
            np.random.choice(goal_options, size=np.random.randint(1, 4), replace=False).tolist()
            for _ in range(n_samples)
        ]
        
        # Create DataFrame
        df = pd.DataFrame({
            'user_id': range(n_samples),
            'age': ages,
            'income': incomes,
            'net_worth': net_worths,
            'risk_tolerance': risk_tolerances,
            'investment_horizon': investment_horizons,
            'experience_level': experience_levels,
            'financial_goals': financial_goals
        })
        
        return df
    
    def generate_market_data(self, start_date: str = '2020-01-01', end_date: str = '2024-01-01') -> pd.DataFrame:
        """Generate synthetic market data.
        
        Args:
            start_date: Start date for market data.
            end_date: End date for market data.
            
        Returns:
            DataFrame with OHLCV data for all assets.
        """
        dates = pd.date_range(start_date, end_date, freq='D')
        dates = dates[dates.weekday < 5]  # Business days only
        
        market_data = []
        
        for asset in self.asset_universe:
            # Generate price series using geometric Brownian motion
            n_days = len(dates)
            dt = 1/252  # Daily time step
            
            # Asset-specific parameters
            if 'SPY' in asset or 'QQQ' in asset:
                mu, sigma = 0.08, 0.20  # Higher return, higher volatility
            elif 'TLT' in asset or 'IEF' in asset:
                mu, sigma = 0.03, 0.08  # Lower return, lower volatility
            elif 'GLD' in asset or 'SLV' in asset:
                mu, sigma = 0.05, 0.25  # Commodity-like
            else:
                mu, sigma = 0.06, 0.15  # Default
            
            # Generate returns
            returns = np.random.normal(mu * dt, sigma * np.sqrt(dt), n_days)
            
            # Add some autocorrelation and volatility clustering
            for i in range(1, n_days):
                returns[i] += 0.1 * returns[i-1] + np.random.normal(0, 0.01)
            
            # Generate price series
            prices = 100 * np.exp(np.cumsum(returns))
            
            # Generate OHLCV data
            for i, (date, price) in enumerate(zip(dates, prices)):
                # Add intraday volatility
                daily_vol = np.random.uniform(0.005, 0.02)
                high = price * (1 + daily_vol)
                low = price * (1 - daily_vol)
                open_price = price * (1 + np.random.uniform(-0.01, 0.01))
                close_price = price
                
                # Volume (correlated with volatility)
                volume = np.random.lognormal(15, 0.5) * (1 + daily_vol * 10)
                
                market_data.append({
                    'date': date,
                    'symbol': asset,
                    'open': open_price,
                    'high': high,
                    'low': low,
                    'close': close_price,
                    'volume': volume,
                    'returns': returns[i]
                })
        
        return pd.DataFrame(market_data)
    
    def generate_fundamental_data(self, user_profiles: pd.DataFrame) -> pd.DataFrame:
        """Generate fundamental data for portfolio construction.
        
        Args:
            user_profiles: User profile data.
            
        Returns:
            DataFrame with fundamental metrics.
        """
        fundamental_data = []
        
        for _, user in user_profiles.iterrows():
            # Calculate risk capacity based on age, income, and net worth
            risk_capacity = min(
                user['net_worth'] / user['income'] * 0.1,  # Debt-to-income ratio
                (80 - user['age']) / 60,  # Time horizon factor
                1.0
            )
            
            # Calculate risk tolerance score
            risk_tolerance_score = self.risk_mapping[user['risk_tolerance']]
            
            # Calculate investment capacity
            investment_capacity = user['net_worth'] * 0.8  # Assume 80% investable
            
            # Calculate optimal asset allocation based on risk profile
            if user['risk_tolerance'] == 'Low':
                equity_allocation = 0.3
                bond_allocation = 0.6
                alternative_allocation = 0.1
            elif user['risk_tolerance'] == 'Medium':
                equity_allocation = 0.6
                bond_allocation = 0.3
                alternative_allocation = 0.1
            else:  # High risk
                equity_allocation = 0.8
                bond_allocation = 0.1
                alternative_allocation = 0.1
            
            fundamental_data.append({
                'user_id': user['user_id'],
                'risk_capacity': risk_capacity,
                'risk_tolerance_score': risk_tolerance_score,
                'investment_capacity': investment_capacity,
                'equity_allocation': equity_allocation,
                'bond_allocation': bond_allocation,
                'alternative_allocation': alternative_allocation,
                'expected_return': equity_allocation * 0.08 + bond_allocation * 0.03 + alternative_allocation * 0.06,
                'expected_volatility': equity_allocation * 0.20 + bond_allocation * 0.08 + alternative_allocation * 0.15
            })
        
        return pd.DataFrame(fundamental_data)
    
    def generate_labels(self, user_profiles: pd.DataFrame, fundamental_data: pd.DataFrame) -> pd.DataFrame:
        """Generate investment strategy labels.
        
        Args:
            user_profiles: User profile data.
            fundamental_data: Fundamental data.
            
        Returns:
            DataFrame with investment strategy labels.
        """
        labels = []
        
        for _, user in user_profiles.iterrows():
            fund_data = fundamental_data[fundamental_data['user_id'] == user['user_id']].iloc[0]
            
            # Determine investment strategy based on multiple factors
            risk_score = fund_data['risk_tolerance_score']
            horizon_score = self.horizon_mapping[user['investment_horizon']]
            experience_score = self.experience_mapping[user['experience_level']]
            
            # Weighted score
            total_score = (risk_score * 0.5 + horizon_score * 0.3 + experience_score * 0.2)
            
            # Map to strategy
            if total_score < 0.5:
                strategy = 'Conservative'
            elif total_score < 1.5:
                strategy = 'Balanced'
            else:
                strategy = 'Aggressive'
            
            labels.append({
                'user_id': user['user_id'],
                'investment_strategy': strategy,
                'strategy_score': total_score
            })
        
        return pd.DataFrame(labels)


class DataProcessor:
    """Process and prepare data for modeling."""
    
    def __init__(self, config: DataConfig):
        """Initialize data processor.
        
        Args:
            config: Data configuration.
        """
        self.config = config
        
    def create_features(self, user_profiles: pd.DataFrame, fundamental_data: pd.DataFrame) -> pd.DataFrame:
        """Create feature matrix for modeling.
        
        Args:
            user_profiles: User profile data.
            fundamental_data: Fundamental data.
            
        Returns:
            Feature matrix.
        """
        # Merge data
        features = user_profiles.merge(fundamental_data, on='user_id')
        
        # Risk tolerance mapping
        risk_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
        horizon_mapping = {'Short': 0, 'Medium': 1, 'Long': 2}
        experience_mapping = {'Beginner': 0, 'Intermediate': 1, 'Advanced': 2}
        
        # Encode categorical variables
        features['risk_tolerance_encoded'] = features['risk_tolerance'].map(risk_mapping)
        features['horizon_encoded'] = features['investment_horizon'].map(horizon_mapping)
        features['experience_encoded'] = features['experience_level'].map(experience_mapping)
        
        # Create additional features
        features['age_normalized'] = (features['age'] - features['age'].mean()) / features['age'].std()
        features['income_normalized'] = (features['income'] - features['income'].mean()) / features['income'].std()
        features['net_worth_normalized'] = (features['net_worth'] - features['net_worth'].mean()) / features['net_worth'].std()
        
        # Risk-adjusted features
        features['risk_adjusted_capacity'] = features['risk_capacity'] * features['risk_tolerance_encoded']
        features['investment_ratio'] = features['investment_capacity'] / features['income']
        
        return features
    
    def create_time_series_splits(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Create time-based train/validation/test splits.
        
        Args:
            data: Input data.
            
        Returns:
            Train, validation, and test sets.
        """
        n_samples = len(data)
        train_size = int(n_samples * self.config.train_size)
        val_size = int(n_samples * self.config.val_size)
        
        train_data = data.iloc[:train_size]
        val_data = data.iloc[train_size:train_size + val_size]
        test_data = data.iloc[train_size + val_size:]
        
        return train_data, val_data, test_data


def generate_synthetic_dataset(config: DataConfig) -> Dict[str, pd.DataFrame]:
    """Generate complete synthetic dataset.
    
    Args:
        config: Data configuration.
        
    Returns:
        Dictionary containing all generated datasets.
    """
    generator = SyntheticDataGenerator(config)
    processor = DataProcessor(config)
    
    # Generate data
    user_profiles = generator.generate_user_profiles()
    market_data = generator.generate_market_data()
    fundamental_data = generator.generate_fundamental_data(user_profiles)
    labels = generator.generate_labels(user_profiles, fundamental_data)
    
    # Create features
    features = processor.create_features(user_profiles, fundamental_data)
    
    # Create splits
    train_data, val_data, test_data = processor.create_time_series_splits(features)
    
    return {
        'user_profiles': user_profiles,
        'market_data': market_data,
        'fundamental_data': fundamental_data,
        'labels': labels,
        'features': features,
        'train_data': train_data,
        'val_data': val_data,
        'test_data': test_data
    }
