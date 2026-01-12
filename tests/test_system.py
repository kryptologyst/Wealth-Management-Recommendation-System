"""Tests for the Wealth Management Recommendation System."""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch

from src.utils.config import Config, DataConfig, ModelConfig
from src.data.generator import SyntheticDataGenerator, DataProcessor
from src.models.portfolio_optimizer import MeanVarianceOptimizer, WealthManagementModel
from src.models.evaluation import ModelEvaluator
from src.risk.assessment import RiskAssessment


class TestConfig:
    """Test configuration management."""
    
    def test_default_config(self):
        """Test default configuration creation."""
        config = Config()
        assert isinstance(config.data, DataConfig)
        assert isinstance(config.model, ModelConfig)
        assert config.data.n_samples == 10000
        assert config.model.risk_free_rate == 0.02
    
    def test_config_from_yaml(self):
        """Test configuration loading from YAML."""
        # This would require a test YAML file
        pass


class TestDataGenerator:
    """Test data generation functionality."""
    
    def test_synthetic_data_generator_init(self):
        """Test data generator initialization."""
        config = DataConfig()
        generator = SyntheticDataGenerator(config)
        assert generator.config == config
        assert generator.random_seed == 42
    
    def test_generate_user_profiles(self):
        """Test user profile generation."""
        config = DataConfig(n_samples=100)
        generator = SyntheticDataGenerator(config)
        profiles = generator.generate_user_profiles()
        
        assert len(profiles) == 100
        assert 'age' in profiles.columns
        assert 'income' in profiles.columns
        assert 'risk_tolerance' in profiles.columns
        assert profiles['age'].min() >= 18
        assert profiles['age'].max() <= 80
    
    def test_generate_market_data(self):
        """Test market data generation."""
        config = DataConfig()
        generator = SyntheticDataGenerator(config)
        market_data = generator.generate_market_data('2023-01-01', '2023-12-31')
        
        assert len(market_data) > 0
        assert 'date' in market_data.columns
        assert 'symbol' in market_data.columns
        assert 'close' in market_data.columns
        assert 'returns' in market_data.columns


class TestPortfolioOptimizer:
    """Test portfolio optimization functionality."""
    
    def test_mean_variance_optimizer(self):
        """Test mean-variance optimization."""
        config = ModelConfig()
        optimizer = MeanVarianceOptimizer(config)
        
        # Create sample returns data
        np.random.seed(42)
        returns = pd.DataFrame(
            np.random.normal(0.001, 0.02, (100, 5)),
            columns=['SPY', 'QQQ', 'TLT', 'GLD', 'VNQ']
        )
        
        results = optimizer.optimize(returns)
        
        assert 'weights' in results
        assert 'expected_return' in results
        assert 'volatility' in results
        assert 'sharpe_ratio' in results
        assert len(results['weights']) == 5
        assert abs(sum(results['weights']) - 1.0) < 1e-6  # Weights sum to 1
    
    def test_wealth_management_model(self):
        """Test wealth management model."""
        config = ModelConfig()
        model = WealthManagementModel(config)
        
        # Create sample training data
        X = pd.DataFrame({
            'age_normalized': np.random.normal(0, 1, 100),
            'income_normalized': np.random.normal(0, 1, 100),
            'net_worth_normalized': np.random.normal(0, 1, 100),
            'risk_tolerance_encoded': np.random.randint(0, 3, 100),
            'horizon_encoded': np.random.randint(0, 3, 100),
            'experience_encoded': np.random.randint(0, 3, 100),
            'risk_capacity': np.random.uniform(0, 1, 100),
            'investment_capacity': np.random.uniform(10000, 1000000, 100),
            'risk_adjusted_capacity': np.random.uniform(0, 1, 100),
            'investment_ratio': np.random.uniform(0, 10, 100)
        })
        
        y = pd.Series(np.random.choice(['Conservative', 'Balanced', 'Aggressive'], 100))
        
        # Test fitting
        model.fit(X, y)
        assert model.is_fitted
        
        # Test prediction
        predictions = model.predict(X.iloc[:10])
        assert len(predictions) == 10
        
        # Test probability prediction
        probabilities = model.predict_proba(X.iloc[:10])
        assert probabilities.shape == (10, 3)


class TestEvaluation:
    """Test evaluation functionality."""
    
    def test_model_evaluator(self):
        """Test model evaluator."""
        evaluator = ModelEvaluator()
        
        # Test ML metrics
        y_true = np.array([0, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 0, 0, 1])
        y_proba = np.array([[0.8, 0.2], [0.3, 0.7], [0.9, 0.1], [0.4, 0.6], [0.2, 0.8]])
        
        ml_metrics = evaluator.evaluate_ml_performance(y_true, y_pred, y_proba)
        
        assert ml_metrics.accuracy >= 0
        assert ml_metrics.precision >= 0
        assert ml_metrics.recall >= 0
        assert ml_metrics.f1_score >= 0
    
    def test_portfolio_performance(self):
        """Test portfolio performance evaluation."""
        evaluator = ModelEvaluator()
        
        # Create sample returns
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 252))
        
        finance_metrics = evaluator.evaluate_portfolio_performance(returns)
        
        assert finance_metrics.total_return is not None
        assert finance_metrics.annualized_return is not None
        assert finance_metrics.volatility is not None
        assert finance_metrics.sharpe_ratio is not None


class TestRiskAssessment:
    """Test risk assessment functionality."""
    
    def test_risk_assessment(self):
        """Test risk assessment."""
        config = ModelConfig()
        risk_assessor = RiskAssessment(config)
        
        # Create sample returns
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 252))
        
        # Test VaR calculation
        var_95 = risk_assessor.calculate_var(returns, 0.95)
        assert var_95 < 0  # VaR should be negative
        
        # Test expected shortfall
        es = risk_assessor.calculate_expected_shortfall(returns, 0.95)
        assert es <= var_95  # ES should be more negative than VaR
        
        # Test maximum drawdown
        max_dd = risk_assessor.calculate_maximum_drawdown(returns)
        assert max_dd <= 0  # Drawdown should be negative or zero
        
        # Test Sharpe ratio
        sharpe = risk_assessor.calculate_sharpe_ratio(returns)
        assert isinstance(sharpe, float)


class TestDataProcessor:
    """Test data processing functionality."""
    
    def test_data_processor(self):
        """Test data processor."""
        config = DataConfig()
        processor = DataProcessor(config)
        
        # Create sample data
        user_profiles = pd.DataFrame({
            'user_id': range(10),
            'age': np.random.randint(20, 70, 10),
            'income': np.random.randint(30000, 150000, 10),
            'net_worth': np.random.randint(10000, 500000, 10),
            'risk_tolerance': np.random.choice(['Low', 'Medium', 'High'], 10),
            'investment_horizon': np.random.choice(['Short', 'Medium', 'Long'], 10),
            'experience_level': np.random.choice(['Beginner', 'Intermediate', 'Advanced'], 10)
        })
        
        fundamental_data = pd.DataFrame({
            'user_id': range(10),
            'risk_capacity': np.random.uniform(0, 1, 10),
            'investment_capacity': np.random.uniform(10000, 1000000, 10)
        })
        
        # Test feature creation
        features = processor.create_features(user_profiles, fundamental_data)
        
        assert len(features) == 10
        assert 'age_normalized' in features.columns
        assert 'income_normalized' in features.columns
        assert 'risk_tolerance_encoded' in features.columns


if __name__ == "__main__":
    pytest.main([__file__])
