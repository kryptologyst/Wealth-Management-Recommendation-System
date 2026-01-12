"""Risk assessment and explainability modules."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import seaborn as sns

from ..utils.config import ModelConfig


class RiskAssessment:
    """Risk assessment and monitoring for wealth management."""
    
    def __init__(self, config: ModelConfig):
        """Initialize risk assessor.
        
        Args:
            config: Model configuration.
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
    def calculate_var(self, returns: pd.Series, confidence_level: float = 0.95) -> float:
        """Calculate Value at Risk (VaR).
        
        Args:
            returns: Asset returns.
            confidence_level: Confidence level for VaR.
            
        Returns:
            VaR value.
        """
        return returns.quantile(1 - confidence_level)
    
    def calculate_expected_shortfall(self, returns: pd.Series, confidence_level: float = 0.95) -> float:
        """Calculate Expected Shortfall (Conditional VaR).
        
        Args:
            returns: Asset returns.
            confidence_level: Confidence level for ES.
            
        Returns:
            Expected Shortfall value.
        """
        var = self.calculate_var(returns, confidence_level)
        return returns[returns <= var].mean()
    
    def calculate_maximum_drawdown(self, returns: pd.Series) -> float:
        """Calculate maximum drawdown.
        
        Args:
            returns: Asset returns.
            
        Returns:
            Maximum drawdown.
        """
        cumulative_returns = (1 + returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdowns = (cumulative_returns - running_max) / running_max
        return drawdowns.min()
    
    def calculate_sharpe_ratio(self, returns: pd.Series, risk_free_rate: float = None) -> float:
        """Calculate Sharpe ratio.
        
        Args:
            returns: Asset returns.
            risk_free_rate: Risk-free rate.
            
        Returns:
            Sharpe ratio.
        """
        if risk_free_rate is None:
            risk_free_rate = self.config.risk_free_rate
            
        excess_returns = returns - risk_free_rate / 252
        return excess_returns.mean() / returns.std() * np.sqrt(252)
    
    def calculate_sortino_ratio(self, returns: pd.Series, risk_free_rate: float = None) -> float:
        """Calculate Sortino ratio.
        
        Args:
            returns: Asset returns.
            risk_free_rate: Risk-free rate.
            
        Returns:
            Sortino ratio.
        """
        if risk_free_rate is None:
            risk_free_rate = self.config.risk_free_rate
            
        excess_returns = returns - risk_free_rate / 252
        downside_returns = returns[returns < 0]
        downside_volatility = downside_returns.std() * np.sqrt(252)
        
        if downside_volatility > 0:
            return excess_returns.mean() / downside_volatility * np.sqrt(252)
        else:
            return 0.0
    
    def assess_portfolio_risk(self, returns: pd.DataFrame, weights: np.ndarray) -> Dict[str, float]:
        """Assess portfolio risk metrics.
        
        Args:
            returns: Asset returns matrix.
            weights: Portfolio weights.
            
        Returns:
            Risk metrics dictionary.
        """
        # Portfolio returns
        portfolio_returns = returns.dot(weights)
        
        # Risk metrics
        var_95 = self.calculate_var(portfolio_returns, 0.95)
        var_99 = self.calculate_var(portfolio_returns, 0.99)
        expected_shortfall = self.calculate_expected_shortfall(portfolio_returns, 0.95)
        max_drawdown = self.calculate_maximum_drawdown(portfolio_returns)
        sharpe_ratio = self.calculate_sharpe_ratio(portfolio_returns)
        sortino_ratio = self.calculate_sortino_ratio(portfolio_returns)
        
        # Portfolio volatility
        portfolio_volatility = portfolio_returns.std() * np.sqrt(252)
        
        return {
            'var_95': var_95,
            'var_99': var_99,
            'expected_shortfall': expected_shortfall,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'volatility': portfolio_volatility
        }
    
    def stress_test_portfolio(self, returns: pd.DataFrame, weights: np.ndarray, 
                            stress_scenarios: Dict[str, float] = None) -> Dict[str, Any]:
        """Perform stress testing on portfolio.
        
        Args:
            returns: Asset returns matrix.
            weights: Portfolio weights.
            stress_scenarios: Stress test scenarios.
            
        Returns:
            Stress test results.
        """
        if stress_scenarios is None:
            stress_scenarios = {
                'market_crash': -0.2,  # 20% market decline
                'recession': -0.15,     # 15% decline
                'volatility_spike': 0.5  # 50% volatility increase
            }
        
        results = {}
        
        for scenario_name, stress_factor in stress_scenarios.items():
            if 'volatility' in scenario_name:
                # Volatility stress test
                stressed_returns = returns * (1 + stress_factor)
            else:
                # Return stress test
                stressed_returns = returns + stress_factor
            
            # Calculate portfolio performance under stress
            portfolio_returns = stressed_returns.dot(weights)
            
            results[scenario_name] = {
                'portfolio_return': portfolio_returns.mean() * 252,
                'portfolio_volatility': portfolio_returns.std() * np.sqrt(252),
                'var_95': self.calculate_var(portfolio_returns, 0.95),
                'max_drawdown': self.calculate_maximum_drawdown(portfolio_returns)
            }
        
        return results


class ModelExplainer:
    """Model explainability and interpretation."""
    
    def __init__(self, model, feature_names: List[str]):
        """Initialize explainer.
        
        Args:
            model: Trained model.
            feature_names: Feature names.
        """
        self.model = model
        self.feature_names = feature_names
        self.logger = logging.getLogger(__name__)
        
    def get_feature_importance(self, X: pd.DataFrame, y: pd.Series) -> pd.Series:
        """Get feature importance using permutation importance.
        
        Args:
            X: Feature matrix.
            y: Target labels.
            
        Returns:
            Feature importance scores.
        """
        if hasattr(self.model, 'feature_importances_'):
            # Use built-in feature importance
            importance_scores = self.model.feature_importances_
        else:
            # Use permutation importance
            perm_importance = permutation_importance(
                self.model, X, y, n_repeats=10, random_state=42
            )
            importance_scores = perm_importance.importances_mean
        
        return pd.Series(importance_scores, index=self.feature_names)
    
    def get_shap_values(self, X: pd.DataFrame, max_samples: int = 100) -> np.ndarray:
        """Get SHAP values for model explanation.
        
        Args:
            X: Feature matrix.
            max_samples: Maximum number of samples for SHAP calculation.
            
        Returns:
            SHAP values.
        """
        if not SHAP_AVAILABLE:
            self.logger.warning("SHAP not available. Install with: pip install shap")
            return np.zeros((len(X), len(self.feature_names)))
        
        # Limit samples for computational efficiency
        if len(X) > max_samples:
            X_sample = X.sample(max_samples, random_state=42)
        else:
            X_sample = X
        
        # Create SHAP explainer
        if hasattr(self.model, 'predict_proba'):
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X_sample)
        else:
            # For models without predict_proba, use KernelExplainer
            explainer = shap.KernelExplainer(self.model.predict, X_sample.iloc[:50])
            shap_values = explainer.shap_values(X_sample.iloc[:50])
        
        return shap_values
    
    def explain_prediction(self, X: pd.DataFrame, sample_idx: int = 0) -> Dict[str, Any]:
        """Explain individual prediction.
        
        Args:
            X: Feature matrix.
            sample_idx: Sample index to explain.
            
        Returns:
            Explanation dictionary.
        """
        sample = X.iloc[sample_idx:sample_idx+1]
        
        # Get prediction
        prediction = self.model.predict(sample)[0]
        probabilities = self.model.predict_proba(sample)[0] if hasattr(self.model, 'predict_proba') else None
        
        # Get SHAP values
        shap_values = self.get_shap_values(sample)
        
        # Feature contributions
        if len(shap_values.shape) == 3:  # Multi-class
            shap_values_sample = shap_values[prediction][0]
        else:  # Binary or single class
            shap_values_sample = shap_values[0]
        
        feature_contributions = dict(zip(self.feature_names, shap_values_sample))
        
        return {
            'prediction': prediction,
            'probabilities': probabilities,
            'feature_contributions': feature_contributions,
            'sample_features': sample.iloc[0].to_dict()
        }
    
    def create_explanation_report(self, X: pd.DataFrame, y: pd.Series = None) -> Dict[str, Any]:
        """Create comprehensive explanation report.
        
        Args:
            X: Feature matrix.
            y: Target labels (optional).
            
        Returns:
            Explanation report.
        """
        report = {}
        
        # Feature importance
        if y is not None:
            feature_importance = self.get_feature_importance(X, y)
            report['feature_importance'] = feature_importance.to_dict()
        
        # SHAP values
        try:
            shap_values = self.get_shap_values(X)
            report['shap_values'] = shap_values.tolist()
        except Exception as e:
            self.logger.warning(f"Could not calculate SHAP values: {e}")
            report['shap_values'] = None
        
        # Sample explanations
        sample_explanations = []
        for i in range(min(5, len(X))):
            explanation = self.explain_prediction(X, i)
            sample_explanations.append(explanation)
        
        report['sample_explanations'] = sample_explanations
        
        return report


class ModelGovernance:
    """Model governance and monitoring."""
    
    def __init__(self, config: ModelConfig):
        """Initialize governance module.
        
        Args:
            config: Model configuration.
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
    def validate_model_performance(self, metrics: Dict[str, float], 
                                 thresholds: Dict[str, float] = None) -> Dict[str, bool]:
        """Validate model performance against thresholds.
        
        Args:
            metrics: Model performance metrics.
            thresholds: Performance thresholds.
            
        Returns:
            Validation results.
        """
        if thresholds is None:
            thresholds = {
                'accuracy': 0.7,
                'precision': 0.7,
                'recall': 0.7,
                'f1_score': 0.7,
                'sharpe_ratio': 0.5,
                'max_drawdown': -0.2
            }
        
        validation_results = {}
        
        for metric, threshold in thresholds.items():
            if metric in metrics:
                validation_results[metric] = metrics[metric] >= threshold
            else:
                validation_results[metric] = None
        
        return validation_results
    
    def check_data_drift(self, reference_data: pd.DataFrame, 
                        current_data: pd.DataFrame) -> Dict[str, float]:
        """Check for data drift between reference and current data.
        
        Args:
            reference_data: Reference dataset.
            current_data: Current dataset.
            
        Returns:
            Drift scores.
        """
        drift_scores = {}
        
        for column in reference_data.columns:
            if column in current_data.columns:
                # Calculate statistical distance (simplified)
                ref_mean = reference_data[column].mean()
                ref_std = reference_data[column].std()
                curr_mean = current_data[column].mean()
                curr_std = current_data[column].std()
                
                # Population Stability Index (PSI) approximation
                if ref_std > 0:
                    drift_score = abs(curr_mean - ref_mean) / ref_std
                else:
                    drift_score = 0.0
                
                drift_scores[column] = drift_score
        
        return drift_scores
    
    def generate_model_card(self, model_info: Dict[str, Any]) -> Dict[str, Any]:
        """Generate model card for documentation.
        
        Args:
            model_info: Model information.
            
        Returns:
            Model card dictionary.
        """
        model_card = {
            'model_name': model_info.get('name', 'Wealth Management Model'),
            'version': model_info.get('version', '1.0'),
            'created_date': model_info.get('created_date', pd.Timestamp.now().isoformat()),
            'description': 'Wealth management recommendation system for research and educational purposes',
            'intended_use': 'Research and educational demonstration only - NOT for investment advice',
            'training_data': {
                'size': model_info.get('training_size', 'Unknown'),
                'features': model_info.get('feature_count', 'Unknown'),
                'time_period': model_info.get('time_period', 'Unknown')
            },
            'performance_metrics': model_info.get('metrics', {}),
            'limitations': [
                'This is a research demonstration only',
                'Not suitable for actual investment decisions',
                'Results are hypothetical and may not reflect real market conditions',
                'Past performance does not guarantee future results'
            ],
            'bias_considerations': [
                'Model may reflect biases in training data',
                'Recommendations should be validated by qualified professionals',
                'Consider demographic and socioeconomic factors'
            ],
            'disclaimer': 'This model is for research and educational purposes only. It does not provide investment advice.'
        }
        
        return model_card
