"""Configuration management for the Wealth Management Recommendation System."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from omegaconf import OmegaConf
import yaml
from pathlib import Path


@dataclass
class DataConfig:
    """Configuration for data processing."""
    
    # Synthetic data generation
    n_samples: int = 10000
    n_features: int = 10
    random_seed: int = 42
    
    # Data splits
    train_size: float = 0.7
    val_size: float = 0.15
    test_size: float = 0.15
    
    # Feature engineering
    feature_window: int = 252  # 1 year of trading days
    label_window: int = 21     # 1 month forward returns
    
    # Data paths
    raw_data_path: str = "data/raw"
    processed_data_path: str = "data/processed"


@dataclass
class ModelConfig:
    """Configuration for model training."""
    
    # Model type
    model_type: str = "portfolio_optimization"  # or "risk_assessment", "asset_allocation"
    
    # Portfolio optimization parameters
    optimization_method: str = "mean_variance"  # mean_variance, black_litterman, risk_parity
    risk_free_rate: float = 0.02
    target_return: Optional[float] = None
    max_weight: float = 0.4
    min_weight: float = 0.0
    
    # Risk parameters
    confidence_level: float = 0.95
    lookback_period: int = 252
    
    # Model hyperparameters
    n_neighbors: int = 5
    max_depth: int = 6
    learning_rate: float = 0.1
    n_estimators: int = 100


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""
    
    # Backtest parameters
    initial_capital: float = 100000.0
    transaction_cost: float = 0.001  # 0.1% per trade
    slippage: float = 0.0005  # 0.05% slippage
    
    # Rebalancing
    rebalance_frequency: str = "monthly"  # daily, weekly, monthly, quarterly
    lookback_window: int = 252
    
    # Risk limits
    max_drawdown: float = 0.15
    max_leverage: float = 1.0


@dataclass
class EvaluationConfig:
    """Configuration for model evaluation."""
    
    # Metrics to compute
    compute_ml_metrics: bool = True
    compute_finance_metrics: bool = True
    
    # Cross-validation
    cv_folds: int = 5
    cv_method: str = "time_series_split"  # time_series_split, expanding_window
    
    # Performance metrics
    benchmark_symbol: str = "SPY"
    risk_free_rate: float = 0.02


@dataclass
class SystemConfig:
    """System-wide configuration."""
    
    # Device settings
    device: str = "auto"  # auto, cpu, cuda, mps
    
    # Logging
    log_level: str = "INFO"
    log_file: Optional[str] = None
    
    # Reproducibility
    random_seed: int = 42
    
    # Paths
    project_root: str = "."
    assets_dir: str = "assets"
    models_dir: str = "models"
    logs_dir: str = "logs"


@dataclass
class Config:
    """Main configuration class."""
    
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    system: SystemConfig = field(default_factory=SystemConfig)
    
    @classmethod
    def from_yaml(cls, config_path: str) -> "Config":
        """Load configuration from YAML file."""
        config_dict = OmegaConf.load(config_path)
        return cls(**config_dict)
    
    def to_yaml(self, config_path: str) -> None:
        """Save configuration to YAML file."""
        config_dict = OmegaConf.structured(self)
        OmegaConf.save(config_dict, config_path)
    
    def update(self, updates: Dict[str, Any]) -> None:
        """Update configuration with new values."""
        for key, value in updates.items():
            if hasattr(self, key):
                setattr(self, key, value)


def get_default_config() -> Config:
    """Get default configuration."""
    return Config()


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from file or return default."""
    if config_path and Path(config_path).exists():
        return Config.from_yaml(config_path)
    return get_default_config()
