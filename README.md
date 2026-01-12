# Wealth Management Recommendation System

A comprehensive wealth management recommendation system for research and educational purposes. This system provides personalized investment portfolio recommendations based on user risk profiles, financial goals, and market data.

## ⚠️ IMPORTANT DISCLAIMER

**THIS SYSTEM IS FOR RESEARCH AND EDUCATIONAL PURPOSES ONLY**

- This is NOT providing investment advice
- All results are hypothetical and may not reflect actual market conditions
- Past performance does not guarantee future results
- Please consult with qualified financial advisors before making any investment decisions
- The system may contain errors or inaccuracies

## Features

- **Portfolio Optimization**: Multiple optimization strategies including Mean-Variance, Risk Parity, and Black-Litterman
- **Risk Assessment**: Comprehensive risk metrics including VaR, Expected Shortfall, and stress testing
- **Machine Learning**: Advanced ML models for investment strategy recommendation
- **Backtesting**: Realistic backtesting with transaction costs and slippage
- **Interactive Demo**: Streamlit-based web application for exploration
- **Explainability**: SHAP-based model explanations and feature importance
- **Governance**: Model validation, drift detection, and compliance features

## Project Structure

```
├── src/                    # Source code
│   ├── data/              # Data generation and processing
│   ├── models/            # ML models and portfolio optimization
│   ├── backtest/          # Backtesting engine
│   ├── risk/              # Risk assessment and explainability
│   └── utils/             # Utilities and configuration
├── configs/               # Configuration files
├── demo/                  # Streamlit demo application
├── scripts/               # Utility scripts
├── tests/                 # Unit tests
├── assets/                # Generated outputs and visualizations
├── data/                  # Data storage
└── logs/                  # Log files
```

## Installation

### Prerequisites

- Python 3.10 or higher
- pip or conda package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Wealth-Management-Recommendation-System.git
cd Wealth-Management-Recommendation-System
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Install the package in development mode:
```bash
pip install -e .
```

## Quick Start

### 1. Run the Main Application

```bash
python src/main.py
```

This will:
- Generate synthetic financial data
- Train the wealth management model
- Run portfolio optimization
- Perform backtesting
- Save results to the `assets/` directory

### 2. Launch the Interactive Demo

```bash
streamlit run demo/app.py
```

The demo provides:
- Interactive user profile input
- Real-time investment recommendations
- Portfolio optimization visualization
- Backtest results and performance metrics

### 3. Configuration

Modify `configs/default.yaml` to customize:
- Data generation parameters
- Model hyperparameters
- Backtesting settings
- Risk assessment thresholds

## Usage Examples

### Basic Portfolio Optimization

```python
from src.models.portfolio_optimizer import MeanVarianceOptimizer
from src.utils.config import ModelConfig
import pandas as pd

# Load configuration
config = ModelConfig()

# Create optimizer
optimizer = MeanVarianceOptimizer(config)

# Load market data
returns_data = pd.read_csv('assets/market_data.csv', index_col='date')

# Optimize portfolio
results = optimizer.optimize(returns_data)
print(f"Expected Return: {results['expected_return']:.2%}")
print(f"Volatility: {results['volatility']:.2%}")
print(f"Sharpe Ratio: {results['sharpe_ratio']:.3f}")
```

### Risk Assessment

```python
from src.risk.assessment import RiskAssessment
import pandas as pd

# Create risk assessor
risk_assessor = RiskAssessment(config)

# Calculate risk metrics
returns = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02])
var_95 = risk_assessor.calculate_var(returns, 0.95)
max_dd = risk_assessor.calculate_maximum_drawdown(returns)

print(f"VaR (95%): {var_95:.2%}")
print(f"Max Drawdown: {max_dd:.2%}")
```

### Backtesting

```python
from src.backtest.engine import Backtester
from src.utils.config import BacktestConfig

# Create backtester
config = BacktestConfig()
backtester = Backtester(config)

# Run backtest
results = backtester.run_backtest(market_data, strategy_weights)
print(f"Total Return: {results['total_return']:.2%}")
print(f"Sharpe Ratio: {results['finance_metrics'].sharpe_ratio:.3f}")
```

## Model Architecture

### Investment Strategy Classification

The system uses ensemble methods (Random Forest, XGBoost) to classify users into investment strategies:
- **Conservative**: Low risk, stable returns
- **Balanced**: Moderate risk, diversified approach
- **Aggressive**: High risk, growth-focused

### Portfolio Optimization

Multiple optimization strategies are implemented:

1. **Mean-Variance Optimization**: Maximizes Sharpe ratio
2. **Risk Parity**: Equal risk contribution from all assets
3. **Black-Litterman**: Incorporates market views and uncertainty

### Risk Management

Comprehensive risk assessment including:
- Value at Risk (VaR)
- Expected Shortfall
- Maximum Drawdown
- Stress Testing
- Scenario Analysis

## Evaluation Metrics

### Machine Learning Metrics
- Accuracy, Precision, Recall, F1-Score
- ROC AUC for classification performance
- Feature importance and SHAP explanations

### Financial Metrics
- Total Return, Annualized Return
- Volatility, Sharpe Ratio, Sortino Ratio
- Maximum Drawdown, Calmar Ratio
- Information Ratio, Hit Rate

## Configuration

The system uses YAML configuration files for easy customization:

```yaml
# configs/default.yaml
data:
  n_samples: 10000
  train_size: 0.7
  val_size: 0.15
  test_size: 0.15

model:
  optimization_method: "mean_variance"
  risk_free_rate: 0.02
  max_weight: 0.4

backtest:
  initial_capital: 100000.0
  transaction_cost: 0.001
  rebalance_frequency: "monthly"
```

## Testing

Run the test suite:

```bash
pytest tests/
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this system in your research, please cite:

```bibtex
@software{wealth_management_system,
  title={Wealth Management Recommendation System},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Wealth-Management-Recommendation-System}
}
```

## Support

For questions, issues, or contributions, please:
1. Check the existing issues
2. Create a new issue with detailed description
3. Follow the contribution guidelines

## Acknowledgments

- Built with modern Python data science stack
- Inspired by academic research in portfolio optimization
- Designed for educational and research purposes

---

**Remember: This system is for research and educational purposes only. It does not provide investment advice.**
# Wealth-Management-Recommendation-System
