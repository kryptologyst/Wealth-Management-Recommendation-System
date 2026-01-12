"""Main application for Wealth Management Recommendation System."""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any
import argparse

from src.utils import set_random_seeds, setup_logging, get_default_config
from src.data.generator import generate_synthetic_dataset
from src.models.portfolio_optimizer import WealthManagementModel
from src.models.evaluation import ModelEvaluator
from src.backtest.engine import Backtester


def main():
    """Main application entry point."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Wealth Management Recommendation System')
    parser.add_argument('--config', type=str, help='Configuration file path')
    parser.add_argument('--log-level', type=str, default='INFO', help='Logging level')
    parser.add_argument('--output-dir', type=str, default='assets', help='Output directory')
    args = parser.parse_args()
    
    # Load configuration
    config = get_default_config()
    if args.config:
        config = config.from_yaml(args.config)
    
    # Setup logging
    logger = setup_logging(args.log_level)
    logger.info("Starting Wealth Management Recommendation System")
    
    # Set random seeds for reproducibility
    set_random_seeds(config.system.random_seed)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    try:
        # Generate synthetic dataset
        logger.info("Generating synthetic dataset...")
        datasets = generate_synthetic_dataset(config.data)
        
        # Save datasets
        for name, data in datasets.items():
            if isinstance(data, pd.DataFrame):
                data.to_csv(output_dir / f"{name}.csv", index=False)
        
        logger.info(f"Generated {len(datasets)} datasets")
        
        # Prepare training data
        train_data = datasets['train_data']
        val_data = datasets['val_data']
        test_data = datasets['test_data']
        
        # Feature columns
        feature_columns = [
            'age_normalized', 'income_normalized', 'net_worth_normalized',
            'risk_tolerance_encoded', 'horizon_encoded', 'experience_encoded',
            'risk_capacity', 'investment_capacity', 'risk_adjusted_capacity',
            'investment_ratio'
        ]
        
        X_train = train_data[feature_columns]
        y_train = train_data['investment_strategy']
        X_val = val_data[feature_columns]
        y_val = val_data['investment_strategy']
        X_test = test_data[feature_columns]
        y_test = test_data['investment_strategy']
        
        # Train model
        logger.info("Training wealth management model...")
        model = WealthManagementModel(config.model)
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        
        # Evaluate ML performance
        logger.info("Evaluating model performance...")
        evaluator = ModelEvaluator()
        ml_metrics = evaluator.evaluate_ml_performance(y_test, y_pred, y_proba)
        
        # Print ML metrics
        logger.info(f"Accuracy: {ml_metrics.accuracy:.4f}")
        logger.info(f"Precision: {ml_metrics.precision:.4f}")
        logger.info(f"Recall: {ml_metrics.recall:.4f}")
        logger.info(f"F1-Score: {ml_metrics.f1_score:.4f}")
        logger.info(f"ROC AUC: {ml_metrics.roc_auc:.4f}")
        
        # Portfolio optimization
        logger.info("Running portfolio optimization...")
        market_data = datasets['market_data']
        
        # Create returns matrix
        returns_data = market_data.pivot(index='date', columns='symbol', values='returns')
        returns_data = returns_data.dropna()
        
        # Optimize portfolio
        portfolio_results = model.optimize_portfolio(returns_data)
        
        logger.info(f"Portfolio Expected Return: {portfolio_results['expected_return']:.4f}")
        logger.info(f"Portfolio Volatility: {portfolio_results['volatility']:.4f}")
        logger.info(f"Portfolio Sharpe Ratio: {portfolio_results['sharpe_ratio']:.4f}")
        
        # Backtesting
        logger.info("Running backtest...")
        backtester = Backtester(config.backtest)
        
        # Create strategy weights (simplified - equal weight for demo)
        strategy_weights = pd.DataFrame(
            index=returns_data.index,
            columns=returns_data.columns,
            data=1.0 / len(returns_data.columns)
        )
        
        backtest_results = backtester.run_backtest(market_data, strategy_weights)
        
        # Print backtest results
        finance_metrics = backtest_results['finance_metrics']
        logger.info(f"Total Return: {backtest_results['total_return']:.2%}")
        logger.info(f"Annualized Return: {finance_metrics.annualized_return:.2%}")
        logger.info(f"Volatility: {finance_metrics.volatility:.2%}")
        logger.info(f"Sharpe Ratio: {finance_metrics.sharpe_ratio:.3f}")
        logger.info(f"Max Drawdown: {finance_metrics.max_drawdown:.2%}")
        
        # Save results
        logger.info("Saving results...")
        
        # Save model
        import pickle
        with open(output_dir / 'model.pkl', 'wb') as f:
            pickle.dump(model, f)
        
        # Save predictions
        predictions_df = pd.DataFrame({
            'actual': y_test,
            'predicted': y_pred,
            'probability': y_proba.max(axis=1)
        })
        predictions_df.to_csv(output_dir / 'predictions.csv', index=False)
        
        # Save portfolio weights
        weights_df = pd.DataFrame({
            'asset': portfolio_results['assets'],
            'weight': portfolio_results['weights']
        })
        weights_df.to_csv(output_dir / 'portfolio_weights.csv', index=False)
        
        # Save performance summary
        performance_summary = evaluator.create_performance_summary(ml_metrics, finance_metrics)
        performance_summary.to_csv(output_dir / 'performance_summary.csv', index=False)
        
        # Save backtest report
        backtest_report = backtester.generate_performance_report(backtest_results)
        backtest_report.to_csv(output_dir / 'backtest_report.csv', index=False)
        
        logger.info("Analysis completed successfully!")
        logger.info(f"Results saved to {output_dir}")
        
    except Exception as e:
        logger.error(f"Error during execution: {e}")
        raise


if __name__ == "__main__":
    main()
