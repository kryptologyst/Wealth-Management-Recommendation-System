"""Streamlit demo for Wealth Management Recommendation System."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import logging
from pathlib import Path
import pickle

from src.utils import get_default_config, set_random_seeds
from src.data.generator import generate_synthetic_dataset
from src.models.portfolio_optimizer import WealthManagementModel
from src.models.evaluation import ModelEvaluator
from src.backtest.engine import Backtester


# Page configuration
st.set_page_config(
    page_title="Wealth Management Recommendation System",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .disclaimer {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 1rem;
        margin-bottom: 2rem;
        color: #856404;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 5px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="disclaimer">
    <strong>⚠️ DISCLAIMER:</strong> This is a research and educational demonstration only. 
    This system is NOT providing investment advice. All results are hypothetical and 
    may not reflect actual market conditions. Past performance does not guarantee 
    future results. Please consult with qualified financial advisors before making 
    any investment decisions.
</div>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">💰 Wealth Management Recommendation System</h1>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Configuration")

# User input form
st.sidebar.header("User Profile")
age = st.sidebar.slider("Age", 18, 80, 35)
income = st.sidebar.number_input("Annual Income ($)", 20000, 1000000, 75000)
net_worth = st.sidebar.number_input("Net Worth ($)", 1000, 10000000, 200000)
risk_tolerance = st.sidebar.selectbox("Risk Tolerance", ["Low", "Medium", "High"])
investment_horizon = st.sidebar.selectbox("Investment Horizon", ["Short", "Medium", "Long"])
experience_level = st.sidebar.selectbox("Experience Level", ["Beginner", "Intermediate", "Advanced"])

# Model configuration
st.sidebar.header("Model Settings")
optimization_method = st.sidebar.selectbox(
    "Optimization Method", 
    ["mean_variance", "risk_parity", "black_litterman"]
)
risk_free_rate = st.sidebar.slider("Risk-Free Rate (%)", 0.0, 10.0, 2.0) / 100
max_weight = st.sidebar.slider("Maximum Asset Weight", 0.1, 1.0, 0.4)

# Backtest configuration
st.sidebar.header("Backtest Settings")
initial_capital = st.sidebar.number_input("Initial Capital ($)", 10000, 1000000, 100000)
rebalance_frequency = st.sidebar.selectbox("Rebalance Frequency", ["daily", "weekly", "monthly", "quarterly"])
transaction_cost = st.sidebar.slider("Transaction Cost (%)", 0.0, 1.0, 0.1) / 100

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'datasets' not in st.session_state:
    st.session_state.datasets = None
if 'results' not in st.session_state:
    st.session_state.results = None

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["📊 Analysis", "🎯 Recommendations", "📈 Backtest", "📋 Reports"])

with tab1:
    st.header("Portfolio Analysis")
    
    if st.button("Generate Analysis", type="primary"):
        with st.spinner("Generating synthetic data and training model..."):
            # Set up configuration
            config = get_default_config()
            config.model.optimization_method = optimization_method
            config.model.risk_free_rate = risk_free_rate
            config.model.max_weight = max_weight
            config.backtest.initial_capital = initial_capital
            config.backtest.rebalance_frequency = rebalance_frequency
            config.backtest.transaction_cost = transaction_cost
            
            # Set random seeds
            set_random_seeds(42)
            
            # Generate data
            datasets = generate_synthetic_dataset(config.data)
            st.session_state.datasets = datasets
            
            # Train model
            train_data = datasets['train_data']
            feature_columns = [
                'age_normalized', 'income_normalized', 'net_worth_normalized',
                'risk_tolerance_encoded', 'horizon_encoded', 'experience_encoded',
                'risk_capacity', 'investment_capacity', 'risk_adjusted_capacity',
                'investment_ratio'
            ]
            
            X_train = train_data[feature_columns]
            y_train = train_data['investment_strategy']
            
            model = WealthManagementModel(config.model)
            model.fit(X_train, y_train)
            st.session_state.model = model
            
            st.success("Analysis completed successfully!")
    
    if st.session_state.datasets is not None:
        # Display dataset statistics
        st.subheader("Dataset Statistics")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Users", len(st.session_state.datasets['user_profiles']))
            st.metric("Training Samples", len(st.session_state.datasets['train_data']))
        
        with col2:
            st.metric("Assets", len(st.session_state.datasets['market_data']['symbol'].unique()))
            st.metric("Market Data Points", len(st.session_state.datasets['market_data']))
        
        with col3:
            # Risk tolerance distribution
            risk_dist = st.session_state.datasets['user_profiles']['risk_tolerance'].value_counts()
            st.metric("Most Common Risk Profile", risk_dist.index[0])
        
        # Visualizations
        st.subheader("Data Visualizations")
        
        # Age distribution
        fig_age = px.histogram(
            st.session_state.datasets['user_profiles'], 
            x='age', 
            title="Age Distribution",
            nbins=20
        )
        st.plotly_chart(fig_age, use_container_width=True)
        
        # Income vs Net Worth
        fig_scatter = px.scatter(
            st.session_state.datasets['user_profiles'],
            x='income',
            y='net_worth',
            color='risk_tolerance',
            title="Income vs Net Worth by Risk Tolerance"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

with tab2:
    st.header("Investment Recommendations")
    
    if st.session_state.model is not None:
        # Create user profile
        user_profile = pd.DataFrame({
            'age': [age],
            'income': [income],
            'net_worth': [net_worth],
            'risk_tolerance': [risk_tolerance],
            'investment_horizon': [investment_horizon],
            'experience_level': [experience_level]
        })
        
        # Calculate derived features
        user_profile['age_normalized'] = (user_profile['age'] - 45) / 15
        user_profile['income_normalized'] = (user_profile['income'] - 75000) / 50000
        user_profile['net_worth_normalized'] = (user_profile['net_worth'] - 200000) / 200000
        
        # Risk tolerance mapping
        risk_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
        horizon_mapping = {'Short': 0, 'Medium': 1, 'Long': 2}
        experience_mapping = {'Beginner': 0, 'Intermediate': 1, 'Advanced': 2}
        
        user_profile['risk_tolerance_encoded'] = user_profile['risk_tolerance'].map(risk_mapping)
        user_profile['horizon_encoded'] = user_profile['investment_horizon'].map(horizon_mapping)
        user_profile['experience_encoded'] = user_profile['experience_level'].map(experience_mapping)
        
        # Calculate risk capacity and investment capacity
        risk_capacity = min(user_profile['net_worth'].iloc[0] / user_profile['income'].iloc[0] * 0.1, 1.0)
        investment_capacity = user_profile['net_worth'].iloc[0] * 0.8
        
        user_profile['risk_capacity'] = risk_capacity
        user_profile['investment_capacity'] = investment_capacity
        user_profile['risk_adjusted_capacity'] = risk_capacity * user_profile['risk_tolerance_encoded'].iloc[0]
        user_profile['investment_ratio'] = investment_capacity / user_profile['income'].iloc[0]
        
        # Make prediction
        feature_columns = [
            'age_normalized', 'income_normalized', 'net_worth_normalized',
            'risk_tolerance_encoded', 'horizon_encoded', 'experience_encoded',
            'risk_capacity', 'investment_capacity', 'risk_adjusted_capacity',
            'investment_ratio'
        ]
        
        X_user = user_profile[feature_columns]
        prediction = st.session_state.model.predict(X_user)[0]
        probabilities = st.session_state.model.predict_proba(X_user)[0]
        
        # Display recommendation
        st.subheader("Recommended Investment Strategy")
        
        strategy_names = ['Conservative', 'Balanced', 'Aggressive']
        strategy_colors = ['green', 'orange', 'red']
        
        recommended_strategy = strategy_names[prediction]
        recommended_color = strategy_colors[prediction]
        
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: {recommended_color};">{recommended_strategy}</h3>
            <p>Based on your profile, we recommend a <strong>{recommended_strategy}</strong> investment strategy.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Strategy probabilities
        st.subheader("Strategy Probabilities")
        prob_df = pd.DataFrame({
            'Strategy': strategy_names,
            'Probability': probabilities
        })
        
        fig_prob = px.bar(
            prob_df, 
            x='Strategy', 
            y='Probability',
            title="Investment Strategy Probabilities",
            color='Strategy',
            color_discrete_map={
                'Conservative': 'green',
                'Balanced': 'orange', 
                'Aggressive': 'red'
            }
        )
        st.plotly_chart(fig_prob, use_container_width=True)
        
        # Portfolio optimization
        if st.session_state.datasets is not None:
            st.subheader("Optimal Portfolio Allocation")
            
            market_data = st.session_state.datasets['market_data']
            returns_data = market_data.pivot(index='date', columns='symbol', values='returns')
            returns_data = returns_data.dropna()
            
            portfolio_results = st.session_state.model.optimize_portfolio(returns_data)
            
            # Display portfolio weights
            weights_df = pd.DataFrame({
                'Asset': portfolio_results['assets'],
                'Weight': portfolio_results['weights']
            })
            weights_df = weights_df.sort_values('Weight', ascending=False)
            
            fig_weights = px.pie(
                weights_df,
                values='Weight',
                names='Asset',
                title="Optimal Portfolio Allocation"
            )
            st.plotly_chart(fig_weights, use_container_width=True)
            
            # Portfolio metrics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Expected Return", f"{portfolio_results['expected_return']:.2%}")
            with col2:
                st.metric("Volatility", f"{portfolio_results['volatility']:.2%}")
            with col3:
                st.metric("Sharpe Ratio", f"{portfolio_results['sharpe_ratio']:.3f}")

with tab3:
    st.header("Backtest Results")
    
    if st.session_state.datasets is not None and st.session_state.model is not None:
        if st.button("Run Backtest", type="primary"):
            with st.spinner("Running backtest..."):
                # Set up backtest
                config = get_default_config()
                config.backtest.initial_capital = initial_capital
                config.backtest.rebalance_frequency = rebalance_frequency
                config.backtest.transaction_cost = transaction_cost
                
                backtester = Backtester(config.backtest)
                
                # Create strategy weights
                market_data = st.session_state.datasets['market_data']
                returns_data = market_data.pivot(index='date', columns='symbol', values='returns')
                returns_data = returns_data.dropna()
                
                # Equal weight strategy for demo
                strategy_weights = pd.DataFrame(
                    index=returns_data.index,
                    columns=returns_data.columns,
                    data=1.0 / len(returns_data.columns)
                )
                
                # Run backtest
                backtest_results = backtester.run_backtest(market_data, strategy_weights)
                st.session_state.results = backtest_results
                
                st.success("Backtest completed successfully!")
        
        if st.session_state.results is not None:
            results = st.session_state.results
            
            # Performance metrics
            st.subheader("Performance Metrics")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Return", f"{results['total_return']:.2%}")
                st.metric("Final Value", f"${results['final_value']:,.0f}")
            
            with col2:
                fm = results['finance_metrics']
                st.metric("Annualized Return", f"{fm.annualized_return:.2%}")
                st.metric("Volatility", f"{fm.volatility:.2%}")
            
            with col3:
                st.metric("Sharpe Ratio", f"{fm.sharpe_ratio:.3f}")
                st.metric("Max Drawdown", f"{fm.max_drawdown:.2%}")
            
            with col4:
                st.metric("Calmar Ratio", f"{fm.calmar_ratio:.3f}")
                st.metric("Hit Rate", f"{fm.hit_rate:.2%}")
            
            # Equity curve
            st.subheader("Portfolio Performance")
            
            portfolio_values = results['portfolio_values']
            benchmark_values = results.get('benchmark_values', None)
            
            fig_equity = go.Figure()
            
            fig_equity.add_trace(go.Scatter(
                x=portfolio_values.index,
                y=portfolio_values.values,
                mode='lines',
                name='Portfolio',
                line=dict(color='blue', width=2)
            ))
            
            if benchmark_values is not None:
                fig_equity.add_trace(go.Scatter(
                    x=benchmark_values.index,
                    y=benchmark_values.values,
                    mode='lines',
                    name='Benchmark',
                    line=dict(color='red', width=2, dash='dash')
                ))
            
            fig_equity.update_layout(
                title="Portfolio Value Over Time",
                xaxis_title="Date",
                yaxis_title="Portfolio Value ($)",
                hovermode='x unified'
            )
            
            st.plotly_chart(fig_equity, use_container_width=True)
            
            # Drawdown chart
            st.subheader("Drawdown Analysis")
            
            cumulative_returns = (1 + results['portfolio_returns']).cumprod()
            running_max = cumulative_returns.expanding().max()
            drawdowns = (cumulative_returns - running_max) / running_max
            
            fig_drawdown = go.Figure()
            fig_drawdown.add_trace(go.Scatter(
                x=drawdowns.index,
                y=drawdowns.values,
                mode='lines',
                name='Drawdown',
                fill='tonexty',
                line=dict(color='red')
            ))
            
            fig_drawdown.update_layout(
                title="Portfolio Drawdown",
                xaxis_title="Date",
                yaxis_title="Drawdown",
                yaxis=dict(tickformat='.1%')
            )
            
            st.plotly_chart(fig_drawdown, use_container_width=True)

with tab4:
    st.header("Detailed Reports")
    
    if st.session_state.results is not None:
        results = st.session_state.results
        
        # Performance summary
        st.subheader("Performance Summary")
        
        evaluator = ModelEvaluator()
        backtester = Backtester(get_default_config().backtest)
        
        performance_summary = evaluator.create_performance_summary(
            results.get('ml_metrics', None),
            results['finance_metrics']
        )
        
        st.dataframe(performance_summary, use_container_width=True)
        
        # Backtest report
        st.subheader("Backtest Report")
        
        backtest_report = backtester.generate_performance_report(results)
        st.dataframe(backtest_report, use_container_width=True)
        
        # Trade analysis
        if 'trades' in results and len(results['trades']) > 0:
            st.subheader("Trade Analysis")
            
            trades_df = pd.DataFrame([
                {
                    'Timestamp': trade.timestamp,
                    'Symbol': trade.symbol,
                    'Action': trade.action,
                    'Quantity': trade.quantity,
                    'Price': trade.price,
                    'Value': trade.value,
                    'Commission': trade.commission
                }
                for trade in results['trades']
            ])
            
            st.dataframe(trades_df, use_container_width=True)
            
            # Trade statistics
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Total Trades", len(results['trades']))
                st.metric("Buy Trades", len([t for t in results['trades'] if t.action == 'buy']))
            
            with col2:
                st.metric("Sell Trades", len([t for t in results['trades'] if t.action == 'sell']))
                st.metric("Total Transaction Costs", f"${backtester.calculate_transaction_costs(results['trades']):,.2f}")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.8rem;">
    <p>Wealth Management Recommendation System - Research & Educational Use Only</p>
    <p>⚠️ This system is NOT providing investment advice. Consult qualified financial advisors.</p>
</div>
""", unsafe_allow_html=True)
