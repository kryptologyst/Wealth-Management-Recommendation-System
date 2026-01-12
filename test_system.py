#!/usr/bin/env python3
"""Simple test script for the Wealth Management Recommendation System."""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_imports():
    """Test that all modules can be imported."""
    try:
        from src.utils import get_default_config, set_random_seeds
        from src.data.generator import generate_synthetic_dataset
        from src.models.portfolio_optimizer import WealthManagementModel
        from src.models.evaluation import ModelEvaluator
        from src.backtest.engine import Backtester
        from src.risk.assessment import RiskAssessment
        
        print("✅ All imports successful!")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_basic_functionality():
    """Test basic functionality."""
    try:
        from src.utils import get_default_config, set_random_seeds
        from src.data.generator import generate_synthetic_dataset
        
        # Test configuration
        config = get_default_config()
        print(f"✅ Configuration loaded: {config.data.n_samples} samples")
        
        # Test random seeds
        set_random_seeds(42)
        print("✅ Random seeds set")
        
        # Test data generation (small sample)
        config.data.n_samples = 100  # Small sample for testing
        datasets = generate_synthetic_dataset(config)
        print(f"✅ Data generated: {len(datasets)} datasets")
        
        return True
    except Exception as e:
        print(f"❌ Functionality test error: {e}")
        return False

def main():
    """Run basic tests."""
    print("🧪 Testing Wealth Management Recommendation System")
    print("=" * 50)
    
    # Test imports
    if not test_imports():
        print("❌ Import tests failed")
        return False
    
    # Test basic functionality
    if not test_basic_functionality():
        print("❌ Functionality tests failed")
        return False
    
    print("\n🎉 All tests passed! System is ready to use.")
    print("\nNext steps:")
    print("1. Run: python src/main.py")
    print("2. Launch demo: streamlit run demo/app.py")
    print("3. Check README.md for detailed usage instructions")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
