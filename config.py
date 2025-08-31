"""
Configuration settings for housing price prediction project
"""
import os

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
REPORTS_DIR = os.path.join(PROJECT_ROOT, 'reports')
FIGURES_DIR = os.path.join(REPORTS_DIR, 'figures')

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2

# Target accuracy
TARGET_MAE_PERCENTAGE = 15  # Mean Absolute Error should be < 15% of average price

# Data URL (we'll use Boston Housing dataset enhanced with California Housing)
CALIFORNIA_HOUSING_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"

# Model configurations
MODEL_CONFIGS = {
    'linear_regression': {
        'name': 'Linear Regression',
        'params': {}
    },
    'random_forest': {
        'name': 'Random Forest',
        'params': {
            'n_estimators': 100,
            'max_depth': 10,
            'random_state': RANDOM_STATE
        }
    },
    'xgboost': {
        'name': 'XGBoost',
        'params': {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'random_state': RANDOM_STATE
        }
    },
    'lightgbm': {
        'name': 'LightGBM',
        'params': {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'random_state': RANDOM_STATE
        }
    }
}
