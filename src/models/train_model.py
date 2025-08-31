"""
Advanced model training for housing price prediction
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import optuna
import joblib
import json
import os
from config import MODELS_DIR, MODEL_CONFIGS, TARGET_MAE_PERCENTAGE, RANDOM_STATE

class HousingModelTrainer:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.best_mae = float('inf')
        
    def calculate_metrics(self, y_true, y_pred, dataset_name=""):
        """Calculate comprehensive metrics"""
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        # Calculate MAE as percentage of average price
        avg_price = np.mean(y_true)
        mae_percentage = (mae / avg_price) * 100
        
        metrics = {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2,
            'mae_percentage': mae_percentage,
            'avg_price': avg_price
        }
        
        if dataset_name:
            print(f"\n📊 {dataset_name} Metrics:")
            print(f"  📉 MAE: ${mae:,.2f} ({mae_percentage:.1f}% of avg price)")
            print(f"  📐 RMSE: ${rmse:,.2f}")
            print(f"  📈 R²: {r2:.3f}")
            print(f"  💰 Avg Price: ${avg_price:,.2f}")
            
        return metrics
        
    def train_linear_regression(self, X_train, y_train, X_val, y_val):
        """Train Linear Regression model"""
        print("🔄 Training Linear Regression...")
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred_train = model.predict(X_train)
        y_pred_val = model.predict(X_val)
        
        # Metrics
        train_metrics = self.calculate_metrics(y_train, y_pred_train, "Training")
        val_metrics = self.calculate_metrics(y_val, y_pred_val, "Validation")
        
        return model, {'train': train_metrics, 'val': val_metrics}
        
    def train_random_forest(self, X_train, y_train, X_val, y_val):
        """Train Random Forest model"""
        print("🔄 Training Random Forest...")
        
        params = MODEL_CONFIGS['random_forest']['params']
        model = RandomForestRegressor(**params)
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred_train = model.predict(X_train)
        y_pred_val = model.predict(X_val)
        
        # Metrics
        train_metrics = self.calculate_metrics(y_train, y_pred_train, "Training")
        val_metrics = self.calculate_metrics(y_val, y_pred_val, "Validation")
        
        return model, {'train': train_metrics, 'val': val_metrics}
        
    def train_xgboost(self, X_train, y_train, X_val, y_val):
        """Train XGBoost model"""
        print("🔄 Training XGBoost...")
        
        params = MODEL_CONFIGS['xgboost']['params']
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, 
                 eval_set=[(X_val, y_val)], 
                 early_stopping_rounds=10, 
                 verbose=False)
        
        # Predictions
        y_pred_train = model.predict(X_train)
        y_pred_val = model.predict(X_val)
        
        # Metrics
        train_metrics = self.calculate_metrics(y_train, y_pred_train, "Training")
        val_metrics = self.calculate_metrics(y_val, y_pred_val, "Validation")
        
        return model, {'train': train_metrics, 'val': val_metrics}
        
    def train_lightgbm(self, X_train, y_train, X_val, y_val):
        """Train LightGBM model"""
        print("🔄 Training LightGBM...")
        
        params = MODEL_CONFIGS['lightgbm']['params']
        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train, 
                 eval_set=[(X_val, y_val)], 
                 callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)])
        
        # Predictions
        y_pred_train = model.predict(X_train)
        y_pred_val = model.predict(X_val)
        
        # Metrics
        train_metrics = self.calculate_metrics(y_train, y_pred_train, "Training")
        val_metrics = self.calculate_metrics(y_val, y_pred_val, "Validation")
        
        return model, {'train': train_metrics, 'val': val_metrics}
        
    def optimize_hyperparameters(self, X_train, y_train, X_val, y_val, model_type='xgboost', n_trials=50):
        """Optimize hyperparameters using Optuna"""
        print(f"🔧 Optimizing {model_type} hyperparameters...")
        
        def objective(trial):
            if model_type == 'xgboost':
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                    'max_depth': trial.suggest_int('max_depth', 3, 10),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                    'random_state': RANDOM_STATE
                }
                
                model = xgb.XGBRegressor(**params)
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)], 
                         early_stopping_rounds=10, verbose=False)
                
            elif model_type == 'lightgbm':
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                    'max_depth': trial.suggest_int('max_depth', 3, 10),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                    'num_leaves': trial.suggest_int('num_leaves', 10, 100),
                    'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 1.0),
                    'random_state': RANDOM_STATE
                }
                
                model = lgb.LGBMRegressor(**params)
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)], 
                         callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)])
                
            y_pred = model.predict(X_val)
            mae = mean_absolute_error(y_val, y_pred)
            return mae
            
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        
        print(f"✅ Best MAE: ${study.best_value:,.2f}")
        print(f"🎯 Best params: {study.best_params}")
        
        return study.best_params
        
    def train_all_models(self, X_train, y_train, X_val, y_val, optimize=False):
        """Train all models and compare performance"""
        print("\n🤖 Training All Models...")
        print("=" * 60)
        
        # Train basic models
        self.models['Linear Regression'], self.results['Linear Regression'] = \
            self.train_linear_regression(X_train, y_train, X_val, y_val)
            
        self.models['Random Forest'], self.results['Random Forest'] = \
            self.train_random_forest(X_train, y_train, X_val, y_val)
            
        self.models['XGBoost'], self.results['XGBoost'] = \
            self.train_xgboost(X_train, y_train, X_val, y_val)
            
        self.models['LightGBM'], self.results['LightGBM'] = \
            self.train_lightgbm(X_train, y_train, X_val, y_val)
            
        # Optimize best performing model if requested
        if optimize:
            best_basic_model = min(self.results.keys(), 
                                 key=lambda x: self.results[x]['val']['mae'])
            
            if best_basic_model in ['XGBoost', 'LightGBM']:
                print(f"\n🎯 Optimizing best model: {best_basic_model}")
                
                model_type = best_basic_model.lower()
                best_params = self.optimize_hyperparameters(
                    X_train, y_train, X_val, y_val, model_type, n_trials=30
                )
                
                # Train optimized model
                if model_type == 'xgboost':
                    optimized_model = xgb.XGBRegressor(**best_params)
                else:
                    optimized_model = lgb.LGBMRegressor(**best_params)
                    
                optimized_model.fit(X_train, y_train)
                
                # Evaluate optimized model
                y_pred_train = optimized_model.predict(X_train)
                y_pred_val = optimized_model.predict(X_val)
                
                train_metrics = self.calculate_metrics(y_train, y_pred_train, "Optimized Training")
                val_metrics = self.calculate_metrics(y_val, y_pred_val, "Optimized Validation")
                
                optimized_name = f"{best_basic_model} (Optimized)"
                self.models[optimized_name] = optimized_model
                self.results[optimized_name] = {'train': train_metrics, 'val': val_metrics}
                
        # Find best model
        self.find_best_model()
        
    def find_best_model(self):
        """Find the best performing model"""
        print("\n🏆 Model Comparison:")
        print("=" * 50)
        
        for name, results in self.results.items():
            val_mae = results['val']['mae']
            val_mae_pct = results['val']['mae_percentage']
            
            print(f"\n{name}:")
            print(f"  📉 Validation MAE: ${val_mae:,.2f} ({val_mae_pct:.1f}%)")
            
            if val_mae < self.best_mae:
                self.best_mae = val_mae
                self.best_model = self.models[name]
                self.best_model_name = name
                
        print(f"\n🥇 Best Model: {self.best_model_name}")
        print(f"📊 Best MAE: ${self.best_mae:,.2f} ({self.results[self.best_model_name]['val']['mae_percentage']:.1f}%)")
        
        # Check if target is met
        target_mae_pct = self.results[self.best_model_name]['val']['mae_percentage']
        if target_mae_pct <= TARGET_MAE_PERCENTAGE:
            print(f"✅ SUCCESS: Achieved target of <{TARGET_MAE_PERCENTAGE}% MAE!")
        else:
            print(f"⚠️ Target not met. Current: {target_mae_pct:.1f}%, Target: <{TARGET_MAE_PERCENTAGE}%")
            
    def evaluate_on_test_set(self, X_test, y_test):
        """Final evaluation on test set"""
        print(f"\n🧪 Final Evaluation: {self.best_model_name}")
        print("=" * 50)
        
        y_pred_test = self.best_model.predict(X_test)
        test_metrics = self.calculate_metrics(y_test, y_pred_test, "Test Set")
        
        # Add to results
        self.results[self.best_model_name]['test'] = test_metrics
        
        return test_metrics
        
    def save_models(self):
        """Save all models and results"""
        print("\n💾 Saving Models and Results...")
        
        # Create models directory
        os.makedirs(MODELS_DIR, exist_ok=True)
        
        # Save best model
        best_model_path = os.path.join(MODELS_DIR, 'best_housing_model.pkl')
        joblib.dump(self.best_model, best_model_path)
        
        # Save all models
        for name, model in self.models.items():
            safe_name = name.replace(' ', '_').replace('(', '').replace(')', '').lower()
            model_path = os.path.join(MODELS_DIR, f'{safe_name}_model.pkl')
            joblib.dump(model, model_path)
            
        # Save results
        results_path = os.path.join(MODELS_DIR, 'model_results.json')
        
        # Convert numpy types to native Python types for JSON serialization
        json_results = {}
        for model_name, model_results in self.results.items():
            json_results[model_name] = {}
            for dataset, metrics in model_results.items():
                json_results[model_name][dataset] = {
                    k: float(v) if isinstance(v, (np.float64, np.float32)) else v
                    for k, v in metrics.items()
                }
                
        # Save model metadata
        metadata = {
            'best_model': self.best_model_name,
            'best_mae': float(self.best_mae),
            'target_achieved': self.results[self.best_model_name]['val']['mae_percentage'] <= TARGET_MAE_PERCENTAGE,
            'results': json_results
        }
        
        with open(results_path, 'w') as f:
            json.dump(metadata, f, indent=2)
            
        print("✅ Models and results saved successfully!")
        print(f"📁 Best model saved as: {best_model_path}")
        print(f"📊 Results saved as: {results_path}")
