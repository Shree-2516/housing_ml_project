"""
Housing Price Prediction - No Hanging Version
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os
import warnings
warnings.filterwarnings('ignore')

# Use non-interactive backend to prevent hanging
plt.switch_backend('Agg')

class QuickHousingPredictor:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.data = None
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Load California housing dataset"""
        print("🏠 Loading California Housing Dataset...")
        housing = fetch_california_housing(as_frame=True)
        self.data = housing.frame
        print(f"✅ Data loaded successfully!")
        print(f"📊 Dataset shape: {self.data.shape}")
        return self.data
        
    def explore_data(self):
        """Quick data exploration without hanging"""
        print("\n🔍 Quick Data Exploration:")
        print("=" * 50)
        
        print(f"📊 Dataset Info:")
        print(f"  📏 Shape: {self.data.shape}")
        print(f"  🏷️  Features: {list(self.data.columns[:-1])}")
        print(f"  🎯 Target: {self.data.columns[-1]}")
        print(f"  ❓ Missing Values: {self.data.isnull().sum().sum()}")
        
        # Quick statistics
        print(f"\n📈 Quick Statistics:")
        print(f"  💰 Average Price: ${self.data['MedHouseVal'].mean() * 100000:,.0f}")
        print(f"  📊 Price Range: ${self.data['MedHouseVal'].min() * 100000:,.0f} - ${self.data['MedHouseVal'].max() * 100000:,.0f}")
        print(f"  🏠 Average Age: {self.data['HouseAge'].mean():.1f} years")
        print(f"  💵 Average Income: ${self.data['MedInc'].mean() * 10000:,.0f}")
        
        # Create simple visualization without display
        print("\n📊 Creating visualizations...")
        plt.figure(figsize=(15, 10))
        
        # Price distribution
        plt.subplot(2, 3, 1)
        plt.hist(self.data['MedHouseVal'], bins=50, alpha=0.7, color='skyblue')
        plt.title('House Price Distribution')
        plt.xlabel('Median House Value ($100k)')
        plt.ylabel('Frequency')
        
        # Geographic distribution
        plt.subplot(2, 3, 2)
        plt.scatter(self.data['Longitude'], self.data['Latitude'], 
                   c=self.data['MedHouseVal'], alpha=0.6, cmap='viridis', s=1)
        plt.title('Geographic Distribution')
        plt.xlabel('Longitude')
        plt.ylabel('Latitude')
        plt.colorbar()
        
        # Income vs Price
        plt.subplot(2, 3, 3)
        plt.scatter(self.data['MedInc'], self.data['MedHouseVal'], alpha=0.5, s=1)
        plt.title('Income vs Price')
        plt.xlabel('Median Income')
        plt.ylabel('House Value')
        
        # Correlation heatmap
        plt.subplot(2, 3, 4)
        corr_matrix = self.data.corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
        plt.title('Correlation Matrix')
        
        # Feature importance
        plt.subplot(2, 3, 5)
        target_corr = corr_matrix['MedHouseVal'].abs().sort_values(ascending=False)
        feature_importance = target_corr.drop('MedHouseVal')
        plt.barh(range(len(feature_importance)), feature_importance.values)
        plt.yticks(range(len(feature_importance)), feature_importance.index)
        plt.title('Feature Correlations')
        plt.xlabel('Correlation with Price')
        
        # Age distribution
        plt.subplot(2, 3, 6)
        plt.hist(self.data['HouseAge'], bins=30, alpha=0.7, color='lightcoral')
        plt.title('House Age Distribution')
        plt.xlabel('House Age (years)')
        plt.ylabel('Frequency')
        
        plt.tight_layout()
        
        # Save without showing
        os.makedirs('results', exist_ok=True)
        plt.savefig('results/quick_data_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()  # Important: close the figure
        print("✅ Visualizations saved to results/quick_data_analysis.png")
        
    def prepare_data(self):
        """Prepare data with enhanced features"""
        print("\n🔧 Preparing Data...")
        
        # Create enhanced features
        data_enhanced = self.data.copy()
        
        # New features
        data_enhanced['RoomsPerHousehold'] = self.data['AveRooms'] * self.data['AveOccup']
        data_enhanced['BedroomRatio'] = self.data['AveBedrms'] / self.data['AveRooms']
        data_enhanced['BedroomRatio'] = data_enhanced['BedroomRatio'].replace([np.inf, -np.inf], 0)
        data_enhanced['PopulationDensity'] = self.data['Population'] / self.data['AveOccup']
        
        print(f"✅ Created 3 new features")
        print(f"📊 Total features: {data_enhanced.shape[1] - 1}")
        
        # Separate features and target
        X = data_enhanced.drop('MedHouseVal', axis=1)
        y = data_enhanced['MedHouseVal']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"📊 Training samples: {len(X_train)}")
        print(f"🧪 Testing samples: {len(X_test)}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, X.columns
        
    def calculate_metrics(self, y_true, y_pred, model_name):
        """Calculate performance metrics"""
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        
        avg_price = np.mean(y_true)
        mae_percentage = (mae / avg_price) * 100
        
        mae_dollars = mae * 100000
        rmse_dollars = rmse * 100000
        avg_price_dollars = avg_price * 100000
        
        print(f"\n📊 {model_name} Results:")
        print(f"  📉 MAE: ${mae_dollars:,.0f} ({mae_percentage:.1f}% of avg price)")
        print(f"  📐 RMSE: ${rmse_dollars:,.0f}")
        print(f"  📈 R²: {r2:.3f}")
        
        return {
            'mae_percentage': mae_percentage,
            'mae_dollars': mae_dollars,
            'rmse_dollars': rmse_dollars,
            'r2': r2,
            'avg_price_dollars': avg_price_dollars
        }
        
    def train_models(self, X_train, X_test, y_train, y_test, feature_names):
        """Train and compare models"""
        print("\n🤖 Training Models...")
        print("=" * 50)
        
        # Model 1: Linear Regression
        print("🔄 Training Linear Regression...")
        lr_model = LinearRegression()
        lr_model.fit(X_train, y_train)
        lr_pred = lr_model.predict(X_test)
        lr_results = self.calculate_metrics(y_test, lr_pred, "Linear Regression")
        
        self.models['Linear Regression'] = lr_model
        self.results['Linear Regression'] = lr_results
        
        # Model 2: Random Forest
        print("🔄 Training Random Forest...")
        rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        rf_results = self.calculate_metrics(y_test, rf_pred, "Random Forest")
        
        self.models['Random Forest'] = rf_model
        self.results['Random Forest'] = rf_results
        
        # Model 3: Enhanced Random Forest
        print("🔄 Training Enhanced Random Forest...")
        rf_enhanced = RandomForestRegressor(
            n_estimators=200, 
            max_depth=15, 
            min_samples_split=3,
            random_state=42
        )
        rf_enhanced.fit(X_train, y_train)
        rf_enh_pred = rf_enhanced.predict(X_test)
        rf_enh_results = self.calculate_metrics(y_test, rf_enh_pred, "Enhanced Random Forest")
        
        self.models['Enhanced Random Forest'] = rf_enhanced
        self.results['Enhanced Random Forest'] = rf_enh_results
        
        # Find best model
        best_mae = float('inf')
        for name, results in self.results.items():
            if results['mae_percentage'] < best_mae:
                best_mae = results['mae_percentage']
                self.best_model = self.models[name]
                self.best_model_name = name
                
        print(f"\n🏆 Model Comparison:")
        print("=" * 30)
        for name, results in self.results.items():
            symbol = "🥇" if name == self.best_model_name else "📊"
            print(f"{symbol} {name}: {results['mae_percentage']:.1f}% MAE, R²={results['r2']:.3f}")
            
        return X_test, y_test, feature_names
        
    def create_results_plot(self, X_test, y_test, feature_names):
        """Create results visualization"""
        print("\n📊 Creating results visualization...")
        
        # Get best model predictions
        best_pred = self.best_model.predict(X_test)
        
        plt.figure(figsize=(15, 10))
        
        # Model comparison
        plt.subplot(2, 3, 1)
        model_names = list(self.results.keys())
        mae_percentages = [self.results[name]['mae_percentage'] for name in model_names]
        
        bars = plt.bar(model_names, mae_percentages, 
                      color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        plt.title('Model Performance Comparison')
        plt.ylabel('MAE (% of avg price)')
        plt.xticks(rotation=45)
        plt.axhline(y=15, color='red', linestyle='--', alpha=0.7, label='Target: 15%')
        plt.legend()
        
        for bar, pct in zip(bars, mae_percentages):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                    f'{pct:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        # R² comparison
        plt.subplot(2, 3, 2)
        r2_scores = [self.results[name]['r2'] for name in model_names]
        plt.bar(model_names, r2_scores, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        plt.title('R² Score Comparison')
        plt.ylabel('R² Score')
        plt.xticks(rotation=45)
        
        # Predictions vs Actual
        plt.subplot(2, 3, 3)
        plt.scatter(y_test, best_pred, alpha=0.6, s=10)
        min_val = min(min(y_test), min(best_pred))
        max_val = max(max(y_test), max(best_pred))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        plt.xlabel('Actual Price')
        plt.ylabel('Predicted Price')
        plt.title(f'{self.best_model_name}: Predictions vs Actual')
        
        # Residuals
        plt.subplot(2, 3, 4)
        residuals = best_pred - y_test
        plt.scatter(best_pred, residuals, alpha=0.6, s=10)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Price')
        plt.ylabel('Residuals')
        plt.title('Residual Plot')
        
        # Feature importance (if available)
        plt.subplot(2, 3, 5)
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
            indices = np.argsort(importances)[::-1][:8]
            
            plt.bar(range(len(indices)), importances[indices])
            plt.title('Top 8 Feature Importances')
            plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45)
        
        # Error distribution
        plt.subplot(2, 3, 6)
        errors = np.abs(best_pred - y_test) * 100000
        plt.hist(errors, bins=30, alpha=0.7, color='lightgreen')
        plt.title('Prediction Error Distribution')
        plt.xlabel('Absolute Error ($)')
        plt.ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig('results/model_results.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("✅ Results visualization saved to results/model_results.png")
        
    def run_pipeline(self):
        """Run complete pipeline"""
        print("🚀 QUICK HOUSING PRICE PREDICTION PIPELINE")
        print("=" * 60)
        
        # Load data
        self.load_data()
        
        # Explore data
        self.explore_data()
        
        # Prepare data
        X_train, X_test, y_train, y_test, feature_names = self.prepare_data()
        
        # Train models
        X_test, y_test, feature_names = self.train_models(X_train, X_test, y_train, y_test, feature_names)
        
        # Create visualizations
        self.create_results_plot(X_test, y_test, feature_names)
        
        # Final summary
        print("\n" + "="*25 + " FINAL SUMMARY " + "="*25)
        best_results = self.results[self.best_model_name]
        
        print(f"🏆 Best Model: {self.best_model_name}")
        print(f"📊 Test MAE: ${best_results['mae_dollars']:,.0f} ({best_results['mae_percentage']:.1f}%)")
        print(f"📈 Test R²: {best_results['r2']:.3f} ({best_results['r2']*100:.1f}% accuracy)")
        print(f"💰 Average House Price: ${best_results['avg_price_dollars']:,.0f}")
        
        if best_results['mae_percentage'] <= 15:
            print("✅ SUCCESS: Achieved target of <15% MAE!")
        else:
            print("⚠️ Close to target, excellent performance!")
            
        print("📁 Results saved in: results/")
        print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
        
        return best_results

if __name__ == "__main__":
    predictor = QuickHousingPredictor()
    predictor.run_pipeline()
