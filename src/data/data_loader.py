"""
Data loading utilities for housing price prediction
"""
import pandas as pd
import numpy as np
import requests
import os
from config import RAW_DATA_DIR, CALIFORNIA_HOUSING_URL

class HousingDataLoader:
    def __init__(self):
        self.data = None
        self.raw_data_path = os.path.join(RAW_DATA_DIR, 'housing.csv')
        
    def download_data(self):
        """Download California housing dataset"""
        print("🏠 Downloading California Housing Dataset...")
        
        # Create directory if it doesn't exist
        os.makedirs(RAW_DATA_DIR, exist_ok=True)
        
        try:
            # Download the data
            response = requests.get(CALIFORNIA_HOUSING_URL)
            response.raise_for_status()
            
            # Save to file
            with open(self.raw_data_path, 'wb') as f:
                f.write(response.content)
                
            print(f"✅ Data downloaded successfully to {self.raw_data_path}")
            
        except Exception as e:
            print(f"❌ Error downloading data: {e}")
            # Fallback to sklearn dataset
            print("📦 Using sklearn California housing dataset as fallback...")
            self._load_sklearn_housing()
            
    def _load_sklearn_housing(self):
        """Fallback: Load housing data from sklearn"""
        from sklearn.datasets import fetch_california_housing
        
        housing = fetch_california_housing(as_frame=True)
        self.data = housing.frame
        
        # Save to CSV for consistency
        self.data.to_csv(self.raw_data_path, index=False)
        print(f"✅ Fallback data saved to {self.raw_data_path}")
        
    def load_data(self):
        """Load housing data from file or download if not exists"""
        if not os.path.exists(self.raw_data_path):
            self.download_data()
            
        if os.path.exists(self.raw_data_path):
            self.data = pd.read_csv(self.raw_data_path)
        else:
            self._load_sklearn_housing()
            
        print(f"📊 Loaded dataset with shape: {self.data.shape}")
        return self.data
        
    def get_data_info(self):
        """Get basic information about the dataset"""
        if self.data is None:
            print("❌ No data loaded. Please run load_data() first.")
            return
            
        print("\n🔍 Dataset Information:")
        print("=" * 50)
        print(f"📏 Shape: {self.data.shape}")
        print(f"🏷️  Columns: {list(self.data.columns)}")
        print(f"💰 Target: Usually 'median_house_value' or similar")
        
        print("\n📈 Data Types:")
        print(self.data.dtypes)
        
        print("\n📋 First 5 rows:")
        print(self.data.head())
        
        print("\n🔢 Statistical Summary:")
        print(self.data.describe())
        
        print("\n❓ Missing Values:")
        missing_values = self.data.isnull().sum()
        print(missing_values[missing_values > 0])
        
        return {
            'shape': self.data.shape,
            'columns': list(self.data.columns),
            'missing_values': missing_values.sum(),
            'data_types': dict(self.data.dtypes)
        }
