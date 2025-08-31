"""
Data preprocessing for housing price prediction
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import os
from config import PROCESSED_DATA_DIR, RANDOM_STATE, TEST_SIZE, VALIDATION_SIZE

class HousingPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.imputer = SimpleImputer(strategy='median')
        self.feature_names = None
        self.target_name = None
        
    def identify_target(self, data):
        """Automatically identify the target variable (house prices)"""
        possible_targets = [
            'median_house_value', 'house_value', 'price', 
            'median_home_value', 'target', 'SalePrice'
        ]
        
        for target in possible_targets:
            if target in data.columns:
                self.target_name = target
                print(f"🎯 Target variable identified: {target}")
                return target
                
        # If no obvious target, assume last column
        self.target_name = data.columns[-1]
        print(f"🎯 Assuming target variable: {self.target_name}")
        return self.target_name
        
    def create_features(self, data):
        """Create additional features from existing ones"""
        print("🔧 Creating additional features...")
        
        # Make a copy to avoid modifying original data
        data_enhanced = data.copy()
        
        # Common housing features to create
        if 'longitude' in data.columns and 'latitude' in data.columns:
            # Distance from city center (San Francisco: 37.7749, -122.4194)
            data_enhanced['distance_to_sf'] = np.sqrt(
                (data['latitude'] - 37.7749)**2 + (data['longitude'] + 122.4194)**2
            )
            
        if 'total_rooms' in data.columns and 'households' in data.columns:
            # Rooms per household
            data_enhanced['rooms_per_household'] = (
                data['total_rooms'] / data['households']
            ).replace([np.inf, -np.inf], np.nan)
            
        if 'total_bedrooms' in data.columns and 'households' in data.columns:
            # Bedrooms per household
            data_enhanced['bedrooms_per_household'] = (
                data['total_bedrooms'] / data['households']
            ).replace([np.inf, -np.inf], np.nan)
            
        if 'population' in data.columns and 'households' in data.columns:
            # Population per household
            data_enhanced['population_per_household'] = (
                data['population'] / data['households']
            ).replace([np.inf, -np.inf], np.nan)
            
        # Income categories (if median_income exists)
        if 'median_income' in data.columns:
            data_enhanced['income_category'] = pd.cut(
                data['median_income'],
                bins=[0, 1.5, 3.0, 4.5, 6.0, np.inf],
                labels=['very_low', 'low', 'medium', 'high', 'very_high']
            )
            
        print(f"✅ Created {data_enhanced.shape[1] - data.shape[1]} new features")
        return data_enhanced
        
    def handle_missing_values(self, data):
        """Handle missing values in the dataset"""
        print("🔍 Handling missing values...")
        
        # Check for missing values
        missing_before = data.isnull().sum().sum()
        print(f"📊 Missing values before: {missing_before}")
        
        if missing_before == 0:
            print("✅ No missing values found!")
            return data
            
        # Separate numeric and categorical columns
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        categorical_columns = data.select_dtypes(exclude=[np.number]).columns
        
        # Handle numeric missing values with median
        if len(numeric_columns) > 0:
            data[numeric_columns] = self.imputer.fit_transform(data[numeric_columns])
            
        # Handle categorical missing values with mode
        for col in categorical_columns:
            if data[col].isnull().sum() > 0:
                mode_value = data[col].mode()
                if len(mode_value) > 0:
                    data[col].fillna(mode_value[0], inplace=True)
                else:
                    data[col].fillna('unknown', inplace=True)
                    
        missing_after = data.isnull().sum().sum()
        print(f"📊 Missing values after: {missing_after}")
        print("✅ Missing values handled!")
        
        return data
        
    def encode_categorical_features(self, data):
        """Encode categorical features"""
        print("🔤 Encoding categorical features...")
        
        categorical_columns = data.select_dtypes(exclude=[np.number]).columns
        
        if len(categorical_columns) == 0:
            print("✅ No categorical features to encode!")
            return data
            
        data_encoded = data.copy()
        
        for col in categorical_columns:
            if col != self.target_name:  # Don't encode target if it's categorical
                le = LabelEncoder()
                data_encoded[col] = le.fit_transform(data[col].astype(str))
                self.label_encoders[col] = le
                print(f"  📝 Encoded {col}: {len(le.classes_)} categories")
                
        print("✅ Categorical encoding complete!")
        return data_encoded
        
    def scale_features(self, X_train, X_val=None, X_test=None):
        """Scale numerical features"""
        print("⚖️ Scaling features...")
        
        # Fit scaler on training data only
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        
        result = [X_train_scaled]
        
        # Transform validation data if provided
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            X_val_scaled = pd.DataFrame(X_val_scaled, columns=X_val.columns, index=X_val.index)
            result.append(X_val_scaled)
            
        # Transform test data if provided
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
            result.append(X_test_scaled)
            
        print("✅ Feature scaling complete!")
        return result if len(result) > 1 else result[0]
        
    def prepare_data(self, data, target_col=None):
        """Complete data preparation pipeline"""
        print("\n🔄 Starting Data Preparation Pipeline...")
        print("=" * 50)
        
        # Identify target variable
        if target_col is None:
            target_col = self.identify_target(data)
        else:
            self.target_name = target_col
            
        # Create additional features
        data_enhanced = self.create_features(data)
        
        # Handle missing values
        data_clean = self.handle_missing_values(data_enhanced)
        
        # Encode categorical features
        data_encoded = self.encode_categorical_features(data_clean)
        
        # Separate features and target
        X = data_encoded.drop(columns=[self.target_name])
        y = data_encoded[self.target_name]
        
        self.feature_names = X.columns.tolist()
        
        # Split the data
        print("✂️ Splitting data...")
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=VALIDATION_SIZE/(1-TEST_SIZE), random_state=RANDOM_STATE
        )
        
        print(f"📊 Data split complete:")
        print(f"  🏋️ Training: {X_train.shape[0]} samples")
        print(f"  🔍 Validation: {X_val.shape[0]} samples") 
        print(f"  🧪 Testing: {X_test.shape[0]} samples")
        
        # Scale features
        X_train_scaled, X_val_scaled, X_test_scaled = self.scale_features(X_train, X_val, X_test)
        
        # Save processed data
        self.save_processed_data(X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test)
        
        return {
            'X_train': X_train_scaled, 'X_val': X_val_scaled, 'X_test': X_test_scaled,
            'y_train': y_train, 'y_val': y_val, 'y_test': y_test
        }
        
    def save_processed_data(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """Save processed data to files"""
        print("💾 Saving processed data...")
        
        # Create directory
        os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
        
        # Save feature data
        X_train.to_csv(os.path.join(PROCESSED_DATA_DIR, 'X_train.csv'), index=False)
        X_val.to_csv(os.path.join(PROCESSED_DATA_DIR, 'X_val.csv'), index=False)
        X_test.to_csv(os.path.join(PROCESSED_DATA_DIR, 'X_test.csv'), index=False)
        
        # Save target data
        y_train.to_csv(os.path.join(PROCESSED_DATA_DIR, 'y_train.csv'), index=False)
        y_val.to_csv(os.path.join(PROCESSED_DATA_DIR, 'y_val.csv'), index=False)
        y_test.to_csv(os.path.join(PROCESSED_DATA_DIR, 'y_test.csv'), index=False)
        
        print("✅ Processed data saved!")
