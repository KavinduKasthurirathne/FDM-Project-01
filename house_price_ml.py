#!/usr/bin/env python3
"""
House Price Prediction - Streamlined ML Pipeline
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import warnings
warnings.filterwarnings('ignore')

def main():
    print("=" * 60)
    print("HOUSE PRICE PREDICTION - ML PIPELINE")
    print("=" * 60)
    
    # Load data
    print("Loading dataset...")
    df = pd.read_csv('house_prices.csv')
    print(f"Original dataset shape: {df.shape}")
    
    # Basic preprocessing
    print("\nPreprocessing data...")
    
    # Remove rows with missing price
    df_clean = df.dropna(subset=['Price (in rupees)']).copy()
    print(f"After removing missing prices: {df_clean.shape}")
    
    # Remove outliers (prices > 1M or < 1000)
    df_clean = df_clean[(df_clean['Price (in rupees)'] >= 1000) & (df_clean['Price (in rupees)'] <= 1000000)]
    print(f"After removing outliers: {df_clean.shape}")
    
    # Extract numeric features
    df_clean['Carpet_Area_Numeric'] = df_clean['Carpet Area'].str.extract('(\d+)').astype(float)
    df_clean['Floor_Number'] = df_clean['Floor'].str.extract('(\d+)').astype(float)
    df_clean['Bathroom_Numeric'] = pd.to_numeric(df_clean['Bathroom'], errors='coerce')
    df_clean['Balcony_Numeric'] = pd.to_numeric(df_clean['Balcony'], errors='coerce')
    
    # Select features for modeling
    features = ['location', 'Carpet_Area_Numeric', 'Status', 'Floor_Number', 
                'Transaction', 'Furnishing', 'Bathroom_Numeric', 'Balcony_Numeric', 
                'Price (in rupees)']
    
    df_model = df_clean[features].copy()
    
    # Fill missing values
    df_model['Carpet_Area_Numeric'] = df_model['Carpet_Area_Numeric'].fillna(df_model['Carpet_Area_Numeric'].median())
    df_model['Floor_Number'] = df_model['Floor_Number'].fillna(df_model['Floor_Number'].median())
    df_model['Bathroom_Numeric'] = df_model['Bathroom_Numeric'].fillna(df_model['Bathroom_Numeric'].median())
    df_model['Balcony_Numeric'] = df_model['Balcony_Numeric'].fillna(df_model['Balcony_Numeric'].median())
    
    # Fill categorical missing values
    categorical_cols = ['Status', 'Transaction', 'Furnishing']
    for col in categorical_cols:
        df_model[col] = df_model[col].fillna(df_model[col].mode()[0] if not df_model[col].mode().empty else 'Unknown')
    
    print(f"Final dataset shape: {df_model.shape}")
    print(f"Missing values:\n{df_model.isnull().sum()}")
    
    # Encode categorical variables
    print("\nEncoding categorical variables...")
    le_location = LabelEncoder()
    le_status = LabelEncoder()
    le_transaction = LabelEncoder()
    le_furnishing = LabelEncoder()
    
    df_model['location_encoded'] = le_location.fit_transform(df_model['location'])
    df_model['status_encoded'] = le_status.fit_transform(df_model['Status'])
    df_model['transaction_encoded'] = le_transaction.fit_transform(df_model['Transaction'])
    df_model['furnishing_encoded'] = le_furnishing.fit_transform(df_model['Furnishing'])
    
    # Prepare features and target
    feature_columns = ['location_encoded', 'Carpet_Area_Numeric', 'status_encoded', 'Floor_Number',
                      'transaction_encoded', 'furnishing_encoded', 'Bathroom_Numeric', 'Balcony_Numeric']
    
    X = df_model[feature_columns]
    y = df_model['Price (in rupees)']
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    
    # Scale features for linear regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    print("\nTraining models...")
    
    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    lr_pred = lr.predict(X_test_scaled)
    lr_r2 = r2_score(y_test, lr_pred)
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
    
    print(f"Linear Regression - R²: {lr_r2:.4f}, RMSE: {lr_rmse:.2f}")
    
    # Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_r2 = r2_score(y_test, rf_pred)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
    
    print(f"Random Forest - R²: {rf_r2:.4f}, RMSE: {rf_rmse:.2f}")
    
    # Cross-validation
    lr_cv = cross_val_score(lr, X_train_scaled, y_train, cv=5, scoring='r2')
    rf_cv = cross_val_score(rf, X_train, y_train, cv=5, scoring='r2')
    
    print(f"Linear Regression CV R²: {lr_cv.mean():.4f} ± {lr_cv.std():.4f}")
    print(f"Random Forest CV R²: {rf_cv.mean():.4f} ± {rf_cv.std():.4f}")
    
    # Select best model
    if rf_r2 > lr_r2:
        best_model = rf
        best_model_name = "Random Forest"
        best_r2 = rf_r2
        use_scaler = False
    else:
        best_model = lr
        best_model_name = "Linear Regression"
        best_r2 = lr_r2
        use_scaler = True
    
    print(f"\nBest model: {best_model_name} with R² = {best_r2:.4f}")
    
    # Save model and preprocessing objects
    print("\nSaving model and preprocessing objects...")
    joblib.dump(best_model, 'best_house_price_model.pkl')
    
    if use_scaler:
        joblib.dump(scaler, 'feature_scaler.pkl')
    
    encoders = {
        'location_encoder': le_location,
        'status_encoder': le_status,
        'transaction_encoder': le_transaction,
        'furnishing_encoder': le_furnishing
    }
    joblib.dump(encoders, 'label_encoders.pkl')
    joblib.dump(feature_columns, 'feature_columns.pkl')
    
    # Save cleaned dataset
    df_model.to_csv('cleaned_house_prices.csv', index=False)
    
    print("Files saved:")
    print("• best_house_price_model.pkl")
    print("• label_encoders.pkl")
    print("• feature_columns.pkl")
    print("• cleaned_house_prices.csv")
    if use_scaler:
        print("• feature_scaler.pkl")
    
    print(f"\nModel performance summary:")
    print(f"Best Model: {best_model_name}")
    print(f"R² Score: {best_r2:.4f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, rf_pred if best_model_name == 'Random Forest' else lr_pred)):.2f}")
    
    if best_r2 > 0.6:
        print("✓ Good model performance!")
    else:
        print("⚠ Model performance could be improved with more feature engineering")
    
    print("\nModel is ready for deployment!")

if __name__ == "__main__":
    main()

