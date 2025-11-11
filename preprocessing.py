"""
Data preprocessing and feature engineering module for vehicle road type classification.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def load_data(filepath):
    """
    Load vehicle movement dataset from CSV file.
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        DataFrame with loaded data
    """
    df = pd.read_csv(filepath)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df


def engineer_features(df):
    """
    Create engineered features from raw GNSS data.
    
    Args:
        df: DataFrame with raw vehicle data
        
    Returns:
        DataFrame with additional engineered features
    """
    df = df.copy()
    
    # Temporal features
    df['hour'] = df['timestamp'].dt.hour
    df['minute'] = df['timestamp'].dt.minute
    df['second'] = df['timestamp'].dt.second
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    
    # Speed-related features
    df['speed_squared'] = df['speed_kmph'] ** 2
    df['speed_rolling_mean_3'] = df['speed_kmph'].rolling(window=3, min_periods=1).mean()
    df['speed_rolling_std_3'] = df['speed_kmph'].rolling(window=3, min_periods=1).std().fillna(0)
    df['speed_rolling_mean_5'] = df['speed_kmph'].rolling(window=5, min_periods=1).mean()
    df['speed_rolling_std_5'] = df['speed_kmph'].rolling(window=5, min_periods=1).std().fillna(0)
    
    # Speed change (acceleration proxy)
    df['speed_change'] = df['speed_kmph'].diff().fillna(0)
    df['speed_change_abs'] = df['speed_change'].abs()
    
    # GNSS accuracy features
    df['gnss_accuracy_squared'] = df['gnss_accuracy_m'] ** 2
    df['gnss_accuracy_rolling_mean_3'] = df['gnss_accuracy_m'].rolling(window=3, min_periods=1).mean()
    df['gnss_accuracy_rolling_std_3'] = df['gnss_accuracy_m'].rolling(window=3, min_periods=1).std().fillna(0)
    
    # Position change features (distance traveled)
    df['lat_change'] = df['latitude'].diff().fillna(0)
    df['lon_change'] = df['longitude'].diff().fillna(0)
    df['position_change'] = np.sqrt(df['lat_change']**2 + df['lon_change']**2)
    
    # Speed and accuracy interaction
    df['speed_accuracy_ratio'] = df['speed_kmph'] / (df['gnss_accuracy_m'] + 1e-6)
    df['speed_accuracy_product'] = df['speed_kmph'] * df['gnss_accuracy_m']
    
    # High speed indicator (highways typically have higher speeds)
    df['high_speed'] = (df['speed_kmph'] > 60).astype(int)
    df['very_high_speed'] = (df['speed_kmph'] > 80).astype(int)
    
    # Low accuracy indicator (poor GNSS signal)
    df['low_accuracy'] = (df['gnss_accuracy_m'] > 30).astype(int)
    
    # Statistical features over windows
    df['speed_max_5'] = df['speed_kmph'].rolling(window=5, min_periods=1).max()
    df['speed_min_5'] = df['speed_kmph'].rolling(window=5, min_periods=1).min()
    df['speed_range_5'] = df['speed_max_5'] - df['speed_min_5']
    
    return df


def prepare_data(df, test_size=0.2, random_state=42):
    """
    Prepare data for training: split features and target, handle missing values, scale.
    
    Args:
        df: DataFrame with engineered features
        test_size: Fraction of data to use for testing
        random_state: Random seed for reproducibility
        
    Returns:
        X_train, X_test, y_train, y_test, scaler, feature_names
    """
    from sklearn.model_selection import train_test_split
    
    # Select features (exclude timestamp and target)
    feature_columns = [col for col in df.columns if col not in ['timestamp', 'road_type']]
    
    X = df[feature_columns]
    y = df['road_type']
    
    # Handle any remaining NaN values
    X = X.fillna(0)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrames to preserve column names
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_columns, index=X_test.index)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_columns


def preprocess_pipeline(filepath, test_size=0.2, random_state=42):
    """
    Complete preprocessing pipeline from file to train/test sets.
    
    Args:
        filepath: Path to the CSV file
        test_size: Fraction of data to use for testing
        random_state: Random seed for reproducibility
        
    Returns:
        X_train, X_test, y_train, y_test, scaler, feature_names, raw_df
    """
    # Load data
    df = load_data(filepath)
    
    # Engineer features
    df_engineered = engineer_features(df)
    
    # Prepare for training
    X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data(
        df_engineered, test_size=test_size, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test, scaler, feature_names, df


def preprocess_for_prediction(df, scaler, feature_names):
    """
    Preprocess new data for prediction using existing scaler.
    
    Args:
        df: DataFrame with raw vehicle data
        scaler: Fitted StandardScaler from training
        feature_names: List of feature names used in training
        
    Returns:
        Scaled features ready for prediction
    """
    # Engineer features
    df_engineered = engineer_features(df)
    
    # Select same features as training
    X = df_engineered[feature_names]
    
    # Handle missing values
    X = X.fillna(0)
    
    # Scale
    X_scaled = scaler.transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_names, index=df.index)
    
    return X_scaled
