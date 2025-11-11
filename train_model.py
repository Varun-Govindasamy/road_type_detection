"""
XGBoost model training script for vehicle road type classification.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)
import xgboost as xgb
import joblib
import os

from preprocessing import preprocess_pipeline


def train_xgboost_model(X_train, y_train, X_test, y_test):
    """
    Train XGBoost classifier for road type prediction.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Testing features
        y_test: Testing labels
        
    Returns:
        Trained XGBoost model
    """
    print("Training XGBoost model...")
    
    # Create XGBoost classifier with optimized parameters
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        min_child_weight=1,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0,
        reg_alpha=0.1,
        reg_lambda=1,
        random_state=42,
        eval_metric='logloss',
        early_stopping_rounds=20,
        n_jobs=-1
    )
    
    # Train the model with early stopping
    model.fit(
        X_train, 
        y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=True
    )
    
    print("\nModel training completed!")
    return model


def evaluate_model(model, X_train, y_train, X_test, y_test, feature_names):
    """
    Evaluate model performance and generate visualizations.
    
    Args:
        model: Trained model
        X_train: Training features
        y_train: Training labels
        X_test: Testing features
        y_test: Testing labels
        feature_names: List of feature names
    """
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    y_test_proba = model.predict_proba(X_test)[:, 1]
    
    # Print evaluation metrics
    print("\n" + "="*80)
    print("MODEL EVALUATION RESULTS")
    print("="*80)
    
    print("\n--- Training Set Performance ---")
    print(f"Accuracy: {accuracy_score(y_train, y_train_pred):.4f}")
    
    print("\n--- Testing Set Performance ---")
    print(f"Accuracy:  {accuracy_score(y_test, y_test_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_test_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_test_pred):.4f}")
    print(f"F1-Score:  {f1_score(y_test, y_test_pred):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, y_test_proba):.4f}")
    
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_test_pred, target_names=['Service Road', 'Highway']))
    
    # Create visualizations directory
    os.makedirs('results', exist_ok=True)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_test_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Service Road', 'Highway'],
                yticklabels=['Service Road', 'Highway'])
    plt.title('Confusion Matrix - Test Set')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("\n✓ Confusion matrix saved to results/confusion_matrix.png")
    plt.close()
    
    # Plot ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_test_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'XGBoost (AUC = {roc_auc_score(y_test, y_test_proba):.4f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/roc_curve.png', dpi=300, bbox_inches='tight')
    print("✓ ROC curve saved to results/roc_curve.png")
    plt.close()
    
    # Plot feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    plt.figure(figsize=(10, 8))
    top_features = feature_importance.head(20)
    sns.barplot(data=top_features, y='feature', x='importance', palette='viridis')
    plt.title('Top 20 Feature Importances')
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig('results/feature_importance.png', dpi=300, bbox_inches='tight')
    print("✓ Feature importance plot saved to results/feature_importance.png")
    plt.close()
    
    # Save feature importance to CSV
    feature_importance.to_csv('results/feature_importance.csv', index=False)
    print("✓ Feature importance data saved to results/feature_importance.csv")
    
    print("\n" + "="*80)


def save_model_artifacts(model, scaler, feature_names):
    """
    Save trained model and preprocessing artifacts.
    
    Args:
        model: Trained XGBoost model
        scaler: Fitted StandardScaler
        feature_names: List of feature names
    """
    os.makedirs('models', exist_ok=True)
    
    # Save model
    joblib.dump(model, 'models/xgboost_model.pkl')
    print("\n✓ Model saved to models/xgboost_model.pkl")
    
    # Save scaler
    joblib.dump(scaler, 'models/scaler.pkl')
    print("✓ Scaler saved to models/scaler.pkl")
    
    # Save feature names
    joblib.dump(feature_names, 'models/feature_names.pkl')
    print("✓ Feature names saved to models/feature_names.pkl")


def main():
    """
    Main training pipeline.
    """
    print("="*80)
    print("HIGHWAY vs SERVICE ROAD CLASSIFICATION - XGBoost Training")
    print("="*80)
    
    # Load and preprocess data
    print("\nLoading and preprocessing data...")
    X_train, X_test, y_train, y_test, scaler, feature_names, raw_df = preprocess_pipeline(
        'dataset/Vehicle_Movement_Dataset.csv',
        test_size=0.2,
        random_state=42
    )
    
    print(f"\nDataset Summary:")
    print(f"  Total samples: {len(raw_df)}")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Testing samples: {len(X_test)}")
    print(f"  Number of features: {len(feature_names)}")
    print(f"\nClass distribution:")
    print(f"  Service Road (0): {(raw_df['road_type'] == 0).sum()} ({(raw_df['road_type'] == 0).sum() / len(raw_df) * 100:.1f}%)")
    print(f"  Highway (1): {(raw_df['road_type'] == 1).sum()} ({(raw_df['road_type'] == 1).sum() / len(raw_df) * 100:.1f}%)")
    
    # Train model
    model = train_xgboost_model(X_train, y_train, X_test, y_test)
    
    # Evaluate model
    evaluate_model(model, X_train, y_train, X_test, y_test, feature_names)
    
    # Save model artifacts
    save_model_artifacts(model, scaler, feature_names)
    
    print("\n" + "="*80)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\nYou can now run the Streamlit app using:")
    print("  streamlit run app.py")
    print("="*80)


if __name__ == "__main__":
    main()
