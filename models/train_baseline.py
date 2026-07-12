import os
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

def train_baseline():
    print("Loading synthetic borrowers dataset...")
    df = pd.read_csv('data/synthetic_borrowers.csv')
    
    # Define features and label
    categorical_features = ['industry_category', 'region']
    numeric_features = [
        'revenue_growth_pct', 'debt_to_income', 'debt_equity', 
        'delayed_emis_count', 'working_capital_utilization_pct', 
        'gst_turnover_trend_pct', 'business_age_years'
    ]
    
    features = numeric_features + categorical_features
    target = 'will_default_12mo'
    
    # Convert categorical columns to 'category' dtype for LightGBM native support
    for col in categorical_features:
        df[col] = df[col].astype('category')
        
    # Split using the persistent 'split' column
    train_df = df[df['split'] == 'train']
    test_df = df[df['split'] == 'test']
    
    X_train, y_train = train_df[features], train_df[target]
    X_test, y_test = test_df[features], test_df[target]
    
    print(f"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
    
    # Create LightGBM datasets
    train_data = lgb.Dataset(X_train, label=y_train)
    test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
    
    # Hyperparameters
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 15,
        'max_depth': 4,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.9,
        'bagging_freq': 1,
        'verbose': -1,
        'seed': 42
    }
    
    # Train model
    print("Training LightGBM structured baseline model...")
    model = lgb.train(
        params,
        train_data,
        num_boost_round=150,
        valid_sets=[train_data, test_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )
    
    # Predict probabilities
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Evaluate
    auc_roc_train = roc_auc_score(y_train, y_pred_train)
    auc_roc_test = roc_auc_score(y_test, y_pred_test)
    
    auc_pr_train = average_precision_score(y_train, y_pred_train)
    auc_pr_test = average_precision_score(y_test, y_pred_test)
    
    print("\n--- Model Performance ---")
    print(f"Train AUC-ROC: {auc_roc_train:.4f} | Test AUC-ROC: {auc_roc_test:.4f}")
    print(f"Train AUC-PR:  {auc_pr_train:.4f} | Test AUC-PR:  {auc_pr_test:.4f}")
    
    # Select default threshold at class balance (10%) to report precision and recall
    threshold = 0.10
    y_pred_binary = (y_pred_test >= threshold).astype(int)
    
    tp = np.sum((y_test == 1) & (y_pred_binary == 1))
    fp = np.sum((y_test == 0) & (y_pred_binary == 1))
    fn = np.sum((y_test == 1) & (y_pred_binary == 0))
    tn = np.sum((y_test == 0) & (y_pred_binary == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    print(f"\nEvaluation at decision threshold = {threshold}:")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  Confusion Matrix: TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    
    # Save outputs
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Save model
    model_path = 'models/baseline_model.txt'
    model.save_model(model_path)
    print(f"Saved model to {model_path}")
    
    # Save feature importances
    importance = model.feature_importance(importance_type='gain')
    imp_df = pd.DataFrame({
        'feature': features,
        'importance_gain': importance
    }).sort_values('importance_gain', ascending=False)
    
    imp_path = 'models/baseline_feature_importances.csv'
    imp_df.to_csv(imp_path, index=False)
    print(f"Saved feature importances to {imp_path}")
    
    # Save metrics to metrics_comparison.json
    metrics = {
        'baseline': {
            'auc_roc': float(auc_roc_test),
            'auc_pr': float(auc_pr_test),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'threshold': threshold
        }
    }
    
    metrics_path = 'results/metrics_comparison.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved metrics to {metrics_path}")

if __name__ == "__main__":
    train_baseline()
