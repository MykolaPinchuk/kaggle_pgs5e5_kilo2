#!/usr/bin/env python3
"""
Lightweight EDA + preprocessing + XGBoost proof-of-concept on 10% sample.
Saves model to data/model_xgb.pkl and submission to data/submission.csv.
Settings follow the specification (random_state=42, XGBRegressor with given hyperparams).
"""

import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_log_error
import xgboost as xgb
from xgboost import XGBRegressor

RANDOM_STATE = 42
TRAIN_SAMPLE_PATH = 'data/train_sample.csv'
TEST_PATH = 'data/test.csv'
SAMPLE_SUB_PATH = 'data/sample_submission.csv'
MODEL_OUT = 'data/model_xgb.pkl'
SUBMISSION_OUT = 'data/submission.csv'

FEATURES = ['Sex', 'Age', 'Height', 'Weight', 'Duration', 'Heart_Rate', 'Body_Temp']
TARGET = 'Calories'

def encode_sex(series):
    s = series.astype(str).str.lower().str.strip()
    mapping = {'male': 1, 'm': 1, 'female': 0, 'f': 0}
    return s.map(mapping)

def main():
    # Get ID/target column names from sample submission
    sample_sub = pd.read_csv(SAMPLE_SUB_PATH, nrows=2)
    id_col = sample_sub.columns[0]
    target_col = sample_sub.columns[1] if len(sample_sub.columns) > 1 else TARGET
    print('Using id_col:', id_col, 'target_col:', target_col)

    # Read train sample
    print('Reading', TRAIN_SAMPLE_PATH)
    df = pd.read_csv(TRAIN_SAMPLE_PATH, low_memory=False)

    # Quick EDA
    print('\n=== EDA (train sample) ===')
    print('shape:', df.shape)
    print('\ndtypes:')
    print(df.dtypes)
    # Ensure requested columns exist before printing counts
    cols_to_check = [c for c in FEATURES + [TARGET] if c in df.columns]
    print('\nmissing counts for selected cols:')
    print(df[cols_to_check].isnull().sum())
    numeric_cols = [c for c in FEATURES if c != 'Sex' and c in df.columns] + ([TARGET] if TARGET in df.columns else [])
    if numeric_cols:
        print('\nNumeric summary (features + target):')
        print(df[numeric_cols].describe().T.round(4))

    # Note obvious issues
    if TARGET in df.columns:
        try:
            skew = df[TARGET].skew()
            q99 = df[TARGET].quantile(0.99)
            maxv = df[TARGET].max()
            print('\nTarget skew:', round(skew, 4))
            if maxv > 3 * q99:
                print('Note: extreme outliers in target (max > 3*q99).')
        except Exception:
            pass

    # Preprocessing (minimal & reproducible)
    print('\n=== Preprocessing ===')
    if 'Sex' not in df.columns:
        raise SystemExit('Sex column missing in train sample.')
    df['Sex'] = encode_sex(df['Sex'])
    print("Encoded Sex: male=1 female=0; unmapped->NaN")

    # Impute missing with median if present (per instructions)
    imputed = {}
    for col in [c for c in FEATURES if c in df.columns]:
        if df[col].isnull().sum() > 0:
            median = df[col].median()
            df[col].fillna(median, inplace=True)
            imputed[col] = median
    if imputed:
        print('Imputed medians for columns:', imputed)
    else:
        print('No imputation required for selected features.')

    # Select features and target
    missing_feats = [c for c in FEATURES if c not in df.columns]
    if missing_feats:
        raise SystemExit('Missing required feature columns in train sample: {}'.format(missing_feats))
    if TARGET not in df.columns:
        raise SystemExit('Target column "{}" not found in train sample.'.format(TARGET))

    X = df[FEATURES]
    y = df[TARGET]

    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    print('\nTrain/val shapes:', X_train.shape, X_val.shape)

    # Model training (XGBoost via xgb.train to support callback-based early stopping)
    print('\n=== Training XGBoost ===')
    # Prepare DMatrix objects
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    params = {
        'learning_rate': 0.1,
        'max_depth': 6,
        'tree_method': 'hist',
        'objective': 'reg:squarederror',
        'seed': RANDOM_STATE,
        'nthread': -1,
    }
    num_boost_round = 300
    # Use callback-based early stopping (compatible with xgboost 3.x)
    bst = xgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        evals=[(dval, 'validation')],
        callbacks=[xgb.callback.EarlyStopping(rounds=20)],
        evals_result=None,
        verbose_eval=False
    )
    # Use the trained Booster as `model` for downstream predict/dump
    model = bst

    # Validation RMSLE
    y_pred_val = model.predict(xgb.DMatrix(X_val))
    y_pred_val_clipped = np.clip(y_pred_val, 0, None)
    y_val_clipped = np.clip(y_val.values, 0, None)
    val_rmsle = np.sqrt(mean_squared_log_error(y_val_clipped, y_pred_val_clipped))
    print('Validation RMSLE:', round(val_rmsle, 6))

    # Save model
    joblib.dump(model, MODEL_OUT)
    print('Saved model to', MODEL_OUT)

    # Prepare test set and submission
    print('\nReading test set:', TEST_PATH)
    test = pd.read_csv(TEST_PATH, low_memory=False)
    if id_col not in test.columns:
        # fallback to first column as id
        print('Warning: id_col "{}" not found in test; using first column "{}" as id.'.format(id_col, test.columns[0]))
        id_col = test.columns[0]
    if 'Sex' not in test.columns:
        raise SystemExit('Sex column missing in test set.')
    test['Sex'] = encode_sex(test['Sex'])
    # Impute test missing values with training medians if necessary
    for col in FEATURES:
        if col in test.columns and test[col].isnull().sum() > 0:
            median_val = df[col].median()
            test[col].fillna(median_val, inplace=True)
    # Ensure features exist in test
    missing_test_feats = [c for c in FEATURES if c not in test.columns]
    if missing_test_feats:
        raise SystemExit('Missing required feature columns in test: {}'.format(missing_test_feats))

    preds = model.predict(xgb.DMatrix(test[FEATURES]))
    preds = np.clip(preds, 0, None)

    # Construct submission using sample_submission column names
    sample_sub_full = pd.read_csv(SAMPLE_SUB_PATH, nrows=2)
    target_col_name = sample_sub_full.columns[1] if len(sample_sub_full.columns) > 1 else TARGET
    submission = pd.DataFrame({id_col: test[id_col], target_col_name: preds})
    submission.to_csv(SUBMISSION_OUT, index=False)
    print('Saved submission to', SUBMISSION_OUT)
    print('\nDone.')

if __name__ == '__main__':
    main()