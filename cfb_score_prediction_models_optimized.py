"""
================================================================================
                   CFB SCORE PREDICTION - MODEL TRAINING
                   Multiple Regression Approaches
================================================================================

This script trains and evaluates multiple regression models for predicting
college football game scores. Models include:
- Linear Models (OLS, Ridge, Lasso, ElasticNet)
- Tree-Based Models (Random Forest, XGBoost, LightGBM, CatBoost)
- Neural Networks (MLP with various architectures)
- Ensemble Methods

Targets: home_points, away_points (can also predict total_points, point_spread)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
import gc  # Garbage collection for memory management
import sys
warnings.filterwarnings('ignore')

# Progress bar
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    print("tqdm not available. Install with: pip install tqdm")
    # Fallback - simple progress indicator
    def tqdm(iterable, desc="", total=None):
        return iterable

# Sklearn imports
from sklearn.model_selection import (
    train_test_split, cross_val_score, GridSearchCV, 
    TimeSeriesSplit, KFold
)
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.feature_selection import (
    SelectKBest, f_regression, mutual_info_regression,
    RFE, RFECV, VarianceThreshold
)
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet,
    HuberRegressor, BayesianRidge
)
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    AdaBoostRegressor, BaggingRegressor, 
    StackingRegressor, VotingRegressor
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# XGBoost & LightGBM
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("XGBoost not available. Install with: pip install xgboost")

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False
    print("LightGBM not available. Install with: pip install lightgbm")

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("CatBoost not available. Install with: pip install catboost")

# Neural Network imports
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available. Install with: pip install torch")

try:
    from sklearn.neural_network import MLPRegressor
    MLP_AVAILABLE = True
except:
    MLP_AVAILABLE = False

# Plotting setup
plt.style.use('seaborn-v0_8-whitegrid')


def clear_memory():
    """Force garbage collection and clear memory."""
    gc.collect()
    if TORCH_AVAILABLE and torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_memory_usage():
    """Get current memory usage in MB."""
    import os
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024  # MB
    except ImportError:
        return 0


def print_memory_status(label=""):
    """Print current memory usage."""
    mem = get_memory_usage()
    if mem > 0:
        print(f"  [Memory {label}: {mem:.0f} MB]")

################################################################################
#                          DATA LOADING & PREPARATION                          #
################################################################################

def load_and_prepare_data(filepath):
    """Load data and prepare features/targets."""
    
    print("=" * 70)
    print("LOADING AND PREPARING DATA")
    print("=" * 70)
    
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} games with {len(df.columns)} columns")
    print_memory_status("after load")
    
    # Display target statistics
    print("\nTarget Variable Statistics:")
    for target in ['home_points', 'away_points', 'total_points', 'point_spread']:
        if target in df.columns:
            print(f"  {target}: mean={df[target].mean():.2f}, std={df[target].std():.2f}")
    
    return df


def validate_no_lookahead(df):
    """
    Validate that features don't contain look-ahead bias.
    
    Checks:
    1. Rolling averages should not equal current game values
    2. Features should be from PRIOR to the game week
    """
    print("\n" + "=" * 70)
    print("LOOK-AHEAD BIAS VALIDATION")
    print("=" * 70)
    
    issues_found = []
    
    # Check 1: Look for suspicious correlations between features and targets
    # If a feature is PERFECTLY correlated, it's likely leaking
    if 'home_points' in df.columns:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        feature_cols = [c for c in numeric_cols if c not in 
                       ['home_points', 'away_points', 'total_points', 'point_spread',
                        'game_id', 'season', 'week']]
        
        high_corr_features = []
        for col in feature_cols:
            if col in df.columns:
                corr = df[col].corr(df['home_points'])
                if abs(corr) > 0.85:  # Suspiciously high correlation
                    high_corr_features.append((col, corr))
        
        if high_corr_features:
            print(f"\n  WARNING: {len(high_corr_features)} features with suspiciously high correlation (>0.85):")
            for feat, corr in sorted(high_corr_features, key=lambda x: abs(x[1]), reverse=True)[:10]:
                print(f"    {feat}: {corr:.4f}")
            issues_found.append("high_correlation")
        else:
            print("  ✓ No suspiciously high correlations detected")
    
    # Check 2: Look for raw (non-rolling) point columns
    raw_point_cols = [c for c in df.columns if 
                     'points' in c.lower() and 
                     not any(x in c for x in ['_season_avg', '_last3_avg', '_last5_avg']) and
                     c not in ['home_points', 'away_points', 'total_points', 'point_spread']]
    
    if raw_point_cols:
        print(f"\n  WARNING: Found {len(raw_point_cols)} raw point columns (potential leakage):")
        for col in raw_point_cols[:5]:
            print(f"    - {col}")
        if len(raw_point_cols) > 5:
            print(f"    ... and {len(raw_point_cols) - 5} more")
        issues_found.append("raw_points")
    else:
        print("  ✓ No raw point columns (only rolling averages)")
    
    # Check 3: Look for merge artifacts
    merge_artifacts = [c for c in df.columns if c.endswith('.x') or c.endswith('.y')]
    if merge_artifacts:
        print(f"\n  WARNING: Found {len(merge_artifacts)} merge artifacts (.x/.y columns)")
        issues_found.append("merge_artifacts")
    else:
        print("  ✓ No merge artifacts")
    
    # Summary
    if issues_found:
        print(f"\n  ⚠ ISSUES FOUND: {', '.join(issues_found)}")
        print("  Consider re-running filter_cfb_features.R to clean the data")
    else:
        print("\n  ✓ Data appears clean - no obvious look-ahead bias detected")
    
    return len(issues_found) == 0


def prepare_features(df, target='home_points', include_vegas=False):
    """
    Prepare feature matrix and target vector.
    
    Parameters:
    -----------
    df : DataFrame
        Full dataset
    target : str
        Target variable ('home_points', 'away_points', 'total_points', 'point_spread')
    include_vegas : bool
        Whether to include Vegas lines as features (default: False)
        Vegas lines are excluded by default to build a pure statistical model
    """
    
    # Columns to ALWAYS exclude from features
    exclude_cols = [
        # Identifiers
        'game_id', 'start_date', 'home_team', 'away_team',
        'home_conference', 'away_conference', 'data_split', 'season', 'week',
        # Target variables (exclude all)
        'home_points', 'away_points', 'total_points', 'point_spread'
    ]
    
    # Vegas lines - excluded by default
    vegas_cols = ['spread', 'over_under', 'vegas_implied_home', 
                  'vegas_implied_away', 'home_is_favorite']
    
    if not include_vegas:
        exclude_cols.extend(vegas_cols)
        print("  (Vegas lines EXCLUDED from features)")
    else:
        print("  (Vegas lines INCLUDED as features)")
    
    # Get feature columns
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # Filter to numeric columns only
    numeric_feature_cols = [col for col in feature_cols 
                           if df[col].dtype in ['int64', 'float64', 'int32', 'float32']]
    
    # Identify feature types for reporting
    rolling_avg_cols = [c for c in numeric_feature_cols if 
                       c.endswith('_season_avg') or c.endswith('_last3_avg') or c.endswith('_last5_avg')]
    diff_cols = [c for c in numeric_feature_cols if c.startswith('diff_')]
    static_cols = [c for c in numeric_feature_cols if c not in rolling_avg_cols and c not in diff_cols and c not in vegas_cols]
    
    print(f"\n  Feature breakdown:")
    print(f"    Rolling averages: {len(rolling_avg_cols)}")
    print(f"    Differential features: {len(diff_cols)}")
    print(f"    Static features: {len(static_cols)}")
    print(f"    Total numeric features: {len(numeric_feature_cols)}")
    
    X = df[numeric_feature_cols].copy()
    y = df[target].copy()
    
    # Handle infinite values
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    
    return X, y, numeric_feature_cols
    
    # Get feature columns
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # Filter to numeric columns only
    numeric_feature_cols = [col for col in feature_cols 
                           if df[col].dtype in ['int64', 'float64', 'int32', 'float32']]
    
    print(f"\nUsing {len(numeric_feature_cols)} numeric features")
    
    X = df[numeric_feature_cols].copy()
    y = df[target].copy()
    
    # Handle infinite values
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    
    return X, y, numeric_feature_cols


def temporal_split(df, train_years, val_years, test_years):
    """
    Split data temporally to prevent look-ahead bias.
    """
    train_mask = df['season'].isin(train_years)
    val_mask = df['season'].isin(val_years)
    test_mask = df['season'].isin(test_years)
    
    return df[train_mask], df[val_mask], df[test_mask]


################################################################################
#                         FEATURE ENGINEERING                                   #
################################################################################

def select_features(X_train, y_train, X_val, X_test, method='correlation', k=100):
    """
    Feature selection using various methods.
    
    Parameters:
    -----------
    X_train, X_val, X_test : DataFrames or arrays
        Feature matrices
    y_train : Series
        Target variable for training set
    method : str
        'correlation' - Select features most correlated with target (default)
        'kbest' - Select K best using F-regression
        'mutual_info' - Select using mutual information
        'variance' - Remove low variance features
    k : int
        Number of features to select
    """
    
    if method == 'correlation':
        # Select features with highest absolute correlation to target
        # This is often the best method for regression tasks
        if isinstance(X_train, np.ndarray):
            X_train_df = pd.DataFrame(X_train)
            correlations = X_train_df.corrwith(pd.Series(y_train)).abs()
        else:
            correlations = X_train.corrwith(pd.Series(y_train)).abs()
        
        # Remove NaN correlations
        correlations = correlations.dropna()
        
        # Select top k
        k_actual = min(k, len(correlations))
        top_features = correlations.nlargest(k_actual)
        selected_features = top_features.index.tolist()
        
        # Print top correlations
        print(f"\n  Top 15 features by correlation with target:")
        for i, (feat, corr) in enumerate(top_features.head(15).items()):
            print(f"    {i+1:2d}. {feat}: {corr:.4f}")
        
        # Select columns
        if isinstance(X_train, np.ndarray):
            selected_indices = [i for i, col in enumerate(X_train_df.columns) if col in selected_features]
            X_train_selected = X_train[:, selected_indices]
            X_val_selected = X_val[:, selected_indices]
            X_test_selected = X_test[:, selected_indices]
        else:
            X_train_selected = X_train[selected_features].values
            X_val_selected = X_val[selected_features].values
            X_test_selected = X_test[selected_features].values
        
    elif method == 'kbest':
        # Select K best features using f_regression
        selector = SelectKBest(f_regression, k=min(k, X_train.shape[1]))
        X_train_selected = selector.fit_transform(X_train, y_train)
        X_val_selected = selector.transform(X_val)
        X_test_selected = selector.transform(X_test)
        if isinstance(X_train, pd.DataFrame):
            selected_features = X_train.columns[selector.get_support()].tolist()
        else:
            selected_features = [f"feature_{i}" for i in range(X_train_selected.shape[1])]
        
    elif method == 'mutual_info':
        # Select using mutual information
        selector = SelectKBest(mutual_info_regression, k=min(k, X_train.shape[1]))
        X_train_selected = selector.fit_transform(X_train, y_train)
        X_val_selected = selector.transform(X_val)
        X_test_selected = selector.transform(X_test)
        if isinstance(X_train, pd.DataFrame):
            selected_features = X_train.columns[selector.get_support()].tolist()
        else:
            selected_features = [f"feature_{i}" for i in range(X_train_selected.shape[1])]
        
    elif method == 'variance':
        # Remove low variance features
        selector = VarianceThreshold(threshold=0.01)
        X_train_selected = selector.fit_transform(X_train)
        X_val_selected = selector.transform(X_val)
        X_test_selected = selector.transform(X_test)
        if isinstance(X_train, pd.DataFrame):
            selected_features = X_train.columns[selector.get_support()].tolist()
        else:
            selected_features = [f"feature_{i}" for i in range(X_train_selected.shape[1])]
        
    else:
        # No selection - use all features
        if isinstance(X_train, pd.DataFrame):
            X_train_selected = X_train.values
            X_val_selected = X_val.values
            X_test_selected = X_test.values
            selected_features = X_train.columns.tolist()
        else:
            X_train_selected = X_train
            X_val_selected = X_val
            X_test_selected = X_test
            selected_features = [f"feature_{i}" for i in range(X_train.shape[1])]
    
    print(f"\n  Feature selection ({method}): {X_train.shape[1]} -> {len(selected_features)} features")
    
    # Clean up memory
    clear_memory()
    
    return X_train_selected, X_val_selected, X_test_selected, selected_features


def test_feature_counts(X_train, y_train, X_val, y_val, X_test, y_test, 
                        feature_counts=[10, 25, 50, 75, 100, 150, 200, 300, 400, 500], 
                        method='correlation'):
    """
    Test model performance with different numbers of features.
    
    Parameters:
    -----------
    X_train, y_train, X_val, y_val, X_test, y_test : arrays/DataFrames
        Train, validation, and test data
    feature_counts : list
        List of k values to test
    method : str
        Feature selection method ('correlation', 'kbest', 'mutual_info')
    
    Returns:
    --------
    DataFrame with results for each feature count
    """
    print("\n" + "=" * 70)
    print("TESTING DIFFERENT NUMBERS OF PREDICTORS")
    print("=" * 70)
    print(f"\nFeature selection method: {method}")
    print(f"Testing k values: {feature_counts}")
    print(f"Max available features: {X_train.shape[1]}")
    
    # Filter feature counts to not exceed available features
    max_features = X_train.shape[1]
    feature_counts = [k for k in feature_counts if k <= max_features]
    
    results = []
    
    for k in tqdm(feature_counts, desc="Testing feature counts", ncols=80):
        # Select k features (suppress printing for cleaner output)
        import io
        import sys
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        
        try:
            X_train_sel, X_val_sel, X_test_sel, selected_features = select_features(
                X_train.copy(), y_train.copy(), X_val.copy(), X_test.copy(), 
                method=method, k=k
            )
        finally:
            sys.stdout = old_stdout
        
        actual_k = len(selected_features)
        
        # Scale features for linear models
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_sel)
        X_val_scaled = scaler.transform(X_val_sel)
        X_test_scaled = scaler.transform(X_test_sel)
        
        # Test XGBoost
        if XGB_AVAILABLE:
            xgb_model = xgb.XGBRegressor(
                n_estimators=150, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                n_jobs=-1, random_state=42, verbosity=0
            )
            xgb_model.fit(X_train_sel, y_train)
            
            val_pred = xgb_model.predict(X_val_sel)
            test_pred = xgb_model.predict(X_test_sel)
            
            results.append({
                'Model': 'XGBoost',
                'n_features': k,
                'actual_features': actual_k,
                'Val_RMSE': np.sqrt(mean_squared_error(y_val, val_pred)),
                'Val_MAE': mean_absolute_error(y_val, val_pred),
                'Val_R2': r2_score(y_val, val_pred),
                'Test_RMSE': np.sqrt(mean_squared_error(y_test, test_pred)),
                'Test_MAE': mean_absolute_error(y_test, test_pred),
                'Test_R2': r2_score(y_test, test_pred)
            })
        
        # Test LightGBM
        if LGB_AVAILABLE:
            lgb_model = lgb.LGBMRegressor(
                n_estimators=150, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                n_jobs=-1, random_state=42, verbose=-1
            )
            lgb_model.fit(X_train_sel, y_train)
            
            val_pred = lgb_model.predict(X_val_sel)
            test_pred = lgb_model.predict(X_test_sel)
            
            results.append({
                'Model': 'LightGBM',
                'n_features': k,
                'actual_features': actual_k,
                'Val_RMSE': np.sqrt(mean_squared_error(y_val, val_pred)),
                'Val_MAE': mean_absolute_error(y_val, val_pred),
                'Val_R2': r2_score(y_val, val_pred),
                'Test_RMSE': np.sqrt(mean_squared_error(y_test, test_pred)),
                'Test_MAE': mean_absolute_error(y_test, test_pred),
                'Test_R2': r2_score(y_test, test_pred)
            })
        
        # Test Ridge
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_train_scaled, y_train)
        
        val_pred = ridge.predict(X_val_scaled)
        test_pred = ridge.predict(X_test_scaled)
        
        results.append({
            'Model': 'Ridge',
            'n_features': k,
            'actual_features': actual_k,
            'Val_RMSE': np.sqrt(mean_squared_error(y_val, val_pred)),
            'Val_MAE': mean_absolute_error(y_val, val_pred),
            'Val_R2': r2_score(y_val, val_pred),
            'Test_RMSE': np.sqrt(mean_squared_error(y_test, test_pred)),
            'Test_MAE': mean_absolute_error(y_test, test_pred),
            'Test_R2': r2_score(y_test, test_pred)
        })
        
        # Test Random Forest
        rf = RandomForestRegressor(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42)
        rf.fit(X_train_sel, y_train)
        
        val_pred = rf.predict(X_val_sel)
        test_pred = rf.predict(X_test_sel)
        
        results.append({
            'Model': 'RandomForest',
            'n_features': k,
            'actual_features': actual_k,
            'Val_RMSE': np.sqrt(mean_squared_error(y_val, val_pred)),
            'Val_MAE': mean_absolute_error(y_val, val_pred),
            'Val_R2': r2_score(y_val, val_pred),
            'Test_RMSE': np.sqrt(mean_squared_error(y_test, test_pred)),
            'Test_MAE': mean_absolute_error(y_test, test_pred),
            'Test_R2': r2_score(y_test, test_pred)
        })
        
        clear_memory()
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Print summary tables
    print("\n" + "=" * 70)
    print("RESULTS BY NUMBER OF FEATURES")
    print("=" * 70)
    
    for model_name in results_df['Model'].unique():
        print(f"\n{model_name}:")
        model_results = results_df[results_df['Model'] == model_name].copy()
        print(model_results[['n_features', 'Val_RMSE', 'Val_R2', 'Test_RMSE', 'Test_R2']].to_string(index=False))
        
        best_idx = model_results['Val_RMSE'].idxmin()
        best_k = model_results.loc[best_idx, 'n_features']
        best_rmse = model_results.loc[best_idx, 'Val_RMSE']
        print(f"  -> Best: k={best_k} (Val RMSE={best_rmse:.3f})")
    
    # Find overall best
    print("\n" + "=" * 70)
    print("OPTIMAL CONFIGURATION")
    print("=" * 70)
    
    best_idx = results_df['Val_RMSE'].idxmin()
    best_row = results_df.loc[best_idx]
    print(f"\nBest overall: {best_row['Model']} with {best_row['n_features']} features")
    print(f"  Val RMSE:  {best_row['Val_RMSE']:.3f}")
    print(f"  Val R²:    {best_row['Val_R2']:.3f}")
    print(f"  Test RMSE: {best_row['Test_RMSE']:.3f}")
    print(f"  Test R²:   {best_row['Test_R2']:.3f}")
    
    # Save results
    results_df.to_csv('feature_count_comparison.csv', index=False)
    print("\nResults saved to: feature_count_comparison.csv")
    
    # Create visualization
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        colors = {'XGBoost': 'blue', 'LightGBM': 'green', 'Ridge': 'red', 'RandomForest': 'purple'}
        
        for model_name in results_df['Model'].unique():
            model_res = results_df[results_df['Model'] == model_name]
            color = colors.get(model_name, 'gray')
            
            axes[0].plot(model_res['n_features'], model_res['Val_RMSE'], 
                        '-o', label=f'{model_name}', color=color, linewidth=2, markersize=6)
        
        axes[0].set_xlabel('Number of Features', fontsize=12)
        axes[0].set_ylabel('Validation RMSE', fontsize=12)
        axes[0].set_title('Validation RMSE vs Number of Features', fontsize=14)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        for model_name in results_df['Model'].unique():
            model_res = results_df[results_df['Model'] == model_name]
            color = colors.get(model_name, 'gray')
            
            axes[1].plot(model_res['n_features'], model_res['Val_R2'], 
                        '-o', label=f'{model_name}', color=color, linewidth=2, markersize=6)
        
        axes[1].set_xlabel('Number of Features', fontsize=12)
        axes[1].set_ylabel('Validation R²', fontsize=12)
        axes[1].set_title('Validation R² vs Number of Features', fontsize=14)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('feature_count_comparison.png', dpi=120, bbox_inches='tight')
        plt.close(fig)
        print("Visualization saved to: feature_count_comparison.png")
    except Exception as e:
        print(f"Could not create visualization: {e}")
    
    return results_df


################################################################################
#                         MODEL DEFINITIONS                                     #
################################################################################

def get_linear_models():
    """Return dictionary of linear regression models."""
    
    models = {
        'OLS': LinearRegression(),
        'Ridge': Ridge(alpha=1.0),
        'Lasso': Lasso(alpha=0.1, max_iter=5000),
        'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000),
        'Huber': HuberRegressor(max_iter=500),
        'BayesianRidge': BayesianRidge(),
    }
    
    return models


def get_tree_models():
    """Return dictionary of tree-based models."""
    
    models = {
        'DecisionTree': DecisionTreeRegressor(max_depth=10, min_samples_leaf=5),
        'RandomForest': RandomForestRegressor(
            n_estimators=100, max_depth=15, min_samples_leaf=5,
            n_jobs=-1, random_state=42
        ),
        'GradientBoosting': GradientBoostingRegressor(
            n_estimators=100, max_depth=5, learning_rate=0.1,
            min_samples_leaf=5, random_state=42
        ),
        'AdaBoost': AdaBoostRegressor(
            n_estimators=100, learning_rate=0.1, random_state=42
        ),
    }
    
    if XGB_AVAILABLE:
        models['XGBoost'] = xgb.XGBRegressor(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            n_jobs=-1, random_state=42, verbosity=0
        )
    
    if LGB_AVAILABLE:
        models['LightGBM'] = lgb.LGBMRegressor(
            n_estimators=100, max_depth=8, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            n_jobs=-1, random_state=42, verbose=-1
        )
    
    if CATBOOST_AVAILABLE:
        models['CatBoost'] = CatBoostRegressor(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=42, verbose=0
        )
    
    return models


def get_other_models():
    """Return dictionary of other ML models."""
    
    models = {
        'KNN': KNeighborsRegressor(n_neighbors=10, weights='distance'),
        'SVR_RBF': SVR(kernel='rbf', C=10, epsilon=0.1),
        'SVR_Linear': SVR(kernel='linear', C=1),
    }
    
    return models


def get_neural_network_models():
    """Return dictionary of neural network models (sklearn MLP)."""
    
    if not MLP_AVAILABLE:
        return {}
    
    # Reduced complexity and iterations for faster training
    models = {
        'MLP_Small': MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation='relu', solver='adam',
            alpha=0.001, learning_rate='adaptive',
            max_iter=200, random_state=42, early_stopping=True,
            n_iter_no_change=15, verbose=False
        ),
        'MLP_Medium': MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation='relu', solver='adam',
            alpha=0.001, learning_rate='adaptive',
            max_iter=200, random_state=42, early_stopping=True,
            n_iter_no_change=15, verbose=False
        ),
    }
    
    return models


################################################################################
#                      PYTORCH NEURAL NETWORK                                   #
################################################################################

class CFBScoreNet(nn.Module):
    """PyTorch neural network for score prediction."""
    
    def __init__(self, input_dim, hidden_dims=[256, 128, 64], dropout=0.3):
        super(CFBScoreNet, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


def train_pytorch_model(X_train, y_train, X_val, y_val, 
                        hidden_dims=[128, 64],
                        epochs=100, batch_size=256, lr=0.001,
                        patience=15, verbose=True):
    """Train PyTorch neural network with progress bar and memory management."""
    
    if not TORCH_AVAILABLE:
        return None, {}
    
    try:
        # Force CPU and set threads for stability
        device = torch.device('cpu')
        torch.set_num_threads(4)  # Limit threads to prevent oversubscription
        
        # Convert to tensors efficiently
        X_train_np = X_train if isinstance(X_train, np.ndarray) else X_train.values
        y_train_np = y_train.values if hasattr(y_train, 'values') else y_train
        X_val_np = X_val if isinstance(X_val, np.ndarray) else X_val.values
        y_val_np = y_val.values if hasattr(y_val, 'values') else y_val
        
        X_train_t = torch.FloatTensor(X_train_np)
        y_train_t = torch.FloatTensor(y_train_np).unsqueeze(1)
        X_val_t = torch.FloatTensor(X_val_np)
        y_val_t = torch.FloatTensor(y_val_np).unsqueeze(1)
        
        # Create data loader with larger batch size for speed
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                                  shuffle=True, num_workers=0, pin_memory=False)
        
        # Initialize model
        model = CFBScoreNet(X_train_np.shape[1], hidden_dims, dropout=0.2)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        
        # Training loop with progress bar
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        # Create progress bar
        epoch_iterator = tqdm(range(epochs), desc="    PyTorch Training", 
                             disable=not verbose, ncols=80)
        
        for epoch in epoch_iterator:
            # Training
            model.train()
            train_loss = 0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validation
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val_t)
                val_loss = criterion(val_outputs, y_val_t).item()
            
            # Update progress bar
            epoch_iterator.set_postfix({
                'train': f'{train_loss:.3f}', 
                'val': f'{val_loss:.3f}'
            })
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    epoch_iterator.set_description(f"    Early stop @ {epoch+1}")
                    break
        
        # Load best model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        
        # Clear training tensors to free memory
        del X_train_t, y_train_t, train_dataset, train_loader
        clear_memory()
        
        return model, {'final_epoch': epoch + 1, 'best_val_loss': best_val_loss}
        
    except Exception as e:
        print(f"    PyTorch training failed: {e}")
        clear_memory()
        return None, {}


def predict_pytorch(model, X, device=None):
    """Make predictions with PyTorch model."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model.eval()
    X_t = torch.FloatTensor(X).to(device)
    with torch.no_grad():
        predictions = model(X_t).cpu().numpy().flatten()
    return predictions


################################################################################
#                         MODEL EVALUATION                                      #
################################################################################

def evaluate_model(y_true, y_pred, model_name="Model"):
    """Calculate and return evaluation metrics."""
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # Additional metrics
    # Mean error (bias)
    mean_error = np.mean(y_pred - y_true)
    # Median absolute error
    median_ae = np.median(np.abs(y_true - y_pred))
    # Percentage within 7 points (one touchdown)
    within_7 = np.mean(np.abs(y_true - y_pred) <= 7) * 100
    # Percentage within 14 points (two touchdowns)
    within_14 = np.mean(np.abs(y_true - y_pred) <= 14) * 100
    
    metrics = {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'Mean_Error': mean_error,
        'Median_AE': median_ae,
        'Within_7_Pct': within_7,
        'Within_14_Pct': within_14
    }
    
    return metrics


def print_metrics(metrics, model_name):
    """Print metrics in formatted way."""
    print(f"\n{model_name}:")
    print(f"  RMSE: {metrics['RMSE']:.3f}")
    print(f"  MAE:  {metrics['MAE']:.3f}")
    print(f"  R²:   {metrics['R2']:.3f}")
    print(f"  Bias: {metrics['Mean_Error']:.3f}")
    print(f"  Within 7 pts: {metrics['Within_7_Pct']:.1f}%")
    print(f"  Within 14 pts: {metrics['Within_14_Pct']:.1f}%")


################################################################################
#                         HYPERPARAMETER TUNING                                 #
################################################################################

def tune_xgboost(X_train, y_train, X_val, y_val):
    """Tune XGBoost hyperparameters with progress feedback."""
    
    if not XGB_AVAILABLE:
        return None
    
    print("\n  Tuning XGBoost (this may take a few minutes)...")
    
    # Smaller param grid for faster tuning
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [4, 6, 8],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.8],
        'colsample_bytree': [0.8],
    }
    
    model = xgb.XGBRegressor(n_jobs=-1, random_state=42, verbosity=0)
    
    grid_search = GridSearchCV(
        model, param_grid, cv=3, scoring='neg_mean_squared_error',
        n_jobs=-1, verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"  Best parameters: {grid_search.best_params_}")
    print(f"  Best CV RMSE: {np.sqrt(-grid_search.best_score_):.3f}")
    
    clear_memory()
    return grid_search.best_estimator_


def tune_lightgbm(X_train, y_train, X_val, y_val):
    """Tune LightGBM hyperparameters with progress feedback."""
    
    if not LGB_AVAILABLE:
        return None
    
    print("\n  Tuning LightGBM (this may take a few minutes)...")
    
    # Smaller param grid for faster tuning
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [4, 6, 8],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.8],
        'colsample_bytree': [0.8],
        'num_leaves': [31, 63],
    }
    
    model = lgb.LGBMRegressor(n_jobs=-1, random_state=42, verbose=-1)
    
    grid_search = GridSearchCV(
        model, param_grid, cv=3, scoring='neg_mean_squared_error',
        n_jobs=-1, verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"  Best parameters: {grid_search.best_params_}")
    print(f"  Best CV RMSE: {np.sqrt(-grid_search.best_score_):.3f}")
    
    clear_memory()
    return grid_search.best_estimator_


################################################################################
#                         ENSEMBLE METHODS                                      #
################################################################################

def create_stacking_ensemble(base_models, X_train, y_train):
    """Create stacking ensemble with best models."""
    
    estimators = [(name, model) for name, model in base_models.items()]
    
    stacking = StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(alpha=1.0),
        cv=5, n_jobs=-1
    )
    
    print("  Training Stacking Ensemble...")
    stacking.fit(X_train, y_train)
    clear_memory()
    
    return stacking


def create_voting_ensemble(base_models, X_train, y_train):
    """Create voting ensemble."""
    
    estimators = [(name, model) for name, model in base_models.items()]
    
    voting = VotingRegressor(estimators=estimators, n_jobs=-1)
    
    voting.fit(X_train, y_train)
    clear_memory()
    
    return voting


################################################################################
#                         FEATURE IMPORTANCE                                    #
################################################################################

def plot_feature_importance(model, feature_names, title, top_n=30):
    """Plot feature importance for tree-based models."""
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_)
    else:
        print("Model doesn't support feature importance extraction")
        return None
    
    # Create DataFrame
    fi_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    # Plot top N features
    plt.figure(figsize=(10, 8))
    sns.barplot(data=fi_df.head(top_n), x='importance', y='feature')
    plt.title(f'{title} - Top {top_n} Features')
    plt.tight_layout()
    plt.savefig(f'feature_importance_{title.replace(" ", "_")}.png', dpi=150)
    plt.close()
    
    return fi_df


################################################################################
#                         MAIN TRAINING PIPELINE                                #
################################################################################

def run_full_pipeline(data_path, target='home_points', include_vegas=False,
                     tune_models=False, train_neural_nets=True, 
                     test_num_features=True, default_k=75):
    """
    Run the complete model training and evaluation pipeline.
    
    Parameters:
    -----------
    data_path : str
        Path to the CSV data file
    target : str
        Target variable ('home_points', 'away_points', etc.)
    include_vegas : bool
        Whether to include Vegas lines as features (default: False)
    tune_models : bool
        Whether to run hyperparameter tuning (default: False)
    train_neural_nets : bool
        Whether to train neural networks (default: True)
    test_num_features : bool
        Whether to test different numbers of features (default: True)
    default_k : int
        Number of features to use if not testing (default: 75)
    """
    
    print("=" * 70)
    print("CFB SCORE PREDICTION - MODEL TRAINING PIPELINE")
    print("=" * 70)
    print(f"\nTarget variable: {target}")
    print(f"Include Vegas lines: {include_vegas}")
    if not include_vegas:
        print("  -> Building pure statistical model without market information")
    print(f"Tune models: {tune_models}")
    print(f"Train neural networks: {train_neural_nets}")
    print(f"Test feature counts: {test_num_features}")
    
    # Load data
    df = load_and_prepare_data(data_path)
    
    # Validate no look-ahead bias
    data_is_clean = validate_no_lookahead(df)
    
    # Temporal split
    train_years = list(range(2015, 2023))  # 2015-2022
    val_years = [2023]
    test_years = [2024]
    
    df_train, df_val, df_test = temporal_split(df, train_years, val_years, test_years)
    
    print(f"\nData splits:")
    print(f"  Training:   {len(df_train)} games ({train_years[0]}-{train_years[-1]})")
    print(f"  Validation: {len(df_val)} games ({val_years})")
    print(f"  Test:       {len(df_test)} games ({test_years})")
    
    # Prepare features
    X_train, y_train, feature_cols = prepare_features(df_train, target, include_vegas)
    X_val, y_val, _ = prepare_features(df_val, target, include_vegas)
    X_test, y_test, _ = prepare_features(df_test, target, include_vegas)
    
    # Ensure consistent columns
    X_val = X_val[X_train.columns]
    X_test = X_test[X_train.columns]
    
    # VALIDATION: Check for potentially leaky features
    print("\n" + "=" * 70)
    print("FEATURE VALIDATION")
    print("=" * 70)
    
    suspicious_features = []
    for col in X_train.columns:
        # Check for raw point columns (not rolling averages)
        if ('points' in col.lower() and not any(x in col for x in ['_season_avg', '_last3_avg', '_last5_avg', 'diff_'])):
            suspicious_features.append(col)
        # Check for .x or .y suffixes (merge artifacts)
        if col.endswith('.x') or col.endswith('.y'):
            suspicious_features.append(col)
    
    if suspicious_features:
        print(f"\n  WARNING: Found {len(suspicious_features)} potentially problematic features:")
        for f in suspicious_features[:10]:  # Show first 10
            print(f"    - {f}")
        if len(suspicious_features) > 10:
            print(f"    ... and {len(suspicious_features) - 10} more")
        print("\n  These may cause target leakage. Consider regenerating data.")
    else:
        print("  ✓ No obvious data leakage detected in feature names")
    
    # =========================================================================
    # TEST DIFFERENT NUMBERS OF PREDICTORS (optional)
    # =========================================================================
    if test_num_features:
        feature_test_results = test_feature_counts(
            X_train, y_train, X_val, y_val, X_test, y_test,
            feature_counts=[10, 25, 50, 75, 100, 150, 200],
            method='correlation'
        )
        
        # Get optimal k from test results (use XGBoost as reference)
        if XGB_AVAILABLE:
            xgb_results = feature_test_results[feature_test_results['Model'] == 'XGBoost']
            optimal_k = int(xgb_results.loc[xgb_results['Val_RMSE'].idxmin(), 'n_features'])
        else:
            ridge_results = feature_test_results[feature_test_results['Model'] == 'Ridge']
            optimal_k = int(ridge_results.loc[ridge_results['Val_RMSE'].idxmin(), 'n_features'])
        
        print(f"\n  Using optimal k={optimal_k} for main model training")
    else:
        optimal_k = default_k
        print(f"\n  Skipping feature count testing, using k={optimal_k}")
    
    # Feature selection with optimal k
    print("\n" + "=" * 70)
    print(f"FEATURE SELECTION (Correlation-based, k={optimal_k})")
    print("=" * 70)
    
    X_train_sel, X_val_sel, X_test_sel, selected_features = select_features(
        X_train, y_train, X_val, X_test, method='correlation', k=optimal_k
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_sel)
    X_val_scaled = scaler.transform(X_val_sel)
    X_test_scaled = scaler.transform(X_test_sel)
    
    # Results storage
    results = []
    trained_models = {}
    
    # =========================================================================
    # LINEAR MODELS
    # =========================================================================
    print("\n" + "=" * 70)
    print("TRAINING LINEAR MODELS")
    print("=" * 70)
    print_memory_status("before linear")
    
    linear_models = get_linear_models()
    
    for name, model in tqdm(linear_models.items(), desc="Linear Models", ncols=80):
        try:
            model.fit(X_train_scaled, y_train)
            
            # Predictions
            val_pred = model.predict(X_val_scaled)
            test_pred = model.predict(X_test_scaled)
            
            # Evaluation
            val_metrics = evaluate_model(y_val, val_pred, name)
            test_metrics = evaluate_model(y_test, test_pred, name)
            
            print(f"\n  {name}: Val RMSE={val_metrics['RMSE']:.3f}, R²={val_metrics['R2']:.3f}")
            
            results.append({
                'Model': name,
                'Type': 'Linear',
                'Val_RMSE': val_metrics['RMSE'],
                'Val_MAE': val_metrics['MAE'],
                'Val_R2': val_metrics['R2'],
                'Test_RMSE': test_metrics['RMSE'],
                'Test_MAE': test_metrics['MAE'],
                'Test_R2': test_metrics['R2'],
                'Val_Within7': val_metrics['Within_7_Pct'],
                'Test_Within7': test_metrics['Within_7_Pct'],
            })
            
            trained_models[name] = model
            
        except Exception as e:
            print(f"  Error training {name}: {e}")
    
    clear_memory()
    print_memory_status("after linear")
    
    # =========================================================================
    # TREE-BASED MODELS
    # =========================================================================
    print("\n" + "=" * 70)
    print("TRAINING TREE-BASED MODELS")
    print("=" * 70)
    print_memory_status("before trees")
    
    tree_models = get_tree_models()
    
    for name, model in tqdm(tree_models.items(), desc="Tree Models", ncols=80):
        try:
            # Tree models don't need scaling
            model.fit(X_train_sel, y_train)
            
            # Predictions
            val_pred = model.predict(X_val_sel)
            test_pred = model.predict(X_test_sel)
            
            # Evaluation
            val_metrics = evaluate_model(y_val, val_pred, name)
            test_metrics = evaluate_model(y_test, test_pred, name)
            
            print(f"\n  {name}: Val RMSE={val_metrics['RMSE']:.3f}, R²={val_metrics['R2']:.3f}")
            
            results.append({
                'Model': name,
                'Type': 'Tree',
                'Val_RMSE': val_metrics['RMSE'],
                'Val_MAE': val_metrics['MAE'],
                'Val_R2': val_metrics['R2'],
                'Test_RMSE': test_metrics['RMSE'],
                'Test_MAE': test_metrics['MAE'],
                'Test_R2': test_metrics['R2'],
                'Val_Within7': val_metrics['Within_7_Pct'],
                'Test_Within7': test_metrics['Within_7_Pct'],
            })
            
            trained_models[name] = model
            
            # Feature importance (save but don't plot to save memory)
            if name in ['RandomForest', 'XGBoost', 'LightGBM']:
                fi_df = pd.DataFrame({
                    'feature': selected_features,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                fi_df.to_csv(f'feature_importance_{name}.csv', index=False)
            
            # Clear intermediate predictions
            del val_pred, test_pred
            clear_memory()
                
        except Exception as e:
            print(f"  Error training {name}: {e}")
    
    print_memory_status("after trees")
    
    # =========================================================================
    # HYPERPARAMETER TUNING (Optional)
    # =========================================================================
    if tune_models:
        print("\n" + "=" * 70)
        print("HYPERPARAMETER TUNING")
        print("=" * 70)
        print_memory_status("before tuning")
        
        # Tune XGBoost
        if XGB_AVAILABLE:
            tuned_xgb = tune_xgboost(X_train_sel, y_train, X_val_sel, y_val)
            if tuned_xgb:
                val_pred = tuned_xgb.predict(X_val_sel)
                test_pred = tuned_xgb.predict(X_test_sel)
                val_metrics = evaluate_model(y_val, val_pred, "XGBoost_Tuned")
                test_metrics = evaluate_model(y_test, test_pred, "XGBoost_Tuned")
                
                print(f"\n  XGBoost_Tuned: Val RMSE={val_metrics['RMSE']:.3f}, R²={val_metrics['R2']:.3f}")
                
                results.append({
                    'Model': 'XGBoost_Tuned',
                    'Type': 'Tree_Tuned',
                    'Val_RMSE': val_metrics['RMSE'],
                    'Val_MAE': val_metrics['MAE'],
                    'Val_R2': val_metrics['R2'],
                    'Test_RMSE': test_metrics['RMSE'],
                    'Test_MAE': test_metrics['MAE'],
                    'Test_R2': test_metrics['R2'],
                    'Val_Within7': val_metrics['Within_7_Pct'],
                    'Test_Within7': test_metrics['Within_7_Pct'],
                })
                
                trained_models['XGBoost_Tuned'] = tuned_xgb
                del val_pred, test_pred
                clear_memory()
        
        # Tune LightGBM
        if LGB_AVAILABLE:
            tuned_lgb = tune_lightgbm(X_train_sel, y_train, X_val_sel, y_val)
            if tuned_lgb:
                val_pred = tuned_lgb.predict(X_val_sel)
                test_pred = tuned_lgb.predict(X_test_sel)
                val_metrics = evaluate_model(y_val, val_pred, "LightGBM_Tuned")
                test_metrics = evaluate_model(y_test, test_pred, "LightGBM_Tuned")
                
                print(f"\n  LightGBM_Tuned: Val RMSE={val_metrics['RMSE']:.3f}, R²={val_metrics['R2']:.3f}")
                
                results.append({
                    'Model': 'LightGBM_Tuned',
                    'Type': 'Tree_Tuned',
                    'Val_RMSE': val_metrics['RMSE'],
                    'Val_MAE': val_metrics['MAE'],
                    'Val_R2': val_metrics['R2'],
                    'Test_RMSE': test_metrics['RMSE'],
                    'Test_MAE': test_metrics['MAE'],
                    'Test_R2': test_metrics['R2'],
                    'Val_Within7': val_metrics['Within_7_Pct'],
                    'Test_Within7': test_metrics['Within_7_Pct'],
                })
                
                trained_models['LightGBM_Tuned'] = tuned_lgb
                del val_pred, test_pred
                clear_memory()
        
        print_memory_status("after tuning")
    
    # =========================================================================
    # NEURAL NETWORKS (Optional - disabled by default)
    # =========================================================================
    if train_neural_nets:
        print("\n" + "=" * 70)
        print("TRAINING NEURAL NETWORKS")
        print("=" * 70)
        print_memory_status("before neural nets")
        
        # Sklearn MLP models (more stable than PyTorch for small datasets)
        nn_models = get_neural_network_models()
        
        for name, model in tqdm(nn_models.items(), desc="MLP Models", ncols=80):
            try:
                model.fit(X_train_scaled, y_train)
                
                val_pred = model.predict(X_val_scaled)
                test_pred = model.predict(X_test_scaled)
                
                val_metrics = evaluate_model(y_val, val_pred, name)
                test_metrics = evaluate_model(y_test, test_pred, name)
                
                print(f"\n  {name}: Val RMSE={val_metrics['RMSE']:.3f}, R²={val_metrics['R2']:.3f}")
                
                results.append({
                    'Model': name,
                    'Type': 'Neural_Network',
                    'Val_RMSE': val_metrics['RMSE'],
                    'Val_MAE': val_metrics['MAE'],
                    'Val_R2': val_metrics['R2'],
                    'Test_RMSE': test_metrics['RMSE'],
                    'Test_MAE': test_metrics['MAE'],
                    'Test_R2': test_metrics['R2'],
                    'Val_Within7': val_metrics['Within_7_Pct'],
                    'Test_Within7': test_metrics['Within_7_Pct'],
                })
                
                trained_models[name] = model
                
                # Clear memory after each model
                del val_pred, test_pred
                clear_memory()
                
            except Exception as e:
                print(f"  Error training {name}: {e}")
                clear_memory()
        
        print_memory_status("after sklearn MLP")
        
        # PyTorch Neural Networks (optional, can be slow)
        if TORCH_AVAILABLE:
            print("\n  Training PyTorch models...")
            print_memory_status("before PyTorch")
            
            try:
                model, history = train_pytorch_model(
                    X_train_scaled, y_train,
                    X_val_scaled, y_val,
                    hidden_dims=[128, 64],
                    epochs=100, batch_size=256, lr=0.001,
                    verbose=True
                )
                
                if model is not None:
                    val_pred = predict_pytorch(model, X_val_scaled)
                    test_pred = predict_pytorch(model, X_test_scaled)
                    
                    val_metrics = evaluate_model(y_val, val_pred, "PyTorch_MLP")
                    test_metrics = evaluate_model(y_test, test_pred, "PyTorch_MLP")
                    
                    print(f"\n  PyTorch_MLP: Val RMSE={val_metrics['RMSE']:.3f}, R²={val_metrics['R2']:.3f}")
                    
                    results.append({
                        'Model': 'PyTorch_MLP',
                        'Type': 'PyTorch_NN',
                        'Val_RMSE': val_metrics['RMSE'],
                        'Val_MAE': val_metrics['MAE'],
                        'Val_R2': val_metrics['R2'],
                        'Test_RMSE': test_metrics['RMSE'],
                        'Test_MAE': test_metrics['MAE'],
                        'Test_R2': test_metrics['R2'],
                        'Val_Within7': val_metrics['Within_7_Pct'],
                        'Test_Within7': test_metrics['Within_7_Pct'],
                    })
                    
                    # Don't store PyTorch model to save memory
                    del model, val_pred, test_pred
                    clear_memory()
                    
            except Exception as e:
                print(f"  Error training PyTorch_MLP: {e}")
                clear_memory()
            
            print_memory_status("after PyTorch")
    
    # =========================================================================
    # ENSEMBLE MODELS
    # =========================================================================
    print("\n" + "=" * 70)
    print("TRAINING ENSEMBLE MODELS")
    print("=" * 70)
    print_memory_status("before ensemble")
    
    # Select best models for ensemble
    best_models = {}
    if 'Ridge' in trained_models:
        best_models['Ridge'] = Ridge(alpha=1.0).fit(X_train_scaled, y_train)
    if 'RandomForest' in trained_models:
        best_models['RF'] = RandomForestRegressor(
            n_estimators=100, max_depth=15, n_jobs=-1, random_state=42
        ).fit(X_train_sel, y_train)
    if XGB_AVAILABLE and 'XGBoost' in trained_models:
        best_models['XGB'] = xgb.XGBRegressor(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            n_jobs=-1, random_state=42, verbosity=0
        ).fit(X_train_sel, y_train)
    
    if len(best_models) >= 2:
        # Voting Ensemble
        try:
            print("  Training VotingEnsemble...")
            voting = create_voting_ensemble(best_models, X_train_sel, y_train)
            val_pred = voting.predict(X_val_sel)
            test_pred = voting.predict(X_test_sel)
            
            val_metrics = evaluate_model(y_val, val_pred, "VotingEnsemble")
            test_metrics = evaluate_model(y_test, test_pred, "VotingEnsemble")
            
            print(f"\n  VotingEnsemble: Val RMSE={val_metrics['RMSE']:.3f}, R²={val_metrics['R2']:.3f}")
            
            results.append({
                'Model': 'VotingEnsemble',
                'Type': 'Ensemble',
                'Val_RMSE': val_metrics['RMSE'],
                'Val_MAE': val_metrics['MAE'],
                'Val_R2': val_metrics['R2'],
                'Test_RMSE': test_metrics['RMSE'],
                'Test_MAE': test_metrics['MAE'],
                'Test_R2': test_metrics['R2'],
                'Val_Within7': val_metrics['Within_7_Pct'],
                'Test_Within7': test_metrics['Within_7_Pct'],
            })
            
            trained_models['VotingEnsemble'] = voting
            del val_pred, test_pred
            clear_memory()
            
        except Exception as e:
            print(f"  Error training VotingEnsemble: {e}")
    
    print_memory_status("after ensemble")
    
    # =========================================================================
    # RESULTS SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("FINAL RESULTS SUMMARY")
    print("=" * 70)
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('Val_RMSE')
    
    print("\nModel Rankings (by Validation RMSE):\n")
    print(results_df[['Model', 'Type', 'Val_RMSE', 'Val_MAE', 'Val_R2', 
                      'Test_RMSE', 'Test_MAE', 'Test_R2']].to_string(index=False))
    
    # Best model
    best_model_name = results_df.iloc[0]['Model']
    print(f"\n{'='*50}")
    print(f"BEST MODEL: {best_model_name}")
    print(f"  Validation RMSE: {results_df.iloc[0]['Val_RMSE']:.3f}")
    print(f"  Test RMSE: {results_df.iloc[0]['Test_RMSE']:.3f}")
    print(f"{'='*50}")
    
    # Save results
    results_df.to_csv('model_comparison_results.csv', index=False)
    print("\nResults saved to: model_comparison_results.csv")
    
    # =========================================================================
    # VISUALIZATION (memory-efficient)
    # =========================================================================
    
    try:
        # Model comparison plot
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # RMSE comparison
        ax1 = axes[0]
        type_colors = {
            'Linear': 'blue', 'Tree': 'green', 'Tree_Tuned': 'darkgreen',
            'Neural_Network': 'red', 'PyTorch_NN': 'darkred', 'Ensemble': 'purple'
        }
        colors = [type_colors.get(t, 'gray') for t in results_df['Type']]
        ax1.barh(range(len(results_df)), results_df['Val_RMSE'], color=colors, alpha=0.7)
        ax1.set_yticks(range(len(results_df)))
        ax1.set_yticklabels(results_df['Model'])
        ax1.set_xlabel('Validation RMSE')
        ax1.set_title('Model Comparison - Validation RMSE')
        ax1.invert_yaxis()
        
        # R² comparison
        ax2 = axes[1]
        ax2.barh(range(len(results_df)), results_df['Val_R2'], color=colors, alpha=0.7)
        ax2.set_yticks(range(len(results_df)))
        ax2.set_yticklabels(results_df['Model'])
        ax2.set_xlabel('Validation R²')
        ax2.set_title('Model Comparison - Validation R²')
        ax2.invert_yaxis()
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=100)
        plt.close(fig)  # Explicitly close to free memory
        
        print("Visualization saved to: model_comparison.png")
    except Exception as e:
        print(f"Could not create visualization: {e}")
    
    # Final memory cleanup
    clear_memory()
    print_memory_status("final")
    
    return results_df, trained_models, scaler, selected_features


################################################################################
#                         PREDICTION FUNCTIONS                                  #
################################################################################

def predict_game(home_team_features, away_team_features, model, scaler, 
                feature_names, include_vegas_features=None):
    """
    Predict score for a single game.
    
    Parameters:
    -----------
    home_team_features : dict
        Features for home team
    away_team_features : dict
        Features for away team
    model : trained model
        The trained regression model
    scaler : StandardScaler
        Fitted scaler for feature normalization
    feature_names : list
        List of feature names in correct order
    include_vegas_features : dict
        Optional Vegas lines (spread, over_under)
    """
    
    # Combine features (would need proper implementation based on your feature structure)
    # This is a placeholder - actual implementation depends on feature format
    
    pass


################################################################################
#                              MAIN EXECUTION                                  #
################################################################################

if __name__ == "__main__":
    
    # Configuration
    # Use the CLEAN dataset (filtered by filter_cfb_features.R)
    DATA_PATH = "CFB_Score_Prediction_Clean.csv"  # Filtered dataset
    # DATA_PATH = "CFB_Score_Prediction_Dataset.csv"  # Original (may have leaky features)
    
    TARGET = "home_points"  # or "away_points", "total_points", "point_spread"
    INCLUDE_VEGAS = False   # Exclude Vegas lines - build pure statistical model
    TUNE_MODELS = False     # Set True for hyperparameter tuning (takes longer)
    TRAIN_NEURAL_NETS = False  # Neural networks (slower, usually not better for tabular data)
    TEST_NUM_FEATURES = True   # Test different numbers of predictors
    DEFAULT_K = 75             # Number of features if not testing
    
    # Run pipeline
    results_df, trained_models, scaler, features = run_full_pipeline(
        DATA_PATH,
        target=TARGET,
        include_vegas=INCLUDE_VEGAS,
        tune_models=TUNE_MODELS,
        train_neural_nets=TRAIN_NEURAL_NETS,
        test_num_features=TEST_NUM_FEATURES,
        default_k=DEFAULT_K
    )
    
    # =========================================================================
    # ADDITIONAL ANALYSIS: PREDICT BOTH SCORES
    # =========================================================================
    
    print("\n" + "=" * 70)
    print("MULTI-TARGET PREDICTION (Home + Away Scores)")
    print("=" * 70)
    
    # Train best model (tree-based) for both targets
    for target in tqdm(['home_points', 'away_points'], desc="Multi-target", ncols=80):
        print(f"\n  Training best model for {target}...")
        
        # Reload data fresh for each target
        df = load_and_prepare_data(DATA_PATH)
        
        train_years = list(range(2017, 2024))
        val_years = [2024]
        test_years = [2025]
        
        df_train, df_val, df_test = temporal_split(df, train_years, val_years, test_years)
        
        X_train, y_train, feature_cols = prepare_features(df_train, target, INCLUDE_VEGAS)
        X_val, y_val, _ = prepare_features(df_val, target, INCLUDE_VEGAS)
        X_test, y_test, _ = prepare_features(df_test, target, INCLUDE_VEGAS)
        
        X_val = X_val[X_train.columns]
        X_test = X_test[X_train.columns]
        
        X_train_sel, X_val_sel, X_test_sel, selected_features = select_features(
            X_train, y_train, X_val, X_test, method='correlation', k=75
        )
        
        # Train best model (XGBoost or RandomForest)
        if XGB_AVAILABLE:
            model = xgb.XGBRegressor(
                n_estimators=200, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                n_jobs=-1, random_state=42, verbosity=0
            )
        else:
            model = RandomForestRegressor(
                n_estimators=200, max_depth=15, n_jobs=-1, random_state=42
            )
        
        model.fit(X_train_sel, y_train)
        
        test_pred = model.predict(X_test_sel)
        test_metrics = evaluate_model(y_test, test_pred, f"Best_{target}")
        
        print(f"  {target} Test RMSE: {test_metrics['RMSE']:.3f}, R²: {test_metrics['R2']:.3f}")
        
        # Cleanup
        del df, df_train, df_val, df_test, X_train, X_val, X_test
        del y_train, y_val, y_test, model, test_pred
        clear_memory()
    
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print_memory_status("end of pipeline")