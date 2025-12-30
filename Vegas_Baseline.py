"""
================================================================================
                   VEGAS LINES BASELINE + MODEL COMPARISON
                   With Feature Importance Visualization
================================================================================

This script:
1. Calculates Vegas betting lines baseline metrics
2. Trains the best ML model (XGBoost) for comparison
3. Visualizes feature importance
4. Provides head-to-head comparison of Vegas vs ML predictions

Usage:
    python Vegas_Baseline.py
"""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Check for XGBoost
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("XGBoost not available. Install with: pip install xgboost")

# Check for LightGBM
try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

plt.style.use('seaborn-v0_8-whitegrid')


################################################################################
#                          HELPER FUNCTIONS                                     #
################################################################################

def detect_spread_convention(df):
    """
    Detect whether spread uses standard or inverted convention.
    
    Standard convention:
    - spread > 0: home team is UNDERDOG
    - spread < 0: home team is FAVORED
    - Formula: vegas_implied_home = (O/U / 2) - (spread / 2)
    """
    df_test = df.dropna(subset=['spread', 'over_under', 'home_points']).copy()
    
    if len(df_test) == 0:
        return 'standard', None
    
    # Test both formulas
    df_test['implied_standard'] = (df_test['over_under'] / 2) - (df_test['spread'] / 2)
    df_test['implied_inverted'] = (df_test['over_under'] / 2) + (df_test['spread'] / 2)
    
    rmse_standard = np.sqrt(((df_test['home_points'] - df_test['implied_standard'])**2).mean())
    rmse_inverted = np.sqrt(((df_test['home_points'] - df_test['implied_inverted'])**2).mean())
    
    df_test['actual_margin'] = df_test['home_points'] - df_test['away_points']
    corr = df_test['spread'].corr(df_test['actual_margin'])
    
    print("\n" + "=" * 70)
    print("SPREAD CONVENTION DETECTION")
    print("=" * 70)
    print(f"\n  RMSE with standard formula: {rmse_standard:.3f}")
    print(f"  RMSE with inverted formula: {rmse_inverted:.3f}")
    print(f"  Correlation(spread, actual_margin): {corr:.3f}")
    
    if rmse_inverted < rmse_standard - 1:
        convention = 'inverted'
        print(f"\n  ✓ Using INVERTED convention (spread > 0 = home favored)")
    else:
        convention = 'standard'
        print(f"\n  ✓ Using STANDARD convention (spread > 0 = home underdog)")
    
    return convention, {'rmse_standard': rmse_standard, 'rmse_inverted': rmse_inverted, 'corr': corr}


def calculate_vegas_implied(df, convention='standard'):
    """Calculate Vegas implied scores based on detected convention."""
    df = df.copy()
    if convention == 'inverted':
        df['vegas_implied_home'] = (df['over_under'] / 2) + (df['spread'] / 2)
        df['vegas_implied_away'] = (df['over_under'] / 2) - (df['spread'] / 2)
    else:
        df['vegas_implied_home'] = (df['over_under'] / 2) - (df['spread'] / 2)
        df['vegas_implied_away'] = (df['over_under'] / 2) + (df['spread'] / 2)
    return df


def evaluate_predictions(y_true, y_pred, label=""):
    """Calculate comprehensive evaluation metrics."""
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = np.array(y_true)[mask]
    y_pred = np.array(y_pred)[mask]
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    errors = np.abs(y_true - y_pred)
    within_3 = (errors <= 3).mean() * 100
    within_7 = (errors <= 7).mean() * 100
    within_10 = (errors <= 10).mean() * 100
    within_14 = (errors <= 14).mean() * 100
    
    return {
        'Label': label,
        'N': len(y_true),
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'Within_3': within_3,
        'Within_7': within_7,
        'Within_10': within_10,
        'Within_14': within_14
    }


def print_metrics(metrics, indent=2):
    """Pretty print evaluation metrics."""
    pad = " " * indent
    print(f"\n{pad}{metrics['Label']} (n={metrics['N']:,})")
    print(f"{pad}{'-' * 45}")
    print(f"{pad}RMSE:  {metrics['RMSE']:.3f} points")
    print(f"{pad}MAE:   {metrics['MAE']:.3f} points")
    print(f"{pad}R²:    {metrics['R2']:.3f}")
    print(f"{pad}Within 3 pts:  {metrics['Within_3']:.1f}%")
    print(f"{pad}Within 7 pts:  {metrics['Within_7']:.1f}% (1 TD)")
    print(f"{pad}Within 10 pts: {metrics['Within_10']:.1f}%")
    print(f"{pad}Within 14 pts: {metrics['Within_14']:.1f}% (2 TDs)")


def prepare_features(df, target='home_points', include_vegas=False):
    """Prepare feature matrix and target vector."""
    
    exclude_cols = [
        'game_id', 'start_date', 'home_team', 'away_team',
        'home_conference', 'away_conference', 'data_split', 'season', 'week',
        'home_points', 'away_points', 'total_points', 'point_spread'
    ]
    
    vegas_cols = ['spread', 'over_under', 'vegas_implied_home', 
                  'vegas_implied_away', 'home_is_favorite']
    
    if not include_vegas:
        exclude_cols.extend(vegas_cols)
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    numeric_feature_cols = [col for col in feature_cols 
                           if df[col].dtype in ['int64', 'float64', 'int32', 'float32']]
    
    X = df[numeric_feature_cols].copy()
    y = df[target].copy()
    
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    
    return X, y, numeric_feature_cols


def select_features_by_correlation(X_train, y_train, k=75):
    """Select top k features by correlation with target."""
    correlations = X_train.corrwith(pd.Series(y_train)).abs()
    correlations = correlations.dropna()
    k_actual = min(k, len(correlations))
    top_features = correlations.nlargest(k_actual)
    return top_features.index.tolist(), top_features


################################################################################
#                          FEATURE IMPORTANCE VISUALIZATION                     #
################################################################################

def plot_feature_importance(model, feature_names, top_n=25, title="Feature Importance", 
                           save_path="feature_importance.png"):
    """
    Create comprehensive feature importance visualization.
    
    Parameters:
    -----------
    model : trained model
        Must have feature_importances_ attribute (tree-based models)
    feature_names : list
        List of feature names
    top_n : int
        Number of top features to display
    title : str
        Plot title
    save_path : str
        Path to save the figure
    """
    
    # Get feature importances
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        print("Model does not have feature_importances_ attribute")
        return None
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    # Get top N features
    top_features = importance_df.head(top_n)
    
    # Create figure with multiple subplots
    fig = plt.figure(figsize=(16, 12))
    
    # Plot 1: Horizontal bar chart of top features
    ax1 = fig.add_subplot(2, 2, 1)
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(top_features)))
    bars = ax1.barh(range(len(top_features)), top_features['Importance'].values, color=colors)
    ax1.set_yticks(range(len(top_features)))
    ax1.set_yticklabels(top_features['Feature'].values, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel('Importance Score')
    ax1.set_title(f'Top {top_n} Features by Importance', fontsize=12, fontweight='bold')
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, top_features['Importance'].values)):
        ax1.text(val + 0.001, bar.get_y() + bar.get_height()/2, 
                f'{val:.4f}', va='center', fontsize=8)
    
    # Plot 2: Feature importance by category
    ax2 = fig.add_subplot(2, 2, 2)
    
    # Categorize features
    categories = {
        'Offensive Stats': [],
        'Defensive Stats': [],
        'Talent/Recruiting': [],
        'Coaching': [],
        'Differential': [],
        'Other': []
    }
    
    for feat, imp in zip(importance_df['Feature'], importance_df['Importance']):
        feat_lower = feat.lower()
        if feat.startswith('diff_'):
            categories['Differential'].append(imp)
        elif any(x in feat_lower for x in ['talent', 'blue_chip', 'star', 'rating', 'recruit']):
            categories['Talent/Recruiting'].append(imp)
        elif any(x in feat_lower for x in ['coach', 'winning_pct', 'experience']):
            categories['Coaching'].append(imp)
        elif any(x in feat_lower for x in ['offense', 'rushing', 'passing', 'ppa', 'epa', 'success']):
            categories['Offensive Stats'].append(imp)
        elif any(x in feat_lower for x in ['defense', 'allowed', 'havoc']):
            categories['Defensive Stats'].append(imp)
        else:
            categories['Other'].append(imp)
    
    # Calculate total importance by category
    category_totals = {k: sum(v) for k, v in categories.items() if len(v) > 0}
    cats = list(category_totals.keys())
    totals = list(category_totals.values())
    
    colors_cat = ['#2ecc71', '#e74c3c', '#3498db', '#9b59b6', '#f39c12', '#95a5a6']
    ax2.pie(totals, labels=cats, autopct='%1.1f%%', colors=colors_cat[:len(cats)], startangle=90)
    ax2.set_title('Feature Importance by Category', fontsize=12, fontweight='bold')
    
    # Plot 3: Cumulative importance
    ax3 = fig.add_subplot(2, 2, 3)
    cumulative = np.cumsum(importance_df['Importance'].values) / importance_df['Importance'].sum()
    ax3.plot(range(1, len(cumulative) + 1), cumulative * 100, 'b-', linewidth=2)
    ax3.axhline(y=80, color='r', linestyle='--', label='80% threshold')
    ax3.axhline(y=95, color='g', linestyle='--', label='95% threshold')
    
    # Find number of features for thresholds
    n_80 = np.argmax(cumulative >= 0.80) + 1
    n_95 = np.argmax(cumulative >= 0.95) + 1
    ax3.axvline(x=n_80, color='r', linestyle=':', alpha=0.5)
    ax3.axvline(x=n_95, color='g', linestyle=':', alpha=0.5)
    
    ax3.set_xlabel('Number of Features')
    ax3.set_ylabel('Cumulative Importance (%)')
    ax3.set_title('Cumulative Feature Importance', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.annotate(f'{n_80} features for 80%', xy=(n_80, 80), xytext=(n_80+10, 75),
                fontsize=9, arrowprops=dict(arrowstyle='->', color='red'))
    ax3.annotate(f'{n_95} features for 95%', xy=(n_95, 95), xytext=(n_95+10, 90),
                fontsize=9, arrowprops=dict(arrowstyle='->', color='green'))
    
    # Plot 4: Top features detail table
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis('off')
    
    # Create table data
    table_data = []
    for i, (feat, imp) in enumerate(zip(top_features['Feature'].values[:15], 
                                         top_features['Importance'].values[:15])):
        pct = imp / importance_df['Importance'].sum() * 100
        table_data.append([i+1, feat[:40], f'{imp:.4f}', f'{pct:.2f}%'])
    
    table = ax4.table(cellText=table_data,
                      colLabels=['Rank', 'Feature', 'Importance', '% of Total'],
                      loc='center',
                      cellLoc='left',
                      colWidths=[0.08, 0.55, 0.18, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    
    # Style header
    for i in range(4):
        table[(0, i)].set_facecolor('#3498db')
        table[(0, i)].set_text_props(color='white', fontweight='bold')
    
    ax4.set_title('Top 15 Features Detail', fontsize=12, fontweight='bold', pad=20)
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"\n  Feature importance visualization saved to: {save_path}")
    
    return importance_df


################################################################################
#                          MAIN COMPARISON FUNCTION                             #
################################################################################

def main():
    """Main evaluation and comparison function."""
    
    print("=" * 70)
    print("VEGAS BASELINE + ML MODEL COMPARISON")
    print("With Feature Importance Analysis")
    print("=" * 70)
    
    # =========================================================================
    # LOAD DATA
    # =========================================================================
    
    data_files = [
        "CFB_Score_Prediction_Clean.csv",
        "CFB_Score_Prediction_Dataset.csv"
    ]
    
    df = None
    for file in data_files:
        try:
            df = pd.read_csv(file)
            print(f"\nLoaded: {file}")
            print(f"Total games: {len(df):,}")
            break
        except FileNotFoundError:
            continue
    
    if df is None:
        print("ERROR: Could not find data file. Please run R scripts first.")
        return
    
    # Check for required columns
    required_cols = ['home_points', 'away_points', 'spread', 'over_under', 'season']
    missing = [c for c in required_cols if c not in df.columns]
    
    if missing:
        print(f"ERROR: Missing required columns: {missing}")
        return
    
    # =========================================================================
    # VEGAS BASELINE
    # =========================================================================
    
    # Detect spread convention
    convention, conv_stats = detect_spread_convention(df)
    df = calculate_vegas_implied(df, convention)
    
    # Filter to valid games
    df_vegas = df.dropna(subset=['spread', 'over_under'])
    df_vegas = df_vegas[df_vegas['season'] >= 2017]
    print(f"\nGames with Vegas lines (2017+): {len(df_vegas):,}")
    
    # Split data - detect years from data
    all_years = sorted(df_vegas['season'].unique())
    test_year = all_years[-1]  # Most recent year
    val_year = all_years[-2] if len(all_years) > 1 else test_year
    train_years = [y for y in all_years if y < val_year]
    
    train_df = df_vegas[df_vegas['season'].isin(train_years)]
    val_df = df_vegas[df_vegas['season'] == val_year]
    test_df = df_vegas[df_vegas['season'] == test_year]
    
    print(f"\nData splits:")
    print(f"  Training ({min(train_years)}-{max(train_years)}): {len(train_df):,} games")
    print(f"  Validation ({val_year}):    {len(val_df):,} games")
    print(f"  Test ({test_year}):          {len(test_df):,} games")
    
    # Vegas baseline metrics
    print("\n" + "=" * 70)
    print("VEGAS BASELINE PERFORMANCE")
    print("=" * 70)
    
    vegas_results = {}
    
    if len(val_df) > 0:
        vegas_val = evaluate_predictions(
            val_df['home_points'].values,
            val_df['vegas_implied_home'].values,
            f"Vegas → Home Points ({val_year} Validation)"
        )
        print_metrics(vegas_val)
        vegas_results['val'] = vegas_val
    
    if len(test_df) > 0:
        vegas_test = evaluate_predictions(
            test_df['home_points'].values,
            test_df['vegas_implied_home'].values,
            f"Vegas → Home Points ({test_year} Test)"
        )
        print_metrics(vegas_test)
        vegas_results['test'] = vegas_test
    
    # =========================================================================
    # TRAIN BEST ML MODEL (VotingEnsemble - best test performance)
    # =========================================================================
    
    if not XGB_AVAILABLE:
        print("\n⚠ XGBoost not available. Skipping ML model comparison.")
        return
    
    print("\n" + "=" * 70)
    print("TRAINING BEST ML MODEL (VotingEnsemble)")
    print("=" * 70)
    
    # Prepare features
    target = 'home_points'
    X_train, y_train, feature_cols = prepare_features(train_df, target, include_vegas=False)
    X_val, y_val, _ = prepare_features(val_df, target, include_vegas=False)
    X_test, y_test, _ = prepare_features(test_df, target, include_vegas=False)
    
    # Align columns
    common_cols = [c for c in X_train.columns if c in X_val.columns and c in X_test.columns]
    X_train = X_train[common_cols]
    X_val = X_val[common_cols]
    X_test = X_test[common_cols]
    
    print(f"\n  Total available features: {len(common_cols)}")
    
    # Feature selection
    selected_features, feature_corrs = select_features_by_correlation(X_train, y_train, k=75)
    
    print(f"  Selected top 75 features by correlation")
    print(f"\n  Top 10 features:")
    for i, (feat, corr) in enumerate(feature_corrs.head(10).items()):
        print(f"    {i+1:2d}. {feat}: {corr:.4f}")
    
    X_train_sel = X_train[selected_features].values
    X_val_sel = X_val[selected_features].values
    X_test_sel = X_test[selected_features].values
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_sel)
    X_val_scaled = scaler.transform(X_val_sel)
    X_test_scaled = scaler.transform(X_test_sel)
    
    # Train models for ensemble
    print("\n  Training VotingEnsemble components...")
    
    from sklearn.linear_model import BayesianRidge, ElasticNet, Ridge
    from sklearn.ensemble import RandomForestRegressor, VotingRegressor
    
    # Component models (based on user's best performers)
    xgb_model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=42,
        verbosity=0
    )
    
    ridge_model = Ridge(alpha=1.0, random_state=42)
    bayesian_model = BayesianRidge()
    elasticnet_model = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42, max_iter=2000)
    rf_model = RandomForestRegressor(n_estimators=150, max_depth=15, n_jobs=-1, random_state=42)
    
    # Build VotingEnsemble
    ensemble_model = VotingRegressor(
        estimators=[
            ('xgb', xgb_model),
            ('ridge', ridge_model),
            ('bayesian', bayesian_model),
            ('elasticnet', elasticnet_model),
            ('rf', rf_model)
        ],
        n_jobs=-1
    )
    
    print("    Training Ridge...")
    print("    Training BayesianRidge...")
    print("    Training ElasticNet...")
    print("    Training RandomForest...")
    print("    Training XGBoost...")
    print("    Combining into VotingEnsemble...")
    
    ensemble_model.fit(X_train_scaled, y_train)
    
    # Predictions
    val_pred = ensemble_model.predict(X_val_scaled)
    test_pred = ensemble_model.predict(X_test_scaled)
    
    # Also train standalone XGBoost for feature importance
    xgb_standalone = xgb.XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42, verbosity=0
    )
    xgb_standalone.fit(X_train_sel, y_train)
    
    # ML model metrics
    print("\n" + "=" * 70)
    print("ML MODEL PERFORMANCE (VotingEnsemble)")
    print("=" * 70)
    
    ml_results = {}
    
    if len(val_df) > 0:
        ml_val = evaluate_predictions(y_val, val_pred, "VotingEnsemble → Home Points (Validation)")
        print_metrics(ml_val)
        ml_results['val'] = ml_val
    
    if len(test_df) > 0:
        ml_test = evaluate_predictions(y_test, test_pred, "VotingEnsemble → Home Points (Test)")
        print_metrics(ml_test)
        ml_results['test'] = ml_test
    
    # =========================================================================
    # FEATURE IMPORTANCE VISUALIZATION
    # =========================================================================
    
    print("\n" + "=" * 70)
    print("FEATURE IMPORTANCE ANALYSIS (from XGBoost component)")
    print("=" * 70)
    
    importance_df = plot_feature_importance(
        xgb_standalone,
        selected_features,
        top_n=25,
        title="XGBoost Feature Importance - CFB Score Prediction",
        save_path="feature_importance.png"
    )
    
    # Print top features
    if importance_df is not None:
        print("\n  Top 15 Most Important Features:")
        print("  " + "-" * 50)
        for i, row in importance_df.head(15).iterrows():
            pct = row['Importance'] / importance_df['Importance'].sum() * 100
            print(f"    {importance_df.index.get_loc(i)+1:2d}. {row['Feature'][:40]:<40} {row['Importance']:.4f} ({pct:.1f}%)")
    
    # =========================================================================
    # HEAD-TO-HEAD COMPARISON
    # =========================================================================
    
    print("\n" + "=" * 70)
    print("HEAD-TO-HEAD COMPARISON: VEGAS vs ML MODEL")
    print("=" * 70)
    
    comparison_data = []
    
    if 'val' in vegas_results and 'val' in ml_results:
        comparison_data.append({
            'Dataset': f'{val_year} Validation',
            'Vegas_RMSE': vegas_results['val']['RMSE'],
            'ML_RMSE': ml_results['val']['RMSE'],
            'Vegas_MAE': vegas_results['val']['MAE'],
            'ML_MAE': ml_results['val']['MAE'],
            'Vegas_R2': vegas_results['val']['R2'],
            'ML_R2': ml_results['val']['R2'],
            'Vegas_Within7': vegas_results['val']['Within_7'],
            'ML_Within7': ml_results['val']['Within_7']
        })
    
    if 'test' in vegas_results and 'test' in ml_results:
        comparison_data.append({
            'Dataset': f'{test_year} Test',
            'Vegas_RMSE': vegas_results['test']['RMSE'],
            'ML_RMSE': ml_results['test']['RMSE'],
            'Vegas_MAE': vegas_results['test']['MAE'],
            'ML_MAE': ml_results['test']['MAE'],
            'Vegas_R2': vegas_results['test']['R2'],
            'ML_R2': ml_results['test']['R2'],
            'Vegas_Within7': vegas_results['test']['Within_7'],
            'ML_Within7': ml_results['test']['Within_7']
        })
    
    if comparison_data:
        comp_df = pd.DataFrame(comparison_data)
        
        print("\n  RMSE Comparison (lower is better):")
        print("  " + "-" * 55)
        for _, row in comp_df.iterrows():
            diff = row['ML_RMSE'] - row['Vegas_RMSE']
            winner = "Vegas" if diff > 0 else "ML" if diff < 0 else "Tie"
            symbol = "🏆" if winner == "ML" else "  "
            print(f"    {row['Dataset']:<20} Vegas: {row['Vegas_RMSE']:.3f}  |  ML: {row['ML_RMSE']:.3f}  |  Diff: {diff:+.3f} {symbol}")
        
        print("\n  MAE Comparison (lower is better):")
        print("  " + "-" * 55)
        for _, row in comp_df.iterrows():
            diff = row['ML_MAE'] - row['Vegas_MAE']
            winner = "Vegas" if diff > 0 else "ML" if diff < 0 else "Tie"
            symbol = "🏆" if winner == "ML" else "  "
            print(f"    {row['Dataset']:<20} Vegas: {row['Vegas_MAE']:.3f}  |  ML: {row['ML_MAE']:.3f}  |  Diff: {diff:+.3f} {symbol}")
        
        print("\n  R² Comparison (higher is better):")
        print("  " + "-" * 55)
        for _, row in comp_df.iterrows():
            diff = row['ML_R2'] - row['Vegas_R2']
            winner = "ML" if diff > 0 else "Vegas" if diff < 0 else "Tie"
            symbol = "🏆" if winner == "ML" else "  "
            print(f"    {row['Dataset']:<20} Vegas: {row['Vegas_R2']:.3f}  |  ML: {row['ML_R2']:.3f}  |  Diff: {diff:+.3f} {symbol}")
        
        print("\n  Within 7 Points % (higher is better):")
        print("  " + "-" * 55)
        for _, row in comp_df.iterrows():
            diff = row['ML_Within7'] - row['Vegas_Within7']
            winner = "ML" if diff > 0 else "Vegas" if diff < 0 else "Tie"
            symbol = "🏆" if winner == "ML" else "  "
            print(f"    {row['Dataset']:<20} Vegas: {row['Vegas_Within7']:.1f}%  |  ML: {row['ML_Within7']:.1f}%  |  Diff: {diff:+.1f}% {symbol}")
        
        # Save comparison
        comp_df.to_csv('vegas_vs_ml_comparison.csv', index=False)
        print("\n  Comparison saved to: vegas_vs_ml_comparison.csv")
    
    # =========================================================================
    # VISUALIZATION: VEGAS vs ML
    # =========================================================================
    
    print("\n" + "=" * 70)
    print("GENERATING COMPARISON VISUALIZATIONS")
    print("=" * 70)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Plot 1: Prediction vs Actual (Validation)
    ax1 = axes[0, 0]
    if len(val_df) > 0:
        ax1.scatter(val_df['home_points'], val_df['vegas_implied_home'], 
                   alpha=0.4, label='Vegas', color='blue', s=30)
        ax1.scatter(y_val, val_pred, alpha=0.4, label='VotingEnsemble', color='red', s=30)
        
        # Perfect prediction line
        min_val = min(val_df['home_points'].min(), y_val.min())
        max_val = max(val_df['home_points'].max(), y_val.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'k--', label='Perfect')
        
        ax1.set_xlabel('Actual Home Points')
        ax1.set_ylabel('Predicted Home Points')
        ax1.set_title('Predictions vs Actual (Validation)')
        ax1.legend()
    
    # Plot 2: Prediction vs Actual (Test)
    ax2 = axes[0, 1]
    if len(test_df) > 0:
        ax2.scatter(test_df['home_points'], test_df['vegas_implied_home'], 
                   alpha=0.4, label='Vegas', color='blue', s=30)
        ax2.scatter(y_test, test_pred, alpha=0.4, label='VotingEnsemble', color='red', s=30)
        
        min_val = min(test_df['home_points'].min(), y_test.min())
        max_val = max(test_df['home_points'].max(), y_test.max())
        ax2.plot([min_val, max_val], [min_val, max_val], 'k--', label='Perfect')
        
        ax2.set_xlabel('Actual Home Points')
        ax2.set_ylabel('Predicted Home Points')
        ax2.set_title('Predictions vs Actual (Test)')
        ax2.legend()
    
    # Plot 3: Error Distribution
    ax3 = axes[1, 0]
    if len(test_df) > 0:
        vegas_errors = test_df['home_points'].values - test_df['vegas_implied_home'].values
        ml_errors = y_test - test_pred
        
        ax3.hist(vegas_errors, bins=30, alpha=0.5, label=f'Vegas (std={np.std(vegas_errors):.2f})', 
                color='blue', density=True)
        ax3.hist(ml_errors, bins=30, alpha=0.5, label=f'VotingEnsemble (std={np.std(ml_errors):.2f})', 
                color='red', density=True)
        
        ax3.axvline(x=0, color='black', linestyle='--')
        ax3.set_xlabel('Prediction Error (Actual - Predicted)')
        ax3.set_ylabel('Density')
        ax3.set_title('Error Distribution (Test)')
        ax3.legend()
    
    # Plot 4: RMSE Comparison Bar Chart
    ax4 = axes[1, 1]
    if comparison_data:
        x = np.arange(len(comparison_data))
        width = 0.35
        
        vegas_rmse = [d['Vegas_RMSE'] for d in comparison_data]
        ml_rmse = [d['ML_RMSE'] for d in comparison_data]
        labels = [d['Dataset'] for d in comparison_data]
        
        bars1 = ax4.bar(x - width/2, vegas_rmse, width, label='Vegas', color='blue', alpha=0.7)
        bars2 = ax4.bar(x + width/2, ml_rmse, width, label='VotingEnsemble', color='red', alpha=0.7)
        
        ax4.set_ylabel('RMSE')
        ax4.set_title('RMSE Comparison: Vegas vs VotingEnsemble')
        ax4.set_xticks(x)
        ax4.set_xticklabels(labels)
        ax4.legend()
        
        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax4.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
        for bar in bars2:
            height = bar.get_height()
            ax4.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('vegas_vs_ml_comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print("  Comparison visualization saved to: vegas_vs_ml_comparison.png")
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    print("\n  Key Findings:")
    if comparison_data:
        test_data = [d for d in comparison_data if 'Test' in d['Dataset']]
        if test_data:
            td = test_data[0]
            if td['ML_RMSE'] < td['Vegas_RMSE']:
                print(f"  🏆 ML MODEL BEATS VEGAS by {td['Vegas_RMSE'] - td['ML_RMSE']:.3f} RMSE on test set!")
            elif td['ML_RMSE'] > td['Vegas_RMSE']:
                print(f"  Vegas outperforms ML model by {td['ML_RMSE'] - td['Vegas_RMSE']:.3f} RMSE on test set")
                print("  (This is expected - Vegas lines are extremely efficient)")
            else:
                print("  ML model matches Vegas performance!")
    
    print("\n  Files Generated:")
    print("    • feature_importance.png - Feature importance visualization")
    print("    • vegas_vs_ml_comparison.png - Head-to-head comparison plots")
    print("    • vegas_vs_ml_comparison.csv - Comparison metrics")
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()