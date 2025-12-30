# College Football Score Prediction

A machine learning pipeline for predicting college football game scores using historical team performance, recruiting data, coaching metrics, and advanced statistics.

## Overview

This project builds regression models to predict individual game scores (home and away points) for college football games. It compares various ML approaches against the Vegas betting market baseline to evaluate model performance.

### Key Features

- **Temporal data splitting** to prevent look-ahead bias (train: 2015-2023, validation: 2024, test: 2025)
- **Rolling average features** (season, 3-game, 5-game) for all performance metrics
- **Multiple model architectures**: Linear, Tree-based (XGBoost, LightGBM, CatBoost), Neural Networks, and Ensembles
- **Vegas baseline comparison** to benchmark against market efficiency
- **Feature importance analysis** to understand predictive drivers

## Project Structure

```
├── CFB_Score_Prediction_Data_Prep.R    # Data collection and feature engineering
├── CFB_Filter.R                        # Feature filtering to remove leaky variables
├── cfb_score_prediction_models_optimized.py  # Model training and evaluation
├── Vegas_Baseline.py                   # Vegas lines baseline + model comparison
├── README.md                           # This file
└── outputs/
    ├── CFB_Score_Prediction_Dataset.csv    # Raw dataset
    ├── CFB_Score_Prediction_Clean.csv      # Filtered dataset (use this)
    ├── model_comparison_results.csv        # Model performance metrics
    └── feature_importance.png              # Feature importance visualization
```

## Data Pipeline

### 1. Data Collection (`CFB_Score_Prediction_Data_Prep.R`)

Collects data from the College Football Data API:

| Data Source | Description | Example Features |
|-------------|-------------|-----------------|
| Game Results | Final scores | `home_points`, `away_points` (targets) |
| Betting Lines | Vegas spreads/totals | `spread`, `over_under` (baseline only) |
| Team Talent | Recruiting rankings | `talent`, `blue_chip_ratio`, `five_star_count` |
| Coaching | Coach experience/record | `Coach_Winning_Pct`, `Years_Experience` |
| Team Stats | Offensive/defensive metrics | `ppa`, `success_rate`, `explosiveness` |
| Returning Production | Returning starters | `percent_ppa`, `total_ppa` |

### 2. Feature Engineering

**Rolling Averages** (lagged to prevent leakage):
- `*_season_avg` - Cumulative season average through prior week
- `*_last3_avg` - Rolling 3-game average
- `*_last5_avg` - Rolling 5-game average

**Differential Features**:
- `diff_*` - Home team metric minus away team metric

### 3. Feature Filtering (`CFB_Filter.R`)

Removes problematic features:
- ❌ Raw single-game stats (target leakage)
- ❌ Merge artifacts (`.x`, `.y` suffixes)
- ✅ Rolling averages only
- ✅ Static pre-season features (talent, coaching)

## Models Trained

| Model Type | Models |
|-----------|--------|
| **Linear** | OLS, Ridge, Lasso, ElasticNet |
| **Tree-Based** | Random Forest, XGBoost, LightGBM, CatBoost |
| **Neural Network** | MLP (various architectures), PyTorch NN |
| **Ensemble** | Stacking, Voting |

## Installation

### R Dependencies
```r
install.packages(c("cfbfastR", "tidyverse", "data.table", "RcppRoll"))
```

### Python Dependencies
```bash
pip install pandas numpy scikit-learn xgboost lightgbm catboost torch matplotlib seaborn tqdm
```

### API Key
Get a free API key from [CollegeFootballData.com](https://collegefootballdata.com/) and set:
```r
Sys.setenv(CFBD_API_KEY = "your_key_here")
```

## Usage

### Step 1: Prepare Data (R)
```r
source("CFB_Score_Prediction_Data_Prep.R")  # Creates CFB_Score_Prediction_Dataset.csv
source("CFB_Filter.R")                       # Creates CFB_Score_Prediction_Clean.csv
```

### Step 2: Train Models (Python)
```bash
python cfb_score_prediction_models_optimized.py
```

### Step 3: Compare to Vegas Baseline
```bash
python Vegas_Baseline.py
```

## Configuration

Edit `cfb_score_prediction_models_optimized.py`:

```python
DATA_PATH = "CFB_Score_Prediction_Clean.csv"
TARGET = "home_points"       # or "away_points", "total_points"
INCLUDE_VEGAS = False        # True to include Vegas as features (not recommended)
TUNE_MODELS = False          # True for hyperparameter tuning
TRAIN_NEURAL_NETS = True     # Set False for faster training
TEST_NUM_FEATURES = True     # Test different feature counts
DEFAULT_K = 75               # Number of features if not testing
```

## Results

### Model Performance (Home Points Prediction)

| Model | Validation RMSE | Test RMSE | Test R² |
|-------|-----------------|-----------|---------|
| **VotingEnsemble** | 11.94 | **12.02** | **0.214** |
| BayesianRidge | **11.93** | 12.35 | 0.170 |
| ElasticNet | 11.94 | 12.34 | 0.171 |
| Lasso | 11.96 | 12.32 | 0.174 |
| CatBoost | 12.02 | 12.16 | 0.196 |
| RandomForest | 12.09 | 12.08 | 0.206 |
| XGBoost | 12.20 | 12.33 | 0.172 |

### Multi-Target Performance

| Target | Test RMSE | Test R² |
|--------|-----------|---------|
| Home Points | 11.80 | 0.227 |
| Away Points | 11.08 | 0.226 |

### Key Findings

- **VotingEnsemble** generalizes best to unseen data despite not having the lowest validation error
- Linear models (BayesianRidge, ElasticNet) excel on validation but overfit slightly
- Optimal feature count: **100-150 features** (diminishing returns beyond)
- Away points are easier to predict than home points (lower RMSE)

### Interpretation Guide

- **RMSE < Vegas**: Model beats the market (rare!)
- **RMSE ≈ Vegas**: Model captures market efficiency
- **RMSE > Vegas**: Vegas is more accurate (typical)

## Feature Importance

Top predictive features (by correlation with target):

1. **Point Differential** (`diff_point_differential_season_avg`: 0.41) - Overall team strength
2. **Scoring Differential** (`diff_points_season_avg`: 0.34) - Offensive output gap
3. **Recent Form** (`diff_point_differential_last3_avg`: 0.33) - Momentum indicator
4. **Offensive Efficiency** (`diff_yards_per_play_season_avg`: 0.32) - Offensive efficiency gap
5. **Talent** (`diff_talent`: 0.31) - Roster talent differential
6. **Scoring Drives** (`diff_Offense_Scoring_Drive_Pct_season_avg`: 0.31) - Red zone efficiency

Run `python Vegas_Baseline.py` to generate `feature_importance.png`.

## Preventing Look-Ahead Bias

This project takes several steps to prevent data leakage:

1. **Temporal splitting**: Train on past seasons, validate/test on future seasons
2. **Lagged features**: All rolling stats use data from *prior* to game week
3. **Filtered features**: Removed raw single-game stats that could leak outcomes
4. **Vegas excluded**: Betting lines not used as features (only for baseline comparison)

## Limitations

- Requires minimum 4 weeks of season data for predictions
- FCS vs FBS matchups may have missing features
- Early-season predictions less reliable (small sample size)
- Does not account for injuries, weather, or motivation factors

## License

This project is for educational and research purposes only. Not intended for gambling.

## Acknowledgments

- Data provided by [College Football Data API](https://collegefootballdata.com/)
- Built with [cfbfastR](https://cfbfastR.sportsdataverse.org/)