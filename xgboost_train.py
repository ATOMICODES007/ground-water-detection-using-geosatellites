import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import joblib

print("Loading Pre-Split Datasets...")
try:
    train_df = pd.read_csv('WRIS_TRAIN_V2.csv')
    test_df = pd.read_csv('WRIS_TEST_V2.csv')
except FileNotFoundError:
    print("Error: Run the splitter script first to generate the V2 CSVs.")
    exit()

# 1. DEFINE THE ENRICHED FEATURE MATRIX (Optimal 7 Non-Overlapping Features)
features = [
    'KNN_10',          # Spatial Interpolation (10 Neighbors)
    'precip_total',    # Clean Total Precipitation
    'Longitude',      # Raw Longitude coordinate
    'KNN_5',           # Spatial Interpolation (5 Neighbors)
    'elev_slope',      # Topographic elevation * slope interaction
    'clay_moist',      # Soil clay * soil moisture interaction
    'Month_Sin'        # Temporal Sin component
]
target = 'Groundwater_Level'

X_train = train_df[features]
y_train = train_df[target]
X_test = test_df[features]
y_test = test_df[target]

# 2. TRAIN THE HIGH-COMPLEXITY MODEL
print(f"Training Set: {X_train.shape[0]} rows | Testing Set: {X_test.shape[0]} rows")
print("\nTraining XGBoost V4 (Enriched Spatial Model)...")

model = xgb.XGBRegressor(
    n_estimators=600,         # Tuned to 600 estimators
    learning_rate=0.01,       
    max_depth=7,               # Optimized from 8 to 7 to prevent overfitting
    subsample=0.8,            
    colsample_bytree=0.8,     
    random_state=42,          
    missing=np.nan,  
              # Cleaned missing values represented by NaN
    min_child_weight=1.5,
    gamma=0.1,
    reg_alpha=0.5,
    reg_lambda=5.0            
)

model.fit(X_train, y_train)

# 3. EVALUATE TRUE PERFORMANCE
predictions = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n" + "="*45)
print("VERSION 4.0 ENRICHED MODEL METRICS")
print("="*45)
print(f"R-Squared (R2) Score:  {r2:.4f} ({r2*100:.1f}%)")
print(f"Root Mean Squared Error: {rmse:.4f} meters")
print("="*45)

# 4. EXPORT THE CORE BRAIN
joblib.dump(model, 'xgboost_gw_model_v4_enriched.joblib')
print("Model saved as 'xgboost_gw_model_v4_enriched.joblib'")

# 5. PLOT FEATURE IMPORTANCE
print("\nLaunching Matplotlib Viewer... Close the window to exit script.")
plt.figure(figsize=(12, 8))
xgb.plot_importance(model, importance_type='weight', max_num_features=15, 
                    title='Feature Importance (V4 Enriched Model)')
plt.tight_layout()
plt.show()