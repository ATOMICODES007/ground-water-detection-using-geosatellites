# Agrihydro Monitor

## Project Overview

**Agrihydro Monitor** is a web-based groundwater monitoring and agricultural advisory system. It predicts the depth to the groundwater table for a geographic coordinate, identifies depletion risk, and provides pumping, recharge, drilling, and crop guidance.

### Repository Structure

* **Backend and API:** `app.py`
* **Model training:** `xgboost_train.py`
* **Feature engineering:** `data.py`
* **Saved model:** `xgboost_gw_model_v4_enriched.joblib`
* **Dataset files:** `WRIS_TRAIN_V2.csv`, `WRIS_TEST_V2.csv`, `V2_Master_Dataset_NEW.csv`
* **Frontend templates:** `templates/`
* **JavaScript:** `static/js/`
* **Styling:** `static/css/style.css`

---

## Problem Solved

Groundwater depletion is difficult to estimate quickly because measurements are geographically sparse and depend on many environmental factors.

The application addresses this by:

* Predicting groundwater depth from a latitude and longitude.
* Combining field measurements with live or simulated satellite-derived variables.
* Producing nominal, moderate-depletion, or critical-depletion warnings.
* Estimating the next six monthly groundwater levels.
* Advising farmers on pumping limits, recharge delay, drilling depth, and suitable crops.
* Displaying the prediction as an accessible dashboard instead of requiring separate hydrological tools.

> **Note:** Higher predicted depth is interpreted as greater depletion risk.

---

## Technology Stack

### Backend & Core Libraries
* **Backend:** Python
* **Web Framework:** Flask for routing and JSON API
* **Data Processing:** Pandas and NumPy
* **Regression:** XGBoost
* **Spatial Interpolation & Evaluation:** Scikit-learn (KNN interpolation and model evaluation)
* **Model Persistence:** Joblib for serialized model storage
* **Geospatial Data:** Google Earth Engine Python API
* **Geocoding:** Requests for OpenStreetMap Nominatim reverse geocoding

### Machine Learning Configuration
* **Algorithm:** XGBoost regressor
* **Estimators:** 600 decision-tree estimators
* **Learning Rate:** `0.01`
* **Max Depth:** `7`
* **Subsampling:** 80% row subsampling and 80% column subsampling
* **Regularization:** L1/L2 regularization and other XGBoost regularization parameters
* **Spatial Features:** Spatial KNN regression with 5 and 10 neighbors using inverse-distance-weighted Euclidean interpolation

---

## Data Sources

* **WRIS:** Groundwater observations
* **CGWB:** Groundwater observations (`cgwb-changes-in-depth-to-water-level.csv`)
* **Google Earth Engine Datasets:**
  * SRTM elevation and slope
  * ETOPO1 elevation fallback
  * OpenLandMap clay content
  * SMAP soil moisture
  * MODIS NDVI
  * MOD09 NDWI
  * ERA5-Land temperature
  * MCD12Q1 land cover
  * CHIRPS precipitation

---

## Methodology

### 1. Data Preparation
The master dataset contains **18,402 records** and includes:
* Coordinates
* Observation date
* Groundwater level
* Precipitation
* NDVI
* Temperature
* Soil moisture
* Elevation
* Land cover
* NDWI
* Slope
* Clay content

The historical data is divided into:
* **14,721 training rows**
* **3,681 test rows**
* An **80/20 random split** with `seed=42`
* Missing values represented as `-9999` are converted to `NaN`.

### 2. Spatial Feature Engineering
A KNN model estimates groundwater depth from nearby training wells:
* Latitude and longitude act as spatial coordinates.
* 5-neighbor and 10-neighbor inverse-distance predictions become model features.
* **Leakage Prevention:** Cross-validation prevents KNN target leakage during training:
  * Training rows are divided into five folds.
  * Groundwater values from validation folds are never used to generate their own validation features.
  * Standard full-training-fit predictions are then calculated for test coordinates.

### 3. Physical and Temporal Features
`data.py` adds interaction and derived features, including:
* Clay $\times$ soil moisture
* Elevation $\times$ slope
* Total precipitation over 30, 90, and 180 days
* Precipitation ratios
* Retention indices
* Soil-moisture/slope ratios
* NDVI–NDWI differences and ratios
* Cyclical month encoding with sine/cosine values

The final XGBoost model uses **seven enriched features**:
1. `KNN_10`
2. `precip_total`
3. `Longitude`
4. `KNN_5`
5. `elev_slope`
6. `clay_moist`
7. `Month_Sin`

### 4. XGBoost Training
`xgboost_train.py`:
* Loads the pre-separated train and test CSV files.
* Trains the XGBoost V4 enriched model.
* Evaluates on the unseen test set.
* Calculates $R^2$ and RMSE.
* Saves the trained model with Joblib.
* Generates an XGBoost feature-importance visualization.

> *Note:* Specific $R^2$ and RMSE values are not stored in the repository; the script prints them after execution.

### 5. Live Prediction
A dashboard request sends latitude and longitude to `/api/predict`.

The API:
1. Retrieves 180 days of satellite data at that coordinate.
2. Calculates 30-, 90-, and 180-day precipitation totals.
3. Retrieves soil, elevation, vegetation, water, temperature, and land-cover attributes.
4. Calculates five-neighbor and ten-neighbor groundwater estimates.
5. Builds the seven-feature XGBoost input vector.
6. Predicts groundwater depth.
7. Applies a minimum physical depth limit of `0.1 m`.
8. Produces a six-month seasonal forecast by changing the month sine feature.
9. Returns telemetry, charts, status, and advice as JSON.

### 6. Depletion Classification
The severity logic combines absolute depth with relative deviation from the regional KNN baseline:

| Predicted Depth | Risk Status |
| :--- | :--- |
| $\le 10\text{ m}$ | Nominal |
| $10\text{--}20\text{ m}$ | Nominal or Moderate, based on regional deviation |
| $20\text{--}40\text{ m}$ | Moderate or Critical, based on deviation |
| $> 40\text{ m}$ | Moderate or Critical, based on deviation |

The dashboard also uses this prediction for:
* Pumping-hour limits
* Recharge delays
* Suggested drilling depth
* Pumping-energy surcharges
* Crop recommendations
* Animated subsurface visualization

---

## Failure and Fallback Behavior

The system is resilient when Earth Engine or its authentication is unavailable:

* Earth Engine initialization can be disabled or unavailable.
* The API substitutes coordinate-aware simulated terrain and climate values.
* The model defaults to `8.34 m` if no model file is loaded.
* KNN falls back to fixed values if its training data cannot be loaded.
* Reverse geocoding returns `"Unknown Location"` when unavailable.
* The UI clearly reports whether GEE is `ONLINE`, `DEMO/FALLBACK`, or `DEMO/OFFLINE`.

> **Limitation:** One important limitation is that the `55%–145%` depth range is manually scaled and should not be interpreted as a statistically calibrated confidence interval.
