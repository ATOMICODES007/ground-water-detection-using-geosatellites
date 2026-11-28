from flask import Flask, render_template, jsonify, request
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.neighbors import KNeighborsRegressor
import joblib
import datetime
import os
import json
import ee
import requests as http_requests

app = Flask(__name__)

# --- GOOGLE EARTH ENGINE INITIALIZATION ---
print("Initializing Google Earth Engine...")
GEE_INITIALIZED = False
GEE_ERROR_MSG = ""

# Try loading project ID from gee_config.json if it exists
project_id = None
if os.path.exists('gee_config.json'):
    try:
        with open('gee_config.json') as f:
            config = json.load(f)
            project_id = config.get('project_id')
    except Exception as e:
        print(f"Warning: Failed to parse gee_config.json: {e}")

try:
    if project_id:
        ee.Initialize(project=project_id)
    else:
        ee.Initialize()
    GEE_INITIALIZED = True
    print("Google Earth Engine initialized successfully!")
except Exception as e:
    GEE_ERROR_MSG = str(e)
    print(f"Warning: Earth Engine API initialization failed: {e}")
    print("Dashboard will run in demo/fallback mode if GEE is not initialized.")

# --- LOAD SPATIAL KNN DATA & TRAINED MODEL ---
print("Loading spatial datasets and training KNN regressors...")
try:
    train_df = pd.read_csv('WRIS_TRAIN_V2.csv')
    # Use clean data (replace -9999 with NaN, then drop na for coordinates/targets)
    train_clean = train_df.replace(-9999, np.nan).dropna(subset=['Latitude', 'Longitude', 'Groundwater_Level'])
    
    coords_train = train_clean[['Latitude', 'Longitude']].values
    y_train = train_clean['Groundwater_Level'].values
    
    # Pre-fit KNN models for quick coordinate interpolation
    knn_5 = KNeighborsRegressor(n_neighbors=5, weights='distance', metric='euclidean')
    knn_5.fit(coords_train, y_train)
    
    knn_10 = KNeighborsRegressor(n_neighbors=10, weights='distance', metric='euclidean')
    knn_10.fit(coords_train, y_train)
    print("KNN regressors trained successfully.")
except Exception as e:
    print(f"Error loading WRIS training set for KNN: {e}")
    knn_5, knn_10 = None, None

print("Loading trained XGBoost model...")
try:
    model = joblib.load('xgboost_gw_model_v4_enriched.joblib')
    print("XGBoost model loaded successfully.")
except Exception as e:
    print(f"Error loading XGBoost model: {e}")
    model = None


# --- GEE DATA RETRIEVAL FUNCTION ---
# --- GEE DATA RETRIEVAL FUNCTION ---
def get_gee_attributes(lat, lon):
    if not GEE_INITIALIZED:
        raise Exception("Earth Engine is not initialized. Make sure to authenticate and set project ID.")
        
    point = ee.Geometry.Point([lon, lat])
    end_date = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=180)
    
    end_date_str = end_date.strftime('%Y-%m-%d')
    start_date_str = start_date.strftime('%Y-%m-%d')
    
    # 1. Elevation and Slope (SRTM or polar/ocean fallback)
    elevation = None
    slope_val = None
    try:
        srtm = ee.Image('USGS/SRTMGL1_003')
        slope = ee.Terrain.slope(srtm)
        elevation = srtm.reduceRegion(ee.Reducer.mean(), point, 30).get('elevation').getInfo()
        slope_val = slope.reduceRegion(ee.Reducer.mean(), point, 30).get('slope').getInfo()
    except Exception as e:
        print(f"SRTM fetch failed: {e}")
        
    # ETOPO1 global bedrock fallback for polar regions/oceans (like Antarctica)
    if elevation is None:
        try:
            etopo = ee.Image('NOAA/NGDC/ETOPO1')
            elevation = etopo.reduceRegion(ee.Reducer.mean(), point, 1000).get('bedrock').getInfo()
        except Exception:
            elevation = 0.0
            
    if slope_val is None:
        slope_val = 0.0

    # 2. Clay Content
    clay_content = None
    try:
        clay_img = ee.Image('OpenLandMap/SOL/SOL_CLAY-FRACTION_USDA-3A1A1A_M/v02').select('b0')
        clay_content = clay_img.reduceRegion(ee.Reducer.mean(), point, 250).get('b0').getInfo()
    except Exception:
        pass
    if clay_content is None:
        clay_content = 0.0 if abs(lat) > 60 else 30.0

    # 3. Soil Moisture
    soil_moisture = None
    try:
        smap_coll = ee.ImageCollection('NASA_USDA/HSL/SMAP10KM_soil_moisture') \
                      .filterDate(start_date_str, end_date_str) \
                      .sort('system:time_start', False)
        smap_img = smap_coll.first()
        if smap_img:
            soil_moisture = smap_img.reduceRegion(ee.Reducer.mean(), point, 10000).get('susm').getInfo()
    except Exception:
        pass
    if soil_moisture is None:
        soil_moisture = 0.0

    # 4. NDVI & NDWI
    ndvi = None
    ndwi = None
    try:
        modis_coll = ee.ImageCollection('MODIS/061/MOD13A2') \
                       .filterDate(start_date_str, end_date_str) \
                       .sort('system:time_start', False)
        modis_img = modis_coll.first()
        if modis_img:
            raw_ndvi = modis_img.reduceRegion(ee.Reducer.mean(), point, 1000).get('NDVI').getInfo()
            if raw_ndvi is not None:
                ndvi = raw_ndvi * 0.0001
    except Exception:
        pass
    if ndvi is None:
        # Ice/snow is around -0.1 to 0.0
        ndvi = -0.05 if abs(lat) > 60 else 0.1
        
    try:
        mod09_coll = ee.ImageCollection('MODIS/061/MOD09A1') \
                       .filterDate(start_date_str, end_date_str) \
                       .sort('system:time_start', False)
        mod09_img = mod09_coll.first()
        if mod09_img:
            ndwi_img = mod09_img.normalizedDifference(['sur_refl_b04', 'sur_refl_b02'])
            ndwi = ndwi_img.reduceRegion(ee.Reducer.mean(), point, 500).get('nd').getInfo()
    except Exception:
        pass
    if ndwi is None:
        ndwi = 0.0

    # 5. Air Temperature (ERA5-Land - Global)
    temp_k = None
    try:
        temp_coll = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR') \
                      .filterDate(start_date_str, end_date_str) \
                      .sort('system:time_start', False)
        temp_img = temp_coll.first()
        if temp_img:
            temp_k = temp_img.reduceRegion(ee.Reducer.mean(), point, 10000).get('temperature_2m').getInfo()
    except Exception:
        pass
    if temp_k is None:
        # Physical latitude temperature model fallback (Equator: 300K, Poles: 225K)
        temp_k = 300.0 - 0.83 * abs(lat)

    # 6. Land Cover
    lc = None
    try:
        lc_img = ee.ImageCollection('MODIS/061/MCD12Q1').sort('system:time_start', False).first()
        if lc_img:
            lc = lc_img.reduceRegion(ee.Reducer.mean(), point, 500).get('LC_Type1').getInfo()
    except Exception:
        pass
    if lc is None:
        # 15 is snow/ice in IGBP
        lc = 15.0 if abs(lat) > 60 else 12.0

    # 7. Precipitation (CHIRPS - only 50N to 50S)
    precip_30 = None
    precip_90 = None
    precip_180 = None
    try:
        chirps_coll = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
        date_30 = end_date - datetime.timedelta(days=30)
        date_90 = end_date - datetime.timedelta(days=90)
        
        precip_30 = chirps_coll.filterDate(date_30.strftime('%Y-%m-%d'), end_date_str).sum().reduceRegion(ee.Reducer.sum(), point, 5000).get('precipitation').getInfo()
        precip_90 = chirps_coll.filterDate(date_90.strftime('%Y-%m-%d'), end_date_str).sum().reduceRegion(ee.Reducer.sum(), point, 5000).get('precipitation').getInfo()
        precip_180 = chirps_coll.filterDate(start_date_str, end_date_str).sum().reduceRegion(ee.Reducer.sum(), point, 5000).get('precipitation').getInfo()
    except Exception:
        pass
        
    if precip_30 is None: precip_30 = 0.0
    if precip_90 is None: precip_90 = 0.0
    if precip_180 is None: precip_180 = 0.0

    # Query monthly precipitation for the liveChart
    monthly_precip = []
    monthly_labels = []
    for i in reversed(range(6)):
        m_start = end_date - datetime.timedelta(days=(i+1)*30)
        m_end = end_date - datetime.timedelta(days=i*30)
        p_val = None
        try:
            chirps_coll = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
            p_val = chirps_coll.filterDate(m_start.strftime('%Y-%m-%d'), m_end.strftime('%Y-%m-%d')).sum().reduceRegion(ee.Reducer.sum(), point, 5000).get('precipitation').getInfo()
        except Exception:
            pass
        p_val = p_val if p_val is not None else 0.0
        monthly_precip.append(p_val)
        monthly_labels.append(m_start.strftime('%b'))

    return {
        'Elevation': elevation if elevation is not None else 0.0,
        'Slope': slope_val if slope_val is not None else 0.0,
        'Clay_Content': clay_content if clay_content is not None else 0.0,
        'RootZone_Soil_Moisture': soil_moisture if soil_moisture is not None else 0.0,
        'NDVI': ndvi if ndvi is not None else 0.0,
        'NDWI': ndwi if ndwi is not None else 0.0,
        'Air_Temp_Kelvin': temp_k if temp_k is not None else 273.15,
        'Land_Cover': lc if lc is not None else 15.0,
        'Precip_30d': precip_30 if precip_30 is not None else 0.0,
        'Precip_90d': precip_90 if precip_90 is not None else 0.0,
        'Precip_180d': precip_180 if precip_180 is not None else 0.0,
        'monthly_precip': monthly_precip,
        'monthly_labels': monthly_labels
    }


# --- REVERSE GEOCODING ---
def reverse_geocode(lat, lon):
    """Use OpenStreetMap Nominatim to get human-readable place name from coordinates."""
    try:
        url = f"https://nominatim.openstreetmap.org/reverse?lat={lat}&lon={lon}&format=json"
        headers = {"User-Agent": "AgrihydroMonitor/1.0 (educational project)"}
        resp = http_requests.get(url, headers=headers, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            addr = data.get("address", {})
            # Build a meaningful place name: prefer city/town/village, then state, then country
            parts = []
            for key in ["city", "town", "village", "county", "state_district", "state"]:
                if addr.get(key):
                    parts.append(addr[key])
                    break
            if addr.get("country"):
                parts.append(addr["country"])
            return ", ".join(parts) if parts else "Unknown Location"
    except Exception:
        pass
    return "Unknown Location"


# --- ROUTES ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html', gee_initialized=GEE_INITIALIZED, gee_error=GEE_ERROR_MSG)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/architecture')
def architecture():
    return render_template('architecture.html')

@app.route('/api/predict')
def predict():
    lat_val = request.args.get('lat')
    lon_val = request.args.get('lon')
    
    if not lat_val or not lon_val:
        return jsonify({"error": "Latitude and Longitude parameters are required"}), 400
        
    try:
        lat = float(lat_val)
        lon = float(lon_val)
    except ValueError:
        return jsonify({"error": "Latitude and Longitude must be numbers"}), 400

    # 1. Fetch satellite variables from GEE
    gee_fetched = False
    try:
        attrs = get_gee_attributes(lat, lon)
        gee_fetched = True
    except Exception as e:
        # If GEE fails/uninitialized, generate reasonable coordinate-aware simulated data
        print(f"GEE Fetch Error, using simulated data: {e}")
        end_date = datetime.date.today()
        
        # Coordinate-aware physics fallback (e.g., cold temperature at poles, dry in deserts)
        sim_temp = 300.0 - 0.83 * abs(lat)
        sim_precip = 0.0 if abs(lat) > 55 else 91.3
        sim_ndvi = -0.05 if abs(lat) > 60 else 0.48
        sim_clay = 0.0 if abs(lat) > 60 else 34.0
        sim_moisture = 0.0 if abs(lat) > 60 else 0.23
        sim_lc = 15.0 if abs(lat) > 60 else 12.0
        
        attrs = {
            'Elevation': 0.0 if abs(lat) > 60 else max(10.0, 250.0 + (lat * 2) - (lon * 3)),
            'Slope': 0.0 if abs(lat) > 60 else max(0.5, 3.5 + np.sin(lat)),
            'Clay_Content': sim_clay,
            'RootZone_Soil_Moisture': sim_moisture,
            'NDVI': sim_ndvi,
            'NDWI': 0.0,
            'Air_Temp_Kelvin': sim_temp,
            'Land_Cover': sim_lc,
            'Precip_30d': sim_precip,
            'Precip_90d': sim_precip * 1.5,
            'Precip_180d': sim_precip * 7.0,
            'monthly_precip': [0.0]*6 if abs(lat) > 55 else [20.0, 45.0, 75.0, 110.0, 95.0, 50.0],
            'monthly_labels': [(end_date - datetime.timedelta(days=i*30)).strftime('%b') for i in reversed(range(6))]
        }

    # 2. Compute Spatial KNN features
    if knn_5 and knn_10:
        knn_5_val = knn_5.predict([[lat, lon]])[0]
        knn_10_val = knn_10.predict([[lat, lon]])[0]
    else:
        # Fallback KNN values if dataset loading failed
        knn_5_val = 8.5
        knn_10_val = 8.3

    # 3. Create model feature inputs
    precip_total = attrs['Precip_30d'] + attrs['Precip_90d'] + attrs['Precip_180d']
    elev_slope = attrs['Elevation'] * attrs['Slope']
    clay_moist = attrs['Clay_Content'] * attrs['RootZone_Soil_Moisture']
    
    current_month = datetime.datetime.now().month
    month_sin = np.sin(2 * np.pi * current_month / 12)

    # 4. Predict current level
    if model:
        # Feature order must match exactly what we trained on:
        # ['KNN_10', 'precip_total', 'Longitude', 'KNN_5', 'elev_slope', 'clay_moist', 'Month_Sin']
        features_dict = {
            'KNN_10': [knn_10_val],
            'precip_total': [precip_total],
            'Longitude': [lon],
            'KNN_5': [knn_5_val],
            'elev_slope': [elev_slope],
            'clay_moist': [clay_moist],
            'Month_Sin': [month_sin]
        }
        X_pred = pd.DataFrame(features_dict)
        pred_val = float(model.predict(X_pred)[0])
    else:
        # Simple simulated target prediction
        pred_val = 8.34

    # Force reasonable physical limits for groundwater depth (e.g. positive values)
    pred_val = max(0.1, round(pred_val, 2))

    # Calculate dynamic uncertainty range (scales with depth to represent model confidence bounds)
    pred_min = max(0.1, round(pred_val * 0.55, 1))
    pred_max = round(pred_val * 1.45, 1)

    # Determine Severity using a HYBRID of absolute depth + relative deviation.
    # Absolute thresholds are applied first to prevent false alerts at safe shallow depths.
    # Relative deviation is only considered for deeper predictions.
    regional_baseline = knn_10_val  # Regional normal based on nearby training wells

    if regional_baseline > 0:
        deviation_pct = ((pred_val - regional_baseline) / regional_baseline) * 100.0
    else:
        deviation_pct = 0.0

    if pred_val <= 10.0:
        # Depths under 10m are universally SAFE regardless of regional deviation
        status, level = "NOMINAL WATER TABLE", "green"
        decision = f"Stable Levels: Depth of {pred_val}m is within safe limits (regional baseline: {regional_baseline:.1f}m). Baseline resource consumption permitted."
    elif pred_val <= 20.0:
        # Moderate depth: use relative deviation for classification
        if deviation_pct > 40.0:
            status, level = "MODERATE DEPLETION", "yellow"
            decision = f"Increased Monitoring: Depth of {pred_val}m is {deviation_pct:.0f}% deeper than regional baseline ({regional_baseline:.1f}m). Limit agricultural extraction."
        else:
            status, level = "NOMINAL WATER TABLE", "green"
            decision = f"Stable Levels: Depth of {pred_val}m is within normal range for this region (baseline: {regional_baseline:.1f}m)."
    elif pred_val <= 40.0:
        # Deep zone: moderate concern
        if deviation_pct > 40.0:
            status, level = "CRITICAL DEPLETION", "red"
            decision = f"Immediate Intervention Needed: Depth of {pred_val}m is {deviation_pct:.0f}% deeper than regional baseline ({regional_baseline:.1f}m). Strict pumping controls advised."
        else:
            status, level = "MODERATE DEPLETION", "yellow"
            decision = f"Increased Monitoring: Depth of {pred_val}m in deep aquifer zone (baseline: {regional_baseline:.1f}m). Regulate extraction rates."
    else:
        # Very deep (40m+): always critical if also above baseline
        if deviation_pct > 20.0:
            status, level = "CRITICAL DEPLETION", "red"
            decision = f"Immediate Intervention Needed: Depth of {pred_val}m is {deviation_pct:.0f}% deeper than regional baseline ({regional_baseline:.1f}m). Aquifer under severe stress."
        else:
            status, level = "MODERATE DEPLETION", "yellow"
            decision = f"Deep Aquifer Zone: Depth of {pred_val}m is naturally deep for this region (baseline: {regional_baseline:.1f}m). Monitor for further depletion."

    # 5. Predict seasonal forecast (next 6 months)
    forecast = []
    now = datetime.datetime.now()
    for i in range(6):
        f_date = now + datetime.timedelta(days=i*30)
        f_month = f_date.month
        f_month_sin = np.sin(2 * np.pi * f_month / 12)
        
        if model:
            f_features_dict = {
                'KNN_10': [knn_10_val],
                'precip_total': [precip_total],
                'Longitude': [lon],
                'KNN_5': [knn_5_val],
                'elev_slope': [elev_slope],
                'clay_moist': [clay_moist],
                'Month_Sin': [f_month_sin]
            }
            X_f = pd.DataFrame(f_features_dict)
            f_val = max(0.1, float(model.predict(X_f)[0]))
        else:
            f_val = pred_val + np.sin(i * 0.8) * 1.5
            
        forecast.append({
            "month": f_date.strftime("%B"),
            "val": round(f_val, 2)
        })

    # Prepare detailed telemetry list for GEE sensors display
    sensors = {
        "elevation": round(attrs['Elevation'], 1),
        "slope": round(attrs['Slope'], 2),
        "clay": round(attrs['Clay_Content'], 1),
        "moisture": round(attrs['RootZone_Soil_Moisture'], 3),
        "ndvi": round(attrs['NDVI'], 3),
        "ndwi": round(attrs['NDWI'], 3),
        "temp": round(attrs['Air_Temp_Kelvin'], 1),
        "landcover": int(attrs['Land_Cover']),
        "precip_30": round(attrs['Precip_30d'], 1),
        "precip_90": round(attrs['Precip_90d'], 1),
        "precip_180": round(attrs['Precip_180d'], 1)
    }

    # Reverse geocode the coordinates to get a human-readable location name
    place_name = reverse_geocode(lat, lon)

    return jsonify({
        "timestamp": now.strftime("%H:%M:%S"),
        "predicted_depth": pred_val,
        "predicted_min": pred_min,
        "predicted_max": pred_max,
        "status": status,
        "level": level,
        "decision": decision,
        "sensors": sensors,
        "forecast": forecast,
        "monthly_precip": attrs['monthly_precip'],
        "monthly_labels": attrs['monthly_labels'],
        "gee_status": "ONLINE" if (GEE_INITIALIZED and gee_fetched) else ("DEMO/FALLBACK" if GEE_INITIALIZED else "DEMO/OFFLINE"),
        "place_name": place_name
    })

if __name__ == '__main__':
    app.run(debug=True)