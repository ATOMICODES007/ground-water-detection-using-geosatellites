# # import pandas as pd

# # print("Loading massive raw dataset...")

# # # 1. KEEP ONLY WHAT WE NEED
# # columns_to_keep = ['latitude', 'longitude', 'date', 'currentlevel']
# # df = pd.read_csv('wris.csv', usecols=columns_to_keep) # Ensure this points to your raw file
# # print(f"Starting raw row count: {len(df)}")

# # # =====================================================================
# # # PHASE 1: THE SATELLITE DATE FILTER (POST-2015 ONLY)
# # # =====================================================================
# # print("\nExecuting Phase 1: Filtering for SMAP Satellite Availability...")
# # df['date'] = pd.to_datetime(df['date'])

# # # SMAP launched Jan 31, 2015. We start Feb 1 to be safe.
# # df = df[df['date'] >= '2015-02-01']

# # # =====================================================================
# # # PHASE 2: SPATIO-TEMPORAL DEDUPLICATION
# # # =====================================================================
# # print("\nExecuting Phase 2: Removing Redundant Points...")
# # df['Year_Month'] = df['date'].dt.to_period('M')

# # # 1.1km Grid
# # df['Grid_1km_Lat'] = df['latitude'].round(2)
# # df['Grid_1km_Lon'] = df['longitude'].round(2)

# # df_clean = df.drop_duplicates(subset=['Grid_1km_Lat', 'Grid_1km_Lon', 'Year_Month'], keep='first')
# # df_clean = df_clean.drop(columns=['Year_Month', 'Grid_1km_Lat', 'Grid_1km_Lon'])

# # # =====================================================================
# # # PHASE 3: STRATIFIED SAMPLING TO 20,000
# # # =====================================================================
# # print("\nExecuting Phase 3: Stratified Sampling for 20k master pool...")

# # # 11km Grid for geographic fairness
# # df_clean['Grid_11km_Zone'] = df_clean['latitude'].round(1).astype(str) + "_" + df_clean['longitude'].round(1).astype(str)
# # fraction_to_keep = 20000 / len(df_clean)

# # df1 = df_clean.groupby('Grid_11km_Zone', group_keys=False).apply(
# #     lambda x: x.sample(frac=fraction_to_keep, random_state=42)
# # )

# # # Force exact 20,000 limit
# # if len(df1) > 20000:
# #     df1 = df1.sample(n=20000, random_state=42)
# # elif len(df1) < 20000:
# #     missing_count = 20000 - len(df1)
# #     makeup_rows = df_clean[~df_clean.index.isin(df1.index)].sample(n=missing_count, random_state=42)
# #     df1 = pd.concat([df1, makeup_rows])

# # df1 = df1.drop(columns=['Grid_11km_Zone'])

# # # =====================================================================
# # # PHASE 4: THE 10k / 10k PARALLEL SPLIT
# # # =====================================================================
# # print("\nExecuting Phase 4: Splitting into two 10k chunks for parallel extraction...")

# # # Split exactly in half
# # df_mine = df1.iloc[:10000]
# # df_friend = df1.iloc[10000:]

# # # Export the two independent files
# # df_mine.to_csv('wris_10k_MINE.csv', index=False)
# # df_friend.to_csv('wris_10k_FRIEND.csv', index=False)

# # print("\nSuccess! Hand these files to your Google Earth Engine scripts.")
# # print(f"Your File:   {len(df_mine)} rows ('wris_10k_MINE.csv')")
# # print(f"Friend File: {len(df_friend)} rows ('wris_10k_FRIEND.csv')")
# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split

# print("🚀 Loading Enriched Master Dataset...")
# # Load the perfectly clean V2 file
# df1 = pd.read_csv('V2_Master_Dataset_NEW.csv')

# # 1. CYCLICAL MONTH ENCODING
# # We apply this here so the math is permanently baked into the train/test files
# print("⚙️ Applying temporal feature engineering...")
# df1['Date'] = pd.to_datetime(df1['Date'])
# month_val = df1['Date'].dt.month
# df1['Month_Sin'] = np.sin(2 * np.pi * month_val / 12)
# df1['Month_Cos'] = np.cos(2 * np.pi * month_val / 12)

# # 2. PERFORM THE 80/20 DATA SPLIT
# print("🪓 Splitting data into 80% Training and 20% Testing sets...")
# # We split the entire dataframe so that identity columns (like Date) are preserved for debugging
# train_df, test_df = train_test_split(df1, test_size=0.20, random_state=42)

# # 3. EXPORT TO DISK
# train_df.to_csv('WRIS_TRAIN_V2.csv', index=False)
# test_df.to_csv('WRIS_TEST_V2.csv', index=False)

# print("✅ Pipeline Complete.")
# print(f"💾 Saved: 'WRIS_TRAIN_V2.csv' ({train_df.shape[0]} rows)")
# print(f"💾 Saved: 'WRIS_TEST_V2.csv' ({test_df.shape[0]} rows)")








import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold

df1 = pd.read_csv('WRIS_TRAIN_V2.csv')
df2 = pd.read_csv('WRIS_TEST_V2.csv')

# --- EXPERIMENTAL FEATURE ENGINEERING ---
print("Cleaning missing values (-9999) to NaN...")
df1_clean = df1.replace(-9999, np.nan)
df2_clean = df2.replace(-9999, np.nan)

print("Engineering spatial KNN target interpolation features...")
target = 'Groundwater_Level'
y_train = df1_clean[target]

coords_train = df1_clean[['Latitude', 'Longitude']].values
coords_test = df2_clean[['Latitude', 'Longitude']].values

# We will generate KNN target features for K = 3, 5, 10
for K in [3, 5, 10]:
    # Use 5-fold cross-validation on train set to prevent target leakage
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    train_knn = np.zeros(len(df1_clean))
    
    for train_idx, val_idx in kf.split(df1_clean):
        X_tr, y_tr = coords_train[train_idx], y_train.iloc[train_idx]
        X_val = coords_train[val_idx]
        
        knn_fold = KNeighborsRegressor(n_neighbors=K, weights='distance', metric='euclidean')
        knn_fold.fit(X_tr, y_tr)
        train_knn[val_idx] = knn_fold.predict(X_val)
        
    # Standard fit-predict on full train set for test set
    knn_full = KNeighborsRegressor(n_neighbors=K, weights='distance', metric='euclidean')
    knn_full.fit(coords_train, y_train)
    test_knn = knn_full.predict(coords_test)
    
    df1_clean[f'KNN_{K}'] = train_knn
    df2_clean[f'KNN_{K}'] = test_knn

print("Engineering custom physical indices...")
for df in [df1_clean, df2_clean]:
    # Corrected 'reten' feature
    df['reten_clean'] = df['Clay_Content'] * df['RootZone_Soil_Moisture'] / (df['Slope'] + 1.0)
    
    # Corrected 'slope_moist' feature
    df['slope_moist_clean'] = df['RootZone_Soil_Moisture'] / (df['Slope'] + 1.0)
    
    # Interaction of Clay Content and Soil Moisture
    df['clay_moist'] = df['Clay_Content'] * df['RootZone_Soil_Moisture']
    
    # Total precipitation
    df['precip_total'] = df['Precip_30d'] + df['Precip_90d'] + df['Precip_180d']
    
    # Precipitation ratios
    df['precip_ratio_30_90'] = df['Precip_30d'] / (df['Precip_90d'] + 1e-5)
    df['precip_ratio_90_180'] = df['Precip_90d'] / (df['Precip_180d'] + 1e-5)
    
    # Elevation and Slope interaction
    df['elev_slope'] = df['Elevation'] * df['Slope']
    
    # Difference between vegetation and water indices
    df['ndvi_ndwi_diff'] = df['NDVI'] - df['NDWI']
    df['ndvi_ndwi_ratio'] = df['NDVI'] / (df['NDWI'] + 1e-5)

# Save back to CSV
df1_clean.to_csv('WRIS_TRAIN_V2.csv', index=False)
df2_clean.to_csv('WRIS_TEST_V2.csv', index=False)