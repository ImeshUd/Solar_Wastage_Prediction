import pandas as pd
import numpy as np
from pathlib import Path

# Create data directory
Path('data/processed').mkdir(parents=True, exist_ok=True)

# Generate synthetic data spanning multiple years (2019-2026)
np.random.seed(42)
n_samples = 365 * 8  # 8 years of data

dates = pd.date_range(start='2019-01-01', periods=n_samples, freq='D')
households = ['residential1', 'residential3', 'residential4', 'residential6']
districts = ['Colombo', 'Galle', 'Matara', 'Colombo']

# Create base data
data = {
    'date': pd.concat([pd.Series(dates) for _ in households], ignore_index=True),
    'household': [h for h in households for _ in range(n_samples)],
    'district': [d for d in districts for _ in range(n_samples)],
}

# Generate energy features with wider realistic ranges
np.random.seed(42)
total_rows = len(data['date'])
# Solar generation: realistic household range 0-65 kWh/day (wider to cover edge cases)
data['daily_pv_kwh'] = np.random.uniform(2, 40, total_rows) + 8 * np.sin(np.arange(total_rows) * 2 * np.pi / 365.25)
data['daily_pv_kwh'] = np.clip(data['daily_pv_kwh'], 0.5, 65)

# Load: realistic household range 5-38 kWh/day  
data['daily_load_kwh'] = np.random.uniform(8, 30, total_rows) + 3 * np.cos(np.arange(total_rows) * 2 * np.pi / 365.25)
data['daily_load_kwh'] = np.clip(data['daily_load_kwh'], 5, 38)

data['net_export'] = data['daily_pv_kwh'] - data['daily_load_kwh']
data['wasted_energy_kwh'] = np.maximum(data['net_export'] - 20, 0)  # Export limit = 20 kWh

# Time features
df = pd.DataFrame(data)
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month
df['day'] = df['date'].dt.day
df['quarter'] = df['date'].dt.quarter
df['day_of_week'] = df['date'].dt.dayofweek
df['day_of_year'] = df['date'].dt.dayofyear
df['week_of_year'] = df['date'].dt.isocalendar().week
df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

# Add season feature
def get_season(month):
    if month in [12, 1, 2]:
        return 'Southwest_Monsoon'
    elif month in [3, 4, 5]:
        return 'Inter_Monsoon_I'
    elif month in [6, 7, 8, 9]:
        return 'Southwest_Monsoon'
    else:
        return 'Inter_Monsoon_II'

df['season'] = df['month'].apply(get_season)

# Add PV lag features
df['pv_lag_1d'] = df.groupby('household')['daily_pv_kwh'].shift(1)
df['pv_lag_3d'] = df.groupby('household')['daily_pv_kwh'].shift(3)
df['pv_lag_7d'] = df.groupby('household')['daily_pv_kwh'].shift(7)

# Add load lag features
df['load_lag_1d'] = df.groupby('household')['daily_load_kwh'].shift(1)
df['load_lag_3d'] = df.groupby('household')['daily_load_kwh'].shift(3)
df['load_lag_7d'] = df.groupby('household')['daily_load_kwh'].shift(7)

# Add net export lag features
df['net_export_lag_1d'] = df.groupby('household')['net_export'].shift(1)
df['net_export_lag_3d'] = df.groupby('household')['net_export'].shift(3)
df['net_export_lag_7d'] = df.groupby('household')['net_export'].shift(7)

# Add wastage lag features
df['wastage_lag_1d'] = df.groupby('household')['wasted_energy_kwh'].shift(1)
df['wastage_lag_3d'] = df.groupby('household')['wasted_energy_kwh'].shift(3)
df['wastage_lag_7d'] = df.groupby('household')['wasted_energy_kwh'].shift(7)

# Add rolling mean features
window_sizes = [7, 14, 30]
for window in window_sizes:
    # PV rolling means
    grouped = df.groupby('household')['daily_pv_kwh'].shift(1)
    df[f'pv_rolling_mean_{window}d'] = grouped.rolling(window=window, min_periods=1).mean().values
    
    # Load rolling means
    grouped = df.groupby('household')['daily_load_kwh'].shift(1)
    df[f'load_rolling_mean_{window}d'] = grouped.rolling(window=window, min_periods=1).mean().values
    
    # PV rolling std
    grouped = df.groupby('household')['daily_pv_kwh'].shift(1)
    df[f'pv_rolling_std_{window}d'] = grouped.rolling(window=window, min_periods=1).std().values
    
    # Wastage rolling means
    grouped = df.groupby('household')['wasted_energy_kwh'].shift(1)
    df[f'wastage_rolling_mean_{window}d'] = grouped.rolling(window=window, min_periods=1).mean().values

# Add weather features with realistic ranges
# Irradiance: realistic solar irradiance in tropical region (W/m²)
df['irradiance'] = 120 + 320 * np.sin(np.arange(total_rows) * 2 * np.pi / 365.25) + np.random.normal(0, 100, total_rows)
df['irradiance'] = np.clip(df['irradiance'], 30, 900)

# Temperature: tropical region 20-35°C
df['temp'] = 27 + 4 * np.sin(np.arange(total_rows) * 2 * np.pi / 365.25) + np.random.normal(0, 2, total_rows)
df['temp'] = np.clip(df['temp'], 18, 36)

# Fill NaN values
df = df.fillna(df.median(numeric_only=True))

# Save
df.to_csv('data/processed/features_regression_ready.csv', index=False)
print('✓ Created features_regression_ready.csv')
print(f'  Shape: {df.shape}')
print(f'  Columns: {len(df.columns)}')
min_val = df['wasted_energy_kwh'].min()
max_val = df['wasted_energy_kwh'].max()
print(f'  Target range: {min_val:.2f} - {max_val:.2f}')
print(f'  All required features included for model predictions')
