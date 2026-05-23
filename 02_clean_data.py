import pandas as pd
import numpy as np
import os

os.makedirs("data/processed", exist_ok=True)

# ── 1. Load raw data ───────────────────────────────────────────
crimes = pd.read_csv("data/raw/la_crimes_all.csv")
weather = pd.read_csv("data/raw/la_weather_all.csv")
print(f"Loaded: {len(crimes)} crimes, {len(weather)} weather rows")

# ── 2. Clean crime data ────────────────────────────────────────
# Parse date and extract just the date part (drop time)
crimes["date"] = pd.to_datetime(crimes["date_occ"]).dt.date.astype(str)

# Drop rows with missing location or crime type
crimes = crimes.dropna(subset=["lat", "lon", "crm_cd_desc"])

# Remove clear data errors (lat/lon of 0)
crimes = crimes[(crimes["lat"] != 0) & (crimes["lon"] != 0)]

print(f"After cleaning: {len(crimes)} crimes remain")

# ── 3. Count crimes per day ────────────────────────────────────
daily_crimes = crimes.groupby("date").size().reset_index(name="crime_count")

# Also count by crime category per day (top categories)
top_crimes = ["VEHICLE - STOLEN", "BURGLARY", "ASSAULT WITH DEADLY WEAPON",
              "ROBBERY", "VANDALISM - FELONY ($400 & OVER, ALL STRUCTURES)"]

for crime_type in top_crimes:
    col_name = crime_type.split()[0].lower() + "_count"
    subset = crimes[crimes["crm_cd_desc"] == crime_type]
    daily = subset.groupby("date").size().reset_index(name=col_name)
    daily_crimes = daily_crimes.merge(daily, on="date", how="left")

daily_crimes = daily_crimes.fillna(0)
print(f"Daily crime summary: {len(daily_crimes)} days")

# ── 4. Merge with weather ──────────────────────────────────────
weather["date"] = weather["date"].astype(str)
merged = daily_crimes.merge(weather, on="date", how="inner")
print(f"Merged dataset: {len(merged)} rows")

# ── 5. Feature engineering ────────────────────────────────────
merged["date"] = pd.to_datetime(merged["date"])

# Time features
merged["day_of_week"] = merged["date"].dt.dayofweek      # 0=Mon, 6=Sun
merged["month"] = merged["date"].dt.month
merged["is_weekend"] = (merged["day_of_week"] >= 5).astype(int)

# Temperature range
merged["temp_range"] = merged["temp_max"] - merged["temp_min"]

# Crime spike flag — days with crime count above 75th percentile
threshold = merged["crime_count"].quantile(0.75)
merged["is_spike"] = (merged["crime_count"] >= threshold).astype(int)

print(f"\nCrime spike threshold: {threshold:.0f} crimes/day")
print(f"Spike days: {merged['is_spike'].sum()} out of {len(merged)}")

# ── 6. Save ────────────────────────────────────────────────────
merged.to_csv("data/processed/la_merged_2023.csv", index=False)
print(f"\n✓ Saved to data/processed/la_merged_2023.csv")

# ── 7. Quick stats ─────────────────────────────────────────────
print("\n── Dataset Overview ──")
print(merged[["date","crime_count","temp_max","precipitation","is_spike"]].head(7).to_string(index=False))
print(f"\nAvg crimes on weekdays : {merged[merged['is_weekend']==0]['crime_count'].mean():.1f}")
print(f"Avg crimes on weekends : {merged[merged['is_weekend']==1]['crime_count'].mean():.1f}")
print(f"Avg crimes on hot days (>30°C) : {merged[merged['temp_max']>30]['crime_count'].mean():.1f}")
print(f"Avg crimes on cold days (<15°C): {merged[merged['temp_max']<15]['crime_count'].mean():.1f}")