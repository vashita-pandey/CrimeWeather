import requests
import pandas as pd
import os

os.makedirs("data/raw", exist_ok=True)
print("✓ Folders created")

# ── 1. Crime Data — pull 3 years in chunks ─────────────────────
print("Downloading crime data (3 years, this will take 2–3 minutes)...")

all_crimes = []
for year in [2021, 2022, 2023]:
    print(f"  Fetching {year}...")
    url = "https://data.lacity.org/resource/2nrs-mtv8.json"
    params = {
        "$where": f"date_occ >= '{year}-01-01T00:00:00' AND date_occ <= '{year}-12-31T23:59:59'",
        "$limit": 150000,
        "$select": "date_occ,crm_cd_desc,lat,lon,area_name,time_occ"
    }
    response = requests.get(url, params=params, timeout=60)
    chunk = pd.DataFrame(response.json())
    all_crimes.append(chunk)
    print(f"  ✓ {year}: {len(chunk)} rows")

crimes = pd.concat(all_crimes, ignore_index=True)
crimes.to_csv("data/raw/la_crimes_all.csv", index=False)
print(f"✓ Total crime data saved — {len(crimes)} rows")

## ── 2. Weather data — reuse already downloaded file ───────────
import shutil
if os.path.exists("data/raw/la_weather_all.csv"):
    print("✓ Weather data already exists — skipping download")
else:
    print("Downloading weather data...")
    weather_url = "https://archive-api.open-meteo.com/v1/archive"
    weather_params = {
        "latitude": 34.05,
        "longitude": -118.25,
        "start_date": "2021-01-01",
        "end_date": "2023-12-31",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,windspeed_10m_max",
        "timezone": "America/Los_Angeles"
    }
    weather_response = requests.get(weather_url, params=weather_params, timeout=60)
    weather_data = weather_response.json()
    weather_df = pd.DataFrame({
        "date":          weather_data["daily"]["time"],
        "temp_max":      weather_data["daily"]["temperature_2m_max"],
        "temp_min":      weather_data["daily"]["temperature_2m_min"],
        "precipitation": weather_data["daily"]["precipitation_sum"],
        "windspeed":     weather_data["daily"]["windspeed_10m_max"]
    })
    weather_df.to_csv("data/raw/la_weather_all.csv", index=False)
    print(f"✓ Weather data saved — {len(weather_df)} rows")

print("\n✓ All data collected successfully!")