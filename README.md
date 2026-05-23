# 🌦️ CrimeWeather — LA Crime Spike Predictor

Predicting crime spikes in Los Angeles using weather patterns and temporal data.

## What it does
- Analyzes **450,000+ real LA crime records** (2021–2023) against daily weather data
- Finds correlations between rainfall, temperature, and crime rates
- Trains ML models (Random Forest + XGBoost) to predict high-crime days
- Visualizes results in an interactive Streamlit dashboard with a live heatmap

## Key findings
- 🌧️ Heavy rain reduces daily crime by ~4%
- 🌡️ Temperature has a weak positive correlation (+0.079)
- 🎆 New Year's Day overrides all weather signals (1,159 crimes despite rain)
- 🤖 Weather + temporal features achieve ROC-AUC of 0.651

## Tech stack
`Python` `pandas` `scikit-learn` `XGBoost` `Streamlit` `Folium` `matplotlib` `seaborn`

## Run locally
```bash
pip install -r requirements.txt
streamlit run 05_dashboard.py
```

## Data sources
- [LA Open Data Portal](https://data.lacity.org/)
- [Open-Meteo Weather API](https://open-meteo.com/)