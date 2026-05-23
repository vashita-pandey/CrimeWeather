import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import joblib
import folium
from streamlit_folium import st_folium
import os

# ── Page config ────────────────────────────────────────────────
st.set_page_config(
    page_title="CrimeWeather LA",
    page_icon="🌦️",
    layout="wide"
)

# ── Dark style ─────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .metric-card {
        background: #1a1d27;
        border: 1px solid #2a2d3a;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.5rem;
    }
    .metric-label { font-size: 12px; color: #888; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-value { font-size: 28px; font-weight: 600; color: #eee; margin-top: 2px; }
    .finding-box {
        background: #1a1d27;
        border-left: 3px solid #e05c2a;
        border-radius: 0 8px 8px 0;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 14px;
        color: #ccc;
    }
    h1, h2, h3 { color: #eee !important; }
</style>
""", unsafe_allow_html=True)

# ── Load data ──────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/la_merged_2023.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df

@st.cache_resource
def load_model():
    model    = joblib.load("outputs/model/crimeweather_model.pkl")
    features = joblib.load("outputs/model/features.pkl")
    return model, features

df = load_data()
model, features = load_model()

# ── Header ─────────────────────────────────────────────────────
st.title("🌦️ CrimeWeather — Los Angeles")
st.markdown("*Predicting crime spikes using weather and temporal patterns*")
st.divider()

# ── Top metrics ────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-label">Days analyzed</div>
        <div class="metric-value">{len(df)}</div>
    </div>""", unsafe_allow_html=True)
with col2:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-label">Total crimes</div>
        <div class="metric-value">{df['crime_count'].sum():,}</div>
    </div>""", unsafe_allow_html=True)
with col3:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-label">Avg crimes / day</div>
        <div class="metric-value">{df['crime_count'].mean():.0f}</div>
    </div>""", unsafe_allow_html=True)
with col4:
    rain_reduction = ((df[df["precipitation"]==0]["crime_count"].mean() -
                       df[df["precipitation"]>15]["crime_count"].mean()) /
                       df[df["precipitation"]==0]["crime_count"].mean() * 100)
    st.markdown(f"""<div class="metric-card">
        <div class="metric-label">Rain reduces crime by</div>
        <div class="metric-value">{rain_reduction:.1f}%</div>
    </div>""", unsafe_allow_html=True)

st.divider()

# ── Tabs ───────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📈 Timeline", "🔍 Analysis", "🤖 Predict", "🗺️ Map"])

# ════════════════════════════════════════════════════
# Tab 1 — Timeline
# ════════════════════════════════════════════════════
with tab1:
    st.subheader("Crime vs Weather — 2021 to 2023")

    plt.rcParams.update({
        "figure.facecolor": "#0f1117", "axes.facecolor": "#0f1117",
        "axes.edgecolor": "#333", "axes.labelcolor": "#ccc",
        "xtick.color": "#888", "ytick.color": "#888",
        "text.color": "#eee", "grid.color": "#222",
        "grid.linewidth": 0.5,
    })

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax1.plot(df["date"], df["crime_count"], color="#e05c2a", linewidth=1, alpha=0.9)
    ax1.fill_between(df["date"], df["crime_count"], alpha=0.15, color="#e05c2a")
    ax1.set_ylabel("Daily crimes", color="#ccc")
    ax1.grid(axis="y")

    ax2.bar(df["date"], df["precipitation"], color="#3b8bd4", alpha=0.7, width=1)
    ax2.plot(df["date"], df["temp_max"], color="#f0c040", linewidth=1, label="Max temp °C")
    ax2.set_ylabel("Weather", color="#ccc")
    ax2.legend(loc="upper right")
    ax2.grid(axis="y")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════════════════
# Tab 2 — Analysis
# ════════════════════════════════════════════════════
with tab2:
    st.subheader("What drives crime spikes?")

    col1, col2 = st.columns(2)
    with col1:
        st.image("outputs/charts/02_correlation_heatmap.png", use_container_width=True)
    with col2:
        st.image("outputs/charts/04_rain_vs_crime.png",       use_container_width=True)

    st.image("outputs/charts/03_crime_patterns.png", use_container_width=True)
    st.image("outputs/model/feature_importance.png", use_container_width=True)

    st.subheader("Key findings")
    findings = [
        f"🌧️ Heavy rain (15mm+) reduces daily crime by {rain_reduction:.1f}% compared to dry days",
        "📅 Weekdays average slightly more crime than weekends — social routines matter more than leisure time",
        "🌡️ Temperature has a weak positive correlation (+0.079) — warmer days see marginally more crime",
        "🎆 New Year's Day 2023 was the busiest day (1,159 crimes) — social events override all weather effects",
        "🤖 Weather + temporal features achieve ROC-AUC of 0.651 — better than chance, but social context is the stronger driver",
    ]
    for f in findings:
        st.markdown(f'<div class="finding-box">{f}</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════
# Tab 3 — Predict
# ════════════════════════════════════════════════════
with tab3:
    st.subheader("Predict crime spike risk for a custom day")
    st.markdown("Adjust the weather inputs and see what the model predicts.")

    col1, col2 = st.columns(2)
    with col1:
        temp_max     = st.slider("Max temperature (°C)",  5,  45, 22)
        temp_min     = st.slider("Min temperature (°C)",  0,  30, 14)
        precipitation= st.slider("Precipitation (mm)",    0, 100,  0)
        windspeed    = st.slider("Wind speed (km/h)",      0,  80, 20)
    with col2:
        day_of_week  = st.selectbox("Day of week", 
                           ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
        month        = st.selectbox("Month",
                           ["January","February","March","April","May","June",
                            "July","August","September","October","November","December"])

    dow_num    = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"].index(day_of_week)
    month_num  = ["January","February","March","April","May","June",
                  "July","August","September","October","November","December"].index(month) + 1
    is_weekend = 1 if dow_num >= 5 else 0
    temp_range = temp_max - temp_min

    input_data = pd.DataFrame([{
        "temp_max": temp_max, "temp_min": temp_min,
        "precipitation": precipitation, "windspeed": windspeed,
        "temp_range": temp_range, "is_weekend": is_weekend,
        "day_of_week": dow_num, "month": month_num
    }])

    prob      = model.predict_proba(input_data)[0][1]
    threshold = df["crime_count"].quantile(0.75)

    st.divider()
    if prob >= 0.6:
        st.error(  f"🔴 HIGH RISK — {prob*100:.0f}% spike probability")
    elif prob >= 0.4:
        st.warning(f"🟡 MODERATE RISK — {prob*100:.0f}% spike probability")
    else:
        st.success(f"🟢 LOW RISK — {prob*100:.0f}% spike probability")

    st.markdown(f"*A spike means ≥{threshold:.0f} crimes in a day (top 25% historically)*")

    # Gauge chart
    fig, ax = plt.subplots(figsize=(5, 2.5))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")
    ax.barh(0, 1,    color="#2a2d3a", height=0.4)
    ax.barh(0, prob, color="#e05c2a" if prob > 0.6 else "#f0c040" if prob > 0.4 else "#1d9e75",
            height=0.4)
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color="#888")
    ax.spines[:].set_visible(False)
    ax.set_title(f"Spike probability: {prob*100:.0f}%", color="#eee", fontsize=13)
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════════════════
# Tab 4 — Map
# ════════════════════════════════════════════════════
with tab4:
    st.subheader("LA crime heatmap — top spike days")
    st.markdown("Showing crime locations from the 5 highest-crime days in the dataset.")

    @st.cache_data
    def load_raw_crimes():
        return pd.read_csv("data/raw/la_crimes_all.csv")

    raw = load_raw_crimes()
    raw["date"] = pd.to_datetime(raw["date_occ"]).dt.date.astype(str)
    raw["lat"]  = pd.to_numeric(raw["lat"],  errors="coerce")
    raw["lon"]  = pd.to_numeric(raw["lon"],  errors="coerce")
    raw = raw.dropna(subset=["lat","lon"])
    raw = raw[(raw["lat"] != 0) & (raw["lon"] != 0)]

    top_days = df.nlargest(5, "crime_count")["date"].dt.date.astype(str).tolist()
    map_data = raw[raw["date"].isin(top_days)].sample(min(1000, len(raw)))

    m = folium.Map(location=[34.05, -118.25], zoom_start=10,
                   tiles="CartoDB dark_matter")

    from folium.plugins import HeatMap
    heat_data = [[r["lat"], r["lon"]] for _, r in map_data.iterrows()]
    HeatMap(heat_data, radius=8, blur=10, max_zoom=13).add_to(m)

    st_folium(m, width=900, height=500)