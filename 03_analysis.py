import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os

os.makedirs("outputs/charts", exist_ok=True)

df = pd.read_csv("data/processed/la_merged_2023.csv")
df["date"] = pd.to_datetime(df["date"])

# ── Style ──────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor":   "#0f1117",
    "axes.edgecolor":   "#333",
    "axes.labelcolor":  "#ccc",
    "xtick.color":      "#888",
    "ytick.color":      "#888",
    "text.color":       "#eee",
    "grid.color":       "#222",
    "grid.linewidth":   0.5,
    "font.family":      "sans-serif",
    "font.size":        11,
})
ACCENT  = "#e05c2a"
BLUE    = "#3b8bd4"
TEAL    = "#1d9e75"

# ══════════════════════════════════════════════════════════════
# Chart 1 — Crime over time with weather overlay
# ══════════════════════════════════════════════════════════════
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
fig.suptitle("LA Crime vs Weather — 2023", fontsize=16, fontweight="bold", y=0.98)

ax1.plot(df["date"], df["crime_count"], color=ACCENT, linewidth=1.2, alpha=0.9)
ax1.fill_between(df["date"], df["crime_count"], alpha=0.15, color=ACCENT)
ax1.set_ylabel("Daily crimes")
ax1.grid(axis="y")

ax2.bar(df["date"], df["precipitation"], color=BLUE, alpha=0.7, width=1)
ax2.plot(df["date"], df["temp_max"], color="#f0c040", linewidth=1.2, label="Max temp (°C)")
ax2.set_ylabel("Weather")
ax2.legend(loc="upper right")
ax2.grid(axis="y")

plt.tight_layout()
plt.savefig("outputs/charts/01_crime_vs_weather_timeline.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ Chart 1 saved")

# ══════════════════════════════════════════════════════════════
# Chart 2 — Correlation heatmap
# ══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 6))
fig.suptitle("Correlation: Crime vs Weather Variables", fontsize=14, fontweight="bold")

cols = ["crime_count", "temp_max", "temp_min", "precipitation", "windspeed",
        "temp_range", "is_weekend", "day_of_week", "month"]
corr = df[cols].corr()

mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=ax, annot=True, fmt=".2f", cmap="RdYlGn",
            center=0, linewidths=0.5, linecolor="#222",
            annot_kws={"size": 9})
ax.set_facecolor("#0f1117")

plt.tight_layout()
plt.savefig("outputs/charts/02_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ Chart 2 saved")

# ══════════════════════════════════════════════════════════════
# Chart 3 — Crime by day of week + month
# ══════════════════════════════════════════════════════════════
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Crime Patterns by Time", fontsize=14, fontweight="bold")

days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
dow_avg = df.groupby("day_of_week")["crime_count"].mean()
bars1 = ax1.bar(days, dow_avg.values, color=[ACCENT if i >= 5 else BLUE for i in range(7)], 
                edgecolor="#333", linewidth=0.5)
ax1.set_title("Avg crimes by day of week")
ax1.set_ylabel("Avg daily crimes")
ax1.grid(axis="y")
ax1.bar_label(bars1, fmt="%.0f", padding=3, color="#ccc", fontsize=9)
month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
mon_avg = df.groupby("month")["crime_count"].mean()
month_labels = [month_names[m-1] for m in mon_avg.index]
bars2 = ax2.bar(month_labels, mon_avg.values, color=TEAL, edgecolor="#333", linewidth=0.5)
ax2.set_title("Avg crimes by month")
ax2.set_ylabel("Avg daily crimes")
ax2.grid(axis="y")
ax2.bar_label(bars2, fmt="%.0f", padding=3, color="#ccc", fontsize=9)

plt.tight_layout()
plt.savefig("outputs/charts/03_crime_patterns.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ Chart 3 saved")

# ══════════════════════════════════════════════════════════════
# Chart 4 — Precipitation bins vs crime
# ══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 5))
fig.suptitle("Does Rain Reduce Crime?", fontsize=14, fontweight="bold")

bins   = [-0.1, 0, 1, 5, 15, 200]
labels = ["No rain", "Trace\n(0-1mm)", "Light\n(1-5mm)", "Moderate\n(5-15mm)", "Heavy\n(15mm+)"]
df["rain_category"] = pd.cut(df["precipitation"], bins=bins, labels=labels)
rain_avg = df.groupby("rain_category", observed=True)["crime_count"].agg(["mean","sem"])

colors = [ACCENT, "#e07a50", BLUE, TEAL, "#1d6a9e"]
bars = ax.bar(rain_avg.index, rain_avg["mean"], 
              yerr=rain_avg["sem"], capsize=4,
              color=colors, edgecolor="#333", linewidth=0.5)
ax.set_ylabel("Avg daily crimes")
ax.set_xlabel("Rainfall category")
ax.grid(axis="y")
ax.bar_label(bars, fmt="%.0f", padding=5, color="#ccc", fontsize=10)

plt.tight_layout()
plt.savefig("outputs/charts/04_rain_vs_crime.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ Chart 4 saved")

# ══════════════════════════════════════════════════════════════
# Print key findings
# ══════════════════════════════════════════════════════════════
print("\n── Key Findings ──")
no_rain = df[df["precipitation"] == 0]["crime_count"].mean()
heavy   = df[df["precipitation"] > 15]["crime_count"].mean()
print(f"Crime on dry days    : {no_rain:.1f}")
print(f"Crime on heavy rain  : {heavy:.1f}")
if not np.isnan(heavy):
    print(f"Rain reduces crime by: {((no_rain - heavy)/no_rain*100):.1f}%")

corr_temp = df["crime_count"].corr(df["temp_max"])
corr_rain = df["crime_count"].corr(df["precipitation"])
corr_wind = df["crime_count"].corr(df["windspeed"])
print(f"\nCorrelation with temperature : {corr_temp:+.3f}")
print(f"Correlation with rainfall    : {corr_rain:+.3f}")
print(f"Correlation with windspeed   : {corr_wind:+.3f}")

busiest_day = df.loc[df["crime_count"].idxmax()]
print(f"\nBusiest day: {busiest_day['date'].date()} — {busiest_day['crime_count']:.0f} crimes")
print(f"  Temp: {busiest_day['temp_max']}°C, Rain: {busiest_day['precipitation']}mm")
print("\n✓ All charts saved to outputs/charts/")