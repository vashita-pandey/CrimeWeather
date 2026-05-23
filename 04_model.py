import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import xgboost as xgb

os.makedirs("outputs/model", exist_ok=True)

df = pd.read_csv("data/processed/la_merged_2023.csv")
df["date"] = pd.to_datetime(df["date"])

# ── 1. Define features and target ─────────────────────────────
features = [
    "temp_max", "temp_min", "precipitation",
    "windspeed", "temp_range", "is_weekend",
    "day_of_week", "month"
]

X = df[features]
y = df["is_spike"]

print(f"Dataset: {len(df)} days")
print(f"Spike days: {y.sum()} ({y.mean()*100:.1f}%)")
print(f"Non-spike days: {(1-y).sum()} ({(1-y).mean()*100:.1f}%)")

# ── 2. Train/test split ────────────────────────────────────────
# Use last 20% of days as test (time-based, not random)
split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"\nTrain: {len(X_train)} days | Test: {len(X_test)} days")

# ── 3. Random Forest ───────────────────────────────────────────
print("\n── Random Forest ──")
rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

print(classification_report(y_test, rf_pred, target_names=["Normal", "Spike"]))
print(f"ROC-AUC: {roc_auc_score(y_test, rf_prob):.3f}")

# ── 4. XGBoost ─────────────────────────────────────────────────
print("\n── XGBoost ──")
xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42,
                                eval_metric="logloss", verbosity=0)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)
xgb_prob = xgb_model.predict_proba(X_test)[:, 1]

print(classification_report(y_test, xgb_pred, target_names=["Normal", "Spike"]))
print(f"ROC-AUC: {roc_auc_score(y_test, xgb_prob):.3f}")

# ── 5. Feature importance chart ────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f1117", "axes.facecolor": "#0f1117",
    "axes.edgecolor": "#333", "axes.labelcolor": "#ccc",
    "xtick.color": "#888", "ytick.color": "#888",
    "text.color": "#eee", "grid.color": "#222",
    "grid.linewidth": 0.5, "font.size": 11,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Feature Importance — What predicts a crime spike?", 
             fontsize=14, fontweight="bold")

# Random Forest importance
rf_imp = pd.Series(rf.feature_importances_, index=features).sort_values()
colors_rf = ["#e05c2a" if v == rf_imp.max() else "#3b8bd4" for v in rf_imp.values]
rf_imp.plot(kind="barh", ax=ax1, color=colors_rf, edgecolor="#333", linewidth=0.5)
ax1.set_title("Random Forest")
ax1.set_xlabel("Importance score")
ax1.grid(axis="x")

# XGBoost importance
xgb_imp = pd.Series(xgb_model.feature_importances_, index=features).sort_values()
colors_xgb = ["#e05c2a" if v == xgb_imp.max() else "#1d9e75" for v in xgb_imp.values]
xgb_imp.plot(kind="barh", ax=ax2, color=colors_xgb, edgecolor="#333", linewidth=0.5)
ax2.set_title("XGBoost")
ax2.set_xlabel("Importance score")
ax2.grid(axis="x")

plt.tight_layout()
plt.savefig("outputs/model/feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n✓ Feature importance chart saved")

# ── 6. Prediction vs actual chart ─────────────────────────────
fig, ax = plt.subplots(figsize=(13, 4))
fig.suptitle("Predicted vs Actual Crime Spikes (Test Period)", fontsize=14, fontweight="bold")

test_dates = df["date"].iloc[split_idx:].values
ax.plot(test_dates, df["crime_count"].iloc[split_idx:].values,
        color="#ccc", linewidth=1, label="Actual crime count", alpha=0.7)

spike_dates = test_dates[xgb_pred == 1]
spike_counts = df["crime_count"].iloc[split_idx:].values[xgb_pred == 1]
ax.scatter(spike_dates, spike_counts, color="#e05c2a", s=40, zorder=5,
           label="Predicted spike", alpha=0.9)

ax.set_ylabel("Daily crimes")
ax.legend()
ax.grid(axis="y")
plt.tight_layout()
plt.savefig("outputs/model/predictions.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ Predictions chart saved")

# ── 7. Save best model ─────────────────────────────────────────
joblib.dump(xgb_model, "outputs/model/crimeweather_model.pkl")
joblib.dump(features,  "outputs/model/features.pkl")
print("✓ Model saved to outputs/model/")

print("\n── Summary ──")
print(f"Random Forest ROC-AUC : {roc_auc_score(y_test, rf_prob):.3f}")
print(f"XGBoost ROC-AUC       : {roc_auc_score(y_test, xgb_prob):.3f}")
print("(0.5 = random guessing, 1.0 = perfect)")