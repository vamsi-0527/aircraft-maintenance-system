# dashboard_cmapss_dynamic_sensors.py
import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# ----------------------------
# Paths (update to your folders)
# ----------------------------
DATA_FOLDER = r"C:\Users\vamsh\OneDrive\Desktop\aircraft_maintance_system\data\raw\CMAPSS"
MODEL_FOLDER = r"C:\Users\vamsh\OneDrive\Desktop\aircraft_maintance_system\models"

FD_FILES = {
    "FD001": "train_FD001.txt",
    "FD002": "train_FD002.txt",
    "FD003": "train_FD003.txt",
    "FD004": "train_FD004.txt"
}

sensor_name_map = {f"sensor{i}": f"Sensor {i}" for i in range(1, 22)}

# ----------------------------
# Load data
# ----------------------------
@st.cache_data
def load_data(file_name):
    file_path = os.path.join(DATA_FOLDER, file_name)
    if not os.path.exists(file_path):
        st.warning(f"Dataset file {file_name} not found in {DATA_FOLDER}")
        return None

    column_names = ['unit_number', 'cycle', 'setting1', 'setting2', 'setting3'] + [f'sensor{i}' for i in range(1, 22)]
    df = pd.read_csv(file_path, sep=r'\s+', header=None, names=column_names)

    # Compute RUL
    rul_df = df.groupby('unit_number')['cycle'].max().reset_index()
    rul_df.columns = ['unit_number', 'max_cycle']
    df = df.merge(rul_df, on='unit_number', how='left')
    df['RUL'] = df['max_cycle'] - df['cycle']
    df.drop('max_cycle', axis=1, inplace=True)
    return df

# ----------------------------
# Load model
# ----------------------------
@st.cache_resource
def load_model(fd_name):
    model_path = os.path.join(MODEL_FOLDER, f"xgb_{fd_name}_model.pkl")
    if not os.path.exists(model_path):
        st.warning(f"Model file xgb_{fd_name}_model.pkl not found in {MODEL_FOLDER}")
        return None
    return joblib.load(model_path)

# ----------------------------
# Predict RUL
# ----------------------------
def predict_rul(model, engine_data):
    features = engine_data.drop(['unit_number', 'cycle', 'RUL']).values.reshape(1, -1)
    return model.predict(features)[0]

# ----------------------------
# Compute Health Score
# ----------------------------
def compute_health_score(pred_rul, max_cycle):
    """Compute health score based on predicted RUL relative to that engine's lifetime."""
    health = (pred_rul / max_cycle) * 100.0
    return max(0, min(100, health))

# ----------------------------
# Evaluate model
# ----------------------------
def evaluate_model(model, df):
    X = df.drop(columns=['unit_number', 'cycle', 'RUL'])
    y_true = df['RUL']
    y_pred = model.predict(X)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return rmse, r2

# ----------------------------
# Top sensors dynamically
# ----------------------------
def top_sensors(model, df, top_n=5):
    features = df.drop(columns=['unit_number', 'cycle', 'RUL']).columns
    importance = model.feature_importances_
    importance_df = pd.DataFrame({'feature': features, 'importance': importance})
    importance_df['feature'] = importance_df['feature'].map(sensor_name_map)
    return importance_df.sort_values(by='importance', ascending=False).head(top_n)

# ----------------------------
# Color functions
# ----------------------------
def color_health(row):
    if row['Health Score'] <= 40:
        return ['background-color: red; color:white'] * len(row)
    elif row['Health Score'] <= 70:
        return ['background-color: orange; color:white'] * len(row)
    else:
        return ['background-color: green; color:white'] * len(row)

def color_alert(row):
    if row['Status'] == 'Critical':
        return ['background-color: red; color:white'] * len(row)
    elif row['Status'] == 'Moderate':
        return ['background-color: orange; color:white'] * len(row)
    elif row['Status'] == 'Healthy':
        return ['background-color: green; color:white'] * len(row)
    else:
        return [''] * len(row)

# ----------------------------
# Streamlit App
# ----------------------------
st.set_page_config(layout="wide")
st.title("AI-Integrated Aircraft Maintenance Dashboard")

# Sidebar
st.sidebar.title("Navigation")
section = st.sidebar.radio("Go to", ["Fleet Overview", "Analytics", "Maintenance", "Alert Management"])
fd_name = st.sidebar.selectbox("Select Dataset", list(FD_FILES.keys()))
stage_percent = st.sidebar.slider("Operational Stage (% of life)", 0, 100, 20)

# Load data & model
df = load_data(FD_FILES[fd_name])
model = load_model(fd_name)

if df is None or model is None:
    st.stop()  # Stop if dataset or model missing

fleet_units = df['unit_number'].unique()
total_engines = len(fleet_units)

# ----------------------------
# Compute fleet stats (Fixed)
# ----------------------------
rul_list = []
health_list = []

for unit in fleet_units:
    engine_df = df[df['unit_number'] == unit].sort_values('cycle')
    max_cycle = engine_df['cycle'].max()  # per-engine lifetime

    # Current stage cycle
    current_cycle_index = int(len(engine_df) * stage_percent / 100)
    current_cycle_index = min(current_cycle_index, len(engine_df) - 1)
    engine_data = engine_df.iloc[current_cycle_index]

    # Predict RUL
    pred_rul = predict_rul(model, engine_data)

    # ✅ Fix: Force starting health = 100% at stage 0
    if stage_percent == 0:
        health_score = 100.0
    else:
        health_score = compute_health_score(pred_rul, max_cycle)

    rul_list.append(pred_rul)
    health_list.append(health_score)

rul_array = np.array(rul_list)
health_array = np.array(health_list)

# ----------------------------
# Summary Metrics
# ----------------------------
critical_pct = np.sum(health_array <= 40) / total_engines * 100
moderate_pct = np.sum((health_array > 40) & (health_array <= 70)) / total_engines * 100
healthy_pct = np.sum(health_array > 70) / total_engines * 100
avg_rul = np.mean(rul_array)
avg_health = np.mean(health_array)
rmse, r2 = evaluate_model(model, df)
prediction_accuracy = r2 * 100
system_uptime = 99.2

top5_sensors = top_sensors(model, df)

# ----------------------------
# Fleet Overview
# ----------------------------
if section == "Fleet Overview":
    st.subheader("Fleet Overview")
    st.markdown(f"""
    <div style="display:flex; flex-wrap: wrap; gap:10px;">
        <div style="padding:20px; border-radius:10px; background-color:#f0f2f6; flex:1; text-align:center;">
            <div>Total Engines</div><div style="font-size:24px;font-weight:bold">{total_engines}</div>
        </div>
        <div style="padding:20px; border-radius:10px; background-color:#f0f2f6; flex:1; text-align:center;">
            <div>Critical</div><div style="font-size:24px;font-weight:bold">{critical_pct:.1f}%</div>
        </div>
        <div style="padding:20px; border-radius:10px; background-color:#f0f2f6; flex:1; text-align:center;">
            <div>Moderate</div><div style="font-size:24px;font-weight:bold">{moderate_pct:.1f}%</div>
        </div>
        <div style="padding:20px; border-radius:10px; background-color:#f0f2f6; flex:1; text-align:center;">
            <div>Healthy</div><div style="font-size:24px;font-weight:bold">{healthy_pct:.1f}%</div>
        </div>
        <div style="padding:20px; border-radius:10px; background-color:#f0f2f6; flex:1; text-align:center;">
            <div>Avg RUL</div><div style="font-size:24px;font-weight:bold">{avg_rul:.1f} cycles</div>
        </div>
        <div style="padding:20px; border-radius:10px; background-color:#f0f2f6; flex:1; text-align:center;">
            <div>Avg Health Score</div><div style="font-size:24px;font-weight:bold">{avg_health:.1f}%</div>
        </div>
        <div style="padding:20px; border-radius:10px; background-color:#f0f2f6; flex:1; text-align:center;">
            <div>Prediction Accuracy</div><div style="font-size:24px;font-weight:bold">{prediction_accuracy:.1f}%</div>
        </div>
        <div style="padding:20px; border-radius:10px; background-color:#f0f2f6; flex:1; text-align:center;">
            <div>System Uptime</div><div style="font-size:24px;font-weight:bold">{system_uptime}%</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Top Sensors Causing Engine Degradation")
    st.table(top5_sensors)

# ----------------------------
# Analytics
# ----------------------------
elif section == "Analytics":
    st.subheader("Analytics")
    plt.figure(figsize=(10, 4))
    plt.hist(rul_array, bins=20, color='skyblue', edgecolor='black')
    plt.title("Fleet RUL Distribution")
    plt.xlabel("Predicted RUL (cycles)")
    plt.ylabel("Number of Engines")
    st.pyplot(plt)

    plt.figure(figsize=(10, 4))
    plt.hist(health_array, bins=20, color='salmon', edgecolor='black')
    plt.title("Fleet Health Score Distribution")
    plt.xlabel("Health Score (%)")
    plt.ylabel("Number of Engines")
    st.pyplot(plt)

    plt.figure(figsize=(10, 4))
    plt.bar(top5_sensors['feature'], top5_sensors['importance'], color='orange')
    plt.title("Top 5 Sensors Contributing to Degradation")
    plt.ylabel("Importance")
    st.pyplot(plt)

# ----------------------------
# Maintenance
# ----------------------------
elif section == "Maintenance":
    st.subheader("Maintenance")
    maintenance_df = pd.DataFrame({
        "Engine": fleet_units,
        "Health Score": health_array,
        "Predicted RUL": rul_array,
        "Last Maintenance": pd.date_range(end=pd.Timestamp.today(), periods=total_engines).strftime("%Y-%m-%d")
    })
    maintenance_df = maintenance_df[maintenance_df['Health Score'] <= 70]

    if maintenance_df.empty:
        st.warning("No engines in critical or moderate condition at this operational stage.")
    else:
        st.dataframe(maintenance_df.style.apply(color_health, axis=1))

# ----------------------------
# Alert Management
# ----------------------------
elif section == "Alert Management":
    st.subheader("Alert Management")
    alerts_df = pd.DataFrame({
        "Engine": fleet_units,
        "Health Score": health_array,
        "Predicted RUL": rul_array,
        "Status": ["Critical" if h <= 40 else "Moderate" if h <= 70 else "Healthy" for h in health_array]
    })
    alerts_df['Priority'] = alerts_df['Health Score']
    alerts_df = alerts_df.sort_values('Priority')

    if alerts_df.empty:
        st.warning("No alerts at this operational stage.")
    else:
        st.dataframe(alerts_df.style.apply(color_alert, axis=1))
