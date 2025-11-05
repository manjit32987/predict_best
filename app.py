import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import numpy as np

st.set_page_config(page_title="Prediction Model", layout="wide")
st.title("🧪 Crack Healing Prediction Model")

# Load dataset
data_path = "data.xlsx"
if not os.path.exists(data_path):
    st.error("❌ data.xlsx not found in project folder.")
    st.stop()

data = pd.read_excel(data_path)
all_columns = data.columns.tolist()

# Load encoders
encoders_path = "models/encoders.pkl"
encoders = joblib.load(encoders_path) if os.path.exists(encoders_path) else {}

# Load trained models
model_files = [f for f in os.listdir("models") if f.endswith("_model.pkl")]
trained_targets = [f.replace("_model.pkl", "").replace("_", " ") for f in model_files]

st.sidebar.header("⚙️ Configuration")

input_features = st.sidebar.multiselect(
    "Select Input Features:",
    all_columns,
    default=all_columns[:3],
)

target_features = st.sidebar.multiselect(
    "Select Target Features to Predict:",
    [t for t in trained_targets if t not in input_features],
    default=[trained_targets[0]] if trained_targets else [],
)

# Input fields
sample = {}
st.subheader("🧩 Enter Input Values")
cols = st.columns(len(input_features))
for i, col in enumerate(input_features):
    with cols[i]:
        if data[col].dtype == "object":
            sample[col] = st.selectbox(col, sorted(data[col].dropna().unique()))
        else:
            sample[col] = st.number_input(col, value=float(data[col].mean()))

# Predict button
if st.button("🔮 Predict"):
    st.subheader("📈 Prediction Results")

    results = {}
    numeric_results = {}

    for target in target_features:
        model_path = f"models/{target.replace(' ', '_')}_model.pkl"
        if not os.path.exists(model_path):
            st.warning(f"No model found for {target}")
            continue

        model = joblib.load(model_path)
        X = pd.DataFrame([sample])
        X = X.reindex(columns=model.feature_names_in_, fill_value=0)

        pred = model.predict(X)
        if target in encoders:
            pred = encoders[target].inverse_transform(pred.astype(int))

        results[target] = pred[0]
        if isinstance(pred[0], (int, float, np.integer, np.floating)):
            numeric_results[target] = float(pred[0])

        st.write(f"**{target} → {pred[0]}**")

    # Combine numeric inputs and outputs
    st.subheader("📊 Input vs Predicted Comparison")
    numeric_inputs = {k: v for k, v in sample.items() if isinstance(v, (int, float))}

    combined = {**numeric_inputs, **numeric_results}
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(combined.keys(), combined.values(), color=["#3498db"] * len(numeric_inputs) + ["#2ecc71"] * len(numeric_results))
    ax.set_ylabel("Value")
    ax.set_title("Input vs Predicted Outputs")
    plt.xticks(rotation=45, ha="right")
    st.pyplot(fig)
