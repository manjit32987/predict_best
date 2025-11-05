import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import MinMaxScaler

# --- Load trained model + encoders ---
with open("models.pkl", "rb") as f:
    models = pickle.load(f)

with open("encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

# --- Load original dataset for info and scaling ---
data_path = "data.xlsx"
if os.path.exists(data_path):
    df = pd.read_excel(data_path)
    n_rows, n_cols = df.shape
else:
    df = None
    n_rows, n_cols = 0, 0

# --- Streamlit UI setup ---
st.set_page_config(page_title="Prediction Dashboard", layout="wide")
st.title("🧠 Smart Healing Prediction Dashboard")
st.caption(f"📊 Trained on **{n_rows} rows × {n_cols} columns**")

# --- Sidebar selections ---
all_features = list(models.keys())

st.sidebar.header("⚙️ Model Configuration")
input_features = st.sidebar.multiselect("Select Input Features", all_features)
output_features = st.sidebar.multiselect(
    "Select Outputs to Predict",
    [f for f in all_features if f not in input_features]
)

if not input_features or not output_features:
    st.info("👈 Please select both input and output columns.")
    st.stop()

st.subheader("✍️ Enter Input Values")

# --- User Input ---
user_input = {}
for col in input_features:
    if col in encoders:  # categorical feature
        opts = encoders[col].classes_.tolist()
        val = st.selectbox(f"{col}", opts)
        user_input[col] = encoders[col].transform([val])[0]
    else:
        val = st.number_input(f"{col}", value=0.0)
        user_input[col] = val

# --- Predict button ---
if st.button("🔮 Predict"):
    st.subheader("🎯 Prediction Results")

    results = {}
    numeric_results = {}

    for target in output_features:
        model = models[target]
        model_features = model.feature_names_in_

        # Prepare DataFrame for prediction
        X = pd.DataFrame([user_input])
        for f in model_features:
            if f not in X.columns:
                X[f] = 0
        X = X[model_features]

        pred = model.predict(X)[0]

        # Decode categorical outputs
        if target in encoders:
            pred = encoders[target].inverse_transform([int(round(pred))])[0]

        results[target] = pred
        if isinstance(pred, (int, float)):
            numeric_results[target] = float(pred)

    # --- Display tables ---
    st.write("### 🧾 Inputs Given")
    st.dataframe(pd.DataFrame([user_input]), use_container_width=True)

    st.write("### ✅ Predicted Outputs")
    st.dataframe(pd.DataFrame([results]), use_container_width=True)

    # --- Combine numeric inputs and outputs ---
    st.subheader("📊 Normalized Input vs Output Graph (0–100 scale)")

    combined_data = {}

    # Add numeric inputs
    for key, val in user_input.items():
        if isinstance(val, (int, float)):
            combined_data[f"Input: {key}"] = val

    # Add numeric outputs
    for key, val in numeric_results.items():
        combined_data[f"Output: {key}"] = val

    # Normalize values to 0–100
    if combined_data:
        values = list(combined_data.values())
        scaler = MinMaxScaler(feature_range=(0, 100))
        scaled_values = scaler.fit_transform(pd.DataFrame(values)).flatten()

        normalized_data = dict(zip(combined_data.keys(), scaled_values))

        # Plot normalized bar chart
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar(
            list(normalized_data.keys()),
            list(normalized_data.values()),
            color=["#1f77b4" if "Input" in k else "#ff7f0e" for k in normalized_data.keys()],
            alpha=0.85,
        )

        # Add labels above bars
        for bar, (key, val) in zip(bars, normalized_data.items()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        ax.set_ylabel("Scaled Value (0–100%)")
        ax.set_title("Inputs (blue) vs Predicted Outputs (orange)")
        plt.ylim(0, 110)
        plt.xticks(rotation=0, ha="center")
        st.pyplot(fig)

    # --- Show categorical inputs/outputs as text ---
    text_summary = []
    for col in input_features:
        if col in encoders:
            cat_value = encoders[col].inverse_transform([int(user_input[col])])[0]
            text_summary.append(f"**Input {col}** → `{cat_value}`")

    for col in output_features:
        if col in encoders:
            cat_value = results[col]
            text_summary.append(f"**Predicted {col}** → `{cat_value}`")

    if text_summary:
        st.markdown("### 🧬 Category Details")
        for line in text_summary:
            st.markdown(line)
