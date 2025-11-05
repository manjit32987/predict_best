import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

st.set_page_config(page_title="Flexible Prediction Model", layout="centered")
st.title("🎯 Flexible Input–Output Prediction Model")

# --- Load Excel File ---
uploaded_file = st.file_uploader("📂 Upload your Excel dataset", type=["xlsx", "xls", "csv"])

if uploaded_file:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.subheader("📊 Data Preview")
    st.write(df.head())

    # Encode categorical columns
    df_encoded = df.copy()
    label_encoders = {}
    for col in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    # --- User selects input and output columns ---
    st.sidebar.header("⚙️ Model Configuration")
    all_columns = df.columns.tolist()

    input_features = st.sidebar.multiselect("Select Input Columns", all_columns)
    output_feature = st.sidebar.selectbox("Select Output Column", [col for col in all_columns if col not in input_features])

    if input_features and output_feature:
        X = df_encoded[input_features]
        y = df_encoded[output_feature]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(random_state=42)
        model.fit(X_train, y_train)

        st.success(f"✅ Model trained to predict '{output_feature}' from {input_features}")

        # --- Input Section ---
        st.subheader("🧩 Enter Input Values")
        user_input = {}
        for col in input_features:
            if df[col].dtype == 'object':
                options = df[col].unique().tolist()
                user_choice = st.selectbox(f"{col}", options)
                user_input[col] = label_encoders[col].transform([user_choice])[0]
            else:
                user_input[col] = st.number_input(
                    f"{col}",
                    float(df[col].min()), float(df[col].max()), float(df[col].mean())
                )

        if st.button("🔮 Predict"):
            input_df = pd.DataFrame([user_input])
            pred = model.predict(input_df)[0]

            # Decode output if it was encoded
            if df[output_feature].dtype == 'object':
                pred = label_encoders[output_feature].inverse_transform([int(round(pred))])[0]

            st.success(f"🎯 Predicted {output_feature}: **{pred}**")

            # --- Graph ---
            st.subheader("📈 Input vs Predicted Output")
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(list(user_input.keys()), list(user_input.values()), color='skyblue', label='Inputs')
            ax.set_xlabel("Value")
            ax.legend()

            # Add prediction line or text
            ax.text(0.5, 1.05, f"Predicted {output_feature}: {pred}", transform=ax.transAxes,
                    fontsize=12, color='red', ha='center')
            st.pyplot(fig)
    else:
        st.warning("👈 Please select input and output columns from the sidebar.")

else:
    st.info("👆 Please upload your dataset file to begin.")
