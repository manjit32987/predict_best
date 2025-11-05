import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# --- Load dataset ---
df = pd.read_excel("data.xlsx")

# Encode all categorical columns
encoders = {}
df_encoded = df.copy()
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df[col])
    encoders[col] = le

# --- Save encoded data and encoders ---
with open("encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)

# --- Train a RandomForest for each column as target ---
models = {}
for target in df_encoded.columns:
    X = df_encoded.drop(columns=[target])
    y = df_encoded[target]
    model = RandomForestRegressor(random_state=42)
    model.fit(X, y)
    models[target] = model
    print(f"Trained model for predicting: {target}")

# Save all trained models
with open("models.pkl", "wb") as f:
    pickle.dump(models, f)

print("✅ All models trained and saved successfully!")
