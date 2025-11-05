import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# Load your dataset
data = pd.read_excel("data.xlsx")
print(f"📊 Dataset shape: {data.shape}")

# Drop empty or unnamed columns
drop_cols = [c for c in data.columns if "Unnamed" in str(c) or data[c].isna().all()]
if drop_cols:
    print(f"🗑️ Dropping useless columns: {drop_cols}")
    data = data.drop(columns=drop_cols)

# Create folder for models
os.makedirs("models", exist_ok=True)
encoders = {}

# Train a model for each target column
for target in data.columns:
    print(f"\n🔹 Training model for: {target}")

    if data[target].isna().all() or data[target].nunique() <= 1:
        print(f"⚠️ Skipping {target} (empty or constant)")
        continue

    X = data.drop(columns=[target]).fillna(0)
    y = data[target]

    # Handle categorical columns
    if y.dtype == "object" or y.apply(lambda v: isinstance(v, str)).any():
        y = y.astype(str)
        le = LabelEncoder()
        y = le.fit_transform(y)
        encoders[target] = le
        model = RandomForestClassifier(random_state=42)
    else:
        y = pd.to_numeric(y, errors="coerce").fillna(0)
        model = RandomForestRegressor(random_state=42)

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        model.fit(X_train, y_train)
    except Exception as e:
        print(f"⚠️ Skipping {target} (error: {e})")
        continue

    safe_name = target.replace(" ", "_").replace("/", "_")
    joblib.dump(model, f"models/{safe_name}_model.pkl")
    print(f"✅ Model saved for {target}")

# Save encoders
if encoders:
    joblib.dump(encoders, "models/encoders.pkl")
    print("✅ Encoders saved → models/encoders.pkl")

print("\n🎉 Training complete! All models saved in 'models/' folder.")
