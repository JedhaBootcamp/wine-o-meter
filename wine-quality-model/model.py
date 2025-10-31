# Retry with fixed JSON serialization (cast NumPy/Pandas scalars to Python floats)
import io, json, joblib, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# ────────────────────────────────────────────────
# 🧠 Load dataset
# ────────────────────────────────────────────────
path = "/home/app/data/wine-quality.csv"
df = pd.read_csv(path)

FEATURE_COLUMNS = [
    'fixed acidity','volatile acidity','citric acid','residual sugar','chlorides',
    'free sulfur dioxide','total sulfur dioxide','density','pH','sulphates','alcohol','type'
]
TARGET_COLUMN = 'quality'

X = df[FEATURE_COLUMNS].astype(float)
y = df[TARGET_COLUMN].astype(int)

# ────────────────────────────────────────────────
# ⚙️ Train a simple model pipeline
# ────────────────────────────────────────────────
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000, random_state=42))
])
pipeline.fit(X, y)

artifact = {
    "model": pipeline,
    "feature_names": FEATURE_COLUMNS,
    "target_name": TARGET_COLUMN,
    "classes_": np.unique(y).astype(int).tolist(),
    "note": "Trained on small sample data for demo purposes."
}

# ────────────────────────────────────────────────
# 💾 Save model artifact
# ────────────────────────────────────────────────
model_path = "./model/model-wine-o-meter.joblib"
joblib.dump(artifact, model_path)
print(f"✅ Model saved successfully at: {model_path}")

# ────────────────────────────────────────────────
# 🧪 Test loading & prediction
# ────────────────────────────────────────────────
try:
    loaded_artifact = joblib.load(model_path)
    model = loaded_artifact["model"]
    feature_names = loaded_artifact["feature_names"]

    # Pick one random row to test
    sample = X.iloc[[0]].to_numpy().tolist()
    pred = model.predict(sample)

    print("✅ Pickle load test successful!")
    print(f"Features used: {feature_names}")
    print(f"Sample input: {sample}")
    print(f"Predicted quality: {pred.tolist()}")
except Exception as e:
    print("❌ Pickle test failed:", e)
