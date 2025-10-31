# app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, conlist
from typing import List, Annotated
import joblib
import aiohttp
import tempfile
import os
from pprint import pprint

# ────────────────────────────────────────────────
# 🧠 App metadata and initialization
# ────────────────────────────────────────────────
description = """
🍷 Dataset Description – Wine Quality Data

This model was trained on a dataset of 6,497 wines with 14 attributes 
describing key chemical properties that influence wine quality.
Each observation represents a single wine sample.

Feature summary:

1. fixed acidity — nonvolatile acids (don’t evaporate easily)
2. volatile acidity — acetic acid amount (too high → vinegar taste)
3. citric acid — contributes freshness to the wine
4. residual sugar — remaining sugar after fermentation
5. chlorides — amount of salt in the wine
6. free sulfur dioxide — prevents oxidation and microbial growth
7. total sulfur dioxide — total SO₂ content (affects taste if >50ppm)
8. density — close to water; depends on sugar and alcohol content
9. pH — acidity level (typical wines are between 3–4)
10. sulphates — antioxidant and antimicrobial additive
11. alcohol — percent alcohol content
12. quality — wine quality score between 0 (bad) and 10 (excellent)
13. type — 0 for red wine, 1 for white wine
14. id — row identifier (not used in model)

👉 The model predicts the **quality** score based on all other features.
"""

tags_metadata = [
    {
        "name": "Prediction Endpoints",
        "description": "Endpoints related to model inference and predictions."
    }
]

app = FastAPI(
    title="🍷 Wine-O-Meter API",
    description=description,
    version="1.0.0",
    contact={
        "name": "Jedha",
        "url": "https://jedha.co"
    },
    openapi_tags=tags_metadata
)

# ────────────────────────────────────────────────
# 📦 Model loading
# ────────────────────────────────────────────────
MODEL_URL = "https://full-stack-assets.s3.eu-west-3.amazonaws.com/Deployment/D07/model-wine-o-meter.joblib"

async def load_model():
    # aiohttp creates an asynchronous HTTP client session
    async with aiohttp.ClientSession() as session:
        async with session.get(MODEL_URL) as response:
            if response.status != 200:
                raise RuntimeError(f"Failed to fetch model: {response.status}")
            
            # We temporarily save the downloaded model bytes to a file
            # because joblib.load() expects a file path (not bytes).
            # 'delete=False' means: keep it after closing, so joblib can open it.
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                tmp.write(await response.read())
            artifact = joblib.load(tmp.name)

            print("\n" + "="*35)
            print("🧠  MODEL PARAMETERS")
            print("="*35)
            pprint({
                "Feature names": artifact.get("feature_names", "N/A"),
                "Target name": artifact.get("target_name", "N/A"),
                "Classes": artifact.get("classes_", "N/A"),
                "Note": artifact.get("note", "N/A")
            }, sort_dicts=False)
            print("="*35 + "\n")

    return artifact["model"]

classifier = None

@app.on_event("startup")
async def startup_event():
    """
    Load the model once when the API starts.
    """
    global classifier
    classifier = await load_model()
    print("✅ Model loaded successfully.")


# ────────────────────────────────────────────────
# 📘 Data validation (Pydantic)
# ────────────────────────────────────────────────
class WineInput(BaseModel):
    """
    Defines the structure of incoming JSON payloads.
    
    Expected order of features:
    [fixed acidity, volatile acidity, citric acid, residual sugar, chlorides,
     free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol, type]
    
    Example:
    {
        "input": [[7.0, 0.27, 0.36, 20.7, 0.045, 45, 170,
                   1.001, 3.0, 0.45, 8.8, 1]]
    }
    """
    # Each element inside "input" must be a list of exactly 12 floats
    input:  List[Annotated[conlist(float, min_length=12, max_length=12), ...]]

# ────────────────────────────────────────────────
# 🧭 Routes
# ────────────────────────────────────────────────
@app.get("/", tags=["Introduction Endpoints"])
async def index():
    """
    Simple root endpoint.
    """
    return {"message": "Welcome to the 🍷 Wine-O-Meter API! Visit /docs to explore."}


@app.post("/predict", tags=["Prediction Endpoints"])
async def predict(data: WineInput):
    """
    Use the pre-trained model to predict wine quality.
    """
    if classifier is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")

    try:
        prediction = classifier.predict(data.input)
        prediction = [int(p) for p in prediction]  # ensure JSON serializable
        return {"prediction": prediction}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ────────────────────────────────────────────────
# 🚀 Local run
# ────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT")))
