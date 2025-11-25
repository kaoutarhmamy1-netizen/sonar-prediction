from fastapi import FastAPI, File, UploadFile
import joblib
import pandas as pd
import numpy as np

# Charger le modèle entraîné
model = joblib.load("best_random_forest_pipeline.pkl")

app = FastAPI(title="SONAR vs MINE Prediction API")

@app.post("/predict_csv")
async def predict_csv(file: UploadFile = File(...)):

    contents = await file.read()
    df = pd.read_csv(pd.io.common.BytesIO(contents), header=None)

    if df.shape[1] != 60:
        return {"error": "Le fichier doit contenir exactement 60 colonnes"}

    # NOMMER LES COLONNES (INDISPENSABLE pour les pipelines sklearn)
    df.columns = [f"col_{i}" for i in range(60)]

    # TRÈS IMPORTANT → UTILISER df, PAS df.values
    predictions = model.predict(df)

    return {"predictions": predictions.tolist()}
