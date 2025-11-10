from fastapi import FastAPI, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import joblib
import pandas as pd
import os

app = FastAPI(title="CBC Diagnosis API", version="1.0")

# السماح بالاتصال من أي تطبيق (موبايل أو ويب)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# تحميل النموذج
MODEL_PATH = os.getenv("MODEL_PATH", "model.pkl")
try:
    model = joblib.load(MODEL_PATH)
    MODEL_OK = True
except Exception as e:
    MODEL_OK = False
    MODEL_ERR = str(e)

@app.get("/")
def home():
    return {
        "service": "CBC Diagnosis API",
        "model_loaded": MODEL_OK,
        "note": "Use POST /predict_values with CBC JSON"
    }

@app.post("/predict_values")
def predict_values(payload: dict = Body(...)):
    """
    مثال إدخال:
    {
      "WBC": 7.4,
      "HGB": 13.2,
      "PLT": 210,
      "RBC": 4.8,
      "MCV": 86,
      "MCH": 29,
      "MCHC": 33,
      "RDW": 12.5
    }
    """
    if not MODEL_OK:
        return JSONResponse({"error": f"Model not loaded: {MODEL_ERR}"}, status_code=500)

    df = pd.DataFrame([payload])
    pred = model.predict(df)[0]

    if hasattr(model, "predict_proba"):
        proba = float(max(model.predict_proba(df)[0]))
    else:
        proba = None

    return {
        "input": payload,
        "diagnosis": str(pred),
        "confidence": proba
    }
