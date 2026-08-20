from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib


app = FastAPI(
    title="Predictive Maintenance ML API",
    description="Predicts industrial machine failure using an XGBoost ML pipeline.",
    version="1.0.0"
)

# Load trained preprocessing + ML pipeline
model = joblib.load("models/best_model.pkl")


class MachineData(BaseModel):
    machine_type: str
    air_temperature: float
    process_temperature: float
    rotational_speed: int
    torque: float
    tool_wear: int


@app.get("/")
def home():
    return {
        "message": "Predictive Maintenance ML API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "XGBoost"
    }


@app.post("/predict")
def predict(data: MachineData):

    input_data = pd.DataFrame(
        [{
            "Type": data.machine_type,
            "Air temperature [K]": data.air_temperature,
            "Process temperature [K]": data.process_temperature,
            "Rotational speed [rpm]": data.rotational_speed,
            "Torque [Nm]": data.torque,
            "Tool wear [min]": data.tool_wear
        }]
    )

    prediction = int(
        model.predict(input_data)[0]
    )

    probability = float(
        model.predict_proba(input_data)[0][1]
    )

    return {
        "prediction": prediction,
        "machine_status":
            "Failure Risk"
            if prediction == 1
            else "Normal",
        "failure_probability": round(
            probability,
            4
        )
    }