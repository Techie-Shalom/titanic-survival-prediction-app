import pandas as pd
import joblib

from fastapi import FastAPI
from pydantic import BaseModel, Field
from pathlib import Path
import sklearn
print("scikit-learn version:", sklearn.__version__)

# Locate and load the trained pipeline
MODEL_PATH = Path(__file__).resolve().parent / "models" / "titanic_pipeline.pkl"
model = joblib.load(MODEL_PATH)

# Create the FastAPI application
app = FastAPI(
    title="Titanic Survival Prediction API",
    description="An API that predicts Titanic Passenger Survival",
    version="1.0"
)

# Define the expected passenger information
class Passenger(BaseModel):
    Pclass: int = Field(ge=1, le=3)
    Sex: str
    Age: float | None = Field(default=None, ge=0, le=100)
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)
    Fare: float = Field(ge=0)
    Cabin: str | None = None
    Embarked: str | None = None

# API Homepage / Health check
@app.get("/")
def home():
    return {
        "message": "Titanic Survival prediction API is running."
    }

@app.post("/predict")
def predict_survival(passenger: Passenger):
    # Convert incoming passenger data into a dataframe
    passenger_data = pd.DataFrame([passenger.model_dump()])

    # Generate a prediction
    prediction = int(model.predict(passenger_data)[0])

    # Convert prediction into a readable result
    result = "Survived" if prediction == 1 else "Did not survive"

    return {
        "prediction": prediction,
        "result": result
    }