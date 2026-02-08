from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from typing import List

app = FastAPI()

model = joblib.load("model.joblib")

class InputData(BaseModel):
    data: List[float]

@app.get("/")
def home():
    return {"message": "ML Model API Running"}

@app.post("/predict")
def predict(input: InputData):
    arr = np.array(input.data).reshape(1, -1)
    prediction = model.predict(arr)
    return {"prediction": int(prediction[0])}
