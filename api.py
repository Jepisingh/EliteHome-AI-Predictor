from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

app = FastAPI(title="House Price Prediction API")

# Input schema
class HouseInput(BaseModel):
    avg_income: float
    house_age: float
    rooms: float
    bedrooms: float
    population: float

@app.get("/")
def home():
    return {"message": "House Price Prediction API is running"}

@app.post("/predict")
def predict_price(data: HouseInput):
    input_data = np.array([[ 
        data.avg_income,
        data.house_age,
        data.rooms,
        data.bedrooms,
        data.population
    ]])

    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)[0]

    return {
        "Predicted House Price": round(prediction, 2)
    }
