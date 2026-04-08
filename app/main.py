from fastapi import FastAPI
import joblib
import pandas as pd
from pathlib import Path
from app.schema import InequalityInput

app = FastAPI(title="Income Inequality Prediction API")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"

model = joblib.load(MODEL_DIR / "inequality_model.pkl")
model_columns = joblib.load(MODEL_DIR / "model_columns.pkl")


def clean(x: str):
    return x.strip().title()


@app.get("/")
def home():
    return {"message": "Income Inequality Prediction API is running 🚀"}


@app.post("/predict")
def predict(data: InequalityInput):

    input_data = pd.DataFrame([{
        "Continent": clean(data.continent),
        "Hemisphere": clean(data.hemisphere),
        "Human Development Groups": clean(data.human_development),
        "UNDP Developing Regions": clean(data.region),
        "HDI Rank (2021)": data.hdi_rank,
        "Inequality in income (2015)": data.inequality_2015,
        "Inequality in income (2016)": data.inequality_2016,
        "Inequality in income (2017)": data.inequality_2017,
        "Inequality in income (2018)": data.inequality_2018,
        "Inequality in income (2019)": data.inequality_2019,
        "Inequality in income (2020)": data.inequality_2020
    }])

    input_data = pd.get_dummies(input_data)
    input_data = input_data.reindex(columns=model_columns, fill_value=0)

    try:
        prediction = model.predict(input_data)
        return {"prediction": float(prediction[0])}
    except Exception as e:
        return {"error": str(e)}