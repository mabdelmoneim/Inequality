import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ================= CONFIG =================
st.set_page_config(page_title="Income Inequality Predictor", layout="centered")

# ================= LOAD MODEL =================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

model = joblib.load(MODEL_DIR / "inequality_model.pkl")
model_columns = joblib.load(MODEL_DIR / "model_columns.pkl")


def clean(x):
    return x.strip().title()


# ================= UI =================
st.title("Global Income Inequality Predictor")

st.markdown("Enter country data to predict inequality for 2021.")

# --- Inputs ---
country = st.text_input("Country")

continent = st.selectbox("Continent", ["Africa", "America", "Asia", "Europe", "Oceania"])
hemisphere = st.selectbox("Hemisphere", ["Northern", "Southern"])

hdi_rank = st.number_input(
    "HDI Rank (2021)",
    min_value=1.0,
    help="Human Development Index (HDI) Rank measures a country's development based on life expectancy, education, and income. A lower rank means higher human development."
)
st.subheader("Inequality (2015–2020)")
col1, col2, col3 = st.columns(3)

with col1:
    i2015 = st.number_input("2015", 0.0, 100.0)
    i2018 = st.number_input("2018", 0.0, 100.0)

with col2:
    i2016 = st.number_input("2016", 0.0, 100.0)
    i2019 = st.number_input("2019", 0.0, 100.0)

with col3:
    i2017 = st.number_input("2017", 0.0, 100.0)
    i2020 = st.number_input("2020", 0.0, 100.0)

# ================= PREDICT =================
if st.button("Predict"):

    input_data = {
        "country": country,
        "Continent": clean(continent),
        "Hemisphere": clean(hemisphere),
        "HDI Rank (2021)": hdi_rank,
        "Inequality in income (2015)": i2015,
        "Inequality in income (2016)": i2016,
        "Inequality in income (2017)": i2017,
        "Inequality in income (2018)": i2018,
        "Inequality in income (2019)": i2019,
        "Inequality in income (2020)": i2020,
    }

    df = pd.DataFrame([input_data])
    df = pd.get_dummies(df)
    df = df.reindex(columns=model_columns, fill_value=0)

    prediction = model.predict(df)[0]

    # ================= OUTPUT =================
    st.success(f"Predicted Inequality 2021: {round(prediction, 2)}")

    # Trend chart
    trend = [i2015, i2016, i2017, i2018, i2019, i2020, prediction]

    chart_df = pd.DataFrame({
        "Year": [2015, 2016, 2017, 2018, 2019, 2020, 2021],
        "Inequality": trend
    })

    st.line_chart(chart_df.set_index("Year"))