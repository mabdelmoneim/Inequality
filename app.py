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

st.markdown(
"""
Enter country data to **predict the income inequality for 2021**.

Inequality values range from **0 to 100**:
- **0** → perfect equality  
- **100** → extreme inequality
"""
)

# ---------- COUNTRY ----------
country = st.text_input(
    "Country",
    help="Enter the country name for the prediction."
)

# ---------- LOCATION ----------
continent = st.selectbox(
    "Continent",
    ["Africa", "America", "Asia", "Europe", "Oceania"],
    help="Select the continent where the country is located."
)

hemisphere = st.selectbox(
    "Hemisphere",
    ["Northern", "Southern"],
    help="Select the hemisphere where the country is located."
)

# ---------- HDI ----------
hdi_rank = st.number_input(
    "HDI Rank (2021)",
    min_value=1,
    max_value=191,
    step=1,
    help="""
Human Development Index Rank.

Measures development using:
- Life expectancy
- Education
- Income

Range: **1 – 191**

1 → Highest development  
191 → Lowest development
"""
)

# ---------- INEQUALITY ----------
st.subheader("Income Inequality History (2015–2020)")
st.caption("Values range from **0 to 100**. Higher values indicate greater inequality.")

col1, col2, col3 = st.columns(3)

with col1:
    i2015 = st.number_input(
        "Inequality 2015",
        min_value=0.0,
        max_value=100.0,
        step=0.1,
        help="Income inequality index for 2015 (0–100)."
    )

    i2018 = st.number_input(
        "Inequality 2018",
        min_value=0.0,
        max_value=100.0,
        step=0.1,
        help="Income inequality index for 2018 (0–100)."
    )

with col2:
    i2016 = st.number_input(
        "Inequality 2016",
        min_value=0.0,
        max_value=100.0,
        step=0.1,
        help="Income inequality index for 2016 (0–100)."
    )

    i2019 = st.number_input(
        "Inequality 2019",
        min_value=0.0,
        max_value=100.0,
        step=0.1,
        help="Income inequality index for 2019 (0–100)."
    )

with col3:
    i2017 = st.number_input(
        "Inequality 2017",
        min_value=0.0,
        max_value=100.0,
        step=0.1,
        help="Income inequality index for 2017 (0–100)."
    )

    i2020 = st.number_input(
        "Inequality 2020",
        min_value=0.0,
        max_value=100.0,
        step=0.1,
        help="Income inequality index for 2020 (0–100)."
    )

# ================= PREDICT =================
if st.button("Predict Inequality"):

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

    # ---------- TREND CHART ----------
    trend = [i2015, i2016, i2017, i2018, i2019, i2020, prediction]

    chart_df = pd.DataFrame({
        "Year": [2015, 2016, 2017, 2018, 2019, 2020, 2021],
        "Inequality": trend
    })

    st.subheader("Inequality Trend (2015–2021)")
    st.line_chart(chart_df.set_index("Year"))