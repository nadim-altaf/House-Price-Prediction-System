"""House price prediction app: streamlit run app.py"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

LABELS = {
    "Overall Qual": "Overall quality (1 to 10)",
    "Gr Liv Area": "Living area above ground (sq ft)",
    "Total Bsmt SF": "Basement area (sq ft)",
    "Garage Cars": "Garage capacity (cars)",
    "Full Bath": "Full bathrooms",
    "Bedroom AbvGr": "Bedrooms",
    "Year Built": "Year built",
    "Lot Area": "Lot area (sq ft)",
}


@st.cache_resource
def load_saved():
    return joblib.load(Path(__file__).parent / "house_price_model.joblib")


saved = load_saved()
st.title("House Price Prediction")
st.caption("Estimates based on home sales in Ames, Iowa (USA), 2006 to 2010.")

values = {}
columns = st.columns(2)
for i, (name, (low, middle, high)) in enumerate(saved["ranges"].items()):
    values[name] = columns[i % 2].number_input(LABELS[name], low, high, middle)
values["Neighborhood"] = st.selectbox("Neighborhood", saved["neighborhoods"])

if st.button("Predict price", type="primary"):
    price = saved["model"].predict(pd.DataFrame([values]))[0]
    st.success(f"Estimated price: ${price:,.0f}")
