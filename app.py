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

NAMES = {
    "Blmngtn": "Bloomington Heights", "Blueste": "Bluestem", "BrDale": "Briardale",
    "BrkSide": "Brookside", "ClearCr": "Clear Creek", "CollgCr": "College Creek",
    "Crawfor": "Crawford", "Edwards": "Edwards", "Gilbert": "Gilbert",
    "Greens": "Greens", "GrnHill": "Green Hills", "IDOTRR": "Iowa DOT and Rail Road",
    "Landmrk": "Landmark", "MeadowV": "Meadow Village", "Mitchel": "Mitchell",
    "NAmes": "North Ames", "NPkVill": "Northpark Villa", "NWAmes": "Northwest Ames",
    "NoRidge": "Northridge", "NridgHt": "Northridge Heights", "OldTown": "Old Town",
    "SWISU": "South and West of Iowa State University", "Sawyer": "Sawyer",
    "SawyerW": "Sawyer West", "Somerst": "Somerset", "StoneBr": "Stone Brook",
    "Timber": "Timberland", "Veenker": "Veenker",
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
values["Neighborhood"] = st.selectbox(
    "Neighborhood", saved["neighborhoods"],
    index=saved["neighborhoods"].index("NAmes"),
    format_func=lambda code: NAMES.get(code, code),
)

if st.button("Predict price", type="primary"):
    price = saved["model"].predict(pd.DataFrame([values]))[0]
    low, high = saved["band"]
    median = saved["medians"][values["Neighborhood"]]
    st.success(f"Estimated price: ${price:,.0f}")
    first, second = st.columns(2)
    first.metric("Likely range", f"${price * low / 1000:,.0f}k to ${price * high / 1000:,.0f}k")
    second.metric("Neighborhood median", f"${median / 1000:,.0f}k")
    st.caption("The range held for about 80% of the test houses.")

with st.expander("About the model"):
    st.write("Linear Regression on the log of the price. Test R²: 0.918.")
    folder = Path(__file__).parent
    st.image(str(folder / "important_features.png"))
    st.image(str(folder / "actual_vs_predicted.png"))
