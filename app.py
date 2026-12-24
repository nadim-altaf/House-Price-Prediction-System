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


st.set_page_config(page_title="House Price Prediction", page_icon="🏡")
st.markdown("""<style>
.block-container {max-width: 760px; padding-top: 2.5rem;}
.hero, .result {background: linear-gradient(135deg, #115e59, #0f766e); color: #fff;
  border-radius: 16px; padding: 1.6rem 1.8rem; margin-bottom: 1rem;}
.hero h1 {color: #fff; margin: 0; padding: 0; font-size: 2rem;}
.hero p, .result p {margin: .3rem 0 0; opacity: .85;}
.result {text-align: center;}
.result strong {display: block; font-size: 2.8rem; line-height: 1.3;}
</style>
<div class="hero"><h1>🏡 House Price Prediction</h1>
<p>Estimate a home’s sale price in Ames, Iowa (USA), based on 2006 to 2010 sales.</p></div>""",
            unsafe_allow_html=True)

saved = load_saved()
ranges = saved["ranges"]
values = {}


def number(column, name):
    low, middle, high = ranges[name]
    values[name] = column.number_input(LABELS[name], low, high, middle)


with st.form("house"):
    st.subheader("📍 Location and quality")
    left, right = st.columns(2)
    values["Neighborhood"] = left.selectbox(
        "Neighborhood", saved["neighborhoods"],
        index=saved["neighborhoods"].index("NAmes"),
        format_func=lambda code: NAMES.get(code, code),
    )
    low, middle, high = ranges["Overall Qual"]
    values["Overall Qual"] = right.slider(LABELS["Overall Qual"], low, high, middle)

    st.subheader("📐 Size and age")
    left, right = st.columns(2)
    for column, name in zip([left, right] * 2,
                            ["Gr Liv Area", "Total Bsmt SF", "Lot Area", "Year Built"]):
        number(column, name)

    st.subheader("🛏️ Rooms and parking")
    for column, name in zip(st.columns(3), ["Bedroom AbvGr", "Full Bath", "Garage Cars"]):
        number(column, name)

    submitted = st.form_submit_button("Predict price", type="primary", width="stretch")

if submitted:
    price = saved["model"].predict(pd.DataFrame([values]))[0]
    low, high = saved["band"]
    median = saved["medians"][values["Neighborhood"]]
    st.markdown(f'<div class="result"><p>Estimated price</p><strong>${price:,.0f}</strong></div>',
                unsafe_allow_html=True)
    first, second = st.columns(2)
    first.metric("Likely range", f"${price * low / 1000:,.0f}k to ${price * high / 1000:,.0f}k",
                 border=True)
    second.metric("Neighborhood median", f"${median / 1000:,.0f}k", border=True)
    st.caption("The range held for about 80% of the test houses.")

with st.expander("About the model"):
    st.write("Linear Regression on the log of the price. Test R²: 0.918.")
    folder = Path(__file__).parent
    st.image(str(folder / "important_features.png"))
    st.image(str(folder / "actual_vs_predicted.png"))
