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


st.set_page_config(page_title="House Price Estimator", layout="wide")
st.markdown("""<style>
.block-container {max-width: 1100px; padding-top: 4.5rem;}
.header {border-bottom: 1px solid #dbe1ea; padding-bottom: 1rem; margin-bottom: 1rem;}
.header h1 {padding: 0; font-size: 1.9rem;}
.header p {margin: .25rem 0 0; color: #5b6778;}
.result {background: #14284b; color: #fff; border-radius: 10px; padding: 1.5rem; margin-bottom: 1rem;}
.result span {font-size: .8rem; letter-spacing: .08em; text-transform: uppercase; opacity: .75;}
.result strong {display: block; font-size: 2.6rem;}
</style>
<div class="header"><h1>House Price Estimator</h1>
<p>Sale price estimates for homes in Ames, Iowa (USA), based on 2006 to 2010 sales</p></div>""",
            unsafe_allow_html=True)

saved = load_saved()
ranges = saved["ranges"]
values = {}


def number(column, name):
    low, middle, high = ranges[name]
    values[name] = column.number_input(LABELS[name], low, high, middle)


estimate_tab, model_tab = st.tabs(["Estimate", "Model performance"])

with estimate_tab:
    form_side, result_side = st.columns([3, 2], gap="large")

    with form_side, st.form("house"):
        st.markdown("**Property details**")
        left, right = st.columns(2)
        values["Neighborhood"] = left.selectbox(
            "Neighborhood", saved["neighborhoods"],
            index=saved["neighborhoods"].index("NAmes"),
            format_func=lambda code: NAMES.get(code, code),
        )
        low, middle, high = ranges["Overall Qual"]
        values["Overall Qual"] = right.slider(LABELS["Overall Qual"], low, high, middle)
        columns = st.columns(2)
        names = ["Gr Liv Area", "Total Bsmt SF", "Lot Area", "Year Built",
                 "Bedroom AbvGr", "Full Bath", "Garage Cars"]
        for i, name in enumerate(names):
            number(columns[i % 2], name)
        st.form_submit_button("Estimate price", type="primary", width="stretch")

    with result_side:
        price = saved["model"].predict(pd.DataFrame([values]))[0]
        low, high = saved["band"]
        median = saved["medians"][values["Neighborhood"]]
        st.markdown(f'<div class="result"><span>Estimated sale price</span>'
                    f"<strong>${price:,.0f}</strong></div>", unsafe_allow_html=True)
        st.metric("Likely range", f"${price * low / 1000:,.0f}k to ${price * high / 1000:,.0f}k",
                  border=True)
        st.metric("Neighborhood median", f"${median / 1000:,.0f}k", border=True)
        st.caption("The likely range held for about 80% of the test houses.")
        report = {"Neighborhood": NAMES.get(values["Neighborhood"], values["Neighborhood"]),
                  **{LABELS[k]: v for k, v in values.items() if k in LABELS},
                  "Estimated price (USD)": round(price)}
        st.download_button("Download estimate (CSV)",
                           pd.DataFrame([report]).to_csv(index=False),
                           "house_estimate.csv", "text/csv", width="stretch")

    st.markdown("**How living area changes the estimate**")
    low_area, _, high_area = ranges["Gr Liv Area"]
    areas = list(range(max(low_area, 500), min(high_area, 3500) + 1, 100))
    what_if = pd.DataFrame([{**values, "Gr Liv Area": area} for area in areas])
    curve = pd.DataFrame({"Living area (sq ft)": areas,
                          "Estimated price ($)": saved["model"].predict(what_if)})
    st.line_chart(curve, x="Living area (sq ft)", y="Estimated price ($)", height=280)
    st.caption("All other property details stay as entered above.")

with model_tab:
    st.write("Linear Regression on the log of the price, checked on houses not used for training.")
    first, second = st.columns(2)
    first.metric("R² score", "0.918", border=True)
    second.metric("Mean absolute error", "$16,607", border=True)
    folder = Path(__file__).parent
    first.image(str(folder / "important_features.png"))
    second.image(str(folder / "actual_vs_predicted.png"))
