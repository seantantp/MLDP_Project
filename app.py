"""
HomeValue.sg — Instant HDB Resale Price Estimator
Streamlit web app for the MLDP project (CAI2C08).

Loads the trained scikit-learn pipeline (preprocessing + tuned Random Forest)
saved from mldp.ipynb and serves instant resale price estimates.
"""

import datetime
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Page config & styling
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="HomeValue.sg | HDB Resale Price Estimator",
    page_icon="\U0001F3E0",
    layout="centered",
)

st.markdown(
    """
    <style>
    .main { background-color: #0E1117; }
    .hv-header {
        padding: 1.2rem 1.5rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #1E3A5F 0%, #16697A 100%);
        margin-bottom: 1.5rem;
    }
    .hv-header h1 { color: #FFFFFF; margin-bottom: 0.2rem; font-size: 1.8rem; }
    .hv-header p { color: #D6E8EE; margin: 0; font-size: 0.95rem; }
    .hv-result {
        padding: 1.5rem;
        border-radius: 14px;
        background-color: #142830;
        border: 1px solid #2A5C66;
        text-align: center;
        margin-top: 1rem;
    }
    .hv-price { font-size: 2.4rem; font-weight: 700; color: #4FD1C5; }
    .hv-caption { color: #9FB4BA; font-size: 0.85rem; }
    .stButton>button {
        background-color: #16697A;
        color: white;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.6rem 1.2rem;
        border: none;
    }
    .stButton>button:hover { background-color: #1E8A9E; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hv-header">
        <h1>&#127968; HomeValue.sg</h1>
        <p>Instant, data-driven HDB resale price estimates — for buyers, sellers, and agents.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Load model
# ----------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hdb_price_model.pkl")


@st.cache_resource
def load_model(path):
    return joblib.load(path)


model = None
model_load_error = None
try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    model_load_error = (
        f"Model file not found at `{MODEL_PATH}`. Make sure `hdb_price_model.pkl` "
        "(saved at the end of mldp.ipynb) is in the same folder as this app."
    )
except Exception as e:  # noqa: BLE001
    model_load_error = f"Couldn't load the model: {e}"

if model_load_error:
    st.error(model_load_error)
    st.stop()

# ----------------------------------------------------------------------------
# Reference data for dropdowns (must match categories the model was trained on)
# ----------------------------------------------------------------------------
TOWNS = [
    "ANG MO KIO", "BEDOK", "BISHAN", "BUKIT BATOK", "BUKIT MERAH", "BUKIT PANJANG",
    "BUKIT TIMAH", "CENTRAL AREA", "CHOA CHU KANG", "CLEMENTI", "GEYLANG", "HOUGANG",
    "JURONG EAST", "JURONG WEST", "KALLANG/WHAMPOA", "MARINE PARADE", "PASIR RIS",
    "PUNGGOL", "QUEENSTOWN", "SEMBAWANG", "SENGKANG", "SERANGOON", "TAMPINES",
    "TOA PAYOH", "WOODLANDS", "YISHUN",
]

FLAT_TYPES = ["1 ROOM", "2 ROOM", "3 ROOM", "4 ROOM", "5 ROOM", "EXECUTIVE", "MULTI-GENERATION"]

FLAT_MODELS = [
    "2-room", "3Gen", "Adjoined flat", "Apartment", "DBSS", "Improved",
    "Improved-Maisonette", "Maisonette", "Model A", "Model A-Maisonette", "Model A2",
    "Multi Generation", "New Generation", "Premium Apartment", "Premium Apartment Loft",
    "Premium Maisonette", "Simplified", "Standard", "Terrace", "Type S1", "Type S2",
]

STOREY_BANDS = {
    "01 TO 03": 2.0, "04 TO 06": 5.0, "07 TO 09": 8.0, "10 TO 12": 11.0,
    "13 TO 15": 14.0, "16 TO 18": 17.0, "19 TO 21": 20.0, "22 TO 24": 23.0,
    "25 TO 27": 26.0, "28 TO 30": 29.0, "31 TO 33": 32.0, "34 TO 36": 35.0,
    "37 TO 39": 38.0, "40 TO 42": 41.0, "43 TO 45": 44.0, "46 TO 48": 47.0,
    "49 TO 51": 50.0,
}

LEASE_TERM_YEARS = 99

# ----------------------------------------------------------------------------
# Input form
# ----------------------------------------------------------------------------
st.subheader("Flat details")

with st.form("estimate_form"):
    col1, col2 = st.columns(2)
    with col1:
        town = st.selectbox("Town", TOWNS, index=TOWNS.index("ANG MO KIO"))
        flat_type = st.selectbox("Flat Type", FLAT_TYPES, index=FLAT_TYPES.index("4 ROOM"))
        flat_model = st.selectbox("Flat Model", FLAT_MODELS, index=FLAT_MODELS.index("Model A"))
    with col2:
        floor_area_sqm = st.number_input(
            "Floor Area (sqm)", min_value=28.0, max_value=370.0, value=95.0, step=1.0,
            help="Typical HDB flats range from about 30 sqm (1-room) to 370 sqm (large executive/maisonette).",
        )
        storey_label = st.selectbox("Storey Range", list(STOREY_BANDS.keys()), index=2)
        lease_commence_year = st.number_input(
            "Lease Commencement Year", min_value=1966, max_value=datetime.date.today().year,
            value=1990, step=1,
            help="The year printed on your HDB lease / found on the HDB resale portal.",
        )

    submitted = st.form_submit_button("Get Price Estimate")

# ----------------------------------------------------------------------------
# Validation + prediction
# ----------------------------------------------------------------------------
if submitted:
    errors = []
    if floor_area_sqm < 28 or floor_area_sqm > 370:
        errors.append("Floor area must be between 28 and 370 sqm.")
    if lease_commence_year < 1966 or lease_commence_year > datetime.date.today().year:
        errors.append(f"Lease commencement year must be between 1966 and {datetime.date.today().year}.")

    if errors:
        for e in errors:
            st.error(e)
    else:
        today = datetime.date.today()
        flat_age = today.year - lease_commence_year
        remaining_lease_years = max(LEASE_TERM_YEARS - flat_age, 0.0)
        storey_mid = STOREY_BANDS[storey_label]

        input_row = pd.DataFrame([{
            "town": town,
            "flat_type": flat_type,
            "floor_area_sqm": floor_area_sqm,
            "flat_model": flat_model,
            "transaction_year": today.year,
            "transaction_month": today.month,
            "remaining_lease_years": remaining_lease_years,
            "flat_age": flat_age,
            "storey_mid": storey_mid,
        }])

        try:
            prediction = model.predict(input_row)[0]
        except Exception as e:  # noqa: BLE001
            st.error(f"Something went wrong generating the estimate: {e}")
        else:
            st.markdown(
                f"""
                <div class="hv-result">
                    <div class="hv-caption">Estimated resale price</div>
                    <div class="hv-price">S$ {prediction:,.0f}</div>
                    <div class="hv-caption">Remaining lease: {remaining_lease_years:.0f} years &nbsp;|&nbsp;
                    Flat age: {flat_age} years</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(
                "This is a statistical estimate from historical resale transactions "
                "(data.gov.sg, 2017–2025), not a valuation guarantee."
            )

st.divider()
st.caption(
    "HomeValue.sg — built for the CAI2C08 Machine Learning for Developers project. "
    "Model: tuned Random Forest Regressor (scikit-learn)."
)
