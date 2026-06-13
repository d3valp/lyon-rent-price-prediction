
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "rent_model.joblib"

st.title("Lyon Rent Price Predictor")
st.write("Estimate monthly rent using a model trained on a realistic synthetic Lyon rental dataset.")

arrondissement = st.selectbox("Area", ['Lyon 1','Lyon 2','Lyon 3','Lyon 4','Lyon 5','Lyon 6','Lyon 7','Lyon 8','Lyon 9','Villeurbanne'])
surface_m2 = st.slider("Surface area", 15, 110, 45)
rooms = st.slider("Rooms", 1, 5, 2)
furnished = st.checkbox("Furnished", value=True)
distance_to_metro_min = st.slider("Walking minutes to metro/tram", 1, 25, 8)
monthly_charges_eur = st.slider("Monthly charges", 20, 220, 80)
energy_rating = st.selectbox("Energy rating", ['A','B','C','D','E','F'])

if not MODEL_PATH.exists():
    st.warning("Train the model first with: python src/train_model.py")
else:
    model = joblib.load(MODEL_PATH)
    row = pd.DataFrame([{
        "arrondissement": arrondissement,
        "surface_m2": surface_m2,
        "rooms": rooms,
        "furnished": int(furnished),
        "distance_to_metro_min": distance_to_metro_min,
        "monthly_charges_eur": monthly_charges_eur,
        "energy_rating": energy_rating,
    }])
    pred = model.predict(row)[0]
    st.metric("Estimated rent", f"€{pred:,.0f} / month")
