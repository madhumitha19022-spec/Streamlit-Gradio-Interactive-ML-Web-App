"""Interactive ML web app (Streamlit): Titanic survival + California house price."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import train_model as tm

st.set_page_config(page_title="ML Prediction App", page_icon="🤖", layout="wide")
BASE = Path(__file__).parent
MODELS = BASE / "models"


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    """Load saved joblib models; retrain automatically if a file is missing or incompatible."""
    try:
        models = {
            "titanic": joblib.load(MODELS / "titanic_tree.joblib"),
            "linear": joblib.load(MODELS / "housing_linear.joblib"),
            "tree": joblib.load(MODELS / "housing_tree.joblib"),
        }
        meta = json.loads((MODELS / "metadata.json").read_text())
    except Exception:
        MODELS.mkdir(exist_ok=True)
        titanic, t_meta = tm.train_titanic()
        housing, h_meta = tm.train_housing()
        models = {"titanic": titanic, **housing}
        meta = {"titanic": t_meta, "housing": h_meta}
    return models, meta


models, meta = load_models()

st.title("🤖 Machine Learning Prediction App")
st.caption("Two scikit-learn models trained in my earlier projects, now interactive. "
           "Change the inputs and the prediction updates instantly.")

tab_titanic, tab_house = st.tabs(["🚢 Titanic survival", "🏠 California house price"])

# ---------------------------------------------------------------- Titanic
with tab_titanic:
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Passenger details")
        sex = st.radio("Sex", ["female", "male"], horizontal=True)
        pclass = st.selectbox("Ticket class", [1, 2, 3], index=2,
                              format_func=lambda c: {1: "1st (upper)", 2: "2nd (middle)", 3: "3rd (lower)"}[c])
        age = st.slider("Age (years)", 0, 80, 30)
        sibsp = st.slider("Siblings / spouses aboard", 0, 8, 0)
        parch = st.slider("Parents / children aboard", 0, 6, 0)
        fare = st.slider("Ticket fare (pounds)", 0.0, 520.0, 14.0, step=1.0)
        embarked = st.selectbox("Port of boarding", ["S", "C", "Q"],
                                format_func=lambda p: {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}[p])

    row = pd.DataFrame([{"pclass": pclass, "sex": sex, "age": age, "sibsp": sibsp,
                         "parch": parch, "fare": fare, "embarked": embarked}])
    prob = float(models["titanic"].predict_proba(row[tm.TITANIC_FEATURES])[0, 1])

    with right:
        st.subheader("Prediction")
        st.metric("Chance of survival", f"{prob:.0%}")
        st.progress(prob)
        if prob >= 0.5:
            st.success("The model predicts this passenger **would survive**.")
        else:
            st.error("The model predicts this passenger **would not survive**.")
        st.caption(f"Decision Tree classifier, test accuracy {meta['titanic']['test_accuracy']:.1%} "
                   f"on {meta['titanic']['test_rows']} unseen passengers (baseline: 61.5%). "
                   "The percentage is the share of similar training passengers who survived, "
                   "so treat it as a rough guide, not a certain outcome.")

# ---------------------------------------------------------------- Housing
with tab_house:
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("District details")
        model_key = st.radio("Model", ["linear", "tree"], horizontal=True,
                             format_func=lambda k: {"linear": "Linear Regression", "tree": "Decision Tree"}[k])
        income = st.slider("Median income (tens of thousands of USD)", 0.5, 15.0, 3.5, step=0.1)
        age_h = st.slider("Median house age (years)", 1, 52, 29)
        rooms = st.slider("Total rooms in district", 2, 12000, 2127)
        bedrooms = st.slider("Total bedrooms in district", 1, 2500, 435)
        population = st.slider("Population", 3, 8000, 1166)
        households = st.slider("Households", 1, 2500, 409)
        c1, c2 = st.columns(2)
        lat = c1.slider("Latitude", 32.5, 42.0, 34.3, step=0.01)
        lon = c2.slider("Longitude", -124.4, -114.3, -118.5, step=0.01)
        ocean = st.selectbox("Distance to ocean", ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"])

    house = pd.DataFrame([{"longitude": lon, "latitude": lat, "housing_median_age": age_h,
                           "total_rooms": rooms, "total_bedrooms": bedrooms, "population": population,
                           "households": households, "median_income": income, "ocean_proximity": ocean}])
    price = float(models[model_key].predict(house[tm.HOUSING_FEATURES])[0])
    rmse = meta["housing"][model_key]["rmse"]
    r2 = meta["housing"][model_key]["r2"]

    with right:
        st.subheader("Prediction")
        st.metric("Predicted median house value", f"${price:,.0f}")
        low, high = max(price - rmse, 0), price + rmse
        st.write(f"Typical error range: **${low:,.0f} to ${high:,.0f}** "
                 f"(± one RMSE of ${rmse:,.0f})")
        if bedrooms > rooms:
            st.warning("Bedrooms are higher than total rooms, which is unrealistic. Check these inputs.")
        if price <= 0:
            st.warning("The linear model can extrapolate to unrealistic values for unusual inputs. "
                       "Try the Decision Tree or move the sliders closer to typical values.")
        st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=5)
        st.caption(f"Test R² = {r2:.2f}. Prices in the training data are capped at $500,001, and each row "
                   "is a whole district (1990 census), not a single house.")

st.divider()
st.caption("Built with Streamlit and scikit-learn. Models saved with joblib. Source: see README.")
