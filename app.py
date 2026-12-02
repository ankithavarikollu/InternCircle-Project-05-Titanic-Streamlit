
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

FEATURES = ["Pclass", "Sex", "Age", "Fare"]

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model.joblib"
    return joblib.load(model_path)

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢"
)

st.title("Titanic Passenger Survival Prediction")

st.write(
    "Enter passenger details to estimate the probability "
    "of survival using a Machine Learning model trained "
    "on Titanic passenger data."
)

pclass = st.selectbox("Ticket class", [1, 2, 3])

sex = st.radio(
    "Gender",
    ["female", "male"],
    horizontal=True
)

age = st.slider("Age", 1, 80, 30)

fare = st.slider(
    "Fare paid",
    0.0,
    500.0,
    30.0,
    step=1.0
)

if st.button("Predict"):
    try:
        model = load_model()

        sex_value = 1 if sex == "female" else 0

        row = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        probability = model.predict_proba(row)[0][1]
        prediction = model.predict(row)[0]

        st.metric(
            "Estimated chance of survival",
            f"{probability:.1%}"
        )

        if prediction == 1:
            st.success("The model predicts: Survived")
        else:
            st.info("The model predicts: Did not survive")

    except FileNotFoundError:
        st.error(
            "model.joblib is missing. Place it beside app.py."
        )

    except Exception as error:
        st.error(f"Prediction could not be completed: {error}")

st.caption(
    "Educational example based on historical Titanic data. "
    "Predictions are estimates, not advice."
)
