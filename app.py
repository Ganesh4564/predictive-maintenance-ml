import streamlit as st
import pandas as pd
import joblib

# ---------------------------------------------------
# Page configuration
# ---------------------------------------------------
st.set_page_config(
    page_title="Predictive Maintenance ML",
    page_icon="⚙️",
    layout="centered"
)

# ---------------------------------------------------
# Load trained model
# ---------------------------------------------------
model = joblib.load("models/best_model.pkl")

# ---------------------------------------------------
# Title
# ---------------------------------------------------
st.title("⚙️ Predictive Maintenance ML System")

st.write(
    """
    This application predicts whether an industrial machine
    is at risk of failure using an XGBoost machine learning model.
    """
)

st.divider()

# ---------------------------------------------------
# User inputs
# ---------------------------------------------------
st.subheader("Machine Sensor Inputs")

machine_type = st.selectbox(
    "Machine Type",
    ["L", "M", "H"]
)

air_temperature = st.number_input(
    "Air Temperature [K]",
    min_value=280.0,
    max_value=330.0,
    value=300.0
)

process_temperature = st.number_input(
    "Process Temperature [K]",
    min_value=280.0,
    max_value=350.0,
    value=310.0
)

rotational_speed = st.number_input(
    "Rotational Speed [rpm]",
    min_value=500,
    max_value=3000,
    value=1500
)

torque = st.number_input(
    "Torque [Nm]",
    min_value=0.0,
    max_value=100.0,
    value=40.0
)

tool_wear = st.number_input(
    "Tool Wear [min]",
    min_value=0,
    max_value=300,
    value=100
)

# ---------------------------------------------------
# Prediction
# ---------------------------------------------------
if st.button("Predict Machine Status"):

    input_data = pd.DataFrame(
        [{
            "Type": machine_type,
            "Air temperature [K]": air_temperature,
            "Process temperature [K]": process_temperature,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear
        }]
    )

    prediction = int(
        model.predict(input_data)[0]
    )

    probability = float(
        model.predict_proba(input_data)[0][1]
    )

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Machine Failure Risk Detected")
    else:
        st.success("✅ Machine Operating Normally")

    st.metric(
        "Failure Probability",
        f"{probability * 100:.2f}%"
    )

    st.write("### Input Summary")
    st.dataframe(
        input_data,
        use_container_width=True
    )

# ---------------------------------------------------
# Footer
# ---------------------------------------------------
st.divider()

st.caption(
    "Model: XGBoost | Pipeline: Scikit-learn | Interface: Streamlit"
)