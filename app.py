import streamlit as st
import pandas as pd
import pickle

with open('titanic_model_and_preprocessors.pkl', 'rb') as file:
    model_components = pickle.load(file)

model = model_components["model"]
age_scaler = model_components["age_scaler"]
fare_scaler = model_components["fare_scaler"]
sex_encoder = model_components["sex_encoder"]
embarked_encoder = model_components["embarked_encoder"]
adult_male_encoder = model_components["adult_male_encoder"]

EMBARKED_LABEL_TO_CODE = {
    "Southampton (S)": "S",
    "Cherbourg (C)": "C",
    "Queenstown (Q)": "Q",
}

# Page configuration

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)

st.title("Titanic Survival Prediction")
st.markdown("Predict whether the passenger would survive the Titanic Disaster.")

st.divider()

st.sidebar.header("Passenger Details")

# Input fields for passenger details
pclass = st.sidebar.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex_label = st.sidebar.selectbox(
    "Sex",
    ["male", "female"]
)

age = st.sidebar.slider(
    "Age",
    min_value=0,
    max_value=80,
    value=25
)

sibsp = st.sidebar.number_input(
    "Number of Siblings/Spouses Aboard",
    min_value=0,
    max_value=8,
    value=0
)

parch = st.sidebar.number_input(
    "Number of Parents/Children Aboard",
    min_value=0,
    max_value=6,
    value=0
)

fare = st.sidebar.number_input(
    "Fare",
    min_value=0.0,
    value=500.0,
    step=10.0
)

embarked_label = st.sidebar.selectbox(
    "Port of Embarkation",
    ["Southampton (S)", "Cherbourg (C)", "Queenstown (Q)"]
)

# Feature Engineering
# (adult_male / family_size computed from the raw, human-readable inputs
# before any encoding, matching how the original dataset defines them)

family_size = sibsp + parch + 1
is_adult_male = age >= 18 and sex_label == "male"

sex = sex_encoder.transform([sex_label])[0]
adult_male = adult_male_encoder.transform([is_adult_male])[0]

# Human-readable summary, shown to the user as entered
display_df = pd.DataFrame({
    "Passenger Class": [pclass],
    "Sex": [sex_label],
    "Age": [age],
    "Fare": [fare],
    "Port of Embarkation": [embarked_label],
    "Adult Male": [is_adult_male],
    "Family Members Aboard": [family_size]
})

st.subheader("Passenger Information")

st.dataframe(display_df, use_container_width=True)

# Prediction

if st.button("Predict Survival", use_container_width=True):
    embarked_code = EMBARKED_LABEL_TO_CODE[embarked_label]
    embarked = embarked_encoder.transform([embarked_code])[0]

    # Model expects columns in this exact order (matches model.feature_names_in_)
    input_df = pd.DataFrame({
        "pclass": [pclass],
        "sex": [sex],
        "age": [age],
        "fare": [fare],
        "embarked": [embarked],
        "adult_male": [adult_male],
        "family_mem": [family_size]
    })

    input_df["age"] = age_scaler.transform(input_df[["age"]])
    input_df["fare"] = fare_scaler.transform(input_df[["fare"]])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    survive_prob = probability[1] * 100
    die_prob = probability[0] * 100

    st.divider()

    if prediction == 1:
        st.success("The passenger is predicted to **survive** the Titanic disaster.")
    else:
        st.error("The passenger is predicted to **not survive** the Titanic disaster.")
        st.balloons()

    st.subheader("Prediction Probabilities")
    st.write(f"Probability of Surviving: {survive_prob:.2f}%")
    st.write(f"Probability of Not Surviving: {die_prob:.2f}%")

    st.progress(int(survive_prob))
