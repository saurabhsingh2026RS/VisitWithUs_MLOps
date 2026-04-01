import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Wellness Package Predictor", layout="centered")

st.title("🏨 Visit with Us: Wellness Package Predictor")
st.write("Enter customer details below to predict whether they will purchase the Wellness Tourism Package.")

@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="saurabhsingh2026RS/tourism-package-predictor",
        filename="best_model.joblib"
    )
    columns_path = hf_hub_download(
        repo_id="saurabhsingh2026RS/tourism-package-predictor",
        filename="model_columns.joblib"
    )
    model = joblib.load(model_path)
    columns = joblib.load(columns_path)
    return model, columns

model, model_columns = load_model()

st.subheader("Customer Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=100000, value=23000)
    city_tier = st.selectbox("City Tier", [1, 2, 3])
    occupation = st.selectbox("Occupation", ["Salaried", "Free Lancer", "Small Business", "Large Business"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    passport = st.selectbox("Has Passport?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    own_car = st.selectbox("Owns Car?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

with col2:
    type_of_contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
    duration_of_pitch = st.number_input("Duration of Pitch (mins)", min_value=1, max_value=60, value=15)
    number_of_followups = st.number_input("Number of Follow-ups", min_value=0, max_value=10, value=3)
    pitch_satisfaction = st.slider("Pitch Satisfaction Score", 1, 5, 3)
    product_pitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    number_of_trips = st.number_input("Number of Trips/Year", min_value=0, max_value=20, value=3)
    number_visiting = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=2)
    children_visiting = st.number_input("Children Visiting (under 5)", min_value=0, max_value=5, value=0)
    preferred_star = st.selectbox("Preferred Property Star", [1, 2, 3, 4, 5])

if st.button("Predict", type="primary"):
    input_data = pd.DataFrame([{
        'Age': age,
        'MonthlyIncome': monthly_income,
        'CityTier': city_tier,
        'Occupation': occupation,
        'Gender': gender,
        'MaritalStatus': marital_status,
        'Designation': designation,
        'Passport': passport,
        'OwnCar': own_car,
        'TypeofContact': type_of_contact,
        'DurationOfPitch': duration_of_pitch,
        'NumberOfFollowups': number_of_followups,
        'PitchSatisfactionScore': pitch_satisfaction,
        'ProductPitched': product_pitched,
        'NumberOfTrips': number_of_trips,
        'NumberOfPersonVisiting': number_visiting,
        'NumberOfChildrenVisiting': children_visiting,
        'PreferredPropertyStar': preferred_star
    }])

    input_encoded = pd.get_dummies(input_data)
    input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)

    prediction = model.predict(input_encoded)[0]
    probability = model.predict_proba(input_encoded)[0][1]

    st.divider()
    if prediction == 1:
        st.success(f"✅ Likely to Purchase — Probability: {probability:.1%}")
        st.write("**Recommendation:** This customer is a strong lead. Prioritise follow-up and offer a personalised package.")
    else:
        st.warning(f"❌ Unlikely to Purchase — Probability: {probability:.1%}")
        st.write("**Recommendation:** This customer may need more nurturing. Consider a softer follow-up approach.")
