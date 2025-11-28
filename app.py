import numpy as np
import streamlit as st
import joblib

# 1. Load the saved model
@st.cache_resource
def load_model():
    model = joblib.load("house_price_model.pkl")
    return model

model = load_model()

st.title("🏡 California House Price Prediction")
st.write("Enter the house details below to predict the price (in hundreds of thousands of dollars).")

st.sidebar.header("Input Features")

# 2. Get user input for each feature
# Feature order: ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude']

med_inc = st.sidebar.slider("Median Income in Block (MedInc)", 0.5, 15.0, 3.8, 0.1)
house_age = st.sidebar.slider("House Age (years)", 1, 52, 30, 1)
ave_rooms = st.sidebar.slider("Average Rooms per House (AveRooms)", 1.0, 15.0, 6.0, 0.1)
ave_bedrms = st.sidebar.slider("Average Bedrooms per House (AveBedrms)", 0.5, 5.0, 1.0, 0.1)
population = st.sidebar.slider("Population in Block (Population)", 100, 5000, 1000, 50)
ave_occup = st.sidebar.slider("Average Occupants per House (AveOccup)", 1.0, 10.0, 3.0, 0.1)
latitude = st.sidebar.slider("Latitude", 32.0, 42.0, 37.0, 0.1)
longitude = st.sidebar.slider("Longitude", -125.0, -114.0, -120.0, 0.1)

# 3. Make prediction when user clicks button
if st.button("Predict House Price"):
    # Create input array in the correct order
    input_features = np.array([[med_inc, house_age, ave_rooms, ave_bedrms,
                                population, ave_occup, latitude, longitude]])

    prediction = model.predict(input_features)[0]  # scalar value

    st.subheader("Prediction Result")
    st.write(f"🏠 **Predicted House Price:** `{prediction:.3f}` (hundreds of thousands of dollars)")
    st.write(f"💰 Approx: **${prediction * 100000:,.0f}**")
else:
    st.info("Set the values in the sidebar and click **Predict House Price**.")
