# Name: Naim Abdulhakim Salim
# ID: CS-DA02-25016
# Task: Streamlit app Integration
# Summary: Integrating the trained machine learning model into a Streamlit web application

# Step 1: Importing libraries
import streamlit as st
import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt

# Step 2: Loading the saved California Model
@st.cache_resource
def load_model():
    with open("california_knn_pipeline.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# Step 3: Listing the California Housing feature order
feature_names = [
    'MedInc',        # Median Income
    'HouseAge',      # House Age
    'AveRooms',      # Avg rooms per household
    'AveBedrms',     # Avg bedrooms per household
    'Population',    # Block population
    'AveOccup',      # Avg occupants per household
    'Latitude',      # Geo latitude
    'Longitude'      # Geo longitude
]

# Step 4: Generating the Streamlit UI
st.title("🏡 California Housing Price Prediction App")
st.write("Enter the housing features to get a predicted median house value.")
st.sidebar.header("Input Features")


# Step 5: Assigning the sidebar inputs — matching California dataset ranges
MedInc = st.sidebar.number_input("Median Income (10k USD)", 0.5, 15.0, 4.0)
HouseAge = st.sidebar.number_input("House Age (years)", 1.0, 60.0, 25.0)
AveRooms = st.sidebar.number_input("Average Rooms", 1.0, 15.0, 5.0)
AveBedrms = st.sidebar.number_input("Average Bedrooms", 0.5, 5.0, 1.0)
Population = st.sidebar.number_input("Population", 1.0, 5000.0, 800.0)
AveOccup = st.sidebar.number_input("Average Occupancy", 0.5, 10.0, 3.0)
Latitude = st.sidebar.number_input("Latitude", 32.0, 42.0, 34.0)
Longitude = st.sidebar.number_input("Longitude", -125.0, -113.0, -118.0)

# Step 6: Converting to model input format
input_data = pd.DataFrame([{
    'MedInc': MedInc,
    'HouseAge': HouseAge,
    'AveRooms': AveRooms,
    'AveBedrms': AveBedrms,
    'Population': Population,
    'AveOccup': AveOccup,
    'Latitude': Latitude,
    'Longitude': Longitude
}])
prediction = model.predict(input_data)

# Step 7: Predicting the house price
if st.button("Predict House Price"):
    prediction = model.predict(input_data)[0]

    st.subheader("🏠 Predicted Median House Value:")
    st.success(f"💵 **${prediction * 100000:,.2f}**")
    st.caption("*(California housing labels are scaled in $100,000 units)*")

# Step 8: Showing model info
if st.checkbox("Show model details"):
    st.write("### Best KNN Model Used in Grid Search")
    st.json(model.get_params())


# Step 9: Showing feature distribution visualization
if st.checkbox("Show Feature Distributions"):
    st.subheader("📊 Feature Distribution Plots")
    for feature in feature_names:
        fig, ax = plt.subplots()
        ax.hist(input_data[feature], bins=10, color='skyblue')
        ax.set_title(f"Distribution of {feature}")
        st.pyplot(fig)
