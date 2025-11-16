# California Housing Price Prediction App

**Task:** Streamlit App Integration  
**Summary:** This project integrates a trained K-Nearest Neighbors (KNN) machine learning model into a Streamlit web application. Users can input California housing features and get predicted median house prices interactively.

---

## Features

- Input sidebar for housing features:
  - Median Income
  - House Age
  - Average Rooms
  - Average Bedrooms
  - Population
  - Average Occupancy
  - Latitude
  - Longitude
- Predict median house value using a trained KNN model.
- Show model details and hyperparameters.
- Visualizations:
  - Feature distribution plots for each input feature.

---

## How to Run

1. Clone the repository or download the files.
2. Make sure Python 3.9+ is installed.
3. (Optional) Create a virtual environment:

```
python -m venv venv
Activate the virtual environment:
```

Windows:
```
venv\Scripts\activate
```

Mac/Linux:
```
source venv/bin/activate
```

Install dependencies:
```
pip install -r requirements.txt
```

Run the Streamlit app:
```
streamlit run app.py
```
Open the URL displayed in the terminal (usually http://localhost:8501).

## Notes
- California housing labels are scaled in $100,000 units. Predictions are multiplied by 100,000 for USD display.
- Feature distributions are visualized based on user input.

## Files
- app.py – Streamlit application code
- california_knn_pipeline.pkl – Saved trained KNN pipeline
- requirements.txt – Python dependencies
