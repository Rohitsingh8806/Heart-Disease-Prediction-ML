import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import joblib

# Load dataset
df = pd.read_csv("heart.csv")

# Features and target
X = df.drop("target", axis=1)
y = df["target"]

# Train-test split & scale
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train KNN model
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train_scaled, y_train)

# -----------------------------
# CATEGORY LABEL MAPPINGS
# -----------------------------
sex_map = {"Female": 0, "Male": 1}

cp_map = {
    "Typical Angina": 0,
    "Atypical Angina": 1,
    "Non-Anginal Pain": 2,
    "Asymptomatic": 3
}

fbs_map = {"False": 0, "True": 1}

restecg_map = {
    "Normal": 0,
    "ST-T Wave Abnormality": 1,
    "Left Ventricular Hypertrophy": 2
}

exang_map = {"No": 0, "Yes": 1}

slope_map = {
    "Upsloping": 0,
    "Flat": 1,
    "Downsloping": 2
}

thal_map = {
    "Normal": 0,
    "Fixed Defect": 1,
    "Reversible Defect": 2,
    "Missing": 3
}

# UI Design
st.title("💓 Heart Disease Prediction App")
st.write("Enter patient details below to predict the risk of heart disease.")

# Sidebar inputs
def user_input_features():
    age = st.slider("Age", 20, 90, 45)

    sex = st.selectbox("Sex", list(sex_map.keys()))

    cp = st.selectbox("Chest Pain Type (cp)", list(cp_map.keys()))

    trestbps = st.slider("Resting Blood Pressure (trestbps)", 90, 200, 120)
    chol = st.slider("Serum Cholestoral (chol)", 100, 600, 200)

    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", list(fbs_map.keys()))

    restecg = st.selectbox("Resting ECG Results", list(restecg_map.keys()))

    thalach = st.slider("Max Heart Rate Achieved (thalach)", 70, 210, 150)

    exang = st.selectbox("Exercise Induced Angina (exang)", list(exang_map.keys()))

    oldpeak = st.slider("ST depression induced (oldpeak)", 0.0, 6.0, 1.0)

    slope = st.selectbox("Slope of the peak exercise ST segment", list(slope_map.keys()))

    ca = st.selectbox("Number of major vessels (ca)", [0, 1, 2, 3])

    thal = st.selectbox("Thal", list(thal_map.keys()))

    # Convert labels → numeric
    data = {
        "age": age,
        "sex": sex_map[sex],
        "cp": cp_map[cp],
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs_map[fbs],
        "restecg": restecg_map[restecg],
        "thalach": thalach,
        "exang": exang_map[exang],
        "oldpeak": oldpeak,
        "slope": slope_map[slope],
        "ca": ca,
        "thal": thal_map[thal],
    }

    return pd.DataFrame([data])

input_df = user_input_features()

# Predict
scaled_input = scaler.transform(input_df)
prediction = model.predict(scaled_input)

# Display result
st.subheader("🔍 Prediction Result")
if prediction[0] == 1:
    st.error("🔴 The model predicts that the patient **has heart disease**.")
else:
    st.success("🟢 The model predicts that the patient **does NOT have heart disease**.")
   