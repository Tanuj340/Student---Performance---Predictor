import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Page configuration
st.set_page_config(page_title="Student Performance Predictor", layout="centered")

st.title("📊 Student Performance Predictor")
st.write("Predict a student's final grade using **Linear Regression**")

# Load dataset
@st.cache_data
def load_data():
    data = pd.read_csv("student-mat.csv", sep=";")
    return data

data = load_data()

# Show dataset
if st.checkbox("Show Dataset"):
    st.dataframe(data.head(10))

# Feature selection
features = ["G1", "G2", "studytime", "failures", "absences"]
X = data[features]
y = data["G3"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Model accuracy
y_pred = model.predict(X_test)
accuracy = r2_score(y_test, y_pred)

st.subheader("📈 Model Performance")
st.write(f"**R² Score:** {accuracy:.2f}")

# User input section
st.subheader("🎯 Predict Final Grade")

G1 = st.slider("First Period Grade (G1)", 0, 20, 10)
G2 = st.slider("Second Period Grade (G2)", 0, 20, 10)
studytime = st.slider("Study Time (1 = low, 4 = high)", 1, 4, 2)
failures = st.slider("Past Class Failures", 0, 4, 0)
absences = st.slider("Number of Absences", 0, 50, 5)

input_data = np.array([[G1, G2, studytime, failures, absences]])

if st.button("Predict Final Grade"):
    prediction = model.predict(input_data)
    prediction = np.clip(prediction, 0, 20)
    st.success(f"🎓 Predicted Final Grade (G3): **{prediction[0]:.2f}**")

# Footer
st.markdown("---")
st.caption("Linear Regression | Machine Learning Project")
