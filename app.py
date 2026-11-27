
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Smart Healthcare",
    page_icon="❤️",
    layout="wide"
)

# -----------------------------
# Project paths
# -----------------------------
BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "models" / "heart_disease_model.pkl"
REPORTS_DIR = BASE_DIR / "reports"

# -----------------------------
# Load model
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# -----------------------------
# Sidebar navigation
# -----------------------------
st.sidebar.title("❤️ Smart Healthcare")
st.sidebar.caption("Heart Disease Prediction")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Dataset & EDA",
        "Model Performance",
        "Make Prediction"
    ]
)

st.sidebar.divider()
st.sidebar.info(
    "Educational Data Science Project\n\n"
    "Not intended for medical diagnosis."
)

# -----------------------------
# Home page
# -----------------------------
if page == "Home":

    st.title("Smart Healthcare & Disease Prediction")

    st.write(
        "A machine-learning project that explores "
        "heart disease data and demonstrates "
        "classification using Python."
    )

    st.warning(
        "This application is for educational purposes only. "
        "It is not a medical device and cannot diagnose "
        "or rule out heart disease."
    )

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Records", "303")
    col2.metric("Input Features", "13")
    col3.metric("Best Test Accuracy", "88.5%")

    st.markdown("### Technologies Used")

    st.write(
        "Python • Pandas • NumPy • Scikit-learn • "
        "Matplotlib • Seaborn • Streamlit"
    )

    st.markdown("### Project Workflow")

    st.write(
        "Data Collection → Data Cleaning → EDA → "
        "Model Training → Model Evaluation → Prediction"
    )

# -----------------------------
# Dataset and EDA page
# -----------------------------
elif page == "Dataset & EDA":

    st.title("Dataset & Exploratory Data Analysis")

    st.write(
        "Explore the visualizations created during "
        "the project's exploratory data analysis."
    )

    charts = [
        (
            "Heart Disease Distribution",
            "heart_disease_distribution.png"
        ),
        (
            "Age Distribution",
            "age_distribution.png"
        ),
        (
            "Maximum Heart Rate by Disease Class",
            "heart_rate_by_disease.png"
        )
    ]

    for title, filename in charts:

        image_path = REPORTS_DIR / filename

        st.subheader(title)

        if image_path.exists():
            st.image(str(image_path), use_container_width=True)
        else:
            st.warning(f"Chart not found: {filename}")

# -----------------------------
# Model performance page
# -----------------------------
elif page == "Model Performance":

    st.title("Model Performance")

    csv_path = REPORTS_DIR / "model_comparison.csv"
    chart_path = REPORTS_DIR / "model_accuracy_comparison.png"

    if csv_path.exists():

        results = pd.read_csv(csv_path)

        st.subheader("Model Comparison")

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("Model comparison CSV was not found.")

    if chart_path.exists():

        st.subheader("Accuracy Comparison")

        st.image(
            str(chart_path),
            use_container_width=True
        )

    st.info(
        "The reported accuracy comes from one test split. "
        "It does not guarantee performance on new patients."
    )

# -----------------------------
# Prediction page
# -----------------------------
elif page == "Make Prediction":

    st.title("Heart Disease Prediction")

    st.warning(
        "Educational demonstration only. "
        "This model cannot provide a medical diagnosis."
    )

    st.write("Enter the sample feature values below.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=55
            )

            sex = st.selectbox(
                "Sex",
                [0, 1],
                format_func=lambda x:
                "Female (0)" if x == 0 else "Male (1)"
            )

            cp = st.selectbox(
                "Chest Pain Type",
                [1, 2, 3, 4]
            )

            trestbps = st.number_input(
                "Resting Blood Pressure",
                min_value=50,
                max_value=250,
                value=130
            )

            chol = st.number_input(
                "Serum Cholesterol",
                min_value=50,
                max_value=700,
                value=250
            )

            fbs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl",
                [0, 1]
            )

            restecg = st.selectbox(
                "Resting ECG",
                [0, 1, 2]
            )

        with col2:

            thalach = st.number_input(
                "Maximum Heart Rate",
                min_value=50,
                max_value=250,
                value=150
            )

            exang = st.selectbox(
                "Exercise-Induced Angina",
                [0, 1]
            )

            oldpeak = st.number_input(
                "Oldpeak",
                min_value=0.0,
                max_value=10.0,
                value=1.0,
                step=0.1
            )

            slope = st.selectbox(
                "Slope",
                [1, 2, 3]
            )

            ca = st.selectbox(
                "Number of Major Vessels",
                [0, 1, 2, 3]
            )

            thal = st.selectbox(
                "Thalassemia",
                [3, 6, 7]
            )

        submitted = st.form_submit_button(
            "Predict",
            use_container_width=True
        )

    if submitted:

        patient = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }])

        prediction = model.predict(patient)[0]

        st.subheader("Prediction Result")

        if prediction == 1:

            st.error(
                "The model classified this input "
                "as heart-disease-positive."
            )

        else:

            st.success(
                "The model classified this input "
                "as heart-disease-negative."
            )

        st.caption(
            "This is a machine-learning classification, "
            "not a clinical diagnosis or a reliable "
            "assessment of an individual's medical risk."
        )

# -----------------------------
# Footer
# -----------------------------
st.divider()

st.caption(
    "Smart Healthcare & Disease Prediction | "
    "TY B.Sc. Data Science Portfolio Project"
)
