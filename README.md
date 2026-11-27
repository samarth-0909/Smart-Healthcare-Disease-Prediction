# Smart Healthcare & Disease Prediction

A machine-learning project that uses the Cleveland Heart Disease dataset to explore health-related data and demonstrate binary classification with Python and Streamlit.

> **Disclaimer:** This project is for educational purposes only. It is not a medical device, does not provide a diagnosis, and must not be used to make healthcare decisions.

## Project Overview

This project demonstrates an end-to-end Data Science workflow:

- Data loading and preprocessing
- Handling missing values
- Exploratory Data Analysis (EDA)
- Training and comparing machine-learning models
- Evaluating classification performance
- Making predictions using a saved model
- Building an interactive Streamlit dashboard

## Dashboard Features

- Home page with project overview
- Dataset and EDA visualizations
- Model performance comparison
- Interactive prediction page

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Joblib

## Dataset

The project uses the Cleveland Heart Disease dataset, containing 303 records and 13 input features.

The original target contains multiple classes. For this project, it was converted into a binary target:

- `0` — Original target indicates no heart disease
- `1` — Original target indicates heart disease

Missing values in the `ca` and `thal` columns were handled during preprocessing.

Dataset source: [UCI Machine Learning Repository — Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)

## Machine Learning Models

The following models were trained and compared:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest

The models were evaluated using a stratified train-test split and classification metrics such as accuracy, precision, recall, and F1-score.

### Model Results

| Model | Test Accuracy |
|---|---:|
| Logistic Regression | 86.9% |
| KNN | 88.5% |
| Random Forest | 88.5% |

KNN and Random Forest achieved the same test accuracy in this experiment. These results are based on one train-test split and do not establish clinical performance or guarantee predictions on new data.

## Project Structure

```text
Smart-Healthcare-Disease-Prediction/
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
├── data/
├── src/
│   ├── load_data.py
│   ├── preprocess.py
│   ├── eda.py
│   ├── train_model.py
│   ├── model_comparison.py
│   └── predict.py
├── models/
│   └── heart_disease_model.pkl
└── reports/
    ├── age_distribution.png
    ├── heart_disease_distribution.png
    ├── heart_rate_by_disease.png
    ├── model_accuracy_comparison.png
    └── model_comparison.csv
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Smart-Healthcare-Disease-Prediction
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 5. Run the Streamlit application

```powershell
python -m streamlit run app.py
```

The application will open in your browser.

## Learning Outcomes

Through this project, I practiced:

- Data cleaning and preprocessing
- Exploratory data analysis
- Classification algorithms
- Model evaluation and comparison
- Saving and loading trained models
- Building an interactive application with Streamlit
- Organizing a Data Science project for GitHub

## Author

Third-Year B.Sc. Data Science Student

This project is part of my Data Science portfolio.
