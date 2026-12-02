# Loan Approval Prediction System

An end-to-end Machine Learning project that predicts loan approval using Logistic Regression and Random Forest, with a FastAPI backend and Streamlit frontend.

## Features

- Loan approval prediction
- Logistic Regression and Random Forest models
- Feature engineering (`Total_Income`)
- Categorical and target encoding
- REST API using FastAPI
- Interactive interface using Streamlit
- Reusable preprocessing pipeline

## Machine Learning Pipeline

1. Data cleaning and missing-value handling
2. Feature engineering
3. Data encoding and preprocessing
4. Model training
5. Model evaluation
6. Model integration with FastAPI
7. Streamlit frontend integration

## Tech Stack

- Python
- Scikit-learn
- FastAPI
- Streamlit
- Pandas
- NumPy

## Project Structure

- `api/` – FastAPI application and prediction logic
- `ml/data/` – Training and testing datasets
- `ml/model/` – Saved machine learning models and preprocessing objects
- `ml/train/` – Model training notebook
- `streamlit_app/` – Streamlit user interface

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Start the API

```bash
uvicorn api.main:app --reload
```

### 3. Start Streamlit

```bash
streamlit run streamlit_app/app.py
```

### 4. Explore model training

Open `ml/train/ML.ipynb` in Jupyter Notebook.

## Note

The API and Streamlit application use the saved model files in `ml/model/`.
