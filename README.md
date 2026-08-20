# Predictive Maintenance Machine Learning System

An end-to-end machine learning system for predicting industrial machine failures from operational sensor data.

The project demonstrates the complete ML engineering workflow, including data preprocessing, feature engineering, model training, model comparison, model serialization, REST API inference, an interactive web application, automated testing, containerization configuration, and continuous integration.

## Project Overview

Unexpected machine failures can cause production downtime, maintenance costs, and operational disruption.

This project uses machine learning to estimate machine failure risk using operating conditions such as:

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine type

The system compares multiple classification algorithms and automatically saves the model with the best F1 score.

## Dataset

The project uses the **AI4I 2020 Predictive Maintenance Dataset**.

The target variable is:

`Machine failure`

where:

- `0` = Normal operation
- `1` = Machine failure

Identifier columns and individual failure-mode indicators are excluded from training to avoid target leakage.

## Machine Learning Pipeline

```text
AI4I Dataset
      |
      v
Data Cleaning
      |
      v
Feature Selection
      |
      v
Train/Test Split
      |
      v
Numerical Scaling + Categorical Encoding
      |
      v
Model Training
      |
      +-----------------------+
      |                       |
      v                       v
Logistic Regression     Random Forest
      |                       |
      +-----------+-----------+
                  |
                  v
               XGBoost
                  |
                  v
          Model Evaluation
                  |
                  v
       Best Model Selection
                  |
                  v
         Model Serialization
                  |
          +-------+-------+
          |               |
          v               v
      FastAPI         Streamlit
      REST API        Dashboard
```

## Models

Three supervised machine learning algorithms are evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost

The best-performing model is selected using the F1 score.

## Model Performance

The selected model was **XGBoost**.

| Metric | Score |
|---|---:|
| Accuracy | 98.65% |
| Precision | 88.68% |
| Recall | 69.12% |
| F1 Score | 77.69% |

Because machine failures are relatively uncommon in the dataset, F1, precision, and recall are considered alongside accuracy.

## Technology Stack

**Machine Learning**
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost

**Deployment**
- FastAPI
- Uvicorn
- Streamlit
- Joblib

**Engineering**
- Pytest
- GitHub Actions
- Docker configuration
- Git/GitHub

## Project Structure

```text
predictive-maintenance-ml/
|
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|
|-- api/
|   `-- main.py
|
|-- data/
|   `-- ai4i2020.csv
|
|-- models/
|   `-- best_model.pkl
|
|-- src/
|   `-- train.py
|
|-- tests/
|   `-- test_api.py
|
|-- app.py
|-- Dockerfile
|-- .dockerignore
|-- .gitignore
|-- requirements.txt
`-- README.md
```

## Running the Project

### 1. Create a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the models

```bash
python src/train.py
```

The best model is automatically saved to:

```text
models/best_model.pkl
```

### 4. Run the FastAPI service

```bash
uvicorn api.main:app --reload
```

Open the interactive API documentation at:

```text
http://127.0.0.1:8000/docs
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

The dashboard allows users to enter machine operating conditions and receive a machine-failure prediction and probability.

## REST API

### Health Check

```text
GET /health
```

### Machine Failure Prediction

```text
POST /predict
```

Example request:

```json
{
  "machine_type": "M",
  "air_temperature": 300.0,
  "process_temperature": 310.0,
  "rotational_speed": 1500,
  "torque": 40.0,
  "tool_wear": 100
}
```

Example response:

```json
{
  "prediction": 0,
  "machine_status": "Normal",
  "failure_probability": 0.0008
}
```

## Automated Testing

The project contains automated API tests for:

- API availability
- Health endpoint
- ML prediction endpoint

Run:

```bash
python -m pytest tests/ -v
```

Current test suite:

```text
3 passed
```

## Continuous Integration

GitHub Actions is configured to automatically:

1. Set up Python
2. Install project dependencies
3. Execute the automated test suite

The workflow runs on pushes and pull requests to the `main` branch.

## Docker

A Dockerfile is included to support containerized deployment of the FastAPI service.

Example:

```bash
docker build -t predictive-maintenance-ml .
docker run -p 8000:8000 predictive-maintenance-ml
```

> Note: The Docker configuration is included in the project but was not locally validated during development.

## Key Engineering Features

- End-to-end ML training pipeline
- Automated preprocessing
- Categorical encoding and numerical scaling
- Multiple model comparison
- F1-based model selection
- Model serialization
- REST API inference
- Interactive Streamlit interface
- Automated API testing
- GitHub Actions continuous integration
- Docker deployment configuration

## Author

**Ganesh Paladugula**

AI / Machine Learning / Robotics

GitHub: [ganesh4564](https://github.com/ganesh4564)