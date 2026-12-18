# CivicResolve AI

A machine learning system that predicts municipal complaint resolution time and identifies potential delays using NYC 311 complaint data.

## Problem Statement

Municipal authorities receive thousands of complaints. CivicResolve AI helps estimate complaint resolution time and identify complaints that may take longer than seven days to close.

## Dataset

- Source: NYC 311 Service Requests
- Region: Manhattan, New York
- Complaint registration year: 2025
- Original records: 163,124
- Problem type: Regression and Binary Classification

## Project Workflow

1. Sprint 1: Data Understanding and Preprocessing
2. Sprint 2: Model Building and Evaluation
3. Sprint 3: Model Optimization
4. Sprint 4: Deployment and MLOps

## Final Models

- Regression: Random Forest Regressor
- Classification: Weighted SVM Classifier

## Model Performance

### Regression

| Metric | Score |
|---|---:|
| MAE | 356.44 hours |
| RMSE | 783.23 hours |
| R² Score | 0.1882 |

### Classification

| Metric | Score |
|---|---:|
| Accuracy | 81.51% |
| Precision | 64.78% |
| Recall | 82.01% |
| F1 Score | 72.38% |

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Docker
- Streamlit Community Cloud
- Git and DVC

## Project Structure

```text
CivicResolve AI/
├── .streamlit/
├── app/
├── data/
├── notebooks/
├── models/
├── src/
├── reports/
├── logs/
├── Dockerfile
├── .dockerignore
├── monitor.py
├── test_prediction.py
├── requirements.txt
├── requirements-docker.txt
└── README.md
```

## Application Features

- Complaint resolution time prediction
- Complaint delay classification
- Interactive Streamlit interface
- Automated prediction logging
- Prediction monitoring
- Docker-based deployment

## Run Locally

Ensure the trained model files are available in models/final/.

```bash
pip install -r requirements-docker.txt
python -m streamlit run app/app.py
```

## Run Using Docker

```bash
docker build -t civicresolve-ai:1.0 .
```

Windows PowerShell:

```powershell
docker run -d --name civicresolve-container -p 127.0.0.1:8502:8501 -v "${PWD}/logs:/app/logs" civicresolve-ai:1.0
```

Open localhost:8502 in your browser.

## Prediction Monitoring

```bash
python monitor.py
```

## MLOps Practices

- Git for source code version control
- DVC for dataset and model versioning
- CSV-based experiment tracking
- Prediction logging and monitoring
- Docker for application containerization

## Limitations

- Trained on closed complaints registered in Manhattan during 2025.
- Regression predictions are approximate estimates.
- The seven-day delay threshold is project-defined.
- Model performance may change over time due to data drift.
- Live performance monitoring requires actual complaint outcomes.

## Conclusion

CivicResolve AI demonstrates an end-to-end machine learning solution combining regression, classification, deployment and MLOps to support municipal complaint management.

## Live Application

[Launch CivicResolve AI](https://civicresolveaii.streamlit.app/)