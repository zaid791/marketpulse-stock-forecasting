# Sentiment Stock Prediction
## Overview

This project provides a full **ML infrastructure** for stock sentiment prediction.  
It integrates:

- **PyTorch LSTM model** for predicting stock sentiment  
- **Airflow DAGs** for automated retraining and data pipelines  
- **MLflow** for experiment tracking and model versioning  
- **PostgreSQL** as a data warehouse for processed datasets  
- **Docker & Docker Compose** for orchestration and reproducible environment  

The project is designed to be modular and easy to extend with new data sources or models.

---

## Requirements

Make sure the following are installed:

- Docker
- Docker Compose
- Python 3.10+
- pip

Check versions:

```bash
docker --version
docker compose version
python --version
```
## Repository Setup

Clone the repository:
```bash
git clone https://github.com/PiotrDS/unix-project.git
cd unix-project
```

## Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate # Linux / macOS
.venv\Scripts\activate # Windows
# Upgrade pip:
pip install --upgrade pip
# Install Python dependencies
pip install -r requirements.txt
```

## Docker Images

Build the required Docker images:
```bash
docker build -t airflow:latest -f docker/airflow/Dockerfile .
docker build -t trainer:latest -f docker/trainer/Dockerfile .
docker build -t postgres:latest -f docker/postgres/Dockerfile .
```

This may take up to 20 minutes depending on your internet connection.

Images built:

airflow – orchestrates DAGs and workflows

mlflow – tracks experiments and model versions

trainer – runs the PyTorch model training

## Run the Project

Start all services in the background:
```bash
docker compose up -d --build
```

Services started:

Service	Port	Description
postgres	5432	Database for processed datasets
airflow	8080	Webserver + scheduler for DAGs
mlflow	5000	Experiment tracking and model registry
trainer	-	Runs manually on DAG trigger

Note: trainer container is run only on-demand via Airflow DAG or manual profile.

Check running containers:
```bash
docker compose ps
```
## Airflow DAGs

Open Airflow UI: http://localhost:8080

Add your FINVIZ API key as an environment variable (FINVIZ_API) for data ingestion:

Obtain key from https://elite.finviz.com/

Available DAGs
DAG Name	Description
retrain_model_dag	Retrains the LSTM model with latest stock sentiment data and logs metrics to MLflow
data_ingest_dag	Fetches and preprocesses stock sentiment data (if implemented)
other_dag	Placeholder for future pipelines

To run DAG manually:

Click Trigger DAG in the Airflow UI

Monitor logs to ensure trainer container runs successfully

Check MLflow for new experiment runs and logged metrics

## MLflow Tracking

Open MLflow UI: http://localhost:5000

Check experiment runs and model versions

Inspect metrics such as training loss, validation accuracy, and model artifacts

Promote best models from experiment to production


## Stop all containers:
```bash
docker compose down
```

This stops all services
