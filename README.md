# marketpulse-stock-forecasting

## Overview

This project provides an end-to-end machine learning pipeline for stock forecasting using market data and news sentiment.
It integrates:

- **PyTorch LSTM model** for predicting stock sentiment
- **Airflow DAGs** for automated retraining and data pipelines
- **MLflow** for experiment tracking and model versioning
- **PostgreSQL** as a data warehouse for processed datasets
- **Docker & Docker Compose** for orchestration and reproducible environment

The project is designed to be modular and easy to extend with new data sources or models.

## Architecture

```mermaid
flowchart LR
A[Stock prices via yfinance] --> C[PostgreSQL]
B[Financial news via FINVIZ] --> D[FinBERT sentiment scoring]
D --> C
C --> E[Feature engineering]
E --> F[LSTM training]
F --> G[MLflow tracking]
F --> H[Saved model checkpoint]
I[Airflow DAGs] --> A
I --> B
I --> C
```

The pipeline ingests market and news data, stores processed records in PostgreSQL, builds training features, trains the LSTM model, and logs artifacts and metrics to MLflow.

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
git clone <your-repository-url>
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
docker build -t postgres:latest -f docker/postgres/Dockerfile .
docker build -t airflow:latest -f docker/airflow/Dockerfile .
```

The MLflow service is pulled from the official image referenced in `docker-compose.yaml`.

## Run the Project

Start all services in the background:

```bash
docker compose up -d --build
```

Services started:

| Service | Port | Description |
| --- | ---: | --- |
| postgres | 5432 | Database for processed datasets |
| airflow | 8080 | Webserver + scheduler for DAGs |
| mlflow | 5000 | Experiment tracking and model registry |

Check running containers:

```bash
docker compose ps
```

## Airflow DAGs

Open [Airflow UI](http://localhost:8080).

Add your FINVIZ API key as an environment variable (`FINVIZ_API`) for data ingestion.

Obtain a key from [FINVIZ Elite](https://elite.finviz.com/).

Available DAGs:

| DAG Name | Description |
| --- | --- |
| get_stocks | Ingest historical stock data and upsert it into the database. |
| ingest_articles | Ingest news articles, assess sentiment, and upsert the results into the database. |

To run a DAG manually, click Trigger DAG in the Airflow UI and monitor the logs to ensure the DAG runs successfully.

## Usage of Model

For model training, execute in terminal:

```bash
python src/train.py
```

The training script logs metrics and artifacts to MLflow.

## Smoke Test

Run a lightweight check that validates the model forward pass without needing the database or Airflow:

```bash
python -m unittest tests.smoke_test
```

## Data Sources

The pipeline uses `yfinance` for historical market data, FINVIZ for finance news collection, and FinBERT to convert article text into sentiment scores. These sources are combined to build the training dataset used by the LSTM model.

## Reproducibility

Run the same local checks used for this repository with the following commands.

macOS / Linux:

```bash
source .venv/bin/activate
python -m unittest tests.smoke_test
python src/train.py
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m unittest tests.smoke_test
python src\train.py
```

## MLflow Tracking

Open the [MLflow UI](http://localhost:5000).

Check experiment runs and model versions.

Inspect metrics such as training loss, validation accuracy, and model artifacts.

## Stop All Containers

```bash
docker compose down
```

This stops all services.
