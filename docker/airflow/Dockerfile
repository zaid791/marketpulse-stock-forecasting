FROM apache/airflow:3.1.3-python3.10

# Kopiowanie Twoich DAGów i skryptów
COPY airflow/dags /opt/airflow/dags

RUN pip install --no-cache-dir apache-airflow==3.1.3 lxml yfinance pandas numpy scikit-learn torch transformers psycopg2-binary

