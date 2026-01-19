import datetime
import pendulum
import os

import requests
from airflow.sdk import dag, task
from airflow.providers.postgres.hooks.postgres import PostgresHook
from airflow.providers.common.sql.operators.sql import SQLExecuteQueryOperator

import yfinance as yf
import pandas as pd
import psycopg2.extras

import logging

@dag(
    dag_id="get_stocks",
    schedule="0 15 * * *",
    start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
    catchup=False,
    dagrun_timeout=datetime.timedelta(minutes=60),
)
def get_stocks():
    @task()
    def fetch_prices(tickers: list) -> list:
        logging.info(f"Downloading data for: {tickers}, period=1d, interval=15m")
        #raw = yf.download(tickers=tickers, period="1d", interval="15m", group_by='ticker', threads=True)
        raw = yf.download(tickers=tickers, start="2025-12-10", interval="15m", group_by='ticker', threads=True)
        
        stocks_prices=[]

        for ticker in tickers:
            if ticker not in raw.columns.get_level_values(0):
                logging.warning(f"No data for {ticker}")
                continue
            df_t = raw[ticker].copy()
            df_t = df_t.reset_index()
            
            df_t = df_t.rename(columns={
                "Close": "close",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Volume": "volume",
                "Datetime": "date"
            })
            columns_expected = ["date", "open", "high", "low", "close", "volume"]
            for col in columns_expected:
                if col not in df_t.columns:
                    df_t[col] = pd.NA
            stocks_prices.append(df_t)

            logging.info(f"Downloaded {len(df_t)} rows of data.")
        
        return stocks_prices

    @task()
    def upsert_to_postgres(stocks: list, postgres_conn_id: str, tickers: str):
 
        if len(stocks)==0:
            logging.info("No data to save.")
            return "no_data"

        for i, ticker in enumerate(tickers):
            # Create data for each ticker if not exist
            query = f"""
            CREATE TABLE IF NOT EXISTS {ticker} (
                date TIMESTAMP NOT NULL,
                open DOUBLE PRECISION,
                high DOUBLE PRECISION,
                low DOUBLE PRECISION,
                close DOUBLE PRECISION,
                volume BIGINT,
                PRIMARY KEY (date)
            );
            """
            try:
                postgres_hook = PostgresHook(postgres_conn_id=postgres_conn_id)
                conn = postgres_hook.get_conn()
                cur = conn.cursor()
                cur.execute(query)
                conn.commit()
            except Exception as e:
                return 1
    
            df = stocks[i]
            df = df.where(pd.notnull(df), None)

            # Insert stock data into {ticker} table
            tuples = [(
                row.date,
                row.open,
                row.high,
                row.low,
                row.close,
                int(row.volume) if row.volume is not None else None
                ) for row in df.itertuples(index=False, name="Pandas")]
    
            cols = ("date", "open", "high", "low", "close", "volume")
    
            query = f"""
            INSERT INTO {ticker} ({', '.join(cols)})
            VALUES %s
            ON CONFLICT (date) DO UPDATE SET
                open = EXCLUDED.open,
                high = EXCLUDED.high,
                low = EXCLUDED.low,
                close = EXCLUDED.close,
                volume = EXCLUDED.volume;
            """
            psycopg2.extras.execute_values(cur, query, tuples, template=None, page_size=1000)
            conn.commit()
            cur.close()
            conn.close()
            logging.info(f"Inserted {len(tuples)} rows into {ticker}.")
        return f"Finish"


    stocks = fetch_prices(["AAPL", "MSFT", "GOOG"]) 
    upsert_to_postgres(stocks, 'postgres_default', ["AAPL2", "MSFT2", "GOOG"])

dag = get_stocks()
