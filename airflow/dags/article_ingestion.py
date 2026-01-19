from airflow.sdk import dag, task
from airflow.providers.postgres.hooks.postgres import PostgresHook
import psycopg2.extras
from airflow.sdk import Variable
from datetime import datetime
import requests
from bs4 import BeautifulSoup
import pandas as pd
import io
import time
import pendulum
import datetime
import logging 

import torch.nn as nn
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

class FinBERTSentiment:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            "ProsusAI/finbert"
        )
        self.model.eval()

    def score(self, text: str) -> float:
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            return_tensors="pt",
            max_length=512
        )

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = F.softmax(logits, dim=1)

        # FinBERT: [negative, neutral, positive]
        score = probs[0, 2] - probs[0, 0]
        return score.item()


@dag(
    dag_id='ingest_articles',
    schedule="30 14-22 * * *",
    start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
    catchup=False,
    dagrun_timeout=datetime.timedelta(minutes=60),
)
def ingest_articles():

    # get urls to finance related articles
    @task()
    def ingest_links()-> pd.DataFrame:
        finviz_api_key = Variable.get("FINVIZ_API_KEY")
        url = f"https://elite.finviz.com/news_export.ashx?[allYourFilters]&auth={finviz_api_key}"
        response = requests.get(url)
        df = pd.read_csv(io.BytesIO(response.content))

        good_sources = ["Yahoo Finance", "BBC", "CNBC", "MarketWatch"]

        df = df.loc[df["Source"].isin(good_sources), ["Title", "Source", "Date", "Url"]]
        return df

    #scrap content from articles
    @task()
    def scrap_data(df:pd.DataFrame) -> pd.DataFrame:
        headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                "Referer": "https://google.com"
                }
        contents = []
        for index, row in df.iterrows():
            url = row["Url"]
            try:
                response = requests.get(url, headers=headers)
                print(f"Response status: {response.status_code}")
                response.raise_for_status()
            except Exception as e:
                print(f"Cannot access: {url}")
                contents.append(None)
                time.sleep(1)
                continue
            time.sleep(1)
            soup = BeautifulSoup(response.text, "html.parser")
            content = [p.get_text(strip=True) for p in soup.find_all('p')]
            content = " ".join(content)
            contents.append(content)
            
        df["Content"] = contents
    
        return df.loc[df["Content"].notna()]

    @task()
    def add_sentiment(df:pd.DataFrame) -> pd.DataFrame:

        sentiment_model = FinBERTSentiment()

        df["Sentiment"] = df["Content"].apply(
            sentiment_model.score
        )

        return df

    # Insert articles
    @task()
    def insert_articles(df: pd.DataFrame, postgres_conn_id: str) -> int:
        
        # Create table for storing articles if not exist  
        query = """
        CREATE TABLE IF NOT EXISTS articles_sentiment (
            id SERIAL PRIMARY KEY,
            source TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            date TIMESTAMP NOT NULL,
            sentiment_score DOUBLE PRECISION,
            UNIQUE(source, title)
        );
        """

        # commit above query
        try:
            postgres_hook = PostgresHook(postgres_conn_id=postgres_conn_id)
            conn = postgres_hook.get_conn()
            cur = conn.cursor()
            cur.execute(query)
            conn.commit()
        except Exception as e:
            return 1
    
        # Insert scraped data into articles table
        tuples = [(
            row.Source,
            row.Title,
            row.Content,
            row.Date,
            row.Sentiment
            ) for row in df.itertuples(index=False, name="Pandas")]

        query = """
        INSERT INTO articles_sentiment (
            source, title, content, date, sentiment_score
        )
        VALUES %s
        ON CONFLICT (source, title) DO NOTHING;
        """
    
        psycopg2.extras.execute_values(cur, query, tuples, template=None, page_size=1000)
        conn.commit()
        cur.close()
        conn.close()
        logging.info(f"Inserted {len(tuples)} rows into articles.")
        
        return 0
    
    df = ingest_links()
    df = scrap_data(df)
    df = add_sentiment(df)
    status = insert_articles(df, "postgres_default")
    if status == 1:
        raise ValueError()
    else:
        logging.info("Finish")
dag = ingest_articles()
