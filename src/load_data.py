
import pandas as pd
import psycopg2
import numpy as np
from datetime import timedelta
from model import FinBERTSentiment
from sklearn.preprocessing import StandardScaler
import os
import joblib
import sys


SENTIMENT_WINDOW_HOURS = 24

DB_CONFIG = {
            "host": "localhost",
            "port": 5432,
            "database": "sentiment_db",
            "user": "sentiment_user",
            "password": "password"
        }

def prepare_test_dataset(ticker, window=32):
    df = build_panel_dataset()

    ticker_mapped = {}

    for ticker_idx, ticker_it in enumerate(df["ticker"].unique()):
        ticker_mapped[ticker_it] = ticker_idx

    df = df[df["ticker"] == ticker].sort_values("timestamp")
    df["ticker_idx"] = ticker_mapped[ticker]
    
    features = [
        "log_return", "close", "ticker_idx",
        "sentiment_mean", "sentiment_count"
        ]
    df = df[features]

    return df.tail(window-1)
def prepare_final_dataset(window=32 ,train_size=0.7, test_size=0.3):
    
    df = build_panel_dataset()
    
    if train_size+test_size!=1:
        raise ValueError("Sum of train_size and test_size must equal to 1.0!!!")

    train = []
    test = []
    features = [
        "log_return", "close", "ticker_idx",
        "sentiment_mean", "sentiment_count"
        ]
    
    for ticker_idx, ticker in enumerate(df["ticker"].unique()):
        df_t = df[df["ticker"] == ticker].sort_values("timestamp")
        df_t["ticker_idx"] = ticker_idx
        df_t = df_t[features]

        size = len(df_t) - window
        for i in range(size):
            data = df_t[i:i+window]
            if i < int(train_size*size):
                train.append(data)
            else:
                test.append(data)
    
    return train, test

def load_prices(tickers=["aapl", "msft", "goog"]):

    conn = psycopg2.connect(**DB_CONFIG)

    dfs = []

    for ticker in tickers:

        query = f"""
        SELECT *
        FROM "{ticker}"
        ORDER BY date
        """

        df = pd.read_sql(
            query,
            conn,
            parse_dates=["date"]
        )

        df["ticker"] = ticker
        df.rename(columns={"date": "timestamp"}, inplace=True)

        dfs.append(df)

    conn.close()

    prices = pd.concat(dfs, ignore_index=True)

    return prices


def load_articles():

    conn = psycopg2.connect(**DB_CONFIG)
    query = f"""
    SELECT *
    FROM articles_sentiment
    ORDER BY date
    """
    art = pd.read_sql(
            query,
            conn,
            parse_dates=["date"]
        )
    conn.close()
    art = art[["content","date", "sentiment_score"]]
    art.rename(columns = {"sentiment_score":"sentiment"}, inplace = True)
    return art

def aggregate_market_sentiment(
    prices: pd.DataFrame,
    articles: pd.DataFrame,
    window_hours: int,
):
    """
    Globalny sentyment rynku z ostatnich N godzin
    """

    articles = articles.sort_values("date")

    articles.to_csv("data.csv", index=False)

    rows = []

    unique_timestamps = (
        prices["timestamp"]
        .sort_values()
        .unique()
    )

    for ts in unique_timestamps:
        start = ts - timedelta(hours=window_hours)

        window = articles[
            (articles["date"] >= start) &
            (articles["date"] < ts)
        ]["sentiment"]

        if len(window) == 0:
            mean, count = 0.0, 0
        else:
            mean, count = window.mean(), len(window)

        rows.append({
            "timestamp": ts,
            "sentiment_mean": mean,
            "sentiment_count": count
        })

    return pd.DataFrame(rows)


def build_panel_dataset():

    prices = load_prices()
    articles = load_articles()

    sentiment_df = aggregate_market_sentiment(
        prices=prices,
        articles=articles,
        window_hours=SENTIMENT_WINDOW_HOURS
    )
    df = prices.merge(
        sentiment_df,
        on="timestamp",
        how="left"
    )

    df["sentiment_mean"] = df["sentiment_mean"].fillna(0.0)
    df["sentiment_count"] = df["sentiment_count"].fillna(0)

    df = df.sort_values(["ticker", "timestamp"])

    df = df[["ticker", "timestamp", "close","sentiment_mean", "sentiment_count"]]

    df["log_return"] = np.log(
        df.groupby("ticker")["close"].shift(-1) /
        df["close"]
    )

    df = df.dropna()

    features_to_scale = ["log_return", "close"]

    scaler_path="feature_scaler.pkl"

    if os.path.exists(scaler_path):
        print(f"Loading scaler from {scaler_path}")
        scaler = joblib.load(scaler_path)

    else:
        print("Creating new scaler")
        scaler = StandardScaler()
        scaler.fit(df[features_to_scale])
        joblib.dump(scaler, scaler_path) 

    df[features_to_scale] = scaler.transform(df[features_to_scale])

    return df
