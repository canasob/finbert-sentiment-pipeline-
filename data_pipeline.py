"""
FinBERT Sentiment Analysis — Data Ingestion Pipeline
Authors: Emir & Jonas
Description: Fetches Yahoo Finance News Corpus and structures raw data
             into a unified JSON schema for downstream NLP tasks.
"""

import subprocess
import sys

def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package, "--quiet"])

print("Checking dependencies...")
for pkg in ["yfinance", "pandas", "requests"]:
    try:
        __import__(pkg)
    except:
        print(f"Installing {pkg}...")
        install(pkg)

import yfinance as yf
import pandas as pd
import json
import os
from datetime import datetime, timedelta
import time

print("Dependencies ready.\n")

# ── CONFIG ────────────────────────────────────────────────────────────
TICKERS = ["AAPL", "TSLA", "NVDA", "AMD", "MSFT", "GOOGL", "META", "AMZN"]
OUTPUT_DIR = "pipeline_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
# ──────────────────────────────────────────────────────────────────────

def fetch_news_corpus(ticker: str) -> list:
    """
    Fetches news headlines from Yahoo Finance for a given ticker.
    Returns a list of raw news items with metadata.
    """
    print(f"  Fetching news corpus for {ticker}...")
    try:
        stock = yf.Ticker(ticker)
        news = stock.news
        if not news:
            print(f"  No news found for {ticker}")
            return []
        print(f"  Found {len(news)} articles for {ticker}")
        return news
    except Exception as e:
        print(f"  Error fetching news for {ticker}: {e}")
        return []

def fetch_price_history(ticker: str, period: str = "90d") -> pd.DataFrame:
    """
    Fetches historical OHLCV price data from Yahoo Finance.
    Computes next-day return for downstream correlation analysis.
    """
    print(f"  Fetching price history for {ticker}...")
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period)
        hist['return_1d'] = hist['Close'].pct_change().shift(-1)
        hist['return_2d'] = hist['Close'].pct_change(2).shift(-2)
        hist['volatility'] = hist['Close'].pct_change().rolling(5).std()
        hist.index = pd.to_datetime(hist.index).tz_localize(None)
        print(f"  Retrieved {len(hist)} trading days for {ticker}")
        return hist[['Close', 'Volume', 'return_1d', 'return_2d', 'volatility']]
    except Exception as e:
        print(f"  Error fetching prices for {ticker}: {e}")
        return pd.DataFrame()

def structure_json_schema(ticker: str, news_items: list, price_df: pd.DataFrame) -> list:
    """
    Structures raw Yahoo Finance news into unified JSON schema
    for downstream NLP classification tasks.
    
    Schema:
    {
        ticker, article_id, headline, source, url,
        published_utc, trading_day, pre_market,
        close_price, next_day_return,
        sentiment, sentiment_score  ← populated by NLP module (Kai)
    }
    """
    structured = []
    
    for i, item in enumerate(news_items):
        try:
            # Extract timestamp
            published_ts = item.get('providerPublishTime', 0)
            published_dt = datetime.utcfromtimestamp(published_ts)
            
            # Classify pre/post market (Eastern Time approximation: UTC-5)
            published_et = published_dt - timedelta(hours=5)
            market_open = published_et.replace(hour=9, minute=30, second=0)
            market_close = published_et.replace(hour=16, minute=0, second=0)
            pre_market = published_et < market_open
            post_market = published_et > market_close
            
            # Assign to correct trading day
            trading_date = published_et.date()
            if post_market or published_et.weekday() >= 5:
                trading_date = trading_date + timedelta(days=1)
                # Skip to Monday if weekend
                while pd.Timestamp(trading_date).weekday() >= 5:
                    trading_date = trading_date + timedelta(days=1)
            
            # Look up price data for that trading day
            close_price = None
            next_day_return = None
            if not price_df.empty:
                try:
                    trading_ts = pd.Timestamp(trading_date)
                    if trading_ts in price_df.index:
                        close_price = round(float(price_df.loc[trading_ts, 'Close']), 2)
                        ret = price_df.loc[trading_ts, 'return_1d']
                        next_day_return = round(float(ret), 6) if pd.notna(ret) else None
                except: pass

            # Build unified JSON record
            record = {
                "article_id": f"{ticker}_{i:04d}",
                "ticker": ticker,
                "headline": item.get('title', '').strip(),
                "source": item.get('publisher', 'unknown'),
                "url": item.get('link', ''),
                "published_utc": published_dt.isoformat(),
                "trading_day": str(trading_date),
                "pre_market": pre_market,
                "close_price": close_price,
                "next_day_return": next_day_return,
                # Populated by downstream NLP module
                "sentiment": None,
                "sentiment_score": None,
                "sentiment_label": None,
            }
            structured.append(record)
        except Exception as e:
            continue

    return structured

def save_output(ticker: str, records: list, price_df: pd.DataFrame):
    """Saves structured corpus to JSON and price data to CSV"""
    # JSON corpus for NLP module
    json_path = os.path.join(OUTPUT_DIR, f"{ticker}_news_corpus.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    
    # CSV price data
    if not price_df.empty:
        csv_path = os.path.join(OUTPUT_DIR, f"{ticker}_prices.csv")
        price_df.to_csv(csv_path)
    
    print(f"  Saved {len(records)} records → {json_path}")

def print_summary(all_records: dict):
    """Prints pipeline summary"""
    print("\n" + "="*60)
    print("  DATA INGESTION PIPELINE — SUMMARY")
    print("  Authors: Emir & Jonas")
    print("="*60)
    total = sum(len(v) for v in all_records.values())
    print(f"\n  Total articles fetched:  {total}")
    print(f"  Tickers processed:       {len(all_records)}")
    print(f"  Output directory:        {OUTPUT_DIR}/\n")
    for ticker, records in all_records.items():
        with_return = sum(1 for r in records if r['next_day_return'] is not None)
        pre_mkt = sum(1 for r in records if r['pre_market'])
        print(f"  {ticker:<6} → {len(records):>3} articles  |  {with_return:>3} with return data  |  {pre_mkt:>3} pre-market")
    print("\n" + "="*60)
    print("  Ready for downstream NLP classification (FinBERT)")
    print("  Sentiment fields: null → to be populated by NLP module")
    print("="*60 + "\n")

def run():
    print("="*60)
    print("  YAHOO FINANCE DATA INGESTION PIPELINE")
    print("  Emir & Jonas — FinBERT Sentiment Project")
    print("="*60 + "\n")

    all_records = {}

    for ticker in TICKERS:
        print(f"Processing {ticker}...")
        news = fetch_news_corpus(ticker)
        prices = fetch_price_history(ticker)
        records = structure_json_schema(ticker, news, prices)
        save_output(ticker, records, prices)
        all_records[ticker] = records
        time.sleep(0.5)  # Rate limiting
        print()

    print_summary(all_records)
    
    # Save master corpus
    master_path = os.path.join(OUTPUT_DIR, "master_corpus.json")
    all_flat = [r for records in all_records.values() for r in records]
    with open(master_path, 'w', encoding='utf-8') as f:
        json.dump(all_flat, f, indent=2, ensure_ascii=False)
    print(f"Master corpus saved → {master_path}")
    print("Pipeline complete. Hand off to NLP module.")

if __name__ == "__main__":
    run()
