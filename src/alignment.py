import argparse
import pandas as pd
import yfinance as yf
from pathlib import Path

def download_prices(tickers=("SPY", "^VIX"), start="2010-01-01"):
    """Download daily market prices for SPY and VIX."""
    data = {}
    for t in tickers:
        df = yf.download(t, start=start)
        df = df[["Close"]].rename(columns={"Close": t})
        data[t] = df
    df_prices = pd.concat(data.values(), axis=1)
    df_prices.columns = tickers
    df_prices = df_prices.dropna()
    df_prices.index = df_prices.index.date
    return df_prices

def align_news_with_prices(news_path, out_path, start="2010-01-01"):
    """Merge FinBERT daily features with SPY/VIX data."""
    news_df = pd.read_parquet(news_path)
    prices_df = download_prices()

    # Ensure both have Date as index
    news_df["date"] = pd.to_datetime(news_df["date"])
    news_df = news_df.set_index("date").sort_index()
    # Ensure both sides are Timestamp type
    prices_df.index = pd.to_datetime(prices_df.index)
    news_df.index = pd.to_datetime(news_df.index)

    min_date = news_df.index.min()
    prices_df = prices_df.loc[prices_df.index >= min_date]



    # Merge sentiment & price data
    merged = news_df.join(prices_df, how="inner")

    # Compute future returns (1-day and 5-day forward)
    merged["ret_1d"] = merged["SPY"].pct_change().shift(-1)
    merged["ret_5d"] = merged["SPY"].pct_change(5).shift(-5)

    # Drop NaNs at the end
    merged = merged.dropna()

    # Save
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_path)
    print(f"✅ Merged dataset saved → {out_path}")
    print("Columns:", merged.columns.tolist())

def main(args):
    align_news_with_prices(args.news, args.out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align news embeddings with market prices")
    parser.add_argument("--news", type=Path, required=True, help="Path to daily FinBERT features parquet")
    parser.add_argument("--out", type=Path, required=True, help="Output path for merged dataset parquet")
    args = parser.parse_args()
    main(args)
