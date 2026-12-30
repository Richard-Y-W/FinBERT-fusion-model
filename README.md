# FinBERT Fusion Model

**Does adding news sentiment to market prices help predict whether SPY rises the next day?
In this experiment, no reliable gain was found.**

The project turns news headlines into daily sentiment features with
[FinBERT](https://huggingface.co/yiyanghkust/finbert-tone), joins them with SPY and VIX
prices, and compares a price-only LSTM with a model that uses both.

## Result

| Model | Accuracy |
|---|---:|
| Price only | 0.562 |
| Prices plus FinBERT sentiment | 0.490 |

The fusion model was 7.2 percentage points less accurate. AUC differed by only 0.001.

![Accuracy comparison](figs/accuracy_comparison.png)
![ROC comparison](figs/roc_comparison_final.png)

## Read this before using the numbers

* **The price-only score is not a trained model.** `report_summary.py` evaluates the price
  model without training it. It predicted "up" on all 665 test days, so 0.562 is simply the
  share of days that rose.
* **The split is random, not by date.** Later days can appear in training, and the saved
  fusion model may have been tested on days it was trained on.
* **Dates may be synthetic.** If the news file has no date column, the code assigns
  consecutive dates, which breaks the link between news and prices.

A fair rerun would train both models on the same earlier period, test on a later one and use
dated news.

## Run it

You need a news CSV at `data/raw/news.csv`. It is not included.

```sh
pip install -r requirements.txt
python src/sentiment_embeddings.py --input data/raw/news.csv
python src/alignment.py --news <daily features parquet> --out data/processed/news_price_merged.parquet
python src/hybrid_model.py --input data/processed/news_price_merged.parquet
python src/backtest_compare.py
```

## Files

| File | Purpose |
|---|---|
| `src/sentiment_embeddings.py` | FinBERT features from headlines |
| `src/alignment.py` | Joins news features with SPY and VIX prices |
| `src/hybrid_model.py` | Defines and trains the fusion model |
| `src/backtest_compare.py` | Trains a price-only model and compares both |
| `src/report_summary.py` | Draws the figures above |

Research code, not financial advice.
