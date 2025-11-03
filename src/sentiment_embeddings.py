# src/sentiment_embeddings.py
import argparse
from pathlib import Path
import os
import pandas as pd
import numpy as np
from tqdm import tqdm

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel

MODEL_NAME = "yiyanghkust/finbert-tone"  # FinBERT for finance sentiment

def load_news(csv_path: Path):
    df = pd.read_csv(csv_path, encoding="latin1", on_bad_lines="skip")


    # If there's no clear date column, make one so code doesn't crash later
    if not any(col.lower() in ["date", "published", "time", "datetime"] for col in df.columns):
        print("⚠️ No Date column found — adding synthetic sequential dates.")
        df["date"] = pd.date_range(start="2010-01-01", periods=len(df), freq="D")
    else:
        # Normalize any real date column to lowercase "date"
        for c in df.columns:
            if c.lower() in ["date", "published", "time", "datetime"]:
                df = df.rename(columns={c: "date"})
                df["date"] = pd.to_datetime(df["date"]).dt.date
                break

    # Normalize text column name
    if not any(col.lower() in ["headline", "title", "text"] for col in df.columns):
        df = df.rename(columns={df.columns[1]: "text"})
    else:
        for c in df.columns:
            if c.lower() in ["headline", "title", "text"]:
                df = df.rename(columns={c: "text"})
                break

    # Clean text data
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]

    return df


@torch.no_grad()
def compute_finbert_features(texts, device="cpu", batch_size=16, max_len=128):
    tok_cls = AutoTokenizer.from_pretrained(MODEL_NAME)
    # sentiment head
    mdl_sent = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    mdl_sent.to(device).eval()
    # base model for CLS embeddings
    mdl_base = AutoModel.from_pretrained(MODEL_NAME)
    mdl_base.to(device).eval()

    all_probs = []
    all_cls = []

    for i in tqdm(range(0, len(texts), batch_size), desc="FinBERT batches"):
        batch = texts[i:i+batch_size]
        enc = tok_cls(batch, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
        enc = {k: v.to(device) for k,v in enc.items()}

        # sentiment logits -> softmax probs
        out_sent = mdl_sent(**enc)
        probs = torch.softmax(out_sent.logits, dim=-1)  # [neg, neu, pos]
        all_probs.append(probs.cpu())

        # CLS embedding from base model
        out_base = mdl_base(**enc)
        cls = out_base.last_hidden_state[:,0,:]  # [CLS]
        all_cls.append(cls.cpu())

    probs = torch.cat(all_probs, dim=0).numpy()
    cls = torch.cat(all_cls, dim=0).numpy()
    return probs, cls  # (N,3), (N,H)

def main(args):
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"Using device: {device}")

    raw_csv = Path(args.input)
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_news(raw_csv)
    print(f"Loaded {len(df)} headlines from {raw_csv}")

    # compute features
    probs, cls = compute_finbert_features(df["text"].tolist(), device=device, batch_size=args.batch_size, max_len=args.max_len)
    df_probs = pd.DataFrame(probs, columns=["prob_neg","prob_neu","prob_pos"])
    df_cls = pd.DataFrame(cls)
    df_headline = pd.concat([df.reset_index(drop=True), df_probs, df_cls.add_prefix("cls_")], axis=1)

    # per-headline save
    per_headline_path = out_dir / "news_per_headline.parquet"
    df_headline.to_parquet(per_headline_path, index=False)
    print(f"Saved per-headline features → {per_headline_path}")

    # daily aggregate (mean)
    agg_dict = {c:"mean" for c in df_headline.columns if c.startswith("cls_") or c.startswith("prob_")}
    df_daily = df_headline.groupby("date", as_index=False).agg(agg_dict)
    daily_path = out_dir / "news_daily_features.parquet"
    df_daily.to_parquet(daily_path, index=False)
    print(f"Saved daily features → {daily_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw/news.csv")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--cpu", action="store_true", help="force CPU")
    args = p.parse_args()
    main(args)
