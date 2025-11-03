import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

# ========== Dataset Definition ==========

class FusionDataset(Dataset):
    def __init__(self, df, seq_len=10):
        # Keep numeric columns for price and sentiment separately
        price_cols = ["SPY", "^VIX"]
        sent_cols = [c for c in df.columns if c.startswith("cls_") or c.startswith("prob_")]

        # normalize features
        self.price_scaler = StandardScaler().fit(df[price_cols])
        self.sent_scaler = StandardScaler().fit(df[sent_cols])

        price_scaled = self.price_scaler.transform(df[price_cols])
        sent_scaled = self.sent_scaler.transform(df[sent_cols])

        # build sequences for LSTM
        X_price, X_sent, y = [], [], []
        for i in range(len(df) - seq_len - 1):
            X_price.append(price_scaled[i:i+seq_len])
            X_sent.append(sent_scaled[i+seq_len])  # only last day's sentiment
            y.append(1 if df["ret_1d"].iloc[i+seq_len] > 0 else 0)
        self.X_price = torch.tensor(np.array(X_price), dtype=torch.float32)
        self.X_sent = torch.tensor(np.array(X_sent), dtype=torch.float32)
        self.y = torch.tensor(np.array(y), dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X_price[idx], self.X_sent[idx], self.y[idx]

# ========== Model Definition ==========

class FusionModel(nn.Module):
    def __init__(self, n_sent_features, hidden_price=64, hidden_sent=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=2, hidden_size=hidden_price, batch_first=True)
        self.sent_net = nn.Sequential(
            nn.Linear(n_sent_features, hidden_sent),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_price + hidden_sent, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, X_price, X_sent):
        _, (h, _) = self.lstm(X_price)
        h = h[-1]
        s = self.sent_net(X_sent)
        x = torch.cat([h, s], dim=1)
        return self.head(x)

# ========== Training ==========

def train_model(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for Xp, Xs, y in dataloader:
        Xp, Xs, y = Xp.to(device), Xs.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(Xp, Xs)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

# ========== Evaluation ==========

def evaluate_model(model, dataloader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for Xp, Xs, y in dataloader:
            Xp, Xs, y = Xp.to(device), Xs.to(device), y.to(device)
            out = model(Xp, Xs)
            pred = out.argmax(dim=1).cpu().numpy()
            preds.extend(pred)
            trues.extend(y.cpu().numpy())
    return preds, trues

# ========== Main ==========

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    df = pd.read_parquet(args.input)
    ds = FusionDataset(df)
    n = len(ds)
    n_train = int(0.8 * n)
    train_ds, test_ds = random_split(ds, [n_train, n - n_train])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    model = FusionModel(n_sent_features=ds.X_sent.shape[1]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Training loop
    for epoch in range(args.epochs):
        loss = train_model(model, train_loader, criterion, optimizer, device)
        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {loss:.4f}")

    preds, trues = evaluate_model(model, test_loader, device)
    acc = accuracy_score(trues, preds)
    print("\n✅ Test Accuracy:", round(acc, 4))
    print(classification_report(trues, preds))

    # Save model
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print(f"Model saved → {args.out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Hybrid News + Price Model")
    parser.add_argument("--input", type=Path, required=True, help="Merged dataset parquet")
    parser.add_argument("--out", type=Path, default="models/fusion_model.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    main(args)
