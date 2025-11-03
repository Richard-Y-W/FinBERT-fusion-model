import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, classification_report

# ========== Dataset Class ==========
class PriceDataset(Dataset):
    def __init__(self, df, seq_len=10):
        price_cols = ["SPY", "^VIX"]
        self.scaler = StandardScaler().fit(df[price_cols])
        X_scaled = self.scaler.transform(df[price_cols])
        X, y = [], []
        for i in range(len(df) - seq_len - 1):
            X.append(X_scaled[i:i+seq_len])
            y.append(1 if df["ret_1d"].iloc[i+seq_len] > 0 else 0)
        self.X = torch.tensor(np.array(X), dtype=torch.float32)
        self.y = torch.tensor(np.array(y), dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ========== Price-Only LSTM ==========
class PriceOnlyModel(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=2, hidden_size=hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1])

# ========== Eval Function ==========
def eval_model(model, loader, device):
    model.eval()
    preds, probs, trues = [], [], []
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            prob = torch.softmax(out, dim=1)[:, 1]
            pred = out.argmax(1)
            preds.extend(pred.cpu().numpy())
            probs.extend(prob.cpu().numpy())
            trues.extend(y.cpu().numpy())
    acc = accuracy_score(trues, preds)
    auc = roc_auc_score(trues, probs)
    return acc, auc, trues, probs

# ========== Run Comparison ==========
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    df = pd.read_parquet("data/processed/news_price_merged.parquet")

    # --- Load Price-only dataset ---
    ds = PriceDataset(df)
    n_train = int(0.8 * len(ds))
    train_ds, test_ds = random_split(ds, [n_train, len(ds) - n_train])
    test_loader = DataLoader(test_ds, batch_size=32)

    # --- Load Fusion model ---
    from src.hybrid_model import FusionModel, FusionDataset
    fusion_ds = FusionDataset(df)
    fusion_model = FusionModel(n_sent_features=fusion_ds.X_sent.shape[1])
    fusion_model.load_state_dict(torch.load("models/fusion_model.pt", map_location=device))
    fusion_model.to(device)

    # --- Train simple price-only baseline ---
    model = PriceOnlyModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    for epoch in range(8):
        model.train()
        total = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch+1}/8 | Loss: {total/len(train_loader):.4f}")

    # --- Evaluate both ---
    # --- Evaluate both ---
    price_acc, price_auc, trues, price_probs = eval_model(model, test_loader, device)

# Fusion evaluation uses FusionDataset with sentiment features
    from src.hybrid_model import FusionDataset
    fusion_ds = FusionDataset(df)
    n_train = int(0.8 * len(fusion_ds))
    _, fusion_test_ds = random_split(fusion_ds, [n_train, len(fusion_ds) - n_train])
    fusion_test_loader = DataLoader(fusion_test_ds, batch_size=32)

    fusion_model.eval()
    fusion_preds, fusion_probs, trues_fusion = [], [], []
    with torch.no_grad():
        for Xp, Xs, y in fusion_test_loader:
            Xp, Xs, y = Xp.to(device), Xs.to(device), y.to(device)
            out = fusion_model(Xp, Xs)
            prob = torch.softmax(out, dim=1)[:, 1]
            pred = out.argmax(1)
            fusion_preds.extend(pred.cpu().numpy())
            fusion_probs.extend(prob.cpu().numpy())
            trues_fusion.extend(y.cpu().numpy())

    from sklearn.metrics import accuracy_score, roc_auc_score
    fusion_acc = accuracy_score(trues_fusion, fusion_preds)
    fusion_auc = roc_auc_score(trues_fusion, fusion_probs)


    print("\n💹 Price-only Model:")
    print(f"Accuracy: {price_acc:.4f} | AUC: {price_auc:.4f}")
    print("\n🧠 Fusion Model:")
    print(f"Accuracy: {fusion_acc:.4f} | AUC: {fusion_auc:.4f}")

    # --- Plot ROC ---
    fpr_p, tpr_p, _ = roc_curve(trues, price_probs)
    fpr_f, tpr_f, _ = roc_curve(trues, fusion_probs)
    plt.figure(figsize=(6,5))
    plt.plot(fpr_p, tpr_p, label=f"Price-only (AUC={price_auc:.2f})")
    plt.plot(fpr_f, tpr_f, label=f"Fusion (AUC={fusion_auc:.2f})", color="orange")
    plt.plot([0,1], [0,1], "--", color="gray")
    plt.legend()
    plt.title("ROC Comparison")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.tight_layout()
    plt.savefig("figs/roc_comparison.png")
    print("✅ ROC curve saved → figs/roc_comparison.png")

if __name__ == "__main__":
    main()
