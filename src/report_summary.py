import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, roc_auc_score, accuracy_score
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figs"
FIG_DIR.mkdir(exist_ok=True)

def plot_confusion(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    out_path = FIG_DIR / f"confusion_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(out_path)
    print(f"✅ Saved → {out_path}")

def main():
    # -----------------------------------------------------------------
    # 1️⃣ Load your test results from Step 4
    # -----------------------------------------------------------------
    print("Loading merged data and models...")
    from src.hybrid_model import FusionDataset, FusionModel
    from src.backtest_compare import PriceOnlyModel, PriceDataset

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_parquet(ROOT / "data/processed/news_price_merged.parquet")

    # Price-only model
    price_ds = PriceDataset(df)
    n_train = int(0.8 * len(price_ds))
    from torch.utils.data import random_split, DataLoader
    _, price_test = random_split(price_ds, [n_train, len(price_ds)-n_train])
    price_test_loader = DataLoader(price_test, batch_size=32)

    price_model = PriceOnlyModel().to(device)
    price_model.eval()

    # Fusion model
    fusion_ds = FusionDataset(df)
    _, fusion_test = random_split(fusion_ds, [n_train, len(fusion_ds)-n_train])
    fusion_test_loader = DataLoader(fusion_test, batch_size=32)
    fusion_model = FusionModel(n_sent_features=fusion_ds.X_sent.shape[1])
    fusion_model.load_state_dict(torch.load(ROOT / "models/fusion_model.pt", map_location=device))
    fusion_model.to(device)
    fusion_model.eval()

    # -----------------------------------------------------------------
    # 2️⃣ Evaluate both
    # -----------------------------------------------------------------
    print("Evaluating models...")
    y_true, y_price_pred, y_fusion_pred = [], [], []
    y_price_prob, y_fusion_prob = [], []

    import torch.nn.functional as F
    with torch.no_grad():
        # Price-only
        for X, y in price_test_loader:
            X, y = X.to(device), y.to(device)
            out = price_model(X)
            prob = F.softmax(out, dim=1)[:, 1]
            pred = out.argmax(1)
            y_true.extend(y.cpu().numpy())
            y_price_pred.extend(pred.cpu().numpy())
            y_price_prob.extend(prob.cpu().numpy())

        # Fusion
        for Xp, Xs, y in fusion_test_loader:
            Xp, Xs, y = Xp.to(device), Xs.to(device), y.to(device)
            out = fusion_model(Xp, Xs)
            prob = F.softmax(out, dim=1)[:, 1]
            pred = out.argmax(1)
            y_fusion_pred.extend(pred.cpu().numpy())
            y_fusion_prob.extend(prob.cpu().numpy())

    # -----------------------------------------------------------------
    # 3️⃣ Metrics
    # -----------------------------------------------------------------
    acc_price = accuracy_score(y_true, y_price_pred)
    acc_fusion = accuracy_score(y_true, y_fusion_pred)
    auc_price = roc_auc_score(y_true, y_price_prob)
    auc_fusion = roc_auc_score(y_true, y_fusion_prob)

    print(f"💹 Price-only Acc={acc_price:.3f}, AUC={auc_price:.3f}")
    print(f"🧠 Fusion Acc={acc_fusion:.3f}, AUC={auc_fusion:.3f}")

    # -----------------------------------------------------------------
    # 4️⃣ Visuals
    # -----------------------------------------------------------------
    plot_confusion(y_true, y_price_pred, "Price Only")
    plot_confusion(y_true, y_fusion_pred, "Fusion")

    # Accuracy gain chart
    plt.figure(figsize=(5,4))
    plt.bar(["Price Only", "Fusion"], [acc_price, acc_fusion], color=["#69b3a2", "#ff8c00"])
    plt.title("Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "accuracy_comparison.png")
    print("✅ Saved → figs/accuracy_comparison.png")

    # ROC curve
    fpr_p, tpr_p, _ = roc_curve(y_true, y_price_prob)
    fpr_f, tpr_f, _ = roc_curve(y_true, y_fusion_prob)
    plt.figure(figsize=(5,5))
    plt.plot(fpr_p, tpr_p, label=f"Price (AUC={auc_price:.2f})")
    plt.plot(fpr_f, tpr_f, label=f"Fusion (AUC={auc_fusion:.2f})", color="orange")
    plt.plot([0,1], [0,1], "--", color="gray")
    plt.legend()
    plt.title("ROC Curve Comparison")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "roc_comparison_final.png")
    print("✅ Saved → figs/roc_comparison_final.png")

    # -----------------------------------------------------------------
    # 5️⃣ Update README summary
    # -----------------------------------------------------------------
    gain = (acc_fusion - acc_price) * 100
    report_text = f"""
## 📈 Fusion Model Performance Summary

- Price-only accuracy: **{acc_price:.3f}**
- Fusion (FinBERT + price) accuracy: **{acc_fusion:.3f}**
- AUC improvement: **{auc_fusion - auc_price:.3f}**
- Accuracy change from adding sentiment: **{gain:+.2f} percentage points**

![Accuracy Comparison](figs/accuracy_comparison.png)
![ROC Comparison](figs/roc_comparison_final.png)
![Confusion Matrix – Fusion](figs/confusion_fusion.png)
"""

    readme_path = ROOT / "README.md"
    with open(readme_path, "a", encoding="utf-8") as f:
        f.write("\n" + report_text.strip())
    print("✅ Summary appended to README.md")

if __name__ == "__main__":
    main()
