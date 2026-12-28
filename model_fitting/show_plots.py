"""Load the 3 saved .pt models and display matplotlib plots immediately (no retraining).

Run directly:
    python d:\\Programming\\Python\\ML\\model_fitting\\show_plots.py
"""

import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from underfitting import UnderfitNet, evaluate
from bestfit import BestFitCNN
from overfitting import OverfitNet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "cnn_data")


def load_model(model_cls, filename):
    model = model_cls()
    path = os.path.join(BASE_DIR, filename)
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return model


def main():
    transform = transforms.ToTensor()
    train_full = datasets.MNIST(root=DATA_DIR, train=True, download=False, transform=transform)
    test_full = datasets.MNIST(root=DATA_DIR, train=False, download=False, transform=transform)
    test_loader = DataLoader(Subset(test_full, range(2000)), batch_size=128, shuffle=False)
    criterion = nn.CrossEntropyLoss()

    entries = [
        ("Underfitting", UnderfitNet, "underfitting_model.pt", Subset(train_full, range(5000))),
        ("Best Fit", BestFitCNN, "bestfit_model.pt", Subset(train_full, range(10000))),
        ("Overfitting", OverfitNet, "overfitting_model.pt", Subset(train_full, range(200))),
    ]

    labels = []
    models = []
    trn_losses, tst_losses = [], []
    trn_accs, tst_accs = [], []

    for label, cls, fname, trn_subset in entries:
        model = load_model(cls, fname)
        trn_loader = DataLoader(trn_subset, batch_size=128, shuffle=False)

        tl, ta = evaluate(model, trn_loader, criterion)
        vl, va = evaluate(model, test_loader, criterion)

        labels.append(label)
        models.append(model)
        trn_losses.append(tl)
        tst_losses.append(vl)
        trn_accs.append(ta)
        tst_accs.append(va)
        print(f"{label:12s} | Train Loss: {tl:.4f}, Acc: {ta:.2f}% | Test Loss: {vl:.4f}, Acc: {va:.2f}%")

    # --- Figure 1: Train vs Test Loss & Accuracy ---
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    fig1.suptitle("Underfitting vs Best Fit vs Overfitting (Saved Models)", fontsize=14, fontweight="bold")

    x = list(range(len(labels)))
    width = 0.34

    b1 = ax1.bar([i - width / 2 for i in x], trn_losses, width, label="Train Loss", color="#2563eb")
    b2 = ax1.bar([i + width / 2 for i in x], tst_losses, width, label="Test Loss", color="#dc2626")
    ax1.set_title("Cross-Entropy Loss (lower is better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Loss")
    ax1.set_ylim(0, max(max(trn_losses), max(tst_losses)) * 1.2)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend()
    for bars in (b1, b2):
        ax1.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)

    b3 = ax2.bar([i - width / 2 for i in x], trn_accs, width, label="Train Acc", color="#2563eb")
    b4 = ax2.bar([i + width / 2 for i in x], tst_accs, width, label="Test Acc", color="#16a34a")
    ax2.set_title("Accuracy % (higher is better)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 112)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend()
    for bars in (b3, b4):
        ax2.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.92])

    # --- Figure 2: Sample Test Predictions (10 digits) ---
    fig2, axes = plt.subplots(2, 5, figsize=(12, 5.5))
    fig2.suptitle("Sample Test Predictions (U=Underfit, B=BestFit, O=Overfit)", fontsize=13, fontweight="bold")

    sample_indices = list(range(10))
    with torch.no_grad():
        for ax, idx in zip(axes.flat, sample_indices):
            img, true_label = test_full[idx]
            inp = img.unsqueeze(0)
            preds = [m(inp).argmax(dim=1).item() for m in models]

            ax.imshow(img.squeeze(0), cmap="gray")
            ax.axis("off")
            title = f"True: {true_label}\nU:{preds[0]}  B:{preds[1]}  O:{preds[2]}"
            color = "#16a34a" if preds[1] == true_label else "#dc2626"
            ax.set_title(title, fontsize=9.5, color=color)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.show()


if __name__ == "__main__":
    main()
