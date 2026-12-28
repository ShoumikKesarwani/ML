"""Plot ONLY Train vs Test Loss curves for Underfitting, Best Fit, and Overfitting.

Run directly:
    python d:\\Programming\\Python\\ML\\model_fitting\\plot_loss.py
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
OUT_PATH = os.path.join(BASE_DIR, "model_fitting_loss.png")


def train_losses_only(model, train_loader, test_loader, optimizer, epochs):
    criterion = nn.CrossEntropyLoss()
    train_losses = []
    test_losses = []

    for _ in range(epochs):
        model.train()
        loss_sum = 0.0
        total = 0
        for images, labels in train_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * labels.size(0)
            total += labels.size(0)

        train_losses.append(loss_sum / total)
        tst_loss, tst_acc = evaluate(model, test_loader, criterion)
        test_losses.append(tst_loss)

    trn_loss_eval, trn_acc_eval = evaluate(model, train_loader, criterion)
    return train_losses, test_losses, trn_loss_eval, trn_acc_eval, tst_loss, tst_acc


def main():
    transform = transforms.ToTensor()
    train_full = datasets.MNIST(root=DATA_DIR, train=True, download=False, transform=transform)
    test_full = datasets.MNIST(root=DATA_DIR, train=False, download=False, transform=transform)
    test_loader = DataLoader(Subset(test_full, range(2000)), batch_size=128, shuffle=False)

    configs = [
        (
            "Underfitting\n(Tiny MLP, 3 epochs)",
            UnderfitNet,
            Subset(train_full, range(5000)),
            64,
            lambda p: torch.optim.SGD(p, lr=0.01),
            3,
        ),
        (
            "Best Fit\n(Regularized CNN, 8 epochs)",
            BestFitCNN,
            Subset(train_full, range(10000)),
            64,
            lambda p: torch.optim.Adam(p, lr=0.001, weight_decay=1e-4),
            8,
        ),
        (
            "Overfitting\n(Large MLP, 200 samples, 60 epochs)",
            OverfitNet,
            Subset(train_full, range(200)),
            32,
            lambda p: torch.optim.Adam(p, lr=0.005),
            60,
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle("Loss Comparison: Underfitting vs Best Fit vs Overfitting", fontsize=14, fontweight="bold")

    summary = []
    for col, (title, model_cls, trn_subset, batch_size, opt_fn, epochs) in enumerate(configs):
        torch.manual_seed(41)
        model = model_cls()
        train_loader = DataLoader(trn_subset, batch_size=batch_size, shuffle=True)
        optimizer = opt_fn(model.parameters())

        name = title.splitlines()[0]
        print(f"Training {name}...")
        trn_loss, tst_loss, f_trn_loss, f_trn_acc, f_tst_loss, f_tst_acc = train_losses_only(
            model, train_loader, test_loader, optimizer, epochs
        )
        summary.append((name, f_trn_loss, f_trn_acc, f_tst_loss, f_tst_acc))
        print(
            f"  {name:12s} | Train Loss: {f_trn_loss:.4f}, Train Acc: {f_trn_acc:.2f}% | "
            f"Test Loss: {f_tst_loss:.4f}, Test Acc: {f_tst_acc:.2f}%"
        )

        xs = list(range(1, epochs + 1))
        ax = axes[col]
        ax.plot(xs, trn_loss, marker="o" if epochs <= 10 else None, linewidth=2, color="#2563eb", label="Train Loss")
        ax.plot(xs, tst_loss, marker="s" if epochs <= 10 else None, linewidth=2, color="#dc2626", label="Test Loss")
        ax.set_title(f"{title}\nTest Acc: {f_tst_acc:.2f}% (Train: {f_trn_acc:.2f}%)", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss" if col == 0 else "")
        ax.set_ylim(0, max(2.5, max(tst_loss) * 1.1))
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best")

    print("\n=== FINAL ACCURACY SUMMARY ===")
    for name, tl, ta, vl, va in summary:
        print(f"{name:12s} | Train Acc: {ta:6.2f}% (Loss {tl:.4f}) | Test Acc: {va:6.2f}% (Loss {vl:.4f})")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Saved loss plot to: {OUT_PATH}")

    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
