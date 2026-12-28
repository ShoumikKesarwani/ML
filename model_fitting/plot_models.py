"""Plot Underfitting, Best Fit, and Overfitting models side by side.

Generates two PNG images in this folder:
1. model_fitting_curves.png      - Epoch-by-epoch Train vs Test Loss & Accuracy curves (2x3 grid)
2. model_comparison_summary.png  - Final Train vs Test Loss & Accuracy bars from the saved .pt files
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
CURVES_PATH = os.path.join(BASE_DIR, "model_fitting_curves.png")
SUMMARY_PATH = os.path.join(BASE_DIR, "model_comparison_summary.png")


def train_and_record(model, train_loader, test_loader, optimizer, epochs):
    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}

    for _ in range(epochs):
        model.train()
        loss_sum = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        history["train_loss"].append(loss_sum / total)
        history["train_acc"].append((correct / total) * 100)

        tst_loss, tst_acc = evaluate(model, test_loader, criterion)
        history["test_loss"].append(tst_loss)
        history["test_acc"].append(tst_acc)

    return history


def main():
    transform = transforms.ToTensor()
    train_full = datasets.MNIST(root=DATA_DIR, train=True, download=False, transform=transform)
    test_full = datasets.MNIST(root=DATA_DIR, train=False, download=False, transform=transform)
    test_loader = DataLoader(Subset(test_full, range(2000)), batch_size=128, shuffle=False)
    criterion = nn.CrossEntropyLoss()

    configs = [
        {
            "title": "Underfitting\n(Tiny MLP, 3 epochs)",
            "label": "Underfitting",
            "model_cls": UnderfitNet,
            "model_file": os.path.join(BASE_DIR, "underfitting_model.pt"),
            "train_subset": Subset(train_full, range(5000)),
            "batch_size": 64,
            "opt_fn": lambda p: torch.optim.SGD(p, lr=0.01),
            "epochs": 3,
        },
        {
            "title": "Best Fit\n(Regularized CNN, 8 epochs)",
            "label": "Best Fit",
            "model_cls": BestFitCNN,
            "model_file": os.path.join(BASE_DIR, "bestfit_model.pt"),
            "train_subset": Subset(train_full, range(10000)),
            "batch_size": 64,
            "opt_fn": lambda p: torch.optim.Adam(p, lr=0.001, weight_decay=1e-4),
            "epochs": 8,
        },
        {
            "title": "Overfitting\n(Large MLP, 200 samples, 60 epochs)",
            "label": "Overfitting",
            "model_cls": OverfitNet,
            "model_file": os.path.join(BASE_DIR, "overfitting_model.pt"),
            "train_subset": Subset(train_full, range(200)),
            "batch_size": 32,
            "opt_fn": lambda p: torch.optim.Adam(p, lr=0.005),
            "epochs": 60,
        },
    ]

    histories = []
    saved_metrics = []

    for cfg in configs:
        print(f"Recording training curve for: {cfg['label']}...")
        torch.manual_seed(41)
        train_loader = DataLoader(cfg["train_subset"], batch_size=cfg["batch_size"], shuffle=True)
        model = cfg["model_cls"]()
        optimizer = cfg["opt_fn"](model.parameters())
        history = train_and_record(model, train_loader, test_loader, optimizer, cfg["epochs"])
        histories.append(history)

        # Also evaluate the saved .pt checkpoint directly
        saved_model = cfg["model_cls"]()
        saved_model.load_state_dict(torch.load(cfg["model_file"], weights_only=True))
        eval_train_loader = DataLoader(cfg["train_subset"], batch_size=128, shuffle=False)
        trn_loss, trn_acc = evaluate(saved_model, eval_train_loader, criterion)
        tst_loss, tst_acc = evaluate(saved_model, test_loader, criterion)
        saved_metrics.append((trn_loss, trn_acc, tst_loss, tst_acc))
        print(
            f"  Saved {cfg['label']}: "
            f"Train Loss={trn_loss:.4f}, Train Acc={trn_acc:.2f}% | "
            f"Test Loss={tst_loss:.4f}, Test Acc={tst_acc:.2f}%"
        )

    # --- Plot 1: Epoch-by-epoch Loss & Accuracy Curves (2x3) ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle("MNIST: Underfitting vs Best Fit vs Overfitting", fontsize=15, fontweight="bold")

    for col, (cfg, hist) in enumerate(zip(configs, histories)):
        epochs = list(range(1, cfg["epochs"] + 1))

        # Loss row
        ax_loss = axes[0, col]
        ax_loss.plot(epochs, hist["train_loss"], marker="o" if cfg["epochs"] <= 10 else None,
                     linewidth=2, color="#2563eb", label="Train Loss")
        ax_loss.plot(epochs, hist["test_loss"], marker="s" if cfg["epochs"] <= 10 else None,
                     linewidth=2, color="#dc2626", label="Test Loss")
        ax_loss.set_title(cfg["title"], fontsize=11, fontweight="bold")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Cross-Entropy Loss" if col == 0 else "")
        ax_loss.grid(True, linestyle="--", alpha=0.4)
        ax_loss.legend(loc="best")
        ax_loss.set_ylim(bottom=0, top=max(2.5, max(hist["test_loss"]) * 1.1))

        # Accuracy row
        ax_acc = axes[1, col]
        ax_acc.plot(epochs, hist["train_acc"], marker="o" if cfg["epochs"] <= 10 else None,
                    linewidth=2, color="#2563eb", label="Train Acc")
        ax_acc.plot(epochs, hist["test_acc"], marker="s" if cfg["epochs"] <= 10 else None,
                    linewidth=2, color="#16a34a", label="Test Acc")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy (%)" if col == 0 else "")
        ax_acc.grid(True, linestyle="--", alpha=0.4)
        ax_acc.legend(loc="best")
        ax_acc.set_ylim(0, 105)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CURVES_PATH, dpi=150)
    print(f"Saved curves plot to: {CURVES_PATH}")

    # --- Plot 2: Final Saved Models Comparison (Bar Charts) ---
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    fig2.suptitle("Final Saved Models: Train vs Test Comparison", fontsize=14, fontweight="bold")

    labels = [cfg["label"] for cfg in configs]
    x = list(range(len(labels)))
    width = 0.34

    trn_losses = [m[0] for m in saved_metrics]
    tst_losses = [m[2] for m in saved_metrics]
    trn_accs = [m[1] for m in saved_metrics]
    tst_accs = [m[3] for m in saved_metrics]

    # Loss bars
    b1 = ax1.bar([i - width / 2 for i in x], trn_losses, width, label="Train Loss", color="#2563eb")
    b2 = ax1.bar([i + width / 2 for i in x], tst_losses, width, label="Test Loss", color="#dc2626")
    ax1.set_title("Cross-Entropy Loss (lower is better)", fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Loss")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_ylim(0, max(max(trn_losses), max(tst_losses)) * 1.2)
    ax1.legend()
    for bars in (b1, b2):
        ax1.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)

    # Accuracy bars
    b3 = ax2.bar([i - width / 2 for i in x], trn_accs, width, label="Train Acc", color="#2563eb")
    b4 = ax2.bar([i + width / 2 for i in x], tst_accs, width, label="Test Acc", color="#16a34a")
    ax2.set_title("Accuracy % (higher is better)", fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 112)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend()
    for bars in (b3, b4):
        ax2.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig2.savefig(SUMMARY_PATH, dpi=150)
    print(f"Saved summary bar plot to: {SUMMARY_PATH}")

    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
