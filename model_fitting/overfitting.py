"""Overfitting example on MNIST (High Variance).

Strategy:
- Large, unregularized MLP (no dropout, no weight decay)
- Very small training subset (200 images) trained for 60 epochs
Expected result:
- Training accuracy hits ~100% with loss near 0,
  while test accuracy is much lower and test loss climbs higher.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "cnn_data")
MODEL_PATH = os.path.join(BASE_DIR, "overfitting_model.pt")


class OverfitNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Deliberately huge capacity for only 200 training images, with no regularization
        self.fc1 = nn.Linear(28 * 28, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, (correct / total) * 100


def main():
    torch.manual_seed(41)
    transform = transforms.ToTensor()

    train_full = datasets.MNIST(root=DATA_DIR, train=True, download=False, transform=transform)
    test_full = datasets.MNIST(root=DATA_DIR, train=False, download=False, transform=transform)

    train_data = Subset(train_full, range(200))
    test_data = Subset(test_full, range(2000))

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=128, shuffle=False)

    model = OverfitNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    epochs = 60
    print("=== OVERFITTING MODEL (Huge unregularized MLP, 200 samples, 60 epochs) ===")
    for epoch in range(1, epochs + 1):
        model.train()
        trn_loss_sum = 0.0
        trn_corr = 0
        trn_total = 0
        for images, labels in train_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            trn_loss_sum += loss.item() * labels.size(0)
            trn_corr += (outputs.argmax(dim=1) == labels).sum().item()
            trn_total += labels.size(0)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            trn_loss = trn_loss_sum / trn_total
            trn_acc = (trn_corr / trn_total) * 100
            tst_loss, tst_acc = evaluate(model, test_loader, criterion)
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"Train Loss: {trn_loss:.4f}, Train Acc: {trn_acc:.2f}% | "
                f"Test Loss: {tst_loss:.4f}, Test Acc: {tst_acc:.2f}%"
            )

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
