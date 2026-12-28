"""Underfitting example on MNIST (High Bias).

Strategy:
- Tiny model capacity (only 4 hidden neurons, no convolution)
- Very few epochs with a small learning rate
Expected result:
- Both training accuracy and test accuracy remain LOW, with HIGH loss.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "cnn_data")
MODEL_PATH = os.path.join(BASE_DIR, "underfitting_model.pt")


class UnderfitNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Deliberately tiny bottleneck: 784 pixels squeezed into 4 neurons
        self.fc1 = nn.Linear(28 * 28, 4)
        self.fc2 = nn.Linear(4, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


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

    train_data = Subset(train_full, range(5000))
    test_data = Subset(test_full, range(2000))

    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=128, shuffle=False)

    model = UnderfitNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    epochs = 3
    print("=== UNDERFITTING MODEL (Tiny MLP, 3 epochs, SGD lr=0.01) ===")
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
