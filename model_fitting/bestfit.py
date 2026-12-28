"""Best-fit example on MNIST (Balanced Bias & Variance).

Strategy:
- Well-sized CNN with Dropout and weight decay (L2 regularization)
- Enough training data (10,000 samples) and appropriate number of epochs (8)
Expected result:
- Both training accuracy and test accuracy are HIGH with a SMALL gap.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "cnn_data")
MODEL_PATH = os.path.join(BASE_DIR, "bestfit_model.pt")


class BestFitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(16 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)  # 28x28 -> 14x14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)  # 14x14 -> 7x7
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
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

    train_data = Subset(train_full, range(10000))
    test_data = Subset(test_full, range(2000))

    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=128, shuffle=False)

    model = BestFitCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    epochs = 8
    print("=== BEST-FIT MODEL (Regularized CNN, 10k samples, 8 epochs) ===")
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
