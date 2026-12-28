import os
import time
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# 1. Local extracted dataset path on D: drive
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "fsoco_data", "data")
CONFIG_PATH = os.path.join(DATA_DIR, "config.yaml")
MODEL_PATH = os.path.join(BASE_DIR, "cones_cnn.pt")

print("Using local dataset at:", DATA_DIR)


def load_class_names(config_path):
    """Parse class names from YOLO config.yaml without requiring PyYAML."""
    names = {}
    in_names = False
    with open(config_path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line == "names:":
                in_names = True
                continue
            if in_names:
                if ":" not in line or not raw_line[:1].isspace():
                    break
                key, val = line.split(":", 1)
                if key.strip().isdigit():
                    names[int(key.strip())] = val.strip().strip("'\"")
    return [names[i] for i in sorted(names)]


class FSOCOCropDataset(Dataset):
    """Loads each YOLO image once and returns all cropped cone boxes + class IDs."""

    def __init__(self, split_dir, transform=None):
        self.img_dir = os.path.join(split_dir, "images")
        self.lbl_dir = os.path.join(split_dir, "labels")
        self.transform = transform

        img_by_stem = {
            os.path.splitext(f)[0]: os.path.join(self.img_dir, f)
            for f in os.listdir(self.img_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        }

        # Keep only images that have at least one valid label file
        self.samples = []
        for lf in sorted(os.listdir(self.lbl_dir)):
            if not lf.endswith(".txt"):
                continue
            stem = os.path.splitext(lf)[0]
            img_path = img_by_stem.get(stem)
            if img_path is None:
                continue
            lbl_path = os.path.join(self.lbl_dir, lf)
            if os.path.getsize(lbl_path) > 0:
                self.samples.append((img_path, lbl_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, lbl_path = self.samples[idx]
        crops = []
        labels = []

        with Image.open(img_path) as img:
            img = img.convert("RGB")
            img_w, img_h = img.size

            with open(lbl_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    class_id = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:])

                    # Convert normalized YOLO center box (cx, cy, w, h) to pixel box
                    x1 = max(0, int((cx - bw / 2) * img_w))
                    y1 = max(0, int((cy - bh / 2) * img_h))
                    x2 = min(img_w, int((cx + bw / 2) * img_w))
                    y2 = min(img_h, int((cy + bh / 2) * img_h))

                    if x2 <= x1 or y2 <= y1:
                        continue

                    crop = img.crop((x1, y1, x2, y2))
                    if self.transform is not None:
                        crop = self.transform(crop)
                    crops.append(crop)
                    labels.append(class_id)

        if not crops:
            return torch.empty((0, 3, 64, 64)), torch.empty((0,), dtype=torch.long)

        return torch.stack(crops), torch.tensor(labels, dtype=torch.long)


def collate_crops(batch):
    """Flatten per-image cone crop tensors into a single mini-batch."""
    images = [imgs for imgs, _ in batch if imgs.shape[0] > 0]
    labels = [lbls for _, lbls in batch if lbls.shape[0] > 0]
    if not images:
        return torch.empty((0, 3, 64, 64)), torch.empty((0,), dtype=torch.long)
    return torch.cat(images, dim=0), torch.cat(labels, dim=0)


# 4. CNN Model (3 channels for RGB, 64x64 input)
class ConvolutionalNetwork(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 3, 1)
        self.conv2 = nn.Conv2d(6, 16, 3, 1)

        # Math for 64x64 input:
        # 64 -> conv1(3) -> 62 -> pool(2) -> 31
        # 31 -> conv2(3) -> 29 -> pool(2) -> 14
        self.fc1 = nn.Linear(14 * 14 * 16, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, X):
        X = F.relu(self.conv1(X))
        X = F.max_pool2d(X, 2, 2)
        X = F.relu(self.conv2(X))
        X = F.max_pool2d(X, 2, 2)

        X = X.view(-1, 16 * 14 * 14)

        X = F.relu(self.fc1(X))
        X = F.relu(self.fc2(X))
        # Return raw logits; nn.CrossEntropyLoss applies log_softmax internally
        return self.fc3(X)


def main():
    class_names = load_class_names(CONFIG_PATH)
    num_classes = len(class_names)
    print(f"Loaded {num_classes} classes from config.yaml: {class_names}")

    # 2. Transforms (Resize ensures all cropped cones match the CNN input size)
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])

    # 3. Use existing train/ and val/ splits from the YOLO dataset
    train_data = FSOCOCropDataset(os.path.join(DATA_DIR, "train"), transform=transform)
    test_data = FSOCOCropDataset(os.path.join(DATA_DIR, "val"), transform=transform)
    print(f"Train images: {len(train_data)} | Val images: {len(test_data)}")

    # Each item is one full image expanded into all its cone crops (~19 cones/image avg)
    train_loader = DataLoader(train_data, batch_size=4, shuffle=True, collate_fn=collate_crops)
    test_loader = DataLoader(test_data, batch_size=4, shuffle=False, collate_fn=collate_crops)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training on device:", device)

    torch.manual_seed(41)
    model = ConvolutionalNetwork(num_classes=num_classes).to(device)
    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    start_time = time.time()
    epochs = 5
    train_losses = []
    test_losses = []
    train_correct = []
    test_correct = []

    for i in range(epochs):
        trn_corr = 0
        trn_total = 0
        trn_loss_sum = 0.0

        # Train
        model.train()
        for b, (X_train, y_train) in enumerate(train_loader, 1):
            if X_train.shape[0] == 0:
                continue
            X_train, y_train = X_train.to(device), y_train.to(device)

            y_pred = model(X_train)
            loss = criterion(y_pred, y_train)

            predicted = torch.max(y_pred.data, 1)[1]
            trn_corr += (predicted == y_train).sum().item()
            trn_total += y_train.size(0)
            trn_loss_sum += loss.item() * y_train.size(0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if b % 200 == 0:
                print(
                    f"Epoch: {i}  ImageBatch: {b}/{len(train_loader)}  "
                    f"Crops: {trn_total}  Loss: {loss.item():.4f}"
                )

        avg_train_loss = trn_loss_sum / max(trn_total, 1)
        train_losses.append(avg_train_loss)
        train_correct.append(trn_corr)

        # Evaluate
        tst_corr = 0
        tst_total = 0
        tst_loss_sum = 0.0
        model.eval()
        with torch.no_grad():
            for X_test, y_test in test_loader:
                if X_test.shape[0] == 0:
                    continue
                X_test, y_test = X_test.to(device), y_test.to(device)

                y_val = model(X_test)
                loss = criterion(y_val, y_test)
                predicted = torch.max(y_val.data, 1)[1]
                tst_corr += (predicted == y_test).sum().item()
                tst_total += y_test.size(0)
                tst_loss_sum += loss.item() * y_test.size(0)

        avg_test_loss = tst_loss_sum / max(tst_total, 1)
        test_losses.append(avg_test_loss)
        test_correct.append(tst_corr)
        val_acc = tst_corr / max(tst_total, 1) * 100
        print(
            f"--- Epoch {i} Complete | Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_test_loss:.4f} | Val Accuracy: {val_acc:.2f}% ({tst_corr}/{tst_total} cones) ---"
        )

    total = time.time() - start_time
    print(f"Training Took: {total / 60:.2f} minutes!")

    torch.save(model.state_dict(), MODEL_PATH)
    print("Saved model weights to:", MODEL_PATH)


if __name__ == "__main__":
    main()
