
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

torch.manual_seed(42)
np.random.seed(42)

IMG_SIZE = 64
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


IMG_EXTS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")


def has_real_data():
    train_dir = os.path.join(DATA_DIR, "train")
    if not os.path.isdir(train_dir):
        return False
    classes = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    for c in classes:
        files = os.listdir(os.path.join(train_dir, c))
        if any(f.lower().endswith(IMG_EXTS) for f in files):
            return True
    return False


def make_blob_image(kind: str) -> np.ndarray:
    """Procedurally draw a cat-like (round, high-freq) or dog-like (elongated, low-freq)
    blob so a CNN has real, learnable (if synthetic) visual structure to classify."""
    img = np.random.normal(0.5, 0.08, (IMG_SIZE, IMG_SIZE, 3)).astype(np.float32)
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    cx, cy = IMG_SIZE / 2 + np.random.randint(-6, 6), IMG_SIZE / 2 + np.random.randint(-6, 6)
    if kind == "cat":
        r = 16 + np.random.randint(-2, 2)
        mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < r ** 2
        color = np.array([0.85, 0.6, 0.3])           # warm tone
        texture = 0.15 * np.sin(xx / 2.0) * np.cos(yy / 2.0)  # fine texture -> whiskers-ish
    else:  # dog
        a, b = 22 + np.random.randint(-2, 2), 13 + np.random.randint(-2, 2)
        mask = (((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2) < 1  # elongated ellipse
        color = np.array([0.5, 0.35, 0.2])            # brown tone
        texture = 0.15 * np.sin(xx / 6.0)              # coarser texture
    for c in range(3):
        img[..., c][mask] = color[c] + texture[mask]
    img = np.clip(img, 0, 1)
    return img


class SyntheticPetDataset(Dataset):
    def __init__(self, n_per_class=300, transform=None):
        self.samples = []
        for kind, label in [("cat", 0), ("dog", 1)]:
            for _ in range(n_per_class):
                self.samples.append((kind, label))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        kind, label = self.samples[idx]
        img = (make_blob_image(kind) * 255).astype(np.uint8)
        img = Image.fromarray(img)
        if self.transform:
            img = self.transform(img)
        return img, label


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 64->32
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32->16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16->8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_datasets():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    if has_real_data():
        print("Real image data detected in data/train -> using it.")
        train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_tf)
        val_dir = os.path.join(DATA_DIR, "val")
        val_ds = datasets.ImageFolder(val_dir, transform=eval_tf) if has_real_data() and os.path.isdir(val_dir) else train_ds
    else:
        print("No real images found -> using synthetic cat/dog-like blob generator (demo mode).")
        train_ds = SyntheticPetDataset(n_per_class=300, transform=train_tf)
        val_ds = SyntheticPetDataset(n_per_class=60, transform=eval_tf)
    return train_ds, val_ds


def main():
    train_ds, val_ds = build_datasets()
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)

    model = SmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    epochs = 8
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        print(f"Epoch {epoch}/{epochs}  loss={total_loss/len(train_ds):.4f}")

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in val_loader:
            preds = model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    print(f"\nValidation accuracy: {correct/total:.4f}")

    os.makedirs("output", exist_ok=True)
    torch.save(model.state_dict(), "output/cats_dogs_cnn.pt")
    print("Saved -> output/cats_dogs_cnn.pt")


if __name__ == "__main__":
    main()
