"""
Plant Disease Detection — Level 2 (Intermediate)
Topic   : Transfer Learning -> fine-tune a pretrained CNN (ResNet18)
Dataset note:
  No internet access to image hosts in this sandbox, so this ships with a
  SYNTHETIC leaf generator (healthy = uniform green blob, diseased = green
  blob with brown/yellow lesion spots) so the pipeline runs end-to-end.
  Drop real images into data/train/{healthy,diseased} and data/val/{healthy,diseased}
  (ImageFolder layout, e.g. from the real PlantVillage dataset) to use real data —
  auto-detected, no code changes needed.

Pipeline: (real or synthetic) data -> pretrained ResNet18 backbone (frozen) +
          new classifier head -> fine-tune head -> evaluate
Run     : python main.py
"""
import os
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms

torch.manual_seed(42)
np.random.seed(42)

IMG_SIZE = 128
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")


def has_real_data():
    train_dir = os.path.join(DATA_DIR, "train")
    if not os.path.isdir(train_dir):
        return False
    for c in os.listdir(train_dir):
        cdir = os.path.join(train_dir, c)
        if os.path.isdir(cdir) and any(f.lower().endswith(IMG_EXTS) for f in os.listdir(cdir)):
            return True
    return False


def make_leaf_image(kind: str) -> np.ndarray:
    img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    base_green = np.array([0.25, 0.55, 0.2]) + np.random.normal(0, 0.03, 3)
    img[:] = base_green
    img += np.random.normal(0, 0.02, img.shape)   # leaf texture noise

    if kind == "diseased":
        n_spots = np.random.randint(4, 10)
        yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
        for _ in range(n_spots):
            cx, cy = np.random.randint(10, IMG_SIZE - 10, 2)
            r = np.random.randint(3, 9)
            mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < r ** 2
            spot_color = np.array([0.55, 0.35, 0.1]) + np.random.normal(0, 0.05, 3)  # brown lesion
            img[mask] = spot_color
    return np.clip(img, 0, 1)


class SyntheticLeafDataset(Dataset):
    def __init__(self, n_per_class=250, transform=None):
        self.samples = [(k, l) for k, l in [("healthy", 0), ("diseased", 1)] for _ in range(n_per_class)]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        kind, label = self.samples[idx]
        img = Image.fromarray((make_leaf_image(kind) * 255).astype(np.uint8))
        if self.transform:
            img = self.transform(img)
        return img, label


def build_model(num_classes=2):
    try:
        weights = models.ResNet18_Weights.DEFAULT
        backbone = models.resnet18(weights=weights)
        print("Loaded ImageNet-pretrained ResNet18 weights (real transfer learning).")
    except Exception as e:
        print(f"[Could not download pretrained weights ({e}) -> using random init backbone. "
              f"On a machine with internet access this will download real ImageNet weights.]")
        backbone = models.resnet18(weights=None)

    for param in backbone.parameters():          # freeze the backbone
        param.requires_grad = False
    backbone.fc = nn.Sequential(                  # new trainable head
        nn.Linear(backbone.fc.in_features, 64),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(64, num_classes),
    )
    return backbone


def build_datasets():
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(), normalize,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(), normalize,
    ])

    if has_real_data():
        print("Real image data detected -> using it.")
        train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_tf)
        val_dir = os.path.join(DATA_DIR, "val")
        val_ds = datasets.ImageFolder(val_dir, transform=eval_tf) if os.path.isdir(val_dir) else train_ds
    else:
        print("No real images found -> using synthetic healthy/diseased leaf generator (demo mode).")
        train_ds = SyntheticLeafDataset(n_per_class=250, transform=train_tf)
        val_ds = SyntheticLeafDataset(n_per_class=50, transform=eval_tf)
    return train_ds, val_ds


def main():
    train_ds, val_ds = build_datasets()
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)

    model = build_model()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    epochs = 6
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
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
    torch.save(model.state_dict(), "output/plant_disease_model.pt")
    print("Saved -> output/plant_disease_model.pt")


if __name__ == "__main__":
    main()
