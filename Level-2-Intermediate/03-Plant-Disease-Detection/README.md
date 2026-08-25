# 🌿 Plant Disease Detection

**Level:** 🟡 Intermediate | **Topic:** Transfer Learning | **Roadmap section:** 6. CNN / Computer Vision → Transfer Learning

## What it does
Fine-tunes a pretrained **ResNet18** (ImageNet backbone frozen, new classifier
head trained) to tell healthy vs diseased leaves apart. No internet access to
image hosts in this sandbox, so it ships with a synthetic leaf generator
(healthy = uniform green, diseased = green with brown lesion spots) — the
transfer-learning pipeline itself is real.

> Note: `ResNet18_Weights.DEFAULT` downloads from `download.pytorch.org`. If
> that's blocked in your environment it falls back to a randomly-initialized
> backbone automatically (you'll see a `[Could not download...]` message) —
> on a normal machine with internet access it downloads real ImageNet weights.

## Use your own real images
Drop images into (standard `ImageFolder` layout):
```
data/train/healthy/*.jpg   data/train/diseased/*.jpg
data/val/healthy/*.jpg     data/val/diseased/*.jpg
```
Auto-detected — no code changes needed. Works great with the real
PlantVillage dataset.

## Concepts practiced
- Transfer learning: freeze backbone, train only a new head
- ImageNet normalization stats
- Data augmentation for small datasets

## How to run
```bash
pip install -r requirements.txt
python main.py
```

## Next steps to extend it
- Unfreeze the last few ResNet layers and fine-tune with a low LR
- Add Grad-CAM to visualize which leaf regions triggered a "diseased" call
- Extend to multi-class (specific disease types, not just healthy/diseased)
