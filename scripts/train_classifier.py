"""Train ResNet18 and select the best checkpoint using validation accuracy."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.classifier import build_resnet18, MEAN, STD

class ManifestDataset(Dataset):
    def __init__(self, root, rows, class_to_idx, training=False):
        self.root, self.rows, self.class_to_idx = root, rows, class_to_idx
        ops = [transforms.Resize((224, 224))]
        if training:
            ops.append(transforms.RandomHorizontalFlip())
        ops += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
        self.transform = transforms.Compose(ops)
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(self.root / row["filepath"]) as image:
            x = self.transform(image.convert("RGB"))
        return x, self.class_to_idx[row["label"]]

def read_split(path, split):
    with path.open(newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("outputs/data_manifest.csv"))
    p.add_argument("--output", type=Path, default=Path("outputs/resnet18_best.pt"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no-pretrained", action="store_true")
    a = p.parse_args()
    if a.epochs < 1 or a.batch_size < 1:
        p.error("epochs and batch-size must be positive")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    train, val = read_split(a.manifest, "train"), read_split(a.manifest, "validation")
    if not train or not val:
        raise ValueError("Manifest must contain train and validation rows")
    classes = sorted({r["label"] for r in train})
    if {r["label"] for r in val} != set(classes):
        raise ValueError("Train/validation classes do not match")
    mapping = {name: i for i, name in enumerate(classes)}
    train_loader = DataLoader(ManifestDataset(a.data_root, train, mapping, True),
                              batch_size=a.batch_size, shuffle=True, num_workers=a.workers)
    val_loader = DataLoader(ManifestDataset(a.data_root, val, mapping),
                            batch_size=a.batch_size, shuffle=False, num_workers=a.workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_resnet18(len(classes), not a.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.learning_rate)
    loss_fn = torch.nn.CrossEntropyLoss()
    best, history = -1.0, []
    for epoch in range(1, a.epochs + 1):
        model.train(); total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward(); optimizer.step()
            total_loss += loss.item() * y.size(0)
        model.eval(); truth, pred = [], []
        with torch.inference_mode():
            for x, y in val_loader:
                pred.extend(model(x.to(device)).argmax(1).cpu().tolist())
                truth.extend(y.tolist())
        acc = float(accuracy_score(truth, pred))
        row = {"epoch": epoch, "train_loss": total_loss / len(train),
               "val_accuracy": acc, "val_macro_f1": float(f1_score(truth, pred, average="macro"))}
        history.append(row); print(json.dumps(row))
        if acc > best:
            best = acc; a.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state_dict": model.state_dict(), "class_names": classes,
                        "image_size": 224, "normalization": {"mean": list(MEAN), "std": list(STD)},
                        "seed": a.seed, "best_validation_accuracy": best,
                        "architecture": "resnet18"}, a.output)
    a.output.with_name("training_history.json").write_text(json.dumps(history, indent=2))
    print(f"Best checkpoint: {a.output}")

if __name__ == "__main__":
    main()
