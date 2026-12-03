"""
Training & Calibration Script for HybridDRCoralNet (`train.py`).
Department of Computer Science and Engineering, Lovely Professional University, Punjab, India.

Supports two workflows using the exact architecture and Ben Graham preprocessing
from `app.py`:
1. Real Clinical Dataset Training (APTOS 2019 / IDRiD / EyePACS on GPU):
       python train.py --csv data/train.csv --img-dir data/train_images \
           --unfreeze-backbones --epochs 15 --batch-size 16 --lr 1e-4 \
           --output checkpoints/hybrid_coral_aptos.pt

2. Fast CPU Synthetic Head-Calibration (for pipeline verification & offline testing):
       python train.py --synthetic-per-class 16 --epochs 40 \
           --output checkpoints/hybrid_coral_synthetic.pt
   NOTE: A synthetic-trained checkpoint only learns synthetic lesion patterns for
   end-to-end testing. Real clinical screening requires training on real labeled
   fundus datasets (APTOS 2019, EyePACS, IDRiD).
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset

import app as app_mod
from app import (
    DEFAULT_THRESHOLDS,
    DEVICE,
    IMG_SIZE,
    NUM_CLASSES,
    HybridDRCoralNet,
    coral_loss,
    expected_score_to_grade,
    preprocess_fundus,
    to_model_tensor,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_qwk(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES
) -> float:
    """Compute Quadratic Weighted Kappa (QWK) in pure NumPy."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    if y_t.size == 0:
        return 0.0

    hist_t = np.bincount(y_t, minlength=num_classes).astype(np.float64)
    hist_p = np.bincount(y_p, minlength=num_classes).astype(np.float64)

    conf = np.zeros((num_classes, num_classes), dtype=np.float64)
    for t, p in zip(y_t, y_p):
        conf[t, p] += 1.0

    idx = np.arange(num_classes, dtype=np.float64)
    weights = ((idx[:, None] - idx[None, :]) ** 2) / float((num_classes - 1) ** 2)
    expected = np.outer(hist_t, hist_p) / float(y_t.size)

    denom = float(np.sum(weights * expected))
    if denom < 1e-12:
        return 0.0
    return float(1.0 - np.sum(weights * conf) / denom)


def generate_varied_synthetic_fundus(
    grade: int, seed: int, size: int = 512
) -> Image.Image:
    """
    Generate diverse synthetic fundus images across Grades 0-4 with varying
    retinal tone, vessel thickness, optic disc shift, and grade-specific lesions
    (including Grade 3 Severe NPDR 4-2-1 hemorrhages/IRMA).
    """
    rng = np.random.default_rng(seed=seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)

    cx, cy = size // 2, size // 2
    radius = int(size * rng.uniform(0.42, 0.46))

    yy, xx = np.ogrid[:size, :size]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    inside = dist <= radius
    falloff = np.clip(1.0 - rng.uniform(0.30, 0.45) * (dist / radius) ** 2, 0.42, 1.0)

    base_r = rng.uniform(170, 205)
    base_g = rng.uniform(74, 100)
    base_b = rng.uniform(36, 58)
    img[inside, 0] = (base_r * falloff[inside]).astype(np.uint8)
    img[inside, 1] = (base_g * falloff[inside]).astype(np.uint8)
    img[inside, 2] = (base_b * falloff[inside]).astype(np.uint8)

    od_x = int(cx - size * rng.uniform(0.18, 0.23))
    od_y = int(cy + rng.uniform(-0.04, 0.04) * size)
    cv2.circle(img, (od_x, od_y), int(size * 0.072), (242, 208, 146), -1)
    cv2.circle(img, (od_x - 3, od_y), int(size * 0.030), (252, 236, 194), -1)

    mac_x = int(cx + size * rng.uniform(0.10, 0.14))
    mac_y = int(cy + rng.uniform(-0.03, 0.03) * size)
    cv2.circle(img, (mac_x, mac_y), int(size * 0.058), (126, 50, 32), -1)

    arcade_pts = [
        [(od_x, od_y), (cx - 20, cy - 110), (cx + 95, cy - 120), (cx + 175, cy - 65)],
        [(od_x, od_y), (cx - 15, cy + 105), (cx + 90, cy + 122), (cx + 170, cy + 68)],
        [(od_x, od_y), (od_x - 55, cy - 85), (od_x - 105, cy - 140)],
        [(od_x, od_y), (od_x - 50, cy + 85), (od_x - 100, cy + 135)],
    ]
    for pts in arcade_pts:
        for i in range(len(pts) - 1):
            cv2.line(img, pts[i], pts[i + 1], (112, 30, 22), thickness=max(2, 4 - i))

    if grade >= 1:
        n_ma = int(rng.integers(7, 12)) if grade == 1 else int(rng.integers(14, 24))
        for _ in range(n_ma):
            ang = rng.uniform(0, 2 * np.pi)
            rr = rng.uniform(0.07 * size, 0.35 * size)
            lx = int(cx + rr * np.cos(ang))
            ly = int(cy + rr * np.sin(ang))
            cv2.circle(img, (lx, ly), int(rng.integers(2, 4)), (92, 14, 16), -1)

    if grade >= 2:
        n_he = {2: 6, 3: 16, 4: 18}.get(grade, 8)
        n_ex = {2: 10, 3: 18, 4: 20}.get(grade, 10)
        for _ in range(n_he):
            ang = rng.uniform(0, 2 * np.pi)
            rr = rng.uniform(0.06 * size, 0.36 * size)
            lx = int(cx + rr * np.cos(ang))
            ly = int(cy + rr * np.sin(ang))
            cv2.ellipse(
                img,
                (lx, ly),
                (int(rng.integers(5, 12)), int(rng.integers(4, 9))),
                float(rng.uniform(0, 180)),
                0,
                360,
                (78, 10, 14),
                -1,
            )
        for _ in range(n_ex):
            lx = int(mac_x + rng.integers(-85, 85))
            ly = int(mac_y + rng.integers(-85, 85))
            cv2.circle(img, (lx, ly), int(rng.integers(2, 5)), (248, 224, 118), -1)

    if grade >= 3:
        # Extensive quadrant hemorrhages & soft exudates (cotton wool spots)
        for _ in range(4):
            lx = int(cx + rng.integers(-110, 110))
            ly = int(cy + rng.integers(-110, 110))
            cv2.ellipse(
                img,
                (lx, ly),
                (int(rng.integers(9, 15)), int(rng.integers(6, 10))),
                float(rng.uniform(0, 180)),
                0,
                360,
                (238, 242, 246),
                -1,
            )

    if grade >= 4:
        # Neovascularization tufts near optic disc + preretinal hemorrhage
        for _ in range(16):
            p1 = (od_x + int(rng.integers(-24, 28)), od_y + int(rng.integers(-28, 28)))
            p2 = (p1[0] + int(rng.integers(-26, 26)), p1[1] + int(rng.integers(-26, 26)))
            cv2.line(img, p1, p2, (168, 22, 28), 2)
        prh_x = int(cx + rng.integers(30, 75))
        prh_y = int(cy + rng.integers(45, 95))
        cv2.ellipse(img, (prh_x, prh_y), (26, 14), float(rng.uniform(-25, 25)), 0, 360, (66, 8, 12), -1)

    img[~inside] = 0
    img = cv2.GaussianBlur(img, (3, 3), 0.7)
    return Image.fromarray(img)


class FundusCSVDataset(Dataset):
    """Dataset loader for APTOS 2019 / IDRiD / EyePACS CSV manifests."""

    def __init__(
        self,
        samples: List[Tuple[str, int]],
        augment: bool = False,
    ) -> None:
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        pil_img = Image.open(path).convert("RGB")
        if self.augment:
            if random.random() < 0.5:
                pil_img = pil_img.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                pil_img = pil_img.transpose(Image.FLIP_TOP_BOTTOM)
            angle = random.uniform(-25.0, 25.0)
            pil_img = pil_img.rotate(angle)
        prep_rgb, _ = preprocess_fundus(pil_img, img_size=IMG_SIZE)
        tensor = to_model_tensor(prep_rgb, torch.device("cpu")).squeeze(0)
        return tensor, label


def resolve_image_path(img_dir: str, id_code: str) -> Optional[str]:
    direct = os.path.join(img_dir, id_code)
    if os.path.isfile(direct):
        return direct
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        candidate = os.path.join(img_dir, f"{id_code}{ext}")
        if os.path.isfile(candidate):
            return candidate
    return None


def load_csv_samples(
    csv_path: str, img_dir: str, image_col: str, label_col: str
) -> List[Tuple[str, int]]:
    samples: List[Tuple[str, int]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = resolve_image_path(img_dir, row[image_col].strip())
            if img_path is not None:
                samples.append((img_path, int(row[label_col])))
    if not samples:
        raise FileNotFoundError(
            f"No matching images found from `{csv_path}` inside `{img_dir}`."
        )
    return samples


def stratified_split(
    samples: List[Tuple[str, int]], val_frac: float = 0.2, seed: int = 42
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    rng = random.Random(seed)
    by_cls: dict[int, List[Tuple[str, int]]] = {c: [] for c in range(NUM_CLASSES)}
    for item in samples:
        by_cls.setdefault(item[1], []).append(item)

    train_items, val_items = [], []
    for _, items in by_cls.items():
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_frac))) if len(items) > 1 else 0
        val_items.extend(items[:n_val])
        train_items.extend(items[n_val:])
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


@torch.no_grad()
def extract_backbone_embeddings(
    model: HybridDRCoralNet, tensors: torch.Tensor, batch_size: int = 1
) -> torch.Tensor:
    """Cache `[cnn_vec, vit_vec]` embeddings for rapid frozen-backbone head training."""
    model.eval()
    feats: List[torch.Tensor] = []
    total = tensors.size(0)
    for start in range(0, total, batch_size):
        xb = tensors[start : start + batch_size].to(DEVICE)
        cnn_map = model.cnn(xb)[-1]
        cnn_vec = cnn_map.mean(dim=(-2, -1))
        vit_vec = model.vit(xb)
        feats.append(torch.cat([cnn_vec, vit_vec], dim=1).cpu())
        done = min(start + batch_size, total)
        if done % 5 == 0 or done == total:
            print(f"  extracted {done}/{total} embeddings")
    return torch.cat(feats, dim=0)


def evaluate_predictions(
    logits: torch.Tensor, targets: torch.Tensor
) -> Tuple[float, float, float]:
    loss = float(coral_loss(logits, targets).item())
    probs = torch.sigmoid(logits)
    scores = probs.sum(dim=1).detach().cpu().numpy()
    preds = np.array([expected_score_to_grade(float(s), DEFAULT_THRESHOLDS) for s in scores])
    y_true = targets.detach().cpu().numpy()
    acc = float(np.mean(preds == y_true))
    qwk = compute_qwk(y_true, preds, num_classes=NUM_CLASSES)
    return loss, acc, qwk


def train_frozen_head(
    model: HybridDRCoralNet,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    epochs: int,
    lr: float,
    output_path: str,
    source_tag: str,
) -> None:
    """Fast CPU/GPU training of `fusion` + `coral_head` over cached backbone features."""
    t0 = time.perf_counter()
    print(f"[INFO] Extracting backbone embeddings for {train_x.size(0)} train / {val_x.size(0)} val images...")
    train_emb = extract_backbone_embeddings(model, train_x)
    val_emb = extract_backbone_embeddings(model, val_x)
    print(f"[INFO] Feature extraction finished in {time.perf_counter() - t0:.2f}s")

    head_params = list(model.fusion.parameters()) + list(model.coral_head.parameters())
    optimizer = torch.optim.AdamW(head_params, lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    loader = DataLoader(TensorDataset(train_emb, train_y), batch_size=16, shuffle=True)
    best_qwk = -1.0
    best_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.fusion.train()
        model.coral_head.train()
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model.coral_head(model.fusion(xb))
            loss = coral_loss(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model.coral_head(model.fusion(val_emb.to(DEVICE)))
            val_loss, val_acc, val_qwk = evaluate_predictions(val_logits, val_y.to(DEVICE))

        if (val_qwk > best_qwk) or (abs(val_qwk - best_qwk) < 1e-6 and val_loss < best_loss):
            best_qwk = val_qwk
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | val_loss={val_loss:.4f} | "
                f"val_acc={val_acc:.3f} | val_qwk={val_qwk:.3f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "val_qwk": best_qwk,
            "val_loss": best_loss,
            "source": source_tag,
        },
        output_path,
    )
    print(f"[INFO] Saved checkpoint to `{output_path}` (best val_qwk={best_qwk:.4f}, val_loss={best_loss:.4f})")


def train_full_end_to_end(
    model: HybridDRCoralNet,
    train_ds: Dataset,
    val_ds: Dataset,
    epochs: int,
    batch_size: int,
    lr: float,
    output_path: str,
    source_tag: str,
) -> None:
    """Full end-to-end fine-tuning of ConvNeXt + Swin + CORAL head (recommended on GPU)."""
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_qwk = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = coral_loss(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        all_logits, all_targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                all_logits.append(model(xb.to(DEVICE)).cpu())
                all_targets.append(yb)
        val_loss, val_acc, val_qwk = evaluate_predictions(
            torch.cat(all_logits), torch.cat(all_targets)
        )
        print(
            f"Epoch {epoch:03d}/{epochs:03d} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.3f} | val_qwk={val_qwk:.3f}"
        )
        if val_qwk > best_qwk:
            best_qwk = val_qwk
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            torch.save(
                {"state_dict": model.state_dict(), "val_qwk": best_qwk, "source": source_tag},
                output_path,
            )


def build_synthetic_tensors(
    per_class_train: int, per_class_val: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    train_x, train_y, val_x, val_y = [], [], [], []
    seed_counter = 2000
    for grade in range(NUM_CLASSES):
        for _ in range(per_class_train):
            seed_counter += 1
            pil_img = generate_varied_synthetic_fundus(grade, seed=seed_counter)
            prep, _ = preprocess_fundus(pil_img, img_size=IMG_SIZE)
            train_x.append(to_model_tensor(prep, torch.device("cpu")).squeeze(0))
            train_y.append(grade)
        for _ in range(per_class_val):
            seed_counter += 1
            pil_img = generate_varied_synthetic_fundus(grade, seed=seed_counter)
            prep, _ = preprocess_fundus(pil_img, img_size=IMG_SIZE)
            val_x.append(to_model_tensor(prep, torch.device("cpu")).squeeze(0))
            val_y.append(grade)

    return (
        torch.stack(train_x),
        torch.tensor(train_y, dtype=torch.long),
        torch.stack(val_x),
        torch.tensor(val_y, dtype=torch.long),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HybridDRCoralNet (DR Capstone)")
    parser.add_argument("--csv", type=str, default=None, help="Dataset CSV manifest")
    parser.add_argument("--img-dir", type=str, default=None, help="Directory with fundus images")
    parser.add_argument("--image-col", type=str, default="id_code")
    parser.add_argument("--label-col", type=str, default="diagnosis")
    parser.add_argument("--synthetic-per-class", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--unfreeze-backbones", action="store_true")
    parser.add_argument("--output", type=str, default="checkpoints/hybrid_coral_dr.pt")
    args = parser.parse_args()

    set_seed(42)
    model = app_mod.MODEL.to(DEVICE)

    if args.csv and args.img_dir:
        samples = load_csv_samples(args.csv, args.img_dir, args.image_col, args.label_col)
        train_items, val_items = stratified_split(samples, val_frac=0.2)
        if args.unfreeze_backbones:
            train_ds = FundusCSVDataset(train_items, augment=True)
            val_ds = FundusCSVDataset(val_items, augment=False)
            train_full_end_to_end(
                model, train_ds, val_ds, args.epochs, args.batch_size, args.lr, args.output, "real_csv_finetune"
            )
            return
        train_ds = FundusCSVDataset(train_items, augment=False)
        val_ds = FundusCSVDataset(val_items, augment=False)
        train_x = torch.stack([train_ds[i][0] for i in range(len(train_ds))])
        train_y = torch.tensor([train_ds[i][1] for i in range(len(train_ds))], dtype=torch.long)
        val_x = torch.stack([val_ds[i][0] for i in range(len(val_ds))])
        val_y = torch.tensor([val_ds[i][1] for i in range(len(val_ds))], dtype=torch.long)
        train_frozen_head(
            model, train_x, train_y, val_x, val_y, args.epochs, args.lr, args.output, "real_csv_head"
        )
    else:
        print(
            f"[INFO] No --csv/--img-dir provided; generating {args.synthetic_per_class} train "
            f"+ 2 val synthetic fundus images per ICDR grade (0-4)..."
        )
        train_x, train_y, val_x, val_y = build_synthetic_tensors(
            per_class_train=args.synthetic_per_class, per_class_val=2
        )
        train_frozen_head(
            model, train_x, train_y, val_x, val_y, args.epochs, args.lr, args.output, "synthetic_head_calibration"
        )


if __name__ == "__main__":
    main()
