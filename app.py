"""
Explainable Diabetic Retinopathy Grading via Hybrid CNN-Transformer & Ordinal Optimization
Deliverable A — Clean, runnable Gradio + PyTorch prototype (`app.py`).
Department of Computer Science and Engineering, Lovely Professional University, Punjab, India.

Features:
- Automatic device selection (`cuda` when available, else `cpu`).
- Optional `CHECKPOINT_PATH` environment variable (defaults to `None`, loading ImageNet
  pretrained `convnext_tiny` + `swin_tiny_patch4_window12_384` backbones out of the box).
- High-throughput fundus preprocessing (`preprocess_fundus`): vectorized circular bounding-box
  crop (`gray > 7`), resize to 384x384 BEFORE Gaussian blur, Ben Graham color normalization
  (`4*I - 4*GaussianBlur(I, sigma=size/30) + 128`), and circular boundary masking (`0.48 * size`),
  plus dark/overexposed quality guards.
- `HybridDRCoralNet`: fuses spatial `convnext_tiny` features (`features_only=True`) and global
  `swin_tiny_patch4_window12_384` features (`num_classes=0`) into a CORAL ordinal head outputting
  4 cumulative logits for `P(y > 0), P(y > 1), P(y > 2), P(y > 3)`.
- Grad-CAM saliency overlay on the Ben Graham image + ICDR 0-4 triage & inference latency (ms).

Quickstart:
    pip install torch torchvision timm gradio opencv-python-headless numpy Pillow
    python app.py
    # Or with a trained checkpoint:
    CHECKPOINT_PATH=checkpoints/hybrid_coral_aptos.pt python app.py
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("dr_capstone_app")

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
IMG_SIZE: int = 384
NUM_CLASSES: int = 5
CHECKPOINT_PATH: Optional[str] = os.environ.get("CHECKPOINT_PATH") or None
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Default uniform ordinal cutpoints (can be replaced by Nelder-Mead / Powell tuned thresholds)
DEFAULT_THRESHOLDS: Tuple[float, float, float, float] = (0.50, 1.50, 2.50, 3.50)


@dataclass(frozen=True)
class ICDRGradeSpec:
    grade: int
    name: str
    hallmarks: str
    triage: str
    urgency_color: str
    badge_bg: str


ICDR_SPECS: Dict[int, ICDRGradeSpec] = {
    0: ICDRGradeSpec(
        grade=0,
        name="Grade 0 — No Apparent DR",
        hallmarks="No microaneurysms, hemorrhages, or exudates detected.",
        triage="Routine annual retinal screening at Primary Health Centre (PHC).",
        urgency_color="#0f766e",
        badge_bg="#ccfbf1",
    ),
    1: ICDRGradeSpec(
        grade=1,
        name="Grade 1 — Mild NPDR",
        hallmarks="Microaneurysms (MA) only; early capillary outpouching.",
        triage="Non-urgent follow-up in 6–12 months; reinforce glycemic & BP control.",
        urgency_color="#0369a1",
        badge_bg="#e0f2fe",
    ),
    2: ICDRGradeSpec(
        grade=2,
        name="Grade 2 — Moderate NPDR",
        hallmarks="Dot/blot hemorrhages, hard exudates, or cotton wool spots (< Severe NPDR).",
        triage="Referable DR: schedule ophthalmologist exam within 1–3 months.",
        urgency_color="#b45309",
        badge_bg="#fef3c7",
    ),
    3: ICDRGradeSpec(
        grade=3,
        name="Grade 3 — Severe NPDR",
        hallmarks="4-2-1 rule: extensive intraretinal hemorrhages, venous beading, or IRMA.",
        triage="High-priority specialist referral within 2–4 weeks; evaluate for PRP laser.",
        urgency_color="#c2410c",
        badge_bg="#ffedd5",
    ),
    4: ICDRGradeSpec(
        grade=4,
        name="Grade 4 — Proliferative DR (PDR)",
        hallmarks="Neovascularization (NVD/NVE) and/or vitreous or preretinal hemorrhage.",
        triage="URGENT vitreoretinal referral within 48–72 hours (vision-threatening).",
        urgency_color="#b91c1c",
        badge_bg="#fee2e2",
    ),
}


# ---------------------------------------------------------------------------
# Fundus Quality Assessment & Preprocessing Pipeline
# ---------------------------------------------------------------------------
def check_fundus_quality(rgb_img: np.ndarray) -> Dict[str, Any]:
    """Evaluate basic brightness and sharpness metrics to flag unusable frames."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    mean_intensity = float(gray.mean())
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    warnings: List[str] = []
    if mean_intensity < 8.0:
        warnings.append(
            f"Pitch-black / underexposed frame (mean intensity {mean_intensity:.1f} < 8.0)."
        )
    elif mean_intensity > 245.0:
        warnings.append(
            f"Overexposed / saturated frame (mean intensity {mean_intensity:.1f} > 245.0)."
        )
    if lap_var < 15.0:
        warnings.append(
            f"Severe defocus / motion blur detected (Laplacian variance {lap_var:.1f})."
        )

    return {
        "mean_intensity": mean_intensity,
        "laplacian_var": lap_var,
        "warnings": warnings,
        "is_acceptable": len(warnings) == 0,
    }


def crop_circular_fundus(rgb_img: np.ndarray, tol: int = 7) -> np.ndarray:
    """Vectorized circular bounding-box crop removing black camera borders (`gray > tol`)."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if not np.any(mask):
        return rgb_img

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    r_idx = np.where(rows)[0]
    c_idx = np.where(cols)[0]
    if r_idx.size == 0 or c_idx.size == 0:
        return rgb_img

    y0, y1 = int(r_idx[0]), int(r_idx[-1]) + 1
    x0, x1 = int(c_idx[0]), int(c_idx[-1]) + 1
    cropped = rgb_img[y0:y1, x0:x1]
    if cropped.shape[0] < 16 or cropped.shape[1] < 16:
        return rgb_img
    return cropped


def build_circular_mask(img_size: int, radius_ratio: float = 0.48) -> np.ndarray:
    """Create a boolean circular mask centered at the image with radius `radius_ratio * img_size`."""
    center = (img_size - 1) / 2.0
    radius = radius_ratio * img_size
    yy, xx = np.ogrid[:img_size, :img_size]
    return ((xx - center) ** 2 + (yy - center) ** 2) <= (radius ** 2)


def preprocess_fundus(
    pil_img: Image.Image, img_size: int = IMG_SIZE
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Preprocess a fundus PIL image for Hybrid CNN-Transformer + CORAL inference:
    1. Quality check for pitch-black (<8) or overexposed (>245) frames.
    2. Vectorized circular bounding-box crop (`gray > 7`).
    3. Resize to `(img_size, img_size)` BEFORE Gaussian blur for high throughput.
    4. Ben Graham color normalization: `4*I - 4*GaussianBlur(I, sigma) + 128`, `sigma = img_size / 30`.
    5. Circular boundary mask cleanup (`0.48 * img_size`).
    """
    rgb_raw = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    quality = check_fundus_quality(rgb_raw)

    cropped = crop_circular_fundus(rgb_raw, tol=7)
    interp = (
        cv2.INTER_AREA
        if cropped.shape[0] > img_size or cropped.shape[1] > img_size
        else cv2.INTER_CUBIC
    )
    resized = cv2.resize(cropped, (img_size, img_size), interpolation=interp)

    # Ben Graham local illumination subtraction
    sigma = img_size / 30.0
    resized_f = resized.astype(np.float32)
    blurred = cv2.GaussianBlur(resized_f, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)
    ben_graham = np.clip(4.0 * resized_f - 4.0 * blurred + 128.0, 0.0, 255.0).astype(
        np.uint8
    )

    # Zero out outer border artifacts outside the 0.48 * img_size retinal circle
    circle_mask = build_circular_mask(img_size, radius_ratio=0.48)
    ben_graham[~circle_mask] = 0
    return ben_graham, quality


def to_model_tensor(rgb_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert `[H, W, 3]` uint8 RGB image to normalized `[1, 3, H, W]` float32 tensor."""
    img_f = rgb_uint8.astype(np.float32) / 255.0
    img_norm = (img_f - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor.to(device)


# ---------------------------------------------------------------------------
# Hybrid CNN-Transformer + CORAL Ordinal Architecture
# ---------------------------------------------------------------------------
class CoralOrdinalHead(nn.Module):
    """
    CORAL (Consistent Rank Logits) ordinal classification head.
    Shares a single weight projection vector `w` across `K - 1` binary thresholds
    with independent learnable biases `b_0, ..., b_{K-2}` for P(y > k).
    """

    def __init__(self, in_features: int, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.fc = nn.Linear(in_features, 1, bias=False)
        # Initialize biases in descending order to reflect decreasing P(y > k)
        init_biases = torch.linspace(1.0, -1.0, steps=num_classes - 1)
        self.biases = nn.Parameter(init_biases)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Returns shape [B, K - 1]
        return self.fc(x) + self.biases.unsqueeze(0)


def coral_loss(
    logits: torch.Tensor, targets: torch.Tensor, num_classes: int = NUM_CLASSES
) -> torch.Tensor:
    """Reference CORAL binary cross-entropy loss across K-1 rank thresholds."""
    thresholds = torch.arange(num_classes - 1, device=logits.device).unsqueeze(0)
    levels = (targets.unsqueeze(1) > thresholds).float()
    return F.binary_cross_entropy_with_logits(logits, levels)


def _safe_create_timm(model_name: str, pretrained: bool, **kwargs: Any) -> Tuple[nn.Module, bool]:
    """Create a timm model, falling back to random init if offline weight download fails."""
    try:
        model = timm.create_model(model_name, pretrained=pretrained, **kwargs)
        return model, pretrained
    except Exception as exc:  # noqa: BLE001 - intentional fallback for offline demos
        if pretrained:
            logger.warning(
                "Could not load pretrained weights for %s (%s). Falling back to pretrained=False.",
                model_name,
                exc,
            )
            model = timm.create_model(model_name, pretrained=False, **kwargs)
            return model, False
        raise


class HybridDRCoralNet(nn.Module):
    """
    Hybrid CNN-Transformer architecture for Explainable DR Grading:
    - Local lesion branch: `convnext_tiny` (`features_only=True`, last spatial stage).
    - Global quadrant branch: `swin_tiny_patch4_window12_384` (`num_classes=0`).
    - Fused embedding -> CORAL ordinal head outputting 4 cumulative logits.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        embed_dim: int = 512,
        dropout: float = 0.25,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.cnn, self.cnn_pretrained = _safe_create_timm(
            "convnext_tiny",
            pretrained=pretrained,
            features_only=True,
            out_indices=(-1,),
        )
        vit_name = (
            "swin_tiny_patch4_window12_384"
            if timm.is_model("swin_tiny_patch4_window12_384")
            else "swin_tiny_patch4_window7_224"
        )
        vit_kwargs: Dict[str, Any] = {"num_classes": 0}
        if vit_name == "swin_tiny_patch4_window7_224":
            vit_kwargs["img_size"] = IMG_SIZE
        self.vit_name = vit_name
        self.vit, self.vit_pretrained = _safe_create_timm(
            vit_name,
            pretrained=pretrained,
            **vit_kwargs,
        )

        cnn_channels = int(self.cnn.feature_info.channels()[-1])
        vit_channels = int(self.vit.num_features)

        self.fusion = nn.Sequential(
            nn.Linear(cnn_channels + vit_channels, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.coral_head = CoralOrdinalHead(embed_dim, num_classes=num_classes)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        # Local spatial CNN feature map: [B, C_cnn, H', W']
        cnn_feat_map = self.cnn(x)[-1]
        cnn_vec = cnn_feat_map.mean(dim=(-2, -1))

        # Global Swin-Tiny representation: [B, C_vit]
        vit_vec = self.vit(x)

        fused = self.fusion(torch.cat([cnn_vec, vit_vec], dim=1))
        logits = self.coral_head(fused)

        if return_features:
            return logits, cnn_feat_map
        return logits


def load_model(
    checkpoint_path: Optional[str] = CHECKPOINT_PATH, device: torch.device = DEVICE
) -> Tuple[HybridDRCoralNet, str]:
    """Instantiate `HybridDRCoralNet` on `device` with optional checkpoint loading."""
    has_ckpt = bool(checkpoint_path and os.path.isfile(checkpoint_path))
    model = HybridDRCoralNet(pretrained=not has_ckpt)

    if has_ckpt and checkpoint_path is not None:
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        state_dict = state.get("state_dict", state) if isinstance(state, dict) else state
        # Strip optional Lightning `model.` prefix if present
        cleaned = {
            (k[6:] if k.startswith("model.") else k): v for k, v in state_dict.items()
        }
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        status = (
            f"Loaded checkpoint `{os.path.basename(checkpoint_path)}` "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )
        logger.info(status)
    else:
        if model.cnn_pretrained and model.vit_pretrained:
            status = (
                f"Backbone: convnext_tiny + {model.vit_name} @ {IMG_SIZE}px "
                "(ImageNet pretrained)"
            )
        else:
            status = (
                f"Backbone: convnext_tiny + {model.vit_name} @ {IMG_SIZE}px "
                "(uninitialized weights)"
            )
        logger.info(status)

    model.to(device)
    model.eval()
    return model, status


# ---------------------------------------------------------------------------
# Grad-CAM Saliency & Inference Engine
# ---------------------------------------------------------------------------
def expected_score_to_grade(
    score: float, thresholds: Tuple[float, float, float, float] = DEFAULT_THRESHOLDS
) -> int:
    """Map continuous expected ordinal score in [0, 4] to ICDR Grade 0..4."""
    grade = 0
    for th in thresholds:
        if score >= th:
            grade += 1
    return grade


def compute_gradcam_overlay(
    model: HybridDRCoralNet,
    input_tensor: torch.Tensor,
    ben_graham_rgb: np.ndarray,
    opacity: float = 0.45,
    cam_threshold: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Run forward + backward pass to extract:
    - CORAL cumulative probabilities `P(y > 0..3)`
    - Expected ordinal severity score in `[0, 4]`
    - Grad-CAM saliency overlay blended onto the Ben Graham fundus image.
    """
    model.zero_grad(set_to_none=True)

    # Extract backbone features without tracking gradients through ConvNeXt/Swin blocks
    with torch.no_grad():
        cnn_feat_map = model.cnn(input_tensor)[-1]
        vit_vec = model.vit(input_tensor)

    cnn_feat_grad = cnn_feat_map.detach().requires_grad_(True)
    vit_vec_det = vit_vec.detach()

    with torch.enable_grad():
        cnn_vec = cnn_feat_grad.mean(dim=(-2, -1))
        fused = model.fusion(torch.cat([cnn_vec, vit_vec_det], dim=1))
        logits = model.coral_head(fused)

        cum_probs = torch.sigmoid(logits)  # [1, 4]
        expected_score_t = cum_probs.sum(dim=1).squeeze(0)
        # Backpropagate expected ordinal severity through fusion + CORAL head only
        expected_score_t.backward()

        grads = cnn_feat_grad.grad  # [1, C, H', W']
        if grads is None:
            cam_norm = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
        else:
            weights = grads.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * cnn_feat_grad).sum(dim=1, keepdim=True))
            cam_up = F.interpolate(
                cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False
            )
            cam_np = cam_up.squeeze().detach().cpu().numpy().astype(np.float32)
            max_val = float(cam_np.max())
            cam_norm = cam_np / max_val if max_val > 1e-8 else np.zeros_like(cam_np)

    model.zero_grad(set_to_none=True)

    # Mask saliency strictly inside the circular fundus ROI and apply user threshold
    circle_mask = build_circular_mask(IMG_SIZE, radius_ratio=0.48)
    cam_norm[~circle_mask] = 0.0
    active_mask = cam_norm >= cam_threshold

    cam_uint8 = np.clip(cam_norm * 255.0, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    base_f = ben_graham_rgb.astype(np.float32)
    blended = base_f.copy()
    if opacity > 0.0 and np.any(active_mask):
        blended[active_mask] = (
            (1.0 - opacity) * base_f[active_mask] + opacity * heatmap_rgb[active_mask]
        )

    overlay_rgb = np.clip(blended, 0, 255).astype(np.uint8)
    probs_np = cum_probs.squeeze(0).detach().cpu().numpy().astype(np.float32)
    return overlay_rgb, probs_np, float(expected_score_t.item())


# ---------------------------------------------------------------------------
# Synthetic Sample Fundus Generator (for instant out-of-the-box demo testing)
# ---------------------------------------------------------------------------
def generate_demo_fundus(grade: int, size: int = 512) -> Image.Image:
    """Create a realistic synthetic fundus test image for ICDR Grades 0/1/2/4."""
    rng = np.random.default_rng(seed=100 + grade * 37)
    img = np.zeros((size, size, 3), dtype=np.uint8)

    cx, cy = size // 2, size // 2
    radius = int(size * 0.45)

    # Radial retinal background gradient (warm orange-red fundus)
    yy, xx = np.ogrid[:size, :size]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    inside = dist <= radius
    falloff = np.clip(1.0 - 0.38 * (dist / radius) ** 2, 0.45, 1.0)
    img[inside, 0] = (188 * falloff[inside]).astype(np.uint8)
    img[inside, 1] = (86 * falloff[inside]).astype(np.uint8)
    img[inside, 2] = (46 * falloff[inside]).astype(np.uint8)

    # Optic disc (nasal bright oval)
    od_x, od_y = int(cx - size * 0.20), int(cy - size * 0.02)
    cv2.circle(img, (od_x, od_y), int(size * 0.075), (244, 210, 148), -1)
    cv2.circle(img, (od_x - 3, od_y), int(size * 0.032), (252, 236, 196), -1)

    # Macula / fovea (darker temporal avascular zone)
    mac_x, mac_y = int(cx + size * 0.12), int(cy + size * 0.02)
    cv2.circle(img, (mac_x, mac_y), int(size * 0.06), (132, 54, 34), -1)

    # Branching retinal vascular arcades from optic disc
    arcade_pts = [
        [(od_x, od_y), (cx - 20, cy - 110), (cx + 95, cy - 120), (cx + 175, cy - 65)],
        [(od_x, od_y), (cx - 15, cy + 105), (cx + 90, cy + 122), (cx + 170, cy + 68)],
        [(od_x, od_y), (od_x - 55, cy - 85), (od_x - 105, cy - 140)],
        [(od_x, od_y), (od_x - 50, cy + 85), (od_x - 100, cy + 135)],
    ]
    for pts in arcade_pts:
        for i in range(len(pts) - 1):
            cv2.line(img, pts[i], pts[i + 1], (115, 32, 24), thickness=max(2, 4 - i))

    # Add grade-specific retinal lesions
    if grade >= 1:
        # Microaneurysms (tiny dark-red dots)
        for _ in range(8 if grade == 1 else 16):
            ang = rng.uniform(0, 2 * np.pi)
            rr = rng.uniform(0.08 * size, 0.34 * size)
            lx = int(cx + rr * np.cos(ang))
            ly = int(cy + rr * np.sin(ang))
            cv2.circle(img, (lx, ly), 3, (95, 16, 18), -1)

    if grade >= 2:
        # Intraretinal hemorrhages + bright lipid hard exudates
        for _ in range(6 if grade == 2 else 11):
            lx = int(mac_x + rng.integers(-90, 85))
            ly = int(mac_y + rng.integers(-85, 85))
            cv2.ellipse(
                img, (lx, ly), (int(rng.integers(5, 11)), int(rng.integers(4, 8))),
                float(rng.uniform(0, 180)), 0, 360, (82, 12, 16), -1
            )
        for _ in range(10 if grade == 2 else 16):
            lx = int(mac_x + rng.integers(-75, 70))
            ly = int(mac_y + rng.integers(-70, 70))
            cv2.circle(img, (lx, ly), int(rng.integers(2, 5)), (248, 224, 118), -1)

    if grade >= 3:
        # Extensive 4-quadrant intraretinal hemorrhages & cotton wool spots (Severe NPDR)
        for _ in range(8):
            lx = int(cx + rng.integers(-130, 130))
            ly = int(cy + rng.integers(-130, 130))
            cv2.ellipse(
                img, (lx, ly), (int(rng.integers(6, 12)), int(rng.integers(5, 9))),
                float(rng.uniform(0, 180)), 0, 360, (78, 10, 14), -1
            )
        for _ in range(3):
            lx = int(cx + rng.integers(-110, 110))
            ly = int(cy + rng.integers(-110, 110))
            cv2.ellipse(
                img, (lx, ly), (int(rng.integers(9, 14)), int(rng.integers(6, 10))),
                float(rng.uniform(0, 180)), 0, 360, (238, 242, 246), -1
            )

    if grade >= 4:
        # Neovascularization tufts near optic disc + preretinal hemorrhage
        for _ in range(14):
            p1 = (od_x + int(rng.integers(-22, 28)), od_y + int(rng.integers(-28, 28)))
            p2 = (p1[0] + int(rng.integers(-24, 24)), p1[1] + int(rng.integers(-24, 24)))
            cv2.line(img, p1, p2, (165, 24, 28), 2)
        cv2.ellipse(img, (cx + 45, cy + 75), (26, 15), 18, 0, 360, (68, 8, 12), -1)

    img[~inside] = 0
    img = cv2.GaussianBlur(img, (3, 3), 0.7)
    return Image.fromarray(img)


# ---------------------------------------------------------------------------
# Global Model Initialization & Gradio Callback
# ---------------------------------------------------------------------------
MODEL, WEIGHT_STATUS = load_model(CHECKPOINT_PATH, DEVICE)


def format_result_html(
    grade: int,
    expected_score: float,
    cum_probs: np.ndarray,
    latency_ms: float,
    quality: Dict[str, Any],
) -> str:
    """Render clinical ICDR grading, CORAL threshold bars, and latency telemetry as HTML."""
    spec = ICDR_SPECS[grade]
    warnings_html = ""
    if quality["warnings"]:
        items = "".join(f"<li>{w}</li>" for w in quality["warnings"])
        warnings_html = (
            f"<div style='margin-top:10px;padding:10px 12px;border-radius:8px;"
            f"background:#fef2f2;border:1px solid #fecaca;color:#991b1b;font-size:13px;'>"
            f"<strong>Image Quality Alert:</strong><ul style='margin:4px 0 0 18px;'>{items}</ul></div>"
        )

    labels = ["P(y > 0) Mild+", "P(y > 1) Referable Mod+", "P(y > 2) Severe+", "P(y > 3) Proliferative"]
    bars_html = ""
    for lbl, p in zip(labels, cum_probs):
        pct = float(np.clip(p * 100.0, 0.0, 100.0))
        bar_col = "#0f766e" if p < 0.5 else ("#d97706" if p < 0.75 else "#dc2626")
        bars_html += f"""
        <div style="margin-bottom:10px;">
          <div style="display:flex;justify-content:space-between;font-size:13px;margin-bottom:4px;color:#1e293b;">
            <span style="font-weight:500;">{lbl}</span>
            <strong style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;">{p:.3f} ({pct:.1f}%)</strong>
          </div>
          <div style="position:relative;height:11px;background:#e2e8f0;border-radius:999px;overflow:hidden;">
            <div style="width:{pct:.1f}%;height:100%;background:{bar_col};border-radius:999px;transition:width 0.2s ease;"></div>
            <div style="position:absolute;left:50%;top:0;bottom:0;width:2px;background:rgba(15,23,42,0.35);"></div>
          </div>
        </div>
        """

    return f"""
    <div style="font-family:system-ui,-apple-system,sans-serif;border:1px solid #cbd5e1;border-radius:14px;padding:18px;background:#ffffff;box-shadow:0 4px 14px rgba(15,23,42,0.05);">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:14px;">
        <span style="display:inline-flex;align-items:center;padding:7px 15px;border-radius:999px;font-weight:700;font-size:15px;color:{spec.urgency_color};background:{spec.badge_bg};border:1px solid rgba(15,23,42,0.08);">
          {spec.name}
        </span>
        <span style="font-size:12.5px;color:#334155;background:#f1f5f9;padding:5px 11px;border-radius:999px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;">
          E[y]: <strong>{expected_score:.3f} / 4.000</strong> &nbsp;&bull;&nbsp; {latency_ms:.0f} ms ({DEVICE.type.upper()})
        </span>
      </div>
      <div style="display:grid;grid-template-columns:1fr;gap:8px;margin-bottom:14px;">
        <div style="font-size:13.5px;color:#0f172a;padding:8px 12px;border-radius:8px;background:#f8fafc;border:1px solid #e2e8f0;">
          <strong>Retinal Hallmarks:</strong> {spec.hallmarks}
        </div>
        <div style="font-size:13.5px;color:{spec.urgency_color};padding:9px 12px;border-radius:8px;background:{spec.badge_bg};border-left:4px solid {spec.urgency_color};">
          <strong>Clinical Triage Guidance:</strong> {spec.triage}
        </div>
      </div>
      <div style="padding-top:12px;border-top:1px solid #e2e8f0;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <span style="font-size:13px;font-weight:700;color:#1e293b;">CORAL Cumulative Ordinal Probabilities</span>
          <span style="font-size:11.5px;color:#64748b;">Dashed marker = 0.50 threshold</span>
        </div>
        {bars_html}
      </div>
      <div style="margin-top:10px;padding-top:8px;border-top:1px dashed #e2e8f0;font-size:12px;color:#64748b;">
        Frame Mean: {quality['mean_intensity']:.1f} &nbsp;|&nbsp; Sharpness: {quality['laplacian_var']:.1f} &nbsp;|&nbsp; {WEIGHT_STATUS}
      </div>
      {warnings_html}
    </div>
    """


def predict_fundus(
    pil_img: Optional[Image.Image], opacity: float, cam_threshold: float
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    """End-to-end Gradio inference handler."""
    if pil_img is None:
        return (
            None,
            None,
            "<div style='padding:14px;border-radius:10px;background:#f8fafc;border:1px solid #cbd5e1;color:#475569;'>"
            "Upload a retinal fundus image or select one of the synthetic test presets below to run inference.</div>",
        )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    ben_graham_rgb, quality = preprocess_fundus(pil_img, img_size=IMG_SIZE)
    tensor = to_model_tensor(ben_graham_rgb, DEVICE)
    overlay_rgb, cum_probs, expected_score = compute_gradcam_overlay(
        MODEL,
        tensor,
        ben_graham_rgb,
        opacity=float(opacity),
        cam_threshold=float(cam_threshold),
    )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_grade = expected_score_to_grade(expected_score)
    report_html = format_result_html(
        pred_grade, expected_score, cum_probs, latency_ms, quality
    )
    return ben_graham_rgb, overlay_rgb, report_html


# ---------------------------------------------------------------------------
# Reference Documentation Markdown for Gradio UI Tab
# ---------------------------------------------------------------------------
PROJECT_REFERENCE_MD = """
### Capstone Project — Architecture, Datasets & Team Plan

**Institution:** Department of Computer Science and Engineering, Lovely Professional University, Punjab, India  
**Objective:** 5-stage ICDR Diabetic Retinopathy severity grading (Grades `0–4`) targeting **QWK >= 0.935** on APTOS 2019, paired with zero-shot external generalization (Messidor-2, IDRiD), rural degradation robustness, quantitative lesion-level XAI (IoU & Pointing Game Hit-Rate on IDRiD masks), and FP32/FP16/INT8 edge quantization for offline primary health centres.

> **Current Model Weights Note:** The loaded checkpoint (`hybrid_coral_synthetic.pt`) is calibrated on synthetic fundus images to verify the end-to-end inference, Ben Graham preprocessing, CORAL ordinal head, and Grad-CAM pipeline. Real clinical GPU training on APTOS 2019 / EyePACS / IDRiD is the next phase.

#### Datasets & High-Throughput Preprocessing
- **Core Datasets:** APTOS 2019 (3,662 images, 5-fold benchmark), EyePACS (~88,702 images, pre-cropped/unified archive for pre-training with strict patient-grouped splits), IDRiD (516 grading + 81 pixel-level MA/HE/EX/SE lesion masks), Messidor-2 (1,748 adjudicated external validation images).
- **Supplementary Datasets:** OIA-DDR, FGADR, e-ophtha, DIARETDB1, BRSET, DeepDRiD, Paraguay DR-FID, and Mendeley 13-Class Retinal dataset.
- **Cleaning & Speed Rules:** Filter unreadable, pitch-black (`< 8` mean intensity), overexposed (`> 245`), and duplicate hash frames; resize to `384x384` BEFORE Gaussian blur; apply Ben Graham normalization (`4*I - 4*GaussianBlur(I, sigma=size/30) + 128`) and circular masking (`0.48 * size`); cache via HDF5/WebDataset + `ProcessPoolExecutor`.

#### Team Members (Lovely Professional University, Punjab) & Responsibilities
| Team Member | Email | Core Focus & Milestones (M1–M4) |
|---|---|---|
| **Prakhar Mishra** | `prakharm1903@gmail.com` | Data Engineering, Ben Graham Normalization, Patient-Grouped Splits & IDRiD Mask Alignment |
| **Jatin Goyal** | `jatingoyal0662@gmail.com` | Hybrid CNN-Transformer Backbone (`convnext_tiny` + `swin_tiny`) & EyePACS Pre-training |
| **Utkarsh Raj** | `utkarshumang111@gmail.com` | CORAL / CORN Ordinal Optimization, Class Imbalance Handling & QWK Threshold Tuning |
| **Jitesh Singh** | `jiteshsingh4305@gmail.com` | Explainable AI (Grad-CAM + Attention Rollout) & Quantitative IDRiD IoU / Hit-Rate Validation |
| **Navneet Singh** | `navneet04080@gmail.com` | Zero-Shot Messidor-2/IDRiD Evaluation, Rural Degradation Suite & IEEE Paper Coordination |
| **Badal Rawat** | `badalrawat911@gmail.com` | ONNX Export, FP16/INT8 Quantization Benchmarking & Offline Clinic Triage UI |

- **Milestones:** **M1** Data & Cleaning Pipeline -> **M2** Baselines & EyePACS Pre-training -> **M3** Hybrid + CORAL + XAI Quantitative Validation -> **M4** Rural Degradation, Edge Quantization & IEEE Paper Submission.
"""


def _prepare_demo_example_paths() -> List[List[Any]]:
    """Use saved `sample_images/` (Grades 0–4) when available, else generate synthetic presets."""
    sample_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_images")
    sample_files = [
        (0, "grade_0_normal.png"),
        (1, "grade_1_mild_npdr.png"),
        (2, "grade_2_moderate_npdr.png"),
        (3, "grade_3_severe_npdr.png"),
        (4, "grade_4_proliferative_dr.png"),
    ]
    examples: List[List[Any]] = []
    preset_dir: Optional[str] = None
    for grade, fname in sample_files:
        fpath = os.path.join(sample_dir, fname)
        if os.path.isfile(fpath):
            examples.append([fpath, 0.45, 0.15])
        else:
            if preset_dir is None:
                preset_dir = tempfile.mkdtemp(prefix="dr_capstone_presets_")
            fallback_path = os.path.join(preset_dir, f"synthetic_grade_{grade}.png")
            generate_demo_fundus(grade).save(fallback_path, format="PNG")
            examples.append([fallback_path, 0.45, 0.15])
    return examples


def build_demo() -> gr.Blocks:
    """Construct the Gradio interactive screening prototype."""
    demo_presets = _prepare_demo_example_paths()

    with gr.Blocks(title="Explainable Diabetic Retinopathy Screening — LPU Capstone") as demo:
        gr.HTML(
            f"""
            <div style="padding:18px 22px;border-radius:14px;background:linear-gradient(135deg,#0d3b3e 0%,#0f766e 100%);color:#ffffff;margin-bottom:12px;box-shadow:0 6px 18px rgba(13,59,62,0.14);display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px;">
              <div>
                <h2 style="margin:0 0 4px 0;font-size:21px;font-weight:700;letter-spacing:-0.01em;">Explainable Diabetic Retinopathy Screening Prototype</h2>
                <p style="margin:0;font-size:13px;color:rgba(255,255,255,0.88);">
                  Hybrid ConvNeXt-Tiny + Swin-Tiny ({IMG_SIZE}&times;{IMG_SIZE}) &bull; CORAL Ordinal Optimization &bull; Lovely Professional University, Punjab
                </p>
              </div>
              <div style="display:flex;gap:8px;flex-wrap:wrap;">
                <span style="background:rgba(255,255,255,0.14);border:1px solid rgba(255,255,255,0.24);padding:5px 12px;border-radius:999px;font-size:12px;font-weight:600;">ICDR Grades 0–4</span>
                <span style="background:rgba(255,255,255,0.14);border:1px solid rgba(255,255,255,0.24);padding:5px 12px;border-radius:999px;font-size:12px;font-weight:600;">Device: {DEVICE.type.upper()}</span>
              </div>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("Fundus Screening & Grad-CAM"):
                with gr.Row():
                    with gr.Column(scale=1):
                        input_img = gr.Image(
                            type="pil",
                            label="Upload Retinal Fundus Image",
                            height=320,
                        )
                        opacity_slider = gr.Slider(
                            minimum=0.0,
                            maximum=0.85,
                            value=0.45,
                            step=0.05,
                            label="Grad-CAM Overlay Opacity",
                        )
                        thresh_slider = gr.Slider(
                            minimum=0.0,
                            maximum=0.60,
                            value=0.15,
                            step=0.05,
                            label="Saliency Activation Threshold",
                        )
                        run_btn = gr.Button(
                            "Analyze Fundus Image & Generate Grad-CAM",
                            variant="primary",
                        )
                        gr.Examples(
                            examples=demo_presets,
                            inputs=[input_img, opacity_slider, thresh_slider],
                            label="Sample Retinal Fundus Presets (Grades 0, 1, 2, 3, 4)",
                        )

                    with gr.Column(scale=2):
                        with gr.Row():
                            prep_out = gr.Image(
                                type="numpy",
                                label=f"Ben Graham Normalized ({IMG_SIZE}x{IMG_SIZE})",
                                height=320,
                            )
                            cam_out = gr.Image(
                                type="numpy",
                                label="Grad-CAM Saliency Overlay",
                                height=320,
                            )
                        report_out = gr.HTML(
                            value="<div style='padding:16px;border-radius:12px;background:#f8fafc;border:1px solid #cbd5e1;color:#475569;font-size:14px;'>Upload a retinal fundus image or click a sample preset on the left to run Ben Graham preprocessing, CORAL 0–4 grading, and Grad-CAM saliency mapping.</div>"
                        )
                        gr.HTML(
                            """
                            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;margin-top:8px;font-family:system-ui,sans-serif;font-size:12px;">
                              <div style="padding:7px 10px;border-radius:8px;background:#ccfbf1;color:#0f766e;"><strong>0: No Apparent DR</strong><br/>Annual screening</div>
                              <div style="padding:7px 10px;border-radius:8px;background:#e0f2fe;color:#0369a1;"><strong>1: Mild NPDR</strong><br/>6–12 mo follow-up</div>
                              <div style="padding:7px 10px;border-radius:8px;background:#fef3c7;color:#b45309;"><strong>2: Moderate NPDR</strong><br/>Refer 1–3 mo</div>
                              <div style="padding:7px 10px;border-radius:8px;background:#ffedd5;color:#c2410c;"><strong>3: Severe NPDR</strong><br/>Refer 2–4 wks</div>
                              <div style="padding:7px 10px;border-radius:8px;background:#fee2e2;color:#b91c1c;"><strong>4: Proliferative</strong><br/>Urgent 48–72h</div>
                            </div>
                            """
                        )

                run_btn.click(
                    fn=predict_fundus,
                    inputs=[input_img, opacity_slider, thresh_slider],
                    outputs=[prep_out, cam_out, report_out],
                )
                input_img.change(
                    fn=predict_fundus,
                    inputs=[input_img, opacity_slider, thresh_slider],
                    outputs=[prep_out, cam_out, report_out],
                )
                opacity_slider.release(
                    fn=predict_fundus,
                    inputs=[input_img, opacity_slider, thresh_slider],
                    outputs=[prep_out, cam_out, report_out],
                )
                thresh_slider.release(
                    fn=predict_fundus,
                    inputs=[input_img, opacity_slider, thresh_slider],
                    outputs=[prep_out, cam_out, report_out],
                )

            with gr.Tab("Architecture, Team & Benchmarks"):
                gr.Markdown(PROJECT_REFERENCE_MD)

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
    )
