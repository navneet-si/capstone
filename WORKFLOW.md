# Capstone Project Workflow & Current System State

**Title:** Explainable Diabetic Retinopathy Grading via Hybrid CNN-Transformer & Ordinal Optimization  
**Clinical Task:** 5-stage International Clinical Diabetic Retinopathy (ICDR) severity grading (`Grade 0` to `Grade 4`) with explainable lesion localization (Grad-CAM) and rural primary health centre (PHC) triage guidance.

---

## 1. What Exists in the Workspace Right Now

| File / Directory | Size | Role |
|---|---|---|
| `app.py` | ~37 KB | PyTorch + Gradio inference server: fundus preprocessing, `HybridDRCoralNet`, `CoralOrdinalHead`, Grad-CAM overlay, ICDR `0–4` triage UI, and project reference tab. |
| `train.py` | ~19 KB | PyTorch training & QWK evaluation script supporting real CSV datasets (APTOS/IDRiD/EyePACS) and fast CPU synthetic head calibration. |
| `demo.html` | ~73 KB | Self-contained offline single-file HTML/CSS/JS clinical workstation (live JS Ben Graham preprocessing, 4 retinal presets, XAI overlays, FP32/FP16/INT8 simulation, lesion hover tooltips, and reference tabs). |
| `checkpoints/hybrid_coral_synthetic.pt` | 215 MB | Trained checkpoint (`missing=0, unexpected=0`) created by calibrating `fusion` + `coral_head` on synthetic fundus samples (`val_qwk=0.9767`, `val_acc=0.900`). |
| `sample_images/` | 304 KB | 5 test PNGs (`grade_0_normal.png` through `grade_4_proliferative_dr.png`) for instant upload testing. |
| `.venv/` | — | Python `3.14.6` virtual environment with CPU `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `timm==1.0.31`, `gradio==6.33.0`, `opencv-python-headless==5.1.0.95`, `numpy==2.5.4`, `pillow==13.0.0`. |

### Currently Running Live Services
1. **Gradio + PyTorch Server (`app.py`)** — `http://localhost:7860` (`0.0.0.0:7860`)  
   Running with `CHECKPOINT_PATH=/home/molester/capstone/checkpoints/hybrid_coral_synthetic.pt` and `HF_HUB_OFFLINE=1` on CPU.
2. **Static Web Demo (`demo.html`)** — `http://127.0.0.1:7861/demo.html`  
   Served via `python3 -m http.server 7861` (also works directly offline via `file:///home/molester/capstone/demo.html`).

---

## 2. End-to-End Inference Workflow (`app.py`)

When you upload a retinal image (or click a sample preset) at `http://localhost:7860`, `predict_fundus` executes the following pipeline:

```mermaid
flowchart TD
    A["Input Retinal Fundus Image (PIL RGB)"] --> B["check_fundus_quality: Mean Intensity and Laplacian Sharpness"]
    B --> C["crop_circular_fundus: Vectorized Bounding-Box Crop (gray > 7)"]
    C --> D["Resize to 384x384 BEFORE Blur (INTER_AREA / INTER_CUBIC)"]
    D --> E["Ben Graham Normalization: 4*I - 4*GaussianBlur(I, sigma=12.8) + 128"]
    E --> F["Circular Mask Cleanup (r = 0.48 * 384)"]
    F --> G["to_model_tensor: ImageNet Mean/Std Normalization [1, 3, 384, 384]"]

    G --> H["Local Branch (torch.no_grad): convnext_tiny features_only -> [1, 768, 12, 12]"]
    G --> I["Global Branch (torch.no_grad): swin_tiny_patch4_window7_224 @ 384px -> [1, 768]"]

    H --> J["Global Average Pool [1, 768]"]
    J --> K["Concat [1, 1536] -> fusion (Linear 512 + LayerNorm + GELU + Dropout)"]
    I --> K

    K --> L["CoralOrdinalHead: Shared Linear(512->1) + 4 Ordered Biases"]
    L --> M["Cumulative Probabilities: P(y>0), P(y>1), P(y>2), P(y>3)"]
    M --> N["Expected Score E[y] = sum(probs) in [0, 4]"]
    N --> O["Threshold Cutpoints (0.5, 1.5, 2.5, 3.5) -> ICDR Grade 0-4 & Triage"]

    N --> P["Backward Pass through fusion + coral_head to convnext_tiny [1, 768, 12, 12]"]
    P --> Q["Grad-CAM Weights -> ReLU -> Upsample 384x384 -> Mask & Threshold -> JET Overlay"]
```

### Key Engineering Details in `app.py`
- **Why `convnext_tiny` + `swin_tiny_patch4_window7_224` (`img_size=384`)**: `convnext_tiny` preserves spatial `[12, 12]` lesion maps for Grad-CAM localization (microaneurysms, hemorrhages, exudates), while Swin captures global quadrant context. (`timm==1.0.31` does not register `swin_tiny_patch4_window12_384`, so `HybridDRCoralNet` selects `swin_tiny_patch4_window7_224` with `img_size=384` automatically.)
- **CORAL Ordinal Head**: Instead of treating ICDR `0–4` as independent nominal classes (flat softmax), CORAL enforces consistent rank logits across 4 binary thresholds `P(y > k)`.
- **CPU Autograd Optimization**: `compute_gradcam_overlay` runs the heavy ConvNeXt and Swin backbones inside `torch.no_grad()` and enables gradients only from the detached CNN spatial feature map through `fusion` + `coral_head`, keeping Grad-CAM mathematically identical while running in ~0.5–1.0s warm on CPU.

---

## 3. Training & Calibration Workflow (`train.py`)

```mermaid
flowchart LR
    D1["Mode A: Real CSV + Image Dir (--csv, --img-dir)"] --> P["preprocess_fundus (384x384 Ben Graham)"]
    D2["Mode B: Synthetic Generator (--synthetic-per-class)"] --> P
    P --> E{"--unfreeze-backbones?"}
    E -- "False (CPU / Fast Probe)" --> F1["extract_backbone_embeddings (batch_size=1) -> Cache [1536]"]
    F1 --> T1["Train fusion + coral_head with coral_loss (AdamW + CosineLR)"]
    E -- "True (GPU Fine-Tuning)" --> T2["End-to-End Fine-Tune ConvNeXt + Swin + CORAL Head"]
    T1 --> V["Evaluate Val Loss, Accuracy & Pure-NumPy QWK -> Save Best .pt"]
    T2 --> V
```

---

## 4. Current Capability vs. Clinical Readiness (Honest Status)

| Component | Current State Right Now |
|---|---|
| **Preprocessing (`preprocess_fundus`)** | **Fully functional** — real vectorized circular crop, 384px resize, Ben Graham illumination normalization, circular masking, and dark/overexposed/blur checks. |
| **Model & Grad-CAM (`HybridDRCoralNet`)** | **Fully functional** — real PyTorch forward pass, CORAL cumulative logits, and Grad-CAM spatial overlay. |
| **Loaded Weights (`hybrid_coral_synthetic.pt`)** | **Synthetic calibration only** — trained on 20 synthetic fundus images (`val_qwk = 0.9767`) because no real dataset (APTOS 2019 / EyePACS / IDRiD) is stored on this machine yet. Separates the synthetic `sample_images/` (`E[y]`: `0.163`, `0.592`, `2.076`, `2.820`, `3.384`), **not** real patient retinal photographs. |
| **Browser UI (`demo.html`)** | **Fully functional standalone client app** — computes real pixel-level Ben Graham normalization in JS on uploaded images; uses pre-configured clinical profiles for presets and a contrast heuristic for uploads. |

---

## 5. Next Steps to Move From Prototype to Clinical Benchmark (M1–M4)

1. **Acquire & Clean Core Datasets (Member 1)**  
   Download APTOS 2019 (3,662 images), EyePACS (~88,702 pre-cropped mirror), IDRiD (516 grading + 81 MA/HE/EX/SE masks), and Messidor-2 (1,748 adjudicated external validation images). Filter dark (`<8`), overexposed (`>245`), and duplicate hashes; generate patient-grouped 5-fold splits.
2. **Train End-to-End on GPU (Members 2 & 3)**  
   Pre-train on EyePACS and fine-tune on APTOS 2019 5-fold using `train.py`:
   ```bash
   python train.py --csv data/aptos/train.csv --img-dir data/aptos/train_images \
     --unfreeze-backbones --epochs 15 --batch-size 16 --lr 1e-4 \
     --output checkpoints/hybrid_coral_aptos_fold0.pt
   ```
   Tune cutpoints `[t0, t1, t2, t3]` on out-of-fold validation predictions via Nelder-Mead/Powell optimization to target **QWK >= 0.935**.
3. **Quantitative XAI & Rural Robustness Validation (Members 4 & 5)**  
   Evaluate Grad-CAM + Swin Attention Rollout IoU and Pointing Game Hit-Rate against IDRiD's 81 pixel-level lesion masks, plus zero-shot QWK on Messidor-2 and a 5-level rural degradation suite (blur, cataract illumination haze, sensor noise/JPEG).
4. **Edge Quantization & Deployment (Member 6)**  
   Export `HybridDRCoralNet(x, return_features=False)` to ONNX, run FP16/INT8 post-training calibration, benchmark latency/MB/QWK, and launch `app.py` with `CHECKPOINT_PATH=checkpoints/hybrid_coral_aptos_fold0.pt`.

---

## 6. Quick Command Reference

```bash
# 1. Start PyTorch + Gradio app with the current checkpoint
CHECKPOINT_PATH=/home/molester/capstone/checkpoints/hybrid_coral_synthetic.pt \
HF_HUB_OFFLINE=1 \
/home/molester/capstone/.venv/bin/python /home/molester/capstone/app.py

# 2. Serve demo.html locally (or open file:///home/molester/capstone/demo.html directly)
python3 -m http.server 7861 --bind 127.0.0.1 --directory /home/molester/capstone

# 3. Re-run synthetic training test
HF_HUB_OFFLINE=1 /home/molester/capstone/.venv/bin/python /home/molester/capstone/train.py \
  --synthetic-per-class 4 --epochs 60 --lr 2e-3 \
  --output /home/molester/capstone/checkpoints/hybrid_coral_synthetic.pt
```
