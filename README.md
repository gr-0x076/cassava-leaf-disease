# Cassava Leaf Disease Classification (PyTorch, V1 → V2)

End-to-end computer vision pipeline classifying field smartphone images of cassava leaves into 5 categories (`CBB`, `CBSD`, `CGM`, `CMD`, `Healthy`) for the [Kaggle Cassava Leaf Disease Classification](https://www.kaggle.com/competitions/cassava-leaf-disease-classification) Code Competition (`21,397` training images).

Detailed engineering log & ablation notes: **[Work Journal ML-002](https://github.com/gr-0x076/work-journal/blob/main/applied-ml/ML-002-cassava-leaf-disease.md)**

---

## Results (Identical 70 / 15 / 15 Stratified Split, `seed=42`, `n=3,210` Test Images)

| Version | Architecture & Recipe | Res | Loss Function | Val Acc | Test Acc | Test Macro-F1 | Kaggle LB |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **V1 (stale root ckpt)** | `ResNet18`, `Adam(1e-3)`, HFlip only | `224×224` | Weighted CE | — | `58.13%` | — | `0.56` |
| **V1 (best local ckpt)** | `ResNet18`, `Adam(1e-3)`, HFlip only | `224×224` | Weighted CE | — | `73.33%` | `0.6176` | — |
| **V2 Stage 1 (+4× TTA)** | `ConvNeXt-Tiny`, `AdamW(2e-4)`, warmup + cosine, `bf16` | `256×256` | `CE(label_smooth=0.1)` | `88.82%` | `89.07%` | `0.7979` | — |
| **V2 Stage 2 (single)** | Progressive resize from Stage 1, `AdamW(4e-5)`, `bf16` *(submitted on CPU)* | `384×384` | `CE(label_smooth=0.1)` | **`89.50%`** | `88.94%` | — | **`0.8855` Pub / `0.8875` Priv** ✅ |
| **V2 Stage 2 (+4× TTA)** | **Winning checkpoint** (`convnext_tiny`, 4-view flip TTA) | **`384×384`** | **`CE(label_smooth=0.1)`** | **`89.47%`** | **`89.50%`** | **`0.8034`** | *Local GPU only* |

> **Generalization check:** Local single-view test (`88.94%`) matched Kaggle's hidden test set within **0.19%** (**`0.8875` Private / `0.8855` Public** — a **`+0.3275`** jump over V1's `0.56` LB). Submitting with 4× TTA enabled on a GPU remains an easy `+0.5%` follow-up once queue capacity frees up.

![V1 vs V2 Training Curve](./reports/figures/v2_training_curve.png)

---

## Key Improvements (V1 → V2)

1. **Diagnosed Stale Checkpoint Bug:** Audited SHA-256 hashes of two local `.pth` files (`af4e1415...` scored `58.13%` matching LB `0.56`, vs `0d5bc296...` at `73.33%`).
2. **Fixed Loss / Metric Mismatch:** Removed inverse-frequency `class_weights` (which over-predicted rare classes and hurt unweighted Accuracy) and switched to `CrossEntropyLoss(label_smoothing=0.1)` for noisy crowdsourced labels.
3. **Modern Backbone (`ResNet18` → `ConvNeXt-Tiny`):** Native `torchvision` weights (zero offline dependency issues in Kaggle Code Competition containers).
4. **Progressive Resizing (`256×256` 6 ep → `384×384` 3 ep) with `bf16` AMP:** Fast training on an RTX 3050 6GB laptop GPU (~156 s/ep at `256px`, ~337 s/ep at `384px`).
5. **Domain Augmentations:** `RandomResizedCrop`, horizontal + vertical flips, `ColorJitter`, and `RandomErasing`.
6. **Optimization Discipline:** `AdamW` with no weight decay on bias/norm parameters, linear warmup + Cosine Annealing LR, and gradient clipping (`1.0`).
7. **4× Flip Test-Time Augmentation (TTA):** Averages softmax probabilities over identity, H-flip, V-flip, and HV-flip views (`+0.56%` test accuracy on Stage 2).

### Per-Class Performance (V1 Best vs V2 Winner)

| Class | Support | V1 Precision / Recall | V2 Precision / Recall |
| :--- | :---: | :---: | :---: |
| **0: CBB** | 163 | `37.8%` / `74.2%` | **`65.4%` / `63.8%`** |
| **1: CBSD** | 329 | `68.4%` / `53.2%` | **`83.1%` / `80.9%`** |
| **2: CGM** | 358 | `46.3%` / `69.0%` | **`83.6%` / `82.4%`** |
| **3: CMD** | 1,974 | `96.0%` / `79.6%` | **`95.9%` / `97.3%`** |
| **4: Healthy** | 386 | `51.7%` / `62.2%` | **`76.6%` / `74.6%`** |

![V2 Test Confusion Matrix](./reports/figures/v2_confusion_matrix.png)

---

## Repository Structure

```text
cassava-leaf-disease/
├── src/
│   ├── data.py                  # V1 stratified 70/15/15 split & DataLoaders
│   ├── dataset.py               # V1 PyTorch Dataset & basic transforms
│   ├── model.py                 # V1 ResNet18 baseline
│   ├── train.py                 # V1 training loop
│   ├── evaluate.py              # V1 test evaluation & confusion matrix
│   ├── predict.py               # V1 inference script
│   ├── train_v2.py              # V2 ConvNeXt/EfficientNetV2 GPU trainer (bf16, progressive resize, TTA)
│   ├── evaluate_v2.py           # V2 evaluation, ensembling & confusion matrix plotting
│   └── kaggle_inference_v2.py   # Offline Kaggle Code Competition inference script
├── notebooks/
│   └── 01_eda.ipynb             # Initial exploratory image & label inspection
├── reports/
│   └── figures/                 # Confusion matrices & V1 vs V2 training curve
└── requirements.txt
```

*(Model `.pth` binaries, raw competition images, and local dummy `submission.csv` are excluded via `.gitignore`.)*

---

## Reproduce V2 Training

```bash
# Stage 1: ConvNeXt-Tiny @ 256x256 (6 epochs, bf16 AMP)
python src/train_v2.py --arch convnext_tiny --img-size 256 --epochs 6 \
  --batch-size 32 --grad-accum 1 --lr 2e-4 --weight-decay 0.02 \
  --label-smoothing 0.1 --num-workers 8 --tag stage1

# Stage 2: Progressive resize @ 384x384 (3 epochs, bf16 AMP)
python src/train_v2.py --arch convnext_tiny --img-size 384 --epochs 3 \
  --batch-size 16 --grad-accum 2 --lr 4e-5 --weight-decay 0.02 \
  --label-smoothing 0.1 --min-lr-ratio 0.05 --num-workers 8 \
  --init-weights models/v2/convnext_tiny_s256_split70_stage1_best.pth --tag stage2

# Evaluate & plot confusion matrix
python src/evaluate_v2.py --runs convnext_tiny_s384_split70_stage2 \
  --fig-path reports/figures/v2_confusion_matrix.png
```
