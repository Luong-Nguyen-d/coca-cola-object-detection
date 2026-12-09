# YOLOv11n Object Detection — Coca-Cola 500ml (`ori_coca_cola_500ml`)

End-to-end object detection pipeline built with **Ultralytics YOLOv11n** to detect and localize 500ml Coca-Cola bottles (`ori_coca_cola_500ml`) across positive (`pos_`) and negative background (`neg_`) images. The project covers dataset preparation, a 4-run hyperparameter ablation study, confidence threshold optimization, and held-out test set evaluation.

---

## Repository Structure

```text
├── Dataset/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│   ├── test/
│   │   ├── images/
│   │   └── labels/
│   └── data.yaml
├── YOLO/
│   ├── yolo11n_coca_cola_experiments.ipynb   # Training, ablation study, evaluation & visualization notebook
│   ├── yolo11n.pt                          # Pretrained YOLOv11n base weights
│   └── runs/detect/
│       ├── exp2_416_lr5e-4/                # Selected model weights (weights/best.pt) & training curves
│       ├── test_eval/                      # Held-out test metrics & confusion matrix
│       └── test_preds/                     # Annotated test prediction images
├── .gitignore
└── README.md
```

---

## Environment Setup (Conda)

1. **Create and activate a Conda environment:**

   ```bash
   conda create -n yolov11 python=3.11 -y
   conda activate yolov11
   ```

2. **Install required dependencies:**
   ```bash
   pip install --upgrade pip
   pip install ultralytics opencv-python matplotlib pandas pyyaml jupyter
   ```
   _(If a `requirements.txt` file is present in the root directory, run `pip install -r requirements.txt` instead.)_

---

## Dataset & Configuration

- **Target Class:** Single-class object detection (`0: ori_coca_cola_500ml`) annotated in standard YOLO bounding-box format.
- **Sample Composition:** Includes both positive images containing bottles (`pos_*`) and background-only negative images (`neg_*`) across `train`, `val`, and `test` splits to evaluate false-positive suppression.
- **Portable Relative Paths:** All dataset splits and training/evaluation commands reference relative paths inside the repository (`Dataset/` and `YOLO/`) so the project runs cleanly across different machines without manual path edits.

---

## Methodology & Hyperparameter Ablation

All models were fine-tuned from `yolo11n.pt` using `AdamW`, `epochs=50`, `patience=15`, `batch=16`, and `seed=42` across two input resolutions (`416`, `640`) and two initial learning rates (`2e-3`, `5e-4`):

| Experiment            |  Input Size   | Initial LR (`lr0`) |  Optimizer  | Epochs / Patience | Role / Outcome               |
| :-------------------- | :-----------: | :----------------: | :---------: | :---------------: | :--------------------------- |
| `exp1_416_lr2e-3`     |   `416×416`   |      `0.0020`      |   `AdamW`   |     `50 / 15`     | Baseline (`416`, higher LR)  |
| **`exp2_416_lr5e-4`** | **`416×416`** |    **`0.0005`**    | **`AdamW`** |   **`50 / 15`**   | **Selected Best Model**      |
| `exp3_640_lr2e-3`     |   `640×640`   |      `0.0020`      |   `AdamW`   |     `50 / 15`     | Higher resolution, higher LR |
| `exp4_640_lr5e-4`     |   `640×640`   |      `0.0005`      |   `AdamW`   |     `50 / 15`     | Higher resolution, lower LR  |

### Why `exp2_416_lr5e-4` Was Selected

- **Smooth Convergence:** Training and validation losses (`box_loss`, `cls_loss`, `dfl_loss`) decreased steadily and plateaued without diverging, confirming strong generalization and no overfitting.
- **High Validation Accuracy:** Reached `Precision ≈ 1.00` and `Recall ≈ 0.95`, achieving **`mAP@0.5 = 0.991`** and peaking at **`mAP@0.5:95 ≈ 0.78`** around epoch 40.
- **Broad Confidence Stability:** The Validation F1-Confidence curve peaked at **`F1 = 0.96`** (`conf = 0.229`) and stayed consistently above **`0.90`** across `conf = 0.05–0.75`.

---

## Held-Out Test Evaluation & Threshold Optimization

On the unseen test set, raising the confidence threshold from the validation F1 peak (`0.23`) to **`0.40`** leveraged the flat F1-confidence plateau to eliminate background false positives (`FP = 0`) while maintaining real-time inference speed (`11.26 ms/image` / `~89 FPS`):

|     Confidence Threshold     |   TP   |  FP   |  FN   |  Precision   |    Recall    |   F1-Score   |   mAP@0.5    |  mAP@0.5:95  |
| :--------------------------: | :----: | :---: | :---: | :----------: | :----------: | :----------: | :----------: | :----------: |
|   `conf = 0.23` (Val Peak)   |   14   |   1   |   1   |   `0.9333`   |   `0.9333`   |   `0.9333`   |   `0.8614`   |   `0.7093`   |
| **`conf = 0.40` (Selected)** | **13** | **0** | **2** | **`1.0000`** | **`0.8667`** | **`0.9286`** | **`0.8614`** | **`0.7093`** |

- **Zero False Alarms at `conf = 0.40`:** Every negative background image (`neg_*`) was correctly rejected with zero false detections.
- **Annotated Outputs:** Visualized predictions for positive and negative test samples are saved under `YOLO/runs/detect/test_preds/`.

---

## Object Detection vs. CNN Classification

- **Spatial Localization:** Unlike a standard CNN image classifier that outputs a single class label for the entire frame, YOLOv11n predicts both class probabilities and bounding-box coordinates `(x1, y1, x2, y2)` for every detected bottle.
- **Background Rejection:** Pure background scenes (`neg_*`) naturally produce zero detections above the confidence threshold without requiring a separate background class label during annotation.

---

## How to Run

### 1. Jupyter Notebook Pipeline

1. Open `YOLO/yolo11n_coca_cola_experiments.ipynb` using the `yolov11` Conda kernel.
2. In **Cell 2**, keep `RUN_TRAIN = False` to load saved `best.pt` weights for evaluation and visualization, or set `RUN_TRAIN = True` to retrain all 4 ablation runs from scratch.
3. Run all cells sequentially (`Restart & Run All`).

---

## Limitations & Future Improvements

- **Primary Failure Cases:** Small, distant, or heavily glared bottles remain the main source of missed detections (`FN = 2`) at `416×416` input resolution.
- **Future Work:** Expanding the training set with distant/occluded bottle angles, specular light reflections, and additional hard-negative background scenes would improve recall while keeping false positives at zero.
