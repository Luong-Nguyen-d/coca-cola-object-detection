# Model Results

This folder contains the experimental results from CNN classification and YOLO object detection.

## CNN Results
- Training accuracy
- Validation accuracy
- Test accuracy
- Confusion matrix
- Loss curves

## YOLO Results
*Selected model: `YOLOv11n` (`exp2_416_lr5e-4`, `imgsz=416`, `lr0=5e-4`, `AdamW`), evaluated on the held-out test set at the validation-optimal threshold (`conf=0.41`, `11.26 ms/image` / `~89 FPS`):*

- **Precision:** `1.0000` (0 False Positives; all 92 background FP at default `conf=0.001` eliminated)
- **Recall:** `0.8667` (87% True Positives, 13% False Negatives)
- **mAP50:** `[fill Test mAP@0.5 from notebook]` *(Validation: `0.991`)*
- **mAP50-95:** `[fill Test mAP@0.5:0.95 from notebook]` *(Validation: `~0.74`)*
- **Prediction images:** `runs/detect/runs/test_preds_conf041/` (annotated test predictions showing successful TP detections, FN missed targets, and `neg_004.jpg` low-confidence FP analysis)

