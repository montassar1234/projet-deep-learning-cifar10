"""Évaluation de localisation sur le test indépendant ; aucune décision d'entraînement."""
import hashlib
import json
import shutil
import sys
import os
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.settings import CLASSES, CONFIDENCE, DATASET, IMAGE_SIZE, MODEL, ROOT
from src.detector import annotate
from PIL import Image


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union else 0.0


def main():
    torch.set_num_threads(2)
    model = YOLO(str(MODEL))
    model.add_callback("on_val_start", lambda validator: torch.set_num_threads(2))
    model.add_callback("on_predict_start", lambda predictor: torch.set_num_threads(2))
    assert list(model.names.values()) == CLASSES
    output = ROOT / "results"
    # La mAP intègre une courbe précision-rappel à partir de scores très bas.
    metrics = model.val(data=str(DATASET / "dataset.yaml"), split="test", imgsz=IMAGE_SIZE,
                        batch=16, device="cpu", workers=0, conf=0.001, iou=0.5,
                        plots=True, project=str(output), name="test", exist_ok=True, verbose=False)
    images = sorted((DATASET / "images" / "test").glob("*.jpg"))
    predictions = model.predict([str(p) for p in images], batch=16, imgsz=IMAGE_SIZE,
                                conf=CONFIDENCE, iou=0.5, max_det=50, device="cpu", verbose=False)
    counts = np.zeros((len(CLASSES), 3), dtype=int)  # TP, FP, FN
    all_predictions = []
    for path, pred in zip(images, predictions):
        height, width = pred.orig_shape
        ground_truth = []
        # Des XML du dataset répètent certaines boîtes à l'identique.
        for line in sorted(set((DATASET / "labels" / "test" / (path.stem + ".txt")).read_text().splitlines())):
            cls, cx, cy, bw, bh = map(float, line.split())
            ground_truth.append((int(cls), [(cx-bw/2)*width, (cy-bh/2)*height, (cx+bw/2)*width, (cy+bh/2)*height]))
        matched = set()
        detections = []
        for box in sorted(pred.boxes, key=lambda b: float(b.conf.item()), reverse=True):
            cls = int(box.cls.item())
            coords = box.xyxy[0].cpu().tolist()
            options = [(iou(coords, gt), j) for j, (gt_cls, gt) in enumerate(ground_truth) if j not in matched and gt_cls == cls]
            best_iou, best_j = max(options, default=(0., -1))
            if best_iou >= 0.5:
                counts[cls, 0] += 1
                matched.add(best_j)
            else:
                counts[cls, 1] += 1
            detections.append({"class_id": cls, "class_name": CLASSES[cls], "confidence": float(box.conf.item()), "bbox": coords})
        for j, (cls, _) in enumerate(ground_truth):
            if j not in matched:
                counts[cls, 2] += 1
        all_predictions.append({"file": path.name, "detections": detections})
    per_class = {}
    for cls, (tp, fp, fn) in zip(CLASSES, counts):
        precision, recall = float(tp / max(tp + fp, 1)), float(tp / max(tp + fn, 1))
        per_class[cls] = {"tp": int(tp), "fp": int(fp), "fn": int(fn), "precision": precision,
                          "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-12)}
    manifest = json.loads((DATASET / "manifest.json").read_text())
    report = {"task": "industrial defect detection", "model": "YOLOv8n", "classes": CLASSES,
              "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
              "dataset_counts": {s: len(v) for s, v in manifest["splits"].items()}, "test_images": len(images),
              "test_map50": float(metrics.box.map50), "test_map50_95": float(metrics.box.map),
              "operating_point": {"confidence": CONFIDENCE, "matching_iou": 0.5, "nms_iou": 0.5,
                                  "precision_macro": float(np.mean([v["precision"] for v in per_class.values()])),
                                  "recall_macro": float(np.mean([v["recall"] for v in per_class.values()])),
                                  "f1_macro": float(np.mean([v["f1"] for v in per_class.values()]))},
              "per_class": per_class, "average_model_inference_ms": float(np.mean([p.speed["inference"] for p in predictions]))}
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "test_predictions.json").write_text(json.dumps(all_predictions, indent=2), encoding="utf-8")
    (output / "examples").mkdir(exist_ok=True)
    example_sources = {}
    # Exemples fixes déjà fournis : pas de sélection fondée sur le score de test.
    for entry in all_predictions:
        example = ROOT / "examples" / (entry["file"].rsplit("_", 1)[0] + ".jpg")
        if example.exists() and hashlib.sha256(example.read_bytes()).hexdigest() == hashlib.sha256((DATASET / "images" / "test" / entry["file"]).read_bytes()).hexdigest():
            annotate(Image.open(example).convert("RGB"), entry["detections"]).save(output / "examples" / (example.stem + ".png"))
            example_sources[example.name] = {"dataset": "NEU-DET version 1", "split": "test", "original_file": entry["file"], "sha256": hashlib.sha256(example.read_bytes()).hexdigest()}
    (ROOT / "examples" / "source.json").write_text(json.dumps(example_sources, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
