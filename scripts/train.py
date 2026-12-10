"""Apprentissage supervisé des classes et des coordonnées des défauts."""
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
import numpy as np
import torch
from ultralytics import YOLO, settings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.settings import DATASET, IMAGE_SIZE, MODEL, ROOT, SEED


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default="neu_yolov8n")
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    settings.update({"sync": False, "mlflow": False, "wandb": False, "tensorboard": False})
    model = YOLO(str(ROOT / "yolov8n.pt"))
    model.train(data=str(DATASET / "dataset.yaml"), epochs=args.epochs, imgsz=IMAGE_SIZE,
                batch=args.batch, device=args.device, workers=0, seed=SEED, deterministic=True,
                optimizer="AdamW", lr0=0.001, patience=8, amp=False, cache=False,
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.2, fliplr=0.5, flipud=0.5,
                mosaic=0.3, close_mosaic=5, degrees=0.0, translate=0.1, scale=0.3,
                project=str(ROOT / "runs"), name=args.name, exist_ok=False, plots=True)
    run = Path(model.trainer.save_dir)
    MODEL.parent.mkdir(exist_ok=True)
    shutil.copy2(run / "weights" / "best.pt", MODEL)
    for filename in ("results.csv", "args.yaml", "results.png"):
        if (run / filename).exists():
            shutil.copy2(run / filename, ROOT / "results" / filename)
    import ultralytics
    metadata = {"seed": SEED, "image_size": IMAGE_SIZE, "requested_epochs": args.epochs,
                "initial_weights": "yolov8n.pt", "torch": torch.__version__, "ultralytics": ultralytics.__version__,
                "device": args.device, "selection": "best validation fitness (Ultralytics)",
                "dataset_manifest_sha256": hashlib.sha256((DATASET / "manifest.json").read_bytes()).hexdigest()}
    (ROOT / "results" / "training.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Modèle sélectionné sur validation : {MODEL}", flush=True)


if __name__ == "__main__":
    main()
