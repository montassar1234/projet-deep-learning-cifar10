"""Vérifie l'environnement installé et les formats d'export avec les vrais poids."""
import json
import subprocess
import sys
import os
from pathlib import Path
from io import BytesIO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["YOLO_AUTOINSTALL"] = "false"
import torch
from fastapi.testclient import TestClient
from PIL import Image
from ultralytics import YOLO
from api.main import create_app
from src.settings import CONFIDENCE, IMAGE_SIZE, MODEL, ROOT


def main():
    torch.set_num_threads(2)
    dependencies = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    with TestClient(create_app()) as client:
        health = client.get("/health")
        sample = ROOT / "examples" / "scratches.jpg"
        response = client.post("/predict", files={"file": (sample.name, sample.read_bytes(), "image/jpeg")})
    install = {"passed": dependencies.returncode == 0 and health.status_code == response.status_code == 200,
               "python": sys.version.split()[0], "torch": torch.__version__, "pip_check": dependencies.stdout.strip(),
               "health_status": health.status_code, "prediction_status": response.status_code}
    (ROOT / "results" / "installation_qa.json").write_text(json.dumps(install, indent=2), encoding="utf-8")
    original = YOLO(str(MODEL))
    exported = YOLO(str(MODEL.with_suffix(".torchscript")), task="detect")
    image = Image.open(sample).convert("RGB")
    first = original.predict(image, conf=CONFIDENCE, iou=0.5, imgsz=IMAGE_SIZE, device="cpu", verbose=False)[0]
    second = exported.predict(image, conf=CONFIDENCE, iou=0.5, imgsz=IMAGE_SIZE, device="cpu", verbose=False)[0]
    # Tolérance numérique : le tracé peut réordonner des calculs flottants.
    equal = len(first.boxes) == len(second.boxes) and torch.allclose(first.boxes.data, second.boxes.data, atol=0.1, rtol=0.01)
    export = {"passed": bool(equal), "detections_pytorch": len(first.boxes), "detections_torchscript": len(second.boxes), "atol": 0.1, "rtol": 0.01}
    (ROOT / "results" / "export_qa.json").write_text(json.dumps(export, indent=2), encoding="utf-8")
    print(json.dumps({"installation": install, "export": export}, indent=2))
    if not install["passed"] or not export["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
