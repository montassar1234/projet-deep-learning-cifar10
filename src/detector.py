"""Une seule implémentation d'inférence pour l'API et les tests."""
import threading
import time
import os

# L'API doit fonctionner hors ligne ; les formats HEIF ne sont pas acceptés.
os.environ["YOLO_AUTOINSTALL"] = "false"

import torch
from PIL import ImageDraw
from ultralytics import YOLO

from src.settings import CLASSES, CONFIDENCE, IMAGE_SIZE

COLORS = ["#f97316", "#0ea5e9", "#a855f7", "#10b981", "#ef4444", "#eab308"]


class DefectDetector:
    def __init__(self, path):
        torch.set_num_threads(2)
        self.model = YOLO(str(path))
        # Le backend réinitialise ses threads lors du premier appel ; limiter ensuite.
        self.model.add_callback("on_predict_start", lambda predictor: torch.set_num_threads(2))
        if [self.model.names[i] for i in range(len(self.model.names))] != CLASSES:
            raise ValueError("Classes du modèle incompatibles avec NEU-DET")
        self.lock = threading.Lock()

    def predict(self, image, confidence=CONFIDENCE):
        start = time.perf_counter()
        # Ultralytics garde un prédicteur interne : sérialiser les appels concurrents.
        with self.lock:
            result = self.model.predict(image, imgsz=IMAGE_SIZE, conf=confidence, iou=0.5,
                                        max_det=50, device="cpu", verbose=False)[0]
        detections = []
        for box in result.boxes:
            class_id = int(box.cls.item())
            coordinates = box.xyxy[0].cpu().tolist()
            x1, y1, x2, y2 = coordinates
            bbox = [max(0., min(float(image.width), x1)), max(0., min(float(image.height), y1)),
                    max(0., min(float(image.width), x2)), max(0., min(float(image.height), y2))]
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            bbox = [round(v, 3) for v in bbox]
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            detections.append({"class_id": class_id, "class_name": CLASSES[class_id],
                               "confidence": round(float(box.conf.item()), 6),
                               "bbox": bbox})
        return {"image_width": image.width, "image_height": image.height,
                "detections": detections, "count": len(detections),
                "confidence_threshold": confidence, "model_version": "neu-yolov8n-v1",
                "inference_ms": round(1000 * (time.perf_counter() - start), 2)}


def annotate(image, detections):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    for detection in detections:
        color = COLORS[detection["class_id"]]
        x1, y1, x2, y2 = detection["bbox"]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        label = f"{detection['class_name']} {detection['confidence']:.0%}"
        draw.text((x1 + 2, max(0, y1 - 12)), label, fill=color, stroke_width=0)
    return image
