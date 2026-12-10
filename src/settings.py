from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
SEED = 42
IMAGE_SIZE = 320
CONFIDENCE = 0.25
DATASET = ROOT / "data" / "neu_yolo"
MODEL = ROOT / "models" / "defects_yolov8n.pt"
