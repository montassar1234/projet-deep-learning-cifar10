"""Export portable du détecteur, en plus du checkpoint PyTorch."""
import sys
import os
from pathlib import Path
os.environ["YOLO_AUTOINSTALL"] = "false"
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.settings import IMAGE_SIZE, MODEL

if __name__ == "__main__":
    torch.set_num_threads(2)
    YOLO(str(MODEL)).export(format="torchscript", imgsz=IMAGE_SIZE, device="cpu", optimize=False)
