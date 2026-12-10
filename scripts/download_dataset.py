"""Téléchargement de la version 1 puis préparation YOLO sans étapes manuelles."""
import sys
from pathlib import Path
import kagglehub

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_dataset import prepare
from src.settings import DATASET


if __name__ == "__main__":
    source = Path(kagglehub.dataset_download("kaustubhdikshit/neu-surface-defect-database/versions/1"))
    prepare(source / "NEU-DET", DATASET)
