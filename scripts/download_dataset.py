"""Télécharge le dataset NEU depuis Kaggle avec kagglehub."""
import shutil
from pathlib import Path
import kagglehub

target = Path("data/raw")
source = Path(kagglehub.dataset_download("kaustubhdikshit/neu-surface-defect-database"))
target.mkdir(parents=True, exist_ok=True)
for item in source.iterdir():
    destination = target / item.name
    if item.is_dir(): shutil.copytree(item, destination, dirs_exist_ok=True)
    else: shutil.copy2(item, destination)
print(f"Dataset téléchargé dans {target.resolve()}")
