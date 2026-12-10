"""Convertit les annotations VOC et conserve un test indépendant."""
import argparse
import hashlib
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.settings import CLASSES, DATASET, ROOT, SEED


def parse_annotation(path):
    tree = ET.parse(path).getroot()
    width, height = int(tree.findtext("size/width")), int(tree.findtext("size/height"))
    objects = []
    for obj in tree.findall("object"):
        class_id = CLASSES.index(obj.findtext("name"))
        box = obj.find("bndbox")
        # VOC commence à 1 ; YOLO attend des centres et tailles normalisés.
        x1 = max(0, int(box.findtext("xmin")) - 1)
        y1 = max(0, int(box.findtext("ymin")) - 1)
        x2 = min(width, int(box.findtext("xmax")))
        y2 = min(height, int(box.findtext("ymax")))
        if not (x2 > x1 and y2 > y1):
            raise ValueError(f"Boîte invalide : {path}")
        objects.append((class_id, (x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height))
    if not objects:
        raise ValueError(f"Annotation vide : {path}")
    return objects


def prepare(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    pools = {}
    # Certains XML Kaggle sont rangés dans l'autre sous-dossier : associer par nom.
    annotation_files = sorted(source.rglob("*.xml"))
    annotations = {p.stem: p for p in annotation_files}
    if len(annotations) != len(annotation_files):
        raise ValueError("Noms d'annotations XML dupliqués")
    for original_split in ("train", "validation"):
        records = []
        for class_name in CLASSES:
            for image in sorted((source / original_split / "images" / class_name).glob("*.jpg")):
                records.append({"image": image, "annotation": annotations[image.stem], "class": class_name})
        if not records:
            raise ValueError(f"Dataset introuvable : {source / original_split}")
        pools[original_split] = records
    # Dédupliquer AVANT le découpage ; le test officiel reste prioritaire.
    unique_hashes = set()
    excluded_duplicates = []
    for split_name in ("validation", "train"):
        unique_records = []
        for record in pools[split_name]:
            digest = hashlib.sha256(record["image"].read_bytes()).hexdigest()
            if digest in unique_hashes:
                excluded_duplicates.append(record["image"].name)
                continue
            unique_hashes.add(digest)
            unique_records.append(record)
        pools[split_name] = unique_records
    train, val = train_test_split(pools["train"], test_size=0.2, stratify=[r["class"] for r in pools["train"]], random_state=SEED)
    splits = {"train": train, "val": val, "test": pools["validation"]}
    manifest = {"dataset": "kaustubhdikshit/neu-surface-defect-database", "version": 1, "seed": SEED, "classes": CLASSES, "excluded_duplicates": excluded_duplicates, "splits": {}}
    seen = {}
    for split, records in splits.items():
        entries = []
        for record in sorted(records, key=lambda r: r["image"].name):
            digest = hashlib.sha256(record["image"].read_bytes()).hexdigest()
            if digest in seen:
                raise ValueError(f"Image dupliquée entre {seen[digest]} et {split}")
            seen[digest] = split
            labels = parse_annotation(record["annotation"])
            entries.append({"file": record["image"].name, "class": record["class"], "sha256": digest, "objects": len(labels)})
        manifest["splits"][split] = entries
    manifest_path = output / "manifest.json"
    # Refuser un autre découpage évite les fuites après une nouvelle préparation.
    if output.exists() and any(output.iterdir()):
        if not manifest_path.exists() or json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(f"{output} contient un autre découpage. Utilisez un dossier vide.")
        for split, entries in manifest["splits"].items():
            expected = {r["file"] for r in entries}
            if {p.name for p in (output / "images" / split).glob("*.jpg")} != expected:
                raise ValueError("Contenu inattendu dans le dataset préparé")
    for split, records in splits.items():
        images_dir, labels_dir = output / "images" / split, output / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        for record in records:
            shutil.copy2(record["image"], images_dir / record["image"].name)
            lines = [" ".join([str(row[0]), *[f"{v:.8f}" for v in row[1:]]]) for row in parse_annotation(record["annotation"])]
            (labels_dir / (record["image"].stem + ".txt")).write_text("\n".join(lines) + "\n")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    config = {"path": output.as_posix(), "train": "images/train", "val": "images/val", "test": "images/test", "names": dict(enumerate(CLASSES))}
    (output / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print({split: len(records) for split, records in splits.items()})
    return output / "dataset.yaml"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "data" / "raw" / "NEU-DET")
    parser.add_argument("--output", type=Path, default=DATASET)
    args = parser.parse_args()
    prepare(args.source, args.output)
