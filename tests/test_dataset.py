import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from scripts.prepare_dataset import parse_annotation, prepare
from src.settings import ROOT


def write_source(tmp_path):
    from PIL import Image
    for split in ("train", "validation"):
        for cls in ("crazing", "scratches"):
            for i in range(5):
                stem = f"{cls}_{split}_{i}"
                image = tmp_path / split / "images" / cls / (stem + ".jpg")
                image.parent.mkdir(parents=True, exist_ok=True)
                # Des images distinctes dans chaque split.
                value = i*20 + (100 if split == "validation" else 0)
                Image.new("RGB", (20, 20), (value, 100 if cls == "crazing" else 200, 0)).save(image)
                xml = tmp_path / split / "annotations" / (stem + ".xml")
                xml.parent.mkdir(parents=True, exist_ok=True)
                xml.write_text(f'<annotation><size><width>20</width><height>20</height></size><object><name>{cls}</name><bndbox><xmin>2</xmin><ymin>3</ymin><xmax>10</xmax><ymax>12</ymax></bndbox></object></annotation>')


def test_voc_to_yolo_and_stable_split(tmp_path, monkeypatch):
    source, output = tmp_path / "raw", tmp_path / "prepared"
    write_source(source)
    # Les artefacts de ce test restent dans son dossier temporaire.
    monkeypatch.setattr("scripts.prepare_dataset.ROOT", tmp_path)
    prepare(source, output)
    first = (output / "manifest.json").read_bytes()
    prepare(source, output)
    assert (output / "manifest.json").read_bytes() == first
    manifest = json.loads(first)
    hashes = [r["sha256"] for records in manifest["splits"].values() for r in records]
    assert len(hashes) == len(set(hashes))
    label = parse_annotation(next(source.rglob("*.xml")))[0]
    assert label[1:] == pytest.approx((0.275, 0.35, 0.45, 0.5))
    (output / "images" / "train" / "intrus.jpg").write_bytes(b"x")
    with pytest.raises(ValueError, match="inattendu"):
        prepare(source, output)


def test_delivered_manifest_has_no_leakage():
    manifest = json.loads((ROOT / "results" / "dataset_manifest.json").read_text())
    sets = [set(row["sha256"] for row in entries) for entries in manifest["splits"].values()]
    assert len(manifest["splits"]["test"]) == 360
    assert all(not a.intersection(b) for i, a in enumerate(sets) for b in sets[i+1:])
