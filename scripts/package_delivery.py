"""Archive uniquement le projet et les preuves de livraison, jamais les caches."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.settings import MODEL, ROOT


def package():
    required = [MODEL, ROOT / "models/defects_yolov8n.torchscript", ROOT / "results/metrics.json", ROOT / "results/qa_summary.json", ROOT / "QA_FINAL.md", ROOT / "frontend/dist/index.html"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Livrable incomplet : {path}")
    qa = json.loads((ROOT / "results/qa_summary.json").read_text())
    if not qa["passed"] or qa["model_sha256"] != hashlib.sha256(MODEL.read_bytes()).hexdigest():
        raise ValueError("QA final absent, en échec ou correspondant à un autre modèle")
    files = [p for p in ROOT.iterdir() if p.is_file() and (p.suffix in {".md", ".txt", ".py", ".yml"} or p.name in {"Dockerfile", ".gitignore", ".dockerignore"})]
    for directory in ("api", "src", "scripts", "tests", "examples", "results"):
        files.extend(p for p in (ROOT / directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    files.extend([MODEL, ROOT / "models/defects_yolov8n.torchscript"])
    for directory in ("src", "dist", "tests"):
        files.extend(p for p in (ROOT / "frontend" / directory).rglob("*") if p.is_file())
    files.extend(p for p in (ROOT / "frontend").iterdir() if p.is_file() and p.suffix in {".json", ".js", ".html"})
    files = sorted(set(files))
    manifest = {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (ROOT / "LIVRABLE_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    archive_path = ROOT.parent / "Rendu_Defauts_Industriels_FINAL.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files + [ROOT / "LIVRABLE_MANIFEST.json"]:
            archive.write(path, "projet-defauts-industriels/" + path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        for path, digest in manifest.items():
            assert hashlib.sha256(archive.read("projet-defauts-industriels/" + path)).hexdigest() == digest
    print(json.dumps({"zip": str(archive_path), "bytes": archive_path.stat().st_size, "files": len(files)+1, "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    package()
