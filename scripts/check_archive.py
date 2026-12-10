"""Vérifie les empreintes du ZIP puis teste une extraction indépendante."""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.settings import ROOT


def main():
    archive_path = ROOT.parent / "Rendu_Defauts_Industriels_FINAL.zip"
    extraction_parent = ROOT.parent / "qa_extractions"
    extraction_parent.mkdir(exist_ok=True)
    target = Path(tempfile.mkdtemp(prefix="defects-qa-", dir=extraction_parent)).resolve()
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            path = (target / name).resolve()
            assert path.is_relative_to(target), f"Chemin d'archive interdit : {name}"
            assert not set(Path(name).parts).intersection({".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", "data", "runs", "logs"})
        archive.extractall(target)
    project = target / "projet-defauts-industriels"
    manifest = json.loads((project / "LIVRABLE_MANIFEST.json").read_text())
    for name, digest in manifest.items():
        assert hashlib.sha256((project / name).read_bytes()).hexdigest() == digest, name
    # Vérifier les liens locaux du README, du rapport et du contrôle QA.
    for document in project.glob("*.md"):
        for link in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', document.read_text(encoding="utf-8")):
            if not link.startswith(("http://", "https://", "#")):
                assert (document.parent / link.split("#")[0]).exists(), f"Lien cassé : {link}"
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    run = subprocess.run([sys.executable, "-X", "utf8", "-m", "pytest", "-q"], cwd=project,
                         capture_output=True, text=True, encoding="utf-8", env=environment)
    print(run.stdout)
    if run.returncode:
        print(run.stderr)
        raise SystemExit(run.returncode)
    report = {"passed": True, "files_verified": len(manifest), "extracted_pytest_returncode": run.returncode,
              "model_sha256": hashlib.sha256((project / "models/defects_yolov8n.pt").read_bytes()).hexdigest(),
              "local_markdown_links": "valid", "excluded_caches_and_datasets": True}
    (ROOT / "results/archive_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
