"""Test HTTP du conteneur réellement lancé (ou d'un serveur local)."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.settings import MODEL, ROOT


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8006")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "docker_qa.json")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=60) as client:
        health = client.get("/health")
        index = client.get("/")
        docs = client.get("/docs")
        sample = ROOT / "examples" / "scratches.jpg"
        prediction = client.post("/predict", files={"file": (sample.name, sample.read_bytes(), "image/jpeg")})
        invalid = client.post("/predict", files={"file": ("bad.jpg", b"bad", "image/jpeg")})
        result = {"passed": health.status_code == index.status_code == docs.status_code == prediction.status_code == 200 and invalid.status_code == 400,
                  "health": health.status_code, "frontend": index.status_code, "swagger": docs.status_code,
                  "predict": prediction.status_code, "invalid_image": invalid.status_code,
                  "detection_count": prediction.json().get("count"), "model_sha256": health.json().get("model_sha256")}
        result["passed"] = result["passed"] and result["detection_count"] > 0 and result["model_sha256"] == hashlib.sha256(MODEL.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)
