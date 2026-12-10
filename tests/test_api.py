from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import create_app
from src.settings import CLASSES, ROOT


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as instance:
        yield instance


def upload(client, path="/predict", content=None):
    content = (ROOT / "examples" / "scratches.jpg").read_bytes() if content is None else content
    return client.post(path, files={"file": ("surface.jpg", content, "image/jpeg")})


def test_health_and_schema(client):
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["model_loaded"]
    assert health.json()["classes"] == CLASSES
    spec = client.get("/openapi.json").json()
    assert "Prediction" in spec["components"]["schemas"]
    assert "Detection" in spec["components"]["schemas"]


def test_real_detections_and_coordinates(client):
    all_detections = []
    for path in sorted((ROOT / "examples").glob("*.jpg")):
        result = upload(client, content=path.read_bytes())
        assert result.status_code == 200
        data = result.json()
        assert data["count"] == len(data["detections"])
        assert data["image_width"] == data["image_height"] == 200
        for detection in data["detections"]:
            assert detection["class_name"] == CLASSES[detection["class_id"]]
            assert 0.25 <= detection["confidence"] <= 1
            x1, y1, x2, y2 = detection["bbox"]
            assert 0 <= x1 < x2 <= 200 and 0 <= y1 < y2 <= 200
            all_detections.append(detection)
    assert all_detections, "Le modèle doit localiser des défauts sur les vrais exemples"
    assert any((d["bbox"][2]-d["bbox"][0]) * (d["bbox"][3]-d["bbox"][1]) < 0.9*200*200 for d in all_detections)


@pytest.mark.parametrize("endpoint", ["/predict", "/annotated"])
@pytest.mark.parametrize("content", [b"", b"not an image"])
def test_invalid_image(client, endpoint, content):
    assert upload(client, endpoint, content).status_code == 400


def test_annotated_png(client):
    response = upload(client, "/annotated")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert Image.open(BytesIO(response.content)).size == (200, 200)


def test_non_square_image_coordinates(client):
    output = BytesIO()
    Image.open(ROOT / "examples" / "scratches.jpg").resize((320, 180)).save(output, format="JPEG")
    response = upload(client, content=output.getvalue())
    assert response.status_code == 200
    result = response.json()
    assert (result["image_width"], result["image_height"]) == (320, 180)
    for detection in result["detections"]:
        x1, y1, x2, y2 = detection["bbox"]
        assert 0 <= x1 < x2 <= 320 and 0 <= y1 < y2 <= 180


def test_threshold_and_missing_upload(client):
    assert client.post("/predict").status_code == 422
    assert upload(client, "/predict?confidence=2").status_code == 422


def test_limits_and_formats(client):
    assert upload(client, content=b"x" * (8*1024*1024+1)).status_code == 413
    output = BytesIO()
    Image.new("RGB", (5, 5)).save(output, format="GIF")
    assert upload(client, content=output.getvalue()).status_code == 415
    output = BytesIO()
    Image.new("RGB", (4001, 3000)).save(output, format="PNG")
    assert upload(client, content=output.getvalue()).status_code == 413


def test_cors_and_frontend(client):
    response = client.options("/predict", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert client.get("/").status_code == 200
    assert "<html" in client.get("/").text


def test_missing_model(tmp_path):
    with TestClient(create_app(model_path=tmp_path / "absent.pt")) as client:
        assert client.get("/health").status_code == 503
        assert upload(client).status_code == 503
