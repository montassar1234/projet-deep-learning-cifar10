from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
import hashlib
import warnings

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from src.detector import DefectDetector, annotate
from src.settings import CLASSES, CONFIDENCE, MODEL, ROOT

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 12_000_000
ERROR_RESPONSES = {400: {"description": "Image vide ou endommagée"}, 413: {"description": "Image trop grande"},
                   415: {"description": "Format non supporté"}, 503: {"description": "Poids du modèle absents"}}


class Detection(BaseModel):
    class_id: int = Field(ge=0, le=5)
    class_name: str
    confidence: float = Field(ge=0, le=1)
    bbox: tuple[float, float, float, float] = Field(description="x1,y1,x2,y2 en pixels dans l'image orientée")


class Prediction(BaseModel):
    image_width: int
    image_height: int
    detections: list[Detection]
    count: int
    confidence_threshold: float
    model_version: str
    inference_ms: float


class Health(BaseModel):
    status: str
    model_loaded: bool
    classes: list[str]
    device: str
    model_sha256: str | None


def read_image(file):
    raw = file.file.read(MAX_BYTES + 1)
    if not raw:
        raise HTTPException(400, "Le fichier est vide.")
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "L'image dépasse 8 Mo.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(BytesIO(raw))
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise HTTPException(415, "Formats acceptés : JPEG, PNG et WebP.")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "L'image dépasse 12 millions de pixels.")
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(413, "Dimensions d'image trop importantes.")
    # Ultralytics tente un décodeur HEIF optionnel après un échec Pillow.
    except (UnidentifiedImageError, OSError, ValueError, EOFError, SyntaxError, ImportError):
        raise HTTPException(400, "Fichier image invalide ou endommagé.")


def create_app(model_path=MODEL, frontend_dir=ROOT / "frontend" / "dist"):
    @asynccontextmanager
    async def lifespan(app):
        app.state.detector = DefectDetector(model_path) if Path(model_path).is_file() else None
        app.state.model_sha256 = hashlib.sha256(Path(model_path).read_bytes()).hexdigest() if app.state.detector else None
        yield

    app = FastAPI(title="Détection de défauts industriels", version="2.0.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                       allow_methods=["GET", "POST"], allow_headers=["*"])

    def get_detector():
        if app.state.detector is None:
            raise HTTPException(503, "Modèle absent. Placez les poids dans models/defects_yolov8n.pt.")
        return app.state.detector

    @app.get("/health", response_model=Health)
    def health(response: Response):
        loaded = app.state.detector is not None
        if not loaded:
            response.status_code = 503
        return {"status": "ok" if loaded else "degraded", "model_loaded": loaded, "classes": CLASSES, "device": "cpu", "model_sha256": app.state.model_sha256}

    @app.post("/predict", response_model=Prediction, responses=ERROR_RESPONSES)
    def predict(file: UploadFile = File(...), confidence: float = Query(CONFIDENCE, ge=0.05, le=0.95)):
        image = read_image(file)
        return get_detector().predict(image, confidence)

    @app.post("/annotated", responses={200: {"content": {"image/png": {}}}, **ERROR_RESPONSES}, response_class=Response)
    def annotated(file: UploadFile = File(...), confidence: float = Query(CONFIDENCE, ge=0.05, le=0.95)):
        image = read_image(file)
        result = get_detector().predict(image, confidence)
        output = BytesIO()
        annotate(image, result["detections"]).save(output, format="PNG")
        return Response(output.getvalue(), media_type="image/png")

    app.mount("/examples", StaticFiles(directory=ROOT / "examples"), name="examples")
    if Path(frontend_dir).is_dir():
        app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
    return app


app = create_app()
