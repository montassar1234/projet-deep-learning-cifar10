from io import BytesIO
from pathlib import Path
import json

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image, ImageDraw
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "defect_resnet18.pt"
app = FastAPI(title="Industrial Defect Inspection API", version="1.0.0")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
class_names = []
preprocess = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

def load_model():
    global model, class_names
    if not MODEL_PATH.exists():
        return
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    class_names = checkpoint["class_names"]
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()

load_model()

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "classes": class_names, "device": str(device)}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(503, "Modèle absent. Lancez scripts/train.py avant l'inférence.")
    image = Image.open(BytesIO(await file.read())).convert("RGB")
    with torch.inference_mode():
        scores = torch.softmax(model(preprocess(image).unsqueeze(0).to(device)), dim=1)[0]
    index = int(scores.argmax())
    return {"filename": file.filename, "prediction": class_names[index], "confidence": round(float(scores[index]), 4), "probabilities": {n: round(float(scores[i]), 4) for i, n in enumerate(class_names)}}

@app.post("/annotated")
async def annotated(file: UploadFile = File(...)):
    raw = await file.read()
    image = Image.open(BytesIO(raw)).convert("RGB")
    if model is None:
        raise HTTPException(503, "Modèle absent. Lancez scripts/train.py avant l'inférence.")
    with torch.inference_mode():
        scores = torch.softmax(model(preprocess(image).unsqueeze(0).to(device)), dim=1)[0]
    index = int(scores.argmax())
    result = {"prediction": class_names[index], "confidence": float(scores[index])}
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width - 1, image.height - 1), outline="red" if result["prediction"] != "good" else "green", width=8)
    draw.text((15, 15), f"{result['prediction']} ({result['confidence']:.1%})", fill="red" if result["prediction"] != "good" else "green")
    output = BytesIO(); image.save(output, format="JPEG"); output.seek(0)
    return StreamingResponse(output, media_type="image/jpeg", headers={"X-Prediction": result["prediction"]})
