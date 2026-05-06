import os
import io
import numpy as np
from PIL import Image

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

import keras  # keras 3.x  (pip install keras)

# ─────────────────────────────────────────────
#  MODEL PATH
#    Place  best_model.keras  in the same folder
#    as this file (STEGO_APP/best_model.keras)
# ─────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_model.keras")   # ← model lives here

# ── Load model once at startup ────────────────
print(f"[STEGO] Loading model from: {MODEL_PATH}")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"\n\n  Model not found at:\n    {MODEL_PATH}\n"
        "    Copy best_model.keras into the STEGO_APP folder and restart.\n"
    )

model = keras.saving.load_model(MODEL_PATH)
print("[STEGO] Model loaded ✓")
print(f"[STEGO] Input shape : {model.input_shape}")
print(f"[STEGO] Output shape: {model.output_shape}")

# ── FastAPI app ───────────────────────────────
app = FastAPI(
    title="STEGO – LSB Steganography Detector",
    description="Detects hidden LSB-encoded data in images using LSB_ResidualCNN.",
    version="1.0.0",
)

# Allow the HTML frontend (served from the same origin or localhost dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # tighten in production
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# ── Preprocessing ─────────────────────────────
IMG_SIZE = (128, 128)   # must match model input: [None, 128, 128, 3]

def preprocess(image_bytes: bytes) -> np.ndarray:
    """
    Resize image to 128×128, convert to RGB, normalise to [0, 1].
    Returns shape (1, 128, 128, 3) float32.
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0      # [128, 128, 3]
    return np.expand_dims(arr, axis=0)                 # [1, 128, 128, 3]


# ── Routes ────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    """Serve the frontend."""
    index_path = os.path.join(BASE_DIR, "templates", "index.html")
    return FileResponse(index_path)


@app.get("/health")
async def health():
    """Simple health check."""
    return {"status": "ok", "model": "LSB_ResidualCNN"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accept an image, run LSB_ResidualCNN, return prediction.

    Returns:
        {
            "score":      float,   # raw sigmoid output  (0.0 – 1.0)
            "label":      str,     # "STEGO" | "CLEAN"
            "confidence": float,   # percentage  (0 – 100)
            "message":    str      # human-readable summary
        }
    """
    # ── Validate content type ──────────────────
    allowed = {"image/jpeg", "image/png", "image/bmp", "image/tiff",
               "image/webp", "image/gif"}
    if file.content_type not in allowed:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {file.content_type}. "
                   f"Send one of: {', '.join(allowed)}"
        )

    # ── Read & preprocess ──────────────────────
    try:
        image_bytes = await file.read()
        tensor = preprocess(image_bytes)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Image processing failed: {exc}")

    # ── Inference ─────────────────────────────
    try:
        raw = model.predict(tensor, verbose=0)   # shape (1, 1)
        score = float(raw[0][0])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {exc}")

    # ── Build response ─────────────────────────
    is_stego   = score >= 0.5
    label      = "STEGO" if is_stego else "CLEAN"
    confidence = round(score * 100, 2) if is_stego else round((1 - score) * 100, 2)

    message = (
        f"Hidden data detected with {confidence:.1f}% confidence. "
        "LSB patterns deviate from natural image statistics."
        if is_stego else
        f"No hidden data detected. Image appears clean ({confidence:.1f}% confidence)."
    )

    return JSONResponse({
        "score":      round(score, 6),
        "label":      label,
        "confidence": confidence,
        "message":    message,
    })


# ── Serve static files (CSS / JS if separated) ──
static_dir = os.path.join(BASE_DIR, "static")
if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


# ── Dev entry point ───────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="localhost", port=8000)