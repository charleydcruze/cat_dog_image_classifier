# Cat, Dog or Neither Image Classifier: Backend (ONNX Runtime version)
#
# Serves a ResNet-18 exported to ONNX. No PyTorch at runtime, which keeps
# memory well inside Render's 512 MB free-tier limit.

import os

# Limit CPU thread pools before libraries initialise.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import asyncio
import base64
import io
import sys
from typing import Optional

import cv2
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fpdf import FPDF
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

import onnx_inference  # loads cat_dog_resnet18.onnx and fc_weights.npy

# OpenCV: don't spawn its own thread pool.
if hasattr(cv2, "setNumThreads"):
    cv2.setNumThreads(0)

# Reject absurdly large images (decompression bombs) before they are decoded.
Image.MAX_IMAGE_PIXELS = 40_000_000

app = FastAPI()

# CORS: only the deployed frontend may call this API.
# Add "http://localhost:8080" here when testing locally.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://charleydcruze.github.io"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Settings
ALLOWED_FILE_TYPES = {"image/jpeg", "image/jpg", "image/pjpeg", "image/png", "image/webp"}
ALLOWED_EXTENSIONS = (".jpeg", ".jpg", ".png", ".webp")
MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB (the frontend should shrink images before upload)
CONFIDENCE_THRESHOLD = 0.88
MEMORY_LIMIT_MB = 512.0

# Only one inference at a time: stops concurrent requests stacking up in RAM.
inference_lock = asyncio.Lock()


def get_rss_mb() -> float:
    """Resident memory of this process in MB."""
    try:
        if os.path.exists("/proc/self/status"):  # Linux (Render)
            with open("/proc/self/status", "r") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0
        import resource  # fallback: PEAK memory, fine for local testing
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024.0 * 1024.0) if sys.platform == "darwin" else peak / 1024.0
    except Exception:
        return 0.0


print(f"--- Backend ready. Memory after startup: {get_rss_mb():.1f} MB ---")


def make_label(class_id: int, confidence: float) -> str:
    """Maps the model output and confidence to the label shown to the user."""
    if confidence < CONFIDENCE_THRESHOLD:
        # Low-confidence cat/dog -> Neither. Low-confidence Other -> Uncertain.
        return "Neither Cat or Dog" if class_id in (0, 1) else "Uncertain"
    return {0: "Cat", 1: "Dog", 2: "Neither Cat or Dog"}[class_id]


class ReportData(BaseModel):
    label: str
    confidence: float
    class_id: int
    heatmap: Optional[str] = None


# Health & monitoring
@app.get("/")
def home():
    return {"status": "AI Backend is running smoothly."}


@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    return {"status": "ok"}


@app.get("/memory")
def get_memory_usage():
    mem_mb = round(get_rss_mb(), 2)
    return {
        "used_ram_mb": mem_mb,
        "limit_ram_mb": MEMORY_LIMIT_MB,
        "percentage_used": round(mem_mb / MEMORY_LIMIT_MB * 100, 2),
    }


# Image classification
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()

    # Validation
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty (0 bytes).")

    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File size exceeds the maximum of 5MB.")

    content_type = (file.content_type or "").lower()
    filename = (file.filename or "").lower()
    if content_type not in ALLOWED_FILE_TYPES and not filename.endswith(ALLOWED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. Please upload .jpg, .png or .webp files.",
        )

    # Inference (single decode, one request at a time, off the event loop)
    try:
        async with inference_lock:
            class_id, confidence, heatmap = await run_in_threadpool(
                onnx_inference.run, image_bytes
            )
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Corrupt or invalid image file. Please upload a valid image file.",
        )

    print(f"/predict done. Memory: {get_rss_mb():.1f} MB")

    return {
        "class_id": class_id,
        "label": make_label(class_id, confidence),
        "confidence": confidence,
        "heatmap": heatmap,
    }


# PDF report
@app.post("/download-report")
async def download_report(data: ReportData):
    try:
        # fpdf's built-in Helvetica font only supports Latin-1 characters.
        label = (data.label or "N/A")[:60].encode("latin-1", "replace").decode("latin-1")
        confidence_str = (
            f"{data.confidence * 100:.2f}%" if data.confidence <= 1.0 else f"{data.confidence:.2f}%"
        )

        pdf = FPDF()
        pdf.add_page()

        pdf.set_font("Helvetica", "B", 18)
        pdf.cell(0, 12, "AI Image Classification Report", new_x="LMARGIN", new_y="NEXT", align="C")
        pdf.ln(8)

        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "1. Classification Summary", new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", "", 11)
        pdf.cell(0, 7, f" - Predicted Class: {label}", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 7, f" - Confidence Score: {confidence_str}", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 7, f" - Class ID: {data.class_id}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(8)

        if data.heatmap:
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 8, "2. Grad-CAM Heatmap Image", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(4)

            b64 = data.heatmap.split(",", 1)[1] if "," in data.heatmap else data.heatmap
            pdf.image(io.BytesIO(base64.b64decode(b64)), x=35, w=140)

        pdf_bytes = bytes(pdf.output())

        safe_name = "".join(c if c.isalnum() else "_" for c in label) or "Report"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}_Classification_Report.pdf"'},
        )

    except Exception as e:
        print(f"Error generating PDF: {e}")
        raise HTTPException(status_code=500, detail=f"PDF generation failed: {e}")
