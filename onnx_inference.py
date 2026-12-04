# Torch-free inference for the Cat / Dog / Other classifier.
# Needs only: numpy, pillow, opencv-python-headless, onnxruntime.

import base64
import io

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Session options tuned for a small-memory container.
_opts = ort.SessionOptions()
_opts.intra_op_num_threads = 1
_opts.inter_op_num_threads = 1
_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
_opts.enable_cpu_mem_arena = False   # don't hoard memory between requests
_opts.enable_mem_pattern = False

session = ort.InferenceSession(
    "cat_dog_resnet18.onnx", sess_options=_opts, providers=["CPUExecutionProvider"]
)
fc_weights = np.load("fc_weights.npy")  # shape (3, 512)


def load_image(image_bytes: bytes) -> Image.Image:
    """Decode an upload without ever holding a full-resolution image in RAM."""
    img = Image.open(io.BytesIO(image_bytes))
    img.draft("RGB", (512, 512))   # JPEG only: decode at reduced size (big saving)
    img = img.convert("RGB")
    img.thumbnail((512, 512))
    return img


def preprocess(img: Image.Image):
    """Returns (rgb_224 in 0-1 for the overlay, model input of shape (1, 3, 224, 224))."""
    rgb = np.asarray(img.resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
    x = (rgb - MEAN) / STD
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)
    return rgb, x


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


def _cam_overlay(features: np.ndarray, class_id: int, rgb: np.ndarray) -> str:
    """CAM heatmap. For ResNet's avgpool -> fc head this equals Grad-CAM on layer4."""
    cam = np.tensordot(fc_weights[class_id], features[0], axes=(0, 0))  # (7, 7)
    cam = np.maximum(cam, 0)                                            # ReLU
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-7)
    cam = cv2.resize(cam, (224, 224))

    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    overlay = 0.5 * heat + 0.5 * rgb
    overlay = np.uint8(255 * overlay / overlay.max())

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")


def run(image_bytes: bytes):
    """Returns (class_id, confidence, heatmap_data_url)."""
    img = load_image(image_bytes)
    rgb, x = preprocess(img)
    logits, features = session.run(None, {"input": x})
    probs = _softmax(logits[0])
    class_id = int(probs.argmax())
    confidence = float(probs[class_id])
    return class_id, confidence, _cam_overlay(features, class_id, rgb)
