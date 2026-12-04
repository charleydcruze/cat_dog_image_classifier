# LOCAL USE ONLY. Checks that the new ONNX + CAM pipeline matches the old
# PyTorch + pytorch-grad-cam pipeline on a real image.
#
#   python3 compare_torch_vs_onnx.py path/to/test_image.jpg
#
# Needs: cat_dog_resnet18.pth, cat_dog_resnet18.onnx, fc_weights.npy,
#        onnx_inference.py in the current folder, plus requirements-train.txt.

import base64
import io
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import models, transforms

import onnx_inference

path = sys.argv[1]
image_bytes = open(path, "rb").read()

# Old pipeline (as in the previous backend.py)
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 3)
model.load_state_dict(torch.load("cat_dog_resnet18.pth", map_location="cpu", weights_only=True))
model.eval()
cam = GradCAM(model=model, target_layers=[model.layer4[-1]])

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
image.thumbnail((512, 512))
rgb_img = np.float32(image.resize((224, 224))) / 255.0
tensor = transform(image).unsqueeze(0)

with torch.no_grad():
    probs_old = F.softmax(model(tensor), dim=1)[0].numpy()
class_old = int(probs_old.argmax())

grayscale = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(class_old)])[0]
vis_old = show_cam_on_image(rgb_img, grayscale, use_rgb=True)

# New pipeline
class_new, conf_new, data_url = onnx_inference.run(image_bytes)
jpg = np.frombuffer(base64.b64decode(data_url.split(",", 1)[1]), dtype=np.uint8)
vis_new = cv2.cvtColor(cv2.imdecode(jpg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

# Report
print(f"Old: class {class_old}, confidence {probs_old[class_old]:.4f}")
print(f"New: class {class_new}, confidence {conf_new:.4f}")
print(f"Confidence difference: {abs(probs_old[class_old] - conf_new):.5f}  (expect < 0.001)")

diff = np.abs(vis_old.astype(np.float32) - vis_new.astype(np.float32)).mean()
print(f"Mean heatmap pixel difference: {diff:.2f} / 255  (expect a small number, roughly < 5)")

cv2.imwrite("compare_old.jpg", cv2.cvtColor(vis_old, cv2.COLOR_RGB2BGR))
cv2.imwrite("compare_new.jpg", cv2.cvtColor(vis_new, cv2.COLOR_RGB2BGR))
print("Saved compare_old.jpg and compare_new.jpg: open both and check they look the same.")
