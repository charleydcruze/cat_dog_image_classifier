# Run ONCE on a machine that has torch + torchvision + onnxruntime installed.
# Produces: cat_dog_resnet18.onnx and fc_weights.npy (both needed by the backend).
#
#   pip install onnx onnxruntime
#   python3 export_to_onnx.py

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

WEIGHTS = "cat_dog_resnet18.pth"
ONNX_PATH = "cat_dog_resnet18.onnx"

# Rebuild the exact architecture used in train.py / backend.py.
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 3)  # 0 = Cat, 1 = Dog, 2 = Other
model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
model.eval()


class ExportWrapper(nn.Module):
    """Returns the logits AND the layer4 feature maps (needed for the CAM heatmap)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        m = self.m
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        x = m.layer3(m.layer2(m.layer1(x)))
        features = m.layer4(x)                        # (N, 512, 7, 7)
        pooled = torch.flatten(m.avgpool(features), 1)
        logits = m.fc(pooled)                         # (N, 3)
        return logits, features


wrapper = ExportWrapper(model).eval()
dummy = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    wrapper,
    dummy,
    ONNX_PATH,
    input_names=["input"],
    output_names=["logits", "features"],
    opset_version=17,
    dynamo=False,  # classic exporter -> single self-contained .onnx file.
                   # (Remove this argument if your torch version rejects it.)
)

# Weights of the final layer: used to build the CAM heatmap without gradients.
np.save("fc_weights.npy", model.fc.weight.detach().numpy().astype(np.float32))

# Sanity check: ONNX output must match PyTorch.
import onnxruntime as ort

sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    ref_logits, ref_feats = wrapper(x)
onnx_logits, onnx_feats = sess.run(None, {"input": x.numpy()})

print("max logit difference:  ", float(np.abs(ref_logits.numpy() - onnx_logits).max()))
print("max feature difference:", float(np.abs(ref_feats.numpy() - onnx_feats).max()))
print("Differences should be tiny (around 1e-5 or smaller).")
