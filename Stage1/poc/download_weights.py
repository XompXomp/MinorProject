"""Download pretrained YOLOv8n and MobileNetV3-Small weights for offline PoC execution."""
import os
from pathlib import Path

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
TORCH_DIR = WEIGHTS_DIR / "torch"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
TORCH_DIR.mkdir(parents=True, exist_ok=True)

os.environ["TORCH_HOME"] = str(TORCH_DIR)
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import torchvision.models as models
from ultralytics import YOLO

print("Loading MobileNetV3-Small pretrained weights...")
_ = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
print("MobileNetV3-Small ready.")

yolo_path = WEIGHTS_DIR / "yolov8n.pt"
print(f"Loading YOLOv8n weights at {yolo_path}...")
_ = YOLO(str(yolo_path))
print("YOLOv8n ready.")
