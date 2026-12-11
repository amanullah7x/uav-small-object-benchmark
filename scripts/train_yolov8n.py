"""Fine-tune YOLOv8n (COCO-pretrained) on VisDrone2019-DET train at imgsz 640.

    python scripts/train_yolov8n.py [--epochs 50] [--batch 16] [--time 2.5]

`--time` (hours) is optional. Note that in Ultralytics `time` does not just cap training: it re-plans the
epoch count to fill the budget. So leave it unset when the requested epochs fit in the budget anyway.
Output: runs/train/yolov8n_visdrone/weights/best.pt
"""
import argparse
import os

import yaml

from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--batch", type=int, default=16, help="16 fits 8 GB; 32 runs out of memory in the label assigner on dense VisDrone frames")
ap.add_argument("--time", type=float, default=None, help="hours; Ultralytics then fits the epochs to this budget")
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()

# configs/visdrone.yaml gives the dataset path relative to the repo; Ultralytics would resolve a relative path
# against its own datasets folder, so write a copy with the absolute path into runs/
cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/visdrone.yaml")))
cfg["path"] = os.path.join(ROOT, cfg["path"]) if not os.path.isabs(cfg["path"]) else cfg["path"]
os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
data_yaml = os.path.join(ROOT, "runs/visdrone_resolved.yaml")
yaml.safe_dump(cfg, open(data_yaml, "w"), sort_keys=False)

YOLO("yolov8n.pt").train(
    data=data_yaml, imgsz=640, epochs=a.epochs, batch=a.batch, time=a.time, workers=a.workers,
    seed=0, deterministic=False, amp=True, cos_lr=False, close_mosaic=10,
    project=os.path.join(ROOT, "runs/train"), name="yolov8n_visdrone", exist_ok=True, plots=True)
