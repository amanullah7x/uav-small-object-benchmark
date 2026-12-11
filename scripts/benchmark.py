"""Full-frame vs SAHI-sliced inference on VisDrone2019-DET val: COCO accuracy + end-to-end latency.

    python scripts/benchmark.py --model yolov8n=runs/train/yolov8n_visdrone/weights/best.pt \
                                --model yolov8s=weights/mshamrai_yolov8s-visdrone.pt

Modes (per model):
  full640        one forward pass on the whole image letterboxed to 640
  full1280       one forward pass at 1280
  sahi640        SAHI slices of 640x640 px with 0.2 overlap, no full-frame pass
  sahi640+full   the same slices plus one full-frame pass at 640 (SAHI "standard prediction")
SAHI merges slice predictions with class-wise NMS at IoU 0.5 (SAHI itself switches from its GREEDYNMM default
to NMS/IoU at low confidence thresholds, so NMS is used for both the accuracy and the timing pass to keep
them consistent) and runs one slice per forward pass (batch 1).

Accuracy: pycocotools on the original image resolution, conf 0.001, up to 300 detections per image, with
VisDrone ignored regions as crowd boxes (see tools/visdrone_to_coco.py). AP-small/medium/large use the COCO
area bins (<32^2, 32^2..96^2, >96^2 px in original pixels).

Timing: a separate pass at the deployment threshold (conf 0.25) so NMS cost is realistic. Batch 1, FP16,
CUDA, 20 warm-up images, then every val image. "End-to-end" = image already decoded in RAM (numpy) ->
final boxes in original coordinates: preprocessing, slicing, every forward pass, NMS and box merging.
JPEG decode from disk is excluded so the number reflects the detector, not the SSD.
"""
import argparse
import contextlib
import csv
import io
import json
import logging
import os
import time

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from sahi import AutoDetectionModel
from sahi.predict import get_prediction, get_sliced_prediction
from ultralytics import YOLO

logging.getLogger("sahi").setLevel(logging.ERROR)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODES = ["full640", "full1280", "sahi640", "sahi640+full"]


def run_mode(mode, yolo, sahi_model, img_bgr, conf):
    """Return (xyxy array, cls array, score array) for one image in original pixel coordinates."""
    if mode.startswith("full"):
        r = yolo.predict(img_bgr, imgsz=int(mode[4:]), conf=conf, iou=0.7, max_det=300, quantize=16,
                         device=0, verbose=False)[0]
        b = r.boxes
        return b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()
    sahi_model.confidence_threshold = conf
    res = get_sliced_prediction(
        img_bgr[:, :, ::-1].copy(), sahi_model, slice_height=640, slice_width=640, overlap_height_ratio=0.2,
        overlap_width_ratio=0.2, perform_standard_pred=(mode == "sahi640+full"),
        postprocess_type="NMS", postprocess_match_metric="IOU", postprocess_match_threshold=0.5,
        postprocess_class_agnostic=False, verbose=0)
    ops = res.object_prediction_list
    if not ops:
        return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)
    xyxy = np.array([o.bbox.to_xyxy() for o in ops], dtype=float)
    cls = np.array([o.category.id for o in ops], dtype=int)
    sc = np.array([o.score.value for o in ops], dtype=float)
    return xyxy, cls, sc


def coco_eval(gt, dets):
    if not dets:
        return {k: 0.0 for k in ("mAP50_95", "mAP50", "AP_small", "AP_medium", "AP_large")}
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes(dets), "bbox")
        ev.params.maxDets = [1, 10, 300]  # stats use the last entry -> 300 dets per image
        ev.evaluate()
        ev.accumulate()
    # precision[iou, recall, class, area(all, small, medium, large), maxDets] -> use maxDets = 300 everywhere
    p = ev.eval["precision"][..., -1]

    def ap(t=slice(None), a=0):
        v = p[t, :, :, a]
        v = v[v > -1]
        return float(v.mean()) if v.size else 0.0

    return {"mAP50_95": ap(), "mAP50": ap(0), "AP_small": ap(a=1), "AP_medium": ap(a=2), "AP_large": ap(a=3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=path/to/weights.pt")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--images", default=os.path.join(ROOT, "datasets/VisDrone/VisDrone2019-DET-val/images"))
    ap.add_argument("--gt", default=os.path.join(ROOT, "data/visdrone_val_coco.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N images")
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "detections"), exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(a.gt)
    ims = gt.dataset["images"][: a.limit or None]
    gt_sub = gt
    if a.limit:  # evaluate on the subset only
        d = dict(gt.dataset)
        ids = {im["id"] for im in ims}
        d["images"], d["annotations"] = ims, [x for x in gt.dataset["annotations"] if x["image_id"] in ids]
        with contextlib.redirect_stdout(io.StringIO()):
            gt_sub = COCO()
            gt_sub.dataset = d
            gt_sub.createIndex()

    print(f"loading {len(ims)} images into RAM", flush=True)
    imgs = [cv2.imread(os.path.join(a.images, im["file_name"])) for im in ims]

    csv_path = os.path.join(a.out, "results.csv")
    rows = list(csv.DictReader(open(csv_path))) if os.path.exists(csv_path) else []
    for spec in a.model:
        name, path = spec.split("=", 1)
        yolo = YOLO(path)
        sahi_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics", model=yolo, confidence_threshold=0.001, device="cuda:0",
            image_size=640)
        if hasattr(sahi_model.model, "overrides"):
            sahi_model.model.overrides.update(quantize=16, max_det=300, iou=0.7)
        for mode in a.modes.split(","):
            # accuracy pass
            dets, t0 = [], time.time()
            for im, img in zip(ims, imgs):
                xyxy, cls, sc = run_mode(mode, yolo, sahi_model, img, conf=0.001)
                keep = cls < 10  # drop an 11th "others" class some public checkpoints carry
                if mode.startswith("sahi") and len(sc) > 300:  # same per-image cap as full-frame
                    keep &= sc >= np.sort(sc)[-300]
                for (x1, y1, x2, y2), c, p in zip(xyxy[keep], cls[keep], sc[keep]):
                    dets.append({"image_id": im["id"], "category_id": int(c), "score": float(p),
                                 "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]})
            json.dump(dets, open(os.path.join(a.out, "detections", f"{name}_{mode}.json"), "w"))
            acc = coco_eval(gt_sub, dets)
            print(f"{name} {mode}: acc pass {time.time() - t0:.0f}s  " +
                  " ".join(f"{k}={v:.3f}" for k, v in acc.items()), flush=True)

            # timing pass (deployment threshold)
            for img in imgs[: a.warmup]:
                run_mode(mode, yolo, sahi_model, img, conf=0.25)
            lat = []
            for img in imgs:
                torch.cuda.synchronize()
                t = time.perf_counter()
                run_mode(mode, yolo, sahi_model, img, conf=0.25)
                torch.cuda.synchronize()
                lat.append((time.perf_counter() - t) * 1000)
            ms = float(np.mean(lat))
            print(f"{name} {mode}: {ms:.1f} ms/img (p50 {np.median(lat):.1f}, p95 {np.percentile(lat, 95):.1f})"
                  f"  {1000 / ms:.1f} FPS", flush=True)
            row = {"model": name, "weights": os.path.relpath(path, ROOT) if path.startswith(ROOT) else
                   os.path.basename(path), "mode": mode, "images": len(ims),
                   **{k: round(v, 4) for k, v in acc.items()},
                   "ms_per_img": round(ms, 2), "ms_p50": round(float(np.median(lat)), 2),
                   "ms_p95": round(float(np.percentile(lat, 95)), 2), "fps": round(1000 / ms, 2)}
            rows = [r for r in rows if not (r["model"] == name and r["mode"] == mode)] + [row]
            with open(csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
