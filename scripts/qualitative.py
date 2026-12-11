"""Side-by-side crops: full-frame (640) vs SAHI (640 tiles + full frame) on dense small-object scenes.

    python scripts/qualitative.py --model yolov8n --n 3

Uses the saved detections from scripts/benchmark.py (results/detections/*.json), so no GPU is needed.
Scenes are picked automatically: the val images with the most small ground-truth objects (< 32x32 px).
Each panel shows detections with score >= 0.3; green = matches a ground-truth box (IoU >= 0.5, same class),
red = no match. The header gives true positives / ground-truth small objects in the image.
"""
import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(a[0], b[0])), max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def draw(img, dets, gts, thr, title):
    out = img.copy()
    used, tp_small = set(), 0
    for d in sorted(dets, key=lambda d: -d["score"]):
        if d["score"] < thr:
            continue
        best, bi = 0.5, None
        for j, g in enumerate(gts):
            if j in used or g["category_id"] != d["category_id"]:
                continue
            v = iou(d["bbox"], g["bbox"])
            if v >= best:
                best, bi = v, j
        ok = bi is not None
        if ok:
            used.add(bi)
            tp_small += gts[bi]["area"] < 32 ** 2
        x, y, w, h = map(int, d["bbox"])
        cv2.rectangle(out, (x, y), (x + w, y + h), (60, 200, 60) if ok else (40, 40, 230), 2)
    n_small = sum(g["area"] < 32 ** 2 for g in gts)
    bar = np.full((56, out.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, f"{title}: {tp_small}/{n_small} small objects found", (12, 38), cv2.FONT_HERSHEY_SIMPLEX,
                1.1, (20, 20, 20), 2, cv2.LINE_AA)
    return np.vstack([bar, out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--images", default=os.path.join(ROOT, "datasets/VisDrone/VisDrone2019-DET-val/images"))
    a = ap.parse_args()

    gt = json.load(open(os.path.join(ROOT, "data/visdrone_val_coco.json")))
    gts = defaultdict(list)
    for g in gt["annotations"]:
        if not g["iscrowd"]:
            gts[g["image_id"]].append(g)
    ims = {im["id"]: im for im in gt["images"]}

    def load(mode):
        d = defaultdict(list)
        for x in json.load(open(os.path.join(ROOT, f"results/detections/{a.model}_{mode}.json"))):
            d[x["image_id"]].append(x)
        return d

    full, sahi = load("full640"), load("sahi640+full")
    # densest small-object scenes, at most one per video sequence so the three look different
    ranked = sorted(ims, key=lambda i: -sum(g["area"] < 32 ** 2 for g in gts[i]))
    picked, seqs = [], set()
    for i in ranked:
        seq = ims[i]["file_name"].split("_")[0]
        if seq not in seqs:
            picked.append(i)
            seqs.add(seq)
        if len(picked) == a.n:
            break

    os.makedirs(os.path.join(ROOT, "results/qualitative"), exist_ok=True)
    for k, i in enumerate(picked, 1):
        img = cv2.imread(os.path.join(a.images, ims[i]["file_name"]))
        left = draw(img, full[i], gts[i], a.thr, "Full frame 640")
        right = draw(img, sahi[i], gts[i], a.thr, "SAHI 640 tiles + full")
        sep = np.full((left.shape[0], 12, 3), 255, np.uint8)
        pair = np.hstack([left, sep, right])
        scale = 2400 / pair.shape[1]
        pair = cv2.resize(pair, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        path = os.path.join(ROOT, f"results/qualitative/scene{k}_{os.path.splitext(ims[i]['file_name'])[0]}.jpg")
        cv2.imwrite(path, pair, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(path)


if __name__ == "__main__":
    main()
