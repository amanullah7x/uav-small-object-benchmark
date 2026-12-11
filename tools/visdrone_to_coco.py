"""Convert VisDrone2019-DET annotations to a COCO json for pycocotools.

    python tools/visdrone_to_coco.py --root datasets/VisDrone/VisDrone2019-DET-val --out data/visdrone_val_coco.json

VisDrone rows: x,y,w,h,score,category,truncation,occlusion (category 1..10 are the ten object classes,
0 = "ignored region", 11 = "others").

Ignore handling: each ignored region (category 0) becomes one crowd box (iscrowd=1) per object class.
pycocotools matches a detection to a crowd box by intersection / detection area, so a detection lying
inside an ignored region is neither a TP nor an FP, the same rule the official VisDrone toolkit applies.
"others" (11) boxes are treated the same way: they are real objects with no class, so they should not
produce false positives either. Category ids here are 0..9 in the Ultralytics VisDrone order.
"""
import argparse
import json
import os

from PIL import Image

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with images/ and annotations/")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    images, anns = [], []
    n_obj = n_ign = 0
    for i, fn in enumerate(sorted(os.listdir(os.path.join(a.root, "images")))):
        w, h = Image.open(os.path.join(a.root, "images", fn)).size
        images.append({"id": i, "file_name": fn, "width": w, "height": h})
        for row in open(os.path.join(a.root, "annotations", os.path.splitext(fn)[0] + ".txt")):
            v = [int(x) for x in row.strip().strip(",").split(",")[:8]]
            x, y, bw, bh, score, cat = v[:6]
            if bw <= 0 or bh <= 0:
                continue
            box = [float(x), float(y), float(bw), float(bh)]
            if 1 <= cat <= 10 and score != 0:
                anns.append({"id": len(anns) + 1, "image_id": i, "category_id": cat - 1, "iscrowd": 0,
                             "area": float(bw * bh), "bbox": box})
                n_obj += 1
            else:  # 0 ignored region, 11 others (score 0 also means 'ignore' in the toolkit)
                for c in range(len(NAMES)):
                    anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c, "iscrowd": 1,
                                 "area": float(bw * bh), "bbox": box})
                n_ign += 1
    cats = [{"id": i, "name": n} for i, n in enumerate(NAMES)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"images": images, "annotations": anns, "categories": cats}, open(a.out, "w"))
    print(f"{len(images)} images, {n_obj} objects, {n_ign} ignore/others regions -> {a.out}")


if __name__ == "__main__":
    main()
