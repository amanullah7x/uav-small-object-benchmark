# Small-Object Detection Benchmark for UAV Imagery: Full-Frame YOLO vs SAHI Tiling

From a drone at 50–100 m, a pedestrian is often under 20 pixels tall. A detector that shrinks the whole frame to
640 px squeezes such objects down to a few pixels, and they disappear. Two common fixes are:

- **Run at a higher input resolution** (one forward pass at 1280 px), or
- **Slice the image into tiles** and detect on each tile at native resolution
  ([SAHI](https://github.com/obss/sahi), Akyon et al., ICIP 2022), then merge the boxes.

This repo measures both against plain 640 px inference on **VisDrone2019-DET val** (548 images, 38,759 objects,
69 % of them smaller than 32×32 px). For every combination of model and inference mode it reports COCO AP-small and
end-to-end latency on an **RTX 4060**.

## Results

| Model | Inference mode | mAP50 | mAP50-95 | AP-small | AP-medium | AP-large | ms / image | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n (trained here) | full frame 640 | 27.8 | 15.9 | 7.3 | 25.1 | 44.4 | 3.9 | 253.7 |
| YOLOv8n (trained here) | full frame 1280 | **37.4** | **21.8** | **14.3** | **30.4** | 31.2 | 6.1 | 164.7 |
| YOLOv8n (trained here) | SAHI 640 tiles | 36.0 | 20.2 | 13.6 | 28.0 | 27.1 | 30.4 | 32.9 |
| YOLOv8n (trained here) | SAHI 640 tiles + full frame | 37.2 | 21.1 | 13.7 | 29.5 | 41.5 | 37.8 | 26.5 |
| YOLOv8s (public weights¹) | full frame 640 | 35.3 | 21.0 | 11.9 | 32.6 | **44.4** | 3.7 | 270.1 |
| YOLOv8s (public weights¹) | full frame 1280 | **44.3** | **26.3** | **19.8** | **34.7** | 33.8 | 8.9 | 112.2 |
| YOLOv8s (public weights¹) | SAHI 640 tiles | 40.9 | 23.6 | 17.6 | 31.7 | 25.8 | 35.9 | 27.9 |
| YOLOv8s (public weights¹) | SAHI 640 tiles + full frame | 43.3 | 25.4 | 18.2 | **34.7** | 40.7 | 44.0 | 22.8 |

AP in %, COCO-style (pycocotools) on the original image resolution, 300 detections per image, VisDrone ignored
regions handled. Small/medium/large = box area < 32², 32²–96², > 96² px. Latency is the mean over all 548 images at
batch 1, FP16, after 20 warm-up images, from an image decoded in RAM to final boxes in original coordinates.
The raw numbers are in [`results/results.csv`](results/results.csv), including p50/p95 latency.

¹ [mshamrai/yolov8s-visdrone](https://huggingface.co/mshamrai/yolov8s-visdrone) (OpenRAIL). These are public
weights that were **not trained in this project**; they are used as-is. The YOLOv8n model was fine-tuned here
(see [Setup](#setup)).

![AP-small vs latency](results/ap_small_vs_latency.png)

### Findings

1. **Resolution is what matters, not tiling in itself.** Compared with full-frame 640, both higher-resolution modes
   roughly double AP-small: from 7.3 to 13.6–14.3 for YOLOv8n and from 11.9 to 17.6–19.8 for YOLOv8s.
2. **On this data, full-frame 1280 beats SAHI on both axes.** It is the most accurate mode for small objects and
   4–6× faster than SAHI (6–9 ms vs 30–44 ms). Most VisDrone val frames are 1360×765 or 960×540, so a 1280 px
   pass already sees them at or near native resolution, in one pass and with full scene context. SAHI's 640 px tiles
   reach the same pixel density, but they need 2–8 passes (6 for a 1360×765 frame), cut objects at tile borders and add a merge step.
3. **Tiling alone hurts large objects.** SAHI without the full-frame pass drops AP-large by 15–19 points, because
   buses and trucks get split across tiles. Adding the full-frame pass recovers most of that, at about 7–8 ms extra.
4. **At 640, the bigger model is "free" on a desktop GPU.** At batch 1 both models take about 4 ms, because pre- and
   post-processing dominate, not the network. YOLOv8s gains 7.5 mAP50 over YOLOv8n for no measurable latency cost here.
   That would not hold on an embedded GPU.

**When does SAHI pay off then?** When the input is much larger than the network's input. Examples are 4K or 20 MP
gimbal frames where a 1280 px pass still shrinks objects 3× or more, or memory-limited devices that cannot run the
detector at high resolution. VisDrone val is mostly below 1400 px wide, so it sits in the regime where simply raising
`imgsz` is enough.

### Qualitative: full frame 640 vs SAHI (640 tiles + full frame), YOLOv8n

Green = detection that matches a ground-truth box (IoU ≥ 0.5, same class), red = no match; score ≥ 0.3. The
scenes were picked automatically as the val frames with the most small objects (one per video sequence).

![scene 1](results/qualitative/scene1_0000295_02400_d_0000033.jpg)
![scene 2](results/qualitative/scene2_0000291_03201_d_0000884.jpg)
![scene 3](results/qualitative/scene3_0000086_01954_d_0000005.jpg)

## Setup

| | |
|---|---|
| Dataset | VisDrone2019-DET: train 6,471 images, val 548 images (10 classes) |
| YOLOv8n | COCO-pretrained `yolov8n.pt` fine-tuned on VisDrone train: imgsz 640, 50 epochs, batch 16, SGD defaults, seed 0, AMP; 38 min on the RTX 4060 (Ultralytics val mAP50 = 0.298) |
| YOLOv8s | public weights, mshamrai/yolov8s-visdrone (trained at 640 by its author) |
| Full frame | Ultralytics `predict`, letterboxed to 640 or 1280, conf 0.001 for AP, NMS IoU 0.7 |
| SAHI | `get_sliced_prediction`, 640×640 slices, 0.2 overlap, slices also inferred at 640, class-wise NMS merge at IoU 0.5, optional full-frame pass at 640 |
| Metric | pycocotools on the original resolution. VisDrone "ignored regions" (and "others") become crowd boxes, so detections inside them count as neither TP nor FP, the same rule the official toolkit uses |
| Timing | separate pass at conf 0.25 (a deployment threshold), FP16, batch 1, `torch.cuda.synchronize()` around each image, 20 warm-up images |
| Hardware | NVIDIA RTX 4060 (8 GB, 115 W) desktop, Intel Core i5-14400F, Ubuntu 22.04, torch 2.5.1+cu121, ultralytics 8.4.118, sahi 0.14.2 |

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# 1. VisDrone2019-DET train/val in YOLO format (images/ + labels/ + the original annotations/),
#    e.g. via Ultralytics' VisDrone.yaml download, placed (or symlinked) at datasets/VisDrone.
#    Then point configs/visdrone.yaml `path` at it.
# 2. COCO ground truth for val, with ignored regions as crowd boxes
python tools/visdrone_to_coco.py --root datasets/VisDrone/VisDrone2019-DET-val --out data/visdrone_val_coco.json

# 3. Train YOLOv8n (about 40 min on an RTX 4060)
python scripts/train_yolov8n.py --epochs 50 --batch 16

# 4. Public YOLOv8s weights: download best.pt from https://huggingface.co/mshamrai/yolov8s-visdrone to weights/

# 5. Benchmark (about 15 min): writes results/results.csv and results/detections/*.json
python scripts/benchmark.py \
    --model yolov8n=runs/train/yolov8n_visdrone/weights/best.pt \
    --model yolov8s=weights/mshamrai_yolov8s-visdrone.pt

# 6. Table, plot and qualitative figures
python scripts/make_report.py
python scripts/qualitative.py --model yolov8n --n 3
```

## Limitations

- **Single seed, single run.** One YOLOv8n training run and one public YOLOv8s checkpoint, with no confidence
  intervals. Differences under about 1 AP point (for example SAHI vs SAHI + full frame on AP-small) are within the
  range a second seed could move.
- **Short training.** 50 epochs at 640 is a modest budget; longer training or training at 1280 would raise every
  number. The comparison between inference modes is the point, not the absolute AP.
- **Models were trained on full frames at 640.** Neither model saw tile-sized crops during training. SAHI's paper
  also fine-tunes on slices, which this benchmark does not do, so SAHI may be under-served here.
- **RTX 4060 timings only.** Latency was measured on one desktop GPU while other desktop apps (including an
  Android emulator using the GPU) were running, so expect a few percent of noise. SAHI runs one slice per forward
  pass, as in its default; batching slices would cut its latency. No TensorRT.
- **TODO: Jetson Orin numbers.** The same script on a Jetson Orin Nano Super / AGX Orin (with TensorRT FP16), where
  the gap between 640 and 1280 inference and the cost of SAHI are expected to be much larger.
- COCO-style AP on VisDrone is not identical to the official VisDrone toolkit's AP (different max-detections and
  matching details), so compare these numbers with each other rather than with leaderboard entries.

## Licence and credits

Code: MIT (see [LICENSE](LICENSE)). VisDrone data: AISKYEYE team, Tianjin University (CC BY-NC-SA 3.0, non-commercial);
not redistributed here. YOLOv8s weights: mshamrai/yolov8s-visdrone (OpenRAIL), not redistributed here.
[Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and [SAHI](https://github.com/obss/sahi) (MIT)
are used as libraries.

F. C. Akyon, S. O. Altinuc, A. Temizel, "Slicing Aided Hyper Inference and Fine-tuning for Small Object
Detection," ICIP 2022. P. Zhu et al., "Detection and Tracking Meet Drones Challenge," IEEE TPAMI 2021.
