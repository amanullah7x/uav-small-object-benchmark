| Model | Inference mode | mAP50 | mAP50-95 | AP-small | AP-medium | AP-large | ms / image | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n (trained here) | full frame 640 | 27.8 | 15.9 | 7.3 | 25.1 | 44.4 | 3.9 | 253.7 |
| YOLOv8n (trained here) | full frame 1280 | 37.4 | 21.8 | 14.3 | 30.4 | 31.2 | 6.1 | 164.7 |
| YOLOv8n (trained here) | SAHI 640 tiles | 36.0 | 20.2 | 13.6 | 28.0 | 27.1 | 30.4 | 32.9 |
| YOLOv8n (trained here) | SAHI 640 tiles + full frame | 37.2 | 21.1 | 13.7 | 29.5 | 41.5 | 37.8 | 26.5 |
| YOLOv8s (public weights, mshamrai) | full frame 640 | 35.3 | 21.0 | 11.9 | 32.6 | 44.4 | 3.7 | 270.1 |
| YOLOv8s (public weights, mshamrai) | full frame 1280 | 44.3 | 26.3 | 19.8 | 34.7 | 33.8 | 8.9 | 112.2 |
| YOLOv8s (public weights, mshamrai) | SAHI 640 tiles | 40.9 | 23.6 | 17.6 | 31.7 | 25.8 | 35.9 | 27.9 |
| YOLOv8s (public weights, mshamrai) | SAHI 640 tiles + full frame | 43.3 | 25.4 | 18.2 | 34.7 | 40.7 | 44.0 | 22.8 |

VisDrone2019-DET val (548 images). COCO-style AP (pycocotools, %) on original resolution with VisDrone ignored regions as crowd boxes; AP-small = objects < 32x32 px. Latency: RTX 4060 laptop-class desktop GPU, batch 1, FP16, mean over 548 images after 20 warm-up images, decoded image in RAM -> final boxes, conf 0.25.
