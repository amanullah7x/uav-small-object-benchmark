"""results/results.csv -> results/table.md and results/ap_small_vs_latency.png

    python scripts/make_report.py
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
MODE_LABEL = {"full640": "full frame 640", "full1280": "full frame 1280", "sahi640": "SAHI 640 tiles",
              "sahi640+full": "SAHI 640 tiles + full frame"}
MODEL_LABEL = {"yolov8n": "YOLOv8n (trained here)", "yolov8s": "YOLOv8s (public weights, mshamrai)"}


def main():
    rows = list(csv.DictReader(open(os.path.join(RES, "results.csv"))))
    order = list(MODE_LABEL)
    rows.sort(key=lambda r: (r["model"], order.index(r["mode"])))

    pct = lambda v: f"{100 * float(v):.1f}"  # noqa: E731
    lines = ["| Model | Inference mode | mAP50 | mAP50-95 | AP-small | AP-medium | AP-large | ms / image | FPS |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {MODEL_LABEL.get(r['model'], r['model'])} | {MODE_LABEL[r['mode']]} | {pct(r['mAP50'])} | "
                     f"{pct(r['mAP50_95'])} | {pct(r['AP_small'])} | {pct(r['AP_medium'])} | {pct(r['AP_large'])} | "
                     f"{float(r['ms_per_img']):.1f} | {float(r['fps']):.1f} |")
    note = ("\nVisDrone2019-DET val (548 images). COCO-style AP (pycocotools, %) on original resolution with VisDrone "
            "ignored regions as crowd boxes; AP-small = objects < 32x32 px. Latency: RTX 4060 laptop-class desktop GPU, "
            "batch 1, FP16, mean over 548 images after 20 warm-up images, decoded image in RAM -> final boxes, "
            "conf 0.25.\n")
    open(os.path.join(RES, "table.md"), "w").write("\n".join(lines) + "\n" + note)
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    colors = {"yolov8n": "#2a6fdb", "yolov8s": "#e07b39"}
    markers = {"full640": "o", "full1280": "s", "sahi640": "^", "sahi640+full": "D"}
    for m in colors:
        pts = [r for r in rows if r["model"] == m]
        if not pts:
            continue
        xs = [float(r["ms_per_img"]) for r in pts]
        ys = [100 * float(r["AP_small"]) for r in pts]
        ax.plot(xs, ys, "-", color=colors[m], alpha=0.35, lw=1.2)
        for r, x, y in zip(pts, xs, ys):
            ax.scatter(x, y, color=colors[m], marker=markers[r["mode"]], s=60, zorder=3,
                       edgecolor="white", linewidth=0.8)
            off = (-10, -14) if r["mode"] == "sahi640" else (7, -3)
            ax.annotate(MODE_LABEL[r["mode"]], (x, y), textcoords="offset points", xytext=off, fontsize=7.5,
                        color="#333333", ha="right" if r["mode"] == "sahi640" else "left")
    for m, c in colors.items():
        ax.scatter([], [], color=c, label=MODEL_LABEL[m])
    ax.set_xscale("log")
    ticks = [3, 5, 10, 20, 40, 60]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(3, 80)
    ax.set_xlabel("end-to-end latency per image, ms (RTX 4060, FP16, batch 1, log scale)")
    ax.set_ylabel("AP-small (COCO, %)")
    ax.set_title("Small objects on VisDrone val: accuracy vs latency", fontsize=11)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "ap_small_vs_latency.png"))
    print("wrote", os.path.join(RES, "ap_small_vs_latency.png"))


if __name__ == "__main__":
    main()
