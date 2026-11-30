"""Evaluasi final model EXP-10 pada test set RealWaste (713 citra, dipakai SATU kali) + benchmark latensi CPU.

Keluaran (outputs/eval/):
  test_metrics.json, test_predictions.csv,
  fig_test_confusion_9kelas.png, fig_test_confusion_bin.png, fig_test_per_class_f1.png,
  fig_threshold_coverage.png, fig_gradcam_examples.png, fig_segmentation_steps.png
Jalankan dari folder sistem-pemilah:  python -m eval.evaluate_test
"""
from __future__ import annotations

import csv
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from settings import OUTPUT_DIR, load_settings  # noqa: E402
from robot.mapping import REJECT, build_class_to_bin  # noqa: E402
from vision.classifier import CLASS_NAMES, MODEL_NAME, WasteClassifier  # noqa: E402
from vision.gradcam import gradcam, overlay  # noqa: E402
from vision.segmentation import BackgroundSegmenter  # noqa: E402
from src.dataset import RealWasteDataset, load_split_records  # noqa: E402
from src.train import compute_classification_metrics  # noqa: E402

OUT = OUTPUT_DIR / "eval"


def plot_cm(cm: np.ndarray, labels: list[str], title: str, path: Path) -> None:
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.0 * len(labels) + 2, 0.9 * len(labels) + 1.5), dpi=200)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.55 else "black")
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label sebenarnya")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def bin_metrics(y_true: np.ndarray, y_pred: np.ndarray, conf: np.ndarray, cfg: dict, thr: float) -> dict:
    c2b = build_class_to_bin(cfg, CLASS_NAMES)
    bins = list(cfg["bins"].keys())
    tb = np.array([bins.index(c2b[CLASS_NAMES[i]]) for i in y_true])
    pb = np.array([bins.index(c2b[CLASS_NAMES[i]]) for i in y_pred])
    cm = np.zeros((len(bins), len(bins)), dtype=np.int64)
    for t, p in zip(tb, pb):
        cm[t, p] += 1
    accepted = conf >= thr
    return {
        "bins": bins,
        "bin_accuracy_no_reject": round(float((tb == pb).mean()), 6),
        "confusion_matrix": cm.tolist(),
        "threshold": thr,
        "coverage_accepted": round(float(accepted.mean()), 6),
        "rejected_count": int((~accepted).sum()),
        "bin_accuracy_on_accepted": round(float((tb[accepted] == pb[accepted]).mean()), 6),
        "class_accuracy_on_accepted": round(float((y_true[accepted] == y_pred[accepted]).mean()), 6),
        "wrong_bin_rate_with_reject": round(float(((tb != pb) & accepted).mean()), 6),
        "rejected_that_were_wrong_class": int(((y_true != y_pred) & ~accepted).sum()),
    }


def threshold_curve(y_true, y_pred, conf, path: Path, chosen: float) -> list[dict]:
    rows = []
    for t in np.round(np.arange(0.0, 0.96, 0.05), 2):
        acc_mask = conf >= t
        rows.append({"threshold": float(t), "coverage": float(acc_mask.mean()),
                     "accuracy": float((y_true[acc_mask] == y_pred[acc_mask]).mean()) if acc_mask.any() else 1.0})
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=200)
    ax.plot([r["threshold"] for r in rows], [r["accuracy"] for r in rows], "o-", label="Akurasi (diterima)")
    ax.plot([r["threshold"] for r in rows], [r["coverage"] for r in rows], "s--", label="Cakupan (tidak di-REJECT)")
    ax.axvline(chosen, color="red", lw=1, ls=":", label=f"Ambang dipakai = {chosen:.2f}")
    ax.set_xlabel("Ambang confidence")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Trade-off ambang REJECT pada test set", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return rows


def gradcam_examples(clf: WasteClassifier, root: Path, records, preds, path: Path) -> None:
    rng = np.random.default_rng(42)
    idx = rng.choice(len(records), 8, replace=False)
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.6), dpi=170)
    for k, i in enumerate(idx):
        rel, label = records[i]
        img = cv2.imdecode(np.fromfile(str(root / rel), np.uint8), cv2.IMREAD_COLOR)
        heat, c = gradcam(clf.model, clf.preprocess_bgr(img), int(preds[i]))
        ov = overlay(cv2.resize(img, (224, 224)), heat)
        axes[0, k].imshow(cv2.cvtColor(cv2.resize(img, (224, 224)), cv2.COLOR_BGR2RGB))
        axes[0, k].set_title(f"GT: {CLASS_NAMES[label]}", fontsize=7)
        axes[1, k].imshow(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB))
        ok = c == label
        axes[1, k].set_title(f"Pred: {CLASS_NAMES[c]}", fontsize=7, color="green" if ok else "red")
        for a in axes[:, k]:
            a.axis("off")
    fig.suptitle("Grad-CAM EXP-10 pada contoh test set (baris atas: citra, bawah: peta aktivasi)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def segmentation_demo(cfg: dict, root: Path, records, path: Path) -> dict:
    """Ilustrasi sintetis: citra RealWaste ditempel pada latar meja bertekstur + noise kamera."""
    rng = np.random.default_rng(7)
    H, W = 480, 640
    base = np.full((H, W, 3), (45, 70, 100), np.uint8)  # meja kayu gelap (BGR), kontras dengan objek
    base = cv2.add(base, rng.integers(0, 25, (H, W, 3), dtype=np.uint8))
    base = cv2.GaussianBlur(base, (5, 5), 0)
    seg = BackgroundSegmenter(cfg)
    seg.start_calibration()
    for _ in range(seg.n_bg):
        noise = rng.normal(0, 3, base.shape)
        seg.feed_background(np.clip(base + noise, 0, 255).astype(np.uint8))
    rel, _ = records[3]
    obj = cv2.imdecode(np.fromfile(str(root / rel), np.uint8), cv2.IMREAD_COLOR)
    obj = cv2.resize(obj, (180, 180))
    mask = np.zeros((180, 180), np.uint8)
    cv2.ellipse(mask, (90, 90), (85, 70), 20, 0, 360, 255, -1)
    frame = np.clip(base + rng.normal(0, 3, base.shape), 0, 255).astype(np.uint8)
    y, x = 220, 330
    roi = frame[y:y + 180, x:x + 180]
    roi[mask > 0] = obj[mask > 0]
    gt_bbox = cv2.boundingRect(mask)
    gt_bbox = (gt_bbox[0] + x, gt_bbox[1] + y, gt_bbox[2], gt_bbox[3])
    det = seg.segment(frame)
    diff = cv2.absdiff(seg._prep(frame), seg.background)
    crop, _ = seg.square_crop(frame, det)
    vis = frame.copy()
    cv2.rectangle(vis, det.bbox[:2], (det.bbox[0] + det.bbox[2], det.bbox[1] + det.bbox[3]), (0, 255, 0), 2)
    cv2.drawContours(vis, [det.contour.astype(np.int32)], -1, (0, 0, 255), 2)

    def iou(a, b):
        ax0, ay0, aw, ah = a
        bx0, by0, bw, bh = b
        ix = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
        iy = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
        inter = ix * iy
        return inter / (aw * ah + bw * bh - inter)

    panels = [("1. Frame masukan", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
              ("2. |I - B| (selisih latar)", diff),
              ("3. Otsu + morfologi", seg.last_mask),
              ("4. Kontur & bbox", cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)),
              ("5. Crop persegi ke CNN", cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.4), dpi=170)
    for a, (t, im) in zip(axes, panels):
        a.imshow(im, cmap="gray" if im.ndim == 2 else None)
        a.set_title(t, fontsize=9)
        a.axis("off")
    fig.suptitle("Tahapan segmentasi berbasis model latar (ilustrasi sintetis)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return {"synthetic_bbox_iou": round(iou(det.bbox, gt_bbox), 4)}


def benchmark(clf: WasteClassifier, cfg: dict, root: Path, records) -> dict:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    imgs = [cv2.imdecode(np.fromfile(str(root / records[i][0]), np.uint8), cv2.IMREAD_COLOR) for i in range(30)]
    for im in imgs[:5]:
        clf.predict_bgr(im)  # pemanasan
    t = time.perf_counter()
    for im in imgs:
        clf.predict_bgr(im)
    cls_ms = (time.perf_counter() - t) * 1000 / len(imgs)
    t = time.perf_counter()
    for im in imgs[:15]:
        gradcam(clf.model, clf.preprocess_bgr(im))
    cam_ms = (time.perf_counter() - t) * 1000 / 15
    seg = BackgroundSegmenter(cfg)
    frame = np.full((480, 640, 3), 128, np.uint8)
    seg.start_calibration()
    while seg.feed_background(frame) is False:
        pass
    f2 = frame.copy()
    cv2.circle(f2, (320, 260), 80, (30, 60, 200), -1)
    t = time.perf_counter()
    for _ in range(200):
        seg.segment(f2)
    seg_ms = (time.perf_counter() - t) * 1000 / 200
    return {"cpu": platform.processor(), "torch_threads": torch.get_num_threads(),
            "segmentation_ms": round(seg_ms, 2), "classification_ms": round(cls_ms, 2),
            "gradcam_ms": round(cam_ms, 2),
            "pipeline_per_object_ms_vote5": round(5 * (seg_ms + cls_ms) + cam_ms, 1)}


def main() -> None:
    cfg = load_settings()
    OUT.mkdir(parents=True, exist_ok=True)
    clf = WasteClassifier(cfg)
    size = clf.image_size
    root = Path(cfg["dataset_dir"])
    ds = RealWasteDataset("test", MODEL_NAME, image_size=size, data_dir=root, allow_test=True)
    records = load_split_records("test", allow_test=True)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    probs = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for x, _ in loader:
            probs.append(torch.softmax(clf.model(x), 1).numpy())
    probs = np.concatenate(probs)
    infer_s = time.perf_counter() - t0
    y_true = np.array([lbl for _, lbl in records])
    y_pred = probs.argmax(1)
    conf = probs.max(1)

    metrics = compute_classification_metrics(y_true, y_pred)
    thr = float(cfg["classifier"]["confidence_threshold"])
    bins = bin_metrics(y_true, y_pred, conf, cfg, thr)
    curve = threshold_curve(y_true, y_pred, conf, OUT / "fig_threshold_coverage.png", thr)
    plot_cm(np.array(metrics["confusion_matrix"]), list(CLASS_NAMES), "Confusion matrix test set (9 kelas)",
            OUT / "fig_test_confusion_9kelas.png")
    plot_cm(np.array(bins["confusion_matrix"]), bins["bins"], "Confusion matrix test set (level bin)",
            OUT / "fig_test_confusion_bin.png")
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    f1s = [metrics["per_class"][c]["f1"] for c in CLASS_NAMES]
    ax.bar(range(9), f1s, color="#4C72B0")
    for i, v in enumerate(f1s):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(9), CLASS_NAMES, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("F1")
    ax.set_title("F1 per kelas pada test set", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_test_per_class_f1.png")
    plt.close(fig)

    gradcam_examples(clf, root, records, y_pred, OUT / "fig_gradcam_examples.png")
    seg_info = segmentation_demo(cfg, root, records, OUT / "fig_segmentation_steps.png")
    bench = benchmark(clf, cfg, root, records)

    with (OUT / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "true", "pred", "confidence", "correct"])
        for (rel, t), p, c in zip(records, y_pred, conf):
            w.writerow([rel, CLASS_NAMES[t], CLASS_NAMES[p], f"{c:.4f}", int(t == p)])

    result = {
        "model": "EXP-10 MobileNetV3-Small 224 2-stage FT",
        "checkpoint": str(cfg["checkpoint"]),
        "split": "test", "n_test": int(len(y_true)),
        "note": "Test set digunakan satu kali untuk evaluasi final (Proyek Akhir VKR).",
        "torch_version": torch.__version__,
        "batch_inference_seconds": round(infer_s, 2),
        "class_metrics": metrics,
        "bin_metrics": bins,
        "reject_label": REJECT,
        "threshold_curve": curve,
        "segmentation": seg_info,
        "latency_cpu": bench,
    }
    (OUT / "test_metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("n_test", "batch_inference_seconds", "segmentation", "latency_cpu")}, indent=2))
    print("acc", metrics["accuracy"], "macroF1", metrics["macro_f1"], "| bin acc", bins["bin_accuracy_no_reject"],
          "| accepted cov", bins["coverage_accepted"], "acc_bin_accepted", bins["bin_accuracy_on_accepted"])


if __name__ == "__main__":
    main()
