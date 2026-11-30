"""Uji paritas sistem VKR terhadap proyek Deep Learning (EXP-10) pada VALIDATION split.

Membuktikan bahwa jalur inferensi aplikasi (WasteClassifier) mereproduksi model terbaik proyek DL:
  1. Spesifikasi: urutan kelas, ukuran input checkpoint, normalisasi ImageNet, transform validasi.
  2. Prediksi: 713 citra validation melalui jalur aplikasi (cv2 BGR -> PIL -> transform DL, tanpa TTA/mask)
     dibandingkan dengan results/progress4/val_best_model_evaluation.json milik repo DL
     (akurasi, macro F1, confusion matrix).
Test split TIDAK disentuh. Keluaran: outputs/eval/dl_parity.json

Jalankan dari folder sistem-pemilah:  python -m eval.check_dl_parity
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torchvision import transforms as T  # noqa: E402

from settings import OUTPUT_DIR, load_settings  # noqa: E402
from vision.classifier import CLASS_NAMES, MODEL_NAME, WasteClassifier  # noqa: E402
from src.dataset import load_split_records  # noqa: E402
from src.models.config import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from src.train import compute_classification_metrics  # noqa: E402

OUT = OUTPUT_DIR / "eval"


def spec_checks(cfg: dict, clf: WasteClassifier, dl_val: dict) -> dict:
    tf = clf.transform.transforms
    resize = next(t for t in tf if isinstance(t, T.Resize))
    norm = next(t for t in tf if isinstance(t, T.Normalize))
    ck = {
        "model_name": clf.ckpt.get("model_name") == MODEL_NAME,
        "checkpoint_image_size": int(clf.ckpt.get("image_size", -1)) == clf.image_size[0],
        "config_image_size": int(cfg["image_size"]) == clf.image_size[0],
        "dl_eval_image_size": int(dl_val["best_experiment"]["image_size"]) == clf.image_size[0],
        "dl_eval_experiment": dl_val["best_experiment"]["exp_id"] == "exp10_mobilenet_224_2stage_ft",
        "class_order_dl": list(CLASS_NAMES) == list(dl_val.get("class_names", CLASS_NAMES)),
        "no_train_augmentation": not any(isinstance(t, (T.RandomResizedCrop, T.RandomHorizontalFlip,
                                                         T.RandomRotation, T.ColorJitter)) for t in tf),
        "resize_224_bilinear": tuple(resize.size) == clf.image_size
                                and resize.interpolation == T.InterpolationMode.BILINEAR,
        "imagenet_normalization": tuple(norm.mean) == tuple(IMAGENET_MEAN) and tuple(norm.std) == tuple(IMAGENET_STD),
        "model_eval_mode": not clf.model.training,
    }
    return {k: bool(v) for k, v in ck.items()}


def main() -> None:
    cfg = load_settings()
    OUT.mkdir(parents=True, exist_ok=True)
    clf = WasteClassifier(cfg)
    dl_path = Path(cfg["dl_repo"]) / "results/progress4/val_best_model_evaluation.json"
    dl_val = json.loads(dl_path.read_text(encoding="utf-8"))
    checks = spec_checks(cfg, clf, dl_val)

    root = Path(cfg["dataset_dir"])
    records = load_split_records("validation")
    y_true = np.array([lbl for _, lbl in records])
    probs = np.zeros((len(records), len(CLASS_NAMES)), np.float32)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    for i, (rel, _) in enumerate(records):
        bgr = cv2.imread(str(root / rel), cv2.IMREAD_COLOR)  # jalur sama dengan aplikasi (cv2 -> BGR)
        probs[i] = clf.predict_bgr(bgr, tta=False).probs
    y_pred = probs.argmax(1)
    m = compute_classification_metrics(y_true, y_pred)

    dl_m = dl_val["metrics"]
    cm_vkr = np.array(m["confusion_matrix"])
    cm_dl = np.array(dl_m["confusion_matrix"])
    n_diff = int(np.abs(cm_vkr - cm_dl).sum() // 2)  # jumlah citra yang prediksinya berpindah sel
    res = {
        "split": "validation",
        "n": int(len(records)),
        "test_set_untouched": True,
        "spec_checks": checks,
        "vkr": {"accuracy": round(float(m["accuracy"]), 6), "macro_f1": round(float(m["macro_f1"]), 6),
                "confusion_matrix": cm_vkr.tolist()},
        "dl": {"accuracy": dl_m["accuracy"], "macro_f1": dl_m["macro_f1"], "source": str(dl_path.name)},
        "abs_diff_accuracy": round(abs(float(m["accuracy"]) - float(dl_m["accuracy"])), 6),
        "abs_diff_macro_f1": round(abs(float(m["macro_f1"]) - float(dl_m["macro_f1"])), 6),
        "confusion_cells_moved": n_diff,
        "mean_confidence": round(float(probs.max(1).mean()), 4),
    }
    res["pass"] = bool(all(checks.values()) and n_diff <= 2 and res["abs_diff_accuracy"] <= 0.003)
    (OUT / "dl_parity.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "vkr"}, indent=2))
    print(f"VKR acc={res['vkr']['accuracy']:.6f} F1={res['vkr']['macro_f1']:.6f} | "
          f"DL acc={dl_m['accuracy']:.6f} F1={dl_m['macro_f1']:.6f} | citra berbeda={n_diff} -> "
          f"{'LULUS' if res['pass'] else 'GAGAL'}")


if __name__ == "__main__":
    main()
