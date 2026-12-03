"""A/B hasil Progres 5/6 proyek DL terhadap konfigurasi sistem saat ini — VALIDATION split saja.

Kandidat: checkpoint EXP-10 (saat ini), EXP-12 (FT-2), EXP-14 (FT-2 + Robust Aug) x TTA 3-view (saat ini)
vs TTA 4-view simetris (sama dengan proyek DL). EXP-16 (compact head) tidak diuji: val terendah.
Kepala webcam (objectness) dilatih di atas fitur EXP-10 -> dinonaktifkan di sini (tidak berlaku untuk
backbone lain); keputusan bin = bin_sum.

Tahap 1 (citra validation bersih, 713): akurasi kelas, macro F1, lalu ambang bin_sum terkecil per varian
  yang akurasi bin-diterima >= target lama (val_decision.json) -> cakupan. Ambang per varian ini dipakai
  di tahap 2 (adil: tiap model dikalibrasi sendiri di validation).
Tahap 2 (pipeline end-to-end, scene sintetis mirip webcam, eval.pipeline_benchmark): set A = indeks & seed
  sama dengan pipeline_benchmark (seleksi). Aturan adopsi (ditetapkan sebelum melihat hasil, sama dengan
  pipeline_benchmark): tersortir_benar >= acuan + 1 pp DAN salah_bin <= acuan + 0,2 pp. Varian lolos
  dikonfirmasi SEKALI pada set B. Test split TIDAK dipakai.
Keluaran: outputs/eval/model_ab.json

Jalankan dari folder sistem-pemilah:  python -m eval.model_ab [--n 250] [--skip-pipeline]
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from settings import OUTPUT_DIR, load_settings  # noqa: E402
from robot.mapping import build_class_to_bin  # noqa: E402
from vision.classifier import CLASS_NAMES, WasteClassifier  # noqa: E402
from eval.tune_decision import GRID, bin_matrix, curve, decisions  # noqa: E402
from eval.pipeline_benchmark import base_params, build_scenes, evaluate  # noqa: E402
from src.dataset import load_split_records  # noqa: E402

OUT = OUTPUT_DIR / "eval"
CKPTS = {
    "EXP-10": "results/progress4/exp10_mobilenet_224_2stage_ft/best_model.pt",
    "EXP-12": "results/progress5/exp12_mobilenet_224_ft2/best_model.pt",
    "EXP-14": "results/progress5/exp14_mobilenet_224_ft2_robust/best_model.pt",
}
VIEWS = (3, 4)
REF = ("EXP-10", 3)


def make_clf(cfg: dict, exp: str) -> WasteClassifier:
    c = copy.deepcopy(cfg)
    c["checkpoint"] = Path(cfg["dl_repo"]) / CKPTS[exp]
    c["classifier"]["webcam_head"] = None
    return WasteClassifier(c)


def macro_f1(y: np.ndarray, p: np.ndarray, k: int) -> float:
    f = []
    for c in range(k):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


def stage_val(cfg: dict, clfs: dict, target: float, ref_thr: float) -> dict:
    root = Path(cfg["dataset_dir"])
    records = load_split_records("validation")
    _, m = bin_matrix(cfg)
    y = np.array([lbl for _, lbl in records])
    true_bin = m[y].argmax(1)
    res = {}
    for exp, clf in clfs.items():
        probs = {v: [] for v in (1, *VIEWS)}
        t0 = time.perf_counter()
        for rel, _ in records:
            img = Image.open(root / rel).convert("RGB")
            probs[1].append(clf.predict_probs_pil(img, tta=False))
            for v in VIEWS:
                probs[v].append(clf.predict_probs_pil(img, tta=True, views=v))
        for v, pl in probs.items():
            pr = np.stack(pl)
            pb, conf = decisions(pr, m, "bin_sum")
            rows = curve(pb, conf, true_bin)
            ok = [r for r in rows if r["bin_accuracy"] >= target]
            chosen = ok[0] if ok else rows[-1]
            at_ref = min(rows, key=lambda r: abs(r["threshold"] - ref_thr))
            res[f"{exp}/{v}v"] = {
                "exp": exp, "views": v,
                "class_accuracy": round(float((pr.argmax(1) == y).mean()), 4),
                "macro_f1": round(macro_f1(y, pr.argmax(1), len(CLASS_NAMES)), 4),
                "nll": round(float(-np.log(np.clip(pr[np.arange(len(y)), y], 1e-12, 1)).mean()), 4),
                "bin_accuracy_no_reject": round(float((pb == true_bin).mean()), 4),
                "thr_tuned": chosen["threshold"], "coverage_tuned": round(chosen["coverage"], 4),
                "bin_acc_tuned": round(chosen["bin_accuracy"], 4),
                f"coverage_at_{ref_thr}": round(at_ref["coverage"], 4),
                f"bin_acc_at_{ref_thr}": round(at_ref["bin_accuracy"], 4),
            }
            print(f"  {exp}/{v}v {res[f'{exp}/{v}v']}", flush=True)
        print(f"  {exp} selesai ({time.perf_counter() - t0:.0f} s)", flush=True)
    return res


def run_set(cfg, clfs, val, scenes, keys, base, c2b) -> dict:
    out = {}
    for exp, v in keys:
        clf = clfs[exp]
        clf.tta_views = v
        thr = val[f"{exp}/{v}v"]["thr_tuned"] if (exp, v) != REF else float(cfg["classifier"]["bin_threshold"])
        r = evaluate(clf, cfg, scenes, {**base, "tta": True}, c2b, thr)
        out[f"{exp}/{v}v"] = {"threshold": thr, **r}
        print(f"  {exp}/{v}v @{thr:.2f} {r}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=250, help="jumlah scene per set (sama dengan pipeline_benchmark)")
    ap.add_argument("--skip-pipeline", action="store_true", help="hanya tahap 1 (validation bersih)")
    args = ap.parse_args()
    cfg = load_settings()
    OUT.mkdir(parents=True, exist_ok=True)
    val_dec = json.loads((OUT / "val_decision.json").read_text(encoding="utf-8"))
    target = float(val_dec["target_bin_accuracy"])
    ref_thr = float(cfg["classifier"]["bin_threshold"])
    clfs = {exp: make_clf(cfg, exp) for exp in CKPTS}

    print("Tahap 1: validation bersih")
    val = stage_val(cfg, clfs, target, ref_thr)
    res = {
        "note": "VALIDATION split saja (test tidak dipakai). Kepala webcam nonaktif. bin_sum; ambang per varian "
                "= terkecil dengan akurasi bin-diterima >= target lama.",
        "target_bin_accuracy": target, "ref": f"{REF[0]}/{REF[1]}v", "ref_threshold": ref_thr,
        "checkpoints": CKPTS, "val_clean": val,
    }
    if not args.skip_pipeline:
        c2b = build_class_to_bin(cfg, CLASS_NAMES)
        base = base_params(cfg)
        root = Path(cfg["dataset_dir"])
        records = load_split_records("validation")
        perm = np.random.default_rng(31).permutation(len(records))
        n = min(args.n, len(records) // 2)
        keys = [(e, v) for e in CKPTS for v in VIEWS]
        print(f"Tahap 2: pipeline set A ({n} scene)")
        scenes, seg = build_scenes(cfg, clfs["EXP-10"], root, records, perm[:n], 50_000)
        set_a = run_set(cfg, clfs, val, scenes, keys, base, c2b)
        del scenes
        gc.collect()
        ref = set_a[f"{REF[0]}/{REF[1]}v"]
        passed = [k for k in keys if k != REF
                  and set_a[f"{k[0]}/{k[1]}v"]["tersortir_benar"] >= ref["tersortir_benar"] + 0.01
                  and set_a[f"{k[0]}/{k[1]}v"]["salah_bin"] <= ref["salah_bin"] + 0.002]
        print("Lolos set A:", passed or "tidak ada")
        res["pipeline"] = {"n": n, "parameter": base, "set_A": {"segmentasi": seg, "varian": set_a},
                           "lolos_set_A": [f"{e}/{v}v" for e, v in passed]}
        if passed:
            print(f"Tahap 2b: konfirmasi set B ({n} scene)")
            scenes, seg_b = build_scenes(cfg, clfs["EXP-10"], root, records, perm[n:2 * n], 90_000)
            res["pipeline"]["set_B"] = {"segmentasi": seg_b,
                                        "varian": run_set(cfg, clfs, val, scenes, [REF, *passed], base, c2b)}
    (OUT / "model_ab.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Simpan: {OUT / 'model_ab.json'}")


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    main()
