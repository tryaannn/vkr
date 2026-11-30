"""Benchmark END-TO-END pipeline (segmentasi -> crop -> CNN -> voting -> bin) pada VALIDATION split.

Tujuan: mengukur akurasi sistem utuh dalam kondisi mirip webcam tanpa data webcam berlabel, dan memilih
parameter crop/klasifikasi secara jujur (test split TIDAK dipakai).

Skenario per citra validation:
  * Latar meja bertekstur (eval/seg_benchmark.table_bg) + degradasi kamera per scene: color cast (gain kanal),
    gamma/eksposur, defocus, derau sensor, kompresi JPEG.
  * "Objek" = potongan elips/persegi-membulat dari citra RealWaste (objek berada di tengah citra), diskalakan
    150-300 px (lebih kecil dari 224 -> efek upscaling seperti webcam), posisi acak, bayangan lembut.
  * Aliran frame: kalibrasi latar 30 frame -> 3 frame penempatan (motion blur, bergeser) -> 34 frame diam,
    30% di antaranya defocus sesaat (autofokus webcam mencari fokus).
  * Alur aplikasi nyata: BackgroundSegmenter.segment -> update_stability -> VoteCollector (5 frame) ->
    WasteClassifier (TTA) -> aggregate_votes -> decide_bin_probs.

Seleksi: varian satu-faktor dibandingkan terhadap konfigurasi saat ini pada set A; faktor yang menaikkan
"tersortir benar" (bin benar & diterima) >= 1 pp tanpa menaikkan salah-bin digabung; gabungan
dikonfirmasi SEKALI pada set B (citra validation lain, seed lain).
Keluaran: outputs/eval/pipeline_benchmark.json, outputs/eval/fig_pipeline_benchmark.png

Jalankan dari folder sistem-pemilah:  python -m eval.pipeline_benchmark [--n 250]
"""
from __future__ import annotations

import argparse
import json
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
from PIL import Image  # noqa: E402

from settings import OUTPUT_DIR, load_settings  # noqa: E402
from eval.seg_benchmark import H, W, full_mask, iou_box, iou_mask, table_bg  # noqa: E402
from robot.mapping import REJECT, build_class_to_bin, decide_bin_probs  # noqa: E402
from vision.classifier import CLASS_NAMES, VoteCollector, WasteClassifier, gray_world  # noqa: E402
from vision.segmentation import BackgroundSegmenter  # noqa: E402
from src.dataset import load_split_records  # noqa: E402

OUT = OUTPUT_DIR / "eval"
PLACE, STAY, MAX_STORE = 3, 34, 12


# ---------------------------------------------------------------- scene ----
class Camera:
    """Degradasi tingkat kamera, tetap untuk satu scene (seperti satu sesi webcam)."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.gains = rng.uniform(0.82, 1.18, 3).astype(np.float32)  # color cast / white balance salah
        self.gamma = float(rng.uniform(0.8, 1.25))
        self.expo = float(rng.uniform(0.85, 1.15))
        self.sigma = float(rng.uniform(0.0, 1.0))  # defocus dasar
        self.noise = float(rng.uniform(2.0, 5.0))
        self.jpeg = int(rng.integers(55, 90))

    def __call__(self, img: np.ndarray, extra_blur: float = 0.0) -> np.ndarray:
        f = img.astype(np.float32) / 255.0
        f = np.clip(f * self.gains * self.expo, 0, 1) ** self.gamma
        s = float(np.hypot(self.sigma, extra_blur))
        if s > 0.3:
            f = cv2.GaussianBlur(f, (0, 0), s)
        f = f * 255 + self.rng.normal(0, self.noise, f.shape).astype(np.float32)
        out = np.clip(f, 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def object_layer(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Potong objek dari citra RealWaste: elips atau persegi membulat, sisi S px."""
    S = int(rng.integers(150, 301))
    obj = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
    m = np.zeros((S, S), np.uint8)
    if rng.random() < 0.5:
        cv2.ellipse(m, (S // 2, S // 2), (int(S * rng.uniform(0.40, 0.49)), int(S * rng.uniform(0.40, 0.49))),
                    0, 0, 360, 255, -1)
    else:
        r = int(S * 0.15)
        inset = int(S * rng.uniform(0.02, 0.08))
        cv2.rectangle(m, (inset + r, inset), (S - inset - r, S - inset), 255, -1)
        cv2.rectangle(m, (inset, inset + r), (S - inset, S - inset - r), 255, -1)
        for cx, cy in ((inset + r, inset + r), (S - inset - r, inset + r), (inset + r, S - inset - r),
                       (S - inset - r, S - inset - r)):
            cv2.circle(m, (cx, cy), r, 255, -1)
    return obj, m


def compose(bg: np.ndarray, obj: np.ndarray, m: np.ndarray, x: int, y: int,
            motion: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Tempel objek + bayangan lembut; motion>1 = motion blur horizontal (tangan menaruh objek)."""
    S = obj.shape[0]
    frame = bg.astype(np.float32)
    shadow = np.zeros((H, W), np.float32)
    sy, sx = min(y + 8, H), min(x + 10, W)
    h, w = min(S, H - sy), min(S, W - sx)
    shadow[sy:sy + h, sx:sx + w] = m[:h, :w] / 255.0
    frame *= (1 - cv2.GaussianBlur(shadow, (0, 0), 9) * 0.35)[..., None]
    alpha = np.zeros((H, W), np.float32)
    layer = np.zeros((H, W, 3), np.float32)
    alpha[y:y + S, x:x + S] = cv2.GaussianBlur(m, (5, 5), 0) / 255.0
    layer[y:y + S, x:x + S] = obj
    premul = layer * alpha[..., None]
    if motion > 1:
        k = np.full((1, motion), 1.0 / motion, np.float32)
        alpha, premul = cv2.filter2D(alpha, -1, k), cv2.filter2D(premul, -1, k)
    frame = premul + (1 - alpha[..., None]) * frame
    gt = np.zeros((H, W), np.uint8)
    gt[y:y + S, x:x + S] = m
    return np.clip(frame, 0, 255).astype(np.uint8), gt


def run_scene(cfg: dict, img: np.ndarray, seed: int) -> dict:
    """Jalankan aliran frame; simpan frame stabil (kandidat voting) + metrik segmentasi."""
    rng = np.random.default_rng(seed)
    cam = Camera(rng)
    seg = BackgroundSegmenter(cfg)
    bg = table_bg(rng)
    obj, m = object_layer(img, rng)
    S = obj.shape[0]
    rx0, ry0, rx1, ry1 = seg.roi_rect((H, W))
    x = int(rng.integers(rx0 + 5, max(rx0 + 6, rx1 - S - 15)))
    y = int(rng.integers(ry0 + 5, max(ry0 + 6, ry1 - S - 15)))
    seg.start_calibration()
    while not seg.feed_background(cam(bg)):
        pass
    fp = sum(seg.segment(cam(bg)) is not None for _ in range(3))
    stored, first_stable, gt = [], None, None
    for t in range(PLACE + STAY):
        if t < PLACE:  # objek masih bergerak masuk
            dx = (PLACE - t) * 12
            fr, gt = compose(bg, obj, m, max(rx0, x - dx), y, motion=15 - 4 * t)
            fr = cam(fr)
        else:
            fr, gt = compose(bg, obj, m, x, y)
            fr = cam(fr, extra_blur=float(rng.uniform(1.8, 3.2)) if rng.random() < 0.3 else 0.0)
        det = seg.segment(fr)
        stable = seg.update_stability(det)
        if stable and det is not None and len(stored) < MAX_STORE:
            if first_stable is None:
                first_stable = t
            stored.append((fr, det))
    res = {"fp_empty": fp, "detected": bool(stored), "first_stable": first_stable, "stored": stored, "gt": gt}
    if stored:
        fr, det = stored[0]
        res["mask_iou"] = iou_mask(full_mask(seg, det), gt)
        res["bbox_iou"] = iou_box(det.bbox, cv2.boundingRect(gt))
    res["seg"] = seg
    return res


# ------------------------------------------------------------ classify ----
VARIANTS = {
    "saat_ini": {},
    "mask_none": {"mask": "none"},
    "mask_blur": {"mask": "blur"},
    "mask_realwaste": {"mask": "realwaste"},
    "pad_0.05": {"pad": 0.05},
    "pad_0.30": {"pad": 0.30},
    "realwaste_pad_0.30": {"mask": "realwaste", "pad": 0.30},
    "realwaste_pad_0.50": {"mask": "realwaste", "pad": 0.50},
    "wb_grayworld_0.5": {"wb": 0.5},
    "filter_buram": {"sharp": 0.5},
    "tanpa_tta": {"tta": False},
}


def base_params(cfg: dict) -> dict:
    c, s = cfg["classifier"], cfg["segmentation"]
    return {"mask": c.get("mask_fill", "gray") if c.get("mask_background", False) else "none",
            "pad": float(s["pad_ratio"]), "wb": float(c.get("white_balance", 0.0)),
            "sharp": float(c.get("vote_sharpness_rel", 0.0)), "tta": bool(c.get("tta", True)),
            "votes": int(c["vote_frames"])}


def model_crop(seg: BackgroundSegmenter, fr: np.ndarray, det, p: dict) -> np.ndarray:
    seg.pad = p["pad"]
    if p["wb"] > 0:
        x0, y0, x1, y1 = seg.roi_rect(fr.shape)
        fr = gray_world(fr, ref=fr[y0:y1, x0:x1], strength=p["wb"])
    if p["mask"] == "none":
        return seg.square_crop(fr, det)[0]
    return seg.masked_crop(fr, det, p["mask"])[0]


@torch.inference_mode()
def classify(clf: WasteClassifier, crops: list[np.ndarray], tta: bool) -> np.ndarray:
    pils = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops]
    x = torch.cat([clf.tta_batch(im) if tta else clf.preprocess_pil(im) for im in pils], 0)
    pr = torch.softmax(clf.model(x), 1).numpy()
    return pr.reshape(len(crops), -1, pr.shape[1]).mean(1).mean(0)  # TTA lalu rata-rata voting


def evaluate(clf, cfg, scenes: list[dict], p: dict, c2b: dict, thr: float) -> dict:
    n = len(scenes)
    det = [s for s in scenes if s["detected"]]
    cls_ok = bin_ok = acc_n = acc_ok = 0
    conf = []
    for s in det:
        vc = VoteCollector(p["votes"], p["sharp"])
        for fr, d in s["stored"]:
            if vc.add(model_crop(s["seg"], fr, d, p)):
                break
        probs = classify(clf, vc.crops, p["tta"])
        y = s["label"]
        b, bconf, bprobs = decide_bin_probs(probs, CLASS_NAMES, c2b, thr)
        bt = c2b[CLASS_NAMES[y]]
        bp = max(bprobs, key=bprobs.get)
        cls_ok += int(probs.argmax() == y)
        bin_ok += int(bp == bt)
        conf.append(bconf)
        if b != REJECT:
            acc_n += 1
            acc_ok += int(b == bt)
    nd = max(len(det), 1)
    return {
        "n_scene": n, "terdeteksi": round(len(det) / n, 4),
        "akurasi_kelas": round(cls_ok / nd, 4), "akurasi_bin": round(bin_ok / nd, 4),
        "cakupan": round(acc_n / nd, 4), "akurasi_bin_diterima": round(acc_ok / max(acc_n, 1), 4),
        "tersortir_benar": round(acc_ok / n, 4), "salah_bin": round((acc_n - acc_ok) / n, 4),
        "rerata_conf_bin": round(float(np.mean(conf)) if conf else 0.0, 4),
    }


def build_scenes(cfg, clf, root, records, idx, seed0: int) -> tuple[list[dict], dict]:
    scenes, clean_ok, t0 = [], 0, time.perf_counter()
    for k, i in enumerate(idx):
        rel, lbl = records[i]
        img = cv2.imdecode(np.fromfile(str(root / rel), np.uint8), cv2.IMREAD_COLOR)
        s = run_scene(cfg, img, seed0 + k)
        s["label"] = lbl
        s["clean_pred"] = int(clf.predict_bgr(img, tta=False).index)  # acuan: citra asli tanpa scene
        clean_ok += int(s["clean_pred"] == lbl)
        scenes.append(s)
        if (k + 1) % 50 == 0:
            print(f"  scene {k + 1}/{len(idx)} ({time.perf_counter() - t0:.0f} s)", flush=True)
    seg = {
        "terdeteksi": round(float(np.mean([s["detected"] for s in scenes])), 4),
        "mask_iou": round(float(np.mean([s["mask_iou"] for s in scenes if s["detected"]])), 4),
        "bbox_iou": round(float(np.mean([s["bbox_iou"] for s in scenes if s["detected"]])), 4),
        "bbox_iou_ge_0.8": round(float(np.mean([s["bbox_iou"] >= 0.8 for s in scenes if s["detected"]])), 4),
        "fp_frame_kosong": round(float(np.mean([s["fp_empty"] for s in scenes]) / 3), 4),
        "frame_sampai_stabil": round(float(np.mean([s["first_stable"] for s in scenes if s["detected"]])), 2),
        "akurasi_kelas_citra_asli": round(clean_ok / len(scenes), 4),
    }
    return scenes, seg


def figure(res: dict, path: Path) -> None:
    names = list(res["set_A"]["varian"].keys())
    keys = [("tersortir_benar", "#2f7ed8"), ("akurasi_bin", "#8bbc21"), ("salah_bin", "#d9534f")]
    fig, ax = plt.subplots(figsize=(11, 3.8), dpi=160)
    x = np.arange(len(names))
    for j, (k, col) in enumerate(keys):
        v = [res["set_A"]["varian"][n][k] for n in names]
        ax.bar(x + (j - 1) * 0.27, v, 0.27, label=k.replace("_", " "), color=col)
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 1) * 0.27, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(x, [n.replace("_", "\n") for n in names], fontsize=7.5)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper right")
    ax.set_title("Benchmark end-to-end (validation, scene sintetis mirip webcam) - set A", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=250, help="jumlah scene per set (A dan B)")
    args = ap.parse_args()
    cfg = load_settings()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    clf = WasteClassifier(cfg)
    c2b = build_class_to_bin(cfg, CLASS_NAMES)
    thr = float(cfg["classifier"].get("bin_threshold", cfg["classifier"]["confidence_threshold"]))
    root = Path(cfg["dataset_dir"])
    records = load_split_records("validation")
    perm = np.random.default_rng(31).permutation(len(records))
    n = min(args.n, len(records) // 2)
    idx_a, idx_b = perm[:n], perm[n:2 * n]
    base = base_params(cfg)

    print(f"Set A: {n} scene (seleksi)")
    scenes_a, seg_a = build_scenes(cfg, clf, root, records, idx_a, 50_000)
    print("  segmentasi:", seg_a)
    var_a = {}
    for name, ov in VARIANTS.items():
        var_a[name] = evaluate(clf, cfg, scenes_a, {**base, **ov}, c2b, thr)
        print(f"  {name:18s} {var_a[name]}", flush=True)

    def better(r: dict, cur: dict) -> bool:
        return r["tersortir_benar"] >= cur["tersortir_benar"] + 0.01 and r["salah_bin"] <= cur["salah_bin"] + 0.002

    # Seleksi maju (greedy) pada set A: varian terbaik lebih dulu, lalu tambah faktor lain bila masih membaik.
    chosen: dict[str, tuple] = {}
    combo, cur = dict(base), var_a["saat_ini"]
    order = sorted((n for n in VARIANTS if n != "saat_ini"), key=lambda n: -var_a[n]["tersortir_benar"])
    for name in order:
        ov = VARIANTS[name]
        if any(k in chosen for k in ov):
            continue
        cand = {**combo, **ov}
        r = var_a[name] if not chosen else evaluate(clf, cfg, scenes_a, cand, c2b, thr)
        if better(r, cur):
            combo, cur = cand, r
            chosen.update({k: (v, name) for k, v in ov.items()})
            print(f"  + {name:16s} -> {r}", flush=True)
    if chosen:
        var_a["gabungan"] = cur

    print(f"Set B: {n} scene (konfirmasi sekali)")
    scenes_b, seg_b = build_scenes(cfg, clf, root, records, idx_b, 90_000)
    print("  segmentasi:", seg_b)
    var_b = {"saat_ini": evaluate(clf, cfg, scenes_b, base, c2b, thr)}
    if chosen:
        var_b["gabungan"] = evaluate(clf, cfg, scenes_b, combo, c2b, thr)
    for k, v in var_b.items():
        print(f"  {k:18s} {v}")

    res = {
        "note": "Scene sintetis dari split VALIDATION RealWaste (test split tidak dipakai). Bukan pengganti uji webcam berlabel.",
        "bin_threshold": thr, "parameter_saat_ini": base,
        "faktor_terpilih": {k: {"nilai": v, "varian": nm} for k, (v, nm) in chosen.items()},
        "parameter_gabungan": combo,
        "set_A": {"n": n, "segmentasi": seg_a, "varian": var_a},
        "set_B": {"n": n, "segmentasi": seg_b, "varian": var_b},
    }
    (OUT / "pipeline_benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    figure(res, OUT / "fig_pipeline_benchmark.png")
    print(f"Simpan: {OUT / 'pipeline_benchmark.json'}")


if __name__ == "__main__":
    main()
