"""Benchmark segmentasi sintetis: metode legacy vs enhanced (TIDAK memakai test split).

Objek = poligon/elips acak bertekstur citra RealWaste split VALIDATION, ditempel di latar meja bertekstur
dengan derau sensor. Setiap skenario berjalan sebagai aliran frame seperti webcam:
  kalibrasi (30 frame) -> 4 frame kosong (1 frame berisi kedip pantulan) -> objek diam 60 frame -> objek diangkat 10 frame.
Kasus: normal, warna_kontras_rendah (kecerahan objek ~ latar), terpecah (pita tengah transparan),
tepi_lemah (sebagian objek pudar mirip latar).

Metrik: IoU mask & bbox (frame ke-10 dan ke-60 objek diam), deteksi palsu pada frame kosong/kedip,
ghost setelah objek diangkat, latensi segmentasi, serta (enhanced) IoU & latensi refine GrabCut.

Keluaran: outputs/eval/segmentation_v2.json, outputs/eval/fig_segmentation_steps_v2.png,
          outputs/eval/fig_segmentation_compare.png
Opsional: bila ada outputs/seg_debug/<sesi>/ (app.py --save-seg), frame nyata diproses ulang dengan
          kedua metode -> outputs/eval/seg_real/<sesi>_<frame>.png (perbandingan visual).
Jalankan dari folder sistem-pemilah:  python -m eval.seg_benchmark
"""
from __future__ import annotations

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

from settings import OUTPUT_DIR, attach_dl_repo, load_settings  # noqa: E402
from vision.segmentation import BackgroundSegmenter  # noqa: E402

attach_dl_repo()
from src.dataset import load_split_records  # noqa: E402

OUT = OUTPUT_DIR / "eval"
H, W = 480, 640
CASES = ["normal", "warna_kontras_rendah", "terpecah", "tepi_lemah"]
N_PER_CASE = 20
STAY = 60
SIGMA = 3.0


def table_bg(rng: np.random.Generator) -> np.ndarray:
    """Latar meja: warna dasar acak + gradien cahaya + serat kayu halus."""
    base = rng.integers(90, 190, 3).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    grad = 1 + 0.12 * (xx / W - 0.5) + 0.08 * (yy / H - 0.5)
    grain = cv2.GaussianBlur(rng.normal(0, 10, (H, W)).astype(np.float32), (0, 0), sigmaX=9, sigmaY=1.5)
    img = base[None, None, :] * grad[..., None] + grain[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def random_shape(rng: np.random.Generator, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    cx, cy = rng.integers(x0 + 110, x1 - 110), rng.integers(y0 + 100, y1 - 100)
    if rng.random() < 0.5:
        ax = (int(rng.integers(45, 95)), int(rng.integers(40, 85)))
        cv2.ellipse(m, (int(cx), int(cy)), ax, float(rng.uniform(0, 180)), 0, 360, 255, -1)
    else:
        k = int(rng.integers(5, 9))
        ang = np.sort(rng.uniform(0, 2 * np.pi, k))
        r = rng.uniform(45, 95, k)
        pts = np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], 1).astype(np.int32)
        cv2.fillPoly(m, [pts], 255)
    return m


def make_object(case: str, rng: np.random.Generator, bg: np.ndarray, tex: np.ndarray,
                mask: np.ndarray) -> np.ndarray:
    """Frame dengan objek (tanpa derau). GT = mask."""
    frame = bg.copy()
    obj = tex.astype(np.float32)
    if case == "warna_kontras_rendah":
        # Kecerahan objek disamakan dengan latar setempat; hanya warna (a, b) yang berbeda.
        lab = cv2.cvtColor(tex, cv2.COLOR_BGR2LAB).astype(np.float32)
        bl = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[..., 0] = bl[..., 0] + 0.25 * (lab[..., 0] - lab[..., 0].mean())
        chroma = lab[..., 1:] - 128
        n = np.linalg.norm(chroma.reshape(-1, 2).mean(0)) + 1e-6
        lab[..., 1:] = 128 + chroma * max(1.0, 14 / n)  # pastikan beda warna nyata
        obj = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    alpha = (mask > 0).astype(np.float32)
    ys, xs = np.nonzero(mask)
    if case == "terpecah":
        # Pita transparan melintang objek (plastik bening): hampir sama dengan latar.
        cx = int(xs.mean())
        band = (np.abs(np.arange(W) - cx) < rng.integers(5, 9))[None, :] & (mask > 0)
        alpha[band] = 0.08
    elif case == "tepi_lemah":
        # Sepertiga objek pudar (selisih kecil terhadap latar).
        cut = np.percentile(xs, 66)
        weak = (np.arange(W)[None, :] > cut) & (mask > 0)
        alpha[weak] = 0.3
    a = alpha[..., None]
    frame = a * obj + (1 - a) * frame.astype(np.float32)
    return np.clip(frame, 0, 255).astype(np.uint8)


class Noise:
    """Derau sensor Gaussian; 16 pola acak yang dipilih acak tiap frame (lebih cepat dari sampling ulang)."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.bank = [rng.normal(0, SIGMA, (H, W, 3)).astype(np.float32) for _ in range(16)]

    def __call__(self, img: np.ndarray) -> np.ndarray:
        n = self.bank[int(self.rng.integers(len(self.bank)))]
        return np.clip(img + n, 0, 255).astype(np.uint8)


def iou_mask(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def iou_box(a, b) -> float:
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def full_mask(seg: BackgroundSegmenter, det) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    if det is not None and det.mask is not None:
        rx, ry = det.roi_origin
        h, w = det.mask.shape
        m[ry:ry + h, rx:rx + w] = det.mask
    return m


def run_scene(cfg: dict, method: str, case: str, seed: int, tex: np.ndarray) -> dict:
    rng = np.random.default_rng(seed)
    scfg = {**cfg, "segmentation": {**cfg["segmentation"], "method": method}}
    seg = BackgroundSegmenter(scfg)
    bg = table_bg(rng)
    rx0, ry0, rx1, ry1 = seg.roi_rect((H, W))
    gt = random_shape(rng, rx0, ry0, rx1, ry1)
    tex = cv2.resize(tex, (W, H))
    clean = make_object(case, rng, bg, tex, gt)
    flash = bg.copy()
    fx, fy = int(rng.integers(rx0 + 60, rx1 - 60)), int(rng.integers(ry0 + 60, ry1 - 60))
    cv2.ellipse(flash, (fx, fy), (60, 38), 0, 0, 360, (250, 250, 250), -1)  # > min_area: lolos filter luas
    flash = cv2.GaussianBlur(flash, (9, 9), 0)
    noisy = Noise(np.random.default_rng(seed + 10_000))
    seg.start_calibration()
    while not seg.feed_background(noisy(bg)):
        pass
    fp = 0
    for f in (bg, flash, bg, bg):
        fp += seg.segment(noisy(f)) is not None
    gt_box = cv2.boundingRect(gt)
    res, times, missed = {}, [], 0
    for t in range(STAY):
        fr = noisy(clean)
        t0 = time.perf_counter()
        det = seg.segment(fr)
        times.append((time.perf_counter() - t0) * 1000)
        if t >= 2 and det is None:
            missed += 1
        if t in (9, STAY - 1):
            tag = "f10" if t == 9 else "f60"
            m = full_mask(seg, det)
            res[f"mask_iou_{tag}"] = iou_mask(m, gt)
            res[f"bbox_iou_{tag}"] = iou_box(det.bbox, gt_box) if det is not None else 0.0
            if tag == "f10":
                res["_det10"], res["_frame10"] = det, fr
    ghost = sum(seg.segment(noisy(bg)) is not None for _ in range(10))
    res.update(fp_empty_frames=fp, ghost_frames=ghost, missed_frames=missed, ms=float(np.mean(times)))
    if method == "enhanced" and res["_det10"] is not None:
        t0 = time.perf_counter()
        ref = seg.refine_grabcut(res["_frame10"], full_mask(seg, res["_det10"]))
        res["grabcut_ms"] = (time.perf_counter() - t0) * 1000
        res["grabcut_mask_iou"] = iou_mask(ref, gt)
    res["_gt"], res["_clean"], res["_seg"] = gt, clean, seg
    return res


def summarize(rows: list[dict]) -> dict:
    keys = ["mask_iou_f10", "mask_iou_f60", "bbox_iou_f10", "bbox_iou_f60", "ms", "grabcut_ms", "grabcut_mask_iou"]
    out = {k: round(float(np.mean([r[k] for r in rows if k in r])), 4) for k in keys if any(k in r for r in rows)}
    out["bbox_iou_f10_ge_0.8"] = round(float(np.mean([r["bbox_iou_f10"] >= 0.8 for r in rows])), 4)
    out["false_positive_rate_empty"] = round(float(np.sum([r["fp_empty_frames"] for r in rows]) / (4 * len(rows))), 4)
    out["ghost_rate_after_removal"] = round(float(np.sum([r["ghost_frames"] for r in rows]) / (10 * len(rows))), 4)
    out["missed_rate_object_present"] = round(float(np.sum([r["missed_frames"] for r in rows]) / ((STAY - 2) * len(rows))), 4)
    out["n_scenes"] = len(rows)
    return out


def draw_box(img, box, col, th=2):
    x, y, w, h = box
    cv2.rectangle(img, (x, y), (x + w, y + h), col, th)


def figure_steps(cfg: dict, tex: np.ndarray, path: Path) -> None:
    """Tahapan metode enhanced pada satu kasus sulit + pembanding legacy."""
    case, seed = "tepi_lemah", 7
    r_new = run_scene(cfg, "enhanced", case, seed, tex)
    r_old = run_scene(cfg, "legacy", case, seed, tex)
    seg, det, fr = r_new["_seg"], r_new["_det10"], r_new["_frame10"]
    # Skenario sudah selesai (objek diangkat); ulangi frame objek agar filter temporal & last_debug terisi.
    for _ in range(seg.temporal_votes):
        det = seg.segment(fr)
    dbg = seg.last_debug
    rx0, ry0, rx1, ry1 = seg.roi_rect(fr.shape)
    hyst = np.zeros((*dbg["weak"].shape, 3), np.uint8)
    hyst[dbg["weak"] > 0] = (255, 200, 0)
    hyst[dbg["strong"] > 0] = (255, 40, 40)
    vis = fr.copy()
    gt_box = cv2.boundingRect(r_new["_gt"])
    draw_box(vis, gt_box, (255, 255, 255), 1)
    if r_old["_det10"] is not None:
        draw_box(vis, r_old["_det10"].bbox, (0, 0, 255), 2)
    if det is not None:
        cv2.drawContours(vis, [c.astype(np.int32) for c in det.contours], -1, (0, 255, 0), 2)
        draw_box(vis, det.bbox, (0, 255, 0), 2)
    crop = seg.masked_crop(fr, det)[0] if det is not None else np.zeros((50, 50, 3), np.uint8)
    panels = [("1. Frame masukan", cv2.cvtColor(fr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2RGB)),
              ("2. D = max(wL|dL|, wC|dab|) (Lab)", dbg["diff"]),
              ("3. Histeresis: inti kuat (merah)\n+ lemah terhubung (kuning)", hyst),
              ("4. Gabung komponen + isi lubang\n+ filter temporal", dbg["final"]),
              ("5. Hasil: hijau = baru, merah = lama,\nputih = acuan", cv2.cvtColor(vis[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2RGB)),
              ("6. Crop ber-mask ke CNN", cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))]
    fig, axes = plt.subplots(1, 6, figsize=(19, 3.6), dpi=160)
    for a, (t, im) in zip(axes, panels):
        a.imshow(im, cmap="magma" if t.startswith("2") else ("gray" if im.ndim == 2 else None))
        a.set_title(t, fontsize=8.5)
        a.axis("off")
    fig.suptitle("Tahapan segmentasi enhanced (ilustrasi sintetis, kasus tepi objek lemah)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_compare(summary: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=160)
    x = np.arange(len(CASES))
    for a, key, title in ((axes[0], "mask_iou_f10", "IoU mask (frame ke-10)"),
                          (axes[1], "mask_iou_f60", "IoU mask (frame ke-60, objek diam)")):
        for i, (meth, col) in enumerate((("legacy", "#9aa5b1"), ("enhanced", "#2f7ed8"))):
            v = [summary["per_case"][c][meth][key] for c in CASES]
            a.bar(x + (i - 0.5) * 0.38, v, 0.38, label=meth, color=col)
            for xi, vi in zip(x, v):
                a.text(xi + (i - 0.5) * 0.38, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=7)
        a.set_xticks(x, [c.replace("_", "\n") for c in CASES], fontsize=8)
        a.set_ylim(0, 1.08)
        a.set_title(title, fontsize=9)
        a.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def real_frames(cfg: dict) -> int:
    """Proses ulang frame webcam tersimpan (app.py --save-seg) dengan kedua metode."""
    root = OUTPUT_DIR / "seg_debug"
    if not root.is_dir():
        return 0
    out = OUT / "seg_real"
    n = 0
    for sess in sorted(p for p in root.iterdir() if p.is_dir()):
        bgp = sess / "background.png"
        if not bgp.exists():
            continue
        bg = cv2.imread(str(bgp))
        for fp in sorted(sess.glob("*_frame.png")):
            fr = cv2.imread(str(fp))
            tiles = []
            for meth, col in (("legacy", (0, 0, 255)), ("enhanced", (0, 255, 0))):
                seg = BackgroundSegmenter({**cfg, "segmentation": {**cfg["segmentation"], "method": meth}})
                seg.start_calibration()
                while not seg.feed_background(bg):
                    pass
                det = None
                for _ in range(3):
                    det = seg.segment(fr)
                vis = fr.copy()
                if det is not None:
                    cv2.drawContours(vis, [c.astype(np.int32) for c in (det.contours or [det.contour])], -1, col, 2)
                    draw_box(vis, det.bbox, col, 1)
                cv2.putText(vis, meth, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
                tiles.append(vis)
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / f"{sess.name}_{fp.stem}.png"), np.hstack(tiles))
            n += 1
    return n


def main() -> None:
    global N_PER_CASE, STAY
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_PER_CASE, help="jumlah skenario per kasus")
    ap.add_argument("--stay", type=int, default=STAY, help="jumlah frame objek diam (>=10)")
    args = ap.parse_args()
    N_PER_CASE, STAY = args.n, max(10, args.stay)
    cfg = load_settings()
    OUT.mkdir(parents=True, exist_ok=True)
    root = Path(cfg["dataset_dir"])
    records = load_split_records("validation")
    rng = np.random.default_rng(2026)
    pick = rng.choice(len(records), N_PER_CASE * len(CASES), replace=False)
    texs = [cv2.imdecode(np.fromfile(str(root / records[i][0]), np.uint8), cv2.IMREAD_COLOR) for i in pick]
    per_case = {}
    all_rows = {"legacy": [], "enhanced": []}
    for ci, case in enumerate(CASES):
        per_case[case] = {}
        for meth in ("legacy", "enhanced"):
            rows = [run_scene(cfg, meth, case, 1000 * ci + k, texs[ci * N_PER_CASE + k]) for k in range(N_PER_CASE)]
            per_case[case][meth] = summarize(rows)
            all_rows[meth] += rows
            s = per_case[case][meth]
            print(f"{case:22s} {meth:9s} maskIoU10={s['mask_iou_f10']:.3f} maskIoU60={s['mask_iou_f60']:.3f} "
                  f"bboxIoU10={s['bbox_iou_f10']:.3f} FP={s['false_positive_rate_empty']:.3f} "
                  f"ghost={s['ghost_rate_after_removal']:.3f} miss={s['missed_rate_object_present']:.3f} {s['ms']:.1f}ms", flush=True)
    summary = {
        "note": "Sintetis; tekstur objek dari split VALIDATION RealWaste (test split tidak dipakai).",
        "cases": CASES, "n_per_case": N_PER_CASE, "stay_frames": STAY, "noise_sigma": SIGMA,
        "config": {k: cfg["segmentation"][k] for k in cfg["segmentation"]},
        "overall": {m: summarize(r) for m, r in all_rows.items()},
        "per_case": per_case,
    }
    summary["real_frames_compared"] = real_frames(cfg)
    (OUT / "segmentation_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    figure_steps(cfg, texs[0], OUT / "fig_segmentation_steps_v2.png")
    figure_compare(summary, OUT / "fig_segmentation_compare.png")
    print(json.dumps(summary["overall"], indent=2))
    print(f"Simpan: {OUT / 'segmentation_v2.json'}")


if __name__ == "__main__":
    main()
