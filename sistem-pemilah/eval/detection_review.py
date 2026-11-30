"""Review, ringkasan, dan ekspor log deteksi nyata (hasil app.py -> outputs/deteksi_nyata/<stamp>/).

    python -m eval.detection_review                         # review interaktif semua sesi (prioritas dulu)
    python -m eval.detection_review outputs/deteksi_nyata/<stamp> --all   # termasuk yang sudah dilabeli
    python -m eval.detection_review --summary               # ringkasan -> outputs/deteksi_nyata/ringkasan.json
    python -m eval.detection_review outputs/deteksi_nyata/<stamp> --summary --out outputs/deteksi_nyata/ringkasan_pad20.json
                                                            # A/B per konfigurasi (mask/pad tercatat di sesi.json)
    python -m eval.detection_review --export class --out outputs/dataset_webcam   # ImageFolder per kelas (fine-tune)
    python -m eval.detection_review --export bin --out outputs/crops/nyata        # untuk tune_decision --crops

Tombol review: 1-9 kelas (urutan di layar) | y prediksi benar | 0 bukan sampah | u hapus label
               spasi/d lewati | a kembali | q keluar. Label langsung ditulis ke labels.csv sesi.

Catatan perbaikan model: crop voting dari satu deteksi hampir identik. Saat membagi train/val, bagi per
kolom `grup` (id deteksi) di manifest.csv, jangan per gambar, agar tidak bocor. Data webcam berlabel ini
TIDAK boleh dicampur ke test split RealWaste.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import OUTPUT_DIR, load_settings  # noqa: E402
from robot.mapping import build_class_to_bin  # noqa: E402
from vision.detection_log import FALSE_DETECTION, LABEL_FIELDS, load_records, session_dirs, summarize  # noqa: E402

CLASS_NAMES = ("Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash",
               "Paper", "Plastic", "Textile Trash", "Vegetation")  # = src.models.config.CLASS_NAMES (tanpa muat torch)
ROOT = OUTPUT_DIR / "deteksi_nyata"
WIN = "Review deteksi nyata"
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _img(rec: dict, key: str) -> np.ndarray | None:
    name = rec["file"].get(key)
    if not name:
        return None
    return cv2.imread(str(Path(rec["img_dir"]) / name))


def _tile(img: np.ndarray | None, w: int, h: int) -> np.ndarray:
    if img is None:
        return np.full((h, w, 3), 45, np.uint8)
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), 45, np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def render(rec: dict, pos: int, total: int) -> np.ndarray:
    canvas = np.full((560, 1180, 3), 30, np.uint8)
    canvas[40:360, 10:330] = _tile(_img(rec, "masked"), 320, 320)
    canvas[40:360, 340:660] = _tile(_img(rec, "raw"), 320, 320)
    frame = _img(rec, "frame")
    if frame is not None and rec.get("bbox"):
        x, y, w, h = rec["bbox"]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    canvas[40:280, 670:990] = _tile(frame, 320, 240)
    for x, t in ((10, "masukan model"), (340, "crop mentah"), (670, "frame")):
        cv2.putText(canvas, t, (x, 30), FONT, 0.5, (200, 200, 200), 1)
    cv2.putText(canvas, f"{pos + 1}/{total}  {rec['sesi']}/{rec['id']}", (670, 305), FONT, 0.45, (170, 170, 170), 1)
    col = (60, 60, 240) if rec["bin"] == "REJECT" else (80, 230, 80)
    cv2.putText(canvas, f"{rec['prediksi']} ({rec['confidence']:.2f}) -> {rec['bin']} ({rec['bin_conf']:.2f})",
                (670, 335), FONT, 0.5, col, 1)
    cv2.putText(canvas, f"suara {rec['suara']}  {','.join(rec['prioritas']) or '-'}", (670, 360), FONT, 0.45,
                (0, 200, 255), 1)
    lab = rec.get("label")
    cv2.putText(canvas, f"LABEL: {lab or '(belum)'}", (10, 400), FONT, 0.75,
                (80, 230, 80) if lab else (0, 200, 255), 2)
    probs = rec["probs"]
    for i, name in enumerate(CLASS_NAMES):
        y = 430 + 14 * (i % 5) * 2
        x = 10 + 590 * (i // 5)
        p = probs.get(name, 0.0)
        cv2.putText(canvas, f"{i + 1} {name[:20]}", (x, y), FONT, 0.45, (230, 230, 230), 1)
        cv2.rectangle(canvas, (x + 200, y - 10), (x + 200 + int(300 * p), y), (120, 120, 120), -1)
        cv2.putText(canvas, f"{p:.2f}", (x + 510, y), FONT, 0.45, (230, 230, 230), 1)
    cv2.putText(canvas, "y benar | 0 bukan sampah | u hapus | spasi lewati | a kembali | q keluar",
                (670, 395), FONT, 0.42, (170, 170, 170), 1)
    return canvas


def write_label(rec: dict, label: str) -> None:
    f = Path(rec["img_dir"]).parent / "labels.csv"
    new = not f.exists()
    from datetime import datetime
    with f.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(LABEL_FIELDS)
        w.writerow([rec["id"], label, datetime.now().isoformat(timespec="seconds"), "review"])
    rec["label"] = label or None


def review(recs: list[dict], include_labeled: bool) -> None:
    todo = [r for r in recs if include_labeled or not r["label"]]
    todo.sort(key=lambda r: (not r["prioritas"], r["bin_conf"]))  # prioritas & paling ragu dulu
    if not todo:
        print("Tidak ada deteksi untuk direview (pakai --all untuk menampilkan yang sudah dilabeli).")
        return
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    i = 0
    while 0 <= i < len(todo):
        rec = todo[i]
        cv2.imshow(WIN, render(rec, i, len(todo)))
        key = cv2.waitKey(0) & 0xFF
        label = None
        if ord("1") <= key <= ord("9"):
            label = CLASS_NAMES[key - ord("1")]
        elif key == ord("0"):
            label = FALSE_DETECTION
        elif key == ord("y"):
            label = rec["prediksi"]
        elif key == ord("u"):
            write_label(rec, "")
            continue
        elif key == ord("a"):
            i = max(0, i - 1)
            continue
        elif key in (ord(" "), ord("d")):
            i += 1
            continue
        elif key == ord("q") or key == 27:
            break
        else:
            continue
        write_label(rec, label)
        print(f"{rec['sesi']}/{rec['id']}: {label}")
        i += 1
    cv2.destroyAllWindows()
    n_lab = sum(bool(r["label"]) for r in recs)
    print(f"Berlabel: {n_lab}/{len(recs)}")


def export(recs: list[dict], kind: str, out: Path, class_to_bin: dict[str, str]) -> None:
    """class: <out>/<Kelas>/<sesi>_<id>_v<k>.png (+ manifest.csv kolom grup) | bin: <out>/<BIN>/<..>_raw/_masked.png"""
    rows = []
    obj = [r for r in recs if r["label"] and r["label"] != FALSE_DETECTION]
    for r in obj:
        src = Path(r["img_dir"])
        group = f"{r['sesi']}_{r['id']}"
        if kind == "class":
            d = out / r["label"]
            names = r["file"].get("votes") or [r["file"]["masked"]]
        else:
            d = out / class_to_bin[r["label"]]
            names = [r["file"][k] for k in ("raw", "masked") if r["file"].get(k)]
        d.mkdir(parents=True, exist_ok=True)
        for n in names:
            dst = d / f"{r['sesi']}_{n}"
            shutil.copy2(src / n, dst)
            rows.append({"file": str(dst.relative_to(out)).replace("\\", "/"), "label": r["label"],
                         "bin": class_to_bin[r["label"]], "grup": group, "prediksi": r["prediksi"],
                         "bin_conf": r["bin_conf"]})
    out.mkdir(parents=True, exist_ok=True)
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "label", "bin", "grup", "prediksi", "bin_conf"])
        w.writeheader()
        w.writerows(rows)
    print(f"Ekspor {kind}: {len(obj)} deteksi, {len(rows)} gambar -> {out}")
    if kind == "bin":
        print(f"A/B: python -m eval.tune_decision --crops {out}")


def print_summary(s: dict) -> None:
    def pct(v):
        return "-" if v is None else f"{100 * v:.1f}%"
    print(f"Deteksi: {s['n_deteksi']} ({s['n_sesi']} sesi) | REJECT {pct(s['reject_rate'])} | "
          f"berlabel {s['n_berlabel']} (deteksi palsu {s['n_deteksi_palsu']}) | "
          f"prioritas belum dilabeli {s['n_prioritas_belum_label']}")
    print("Prediksi:", s["distribusi_prediksi"])
    if "filter_bukan_sampah" in s:
        f = s["filter_bukan_sampah"]
        print(f"Filter bukan sampah: diabaikan {f['n_diabaikan']} | palsu tertahan {pct(f['palsu_tertahan'])} | "
              f"objek terbuang {pct(f['objek_terbuang'])}")
    if "akurasi_kelas" in s:
        n = s["n_objek_berlabel"]
        print(f"Objek berlabel n={n}{'  (n kecil: indikatif saja)' if n < 50 else ''}")
        print(f"  akurasi kelas {pct(s['akurasi_kelas'])} | akurasi bin (tanpa reject) "
              f"{pct(s['akurasi_bin_tanpa_reject'])} | cakupan {pct(s['cakupan'])} | "
              f"akurasi bin diterima {pct(s['akurasi_bin_diterima'])} | salah bin {pct(s['salah_bin'])} | "
              f"terpilah benar {pct(s['terpilah_benar'])}")
        print("  kebingungan teratas:", ", ".join(f"{k['label']}->{k['prediksi']} ({k['n']})"
                                                  for k in s["kebingungan_teratas"]) or "-")
        print("  sapuan ambang P(bin):")
        for row in s["sapuan_ambang"]:
            print(f"    {row['ambang']:.2f}: cakupan {pct(row['cakupan'])}, akurasi diterima "
                  f"{pct(row['akurasi_bin_diterima'])}, salah bin {pct(row['salah_bin'])}")
    need = {k: v for k, v in s["kekurangan_data_per_kelas"].items() if v}
    if need:
        print("Kekurangan label untuk fine-tune (target/kelas):", need)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*", help="folder sesi atau folder induk (default outputs/deteksi_nyata)")
    ap.add_argument("--all", action="store_true", help="review juga deteksi yang sudah dilabeli")
    ap.add_argument("--summary", action="store_true", help="cetak + simpan ringkasan JSON")
    ap.add_argument("--export", choices=["class", "bin"], help="ekspor deteksi berlabel")
    ap.add_argument("--out", help="folder tujuan ekspor, atau file JSON ringkasan untuk --summary")
    ap.add_argument("--target", type=int, default=30, help="target jumlah label per kelas (ringkasan)")
    args = ap.parse_args()
    recs = load_records(args.sessions or [ROOT])
    if not recs:
        raise SystemExit(f"Tidak ada log deteksi di {args.sessions or ROOT}. Jalankan app.py (webcam) dulu.")
    class_to_bin = build_class_to_bin(load_settings(), CLASS_NAMES)
    if args.export:
        if not args.out:
            ap.error("--out wajib untuk --export")
        export(recs, args.export, Path(args.out), class_to_bin)
    elif args.summary:
        s = summarize(recs, CLASS_NAMES, class_to_bin, target_per_class=args.target)
        for d in session_dirs(args.sessions or [ROOT]):
            m = json.loads((d / "sesi.json").read_text("utf-8")) if (d / "sesi.json").exists() else {}
            print(f"Sesi {d.name}: mask_background={m.get('mask_background')} pad_ratio={m.get('pad_ratio')} "
                  f"mask_fill={m.get('mask_fill')} segmentasi={m.get('segmentasi')}")
        print_summary(s)
        dst = Path(args.out) if args.out else ROOT / "ringkasan.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(s, indent=2, ensure_ascii=False), "utf-8")
        print(f"-> {dst}")
    else:
        review(recs, args.all)


if __name__ == "__main__":
    main()
