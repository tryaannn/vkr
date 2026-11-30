"""Log hasil deteksi nyata (webcam/video) untuk perbaikan model.

Setiap pemilahan disimpan lengkap agar bisa dianalisis, dilabeli, dan dijadikan data latih/validasi baru:

    outputs/deteksi_nyata/<stamp>/
        detections.jsonl        satu baris JSON per deteksi (prediksi, 9 probabilitas, P(bin), konfigurasi, file)
        labels.csv              label manusia (append-only; entri terakhir per id yang berlaku)
        img/<id>_raw.png        crop persegi tanpa mask (frame terakhir)
        img/<id>_masked.png     crop yang benar-benar masuk model (frame terakhir)
        img/<id>_v<k>.png       semua crop voting (masukan model, k = 0..N-1)
        img/<id>_frame.jpg      frame kamera penuh (untuk uji ulang segmentasi)
        img/<id>_mask.png       mask objek ukuran frame

Label = salah satu nama kelas RealWaste, atau BUKAN_SAMPAH (deteksi palsu: tangan, bayangan, latar).
Deteksi diberi tanda `prioritas` (REJECT / margin top-1 vs top-2 kecil / voting tidak bulat) agar
pelabelan didahulukan pada contoh yang paling informatif (prinsip active learning: uncertainty sampling).
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

FALSE_DETECTION = "BUKAN_SAMPAH"
REJECT = "REJECT"
IGNORED = "ABAIKAN"  # kepala webcam menilai bukan sampah: robot tidak bergerak (sama dengan app.IGNORED)
LOW_MARGIN = 0.15  # selisih P(top-1) - P(top-2) di bawah ini dianggap ragu
LABEL_FIELDS = ["id", "label", "waktu", "oleh"]


def priority_reasons(probs: np.ndarray, bin_name: str, agree: int, n_votes: int,
                     low_margin: float = LOW_MARGIN) -> list[str]:
    """Alasan sebuah deteksi layak didahulukan untuk dilabeli (kosong = tidak prioritas)."""
    top = np.sort(np.asarray(probs, float))[::-1]
    reasons = []
    if bin_name == REJECT:
        reasons.append("reject")
    if len(top) > 1 and top[0] - top[1] < low_margin:
        reasons.append("margin_kecil")
    if n_votes > 1 and agree < n_votes:
        reasons.append("voting_tidak_bulat")
    return reasons


def entropy(probs: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, float), 1e-12, 1.0)
    return float(-(p * np.log(p)).sum())


class DetectionLogger:
    """Penyimpan deteksi nyata per sesi. Aman dipanggil dari loop real-time (tulis lalu flush)."""

    def __init__(self, root: Path, class_names: tuple[str, ...], meta: dict[str, Any] | None = None,
                 stamp: str | None = None) -> None:
        self.class_names = tuple(class_names)
        self.dir = Path(root) / (stamp or datetime.now().strftime("%Y%m%d_%H%M%S"))
        self.img_dir = self.dir / "img"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.meta = meta or {}
        (self.dir / "sesi.json").write_text(json.dumps({"mulai": _now(), "kelas": list(self.class_names),
                                                       **self.meta}, indent=2, ensure_ascii=False), "utf-8")
        self._jsonl = (self.dir / "detections.jsonl").open("a", encoding="utf-8")
        new = not (self.dir / "labels.csv").exists()
        self._labels = (self.dir / "labels.csv").open("a", newline="", encoding="utf-8")
        self._lw = csv.writer(self._labels)
        if new:
            self._lw.writerow(LABEL_FIELDS)
        self.count = 0
        self.last_id: str | None = None
        self.last_label: str | None = None

    def log(self, *, source: str, probs: np.ndarray, bin_name: str, bin_conf: float,
            bin_probs: dict[str, float] | None, agree: int, vote_crops: list[np.ndarray],
            raw_crop: np.ndarray | None = None, frame: np.ndarray | None = None,
            mask: np.ndarray | None = None, bbox: tuple[int, int, int, int] | None = None,
            latency_ms: float | None = None, extra: dict[str, Any] | None = None) -> str:
        self.count += 1
        det_id = f"{datetime.now():%H%M%S}_{self.count:04d}"
        probs = np.asarray(probs, float)
        idx = int(probs.argmax())
        files: dict[str, Any] = {"votes": []}
        for k, c in enumerate(vote_crops):
            name = f"{det_id}_v{k}.png"
            cv2.imwrite(str(self.img_dir / name), c)
            files["votes"].append(name)
        if vote_crops:
            files["masked"] = f"{det_id}_masked.png"
            cv2.imwrite(str(self.img_dir / files["masked"]), vote_crops[-1])
        for key, img, ext in (("raw", raw_crop, "png"), ("frame", frame, "jpg"), ("mask", mask, "png")):
            if img is not None:
                files[key] = f"{det_id}_{key}.{ext}"
                params = [cv2.IMWRITE_JPEG_QUALITY, 92] if ext == "jpg" else []
                cv2.imwrite(str(self.img_dir / files[key]), img, params)
        top = np.sort(probs)[::-1]
        rec = {
            "id": det_id, "waktu": _now(), "sumber": source,
            "prediksi": self.class_names[idx], "confidence": round(float(probs[idx]), 5),
            "margin": round(float(top[0] - top[1]) if len(top) > 1 else 1.0, 5),
            "entropi": round(entropy(probs), 5),
            "probs": {n: round(float(p), 5) for n, p in zip(self.class_names, probs)},
            "bin": bin_name, "bin_conf": round(float(bin_conf), 5),
            "bin_probs": {b: round(float(p), 5) for b, p in (bin_probs or {}).items()},
            "suara": f"{agree}/{len(vote_crops)}",
            "prioritas": priority_reasons(probs, bin_name, agree, len(vote_crops)),
            "bbox": list(map(int, bbox)) if bbox is not None else None,
            "latensi_ms": None if latency_ms is None else round(float(latency_ms), 1),
            "file": files, **(extra or {}),
        }
        self._jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._jsonl.flush()
        self.last_id, self.last_label = det_id, None
        return det_id

    def label(self, label: str, det_id: str | None = None, by: str = "app") -> str | None:
        """Beri label pada deteksi (default: deteksi terakhir). Kembalikan id yang dilabeli."""
        det_id = det_id or self.last_id
        if det_id is None:
            return None
        if label not in self.class_names and label not in (FALSE_DETECTION, ""):
            raise ValueError(f"Label tidak dikenal: {label}")
        self._lw.writerow([det_id, label, _now(), by])
        self._labels.flush()
        if det_id == self.last_id:
            self.last_label = label
        return det_id

    def close(self) -> None:
        self._jsonl.close()
        self._labels.close()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---- baca ulang sesi ---------------------------------------------------------

def session_dirs(paths: Iterable[Path | str]) -> list[Path]:
    """Terima folder sesi atau folder induk (outputs/deteksi_nyata) -> daftar folder sesi."""
    out: list[Path] = []
    for p in map(Path, paths):
        if (p / "detections.jsonl").exists():
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(d for d in p.iterdir() if (d / "detections.jsonl").exists()))
    return out


def read_labels(session: Path) -> dict[str, str]:
    """Label terakhir per id; label kosong = label dihapus."""
    f = Path(session) / "labels.csv"
    labels: dict[str, str] = {}
    if f.exists():
        with f.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                labels[row["id"]] = row["label"]
    return {k: v for k, v in labels.items() if v}


def load_records(sessions: Iterable[Path | str]) -> list[dict[str, Any]]:
    """Semua deteksi dari sesi-sesi, dengan kunci tambahan: sesi, img_dir, label (None bila belum)."""
    recs: list[dict[str, Any]] = []
    for s in session_dirs(sessions):
        labels = read_labels(s)
        with (s / "detections.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                r.update(sesi=s.name, img_dir=str(s / "img"), label=labels.get(r["id"]))
                recs.append(r)
    return recs


# ---- ringkasan untuk perbaikan model ----------------------------------------

def summarize(recs: list[dict[str, Any]], class_names: tuple[str, ...], class_to_bin: dict[str, str],
              thresholds: Iterable[float] = (0.4, 0.5, 0.55, 0.61, 0.7, 0.8, 0.9),
              target_per_class: int = 30) -> dict[str, Any]:
    """Statistik deteksi nyata. Metrik akurasi hanya dari deteksi berlabel (bukan BUKAN_SAMPAH).

    Hasil kecil (n < ~50) hanya indikatif; jangan dipakai sebagai angka akurasi final tanpa menyebut n.
    """
    n = len(recs)
    out: dict[str, Any] = {
        "n_deteksi": n,
        "n_sesi": len({r["sesi"] for r in recs}),
        "reject_rate": _rate(sum(r["bin"] == REJECT for r in recs), n),
        "mean_bin_conf": float(np.mean([r["bin_conf"] for r in recs])) if n else None,
        "distribusi_prediksi": dict(Counter(r["prediksi"] for r in recs).most_common()),
        "distribusi_bin": dict(Counter(r["bin"] for r in recs).most_common()),
        "n_prioritas_belum_label": sum(bool(r["prioritas"]) and r["label"] is None for r in recs),
    }
    labeled = [r for r in recs if r["label"]]
    false_det = [r for r in labeled if r["label"] == FALSE_DETECTION]
    obj = [r for r in labeled if r["label"] != FALSE_DETECTION]
    out.update(n_berlabel=len(labeled), n_deteksi_palsu=len(false_det),
               rasio_deteksi_palsu=_rate(len(false_det), len(labeled)), n_objek_berlabel=len(obj))
    if any(r["bin"] == IGNORED for r in recs):  # sesi dengan filter bukan-sampah aktif
        out["filter_bukan_sampah"] = {
            "n_diabaikan": sum(r["bin"] == IGNORED for r in recs),
            "palsu_tertahan": _rate(sum(r["bin"] == IGNORED for r in false_det), len(false_det)),
            "objek_terbuang": _rate(sum(r["bin"] == IGNORED for r in obj), len(obj))}
    per_class = Counter(r["label"] for r in obj)
    out["label_per_kelas"] = {c: per_class.get(c, 0) for c in class_names}
    out["kekurangan_data_per_kelas"] = {c: max(0, target_per_class - per_class.get(c, 0)) for c in class_names}
    if not obj:
        return out
    idx = {c: i for i, c in enumerate(class_names)}
    k = len(class_names)
    cm = np.zeros((k, k), int)
    for r in obj:
        cm[idx[r["label"]], idx[r["prediksi"]]] += 1
    true_bin = [class_to_bin[r["label"]] for r in obj]
    pred_bin_argmax = [max(r["bin_probs"], key=r["bin_probs"].get) if r["bin_probs"]
                       else class_to_bin[r["prediksi"]] for r in obj]
    accepted = [r["bin"] not in (REJECT, IGNORED) for r in obj]
    bin_ok = [b == t for b, t in zip(pred_bin_argmax, true_bin)]
    n_obj = len(obj)
    n_acc = sum(accepted)
    out.update(
        akurasi_kelas=float(np.trace(cm) / n_obj),
        akurasi_bin_tanpa_reject=float(np.mean(bin_ok)),
        cakupan=n_acc / n_obj,
        akurasi_bin_diterima=_rate(sum(a and ok for a, ok in zip(accepted, bin_ok)), n_acc),
        salah_bin=sum(a and not ok for a, ok in zip(accepted, bin_ok)) / n_obj,
        terpilah_benar=sum(a and ok for a, ok in zip(accepted, bin_ok)) / n_obj,
        recall_per_kelas={c: _rate(int(cm[i, i]), int(cm[i].sum())) for i, c in enumerate(class_names)},
        confusion={"baris_label_kolom_prediksi": list(class_names), "matriks": cm.tolist()},
    )
    pairs = Counter((r["label"], r["prediksi"]) for r in obj if r["label"] != r["prediksi"])
    out["kebingungan_teratas"] = [{"label": a, "prediksi": b, "n": c} for (a, b), c in pairs.most_common(5)]
    # Sapuan ambang P(bin) pada data nyata berlabel: dasar menimbang ulang ambang REJECT.
    sweep = []
    confs = np.array([r["bin_conf"] for r in obj])
    ok = np.array(bin_ok)
    for t in thresholds:
        a = confs >= t
        sweep.append({"ambang": t, "cakupan": float(a.mean()),
                      "akurasi_bin_diterima": float(ok[a].mean()) if a.any() else None,
                      "salah_bin": float((a & ~ok).mean())})
    out["sapuan_ambang"] = sweep
    return out


def _rate(a: int, b: int) -> float | None:
    return a / b if b else None
