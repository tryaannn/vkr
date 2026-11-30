"""Sistem Pemilah Sampah Otomatis — integrasi visi (segmentasi + CNN) dan kontrol lengan robot (simulasi).

Contoh:
    python app.py                                  # webcam index 0
    python app.py --source video --path demo.mp4
    python app.py --source folder --path <folder gambar> --limit 30
    python app.py --record outputs/demo.mp4        # rekam jendela komposit
    python app.py --save-crops                     # simpan crop mentah + ber-mask tiap pemilahan (A/B)
    python app.py --save-seg                       # simpan latar + frame + mask tiap pemilahan (tuning segmentasi)
    python app.py --no-detlog                      # matikan log deteksi nyata (default aktif untuk webcam/video)

Tombol: q keluar | b kalibrasi ulang latar | n objek berikutnya (lepas kunci) | spasi pemicu manual | r rekam | s snapshot | f fullscreen
        m tampilan debug segmentasi (peta selisih, inti kuat, piksel lemah, mask final)
Label deteksi terakhir (log deteksi nyata -> outputs/deteksi_nyata/<stamp>/):
        1-9 kelas sebenarnya (urutan CLASS_NAMES) | y prediksi benar | 0 bukan sampah (deteksi palsu) | u hapus label
"""
from __future__ import annotations

import argparse
import csv
import random
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from settings import OUTPUT_DIR, load_settings
from robot.mapping import BIN_SHORT, REJECT, bin_names, build_class_to_bin, decide_bin, decide_bin_probs

from vision.detection_log import IGNORED  # noqa: E402  "ABAIKAN": bukan sampah, robot tidak bergerak
from robot.simulator import H as SIM_H, SortTask, SorterSim
from vision.acquisition import VideoFile, Webcam, list_images, load_image
from vision.classifier import CLASS_NAMES, Prediction, WasteClassifier, VoteCollector, aggregate_votes, gray_world
from vision.detection_log import FALSE_DETECTION, DetectionLogger
from vision.gradcam import gradcam, overlay
from vision.segmentation import BackgroundSegmenter, Detection

PANEL_H = SIM_H  # 480 — tinggi baris atas (kamera + simulasi)
CAM_W = 640
OUT_W, OUT_H = 1280, 720  # kanvas 16:9 agar pas saat fullscreen
STRIP_H = OUT_H - PANEL_H  # 240 — strip hasil deteksi di bawah
WIN = "Sistem Pemilah Sampah - VKR Kelompok ART"
FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = 30
TXT, DIM, GOOD, BAD = (230, 230, 230), (170, 170, 170), (80, 230, 80), (60, 60, 240)


def screen_size() -> tuple[int, int]:
    try:
        import ctypes
        u = ctypes.windll.user32
        return int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1))
    except Exception:
        return 1366, 768


def fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def info_strip(crop: np.ndarray | None, cam_img: np.ndarray | None, pred: Prediction | None,
               bin_name: str | None, gt: str | None, stats: str,
               bin_probs: dict[str, float] | None = None, thr: float | None = None,
               label_line: str | None = None) -> np.ndarray:
    """Strip mendatar OUT_W x STRIP_H: ROI | Grad-CAM | top-3 kelas | P(bin) | keputusan + statistik."""
    p = np.full((STRIP_H, OUT_W, 3), BG, np.uint8)
    for x in (435, 775, 1045):  # pemisah antar-bagian
        cv2.line(p, (x, 10), (x, STRIP_H - 10), (70, 70, 70), 1)
    # ROI & Grad-CAM (200x200)
    cv2.putText(p, "ROI", (10, 22), FONT, 0.5, TXT, 1)
    cv2.putText(p, "Grad-CAM", (220, 22), FONT, 0.5, TXT, 1)
    for x, img in ((10, crop), (220, cam_img)):
        if img is not None:
            p[32:232, x:x + 200] = fit(img, 200, 200)
        else:
            cv2.rectangle(p, (x, 32), (x + 199, 231), (60, 60, 60), 1)
    # Top-3 kelas
    cv2.putText(p, "Prediksi top-3 (kelas)", (450, 22), FONT, 0.5, TXT, 1)
    if pred is not None:
        for i, (name, prob) in enumerate(pred.topk(3)):
            y = 60 + 55 * i
            col = GOOD if i == 0 else (200, 200, 200)
            cv2.putText(p, name[:24], (450, y), FONT, 0.5, col, 1)
            cv2.putText(p, f"{prob:.2f}", (715, y), FONT, 0.5, col, 1)
            cv2.rectangle(p, (450, y + 8), (760, y + 20), (55, 55, 55), -1)
            cv2.rectangle(p, (450, y + 8), (450 + int(310 * prob), y + 20), col, -1)
    # P(bin)
    if bin_probs:
        cv2.putText(p, "P(bin) = jumlah P(kelas)", (790, 22), FONT, 0.5, TXT, 1)
        best = max(bin_probs, key=bin_probs.get)
        y0 = 38
        for i, (b, prob) in enumerate(bin_probs.items()):
            y = y0 + 30 * i
            col = GOOD if b == best and bin_name != REJECT else DIM
            cv2.putText(p, BIN_SHORT.get(b, b[:6]), (790, y + 14), FONT, 0.45, col, 1)
            cv2.rectangle(p, (850, y + 3), (990, y + 17), (55, 55, 55), -1)
            cv2.rectangle(p, (850, y + 3), (850 + int(140 * prob), y + 17), col, -1)
            cv2.putText(p, f"{prob:.2f}", (995, y + 14), FONT, 0.45, col, 1)
        if thr is not None:  # garis ambang REJECT
            tx = 850 + int(140 * thr)
            cv2.line(p, (tx, y0), (tx, y0 + 30 * len(bin_probs) - 8), BAD, 2)
    else:
        cv2.putText(p, "P(bin)", (790, 22), FONT, 0.5, TXT, 1)
        cv2.putText(p, "keputusan per kelas", (790, 60), FONT, 0.45, DIM, 1)
    # Keputusan + statistik
    cv2.putText(p, "KEPUTUSAN", (1060, 22), FONT, 0.5, TXT, 1)
    if pred is not None and bin_name is not None:
        bcol = BAD if bin_name == REJECT else DIM if bin_name == IGNORED else GOOD
        scale = 0.9 if len(bin_name) <= 8 else 0.7
        cv2.putText(p, bin_name, (1060, 70), FONT, scale, bcol, 2)
        if gt is not None:
            ok = gt == pred.label
            cv2.putText(p, f"GT: {gt[:14]}", (1060, 110), FONT, 0.45, DIM, 1)
            cv2.putText(p, "BENAR" if ok else "SALAH", (1060, 135), FONT, 0.55, GOOD if ok else BAD, 2)
        elif label_line:
            cv2.putText(p, label_line[:28], (1060, 110), FONT, 0.45, (0, 200, 255), 1)
    for i, line in enumerate(stats.split("\n")):
        cv2.putText(p, line, (1060, 195 + 22 * i), FONT, 0.45, (200, 200, 200), 1)
    return p


class App:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.cfg = load_settings()
        print("Memuat model EXP-10 MobileNetV3-Small ...")
        if args.head_mode == "off":
            self.cfg["classifier"]["webcam_head"] = None
        elif args.head_mode:
            self.cfg["classifier"]["webcam_head_mode"] = args.head_mode
        self.clf = WasteClassifier(self.cfg)
        self.class_to_bin = build_class_to_bin(self.cfg, CLASS_NAMES)
        self.sim = SorterSim(self.cfg, bin_names(self.cfg))
        if args.seg_method:
            self.cfg["segmentation"]["method"] = args.seg_method
        self.seg = BackgroundSegmenter(self.cfg)
        if args.pad_ratio is not None:  # A/B crop longgar (mis. botol bening) tanpa ubah config.yaml
            self.seg.pad = float(args.pad_ratio)
        c = self.cfg["classifier"]
        self.vote_n = int(c["vote_frames"])
        self.vote_sharp_rel = float(c.get("vote_sharpness_rel", 0.0))
        self.decision = c.get("decision", "class")
        self.bin_thr = float(c.get("bin_threshold", self.clf.threshold))
        self.mask_bg = bool(c.get("mask_background", False)) and not args.no_mask
        self.mask_fill = c.get("mask_fill", "gray")
        self.white_balance = float(c.get("white_balance", 0.0))  # 0 = off; 0..1 kekuatan gray-world
        if args.no_tta:
            self.clf.tta = False
        print(f"Keputusan: {self.decision} | TTA: {self.clf.tta} | mask latar: {self.mask_bg} ({self.mask_fill}) | "
              f"pad: {self.seg.pad} | WB: {self.white_balance} | filter buram: {self.vote_sharp_rel} | "
              f"kepala webcam: {self.clf.head_mode} (ambang bukan sampah {self.clf.nonwaste_threshold})")
        self.last = dict(crop=None, cam=None, pred=None, bin=None, gt=None, bin_probs=None)
        self.writer: cv2.VideoWriter | None = None
        self.record_path = Path(args.record) if args.record else None
        OUTPUT_DIR.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = OUTPUT_DIR / f"log_{args.source}_{stamp}.csv"
        self.crop_dir = OUTPUT_DIR / "crops" / stamp if args.save_crops else None
        if self.crop_dir:
            self.crop_dir.mkdir(parents=True, exist_ok=True)
        self.seg_dir = OUTPUT_DIR / "seg_debug" / stamp if args.save_seg else None
        if self.seg_dir:
            self.seg_dir.mkdir(parents=True, exist_ok=True)
        self.debug_view = False
        self.window_ready = False
        self.log_file = self.log_path.open("w", newline="", encoding="utf-8")
        self.logw = csv.writer(self.log_file)
        self.logw.writerow(["waktu", "sumber", "prediksi", "confidence", "bin", "bin_conf", "top3",
                            "latensi_klasifikasi_ms", "latensi_gradcam_ms", "ground_truth", "benar", "suara"])
        self.n_done = 0
        self.n_correct = 0
        self.fps = 0.0
        self.detlog: DetectionLogger | None = None
        if args.source != "folder" and not args.no_detlog:
            self.detlog = DetectionLogger(
                OUTPUT_DIR / "deteksi_nyata", CLASS_NAMES, stamp=stamp,
                meta={"sumber": args.source, "checkpoint": str(self.cfg["checkpoint"]), "keputusan": self.decision,
                      "bin_threshold": self.bin_thr, "tta": self.clf.tta, "mask_background": self.mask_bg,
                      "mask_fill": self.mask_fill, "pad_ratio": self.seg.pad, "segmentasi": self.seg.method,
                      "vote_frames": self.vote_n, "white_balance": self.white_balance,
                      "webcam_head_mode": self.clf.head_mode, "nonwaste_threshold": self.clf.nonwaste_threshold})
            print(f"Log deteksi nyata: {self.detlog.dir}  (label: 1-9 kelas, y benar, 0 bukan sampah, u hapus)")
            for i, n in enumerate(CLASS_NAMES, 1):
                print(f"   {i} = {n}")

    # ---- inti: klasifikasi -> keputusan -> perintah robot -------------------
    def classify_and_dispatch(self, crops: list[np.ndarray], pick_norm: tuple[float, float],
                              gt: str | None = None, source: str = "", frame: np.ndarray | None = None,
                              det: Detection | None = None) -> None:
        t0 = time.perf_counter()
        preds = [self.clf.predict_bgr(c) for c in crops]
        t_cls = (time.perf_counter() - t0) * 1000 / len(crops)
        # Voting soft: rata-rata softmax N frame; label = argmax rata-rata (konsisten dengan keputusan bin).
        pred, agree = aggregate_votes(preds)
        winner, mean_probs = pred.index, pred.probs
        nonwaste = self.clf.head is not None and pred.p_nonwaste >= self.clf.nonwaste_threshold
        if nonwaste:
            # Bukan sampah (wajah, tembok, lampu, ...): tidak dikirim ke robot, tetap dicatat untuk review.
            bin_name, bin_conf, bin_probs = IGNORED, pred.p_nonwaste, None
        elif self.decision == "bin_sum":
            bin_name, bin_conf, bin_probs = decide_bin_probs(mean_probs, CLASS_NAMES, self.class_to_bin,
                                                             self.bin_thr)
        else:
            bin_name = decide_bin(pred.label, pred.confidence, self.clf.threshold, self.class_to_bin)
            bin_conf, bin_probs = pred.confidence, None
        best_crop = crops[-1]
        t1 = time.perf_counter()
        cam = None
        if not self.args.no_gradcam:
            heat, _ = gradcam(self.clf.model, self.clf.preprocess_bgr(best_crop), winner)
            cam = overlay(fit(best_crop, 224, 224), heat)
        t_cam = (time.perf_counter() - t1) * 1000
        self.last.update(crop=best_crop, cam=cam, pred=pred, bin=bin_name, gt=gt, bin_probs=bin_probs)
        if not nonwaste:
            self.sim.submit(SortTask(self.sim.camera_to_pick(*pick_norm), bin_name, pred.label, bin_conf,
                                     thumb=fit(best_crop, 48, 48)))
        correct = None if gt is None else int(gt == pred.label)
        if correct is not None:
            self.n_done += 1
            self.n_correct += correct
        top3 = ";".join(f"{n}:{p:.3f}" for n, p in pred.topk(3))
        self.logw.writerow([datetime.now().isoformat(timespec="seconds"), source, pred.label,
                            f"{pred.confidence:.4f}", bin_name, f"{bin_conf:.4f}", top3, f"{t_cls:.1f}", f"{t_cam:.1f}",
                            gt or "", "" if correct is None else correct, f"{agree}/{len(preds)}"])
        self.log_file.flush()
        if self.detlog is not None:
            self.detlog.log(source=source, probs=mean_probs, bin_name=bin_name, bin_conf=bin_conf,
                            bin_probs=bin_probs, agree=agree, vote_crops=crops,
                            raw_crop=self.seg.square_crop(frame, det)[0] if det is not None else None,
                            frame=frame, mask=self.seg.object_mask(frame, det) if det is not None else None,
                            bbox=det.bbox if det is not None else None, latency_ms=t_cls,
                            extra={"p_bukan_sampah": round(pred.p_nonwaste, 5)})
        print(f"[{source}] {pred.label} ({pred.confidence:.2f}) -> {bin_name} ({bin_conf:.2f})"
              + (f" | GT={gt}" if gt else "") + f" | cls {t_cls:.0f} ms, cam {t_cam:.0f} ms")

    # ---- tampilan ---------------------------------------------------------
    def compose(self, cam_view: np.ndarray) -> np.ndarray:
        acc = f"Akurasi sesi: {self.n_correct}/{self.n_done}" if self.n_done else "Akurasi sesi: -"
        stats = f"FPS: {self.fps:.1f}\n{acc}"
        thr = self.bin_thr if self.decision == "bin_sum" else None
        label_line = None
        if self.detlog is not None and self.detlog.last_id is not None:
            lab = self.detlog.last_label
            label_line = f"Label: {lab}" if lab else "Label? 1-9 / y / 0"
            stats += f"\nLog: {self.detlog.count} deteksi"
        strip = info_strip(self.last["crop"], self.last["cam"], self.last["pred"], self.last["bin"],
                           self.last["gt"], stats, self.last["bin_probs"], thr, label_line)
        sim = self.sim.render()
        right = np.full((PANEL_H, OUT_W - CAM_W, 3), BG, np.uint8)  # sim 600 lebar, tengah di kolom 640
        ox = (right.shape[1] - sim.shape[1]) // 2
        right[:, ox:ox + sim.shape[1]] = sim
        frame = np.vstack([np.hstack([fit(cam_view, CAM_W, PANEL_H), right]), strip])
        if self.writer is not None:
            cv2.circle(frame, (20, PANEL_H - 20), 8, (0, 0, 255), -1)
        return frame

    def toggle_record(self, frame_shape: tuple[int, ...]) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            print("Rekaman berhenti")
            return
        path = self.record_path or OUTPUT_DIR / f"demo_{datetime.now():%Y%m%d_%H%M%S}.mp4"
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20,
                                      (frame_shape[1], frame_shape[0]))
        print(f"Merekam ke {path}")

    def show(self, frame: np.ndarray) -> int:
        if self.writer is not None:
            self.writer.write(frame)
        if not self.window_ready:  # jendela skalabel agar komposit tinggi tetap muat di layar
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            sw, sh = screen_size()
            s = min(1.0, 0.9 * sh / frame.shape[0], 0.95 * sw / frame.shape[1])
            cv2.resizeWindow(WIN, int(frame.shape[1] * s), int(frame.shape[0] * s))
            self.window_ready = True
        cv2.imshow(WIN, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("r"):
            self.toggle_record(frame.shape)
        elif key == ord("f"):
            full = cv2.getWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)
        elif key == ord("s"):
            p = OUTPUT_DIR / f"snapshot_{datetime.now():%Y%m%d_%H%M%S}.png"
            cv2.imwrite(str(p), frame)
            print(f"Snapshot: {p}")
        return key

    # ---- mode kamera / video ------------------------------------------------
    def run_stream(self) -> None:
        cam_cfg = self.cfg["camera"]
        src = (Webcam(int(cam_cfg["index"]), int(cam_cfg["width"]), int(cam_cfg["height"]))
               if self.args.source == "webcam" else VideoFile(self.args.path))
        self.seg.start_calibration()
        votes = VoteCollector(self.vote_n, self.vote_sharp_rel)
        locked = False  # setelah satu objek dipilah, tunggu objek diangkat dari area
        absent = 0
        locked_det: Detection | None = None
        unlock_after = int(self.cfg["segmentation"].get("unlock_absent_frames", 5))
        t_prev = time.perf_counter()
        first_record = self.record_path is not None
        try:
            while True:
                frame = src.read()
                if frame is None:
                    break
                view = frame.copy()
                x0, y0, x1, y1 = self.seg.roi_rect(frame.shape)
                cv2.rectangle(view, (x0, y0), (x1, y1), (255, 200, 0), 1)
                det: Detection | None = None
                if self.seg.calibrating:
                    done = self.seg.feed_background(frame)
                    cv2.putText(view, "KALIBRASI LATAR: kosongkan area...", (10, 30), FONT, 0.7, (0, 200, 255), 2)
                    if done:
                        print(f"Model latar siap (segmentasi: {self.seg.method}).")
                        if self.seg_dir is not None:  # satu frame kosong sebagai latar untuk uji offline
                            cv2.imwrite(str(self.seg_dir / "background.png"), frame)
                else:
                    det = self.seg.segment(frame)
                    stable = self.seg.update_stability(det)
                    if det is None:
                        absent += 1
                        votes.clear()
                        if locked and absent >= unlock_after:
                            locked, locked_det = False, None
                            print("Area kosong -> siap untuk objek berikutnya")
                    else:
                        absent = 0
                        # Objek lain diletakkan tanpa area sempat kosong -> lepas kunci.
                        if locked and stable and locked_det is not None \
                                and self.seg.is_new_object(det, locked_det, frame.shape):
                            locked, locked_det = False, None
                            print("Objek baru terdeteksi -> kunci dilepas")
                        if not stable:
                            votes.clear()
                        x, y, w, h = det.bbox
                        col = (0, 255, 0) if stable else (0, 200, 255)
                        if locked:
                            col = (160, 160, 160)
                        cv2.drawContours(view, [c.astype(np.int32) for c in (det.contours or [det.contour])], -1, col, 2)
                        cv2.rectangle(view, (x, y), (x + w, y + h), col, 1)
                        if locked:
                            status = "SUDAH DIPILAH - angkat objek / tekan n"
                        elif self.sim.busy:
                            status = "menunggu robot"
                        else:
                            status = "STABIL" if stable else "menunggu stabil"
                        cv2.putText(view, status, (x, max(15, y - 8)), FONT, 0.55, col, 2)
                        if stable and not locked and not self.sim.busy:
                            if votes.add(self.model_crop(frame, det)):
                                self.dispatch_detection(frame, det, votes.crops)
                                votes.clear()
                                locked, locked_det = True, det
                    if self.seg.lighting_changed:
                        cv2.putText(view, "CAHAYA/KAMERA BERUBAH - kosongkan area, tekan b", (10, 30), FONT, 0.6,
                                    (0, 0, 255), 2)
                    dbg = self.seg.debug_view(view.shape[1], view.shape[0]) if self.debug_view else None
                    if dbg is not None:
                        view = dbg
                    elif self.seg.last_mask is not None:  # miniatur mask biner di sudut
                        mini = cv2.cvtColor(fit(self.seg.last_mask, 160, 120), cv2.COLOR_GRAY2BGR)
                        view[-120:, -160:] = mini
                self.sim.step()
                now = time.perf_counter()
                self.fps = 0.9 * self.fps + 0.1 / max(now - t_prev, 1e-6)
                t_prev = now
                out = self.compose(view)
                if first_record:
                    self.toggle_record(out.shape)
                    first_record = False
                key = self.show(out)
                if key == ord("q"):
                    break
                if key == ord("m"):
                    self.debug_view = not self.debug_view
                self.handle_label_key(key)
                if key == ord("b"):
                    self.seg.start_calibration()
                    votes.clear()
                    locked, locked_det = False, None
                elif key == ord("n"):
                    votes.clear()
                    locked, locked_det = False, None
                    self.seg.reset_tracking()
                    print("Kunci dilepas manual (n)")
                elif key == ord(" ") and not self.sim.busy:
                    if det is not None:
                        self.dispatch_detection(frame, det, [self.model_crop(frame, det)])
                    else:
                        side = min(x1 - x0, y1 - y0)
                        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                        crop = frame[cy - side // 2:cy + side // 2, cx - side // 2:cx + side // 2]
                        self.classify_and_dispatch([crop], (0.5, 0.5), source="manual", frame=frame)
        finally:
            src.release()

    def model_crop(self, frame: np.ndarray, det: Detection) -> np.ndarray:
        """Crop yang masuk model: ber-mask (latar netral) bila diaktifkan, selain itu crop persegi biasa."""
        if self.white_balance > 0:  # gain gray-world dari ROI kerja (lebih stabil daripada crop objek)
            x0, y0, x1, y1 = self.seg.roi_rect(frame.shape)
            frame = gray_world(frame, ref=frame[y0:y1, x0:x1], strength=self.white_balance)
        if self.mask_bg:
            return self.seg.masked_crop(frame, det, self.mask_fill)[0]
        return self.seg.square_crop(frame, det)[0]

    def dispatch_detection(self, frame: np.ndarray, det: Detection, crops: list[np.ndarray]) -> None:
        if self.crop_dir is not None:  # simpan pasangan crop untuk uji A/B offline
            base = self.crop_dir / f"{datetime.now():%H%M%S_%f}"
            cv2.imwrite(f"{base}_raw.png", self.seg.square_crop(frame, det)[0])
            cv2.imwrite(f"{base}_masked.png", self.seg.masked_crop(frame, det, self.mask_fill)[0])
        if self.seg_dir is not None:  # frame + mask objek untuk tuning segmentasi offline (eval/seg_benchmark.py)
            base = self.seg_dir / f"{datetime.now():%H%M%S_%f}"
            cv2.imwrite(f"{base}_frame.png", frame)
            cv2.imwrite(f"{base}_mask.png", self.seg.object_mask(frame, det))
        x0, y0, x1, y1 = self.seg.roi_rect(frame.shape)
        norm = ((det.centroid[0] - x0) / (x1 - x0), (det.centroid[1] - y0) / (y1 - y0))
        self.classify_and_dispatch(crops, norm, source=self.args.source, frame=frame, det=det)

    def handle_label_key(self, key: int) -> None:
        """Label deteksi terakhir: 1-9 kelas, y = prediksi benar, 0 = bukan sampah, u = hapus label."""
        if self.detlog is None or self.detlog.last_id is None or key == 255:
            return
        label = None
        if ord("1") <= key <= ord("9") and key - ord("1") < len(CLASS_NAMES):
            label = CLASS_NAMES[key - ord("1")]
        elif key == ord("0"):
            label = FALSE_DETECTION
        elif key == ord("y") and self.last["pred"] is not None:
            label = self.last["pred"].label
        elif key == ord("u"):
            label = ""
        if label is not None:
            self.detlog.label(label)
            print(f"Label {self.detlog.last_id}: {label or '(dihapus)'}")

    # ---- mode folder gambar (demo dataset / cadangan) -----------------------
    def run_folder(self) -> None:
        rng = random.Random(42)
        files = list_images(self.args.path)
        if self.args.split:
            # Hanya citra pada split tertentu RealWaste (mis. test) agar demo tidak memakai citra latih.
            from src.dataset import load_split_records
            keep = {rel for rel, _ in load_split_records(self.args.split, allow_test=True)}
            files = [p for p in files if f"{p.parent.name}/{p.name}" in keep]
        rng.shuffle(files)
        files = files[: self.args.limit] if self.args.limit else files
        t_prev = time.perf_counter()
        first_record = self.record_path is not None
        for path in files:
            img = load_image(path)
            if img is None:
                continue
            gt = path.parent.name if path.parent.name in CLASS_NAMES else None
            self.classify_and_dispatch([img], (rng.random(), rng.random()), gt=gt, source="folder")
            while self.sim.busy:
                self.sim.step()
                now = time.perf_counter()
                self.fps = 0.9 * self.fps + 0.1 / max(now - t_prev, 1e-6)
                t_prev = now
                view = img.copy()
                cv2.putText(view, path.name, (10, 30), FONT, 0.8, (255, 255, 255), 2)
                out = self.compose(view)
                if first_record:
                    self.toggle_record(out.shape)
                    first_record = False
                if self.show(out) == ord("q"):
                    return
                time.sleep(1 / 60)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
        self.log_file.close()
        if self.detlog is not None:
            self.detlog.close()
            print(f"Deteksi nyata: {self.detlog.count} -> {self.detlog.dir} "
                  f"(review: python -m eval.detection_review {self.detlog.dir})")
        cv2.destroyAllWindows()
        if self.n_done:
            print(f"Akurasi sesi: {self.n_correct}/{self.n_done} = {self.n_correct / self.n_done:.3f}")
        print(f"Log: {self.log_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["webcam", "video", "folder"], default="webcam")
    ap.add_argument("--path", help="file video atau folder gambar")
    ap.add_argument("--limit", type=int, default=0, help="jumlah gambar maksimum (mode folder)")
    ap.add_argument("--split", choices=["train", "validation", "test"],
                    help="mode folder: batasi ke split RealWaste tertentu (disarankan: test)")
    ap.add_argument("--record",help="rekam jendela komposit sejak awal ke file .mp4")
    ap.add_argument("--no-gradcam", action="store_true")
    ap.add_argument("--no-tta", action="store_true", help="matikan test-time augmentation")
    ap.add_argument("--no-mask", action="store_true", help="matikan masking latar crop")
    ap.add_argument("--pad-ratio", type=float, default=None,
                    help="override segmentation.pad_ratio (mis. 0.20 untuk objek bening/terpotong)")
    ap.add_argument("--head-mode", choices=["off", "objectness", "full"],
                    help="override classifier.webcam_head_mode (off = model asli tanpa kepala webcam)")
    ap.add_argument("--save-crops", action="store_true", help="simpan crop mentah & ber-mask ke outputs/crops/")
    ap.add_argument("--save-seg", action="store_true", help="simpan latar, frame & mask ke outputs/seg_debug/")
    ap.add_argument("--no-detlog", action="store_true",
                    help="jangan simpan log deteksi nyata (crop + probabilitas) ke outputs/deteksi_nyata/")
    ap.add_argument("--seg-method", choices=["enhanced", "legacy"], help="override metode segmentasi (A/B)")
    args = ap.parse_args()
    if args.source != "webcam" and not args.path:
        ap.error("--path wajib untuk sumber video/folder")
    app = App(args)
    try:
        app.run_folder() if args.source == "folder" else app.run_stream()
    finally:
        app.close()


if __name__ == "__main__":
    main()
