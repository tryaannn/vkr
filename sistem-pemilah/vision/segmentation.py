"""Lokalisasi objek sampah dengan pengolahan citra klasik.

Metode "enhanced" (default):
  ROI -> Gaussian blur -> CIE Lab -> peta selisih berwarna
  D = max(wL*|dL|, wC*sqrt(da^2 + db^2)) terhadap latar B (median N frame kosong)
  -> ambang histeresis (T_hi = Otsu, T_lo = r*T_hi; piksel lemah hanya diterima bila terhubung ke inti kuat)
  -> morfologi -> gabung komponen yang berdekatan (objek terpecah) -> isi lubang
  -> filter temporal (voting mask k frame terakhir) -> kontur/bbox.
  Latar hanya diperbarui saat area kosong, sehingga objek yang diam lama tidak terserap ke latar (tanpa ghost).
Metode "legacy": versi awal (keabuan, Otsu satu ambang, kontur terbesar) untuk perbandingan A/B.
Pemicu stabil: objek terdeteksi dan pergeseran centroid < delta selama k frame berturut-turut.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]  # x, y, w, h (koordinat frame penuh)
    centroid: tuple[float, float]
    area: float
    contour: np.ndarray               # kontur luar (frame penuh); objek gabungan -> convex hull
    mask: np.ndarray | None = None    # mask objek ukuran ROI (uint8 0/255)
    roi_origin: tuple[int, int] = (0, 0)
    contours: list[np.ndarray] = field(default_factory=list)  # semua kontur bagian objek (frame penuh)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Isi lubang di dalam mask (flood fill latar dari tepi pada mask yang diberi bingkai 1 px)."""
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    ff = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, ff, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


_BACKDROP_CACHE: dict[tuple, np.ndarray] = {}


def realwaste_backdrop(side: int, bgr: tuple[float, float, float], std: float = 6.0) -> np.ndarray:
    """Latar sintetis mirip lantai beton RealWaste: warna dasar + tekstur frekuensi rendah (deterministik)."""
    key = (side, bgr, std)
    if key not in _BACKDROP_CACHE:
        rng = np.random.default_rng(0)
        n = cv2.GaussianBlur(rng.normal(0, 1, (side, side)).astype(np.float32), (0, 0), max(1.0, side / 60))
        n = n / (n.std() + 1e-6) * std
        _BACKDROP_CACHE[key] = np.clip(np.asarray(bgr, np.float32)[None, None, :] + n[..., None], 0, 255)
        if len(_BACKDROP_CACHE) > 64:
            _BACKDROP_CACHE.pop(next(iter(_BACKDROP_CACHE)))
    return _BACKDROP_CACHE[key]


class BackgroundSegmenter:
    def __init__(self, cfg: dict[str, Any]) -> None:
        s = cfg["segmentation"]
        self.method = str(s.get("method", "enhanced")).lower()
        self.n_bg = int(s["background_frames"])
        self.blur = int(s["blur_kernel"]) | 1
        self.fixed_thr = int(s["diff_threshold"])
        self.min_diff = int(s["min_diff"])
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(s["morph_kernel"]),) * 2)
        self.min_area_ratio = float(s["min_area_ratio"])
        self.pad = float(s["pad_ratio"])
        self.fill_bgr = tuple(float(v) for v in s.get("fill_bgr", (181, 175, 170)))
        self.stable_needed = int(s["stable_frames"])
        self.stable_shift = float(s["stable_shift_px"])
        self.roi_frac = tuple(cfg["camera"]["work_roi"])
        self.adapt_rate = float(s.get("adapt_rate", 0.02))
        self.exposure_comp = bool(s.get("exposure_compensation", True))
        self.new_object_shift = float(s.get("new_object_shift", 0.15))
        self.new_object_area = float(s.get("new_object_area_ratio", 0.4))
        # --- parameter metode enhanced ---
        self.w_l = float(s.get("weight_l", 0.8))
        self.w_c = float(s.get("weight_chroma", 1.6))
        self.hyst_ratio = float(s.get("hysteresis_ratio", 0.5))
        self.min_diff_low = int(s.get("min_diff_low", 10))
        self.merge_gap = int(s.get("merge_gap_px", 18))
        self.min_blob_ratio = float(s.get("min_blob_ratio", 0.002))
        self.temporal_votes = max(1, int(s.get("temporal_votes", 3)))
        self.relight_ratio = float(s.get("relight_ratio", 0.5))
        self.relight_frames = int(s.get("relight_frames", 15))
        self.refine = str(s.get("refine", "none")).lower()
        # Metode enhanced diproses pada resolusi diperkecil (cepat); kernel diskalakan, mask hasil di-upscale.
        self.scale = 1.0 if self.method == "legacy" else float(s.get("proc_scale", 0.5))
        ks = max(3, int(round(int(s["morph_kernel"]) * self.scale)) | 1)
        self.k_proc = self.kernel if self.method == "legacy" else cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
        self.k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        g = max(1, int(round(self.merge_gap * self.scale)))
        self.k_reach = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1))
        self.k_bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g | 1, g | 1))
        self._bg_float: np.ndarray | None = None
        self._bg_buffer: list[np.ndarray] = []
        self.background: np.ndarray | None = None
        self._mask_hist: deque[np.ndarray] = deque(maxlen=self.temporal_votes)
        self._relight_count = 0
        self.lighting_changed = False
        self._last_centroid: tuple[float, float] | None = None
        self.stable_count = 0
        self.last_mask: np.ndarray | None = None
        self.last_debug: dict[str, np.ndarray] = {}

    # ---- ROI kerja -------------------------------------------------------
    def roi_rect(self, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
        h, w = shape[:2]
        x0, y0, x1, y1 = self.roi_frac
        return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)

    def _prep(self, frame: np.ndarray) -> np.ndarray:
        """ROI ter-blur: keabuan uint8 (legacy) atau Lab float32 (enhanced)."""
        x0, y0, x1, y1 = self.roi_rect(frame.shape)
        roi = cv2.GaussianBlur(frame[y0:y1, x0:x1], (self.blur, self.blur), 0)
        if self.method == "legacy":
            return cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if self.scale < 1.0:
            roi = cv2.resize(roi, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)

    # ---- Model latar -----------------------------------------------------
    def start_calibration(self) -> None:
        self._bg_buffer.clear()
        self.background = None
        self._mask_hist.clear()
        self._relight_count = 0
        self.lighting_changed = False
        self.reset_tracking()

    def feed_background(self, frame: np.ndarray) -> bool:
        """Kumpulkan frame latar; True bila model latar sudah terbentuk."""
        self._bg_buffer.append(self._prep(frame))
        if len(self._bg_buffer) >= self.n_bg:
            med = np.median(np.stack(self._bg_buffer), axis=0)
            self._bg_float = med.astype(np.float32)
            self.background = med.astype(np.uint8) if self.method == "legacy" else self._bg_float.copy()
            self._bg_buffer.clear()
            return True
        return False

    @property
    def calibrating(self) -> bool:
        return self.background is None

    def _update_bg(self, cur: np.ndarray, protect: np.ndarray | None, rate: float) -> None:
        if rate <= 0:
            return
        src = cur.astype(np.float32)
        if protect is None or not protect.any():
            cv2.accumulateWeighted(src, self._bg_float, rate)
        else:
            keep = cv2.dilate(protect, self.k_proc, iterations=2)  # lindungi tepi objek/noise
            cv2.accumulateWeighted(src, self._bg_float, rate, mask=cv2.bitwise_not(keep))
        self.background = self._bg_float.astype(np.uint8) if self.method == "legacy" else self._bg_float

    # ---- Peta selisih ----------------------------------------------------
    def _diff_map(self, cur: np.ndarray) -> np.ndarray:
        """Peta selisih uint8 antara ROI sekarang dan latar (setelah kompensasi eksposur)."""
        if self.method == "legacy":
            gray = cur
            if self.exposure_comp:
                offset = float(np.median(gray)) - float(np.median(self.background))
                gray = cv2.subtract(gray, offset) if offset > 0 else cv2.add(gray, -offset)
            return cv2.absdiff(gray, self.background)
        lab = cur.copy()
        if self.exposure_comp:
            # Auto-exposure menggeser kecerahan (kanal L) global; median didominasi latar.
            lab[..., 0] -= float(np.median(lab[::2, ::2, 0])) - float(np.median(self.background[::2, ::2, 0]))
        d = lab - self.background
        dl = np.abs(d[..., 0]) * self.w_l
        dc = cv2.magnitude(np.ascontiguousarray(d[..., 1]), np.ascontiguousarray(d[..., 2])) * self.w_c
        return np.clip(np.maximum(dl, dc), 0, 255).astype(np.uint8)

    def _threshold(self, diff: np.ndarray) -> float:
        if self.fixed_thr > 0:
            return float(self.fixed_thr)
        thr, _ = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return float(max(thr, self.min_diff))

    # ---- Deteksi ---------------------------------------------------------
    def segment(self, frame: np.ndarray) -> Detection | None:
        if self.background is None:
            return None
        cur = self._prep(frame)
        if self.method == "legacy":
            return self._segment_legacy(frame, cur)
        return self._segment_enhanced(frame, cur)

    def _segment_legacy(self, frame: np.ndarray, gray: np.ndarray) -> Detection | None:
        if self.exposure_comp:
            offset = float(np.median(gray)) - float(np.median(self.background))
            gray = cv2.subtract(gray, offset) if offset > 0 else cv2.add(gray, -offset)
        diff = cv2.absdiff(gray, self.background)
        thr = self._threshold(diff)
        _, mask = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        self.last_mask = mask
        self.last_debug = {"diff": diff, "strong": mask, "weak": mask, "final": mask}
        # Pembaruan latar lama: selektif di luar mask; cepat bila >50% ROI berubah.
        if self.adapt_rate > 0:
            fg_ratio = float(np.count_nonzero(mask)) / mask.size
            if fg_ratio > 0.5:
                self._update_bg(gray, None, min(1.0, self.adapt_rate * 5))
            else:
                self._update_bg(gray, mask, self.adapt_rate)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < self.min_area_ratio * mask.size:
            return None
        obj = np.zeros_like(mask)
        cv2.drawContours(obj, [c], -1, 255, cv2.FILLED)
        return self._make_detection(frame, obj, [c], float(cv2.contourArea(c)))

    def _segment_enhanced(self, frame: np.ndarray, cur: np.ndarray) -> Detection | None:
        diff = self._diff_map(cur)
        t_hi = self._threshold(diff)
        t_lo = max(float(self.min_diff_low), self.hyst_ratio * t_hi)
        strong = cv2.morphologyEx((diff >= t_hi).astype(np.uint8) * 255, cv2.MORPH_OPEN, self.k_proc)
        weak = (diff >= t_lo).astype(np.uint8) * 255
        weak = cv2.morphologyEx(weak, cv2.MORPH_OPEN, self.k3)
        weak = cv2.morphologyEx(weak, cv2.MORPH_CLOSE, self.k_proc, iterations=2)
        weak = cv2.bitwise_or(weak, strong)

        # Histeresis: komponen lemah diterima hanya bila memuat inti kuat.
        n, labels, stats, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
        min_blob = self.min_blob_ratio * weak.size
        seeded = np.zeros(n, bool)
        if n > 1:
            seeded[np.unique(labels[strong > 0])] = True
            seeded[0] = False
            seeded &= stats[:, cv2.CC_STAT_AREA] >= min_blob
        raw = np.where(seeded[labels], 255, 0).astype(np.uint8)

        # Perubahan cahaya global / kamera bergeser: jangan dianggap objek.
        fg_ratio = float(np.count_nonzero(weak)) / weak.size
        if fg_ratio > self.relight_ratio:
            self._relight_count += 1
            self.lighting_changed = self._relight_count >= self.relight_frames
            self._mask_hist.clear()
            self.last_mask = raw
            self.last_debug = {"diff": diff, "strong": strong, "weak": weak, "final": np.zeros_like(raw)}
            return None
        self._relight_count = 0
        self.lighting_changed = False

        # Filter temporal: piksel harus muncul pada mayoritas k frame terakhir.
        self._mask_hist.append(raw)
        if len(self._mask_hist) > 1:
            votes = np.sum(np.stack(self._mask_hist) > 0, axis=0)
            need = len(self._mask_hist) // 2 + 1
            # Tepi objek boleh ikut frame terbaru selama inti-nya konsisten.
            core = (votes >= need).astype(np.uint8) * 255
            temporal = cv2.bitwise_and(raw, cv2.dilate(core, self.k_proc, iterations=2))
        else:
            temporal = raw
        obj, parts, area = self._select_object(temporal)
        self.last_mask = temporal
        self.last_debug = {"diff": diff, "strong": strong, "weak": weak,
                           "final": obj if obj is not None else np.zeros_like(raw)}
        # Latar diperbarui hanya di luar objek & sekitarnya (dilasi lebar): bagian objek yang lolos mask
        # tidak ikut terserap ke latar, sehingga mask tidak menyusut dan tidak meninggalkan ghost.
        if obj is None:
            self._update_bg(cur, weak, self.adapt_rate)
            return None
        self._update_bg(cur, cv2.bitwise_or(weak, cv2.dilate(obj, self.k_reach)), self.adapt_rate)
        if self.scale < 1.0:  # kembalikan mask ke resolusi ROI
            x0, y0, x1, y1 = self.roi_rect(frame.shape)
            obj = (cv2.resize(obj, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8) * 255
            parts = list(cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
            area = float(np.count_nonzero(obj))
        return self._make_detection(frame, obj, parts, area)

    def _select_object(self, mask: np.ndarray) -> tuple[np.ndarray | None, list[np.ndarray], float]:
        """Komponen terbesar + komponen lain dalam jarak merge_gap (objek terpecah), lalu isi lubang."""
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            return None, [], 0.0
        areas = stats[1:, cv2.CC_STAT_AREA]
        main = int(np.argmax(areas)) + 1
        chosen = labels == main
        if self.merge_gap > 0 and n > 2:
            for _ in range(3):  # gabung bertahap (rantai pecahan)
                reach = cv2.dilate(chosen.astype(np.uint8), self.k_reach) > 0
                touched = np.unique(labels[reach & (labels > 0)])
                new = np.isin(labels, touched)
                if new.sum() == chosen.sum():
                    break
                chosen = new
        obj = chosen.astype(np.uint8) * 255
        # Jembatani celah antar pecahan agar menjadi satu region, lalu isi lubang.
        if self.merge_gap > 0:
            obj = cv2.morphologyEx(obj, cv2.MORPH_CLOSE, self.k_bridge)
        obj = _fill_holes(obj)
        area = float(np.count_nonzero(obj))
        if area < self.min_area_ratio * mask.size:
            return None, [], 0.0
        parts, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return obj, list(parts), area

    def _make_detection(self, frame: np.ndarray, obj: np.ndarray, parts: list[np.ndarray],
                        area: float) -> Detection:
        rx0, ry0, _, _ = self.roi_rect(frame.shape)
        off = np.array([rx0, ry0])
        pts = np.vstack(parts)
        x, y, w, h = cv2.boundingRect(pts)
        m = cv2.moments(obj, binaryImage=True)
        cx = m["m10"] / m["m00"] + rx0 if m["m00"] else x + w / 2 + rx0
        cy = m["m01"] / m["m00"] + ry0 if m["m00"] else y + h / 2 + ry0
        contour = parts[0] if len(parts) == 1 else cv2.convexHull(pts)
        return Detection((x + rx0, y + ry0, w, h), (cx, cy), area, contour + off, obj, (rx0, ry0),
                         [p + off for p in parts])

    # ---- Crop untuk klasifikasi ------------------------------------------
    def square_crop(self, frame: np.ndarray, det: Detection) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """Crop persegi berpusat pada bbox + padding (model dilatih pada citra persegi 524x524)."""
        H, W = frame.shape[:2]
        x, y, w, h = det.bbox
        side = int(max(w, h) * (1 + 2 * self.pad))
        side = min(side, H, W)
        cx, cy = x + w / 2, y + h / 2
        x0 = int(np.clip(cx - side / 2, 0, W - side))
        y0 = int(np.clip(cy - side / 2, 0, H - side))
        return frame[y0:y0 + side, x0:x0 + side].copy(), (x0, y0, side, side)

    def object_mask(self, frame: np.ndarray, det: Detection) -> np.ndarray:
        """Mask objek ukuran frame penuh (dari mask deteksi; cadangan: kontur terisi)."""
        full = np.zeros(frame.shape[:2], np.uint8)
        if det.mask is not None:
            rx0, ry0 = det.roi_origin
            h, w = det.mask.shape
            full[ry0:ry0 + h, rx0:rx0 + w] = det.mask
        else:
            cv2.drawContours(full, [det.contour.astype(np.int32)], -1, 255, cv2.FILLED)
        if self.refine == "grabcut":
            full = self.refine_grabcut(frame, full)
        return full

    def refine_grabcut(self, frame: np.ndarray, mask: np.ndarray, iters: int = 2) -> np.ndarray:
        """Perhalus tepi mask dengan GrabCut pada bbox + margin (dipakai hanya saat crop klasifikasi)."""
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return mask
        H, W = mask.shape
        mg = self.merge_gap * 2 + 10
        x0, x1 = max(0, xs.min() - mg), min(W, xs.max() + mg + 1)
        y0, y1 = max(0, ys.min() - mg), min(H, ys.max() + mg + 1)
        sub = mask[y0:y1, x0:x1]
        gc = np.full(sub.shape, cv2.GC_BGD, np.uint8)
        k = self.kernel
        gc[cv2.dilate(sub, k, iterations=3) > 0] = cv2.GC_PR_BGD
        gc[sub > 0] = cv2.GC_PR_FGD
        gc[cv2.erode(sub, k, iterations=2) > 0] = cv2.GC_FGD
        if not (gc == cv2.GC_FGD).any():
            return mask
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(np.ascontiguousarray(frame[y0:y1, x0:x1]), gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return mask
        ref = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        ref = _fill_holes(cv2.morphologyEx(ref, cv2.MORPH_OPEN, k))
        out = mask.copy()
        out[y0:y1, x0:x1] = ref
        return out

    def masked_crop(self, frame: np.ndarray, det: Detection, fill: str = "gray"
                    ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """Crop persegi dengan latar di luar mask objek diganti nilai netral.

        Tujuan: mengurangi pengaruh tekstur meja/latar (domain shift) pada klasifikasi.
        Mask = mask objek -> dilasi kecil (jaga tepi objek) -> feather Gaussian agar transisi halus.
        fill="gray": abu-abu netral (rerata ImageNet); fill="blur": versi crop yang di-blur kuat;
        fill="realwaste": beton abu-abu terang bertekstur halus seperti latar citra latih RealWaste
        (warna = median tepi 600 citra split TRAIN, BGR 181,175,170) -> crop mirip distribusi pelatihan.
        """
        mask = cv2.dilate(self.object_mask(frame, det), self.kernel, iterations=2)
        crop, rect = self.square_crop(frame, det)
        x0, y0, side, _ = rect
        alpha = mask[y0:y0 + side, x0:x0 + side].astype(np.float32)
        k = max(3, (side // 25) | 1)
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)[..., None] / 255.0
        if fill == "blur":
            kb = max(3, (side // 6) | 1)
            bg = cv2.GaussianBlur(crop, (kb, kb), 0).astype(np.float32)
        elif fill == "realwaste":
            bg = realwaste_backdrop(side, self.fill_bgr)
        else:
            bg = np.empty_like(crop, dtype=np.float32)
            bg[:] = (104, 116, 124)  # BGR dari rerata ImageNet (124,116,104 RGB)
        out = alpha * crop.astype(np.float32) + (1 - alpha) * bg
        return np.clip(out, 0, 255).astype(np.uint8), rect

    # ---- Tampilan debug --------------------------------------------------
    def debug_view(self, w: int = 640, h: int = 480) -> np.ndarray | None:
        """Panel 2x2: peta selisih (heatmap), inti kuat, piksel lemah, mask final."""
        d = self.last_debug
        if not d:
            return None
        hw, hh = w // 2, h // 2
        tiles = [cv2.applyColorMap(d["diff"], cv2.COLORMAP_JET)]
        for key, col in (("strong", (0, 0, 255)), ("weak", (0, 200, 255)), ("final", (0, 255, 0))):
            t = np.zeros((*d[key].shape, 3), np.uint8)
            t[d[key] > 0] = col
            tiles.append(t)
        names = ["D = selisih latar", "inti kuat (>= T_hi)", "lemah (>= T_lo)", "mask objek final"]
        out = []
        for t, name in zip(tiles, names):
            t = cv2.resize(t, (hw, hh), interpolation=cv2.INTER_NEAREST)
            cv2.putText(t, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            out.append(t)
        return np.vstack([np.hstack(out[:2]), np.hstack(out[2:])])

    def is_new_object(self, det: Detection, ref: Detection, frame_shape: tuple[int, ...]) -> bool:
        """Objek dianggap baru bila centroid berpindah jauh atau luasnya berubah signifikan."""
        x0, y0, x1, y1 = self.roi_rect(frame_shape)
        diag = float(np.hypot(x1 - x0, y1 - y0))
        moved = np.hypot(det.centroid[0] - ref.centroid[0], det.centroid[1] - ref.centroid[1]) > self.new_object_shift * diag
        ratio = det.area / max(ref.area, 1.0)
        resized = abs(ratio - 1.0) > self.new_object_area
        return bool(moved or resized)

    # ---- Pemicu stabil ---------------------------------------------------
    def reset_tracking(self) -> None:
        self._last_centroid = None
        self.stable_count = 0

    def update_stability(self, det: Detection | None) -> bool:
        if det is None:
            self.reset_tracking()
            return False
        if self._last_centroid is not None:
            dx = det.centroid[0] - self._last_centroid[0]
            dy = det.centroid[1] - self._last_centroid[1]
            self.stable_count = self.stable_count + 1 if np.hypot(dx, dy) < self.stable_shift else 0
        self._last_centroid = det.centroid
        return self.stable_count >= self.stable_needed
