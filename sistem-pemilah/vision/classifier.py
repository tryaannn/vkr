"""Klasifikasi sampah memakai model terbaik proyek Deep Learning (EXP-10 MobileNetV3-Small 224)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from settings import HERE, attach_dl_repo, load_settings


def cfg_path(p: str | Path) -> Path:
    """Path relatif config -> relatif folder sistem-pemilah."""
    p = Path(p)
    return p if p.is_absolute() else (HERE / p).resolve()

attach_dl_repo()
from src.models import MobileNetV3Small  # noqa: E402  (impor ulang dari repo DL)
from src.models.config import CLASS_NAMES, NUM_CLASSES  # noqa: E402
from src.transforms import get_transforms  # noqa: E402

MODEL_NAME = "mobilenet_v3_small"


@dataclass
class Prediction:
    label: str
    index: int
    confidence: float
    probs: np.ndarray  # [9]
    p_nonwaste: float = 0.0  # P(BUKAN_SAMPAH) dari kepala webcam (0 bila kepala tidak dipakai)

    def topk(self, k: int = 3) -> list[tuple[str, float]]:
        order = np.argsort(self.probs)[::-1][:k]
        return [(CLASS_NAMES[i], float(self.probs[i])) for i in order]


def aggregate_votes(preds: list[Prediction]) -> tuple[Prediction, int]:
    """Gabungkan prediksi N frame: rata-rata softmax, pemenang = argmax rata-rata.

    Pemenang memakai distribusi yang sama dengan keputusan bin (bin_sum), sehingga label,
    confidence, dan bin selalu konsisten. Dikembalikan juga jumlah frame yang setuju (info log).
    """
    mean_probs = np.mean([p.probs for p in preds], axis=0)
    idx = int(mean_probs.argmax())
    agree = sum(int(p.index == idx) for p in preds)
    p_non = float(np.mean([p.p_nonwaste for p in preds]))
    return Prediction(CLASS_NAMES[idx], idx, float(mean_probs[idx]), mean_probs, p_non), agree


def sharpness(img_bgr: np.ndarray) -> float:
    """Variansi Laplacian citra keabuan (dinormalisasi ke sisi 224 px): kecil = buram/gerak."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    g = cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def gray_world(img_bgr: np.ndarray, ref: np.ndarray | None = None, strength: float = 1.0) -> np.ndarray:
    """Koreksi white balance gray-world: kanal diskalakan agar rerata B=G=R.

    Gain dihitung dari `ref` (mis. seluruh frame/ROI kamera, lebih stabil daripada crop objek) atau dari
    citra itu sendiri. strength 0..1 menginterpolasi gain menuju 1 (koreksi parsial).
    """
    src = (img_bgr if ref is None else ref).reshape(-1, 3).astype(np.float32)
    mean = src.mean(0) + 1e-6
    gains = (mean.mean() / mean) ** float(strength)
    return np.clip(img_bgr.astype(np.float32) * gains, 0, 255).astype(np.uint8)


class VoteCollector:
    """Kumpulkan crop untuk voting, lewati frame buram relatif terhadap frame tertajam objek ini.

    Ambang relatif (bukan absolut) agar objek polos bertekstur rendah tetap bisa diklasifikasi:
    frame ditolak bila ketajamannya < rel * ketajaman maksimum yang pernah terlihat. Setelah
    `max_skips` penolakan berturut-turut frame tetap diterima (cegah macet).
    """

    def __init__(self, n: int, rel: float = 0.0, max_skips: int = 3) -> None:
        self.n, self.rel, self.max_skips = n, rel, max_skips
        self.clear()

    def clear(self) -> None:
        self.crops: list[np.ndarray] = []
        self.best = 0.0
        self.skips = 0
        self.skipped_total = 0

    def add(self, crop: np.ndarray) -> bool:
        """Tambah crop; True bila sudah terkumpul N crop."""
        if self.rel > 0:
            s = sharpness(crop)
            self.best = max(self.best, s)
            if s < self.rel * self.best and self.skips < self.max_skips:
                self.skips += 1
                self.skipped_total += 1
                return False
        self.skips = 0
        self.crops.append(crop)
        return len(self.crops) >= self.n

    def __len__(self) -> int:
        return len(self.crops)


def load_checkpoint_model(ckpt_path: str | Path, device: torch.device) -> tuple[MobileNetV3Small, dict[str, Any]]:
    """Pola sama dengan `src/evaluate_val.py::_load_model_from_checkpoint` (tanpa unduh bobot)."""
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=True)
    if ckpt["model_name"] != MODEL_NAME:
        raise ValueError(f"Checkpoint bukan MobileNetV3-Small: {ckpt['model_name']}")
    model = MobileNetV3Small(num_classes=NUM_CLASSES, pretrained=False, freeze_backbone=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


class WasteClassifier:
    def __init__(self, cfg: dict[str, Any] | None = None, device: str = "cpu") -> None:
        cfg = cfg or load_settings()
        self.device = torch.device(device)
        self.model, self.ckpt = load_checkpoint_model(cfg["checkpoint"], self.device)
        size = int(cfg.get("image_size", self.ckpt.get("image_size", 224)))
        if "image_size" in self.ckpt and int(self.ckpt["image_size"]) != size:
            raise ValueError(f"image_size config ({size}) != checkpoint ({self.ckpt['image_size']}): "
                             "preprocessing harus identik dengan pelatihan proyek DL")
        self.image_size = (size, size)
        # Preprocessing identik dengan validasi/pengujian pada proyek DL.
        self.transform = get_transforms(MODEL_NAME, split="val", augment=False, image_size=self.image_size)
        self.threshold = float(cfg["classifier"]["confidence_threshold"])
        self.tta = bool(cfg["classifier"].get("tta", False))
        self.tta_views = int(cfg["classifier"].get("tta_views", 3))
        # Kepala webcam opsional (eval/finetune_webcam.py): Linear(1024 -> 9 kelas + BUKAN_SAMPAH) di atas
        # fitur backbone EXP-10 yang beku. Checkpoint DL tetap tidak diubah.
        self.head: torch.nn.Linear | None = None
        self.head_mode = "off"
        self.nonwaste_threshold = float(cfg["classifier"].get("nonwaste_threshold", 0.5))
        head_path = cfg["classifier"].get("webcam_head")
        if head_path:
            self.load_head(cfg_path(head_path), str(cfg["classifier"].get("webcam_head_mode", "objectness")))

    def load_head(self, path: str | Path, mode: str = "objectness") -> None:
        """mode objectness: 9 kelas tetap dari kepala asli, kepala baru hanya memberi P(BUKAN_SAMPAH).
        mode full: 9 kelas juga dari kepala baru (renormalisasi tanpa BUKAN_SAMPAH)."""
        if mode not in ("objectness", "full"):
            raise ValueError(f"webcam_head_mode tidak dikenal: {mode}")
        ck = torch.load(Path(path), map_location=self.device, weights_only=True)
        if list(ck["classes"][:NUM_CLASSES]) != list(CLASS_NAMES):
            raise ValueError("Urutan kelas kepala webcam != CLASS_NAMES")
        w = ck["weight"]
        self.head = torch.nn.Linear(w.shape[1], w.shape[0]).to(self.device).eval()
        self.head.load_state_dict({"weight": w, "bias": ck["bias"]})
        self.head_mode = mode

    @torch.inference_mode()
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Fitur 1024-d sebelum lapisan linear terakhir (identik dengan jalur forward torchvision)."""
        net = self.model.network
        f = torch.flatten(net.avgpool(net.features(x)), 1)
        return net.classifier[:-1](f)

    def preprocess_bgr(self, crop_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        return self.preprocess_pil(Image.fromarray(rgb))

    def preprocess_pil(self, img: Image.Image) -> torch.Tensor:
        return self.transform(img.convert("RGB")).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def predict_tensor(self, x: torch.Tensor) -> np.ndarray:
        return self.predict_tensor_ext(x)[0]

    @torch.inference_mode()
    def predict_tensor_ext(self, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """(probs 9 kelas [B,9], P(BUKAN_SAMPAH) [B]); tanpa kepala webcam P = 0."""
        if self.head is None:
            p = torch.softmax(self.model(x), dim=1).cpu().numpy()
            return p, np.zeros(len(p), np.float32)
        f = self.features(x)
        p10 = torch.softmax(self.head(f), dim=1)
        p_non = p10[:, NUM_CLASSES].cpu().numpy()
        if self.head_mode == "full":
            p9 = p10[:, :NUM_CLASSES]
            p9 = (p9 / p9.sum(1, keepdim=True).clamp_min(1e-8)).cpu().numpy()
        else:
            p9 = torch.softmax(self.model.network.classifier[-1](f), dim=1).cpu().numpy()
        return p9, p_non

    def tta_batch(self, img: Image.Image, crop_frac: float = 0.85, views: int | None = None) -> torch.Tensor:
        """Test-time augmentation dalam satu batch.

        3 view: [asli, flip horizontal, center-crop 85%].
        4 view: + flip horizontal center-crop = TTA 4-view simetris proyek DL (src/evaluate_val.py).
        """
        views = self.tta_views if views is None else int(views)
        if views not in (3, 4):
            raise ValueError(f"tta_views harus 3 atau 4, bukan {views}")
        img = img.convert("RGB")
        w, h = img.size
        cw, ch = int(w * crop_frac), int(h * crop_frac)
        left, top = (w - cw) // 2, (h - ch) // 2
        center = img.crop((left, top, left + cw, top + ch))
        imgs = [img, img.transpose(Image.FLIP_LEFT_RIGHT), center]
        if views == 4:
            imgs.append(center.transpose(Image.FLIP_LEFT_RIGHT))
        return torch.cat([self.preprocess_pil(v) for v in imgs], 0)

    def predict_probs_pil(self, img: Image.Image, tta: bool | None = None, views: int | None = None) -> np.ndarray:
        tta = self.tta if tta is None else tta
        if tta:
            return self.predict_tensor(self.tta_batch(img, views=views)).mean(0)
        return self.predict_tensor(self.preprocess_pil(img))[0]

    def predict_bgr(self, crop_bgr: np.ndarray, tta: bool | None = None) -> Prediction:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        tta = self.tta if tta is None else tta
        x = self.tta_batch(img) if tta else self.preprocess_pil(img)
        p9, p_non = self.predict_tensor_ext(x)
        probs, p_non = p9.mean(0), float(p_non.mean())
        idx = int(probs.argmax())
        return Prediction(CLASS_NAMES[idx], idx, float(probs[idx]), probs, p_non)

    def is_confident(self, pred: Prediction) -> bool:
        return pred.confidence >= self.threshold
