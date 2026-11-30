"""Sumber citra: webcam (DirectShow di Windows), file video, atau folder gambar."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


class Webcam:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480) -> None:
        api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, api)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Webcam index {index} tidak dapat dibuka")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self) -> np.ndarray | None:
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        self.cap.release()


class VideoFile(Webcam):
    def __init__(self, path: str | Path) -> None:  # noqa: D401
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Video tidak dapat dibuka: {path}")


def list_images(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT)


def load_image(path: str | Path) -> np.ndarray | None:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)  # aman untuk path Unicode/spasi


def iter_image_folder(folder: str | Path, limit: int | None = None) -> Iterator[tuple[Path, np.ndarray]]:
    for p in list_images(folder)[:limit]:
        img = load_image(p)
        if img is not None:
            yield p, img
