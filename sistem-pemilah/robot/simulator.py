"""Simulasi sel pemilah: konveyor, lengan 2-DOF, gripper 2-jari, dan bin; dikendalikan state machine.

State: IDLE -> TO_PICK -> GRIP -> TO_PLACE -> RELEASE -> TO_HOME -> IDLE
Setiap state gerak menjalankan trajektori ruang sendi hasil IK (lihat arm2dof.py).
GRIP/RELEASE menganimasikan jari gripper menutup/membuka selama `hold` frame.
Kanvas memakai koordinat citra (y ke bawah); konversi ke koordinat lengan (y ke atas)
dilakukan oleh `_to_arm` / `_to_canvas`. Tampilan = pandangan atas (top view).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .arm2dof import Arm2DOF, joint_trajectory
from .mapping import REJECT

W, H = 600, 480
CONVEYOR = (150, 70, 450, 180)  # x0, y0, x1, y1 area ambil (seluruhnya dalam jangkauan L1+L2)
BIN_Y = 440
BIN_COLORS = {
    "ORGANIK": (60, 160, 60), "KERTAS": (200, 140, 60), "PLASTIK": (40, 190, 230),
    "LOGAM_KACA": (170, 170, 170), "RESIDU": (90, 90, 160), REJECT: (40, 40, 220),
}
STATE_COLORS = {"IDLE": (120, 120, 120), "TO_PICK": (200, 130, 0), "GRIP": (0, 150, 220),
                "TO_PLACE": (0, 160, 0), "RELEASE": (0, 150, 220), "TO_HOME": (160, 90, 160)}
GRIP_FRAMES = 8
DROP_FRAMES = 10
AA = cv2.LINE_AA


@dataclass
class SortTask:
    pick_xy: tuple[float, float]  # koordinat kanvas
    bin_name: str
    label: str
    confidence: float
    thumb: np.ndarray | None = None  # thumbnail BGR objek (opsional)


def _shade(col: tuple[int, int, int], f: float) -> tuple[int, int, int]:
    return tuple(int(np.clip(c * f, 0, 255)) for c in col)


def _dashed_circle(img, center, r, col, dash_deg=1.5, gap_deg=2.5) -> None:
    for a in np.arange(0, 360, dash_deg + gap_deg):
        cv2.ellipse(img, center, (int(r), int(r)), 0, float(a), float(a + dash_deg), col, 1, AA)


def _round_thumb(thumb: np.ndarray | None, d: int, col: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Kembalikan (citra dxd, alpha dxd) objek berbentuk lingkaran."""
    if thumb is None:
        img = np.zeros((d, d, 3), np.uint8)
        img[:] = col
        cv2.circle(img, (d // 3, d // 3), max(1, d // 6), _shade(col, 1.35), -1, AA)
    else:
        img = cv2.resize(thumb, (d, d), interpolation=cv2.INTER_AREA)
    alpha = np.zeros((d, d), np.float32)
    cv2.circle(alpha, (d // 2, d // 2), d // 2 - 1, 1.0, -1, AA)
    return img, alpha


def _paste(dst: np.ndarray, src: np.ndarray, alpha: np.ndarray, cx: float, cy: float) -> None:
    d = src.shape[0]
    x0, y0 = int(round(cx - d / 2)), int(round(cy - d / 2))
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(dst.shape[1], x0 + d), min(dst.shape[0], y0 + d)
    if xa >= xb or ya >= yb:
        return
    s = src[ya - y0:yb - y0, xa - x0:xb - x0].astype(np.float32)
    a = alpha[ya - y0:yb - y0, xa - x0:xb - x0, None]
    roi = dst[ya:yb, xa:xb].astype(np.float32)
    dst[ya:yb, xa:xb] = (a * s + (1 - a) * roi).astype(np.uint8)


@dataclass
class SorterSim:
    cfg: dict[str, Any]
    bins: list[str]
    state: str = "IDLE"
    counts: dict[str, int] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        r = self.cfg["robot"]
        self.arm = Arm2DOF(float(r["link1"]), float(r["link2"]))
        self.base = tuple(float(v) for v in r["base"])
        self.steps = int(r["move_frames"])
        self.home_q = self.arm.ik(*self._to_arm(tuple(r["home"])))
        self.q = self.home_q
        n = len(self.bins)
        xs = np.linspace(55, W - 55, n)
        self.bin_xy = {b: (float(x), float(BIN_Y)) for b, x in zip(self.bins, xs)}
        self.counts = {b: 0 for b in self.bins}
        self.queue: deque[SortTask] = deque()
        self.task: SortTask | None = None
        self.path: list[tuple[float, float]] = []
        self.hold = 0
        self.carrying = False
        self.grip = 1.0  # 1 = jari terbuka penuh, 0 = tertutup
        self.tick = 0
        self.trail: deque[tuple[int, int]] = deque(maxlen=45)
        self.q_hist: deque[tuple[float, float]] = deque(maxlen=150)
        self.drop: dict[str, Any] | None = None
        self._floor = self._make_floor()

    # ---- konversi koordinat ---------------------------------------------
    def _to_arm(self, p: tuple[float, float]) -> tuple[float, float]:
        return p[0] - self.base[0], self.base[1] - p[1]

    def _to_canvas(self, p: tuple[float, float]) -> tuple[int, int]:
        return int(round(p[0] + self.base[0])), int(round(self.base[1] - p[1]))

    def camera_to_pick(self, cx_norm: float, cy_norm: float) -> tuple[float, float]:
        """Kalibrasi affine sederhana: posisi ternormalisasi dalam ROI kamera -> area konveyor."""
        x0, y0, x1, y1 = CONVEYOR
        return x0 + np.clip(cx_norm, 0, 1) * (x1 - x0), y0 + np.clip(cy_norm, 0, 1) * (y1 - y0)

    # ---- kendali ---------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self.task is not None or bool(self.queue)

    def submit(self, task: SortTask) -> None:
        self.queue.append(task)

    def _plan_to(self, canvas_xy: tuple[float, float]) -> None:
        self.path = joint_trajectory(self.q, self.arm.ik(*self._to_arm(canvas_xy)), self.steps)

    def step(self) -> None:
        self.tick += 1
        self._record()
        if self.drop is not None:
            self.drop["t"] += 1
            if self.drop["t"] >= DROP_FRAMES:
                self.drop = None
        if self.state == "IDLE":
            if self.queue:
                self.task = self.queue.popleft()
                self._plan_to(self.task.pick_xy)
                self.state = "TO_PICK"
            return
        if self.path:
            self.q = self.path.pop(0)
            return
        if self.hold > 0:
            self.hold -= 1
            frac = self.hold / GRIP_FRAMES  # 1 -> 0 selama hold
            if self.state == "GRIP":
                self.grip = 0.35 + 0.65 * frac      # menutup sampai menjepit objek
            elif self.state == "RELEASE":
                self.grip = 0.35 + 0.65 * (1 - frac)  # membuka
            return
        assert self.task is not None
        if self.state == "TO_PICK":
            self.state, self.hold, self.carrying = "GRIP", GRIP_FRAMES, True
        elif self.state == "GRIP":
            self._plan_to((self.bin_xy[self.task.bin_name][0], BIN_Y - 30))
            self.state = "TO_PLACE"
        elif self.state == "TO_PLACE":
            self.state, self.hold, self.carrying = "RELEASE", GRIP_FRAMES, False
            self.counts[self.task.bin_name] += 1
            self.log.append(f"{self.task.label} ({self.task.confidence:.2f}) -> {self.task.bin_name}")
            _, tip = self.arm.fk(*self.q)
            self.drop = {"task": self.task, "from": self._to_canvas(tip),
                         "to": self.bin_xy[self.task.bin_name], "t": 0}
        elif self.state == "RELEASE":
            self.grip = 1.0
            self.path = joint_trajectory(self.q, self.home_q, self.steps)
            self.state = "TO_HOME"
        elif self.state == "TO_HOME":
            self.state, self.task = "IDLE", None

    def _record(self) -> None:
        _, tip = self.arm.fk(*self.q)
        p = self._to_canvas(tip)
        if not self.trail or self.trail[-1] != p:
            self.trail.append(p)
        self.q_hist.append(tuple(float(v) for v in np.degrees(self.q)))

    # ---- render ----------------------------------------------------------
    def _make_floor(self) -> np.ndarray:
        rng = np.random.default_rng(7)
        yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        base = 236 - 14 * yy + rng.normal(0, 2.2, (H, W)).astype(np.float32)
        img = np.repeat(np.clip(base, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        for x in range(0, W, 40):  # ubin lantai
            cv2.line(img, (x, 0), (x, H), (222, 222, 222), 1)
        for y in range(0, H, 40):
            cv2.line(img, (0, y), (W, y), (222, 222, 222), 1)
        # Annulus ruang kerja |L1-L2| <= r <= L1+L2
        c = (int(self.base[0]), int(self.base[1]))
        _dashed_circle(img, c, self.arm.l1 + self.arm.l2, (175, 195, 175))
        _dashed_circle(img, c, abs(self.arm.l1 - self.arm.l2), (175, 195, 175))
        cv2.putText(img, "ruang kerja", (c[0] + 150, c[1] - 228), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (120, 140, 120), 1, AA)
        return img

    def _draw_conveyor(self, img: np.ndarray) -> None:
        x0, y0, x1, y1 = CONVEYOR
        cv2.rectangle(img, (x0 - 14, y0 - 6), (x1 + 14, y1 + 6), (90, 90, 95), -1, AA)   # rangka
        cv2.rectangle(img, (x0, y0), (x1, y1), (70, 70, 72), -1, AA)                     # belt
        off = (self.tick * 2) % 24
        for x in range(x0 - 24 + off, x1, 24):  # rusuk belt bergerak (arah ke kanan)
            xa, xb = max(x0, x), min(x1, x + 10)
            if xa < xb:
                cv2.rectangle(img, (xa, y0 + 2), (xb, y1 - 2), (84, 84, 86), -1)
        for x in (x0 - 7, x1 + 7):  # rol ujung
            cv2.rectangle(img, (x - 6, y0 - 4), (x + 6, y1 + 4), (150, 150, 155), -1, AA)
            cv2.line(img, (x, y0 - 4), (x, y1 + 4), (200, 200, 205), 1, AA)
        cv2.line(img, (x0 - 14, y0 - 6), (x1 + 14, y0 - 6), (185, 185, 190), 2, AA)  # rel samping
        cv2.line(img, (x0 - 14, y1 + 6), (x1 + 14, y1 + 6), (60, 60, 64), 2, AA)
        cv2.putText(img, "KONVEYOR / AREA KAMERA", (x0 + 6, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (60, 60, 60), 1, AA)

    def _draw_bins(self, img: np.ndarray) -> None:
        for b, (bx, by) in self.bin_xy.items():
            col = BIN_COLORS.get(b, (120, 120, 120))
            bx, by = int(bx), int(by)
            l, r, top, bot = bx - 42, bx + 42, by - 22, H - 4
            cv2.rectangle(img, (l + 5, top + 5), (r + 5, bot), (150, 150, 150), -1, AA)        # bayangan
            cv2.rectangle(img, (l, top), (r, bot), _shade(col, 0.55), -1, AA)                  # dinding
            cv2.rectangle(img, (l + 6, top + 6), (r - 6, bot - 4), _shade(col, 0.45), -1, AA)  # rongga
            level = min(self.counts[b], 10) / 10
            if level > 0:
                fy = int((bot - 4) - level * (bot - top - 12))
                cv2.rectangle(img, (l + 6, fy), (r - 6, bot - 4), _shade(col, 0.85), -1, AA)
                for k in range(l + 10, r - 8, 12):  # tekstur tumpukan
                    cv2.circle(img, (k, fy + 3), 3, _shade(col, 1.15), -1, AA)
            cv2.rectangle(img, (l, top), (r, bot), _shade(col, 1.2), 2, AA)                    # bibir
            cv2.putText(img, b.replace("_", "/")[:10], (l + 2, top - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (30, 30, 30), 1, AA)
            txt = str(self.counts[b])
            cv2.putText(img, txt, (bx - 6 * len(txt), top + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, AA)

    def _arm_points(self) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int], float]:
        (ex, ey), (px, py) = self.arm.fk(*self.q)
        return (self._to_canvas((0, 0)), self._to_canvas((ex, ey)), self._to_canvas((px, py)),
                float(self.q[0] + self.q[1]))

    def _gripper_polys(self, tip, ang: float) -> list[np.ndarray]:
        # Arah link2 di kanvas (y dibalik)
        d = np.array([math.cos(ang), -math.sin(ang)])
        n = np.array([-d[1], d[0]])
        t = np.array(tip, float)
        half = 6 + 9 * self.grip  # setengah bukaan jari
        palm_c = t - 4 * d
        polys = [np.array([palm_c + n * 16 - d * 3, palm_c + n * 16 + d * 3,
                           palm_c - n * 16 + d * 3, palm_c - n * 16 - d * 3])]
        for s in (1, -1):
            root = palm_c + s * n * half
            polys.append(np.array([root - n * 2.5, root + n * 2.5,
                                   root + n * 2.5 + d * 18, root - n * 2.5 + d * 18]))
        return [p.astype(np.int32) for p in polys]

    def _draw_link(self, img, p0, p1, width, col) -> None:
        cv2.line(img, p0, p1, _shade(col, 0.6), width + 4, AA)   # outline
        cv2.line(img, p0, p1, col, width, AA)
        d = np.array(p1, float) - np.array(p0, float)
        L = np.hypot(*d) or 1.0
        nrm = np.array([-d[1], d[0]]) / L * (width * 0.22)
        a = (np.array(p0) + nrm).astype(int)
        b = (np.array(p1) + nrm).astype(int)
        cv2.line(img, tuple(a), tuple(b), _shade(col, 1.45), max(2, width // 4), AA)  # highlight

    def _draw_joint(self, img, p, r, angle: float) -> None:
        cv2.circle(img, p, r + 3, (40, 40, 45), -1, AA)
        cv2.circle(img, p, r, (95, 95, 105), -1, AA)
        cv2.circle(img, p, r - 4, (160, 160, 170), 2, AA)
        q = (int(p[0] + (r - 3) * math.cos(angle)), int(p[1] - (r - 3) * math.sin(angle)))
        cv2.line(img, p, q, (0, 200, 255), 2, AA)  # indikator sudut sendi

    def _draw_arm(self, img: np.ndarray, shadow_only: bool = False) -> None:
        base, elbow, tip, ang = self._arm_points()
        if shadow_only:
            lay = np.zeros(img.shape[:2], np.uint8)
            off = np.array([9, 11])
            cv2.line(lay, tuple(np.add(base, off)), tuple(np.add(elbow, off)), 255, 22, AA)
            cv2.line(lay, tuple(np.add(elbow, off)), tuple(np.add(tip, off)), 255, 16, AA)
            cv2.circle(lay, tuple(np.add(base, off)), 30, 255, -1, AA)
            for poly in self._gripper_polys(tuple(np.add(tip, off)), ang):
                cv2.fillPoly(lay, [poly], 255, AA)
            a = cv2.GaussianBlur(lay, (0, 0), 5).astype(np.float32)[..., None] / 255 * 0.35
            img[:] = (img.astype(np.float32) * (1 - a)).astype(np.uint8)
            return
        # Pedestal bertingkat
        cv2.circle(img, base, 30, (70, 70, 78), -1, AA)
        cv2.circle(img, base, 24, (110, 110, 120), -1, AA)
        for k in range(8):  # baut
            a = k * math.pi / 4
            cv2.circle(img, (int(base[0] + 27 * math.cos(a)), int(base[1] + 27 * math.sin(a))), 2,
                       (190, 190, 195), -1, AA)
        self._draw_link(img, base, elbow, 18, (40, 120, 225))   # link 1 (oranye industri, BGR)
        self._draw_link(img, elbow, tip, 13, (40, 150, 240))    # link 2
        # Gripper
        polys = self._gripper_polys(tip, ang)
        for i, poly in enumerate(polys):
            cv2.fillPoly(img, [poly], (55, 55, 60) if i == 0 else (85, 85, 92), AA)
            cv2.polylines(img, [poly], True, (25, 25, 25), 1, AA)
        # Objek yang dijepit berada di antara jari
        if self.carrying and self.task is not None:
            d = np.array([math.cos(ang), -math.sin(ang)])
            c = np.array(tip, float) + 9 * d
            src, alpha = _round_thumb(self.task.thumb, 22, BIN_COLORS.get(self.task.bin_name, (0, 0, 0)))
            _paste(img, src, alpha, c[0], c[1])
            cv2.circle(img, tuple(c.astype(int)), 12, BIN_COLORS.get(self.task.bin_name, (0, 0, 0)), 2, AA)
        self._draw_joint(img, base, 14, float(self.q[0]))
        self._draw_joint(img, elbow, 10, float(self.q[0] + self.q[1]))
        cv2.circle(img, tip, 3, (0, 170, 0) if self.carrying else (0, 0, 200), -1, AA)

    def _draw_trail(self, img: np.ndarray) -> None:
        pts = list(self.trail)
        for i in range(1, len(pts)):
            f = i / len(pts)
            col = tuple(int(255 - f * (255 - c)) for c in (200, 120, 0))
            cv2.line(img, pts[i - 1], pts[i], col, 2, AA)

    def _draw_qplot(self, img: np.ndarray) -> None:
        x0, y0, w, h = W - 168, 8, 160, 62
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (250, 250, 250), -1)
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (160, 160, 160), 1)
        cv2.line(img, (x0, y0 + h // 2), (x0 + w, y0 + h // 2), (225, 225, 225), 1)
        hist = list(self.q_hist)
        if len(hist) > 1:
            n = self.q_hist.maxlen or len(hist)
            for j, col in ((0, (200, 90, 0)), (1, (0, 120, 220))):
                pts = [(x0 + int(i * w / (n - 1)),
                        int(y0 + h / 2 - np.clip(v[j], -180, 180) / 180 * (h / 2 - 3)))
                       for i, v in enumerate(hist[-n:])]
                cv2.polylines(img, [np.array(pts, np.int32)], False, col, 1, AA)
        cv2.putText(img, "q1", (x0 + 4, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 90, 0), 1, AA)
        cv2.putText(img, "q2", (x0 + 24, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 120, 220), 1, AA)
        cv2.putText(img, "sudut sendi (deg)", (x0 + 50, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                    (90, 90, 90), 1, AA)

    def render(self) -> np.ndarray:
        img = self._floor.copy()
        self._draw_conveyor(img)
        self._draw_bins(img)
        if self.task is not None and self.state == "TO_PICK":  # objek menunggu di konveyor
            px, py = self.task.pick_xy
            src, alpha = _round_thumb(self.task.thumb, 26, BIN_COLORS.get(self.task.bin_name, (0, 0, 0)))
            _paste(img, src, alpha, px, py)
            pulse = 15 + int(3 * math.sin(self.tick * 0.4))
            cv2.circle(img, (int(px), int(py)), pulse, (0, 140, 255), 2, AA)
        if self.drop is not None:  # objek jatuh ke bin, mengecil (efek kedalaman)
            f = self.drop["t"] / DROP_FRAMES
            (fx, fy), (tx, ty) = self.drop["from"], self.drop["to"]
            cx, cy = fx + (tx - fx) * f, fy + (ty - fy) * f * f
            d = max(6, int(22 * (1 - 0.6 * f)))
            t = self.drop["task"]
            src, alpha = _round_thumb(t.thumb, d, BIN_COLORS.get(t.bin_name, (0, 0, 0)))
            _paste(img, src, alpha, cx, cy)
        self._draw_trail(img)
        self._draw_arm(img, shadow_only=True)
        self._draw_arm(img)
        self._draw_qplot(img)
        t1, t2 = np.degrees(self.q)
        scol = STATE_COLORS.get(self.state, (60, 60, 60))
        cv2.rectangle(img, (8, 6), (190, 30), scol, -1, AA)
        cv2.putText(img, f"STATE: {self.state}", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, AA)
        cv2.putText(img, f"q1={t1:6.1f}  q2={t2:6.1f} deg  antrian={len(self.queue)}",
                    (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, AA)
        if self.task is not None:
            cv2.putText(img, f"{self.task.label} ({self.task.confidence:.2f}) -> {self.task.bin_name}",
                        (10, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 40, 40), 1, AA)
        return img
