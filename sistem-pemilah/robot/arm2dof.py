"""Kinematika lengan planar 2-DOF (2-link, sendi revolute).

Forward kinematics:
    x = L1 cos(t1) + L2 cos(t1 + t2)
    y = L1 sin(t1) + L2 sin(t1 + t2)
Inverse kinematics (analitik):
    cos(t2) = (x^2 + y^2 - L1^2 - L2^2) / (2 L1 L2)
    t2 = +/- acos(cos(t2))            (elbow-down / elbow-up)
    t1 = atan2(y, x) - atan2(L2 sin t2, L1 + L2 cos t2)
Titik dapat dijangkau bila |L1 - L2| <= sqrt(x^2 + y^2) <= L1 + L2.
Koordinat di sini: sistem kartesian dengan sumbu y ke atas, titik asal di pangkal lengan.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


class Unreachable(ValueError):
    pass


@dataclass
class Arm2DOF:
    l1: float
    l2: float
    elbow_up: bool = True

    def fk(self, t1: float, t2: float) -> tuple[tuple[float, float], tuple[float, float]]:
        """Kembalikan posisi siku dan end-effector."""
        ex, ey = self.l1 * math.cos(t1), self.l1 * math.sin(t1)
        return (ex, ey), (ex + self.l2 * math.cos(t1 + t2), ey + self.l2 * math.sin(t1 + t2))

    def reachable(self, x: float, y: float) -> bool:
        r = math.hypot(x, y)
        return abs(self.l1 - self.l2) - 1e-9 <= r <= self.l1 + self.l2 + 1e-9

    def ik(self, x: float, y: float) -> tuple[float, float]:
        if not self.reachable(x, y):
            raise Unreachable(f"Titik ({x:.1f}, {y:.1f}) di luar ruang kerja")
        c2 = (x * x + y * y - self.l1 ** 2 - self.l2 ** 2) / (2 * self.l1 * self.l2)
        c2 = max(-1.0, min(1.0, c2))
        t2 = math.acos(c2) * (-1 if self.elbow_up else 1)
        t1 = math.atan2(y, x) - math.atan2(self.l2 * math.sin(t2), self.l1 + self.l2 * math.cos(t2))
        return t1, t2


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def joint_trajectory(q0: tuple[float, float], q1: tuple[float, float], steps: int) -> list[tuple[float, float]]:
    """Interpolasi ruang sendi dengan profil kubik s(t)=3t^2-2t^3 (kecepatan awal/akhir nol)."""
    d = np.array([_wrap(q1[0] - q0[0]), _wrap(q1[1] - q0[1])])
    out = []
    for i in range(1, steps + 1):
        t = i / steps
        s = 3 * t * t - 2 * t ** 3
        out.append((q0[0] + s * d[0], q0[1] + s * d[1]))
    return out
