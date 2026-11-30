"""Pemetaan 9 kelas RealWaste ke bin pemilahan + aturan REJECT."""
from __future__ import annotations

from typing import Any

REJECT = "REJECT"
BIN_SHORT = {"ORGANIK": "ORGAN", "KERTAS": "KERTAS", "PLASTIK": "PLASTIK",
             "LOGAM_KACA": "LGM/KC", "RESIDU": "RESIDU"}


def build_class_to_bin(cfg: dict[str, Any], class_names: tuple[str, ...]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for bin_name, classes in cfg["bins"].items():
        for c in classes:
            if c in mapping:
                raise ValueError(f"Kelas '{c}' dipetakan ke lebih dari satu bin")
            mapping[c] = bin_name
    missing = set(class_names) - set(mapping)
    if missing:
        raise ValueError(f"Kelas tanpa bin: {sorted(missing)}")
    return mapping


def bin_names(cfg: dict[str, Any]) -> list[str]:
    return list(cfg["bins"].keys()) + [REJECT]


def decide_bin(label: str, confidence: float, threshold: float, class_to_bin: dict[str, str]) -> str:
    return class_to_bin[label] if confidence >= threshold else REJECT


def bin_probabilities(probs, class_names, class_to_bin: dict[str, str]) -> dict[str, float]:
    """Jumlahkan probabilitas softmax kelas ke bin: P(bin) = sum_{c in bin} P(c)."""
    out = {b: 0.0 for b in dict.fromkeys(class_to_bin.values())}  # urutan bin sesuai config
    for name, p in zip(class_names, probs):
        out[class_to_bin[name]] += float(p)
    return out


def decide_bin_probs(probs, class_names, class_to_bin: dict[str, str],
                     threshold: float) -> tuple[str, float, dict[str, float]]:
    """Keputusan level bin: argmax P(bin); REJECT bila P(bin) < ambang."""
    bp = bin_probabilities(probs, class_names, class_to_bin)
    best = max(bp, key=bp.get)
    conf = bp[best]
    return (best if conf >= threshold else REJECT), conf, bp
