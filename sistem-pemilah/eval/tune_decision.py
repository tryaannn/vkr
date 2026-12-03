"""Pemilihan aturan keputusan bin dan ambang REJECT pada VALIDATION split (bukan test).

Varian dibandingkan: {class-argmax, bin-sum} x {tanpa TTA, TTA}.
  class-argmax : bin = bin(argmax_c P(c)),   terima bila max_c P(c)   >= t
  bin-sum      : bin = argmax_b sum_{c in b} P(c), terima bila P(bin) >= t
Aturan pemilihan: baseline = class-argmax tanpa TTA pada ambang lama (config confidence_threshold).
Untuk tiap varian bin-sum dipilih ambang TERKECIL yang akurasi bin-diterima >= baseline; varian
final = coverage terbesar. Hasil: outputs/eval/val_decision.json + fig_val_decision_curve.png

Mode A/B webcam (tanpa label atau dengan subfolder bernama bin):
  python -m eval.tune_decision --crops outputs/crops/<stamp>
membandingkan crop mentah vs ber-mask (file *_raw.png / *_masked.png) x TTA off/on.

Jalankan dari folder sistem-pemilah:  python -m eval.tune_decision
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from settings import OUTPUT_DIR, load_settings  # noqa: E402
from robot.mapping import REJECT, build_class_to_bin  # noqa: E402
from vision.classifier import CLASS_NAMES, WasteClassifier  # noqa: E402
from src.dataset import load_split_records  # noqa: E402

OUT = OUTPUT_DIR / "eval"
GRID = np.round(np.arange(0.20, 0.951, 0.01), 2)


def bin_matrix(cfg: dict) -> tuple[list[str], np.ndarray]:
    """Matriks M [9 x n_bin] sehingga P(bin) = P(kelas) @ M."""
    c2b = build_class_to_bin(cfg, CLASS_NAMES)
    bins = list(cfg["bins"].keys())
    m = np.zeros((len(CLASS_NAMES), len(bins)))
    for i, c in enumerate(CLASS_NAMES):
        m[i, bins.index(c2b[c])] = 1
    return bins, m


def decisions(probs: np.ndarray, m: np.ndarray, rule: str) -> tuple[np.ndarray, np.ndarray]:
    """Kembalikan (indeks bin prediksi, confidence keputusan) untuk tiap sampel."""
    if rule == "bin_sum":
        bp = probs @ m
        return bp.argmax(1), bp.max(1)
    return m[probs.argmax(1)].argmax(1), probs.max(1)


def curve(pred_bin, conf, true_bin) -> list[dict]:
    rows = []
    for t in GRID:
        acc = conf >= t
        rows.append({"threshold": float(t), "coverage": float(acc.mean()),
                     "bin_accuracy": float((pred_bin[acc] == true_bin[acc]).mean()) if acc.any() else 1.0})
    return rows


def at(rows: list[dict], t: float) -> dict:
    return min(rows, key=lambda r: abs(r["threshold"] - t))


def run_validation(clf: WasteClassifier, cfg: dict) -> None:
    root = Path(cfg["dataset_dir"])
    records = load_split_records("validation")
    bins, m = bin_matrix(cfg)
    y = np.array([lbl for _, lbl in records])
    true_bin = m[y].argmax(1)
    probs = {False: [], True: []}
    for k, (rel, _) in enumerate(records):
        img = Image.open(root / rel).convert("RGB")
        for tta in (False, True):
            probs[tta].append(clf.predict_probs_pil(img, tta))
        if k % 100 == 0:
            print(f"  {k}/{len(records)}")
    probs = {k: np.stack(v) for k, v in probs.items()}

    base_thr = float(cfg["classifier"]["confidence_threshold"])
    variants = {}
    for rule in ("class", "bin_sum"):
        for tta in (False, True):
            pb, conf = decisions(probs[tta], m, rule)
            variants[f"{rule}{'+tta' if tta else ''}"] = {
                "rule": rule, "tta": tta, "curve": curve(pb, conf, true_bin),
                "class_accuracy": float((probs[tta].argmax(1) == y).mean()),
                "bin_accuracy_no_reject": float((pb == true_bin).mean()),
            }
    baseline = at(variants["class"]["curve"], base_thr)
    target = baseline["bin_accuracy"]
    for name, v in variants.items():
        if v["rule"] != "bin_sum":
            v["chosen"] = at(v["curve"], base_thr)
            continue
        ok = [r for r in v["curve"] if r["bin_accuracy"] >= target]
        v["chosen"] = ok[0] if ok else v["curve"][-1]
    final_name = max((n for n, v in variants.items() if v["rule"] == "bin_sum"),
                     key=lambda n: variants[n]["chosen"]["coverage"])
    final = variants[final_name]
    summary = {
        "split": "validation", "n": int(len(y)), "bins": bins,
        "baseline": {"variant": "class", "threshold": base_thr, **baseline},
        "target_bin_accuracy": target,
        "final": {"variant": final_name, "rule": final["rule"], "tta": final["tta"], **final["chosen"]},
        "variants": variants,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "val_decision.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=200)
    for name, v in variants.items():
        ls = "-" if v["rule"] == "bin_sum" else "--"
        axes[0].plot(GRID, [r["bin_accuracy"] for r in v["curve"]], ls, label=name)
        axes[1].plot(GRID, [r["coverage"] for r in v["curve"]], ls, label=name)
    for ax, t in zip(axes, ("Akurasi bin (diterima)", "Cakupan (tidak di-REJECT)")):
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("Ambang")
        ax.grid(alpha=0.3)
    axes[0].axhline(target, color="k", lw=0.8, ls=":")
    for ax in axes:
        ax.axvline(final["chosen"]["threshold"], color="red", lw=1, ls=":")
    axes[1].legend(fontsize=7)
    fig.suptitle(f"Validation split: varian final {final_name} @ {final['chosen']['threshold']:.2f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_val_decision_curve.png")
    plt.close(fig)

    print(f"Baseline class@{base_thr:.2f}: coverage {baseline['coverage']:.3f}, bin acc {target:.3f}")
    for n, v in variants.items():
        c = v["chosen"]
        print(f"  {n:12s} thr {c['threshold']:.2f} coverage {c['coverage']:.3f} bin acc {c['bin_accuracy']:.3f}")
    print(f"FINAL: {final_name} thr {final['chosen']['threshold']:.2f} -> {OUT / 'val_decision.json'}")


def run_crops(clf: WasteClassifier, cfg: dict, crop_dir: Path) -> None:
    """A/B pada crop webcam identik: mentah vs mask x TTA."""
    bins, m = bin_matrix(cfg)
    c = cfg["classifier"]
    thr_class = float(c["confidence_threshold"])
    thr_bin = float(c.get("bin_threshold", thr_class))
    raws = sorted(crop_dir.rglob("*_raw.png"))
    if not raws:
        raise SystemExit(f"Tidak ada *_raw.png di {crop_dir}")
    result = {}
    for kind in ("raw", "masked"):
        for tta in (False, True):
            probs, gt = [], []
            for p in raws:
                f = p if kind == "raw" else p.with_name(p.name.replace("_raw", "_masked"))
                if not f.exists():
                    continue
                probs.append(clf.predict_probs_pil(Image.open(f).convert("RGB"), tta))
                gt.append(p.parent.name if p.parent.name in bins else None)
            probs = np.stack(probs)
            for rule, thr in (("class", thr_class), ("bin_sum", thr_bin)):
                pb, conf = decisions(probs, m, rule)
                acc = conf >= thr
                name = f"{kind}/{rule}{'+tta' if tta else ''}"
                row = {"n": int(len(pb)), "threshold": thr, "reject_rate": float(1 - acc.mean()),
                       "mean_conf": float(conf.mean()),
                       "pred_bins": dict(Counter(bins[i] if a else REJECT for i, a in zip(pb, acc)))}
                lab = np.array([g is not None for g in gt])
                if lab.any():
                    tb = np.array([bins.index(g) for g in gt if g is not None])
                    row["bin_accuracy_no_reject"] = float((pb[lab] == tb).mean())
                    al = acc[lab]
                    row["bin_accuracy_on_accepted"] = float((pb[lab][al] == tb[al]).mean()) if al.any() else None
                result[name] = row
                print(f"{name:24s} reject {row['reject_rate']:.2f} conf {row['mean_conf']:.2f}"
                      + (f" acc {row.get('bin_accuracy_no_reject', 0):.2f}" if lab.any() else ""))
    out = crop_dir / "ab_result.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"-> {out}")


def run_final_test(clf: WasteClassifier, cfg: dict) -> None:
    """Konfirmasi SATU kali aturan final (dikunci dari val_decision.json) pada test set. Tidak ada pemilihan di sini."""
    val = json.loads((OUT / "val_decision.json").read_text(encoding="utf-8"))
    fin = val["final"]
    root = Path(cfg["dataset_dir"])
    records = load_split_records("test", allow_test=True)
    bins, m = bin_matrix(cfg)
    y = np.array([lbl for _, lbl in records])
    true_bin = m[y].argmax(1)
    probs = np.stack([clf.predict_probs_pil(Image.open(root / rel).convert("RGB"), fin["tta"]) for rel, _ in records])
    pb, conf = decisions(probs, m, fin["rule"])
    acc = conf >= fin["threshold"]
    cmat = np.zeros((len(bins), len(bins)), int)
    for t, p in zip(true_bin, pb):
        cmat[t, p] += 1
    old = json.loads((OUT / "test_metrics.json").read_text(encoding="utf-8"))["bin_metrics"]
    pc = probs.argmax(1)
    f1 = [2 * ((pc == c) & (y == c)).sum() / max(2 * ((pc == c) & (y == c)).sum() + ((pc == c) & (y != c)).sum()
                                                 + ((pc != c) & (y == c)).sum(), 1) for c in range(probs.shape[1])]
    res = {
        "note": "Aturan & ambang dikunci dari validation (val_decision.json); test hanya untuk konfirmasi, tanpa penyesuaian. "
                "Jumlah view TTA dipilih di validation (eval/model_ab.py).",
        "variant": fin["variant"], "threshold": fin["threshold"], "n_test": int(len(y)), "bins": bins,
        "tta_views": int(clf.tta_views) if fin["tta"] else 1,
        "class_accuracy": float((pc == y).mean()),
        "class_macro_f1": float(np.mean(f1)),
        "bin_accuracy_no_reject": float((pb == true_bin).mean()),
        "coverage_accepted": float(acc.mean()),
        "rejected_count": int((~acc).sum()),
        "bin_accuracy_on_accepted": float((pb[acc] == true_bin[acc]).mean()),
        "wrong_bin_rate_with_reject": float(((pb != true_bin) & acc).mean()),
        "confusion_matrix": cmat.tolist(),
        "baseline_class_rule": {k: old[k] for k in ("threshold", "coverage_accepted", "bin_accuracy_on_accepted",
                                                    "wrong_bin_rate_with_reject", "bin_accuracy_no_reject")},
    }
    (OUT / "test_decision_final.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Test ({fin['variant']} @{fin['threshold']:.2f}): coverage {res['coverage_accepted']:.3f} "
          f"(lama {old['coverage_accepted']:.3f}), bin acc diterima {res['bin_accuracy_on_accepted']:.3f} "
          f"(lama {old['bin_accuracy_on_accepted']:.3f}), salah bin {res['wrong_bin_rate_with_reject']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", help="folder crop webcam (hasil app.py --save-crops)")
    ap.add_argument("--final-test", action="store_true",
                    help="konfirmasi sekali aturan final pada test set (setelah validation dikunci)")
    args = ap.parse_args()
    cfg = load_settings()
    clf = WasteClassifier(cfg)
    if args.final_test:
        run_final_test(clf, cfg)
    elif args.crops:
        run_crops(clf, cfg, Path(args.crops))
    else:
        run_validation(clf, cfg)


if __name__ == "__main__":
    main()
