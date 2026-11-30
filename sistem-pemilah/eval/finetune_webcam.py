"""Fine-tune kepala klasifikasi dengan data webcam berlabel (outputs/deteksi_nyata/*/labels.csv).

Kepala baru = Linear(1024 -> 10): 9 kelas RealWaste + BUKAN_SAMPAH (wajah, tembok, lampu, HP, ...),
di atas fitur backbone EXP-10 yang DIBEKUKAN. Checkpoint & repo DL tidak diubah; hasil disimpan di
models/webcam_head.pt dan dipakai app lewat config classifier.webcam_head.

Data latih:  RealWaste split TRAIN (menjaga pengetahuan 9 kelas) + crop webcam berlabel.
Augmentasi:  3 view per citra = view TTA aplikasi [asli, flip horizontal, center-crop 85%].
Evaluasi:    leave-one-session-out (sesi webcam = grup; crop voting satu deteksi tidak pernah terbelah)
             + RealWaste VALIDATION (cek lupa / objek asli ikut dibuang). Test split TIDAK disentuh.

    python -m eval.finetune_webcam                 # evaluasi LOSO + latih final + simpan kepala
    python -m eval.finetune_webcam --no-save       # evaluasi saja

Catatan kejujuran: bila benda fisik yang sama muncul di beberapa sesi, LOSO masih optimistis untuk
akurasi kelas (model sudah "melihat" benda itu). Angka objectness (wajah/tembok) lebih bisa dipercaya.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from settings import OUTPUT_DIR, load_settings  # noqa: E402
from robot.mapping import REJECT, build_class_to_bin, decide_bin_probs  # noqa: E402
from vision.classifier import CLASS_NAMES, WasteClassifier  # noqa: E402
from vision.detection_log import FALSE_DETECTION, load_records  # noqa: E402
from src.dataset import load_split_records  # noqa: E402

NON = len(CLASS_NAMES)  # indeks BUKAN_SAMPAH
CLASSES10 = list(CLASS_NAMES) + [FALSE_DETECTION]
CACHE = OUTPUT_DIR / "finetune" / "cache"
OUT_JSON = OUTPUT_DIR / "eval" / "finetune_webcam.json"
HEAD_PATH = HERE / "models" / "webcam_head.pt"
N_VIEWS = 3


def extract(clf: WasteClassifier, paths: list[Path], tag: str) -> np.ndarray:
    """Fitur [N, 3 view, 1024] (cache npz berdasarkan daftar file)."""
    key = hashlib.md5("|".join(map(str, paths)).encode()).hexdigest()[:12]
    f = CACHE / f"{tag}_{key}.npy"
    if f.exists():
        return np.load(f)
    CACHE.mkdir(parents=True, exist_ok=True)
    out = np.zeros((len(paths), N_VIEWS, 1024), np.float32)
    t0 = time.time()
    for i, p in enumerate(paths):
        out[i] = clf.features(clf.tta_batch(Image.open(p).convert("RGB"))).cpu().numpy()
        if (i + 1) % 500 == 0:
            print(f"  {tag}: {i + 1}/{len(paths)} ({time.time() - t0:.0f} s)")
    np.save(f, out)
    return out


def webcam_samples(recs: list[dict]) -> list[dict]:
    """Satu entri per deteksi berlabel: crop voting (masukan model asli) + crop mentah."""
    out = []
    for r in recs:
        if not r["label"]:
            continue
        d = Path(r["img_dir"])
        votes = [d / n for n in r["file"].get("votes", [])]
        raw = [d / r["file"]["raw"]] if r["file"].get("raw") else []
        y = NON if r["label"] == FALSE_DETECTION else CLASS_NAMES.index(r["label"])
        out.append({"sesi": r["sesi"], "id": r["id"], "y": y, "votes": votes, "raw": raw})
    return out


def train_head(w0: torch.Tensor, b0: torch.Tensor, x: np.ndarray, y: np.ndarray, sw: np.ndarray,
               reg: float, epochs: int = 300, lr: float = 3e-3) -> tuple[torch.Tensor, torch.Tensor]:
    """Regresi softmax 10 kelas, inisialisasi dari kepala asli; L2 menuju bobot asli (cegah lupa)."""
    torch.manual_seed(0)
    W = torch.zeros(NON + 1, w0.shape[1])
    b = torch.zeros(NON + 1)
    W[:NON], b[:NON] = w0, b0
    b[NON] = -2.0
    W, b = W.requires_grad_(), b.requires_grad_()
    X, Y, S = torch.from_numpy(x), torch.from_numpy(y).long(), torch.from_numpy(sw).float()
    S = S / S.sum()
    opt = torch.optim.Adam([W, b], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = (torch.nn.functional.cross_entropy(X @ W.T + b, Y, reduction="none") * S).sum()
        loss = loss + reg * ((W[:NON] - w0) ** 2).sum()
        loss.backward()
        opt.step()
    return W.detach(), b.detach()


def probs10(W: torch.Tensor, b: torch.Tensor, feats: np.ndarray) -> np.ndarray:
    """[N, views, 1024] -> rata-rata softmax atas view (= TTA aplikasi) -> [N, 10]."""
    with torch.no_grad():
        return torch.softmax(torch.from_numpy(feats) @ W.T + b, -1).mean(1).numpy()


def build_train(rw_x: np.ndarray, rw_y: np.ndarray, wc: list[dict], wfeat: dict, alpha: float):
    """Gabungkan RealWaste train + webcam. Bobot: RealWaste total (1-alpha), webcam total alpha
    (seimbang per kelas webcam), setiap view = sampel."""
    xs, ys, ss = [rw_x.reshape(-1, 1024)], [np.repeat(rw_y, N_VIEWS)], []
    ss.append(np.full(len(ys[0]), (1 - alpha) / len(ys[0])))
    if wc:
        wy = [s["y"] for s in wc]
        cnt = {c: wy.count(c) for c in set(wy)}
        for s in wc:
            f = wfeat[(s["sesi"], s["id"])]["all"].reshape(-1, 1024)
            xs.append(f)
            ys.append(np.full(len(f), s["y"]))
            ss.append(np.full(len(f), alpha / len(cnt) / cnt[s["y"]] / len(f)))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ss)


def eval_webcam(P_vote: np.ndarray, y: np.ndarray, class_to_bin: dict, bin_thr: float,
                thresholds: list[float]) -> dict:
    """P_vote [N,10] = rata-rata atas crop voting & view. Metrik objek dari 9 kelas (renormalisasi)."""
    obj = y != NON
    res = {"n_palsu": int((~obj).sum()), "n_objek": int(obj.sum()), "ambang_bukan_sampah": []}
    for t in thresholds:
        rej = P_vote[:, NON] >= t
        res["ambang_bukan_sampah"].append({
            "ambang": t,
            "palsu_ditolak": float(rej[~obj].mean()) if (~obj).any() else None,
            "objek_hilang": float(rej[obj].mean()) if obj.any() else None})
    if obj.any():
        res.update(class_metrics(P_vote[obj, :NON], y[obj], class_to_bin, bin_thr))
    return res


def class_metrics(p9: np.ndarray, y: np.ndarray, class_to_bin: dict, bin_thr: float) -> dict:
    p9 = p9 / p9.sum(1, keepdims=True)
    pred = p9.argmax(1)
    ok_sorted, accepted = 0, 0
    for p, t in zip(p9, y):
        b, _, _ = decide_bin_probs(p, CLASS_NAMES, class_to_bin, bin_thr)
        if b != REJECT:
            accepted += 1
            ok_sorted += int(b == class_to_bin[CLASS_NAMES[t]])
    return {"akurasi_kelas": float((pred == y).mean()), "cakupan": accepted / len(y),
            "terpilah_benar": ok_sorted / len(y)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alpha", type=float, default=0.5, help="bobot total data webcam (0..1)")
    ap.add_argument("--reg", type=float, default=1e-3, help="L2 menuju bobot kepala asli")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    torch.set_grad_enabled(True)
    cfg = load_settings()
    cfg["classifier"]["webcam_head"] = None  # fitur & baseline dari model asli
    clf = WasteClassifier(cfg)
    class_to_bin = build_class_to_bin(cfg, CLASS_NAMES)
    bin_thr = float(cfg["classifier"]["bin_threshold"])
    lin = clf.model.network.classifier[-1]
    w0, b0 = lin.weight.detach().clone(), lin.bias.detach().clone()

    root = Path(cfg["dataset_dir"])
    tr = load_split_records("train")
    va = load_split_records("validation")
    print(f"Fitur RealWaste train ({len(tr)}) & validation ({len(va)}) ...")
    rw_x = extract(clf, [root / p for p, _ in tr], "rw_train")
    rw_y = np.array([l for _, l in tr])
    va_x = extract(clf, [root / p for p, _ in va], "rw_val")
    va_y = np.array([l for _, l in va])

    wc = webcam_samples(load_records([OUTPUT_DIR / "deteksi_nyata"]))
    if not wc:
        raise SystemExit("Belum ada deteksi webcam berlabel.")
    print(f"Fitur webcam ({len(wc)} deteksi berlabel) ...")
    wfeat = {}
    for s in wc:
        fv = extract(clf, s["votes"], f"wc_{s['sesi']}_{s['id']}_v") if s["votes"] else np.zeros((0, N_VIEWS, 1024), np.float32)
        fr = extract(clf, s["raw"], f"wc_{s['sesi']}_{s['id']}_r") if s["raw"] else np.zeros((0, N_VIEWS, 1024), np.float32)
        wfeat[(s["sesi"], s["id"])] = {"votes": fv if len(fv) else fr, "all": np.concatenate([fv, fr])}

    def vote_probs(W, b, samples):
        return np.stack([probs10(W, b, wfeat[(s["sesi"], s["id"])]["votes"]).mean(0) for s in samples])

    thresholds = [0.3, 0.5, 0.7]
    sessions = sorted({s["sesi"] for s in wc})
    base_W = torch.cat([w0, torch.zeros(1, w0.shape[1])])
    base_b = torch.cat([b0, torch.tensor([-1e4])])  # kepala asli: P(bukan sampah) = 0
    folds, P_base, P_new, Y = [], [], [], []
    for held in sessions:
        train_s = [s for s in wc if s["sesi"] != held]
        test_s = [s for s in wc if s["sesi"] == held]
        x, y, sw = build_train(rw_x, rw_y, train_s, wfeat, args.alpha)
        W, b = train_head(w0, b0, x, y, sw, args.reg)
        pn, pb = vote_probs(W, b, test_s), vote_probs(base_W, base_b, test_s)
        yt = np.array([s["y"] for s in test_s])
        pva = probs10(W, b, va_x)
        folds.append({"sesi_uji": held, "n": len(test_s),
                      "baru": eval_webcam(pn, yt, class_to_bin, bin_thr, thresholds),
                      "rw_val_akurasi_9kelas": float((pva[:, :NON].argmax(1) == va_y).mean()),
                      "rw_val_objek_hilang@0.5": float((pva[:, NON] >= 0.5).mean())})
        P_base.append(pb), P_new.append(pn), Y.append(yt)
        print(f"  uji {held}: n={len(test_s)}")
    P_base, P_new, Y = np.concatenate(P_base), np.concatenate(P_new), np.concatenate(Y)
    pva_base = probs10(base_W, base_b, va_x)
    res = {
        "protokol": "leave-one-session-out; RealWaste train + webcam berlabel; backbone beku; test split tidak disentuh",
        "alpha": args.alpha, "reg": args.reg, "sesi": sessions, "n_deteksi": len(wc),
        "label_per_kelas": {c: int((np.array([s['y'] for s in wc]) == i).sum()) for i, c in enumerate(CLASSES10)},
        "gabungan_loso": {"model_asli": eval_webcam(P_base, Y, class_to_bin, bin_thr, thresholds),
                          "kepala_webcam": eval_webcam(P_new, Y, class_to_bin, bin_thr, thresholds)},
        "rw_val_akurasi_9kelas_asli": float((pva_base[:, :NON].argmax(1) == va_y).mean()),
        "per_fold": folds,
    }
    if not args.no_save:
        x, y, sw = build_train(rw_x, rw_y, wc, wfeat, args.alpha)
        W, b = train_head(w0, b0, x, y, sw, args.reg)
        pva = probs10(W, b, va_x)
        res["final"] = {"rw_val_akurasi_9kelas": float((pva[:, :NON].argmax(1) == va_y).mean()),
                        "rw_val_objek_hilang": {t: float((pva[:, NON] >= t).mean()) for t in thresholds},
                        "path": str(HEAD_PATH.relative_to(HERE)).replace("\\", "/")}
        HEAD_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"weight": W, "bias": b, "classes": CLASSES10, "alpha": args.alpha, "reg": args.reg,
                    "sesi": sessions, "n_deteksi": len(wc)}, HEAD_PATH)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), "utf-8")
    report(res)
    print(f"-> {OUT_JSON}" + ("" if args.no_save else f" | kepala -> {HEAD_PATH}"))


def report(res: dict) -> None:
    def pct(v):
        return "-" if v is None else f"{100 * v:.1f}%"
    print(f"\nLabel: {res['label_per_kelas']}")
    for name, r in res["gabungan_loso"].items():
        line = f"[{name}] objek n={r['n_objek']}"
        if "akurasi_kelas" in r:
            line += f" | akurasi kelas {pct(r['akurasi_kelas'])} | cakupan {pct(r['cakupan'])} | terpilah benar {pct(r['terpilah_benar'])}"
        print(line)
        if name == "kepala_webcam":
            for t in r["ambang_bukan_sampah"]:
                print(f"   P(bukan sampah)>={t['ambang']}: palsu ditolak {pct(t['palsu_ditolak'])} "
                      f"(n={r['n_palsu']}), objek hilang {pct(t['objek_hilang'])}")
    print(f"RealWaste val akurasi 9 kelas: asli {pct(res['rw_val_akurasi_9kelas_asli'])}", end="")
    if "final" in res:
        f = res["final"]
        print(f" | kepala webcam {pct(f['rw_val_akurasi_9kelas'])} | val objek hilang "
              + ", ".join(f"@{k}: {pct(v)}" for k, v in f["rw_val_objek_hilang"].items()))
    else:
        print()


if __name__ == "__main__":
    main()
