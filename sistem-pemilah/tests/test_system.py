"""Pengujian unit sintetis (CPU, tanpa webcam). Jalankan: python -m pytest -q tests"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import load_settings  # noqa: E402
from robot.arm2dof import Arm2DOF, Unreachable, joint_trajectory  # noqa: E402
from robot.mapping import REJECT, bin_names, build_class_to_bin, decide_bin, decide_bin_probs  # noqa: E402
from robot.simulator import CONVEYOR, SortTask, SorterSim  # noqa: E402
from vision.segmentation import BackgroundSegmenter  # noqa: E402

CFG = load_settings()
CLASSES = ("Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash",
           "Paper", "Plastic", "Textile Trash", "Vegetation")


def test_ik_roundtrip():
    arm = Arm2DOF(170, 140)
    for x, y in [(100, 150), (-200, 50), (0, 300), (250, -80), (40, 10)]:
        _, tip = arm.fk(*arm.ik(x, y))
        assert math.isclose(tip[0], x, abs_tol=1e-6) and math.isclose(tip[1], y, abs_tol=1e-6)


def test_ik_unreachable():
    arm = Arm2DOF(170, 140)
    with pytest.raises(Unreachable):
        arm.ik(400, 0)
    with pytest.raises(Unreachable):
        arm.ik(5, 5)


def test_trajectory_endpoints():
    path = joint_trajectory((0.0, 0.0), (1.0, -0.5), 20)
    assert len(path) == 20 and np.allclose(path[-1], (1.0, -0.5))


def test_mapping_complete_and_reject():
    c2b = build_class_to_bin(CFG, CLASSES)
    assert set(c2b) == set(CLASSES)
    assert decide_bin("Plastic", 0.9, 0.6, c2b) == "PLASTIK"
    assert decide_bin("Plastic", 0.5, 0.6, c2b) == REJECT


def test_simulator_full_cycle_all_bins():
    sim = SorterSim(CFG, bin_names(CFG))
    corners = [(CONVEYOR[0], CONVEYOR[1]), (CONVEYOR[2], CONVEYOR[1]),
               (CONVEYOR[0], CONVEYOR[3]), (CONVEYOR[2], CONVEYOR[3])]
    for i, b in enumerate(sim.bins):
        sim.submit(SortTask(corners[i % 4], b, "x", 0.9))
    for _ in range(5000):
        sim.step()
        if not sim.busy:
            break
    assert not sim.busy and all(v == 1 for v in sim.counts.values())
    assert sim.render().shape == (480, 600, 3)


def test_segmentation_finds_object_and_stability():
    seg = BackgroundSegmenter(CFG)
    rng = np.random.default_rng(0)
    bg = np.full((480, 640, 3), 140, np.uint8)
    seg.start_calibration()
    while not seg.feed_background(np.clip(bg + rng.normal(0, 2, bg.shape), 0, 255).astype(np.uint8)):
        pass
    assert seg.segment(bg) is None  # latar kosong -> tidak ada objek
    frame = bg.copy()
    frame[200:300, 300:420] = (20, 90, 200)
    det = _settle(seg, frame)
    assert det is not None
    x, y, w, h = det.bbox
    assert abs(x - 300) <= 4 and abs(y - 200) <= 4 and abs(w - 120) <= 8 and abs(h - 100) <= 8
    crop, (_, _, side, side2) = seg.square_crop(frame, det)
    assert side == side2 and crop.shape[0] == crop.shape[1]
    stable = [seg.update_stability(seg.segment(frame)) for _ in range(seg.stable_needed + 1)]
    assert stable[-1] and not stable[0]


def test_classifier_and_gradcam():
    torch = pytest.importorskip("torch")
    from vision.classifier import WasteClassifier
    from vision.gradcam import gradcam
    clf = WasteClassifier(CFG)
    img = np.random.default_rng(1).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    pred = clf.predict_bgr(img)
    assert pred.probs.shape == (9,) and math.isclose(float(pred.probs.sum()), 1.0, rel_tol=1e-4)
    cam, idx = gradcam(clf.model, clf.preprocess_bgr(img))
    assert cam.shape == (7, 7) and 0 <= cam.min() and cam.max() <= 1 and 0 <= idx < 9
    assert torch.is_tensor(clf.preprocess_bgr(img))


def _settle(seg, frame, n=3):
    """Segmentasi beberapa frame identik (filter temporal butuh >=2 frame konsisten)."""
    det = None
    for _ in range(n):
        det = seg.segment(frame)
    return det


def _calibrated_segmenter(bg):
    seg = BackgroundSegmenter(CFG)
    seg.start_calibration()
    while not seg.feed_background(bg):
        pass
    return seg


def test_global_brightness_change_is_not_an_object():
    """Auto-exposure kamera menggeser kecerahan seluruh frame -> tidak boleh dianggap objek."""
    bg = np.full((480, 640, 3), 120, np.uint8)
    seg = _calibrated_segmenter(bg)
    brighter = np.full((480, 640, 3), 150, np.uint8)
    assert seg.segment(brighter) is None
    frame = brighter.copy()
    frame[200:300, 300:420] = (20, 90, 200)  # objek tetap terdeteksi setelah cahaya berubah
    assert _settle(seg, frame) is not None


def test_new_object_detection():
    bg = np.full((480, 640, 3), 120, np.uint8)
    seg = _calibrated_segmenter(bg)
    f1 = bg.copy(); f1[200:300, 150:250] = (30, 30, 30)
    f2 = bg.copy(); f2[200:300, 420:520] = (200, 90, 20)   # objek lain di posisi lain
    f3 = bg.copy(); f3[195:305, 148:252] = (30, 30, 30)   # objek sama, sedikit bergeser
    d1, d2, d3 = _settle(seg, f1), _settle(seg, f2), _settle(seg, f3)
    assert seg.is_new_object(d2, d1, f1.shape)
    assert not seg.is_new_object(d3, d1, f1.shape)


def test_bin_sum_decision():
    c2b = build_class_to_bin(CFG, CLASSES)
    probs = np.zeros(9)
    probs[CLASSES.index("Paper")], probs[CLASSES.index("Cardboard")] = 0.43, 0.32  # terbelah dalam KERTAS
    probs[CLASSES.index("Glass")] = 0.25
    assert decide_bin("Paper", 0.43, 0.6, c2b) == REJECT          # aturan lama menolak
    b, conf, bp = decide_bin_probs(probs, CLASSES, c2b, 0.6)
    assert b == "KERTAS" and math.isclose(conf, 0.75) and math.isclose(sum(bp.values()), 1.0)
    b, conf, _ = decide_bin_probs(np.full(9, 1 / 9), CLASSES, c2b, 0.6)  # tidak yakin -> REJECT
    assert b == REJECT and conf < 0.6


def test_masked_crop_replaces_background():
    bg = np.full((480, 640, 3), 120, np.uint8)
    seg = _calibrated_segmenter(bg)
    frame = bg.copy()
    frame[:] = (0, 255, 0)  # latar "meja" hijau mencolok (berbeda dari model latar -> uji hanya masking)
    seg2 = _calibrated_segmenter(frame.copy())
    frame[200:300, 300:420] = (20, 20, 200)
    det = _settle(seg2, frame)
    assert det is not None
    raw, rect = seg2.square_crop(frame, det)
    masked, rect2 = seg2.masked_crop(frame, det, "gray")
    assert rect == rect2 and masked.shape == raw.shape and masked.shape[0] == masked.shape[1]
    assert tuple(raw[0, 0]) == (0, 255, 0)
    assert np.allclose(masked[0, 0], (104, 116, 124), atol=2)       # pojok = latar -> abu netral
    c = masked.shape[0] // 2
    assert np.allclose(masked[c, c], (20, 20, 200), atol=2)         # pusat objek tetap
    assert seg2.masked_crop(frame, det, "blur")[0].shape == raw.shape


def test_classifier_tta():
    pytest.importorskip("torch")
    from vision.classifier import WasteClassifier
    clf = WasteClassifier(CFG)
    img = np.random.default_rng(2).integers(0, 255, (300, 260, 3), dtype=np.uint8)
    p1, p2 = clf.predict_bgr(img, tta=False), clf.predict_bgr(img, tta=True)
    for p in (p1, p2):
        assert p.probs.shape == (9,) and math.isclose(float(p.probs.sum()), 1.0, rel_tol=1e-4)
    # 4-view = 3-view + flip center-crop (TTA simetris proyek DL)
    from PIL import Image
    pil = Image.fromarray(img[..., ::-1].copy())
    b3, b4 = clf.tta_batch(pil, views=3), clf.tta_batch(pil, views=4)
    assert b3.shape[0] == 3 and b4.shape[0] == 4
    assert torch_allclose(b4[:3], b3) and torch_allclose(b4[3], b4[2].flip(-1))
    with pytest.raises(ValueError):
        clf.tta_batch(pil, views=5)


def torch_allclose(a, b) -> bool:
    return bool(np.allclose(a.numpy(), b.numpy(), atol=1e-6))


def test_webcam_head_modes(tmp_path):
    """objectness: 9 kelas identik dengan model asli + P(bukan sampah); full: 9 kelas dari kepala baru."""
    torch = pytest.importorskip("torch")
    import copy
    from vision.classifier import WasteClassifier, aggregate_votes
    cfg = copy.deepcopy(CFG)
    cfg["classifier"]["webcam_head"] = None
    clf = WasteClassifier(cfg)
    lin = clf.model.network.classifier[-1]
    w = torch.cat([lin.weight.detach(), torch.zeros(1, lin.weight.shape[1])])
    b = torch.cat([lin.bias.detach(), torch.tensor([5.0])])  # kepala uji: condong ke BUKAN_SAMPAH
    path = tmp_path / "head.pt"
    torch.save({"weight": w, "bias": b, "classes": list(CLASSES) + ["BUKAN_SAMPAH"]}, path)
    img = np.random.default_rng(3).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    base = clf.predict_bgr(img, tta=True)
    assert base.p_nonwaste == 0.0
    clf.load_head(path, "objectness")
    p = clf.predict_bgr(img, tta=True)
    assert np.allclose(p.probs, base.probs, atol=1e-5) and 0.5 < p.p_nonwaste <= 1.0
    clf.load_head(path, "full")
    pf = clf.predict_bgr(img, tta=False)
    assert math.isclose(float(pf.probs.sum()), 1.0, rel_tol=1e-4)
    agg, _ = aggregate_votes([p, p])
    assert math.isclose(agg.p_nonwaste, p.p_nonwaste, rel_tol=1e-6)
    with pytest.raises(ValueError):
        clf.load_head(path, "salah")


def test_simulator_gripper_and_thumb_render():
    sim = SorterSim(CFG, bin_names(CFG))
    thumb = np.full((48, 48, 3), 200, np.uint8)
    sim.submit(SortTask((300, 120), "PLASTIK", "Plastic", 0.9, thumb))
    seen, grips = set(), []
    for _ in range(2000):
        sim.step()
        seen.add(sim.state)
        grips.append(sim.grip)
        assert sim.render().shape == (480, 600, 3)
        if not sim.busy:
            break
    assert {"TO_PICK", "GRIP", "TO_PLACE", "RELEASE", "TO_HOME"} <= seen
    assert min(grips) < 0.5 and grips[-1] == 1.0 and sim.counts["PLASTIK"] == 1


# ---- Segmentasi enhanced: kasus sulit ------------------------------------
def _noisy(img, rng, sigma=2.0):
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def _box_iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def _calibrated_noisy(bg, rng):
    seg = BackgroundSegmenter(CFG)
    seg.start_calibration()
    while not seg.feed_background(_noisy(bg, rng)):
        pass
    return seg


def test_color_object_with_same_brightness_detected_whole():
    """Objek berwarna dengan kecerahan ~sama dengan latar (gagal pada keabuan) tetap tersegmentasi utuh."""
    rng = np.random.default_rng(3)
    bg = np.full((480, 640, 3), 128, np.uint8)
    seg = _calibrated_noisy(bg, rng)
    frame = bg.copy()
    frame[180:300, 260:400] = (70, 150, 135)  # gray ~ 132 (selisih keabuan < min_diff)
    det = None
    for _ in range(3):
        det = seg.segment(_noisy(frame, rng))
    assert det is not None and _box_iou(det.bbox, (260, 180, 140, 120)) > 0.85


def test_fragmented_object_is_merged():
    """Objek dengan bagian tengah mirip latar (mis. plastik bening) digabung menjadi satu bbox."""
    rng = np.random.default_rng(4)
    bg = np.full((480, 640, 3), 120, np.uint8)
    seg = _calibrated_noisy(bg, rng)
    frame = bg.copy()
    frame[200:300, 250:310] = (30, 40, 200)
    frame[200:300, 322:380] = (30, 40, 200)  # celah 12 px berwarna latar
    det = None
    for _ in range(3):
        det = seg.segment(_noisy(frame, rng))
    assert det is not None and _box_iou(det.bbox, (250, 200, 130, 100)) > 0.85


def test_single_frame_flicker_rejected():
    """Pantulan/kedip cahaya yang hanya muncul 1 frame tidak dianggap objek."""
    rng = np.random.default_rng(5)
    bg = np.full((480, 640, 3), 110, np.uint8)
    seg = _calibrated_noisy(bg, rng)
    for _ in range(3):
        assert seg.segment(_noisy(bg, rng)) is None
    flash = bg.copy()
    flash[150:230, 300:400] = 250
    assert seg.segment(_noisy(flash, rng)) is None
    assert seg.segment(_noisy(bg, rng)) is None


def test_stationary_object_does_not_shrink_or_leave_ghost():
    """Objek diam lama: mask tidak menyusut (tidak terserap latar) dan tidak ada ghost saat diangkat."""
    rng = np.random.default_rng(6)
    bg = np.full((480, 640, 3), 130, np.uint8)
    seg = _calibrated_noisy(bg, rng)
    frame = bg.copy()
    frame[200:300, 280:380] = (40, 40, 40)
    frame[200:300, 380:420] = (118, 118, 118)  # tepi lemah (selisih kecil) yang menempel objek
    areas = []
    for _ in range(150):
        det = seg.segment(_noisy(frame, rng))
        assert det is not None
        areas.append(det.area)
    assert areas[-1] >= 0.95 * areas[2]
    after = [seg.segment(_noisy(bg, rng)) for _ in range(10)]
    assert all(d is None for d in after)


def test_legacy_method_still_available():
    cfg = {**CFG, "segmentation": {**CFG["segmentation"], "method": "legacy"}}
    seg = BackgroundSegmenter(cfg)
    bg = np.full((480, 640, 3), 140, np.uint8)
    seg.start_calibration()
    while not seg.feed_background(bg):
        pass
    frame = bg.copy()
    frame[200:300, 300:420] = (20, 90, 200)
    det = seg.segment(frame)
    assert det is not None and det.mask is not None
    assert seg.masked_crop(frame, det)[0].shape[0] > 0


# ---- kesesuaian dengan proyek DL + voting + crop (2026-11-29) --------------------
from vision.classifier import (CLASS_NAMES, Prediction, VoteCollector, aggregate_votes,  # noqa: E402
                               gray_world, sharpness)


def _pred(probs):
    p = np.asarray(probs, np.float32)
    return Prediction(CLASS_NAMES[int(p.argmax())], int(p.argmax()), float(p.max()), p)


def test_vote_label_is_argmax_of_mean():
    """Mayoritas hitungan (Paper 3x tipis) kalah oleh rata-rata softmax (Cardboard): label = argmax rata-rata."""
    paper, card = CLASS_NAMES.index("Paper"), CLASS_NAMES.index("Cardboard")
    weak = np.full(9, 0.05); weak[paper], weak[card] = 0.36, 0.29
    strong = np.full(9, 0.01); strong[card] = 0.92
    pred, agree = aggregate_votes([_pred(weak)] * 3 + [_pred(strong)] * 2)
    assert pred.label == "Cardboard" and pred.index == int(pred.probs.argmax())
    assert math.isclose(pred.confidence, float(pred.probs.max())) and agree == 2


def test_vote_collector_skips_blurred_frames():
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 255, (120, 120, 3), np.uint8)
    blur = cv2.GaussianBlur(sharp, (0, 0), 4)
    assert sharpness(blur) < 0.5 * sharpness(sharp)
    vc = VoteCollector(3, rel=0.5, max_skips=3)
    assert not vc.add(sharp) and not vc.add(blur) and len(vc) == 1  # buram dilewati
    assert not vc.add(sharp) and vc.add(sharp) and vc.skipped_total == 1
    vc2 = VoteCollector(2, rel=0.5, max_skips=2)  # tidak macet: setelah max_skips frame tetap diterima
    vc2.add(sharp)
    for _ in range(2):
        vc2.add(blur)
    assert vc2.add(blur) and len(vc2) == 2
    off = VoteCollector(2, rel=0.0)
    assert not off.add(blur) and off.add(blur)


def test_gray_world_removes_color_cast():
    rng = np.random.default_rng(1)
    img = rng.integers(60, 200, (64, 64, 3)).astype(np.uint8)
    cast = np.clip(img * np.array([1.2, 1.0, 0.8]), 0, 255).astype(np.uint8)
    m = gray_world(cast).reshape(-1, 3).mean(0)
    assert np.ptp(m) < 2.0
    assert np.array_equal(gray_world(cast, strength=0.0), cast)


def test_masked_crop_realwaste_fill():
    seg = BackgroundSegmenter(CFG)
    frame = np.full((480, 640, 3), 90, np.uint8)
    seg.start_calibration()
    while not seg.feed_background(frame):
        pass
    obj = frame.copy()
    cv2.circle(obj, (320, 260), 70, (30, 60, 200), -1)
    det = _settle(seg, obj)
    crop = seg.masked_crop(obj, det, "realwaste")[0]
    corner = crop[:10, :10].reshape(-1, 3).mean(0)
    assert np.allclose(corner, (181, 175, 170), atol=12)  # latar beton terang, bukan meja gelap
    c = crop.shape[0] // 2
    assert np.allclose(crop[c, c], (30, 60, 200), atol=8)  # objek utuh


def test_preprocessing_identical_to_dl_validation():
    """Transform aplikasi == transform validasi repo DL (resize 224 bilinear + normalisasi ImageNet)."""
    from src.transforms import get_transforms
    from PIL import Image
    ckpt = Path(CFG["checkpoint"])
    if not ckpt.exists():
        pytest.skip("checkpoint DL tidak tersedia")
    from vision.classifier import WasteClassifier
    clf = WasteClassifier(CFG)
    ref = get_transforms("mobilenet_v3_small", split="val", augment=False, image_size=(224, 224))
    img = Image.fromarray(np.random.default_rng(2).integers(0, 255, (300, 260, 3), np.uint8))
    assert np.allclose(clf.preprocess_pil(img)[0].numpy(), ref(img).numpy())
    assert int(clf.ckpt["image_size"]) == 224 and clf.image_size == (224, 224)
    bad = {**CFG, "image_size": 128}
    with pytest.raises(ValueError):
        WasteClassifier(bad)


def _fake_session(tmp_path):
    from vision.detection_log import DetectionLogger
    log = DetectionLogger(tmp_path, CLASSES, meta={"uji": True}, stamp="sesi1")
    crop = np.full((64, 64, 3), 120, np.uint8)
    c2b = build_class_to_bin(CFG, CLASSES)
    ids = []
    # (probs argmax kelas, label manusia)
    for cls, lab in [("Glass", "Plastic"), ("Plastic", "Plastic"), ("Paper", None), ("Metal", "BUKAN_SAMPAH")]:
        p = np.full(9, 0.02)
        p[CLASSES.index(cls)] = 0.84
        b, conf, bp = decide_bin_probs(p, CLASSES, c2b, 0.61)
        ids.append(log.log(source="webcam", probs=p, bin_name=b, bin_conf=conf, bin_probs=bp, agree=5,
                           vote_crops=[crop] * 5, raw_crop=crop, frame=np.zeros((48, 64, 3), np.uint8),
                           mask=np.zeros((48, 64), np.uint8), bbox=(1, 2, 3, 4), latency_ms=50))
        if lab:
            log.label("Metal")  # dikoreksi kemudian -> entri terakhir berlaku
            log.label(lab)
    log.close()
    return tmp_path / "sesi1", ids, c2b


def test_detection_log_roundtrip(tmp_path):
    from vision.detection_log import load_records
    sess, ids, _ = _fake_session(tmp_path)
    recs = load_records([tmp_path])
    assert [r["id"] for r in recs] == ids
    assert [r["label"] for r in recs] == ["Plastic", "Plastic", None, "BUKAN_SAMPAH"]
    r0 = recs[0]
    assert r0["prediksi"] == "Glass" and len(r0["file"]["votes"]) == 5
    for k in ("raw", "masked", "frame", "mask"):
        assert (sess / "img" / r0["file"][k]).exists()
    assert abs(sum(r0["probs"].values()) - 1.0) < 1e-3


def test_detection_summary_and_export(tmp_path):
    from vision.detection_log import load_records, summarize
    from eval.detection_review import export
    sess, _, c2b = _fake_session(tmp_path / "log")
    s = summarize(load_records([sess]), CLASSES, c2b, target_per_class=3)
    assert s["n_deteksi"] == 4 and s["n_berlabel"] == 3 and s["n_deteksi_palsu"] == 1
    assert s["akurasi_kelas"] == 0.5 and s["akurasi_bin_tanpa_reject"] == 0.5
    assert s["kebingungan_teratas"][0] == {"label": "Plastic", "prediksi": "Glass", "n": 1}
    assert s["kekurangan_data_per_kelas"]["Plastic"] == 1
    export(load_records([sess]), "class", tmp_path / "ds", c2b)
    assert len(list((tmp_path / "ds" / "Plastic").glob("*.png"))) == 10  # 2 deteksi x 5 crop voting
    export(load_records([sess]), "bin", tmp_path / "bin", c2b)
    assert len(list((tmp_path / "bin" / "PLASTIK").glob("*_raw.png"))) == 2


def test_priority_reasons():
    from vision.detection_log import priority_reasons
    p = np.array([0.4, 0.35] + [0.25 / 7] * 7)
    assert priority_reasons(p, "REJECT", 3, 5) == ["reject", "margin_kecil", "voting_tidak_bulat"]
    assert priority_reasons(np.array([0.9, 0.05, 0.05]), "KERTAS", 5, 5) == []
