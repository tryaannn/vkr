# Sistem Pemilah Sampah Otomatis — Proyek Akhir Visi Komputer dan Robotika

Lanjutan proyek Deep Learning (`../../proyek-deep-learning/repo`). Model **EXP-10 MobileNetV3-Small 224
2-stage fine-tune** dipakai ulang langsung dari checkpoint; kode model & transformasi diimpor dari repo DL
(repo DL tidak diubah). TTA 4 view = konfigurasi model final proyek DL (`results/progress5/candidate_model_lock.json`);
jumlah view diatur `classifier.tta_views` (3 | 4) di `config.yaml`.

Hasil utama (`outputs/eval/`):

| Data | Konfigurasi | Akurasi kelas | F1 macro | Cakupan (tidak REJECT) | Akurasi bin diterima | Salah bin |
| --- | --- | --- | --- | --- | --- | --- |
| Validation 713 (`model_ab.json`) | EXP-10 TTA 3 view, τ 0,61 | 0,788 | 0,798 | 0,832 | 0,907 | – |
| Validation 713 (`model_ab.json`) | **EXP-10 TTA 4 view, τ 0,61** | 0,792 | 0,804 | 0,825 | 0,908 | – |
| Test 712 (`test_decision_final_3view.json`) | EXP-10 TTA 3 view | 0,792 | – | 0,827 | 0,905 | 7,9% |
| Test 712 (`test_decision_final.json`) | **EXP-10 TTA 4 view** | 0,796 | 0,804 | 0,831 | 0,910 | 7,4% |

EXP-12/EXP-14 (DL Progres 5) lebih rendah cakupannya di validation (0,78 / 0,74) → tidak dipakai.
Test split sudah dipakai 3 kali (evaluasi awal, konfirmasi 3 view, konfirmasi 4 view); tidak ada parameter yang dipilih di test.
`pipeline_benchmark.json` (benchmark mirip webcam) masih diukur dengan 3 view.

```
Webcam -> segmentasi (median background Lab, selisih warna, Otsu + histeresis, morfologi, gabung komponen, filter temporal) -> pemicu stabil + crop persegi
       -> masking latar (di luar kontur -> abu netral)
       -> MobileNetV3 + TTA 4 view (asli, flip, center-crop 85%, flip center-crop) + voting 5 frame + Grad-CAM
       -> P(bin) = jumlah P(kelas) per bin; P(bin) < 0,61 -> REJECT (dipilih di validation)
       -> bin (ORGANIK, KERTAS, PLASTIK, LOGAM_KACA, RESIDU, REJECT)
       -> lengan 2-DOF simulasi: IK analitik + trajektori kubik + state machine pick-and-place
```

## Instalasi (Windows, PowerShell)

```powershell
cd proyek-akhir-vkr\sistem-pemilah
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Menjalankan

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -q tests                       # uji unit sintetis
& $py -m eval.evaluate_test                    # evaluasi final test set (sekali) + figur -> outputs/eval
& $py app.py                                   # webcam real-time
& $py app.py --record outputs\demo.mp4         # webcam + rekam video demo
& $py app.py --source folder --path ..\..\proyek-deep-learning\dataset\realwaste-main\RealWaste --limit 30
& $py -m eval.tune_decision                    # pilih aturan keputusan + ambang di VALIDATION -> val_decision.json
& $py -m eval.tune_decision --final-test       # konfirmasi aturan terkunci di test (sudah dijalankan: 3 view lalu 4 view; JANGAN diulang)
& $py -m eval.model_ab --skip-pipeline         # A/B checkpoint EXP-10/12/14 x TTA 1/3/4 view di VALIDATION -> model_ab.json (~15 menit)
& $py app.py --save-crops                      # webcam + simpan crop mentah & ber-mask -> outputs\crops\<stamp>
& $py -m eval.tune_decision --crops outputs\crops\<stamp>   # A/B mentah vs mask x TTA (subfolder nama bin = label)
& $py -m eval.seg_benchmark                    # benchmark segmentasi legacy vs enhanced (sintetis, split validation) -> segmentation_v2.json
& $py app.py --save-seg                        # simpan latar+frame+mask tiap pemilahan -> outputs\seg_debug\<stamp> (diproses ulang oleh seg_benchmark)
& $py app.py --seg-method legacy               # A/B: jalankan segmentasi versi awal
& $py app.py --no-tta --no-mask                # matikan perbaikan (pembanding)
& $py -m eval.check_dl_parity                  # bukti paritas VKR == proyek DL pada validation -> dl_parity.json (~20 s)
& $py -m eval.pipeline_benchmark --n 200       # benchmark end-to-end mirip webcam (validation, set A seleksi / B konfirmasi, ~45 menit)
& $py -m eval.detection_review                # review + label deteksi nyata (prioritas/ragu dulu) -> labels.csv sesi
& $py -m eval.detection_review --summary      # ringkasan deteksi nyata (REJECT, akurasi berlabel, sapuan ambang) -> ringkasan.json
& $py -m eval.detection_review --export class --out outputs\dataset_webcam   # dataset ImageFolder untuk fine-tune
& $py -m eval.detection_review --export bin --out outputs\crops\nyata        # lalu: tune_decision --crops outputs\crops\nyata
& $py -m eval.finetune_webcam                  # latih kepala webcam (9 kelas + BUKAN_SAMPAH) dari deteksi berlabel, LOSO -> finetune_webcam.json, models\webcam_head.pt
& $py app.py --head-mode full                  # A/B kepala webcam: off | objectness (default, filter bukan sampah) | full (juga ganti 9 kelas)
& $py app.py --no-mask --pad-ratio 0.20        # crop longgar tanpa masking (objek bening)
& $py report\build_report.py                   # draft laporan -> outputs\Laporan_VKR_KelompokART.docx
& $py report\build_slides.py                   # slide presentasi (18) -> outputs\Presentasi_VKR_KelompokART.pptx
```

Tombol aplikasi: `q` keluar, `b` kalibrasi ulang latar (kosongkan area dulu), `n` objek berikutnya (lepas kunci), `spasi` pemicu manual,
`r` rekam on/off, `s` snapshot (simpan sebagai `outputs/screenshot_app.png` agar masuk laporan), `m` tampilan debug segmentasi.

## Log deteksi nyata (untuk perbaikan model)

Mode webcam/video otomatis menyimpan setiap pemilahan ke `outputs/deteksi_nyata/<stamp>/` (matikan: `--no-detlog`):
`detections.jsonl` (prediksi, 9 probabilitas, P(bin), voting, tanda `prioritas`; konfigurasi sesi di `sesi.json`),
`img/` (crop voting = masukan model, crop mentah, frame penuh, mask objek), dan `labels.csv` (label manusia).

Label langsung di aplikasi untuk deteksi terakhir: `1`-`9` kelas sebenarnya (1 Cardboard, 2 Food Organics, 3 Glass,
4 Metal, 5 Miscellaneous Trash, 6 Paper, 7 Plastic, 8 Textile Trash, 9 Vegetation), `y` prediksi benar, `0` bukan sampah
(deteksi palsu), `u` hapus label. Atau label belakangan dengan `eval.detection_review` (deteksi REJECT/ragu didahulukan).
Data berlabel dipakai untuk: (1) mengukur akurasi nyata + menimbang ulang ambang REJECT (`--summary`),
(2) A/B konfigurasi crop (`--export bin`), (3) fine-tune (`--export class`; bagi train/val per kolom `grup`,
karena crop voting satu deteksi hampir identik), (4) `eval.finetune_webcam`: kepala Linear 1024→10 di atas backbone
EXP-10 beku (repo DL tidak diubah). Deteksi dengan P(BUKAN_SAMPAH) ≥ `nonwaste_threshold` ditandai `ABAIKAN`
(robot tidak bergerak, tetap dicatat). Setelah menambah label baru, jalankan ulang `eval.finetune_webcam`.
Jangan dicampur ke test split RealWaste.

## Prosedur demo webcam

1. Letakkan webcam menghadap ke bawah/serong ke meja berlatar polos (kertas karton putih/abu ideal), cahaya stabil.
2. Jalankan `app.py`, biarkan area kosong selama kalibrasi (~1–2 detik).
3. Letakkan satu objek sampah di dalam kotak ROI, lepaskan tangan. Setelah status `STABIL`, sistem
   mengklasifikasikan, menampilkan Grad-CAM, dan lengan simulasi memindahkan objek ke bin.
4. Angkat objek dari area sebelum objek berikutnya (status `TERKUNCI` hilang).
5. Catat hasil ke `outputs/uji_fungsional.csv` (kolom `objek,kelompok_bin,prediksi,bin_sistem,benar`), lalu bangun ulang laporan.

## Struktur

| Lokasi | Isi |
| --- | --- |
| `config.yaml` | path checkpoint/dataset, ambang, parameter segmentasi, pemetaan bin, geometri lengan |
| `vision/` | akuisisi, segmentasi, klasifikasi (reuse repo DL), Grad-CAM |
| `robot/` | pemetaan bin, kinematika 2-DOF, simulator + state machine |
| `app.py` | aplikasi integrasi real-time |
| `eval/evaluate_test.py` | evaluasi test set, level bin, trade-off ambang, Grad-CAM, latensi |
| `eval/tune_decision.py` | pemilihan aturan bin-sum/TTA di validation, konfirmasi test, A/B crop webcam |
| `eval/model_ab.py` | perbandingan checkpoint DL & jumlah view TTA (validation; tahap pipeline opsional) |
| `eval/seg_benchmark.py` | benchmark segmentasi legacy vs enhanced (sintetis, tanpa test split) + proses ulang frame webcam tersimpan |
| `report/build_report.py` | pembangun laporan .docx sesuai format dosen |
| `outputs/` | metrik, figur, log CSV, video, laporan |
