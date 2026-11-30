"""Bangun Laporan Progres Proyek Akhir VKR (.docx + .pdf) untuk dosen/asisten.

Angka dibaca dari outputs/eval/*.json dan outputs/deteksi_nyata/ringkasan*.json; berkas yang
belum ada ditulis "belum tersedia". Helper format diambil dari build_report.py (tidak diubah).
Jalankan dari folder sistem-pemilah:  python report/build_progress.py [--no-pdf]
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "report"))

import matplotlib.pyplot as plt  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.text.paragraph import Paragraph  # noqa: E402
from docx.shared import Cm, Pt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import re  # noqa: E402

import build_report  # noqa: E402
from build_report import (ANGGOTA, CFG, EVAL, FIG, OUTPUT_DIR, add_page_numbers, add_runs,  # noqa: E402
                          figure, num, para, pct, setup, table)

# Istilah asing tambahan khusus dokumen progres (petunjuk III.i: bahasa Inggris dicetak miring).
# add_runs membaca build_report._ITALIC_RE saat dipanggil, jadi cukup diperluas di sini.
EXTRA_ITALIC = ["end-to-end", "benchmark", "crop", "objectness", "enhanced", "full", "review", "screenshot",
                "unit test", "masking", "default", "Cardboard", "Plastic", "Glass", "Metal", "Food Organics",
                "Textile", "Vegetation", "Paper", "gripper", "mask", "Pipeline"]
_terms = build_report.ITALIC_TERMS + EXTRA_ITALIC
build_report._ITALIC_RE = re.compile(
    r"(\b(?:" + "|".join(sorted((re.escape(t) for t in _terms), key=len, reverse=True)) + r")\b)", re.IGNORECASE)

TANGGAL = date(2026, 11, 30)
DEADLINE = "4 Desember 2026"
SEMESTER = "Ganjil 2026/2027"
DEMO = "presentasi dan demonstrasi sistem melalui video (30 menit/kelompok, sesuai petunjuk)"
TRY, AAR, RIZKI = "Try", "Aar", "Rizki"  # nama panggilan untuk kolom PIC
OUT_DOCX = HERE / "report" / f"Progres_VKR_KelompokART_{TANGGAL:%Y%m%d}.docx"
DETLOG = OUTPUT_DIR / "deteksi_nyata"
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September",
         "Oktober", "November", "Desember"]
NA = "belum tersedia"


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def g(d: dict | None, *keys, fmt=pct) -> str:
    """Ambil nilai bersarang dan format; kembalikan NA bila tidak ada."""
    for k in keys:
        if not isinstance(d, (dict, list)):
            return NA
        try:
            d = d[k]
        except (KeyError, IndexError, TypeError):
            return NA
    return NA if d is None else fmt(d)


def fig_pipeline(path: Path) -> None:
    """Diagram pipeline versi terkini (segmentasi enhanced, filter objectness, soft voting)."""
    fig, ax = plt.subplots(figsize=(13, 3.4), dpi=200)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    blocks = [
        ("Akuisisi\nwebcam", "#DCEBFA"),
        ("Segmentasi\nenhanced: beda Lab,\nOtsu+histeresis,\nvoting temporal", "#DCEBFA"),
        ("Crop + masking\nlatar (warna\nRealWaste)", "#DCEBFA"),
        ("Klasifikasi\nMobileNetV3-S\nEXP-10 + TTA", "#FDE9C9"),
        ("Filter objectness\n(kepala webcam,\nP(bukan sampah))", "#FDE9C9"),
        ("Soft voting 5 frame\n+ jumlah prob. per bin\n(ambang 0,61)", "#FDE9C9"),
        ("Simulasi lengan\n2-DOF: IK, trajektori\nkubik, state machine", "#DFF2DC"),
    ]
    w, gap = 1.6, 0.25
    for i, (t, col) in enumerate(blocks):
        x = 0.15 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.9), w, 1.7, boxstyle="round,pad=0.05", fc=col, ec="#333", lw=1))
        ax.text(x + w / 2, 1.75, t, ha="center", va="center", fontsize=8)
        if i:
            ax.add_patch(FancyArrowPatch((x - gap, 1.75), (x - 0.02, 1.75), arrowstyle="-|>", mutation_scale=12))
    ax.text(2.9, 3.0, "Visi Komputer", fontsize=10, weight="bold", ha="center")
    ax.text(8.6, 3.0, "Klasifikasi & Keputusan", fontsize=10, weight="bold", ha="center")
    ax.text(12.0, 3.0, "Robotika", fontsize=10, weight="bold", ha="center")
    ax.text(6.5, 0.4, "Setiap deteksi dicatat (crop, probabilitas, frame) ke outputs/deteksi_nyata/ untuk "
            "pelabelan dan perbaikan model", ha="center", fontsize=8, style="italic")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def keep_tables_together(doc) -> None:
    """Caption + baris tabel tidak terpisah halaman (header tidak tertinggal sendirian)."""
    for t in doc.tables:
        prev = t._tbl.getprevious()
        if prev is not None and prev.tag.endswith("}p"):
            Paragraph(prev, t._parent).paragraph_format.keep_with_next = True
        for row in t.rows[:-1]:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True


def heading(doc, text: str, level: int = 1):
    h = doc.add_heading("", level=level)
    add_runs(h, text, bold=True)  # istilah asing di judul juga dicetak miring
    return h


def build() -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_pipeline(FIG / "pipeline_progres.png")

    tm = load(EVAL / "test_metrics.json")
    td = load(EVAL / "test_decision_final.json")
    par = load(EVAL / "dl_parity.json")
    seg = load(EVAL / "segmentation_v2.json")
    pb = load(EVAL / "pipeline_benchmark.json")
    lat = load(EVAL / "latency_tta.json")
    ft = load(EVAL / "finetune_webcam.json")
    rk = load(DETLOG / "ringkasan.json")
    rk_full = load(DETLOG / "ringkasan_133458_full.json")
    n_sesi = len([p for p in DETLOG.glob("2*") if p.is_dir()]) if DETLOG.exists() else 0
    thr = CFG["classifier"].get("bin_threshold", 0.61)
    nw_thr = CFG["classifier"].get("nonwaste_threshold", 0.7)
    head_mode = CFG["classifier"].get("webcam_head_mode", "objectness")
    ms = lambda x: num(x, 1) + " ms"  # noqa: E731
    f3 = lambda x: num(x, 3)  # noqa: E731

    doc = Document()
    setup(doc)
    add_page_numbers(doc.sections[0])

    # ---------------- Identitas
    logo = HERE / "report" / "logo_unsil.png"
    if logo.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(logo), width=Cm(2.5))
    for t, sz in (("LAPORAN PROGRES PROYEK AKHIR", 14), ("VISI KOMPUTER DAN ROBOTIKA", 13)):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(t)
        r.bold, r.font.size = True, Pt(sz)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Sistem Pemilah Sampah Otomatis Berbasis Segmentasi Citra, MobileNetV3-Small, "
                  "dan Simulasi Lengan Robot 2-DOF")
    r.italic, r.font.size = True, Pt(12)
    t = doc.add_table(rows=0, cols=2)
    t.style = "Table Grid"
    info = [("Kelompok", "ART"),
            ("Anggota", "\n".join(f"{n} ({npm})" for n, npm in ANGGOTA)),
            ("Program studi", "Informatika, Fakultas Teknik, Universitas Siliwangi"),
            ("Semester", SEMESTER),
            ("Tanggal progres", f"{TANGGAL.day} {BULAN[TANGGAL.month - 1]} {TANGGAL.year}"),
            ("Tenggat", f"{DEADLINE}: laporan akhir serta {DEMO}")]
    for k, v in info:
        c = t.add_row().cells
        c[0].text, c[1].text = k, v
        c[0].paragraphs[0].runs[0].bold = True
        c[0].width, c[1].width = Cm(4), Cm(11)
        for cell in c:
            for pp in cell.paragraphs:
                pp.paragraph_format.first_line_indent = Cm(0)
                pp.paragraph_format.space_after = Pt(0)
                for rr in pp.runs:
                    rr.font.size = Pt(11)
    doc.add_paragraph()

    # ---------------- 1. Ringkasan
    heading(doc, "1. Ringkasan")
    para(doc, (
        "Proyek ini membangun sistem pemilah sampah yang menggabungkan visi komputer dan robotika: objek di depan "
        "webcam disegmentasi, diklasifikasikan ke sembilan kelas RealWaste memakai model MobileNetV3-Small terbaik "
        "dari proyek Deep Learning (EXP-10), dipetakan ke lima bin (ORGANIK, KERTAS, PLASTIK, LOGAM_KACA, RESIDU) "
        "atau REJECT, lalu dipindahkan oleh simulasi lengan robot planar 2-DOF. Per tanggal laporan ini, seluruh "
        "modul inti sudah berjalan end-to-end dan terevaluasi pada test set "
        f"(akurasi kelas {g(tm, 'class_metrics', 'accuracy')}, akurasi bin pada objek diterima "
        f"{g(td, 'bin_accuracy_on_accepted')}). Kendala utama yang sedang ditangani adalah domain shift dari "
        "citra RealWaste ke citra webcam nyata, yang menurunkan akurasi pada kondisi riil. Sisa pekerjaan berfokus "
        f"pada pengumpulan data webcam, finalisasi laporan, serta persiapan presentasi dan video demonstrasi "
        f"sebelum {DEADLINE}."))

    # ---------------- 2. Arsitektur
    heading(doc, "2. Arsitektur Sistem Saat Ini")
    figure(doc, FIG / "pipeline_progres.png", "Pipeline sistem pemilah sampah (kondisi per 30 November 2026).", 15.5)

    # ---------------- 3. Status per modul
    heading(doc, "3. Status Pekerjaan per Modul")
    para(doc, "Keterangan status: ✔ selesai dan terverifikasi; ◐ berjalan / perlu verifikasi lanjutan; "
              "✘ belum dikerjakan.", indent=False).paragraph_format.keep_with_next = True
    rows = [
        ["Segmentasi objek", "Metode enhanced (beda warna Lab, Otsu + histeresis, penggabungan fragmen, "
         "voting temporal 3 frame, adaptasi latar); metode lama tetap tersedia untuk perbandingan",
         "✔", f"IoU mask {g(seg, 'overall', 'legacy', 'mask_iou_f10', fmt=f3)} → "
         f"{g(seg, 'overall', 'enhanced', 'mask_iou_f10', fmt=f3)} (uji sintetis)"],
        ["Klasifikasi CNN", "MobileNetV3-Small EXP-10 dari proyek DL, TTA, masking latar",
         "✔", f"Paritas dengan proyek DL: {g(par, 'confusion_cells_moved', fmt=lambda x: f'{x} citra berbeda')}"],
        ["Keputusan bin", f"Penjumlahan probabilitas per bin, ambang {num(thr, 2)} dipilih di data validasi; "
         "soft voting 5 frame", "✔", "Aturan dikunci dari validasi, test hanya untuk konfirmasi"],
        ["Simulasi robot", "Lengan planar 2-DOF: IK analitik, trajektori kubik joint space, state machine "
         "pick-and-place, animasi gripper", "✔", "Terintegrasi di aplikasi"],
        ["Log deteksi nyata", "Setiap deteksi webcam disimpan (crop, probabilitas, frame); alat review dan "
         "pelabelan", "✔", f"{n_sesi} sesi webcam, {g(rk, 'n_deteksi', fmt=str)} deteksi berlabel (4 sesi awal)"],
        ["Penyesuaian webcam", f"Kepala klasifikasi tambahan (10 kelas = 9 + BUKAN_SAMPAH) di atas fitur EXP-10; "
         f"mode aktif: {head_mode}", "◐", "Data webcam masih kurang (lihat Bagian 5)"],
        ["Evaluasi", "Test set (sekali pakai), paritas DL, benchmark segmentasi, benchmark end-to-end, "
         "latensi", "✔", "27 unit test (pytest) lulus"],
        ["Laporan akhir", "Laporan .docx dibangun otomatis dari hasil JSON", "◐",
         "Perlu bagian hasil webcam, tabel uji fungsional, screenshot, identitas semester"],
        ["Video demonstrasi", "Rekaman demonstrasi sistem untuk presentasi UAS", "✘",
         "Dijadwalkan setelah data webcam & laporan final"],
    ]
    table(doc, ["Modul", "Lingkup", "Status", "Catatan"], rows, "Status pekerjaan per modul.",
          [3.0, 6.5, 1.3, 4.7], size=9)

    # ---------------- 4. Hasil
    heading(doc, "4. Hasil Sementara")
    heading(doc, "4.1 Klasifikasi dan keputusan bin (test set RealWaste)", 2)
    rows = [
        ["Jumlah citra test", g(tm, "n_test", fmt=str)],
        ["Akurasi 9 kelas", g(tm, "class_metrics", "accuracy")],
        ["F1 macro 9 kelas", g(tm, "class_metrics", "macro_f1", fmt=f3)],
        ["Akurasi bin (tanpa REJECT)", g(td, "bin_accuracy_no_reject")],
        [f"Cakupan (objek diterima, ambang {num(thr, 2)})", g(td, "coverage_accepted")],
        ["Akurasi bin pada objek diterima", g(td, "bin_accuracy_on_accepted")],
        ["Salah bin (setelah REJECT)", g(td, "wrong_bin_rate_with_reject")],
        ["Latensi klasifikasi CPU (tanpa / dengan TTA)",
         f"{g(lat, 'single', fmt=ms)} / {g(lat, 'tta', fmt=ms)}"],
        ["Paritas dengan proyek DL (validasi)",
         f"akurasi {g(par, 'vkr', 'accuracy')} vs {g(par, 'dl', 'accuracy')}"],
    ]
    table(doc, ["Metrik", "Nilai"], rows, "Metrik utama klasifikasi dan keputusan bin.", [9.0, 6.0])
    figure(doc, EVAL / "fig_test_confusion_bin.png", "Confusion matrix level bin pada test set.", 10.5)
    figure(doc, EVAL / "fig_gradcam_examples.png", "Contoh Grad-CAM: area citra yang menjadi dasar prediksi model.", 14.5)

    heading(doc, "4.2 Segmentasi", 2)
    L, E = (seg or {}).get("overall", {}).get("legacy"), (seg or {}).get("overall", {}).get("enhanced")
    rows = [
        ["IoU mask", g(L, "mask_iou_f10", fmt=f3), g(E, "mask_iou_f10", fmt=f3)],
        ["Deteksi palsu (frame kosong)", g(L, "false_positive_rate_empty"), g(E, "false_positive_rate_empty")],
        ["Objek terlewat", g(L, "missed_rate_object_present"), g(E, "missed_rate_object_present")],
        ["Waktu per frame", g(L, "ms", fmt=ms), g(E, "ms", fmt=ms)],
    ]
    table(doc, ["Metrik", "Metode lama", "Metode enhanced"], rows,
          f"Benchmark segmentasi sintetis ({g(L, 'n_scenes', fmt=str)} adegan, tekstur dari split validasi).",
          [6.0, 4.5, 4.5])
    figure(doc, EVAL / "fig_segmentation_compare.png", "Perbandingan segmentasi metode lama dan enhanced.", 13.0)

    heading(doc, "4.3 Pengujian end-to-end dan webcam nyata", 2)
    sB0 = (pb or {}).get("set_B", {}).get("varian", {}).get("saat_ini")
    sB1 = (pb or {}).get("set_B", {}).get("varian", {}).get("gabungan")
    loso_a = (ft or {}).get("gabungan_loso", {}).get("model_asli")
    loso_h = (ft or {}).get("gabungan_loso", {}).get("kepala_webcam")
    rows = [
        ["Benchmark end-to-end (adegan sintetis, set B, 200)", "Akurasi kelas",
         f"{g(pb, 'set_B', 'segmentasi', 'akurasi_kelas_citra_asli')} (citra asli) → "
         f"{g(sB0, 'akurasi_kelas')} (melalui pipeline)"],
        ["Benchmark end-to-end, setelah perbaikan crop", "Akurasi bin / salah bin",
         f"{g(sB0, 'akurasi_bin')} → {g(sB1, 'akurasi_bin')} / {g(sB0, 'salah_bin')} → {g(sB1, 'salah_bin')}"],
        [f"Webcam nyata ({g(rk, 'n_sesi', fmt=str)} sesi, {g(rk, 'n_deteksi', fmt=str)} deteksi)",
         "Deteksi palsu (bukan sampah)", g(rk, "rasio_deteksi_palsu")],
        [f"Webcam nyata, {g(rk, 'n_objek_berlabel', fmt=str)} objek berlabel", "Akurasi kelas / terpilah benar",
         f"{g(rk, 'akurasi_kelas')} / {g(rk, 'terpilah_benar')}"],
        ["Kepala webcam (validasi silang per sesi)", "Akurasi kelas / terpilah benar",
         f"{g(loso_a, 'akurasi_kelas')} → {g(loso_h, 'akurasi_kelas')} / "
         f"{g(loso_a, 'terpilah_benar')} → {g(loso_h, 'terpilah_benar')}"],
        [f"Filter objectness (ambang {num(nw_thr, 1)})", "Deteksi palsu ditolak / objek hilang",
         f"{g(loso_h, 'ambang_bukan_sampah', 2, 'palsu_ditolak')} / {g(loso_h, 'ambang_bukan_sampah', 2, 'objek_hilang')}"],
        ["Sesi uji langsung mode full (25 deteksi)", "Akurasi kelas / terpilah benar",
         f"{g(rk_full, 'akurasi_kelas')} / {g(rk_full, 'terpilah_benar')}"],
    ]
    table(doc, ["Pengujian", "Metrik", "Hasil"], rows, "Hasil pengujian end-to-end dan webcam nyata.",
          [5.8, 4.2, 5.5], size=9)
    para(doc, (
        "Segmentasi pada pengujian end-to-end sudah baik (IoU mask "
        f"{g(pb, 'set_B', 'segmentasi', 'mask_iou', fmt=f3)}, tanpa deteksi palsu pada frame kosong), sehingga "
        "penurunan akurasi terutama berasal dari perbedaan domain citra, bukan dari lokalisasi objek. Hasil kepala "
        "webcam pada validasi silang tergolong optimistis karena objek fisik yang sama muncul di beberapa sesi."))
    figure(doc, EVAL / "fig_pipeline_benchmark.png", "Hasil benchmark end-to-end per varian konfigurasi crop.", 13.0)

    # ---------------- 5. Kendala
    heading(doc, "5. Kendala dan Tindak Lanjut")
    rows = [
        ["Domain shift RealWaste → webcam",
         f"Akurasi kelas pada objek webcam nyata hanya {g(rk, 'akurasi_kelas')} (Plastic sering terbaca Glass, "
         "Metal terbaca Cardboard), padahal di test set RealWaste "
         f"{g(tm, 'class_metrics', 'accuracy')}.",
         "Masking latar dengan warna RealWaste dan crop rapat; mengumpulkan data webcam berlabel untuk "
         "penyesuaian model."],
        ["Deteksi palsu",
         f"{g(rk, 'rasio_deteksi_palsu')} deteksi webcam bukan sampah (wajah, dinding, lampu, ponsel); "
         "aturan geometri tidak mampu memisahkannya.",
         f"Filter objectness aktif (ambang {num(nw_thr, 1)}): deteksi yang dinilai bukan sampah diabaikan dan "
         "robot tidak bergerak."],
        ["Kepala webcam belum menggeneralisasi",
         "Pada uji langsung, mode full memilah benar 5/6 objek yang pernah dilihat tetapi hanya 1/7 objek baru "
         "(model asli 2/7) → kepala masih menghafal objek.",
         "Mode default tetap objectness (klasifikasi 9 kelas identik dengan model DL). Mode full baru dipakai "
         "jika data cukup dan terbukti pada objek baru."],
        ["Data webcam kurang",
         f"Baru {g(ft, 'n_deteksi', fmt=str)} deteksi berlabel; beberapa kelas (Food Organics, Textile, "
         "Vegetation, Paper) belum memiliki contoh.",
         "Merekam ±20 deteksi per kelas dari ≥3 objek berbeda per kelas, lalu melatih ulang dan menguji pada "
         "objek yang tidak dipakai saat pelatihan."],
    ]
    table(doc, ["Kendala", "Bukti", "Tindak lanjut"], rows, "Kendala utama dan rencana penanganan.",
          [3.3, 6.1, 6.1], size=9)

    # ---------------- 6. Pembagian tugas
    heading(doc, "6. Pembagian Tugas")
    (n_try, npm_try), (n_aar, npm_aar), (n_rizki, npm_rizki) = ANGGOTA
    rows = [
        [f"{n_try} ({npm_try})", "Klasifikasi CNN (EXP-10), aturan keputusan bin, integrasi aplikasi, evaluasi "
         "(test set, paritas DL, benchmark end-to-end)"],
        [f"{n_aar} ({npm_aar})", "Segmentasi citra, log deteksi nyata dan pelabelan data webcam, kepala webcam "
         "(filter objectness)"],
        [f"{n_rizki} ({npm_rizki})", "Simulasi lengan robot 2-DOF (inverse kinematics, trajectory kubik, "
         "state machine), video demonstrasi"],
        ["Bersama", "Laporan akhir, presentasi UAS, uji fungsional sistem"],
    ]
    table(doc, ["Anggota", "Tanggung jawab"], rows, "Pembagian tugas anggota Kelompok ART.", [5.5, 10.0])

    # ---------------- 7. Jadwal kerja
    heading(doc, f"7. Jadwal Kerja dan Rencana hingga {DEADLINE}")
    para(doc, "Keterangan: ✔ terlaksana; ☐ rencana.", indent=False).paragraph_format.keep_with_next = True
    T, A, R, B = TRY, AAR, RIZKI, "Semua"
    rows = [
        ["20 Nov", "Pembentukan kelompok dan penentuan tema", B, "✔"],
        ["23–27 Nov", "Perancangan sistem; pemilihan model EXP-10 dari proyek Deep Learning", B, "✔"],
        ["28 Nov", "Implementasi modul inti (segmentasi, klasifikasi, simulasi robot); evaluasi test set; "
         "draf laporan otomatis", B, "✔"],
        ["29 Nov", "Aturan keputusan level bin + TTA (dipilih di validasi); segmentasi enhanced; uji paritas DL; "
         "benchmark end-to-end", f"{T}, {A}", "✔"],
        ["30 Nov", "Log deteksi nyata; pelabelan 5 sesi webcam; kepala webcam; laporan progres", f"{A}, {T}", "✔"],
        ["1 Des", "Merekam data webcam per kelas (±20 deteksi/kelas, ≥3 objek/kelas), melabeli, melatih ulang "
         "kepala webcam", f"{A}, {T}", "☐"],
        ["2 Des", "Uji segmentasi dan konfigurasi crop pada webcam; menentukan mode kepala webcam (objectness "
         "atau full) dari uji objek baru; uji fungsional per bin; screenshot aplikasi", f"{A}, {T}, {R}", "☐"],
        ["3 Des", "Finalisasi laporan akhir (hasil webcam, pembagian tugas, jadwal, verifikasi pustaka, logo); "
         "rekaman dan penyuntingan video demonstrasi", B, "☐"],
        ["4 Des", f"Penyerahan laporan akhir; {DEMO}", B, "☐"],
    ]
    table(doc, ["Tanggal", "Kegiatan", "PIC", "Status"], rows, "Jadwal kerja (realisasi dan rencana).",
          [2.0, 9.5, 2.6, 1.4], size=9)

    keep_tables_together(doc)
    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    return OUT_DOCX


def to_pdf(docx_path: Path) -> Path:
    import win32com.client  # pywin32; PowerShell COM tidak andal di mesin ini

    pdf = docx_path.with_suffix(".pdf")
    word = win32com.client.dynamic.Dispatch("Word.Application")
    word.Visible = False
    try:
        d = word.Documents.Open(str(docx_path.resolve()), ReadOnly=True)
        d.SaveAs(str(pdf.resolve()), FileFormat=17)
        d.Close(False)
    finally:
        word.Quit()
    return pdf


if __name__ == "__main__":
    out = build()
    print("DOCX:", out)
    if "--no-pdf" not in sys.argv:
        print("PDF :", to_pdf(out))
