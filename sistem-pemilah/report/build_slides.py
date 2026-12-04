"""Bangun slide presentasi UAS VKR (.pptx) -> outputs/Presentasi_VKR_KelompokART.pptx

Angka dibaca dari outputs/eval/*.json (tidak diketik manual), kecuali uji objek baru webcam
(5/6 objek terlihat vs 1/7 objek baru), yang sama seperti laporan progres berasal dari sesi
20261130_133458 berlabel. Opsional: report/logo_unsil.png, outputs/screenshot_app.png.
Jalankan dari folder sistem-pemilah:  python report/build_slides.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from settings import OUTPUT_DIR, load_settings  # noqa: E402

CFG = load_settings()
EVAL = OUTPUT_DIR / "eval"
FIG = OUTPUT_DIR / "report_figures"
OUT = OUTPUT_DIR / "Presentasi_VKR_KelompokART.pptx"

ANGGOTA = [("Try Apriyana Nugraha", "237006067"), ("Aar Lazuardi Majid", "237006070"),
           ("Muhammad Rizki", "237006085")]
PRODI = "Informatika, Fakultas Teknik, Universitas Siliwangi"
SEMESTER = "Ganjil 2026/2027"

# palet: hijau hutan (daur ulang) dominan, lumut sekunder, amber sebagai aksen
DARK = RGBColor(0x1E, 0x3A, 0x2B)
MOSS = RGBColor(0x5E, 0x9B, 0x5A)
TINT = RGBColor(0xEC, 0xF4, 0xEA)
AMBER = RGBColor(0xE8, 0x9F, 0x2D)
INK = RGBColor(0x22, 0x2A, 0x25)
MUTED = RGBColor(0x5F, 0x6B, 0x64)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xB5, 0x45, 0x3A)
HEAD, BODY = "Cambria", "Calibri"

W, H = Inches(13.333), Inches(7.5)
MX = Inches(0.6)          # margin kiri/kanan
TOP = Inches(1.55)        # awal area konten


def J(name: str) -> dict | None:
    p = EVAL / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pc(x: float, d: int = 1) -> str:
    return f"{100 * float(x):.{d}f}".replace(".", ",") + "%"


def nm(x: float, d: int = 3) -> str:
    return f"{float(x):.{d}f}".replace(".", ",")


# ---------------------------------------------------------------- primitif
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = W, H
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    def slide(self, title: str | None = None, dark: bool = False, notes: str = ""):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = DARK if dark else WHITE
        if title:
            text(s, title, MX, Inches(0.45), W - 2 * MX, Inches(0.9), size=34, bold=True,
                 color=WHITE if dark else DARK, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
        if not dark:
            text(s, f"Kelompok ART · Sistem Pemilah Sampah", MX, H - Inches(0.5), Inches(6), Inches(0.3),
                 size=10, color=MUTED)
            text(s, str(self.n), W - MX - Inches(1), H - Inches(0.5), Inches(1), Inches(0.3), size=10,
                 color=MUTED, align=PP_ALIGN.RIGHT)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s


def text(s, content, x, y, w, h, size=16, bold=False, color=INK, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False):
    """content: str atau list[str | (str, dict)] -> satu paragraf per item."""
    tb = s.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    items = content if isinstance(content, list) else [content]
    for i, it in enumerate(items):
        t, o = (it, {}) if isinstance(it, str) else it
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = o.get("align", align)
        p.space_after = Pt(o.get("after", 6))
        r = p.add_run()
        r.text = t
        f = r.font
        f.name = o.get("font", font)
        f.size = Pt(o.get("size", size))
        f.bold = o.get("bold", bold)
        f.italic = o.get("italic", italic)
        f.color.rgb = o.get("color", color)
    return tb


def bullets(s, items, x, y, w, h, size=16, color=INK):
    """Daftar berpoin; item = str atau (judul tebal, keterangan)."""
    tb = s.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(9)
        _bullet(p)
        head, rest = (None, it) if isinstance(it, str) else it
        if head:
            r = p.add_run()
            r.text = head + " "
            r.font.bold, r.font.size, r.font.name, r.font.color.rgb = True, Pt(size), BODY, DARK
        r = p.add_run()
        r.text = rest
        r.font.size, r.font.name, r.font.color.rgb = Pt(size), BODY, color
    return tb


def _bullet(p):
    from pptx.oxml.ns import qn
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(0.28))))
    pPr.set("indent", str(-Emu(Inches(0.28))))
    clr = pPr.makeelement(qn("a:buClr"), {})
    srgb = clr.makeelement(qn("a:srgbClr"), {"val": "5E9B5A"})
    clr.append(srgb)
    pPr.append(clr)
    pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
    pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))


def box(s, x, y, w, h, fill=TINT, line=None, radius=0.08):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
    shp.shadow.inherit = False
    return shp


def badge(s, label, x, y, d=Inches(0.55), fill=MOSS, color=WHITE, size=16):
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, x, y, d, d)
    c.fill.solid()
    c.fill.fore_color.rgb = fill
    c.line.fill.background()
    c.shadow.inherit = False
    tf = c.text_frame
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), True, color, BODY
    return c


def image(s, path: Path, x, y, max_w, max_h, center=True):
    """Gambar dimuat dalam kotak (max_w x max_h) dengan rasio asli."""
    if not path.exists():
        box(s, x, y, max_w, max_h, fill=TINT)
        text(s, f"[{path.name} belum tersedia]", x, y, max_w, max_h, size=14, color=MUTED,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        return None
    iw, ih = Image.open(path).size
    sc = min(max_w / iw, max_h / ih)
    w, h = int(iw * sc), int(ih * sc)
    if center:
        x, y = x + (max_w - w) // 2, y + (max_h - h) // 2
    return s.shapes.add_picture(str(path), x, y, w, h)


def stat(s, value, label, x, y, w, h=Inches(1.6), fill=TINT, vcolor=DARK, size=40):
    box(s, x, y, w, h, fill=fill)
    text(s, value, x + Inches(0.25), y + Inches(0.18), w - Inches(0.5), Inches(0.85), size=size, bold=True,
         color=vcolor, font=HEAD)
    text(s, label, x + Inches(0.25), y + Inches(0.98), w - Inches(0.5), h - Inches(1.05), size=13, color=MUTED)


def table(s, header, rows, x, y, w, col_w=None, size=14, highlight_row=None, row_h=Inches(0.48), left_cols=1):
    t = s.shapes.add_table(len(rows) + 1, len(header), x, y, w, row_h * (len(rows) + 1)).table
    if col_w:
        tot = sum(col_w)
        for i, cw in enumerate(col_w):
            t.columns[i].width = int(w * cw / tot)
    for r, vals in enumerate([header] + rows):
        for c, v in enumerate(vals):
            cell = t.cell(r, c)
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = DARK
            elif highlight_row is not None and r - 1 == highlight_row:
                cell.fill.fore_color.rgb = RGBColor(0xFB, 0xEB, 0xD0)
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 else TINT
            cell.margin_left = cell.margin_right = Inches(0.1)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c < left_cols else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(v)
            run.font.size, run.font.name = Pt(size), BODY
            run.font.bold = r == 0 or (highlight_row is not None and r - 1 == highlight_row)
            run.font.color.rgb = WHITE if r == 0 else INK
    return t


# ---------------------------------------------------------------- isi
def build() -> Path:
    td, td3 = J("test_decision_final.json"), J("test_decision_final_3view.json")
    tm, vd, ab = J("test_metrics.json"), J("val_decision.json"), J("model_ab.json")
    seg, par, pb = J("segmentation_v2.json"), J("dl_parity.json"), J("pipeline_benchmark.json")
    lat, fw = J("latency_tta.json"), J("finetune_webcam.json")
    thr = td["threshold"]
    bins = CFG["bins"]

    d = Deck()

    # 1 ---------------------------------------------------------------- sampul
    s = d.slide(dark=True, notes=(
        "Pembuka: perkenalkan kelompok dan judul. Sistem memilah sampah dari citra webcam ke 5 bin, "
        "dengan lengan robot 2-DOF simulasi sebagai aktuator."))
    logo = HERE / "report" / "logo_unsil.png"
    if logo.exists():
        image(s, logo, W - MX - Inches(1.6), Inches(0.6), Inches(1.6), Inches(1.6))
    text(s, "PROYEK AKHIR · VISI KOMPUTER DAN ROBOTIKA", MX, Inches(1.3), Inches(10), Inches(0.4),
         size=14, bold=True, color=AMBER)
    text(s, "Sistem Pemilah Sampah Otomatis Berbasis Visi Komputer dan Lengan Robot 2-DOF",
         MX, Inches(1.85), Inches(10.5), Inches(2.0), size=40, bold=True, color=WHITE, font=HEAD)
    text(s, "Segmentasi latar · MobileNetV3-Small (EXP-10) · keputusan level bin · pick-and-place simulasi",
         MX, Inches(3.95), Inches(11), Inches(0.5), size=18, color=RGBColor(0xC9, 0xDE, 0xC6), italic=True)
    y = Inches(4.9)
    for i, (nama, npm) in enumerate(ANGGOTA):
        x = MX + i * Inches(3.7)
        box(s, x, y, Inches(3.45), Inches(1.0), fill=RGBColor(0x2A, 0x4D, 0x3A))
        text(s, [(nama, {"bold": True, "size": 16, "color": WHITE}),
                 (f"NPM {npm}", {"size": 14, "color": RGBColor(0xC9, 0xDE, 0xC6)})],
             x + Inches(0.25), y + Inches(0.17), Inches(3.0), Inches(0.75))
    text(s, f"Kelompok ART · {PRODI} · Semester {SEMESTER}", MX, Inches(6.5), Inches(12), Inches(0.4),
         size=13, color=RGBColor(0xC9, 0xDE, 0xC6))

    # 2 ---------------------------------------------------------------- latar belakang
    s = d.slide("Latar belakang dan tujuan", notes=(
        "Pemilahan sampah di sumber masih manual dan sering salah. Tema UAS: integrasi visi dan kontrol robotik. "
        "Tiga tujuan: mengenali jenis sampah, memutuskan bin dengan opsi menolak bila ragu, dan menggerakkan lengan."))
    text(s, "Pemilahan sampah di sumber masih dilakukan manual; salah pilah menurunkan nilai daur ulang. "
            "Proyek ini menjawab tema UAS: integrasi visi dan kontrol robotik untuk solusi otomasi.",
         MX, TOP, Inches(5.4), Inches(1.8), size=18)
    goals = [("Mengenali", "jenis sampah dari citra webcam: segmentasi objek + klasifikasi 9 kelas RealWaste."),
             ("Memutuskan", "bin tujuan (5 bin) dan menolak (REJECT) bila model ragu, agar salah bin ditekan."),
             ("Menggerakkan", "lengan robot 2-DOF simulasi: IK, trajektori kubik, state machine pick-and-place.")]
    for i, (h, b) in enumerate(goals):
        y = TOP + i * Inches(1.65)
        box(s, Inches(6.6), y, Inches(6.1), Inches(1.4))
        badge(s, str(i + 1), Inches(6.85), y + Inches(0.42))
        text(s, [(h, {"bold": True, "size": 18, "color": DARK}), (b, {"size": 15})],
             Inches(7.65), y + Inches(0.2), Inches(4.85), Inches(1.1))
    text(s, "Dasar model: proyek Deep Learning kelompok (RealWaste, EXP-10), dipakai ulang tanpa mengubah repo DL.",
         MX, TOP + Inches(2.1), Inches(5.4), Inches(1.0), size=15, color=MUTED, italic=True)
    badges = [("9", "kelas RealWaste"), ("5", "bin + REJECT"), ("2", "DOF lengan simulasi")]
    for i, (v, lab) in enumerate(badges):
        x = MX + i * Inches(1.85)
        text(s, v, x, TOP + Inches(3.3), Inches(1.7), Inches(0.9), size=44, bold=True, color=MOSS, font=HEAD)
        text(s, lab, x, TOP + Inches(4.2), Inches(1.7), Inches(0.6), size=13, color=MUTED)

    # 3 ---------------------------------------------------------------- ruang lingkup / bin
    s = d.slide("Ruang lingkup: 9 kelas RealWaste → 5 bin", notes=(
        "Model mengenali 9 kelas RealWaste, lalu dipetakan ke 5 bin praktis. Ditambah REJECT saat probabilitas "
        "bin di bawah ambang. Batasan: webcam laptop, satu objek per pemilahan, lengan robot berupa simulasi."))
    bx_w = (W - 2 * MX - 4 * Inches(0.25)) / 5
    for i, (b, cls) in enumerate(bins.items()):
        x = MX + i * (bx_w + Inches(0.25))
        box(s, x, TOP, bx_w, Inches(2.3), fill=DARK)
        text(s, b.replace("_", " / "), x + Inches(0.2), TOP + Inches(0.25), bx_w - Inches(0.4), Inches(0.5),
             size=18, bold=True, color=AMBER)
        text(s, [(c, {"size": 15, "color": WHITE}) for c in cls], x + Inches(0.2), TOP + Inches(0.9),
             bx_w - Inches(0.4), Inches(1.3))
    box(s, MX, TOP + Inches(2.55), W - 2 * MX, Inches(0.75), fill=RGBColor(0xFB, 0xEB, 0xD0))
    text(s, f"REJECT: P(bin) < {nm(thr, 2)} → objek tidak dipindahkan (diperiksa manusia)",
         MX + Inches(0.3), TOP + Inches(2.55), W - 2 * MX - Inches(0.6), Inches(0.75), size=17, bold=True,
         color=INK, anchor=MSO_ANCHOR.MIDDLE)
    bullets(s, [("Kamera:", "webcam laptop, satu objek per pemilahan, latar meja relatif polos."),
                ("Robot:", "lengan planar 2-DOF dalam simulasi (tanpa perangkat keras)."),
                ("Data:", "RealWaste 4.752 citra, split train/val/test dari proyek DL; test tidak dipakai menala.")],
            MX, TOP + Inches(3.6), W - 2 * MX, Inches(1.6), size=16)

    # 4 ---------------------------------------------------------------- arsitektur
    s = d.slide("Arsitektur sistem", notes=(
        "Alur dari kiri ke kanan: akuisisi webcam, segmentasi latar, crop dan masking, klasifikasi dengan TTA "
        "dan voting, keputusan bin, lalu perintah ke lengan simulasi. Semua berjalan real-time di CPU."))
    image(s, FIG / "pipeline_progres.png", MX, TOP, W - 2 * MX, Inches(3.4))
    steps = [("Akuisisi", "webcam 30 fps"), ("Segmentasi", "model latar Lab"), ("Klasifikasi", "EXP-10 + TTA 4"),
             ("Keputusan", f"bin-sum, τ = {nm(thr, 2)}"), ("Aktuasi", "lengan 2-DOF")]
    cw = (W - 2 * MX - 4 * Inches(0.2)) / 5
    for i, (h, b) in enumerate(steps):
        x = MX + i * (cw + Inches(0.2))
        box(s, x, Inches(5.2), cw, Inches(1.15))
        text(s, [(h, {"bold": True, "size": 16, "color": DARK}), (b, {"size": 14, "color": MUTED})],
             x + Inches(0.2), Inches(5.35), cw - Inches(0.4), Inches(0.9))

    # 5 ---------------------------------------------------------------- diagram alir
    s = d.slide("Diagram alir pemrosesan", notes=(
        "Diagram alir: kalibrasi latar, tunggu objek stabil, ambil 5 frame untuk voting, putuskan bin. "
        "Jika REJECT, lengan tidak bergerak. Setelah selesai, objek dikunci sampai diangkat."))
    flow = [("Kalibrasi latar", MOSS), ("Objek terdeteksi & stabil?", AMBER), ("5 crop → TTA → voting lunak", MOSS),
            ("P(bukan sampah) ≥ 0,7?", AMBER), (f"P(bin*) ≥ {nm(thr, 2)}?", AMBER), ("Lengan: ambil → bin → pulang", DARK),
            ("Catat log, tunggu objek diangkat", MOSS)]
    fy, fh, gap = TOP - Inches(0.1), Inches(0.52), Inches(0.2)
    fx, fw_ = MX, Inches(4.4)
    for i, (lab, c) in enumerate(flow):
        y = fy + i * (fh + gap)
        shp = box(s, fx, y, fw_, fh, fill=c, radius=0.3)
        tf = shp.text_frame
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        r = tf.paragraphs[0].add_run()
        r.text = lab
        r.font.size, r.font.bold, r.font.name = Pt(14), True, BODY
        r.font.color.rgb = INK if c == AMBER else WHITE
        if i < len(flow) - 1:
            text(s, "↓", fx, y + fh - Inches(0.02), fw_, gap, size=12, color=MUTED, align=PP_ALIGN.CENTER)
    for i, lab in ((1, "tidak → baca frame lagi"), (3, "ya → ABAIKAN"), (4, "tidak → REJECT")):
        text(s, lab, fx + fw_ + Inches(0.12), fy + i * (fh + gap), Inches(2.0), fh, size=12, color=RED,
             anchor=MSO_ANCHOR.MIDDLE, italic=True)
    bullets(s, [("Kalibrasi:", "median 30 frame kosong sebagai model latar."),
                ("Pemicu stabil:", "objek terdeteksi konsisten ≥ 8 frame, pergeseran < 12 px."),
                ("Voting lunak:", "rata-rata softmax 5 frame (+TTA) → satu keputusan per objek."),
                ("Kunci objek:", "objek yang sama tidak dipilah dua kali; lepas saat diangkat atau tombol n."),
                ("Log:", "setiap pemilahan disimpan (crop, probabilitas, mask) untuk dilabeli dan dianalisis.")],
            Inches(7.4), TOP, Inches(5.33), Inches(5.0), size=16)

    # 6 ---------------------------------------------------------------- segmentasi
    s = d.slide("Segmentasi objek berbasis model latar", notes=(
        "Segmentasi klasik, bukan deep learning: selisih warna terhadap latar di ruang Lab, ambang Otsu dengan "
        "histeresis, morfologi, penggabungan fragmen, dan filter temporal 3 frame. Sekitar 7 ms per frame."))
    image(s, EVAL / "fig_segmentation_steps_v2.png", MX, TOP, W - 2 * MX, Inches(2.4))
    steps = [("Selisih Lab", "bobot L 0,8 · kroma 1,6 → tahan bayangan"),
             ("Otsu + histeresis", "ambang otomatis, rasio rendah 0,25"),
             ("Morfologi", "opening/closing, gabung fragmen ≤ 18 px, isi lubang"),
             ("Filter temporal", "objek harus konsisten 3 frame → tanpa deteksi palsu sesaat")]
    cw = (W - 2 * MX - 3 * Inches(0.25)) / 4
    for i, (h, b) in enumerate(steps):
        x = MX + i * (cw + Inches(0.25))
        box(s, x, Inches(4.3), cw, Inches(1.9))
        badge(s, str(i + 1), x + Inches(0.2), Inches(4.5), d=Inches(0.48), size=14)
        text(s, h, x + Inches(0.8), Inches(4.55), cw - Inches(1.0), Inches(0.45), size=16, bold=True, color=DARK)
        text(s, b, x + Inches(0.2), Inches(5.15), cw - Inches(0.4), Inches(1.0), size=14)

    # 7 ---------------------------------------------------------------- klasifikasi
    s = d.slide("Klasifikasi: EXP-10 MobileNetV3-Small", notes=(
        "Model terbaik proyek DL dipakai ulang lewat import, repo DL tidak diubah. Uji paritas membuktikan "
        "jalur inferensi aplikasi memberi hasil identik dengan evaluasi DL di validation. TTA 4 view dipilih di validation."))
    bullets(s, [("Model:", "MobileNetV3-Small 224 px, fine-tune 2 tahap (pretrained ImageNet)."),
                ("Masukan:", "crop persegi objek, latar di luar kontur diisi warna rata-rata tepi RealWaste."),
                ("TTA 4 view:", "asli, flip horizontal, center-crop 85%, flip + center-crop."),
                ("Voting lunak:", "argmax rata-rata softmax dari 5 frame."),
                ("Grad-CAM:", "peta perhatian ditampilkan untuk menjelaskan keputusan.")],
            MX, TOP, Inches(6.6), Inches(4.2), size=17)
    ok = par and par.get("pass")
    stat(s, "LULUS" if ok else "GAGAL", "Uji paritas VKR vs DL (validation, "
         f"{par['n'] if par else '-'} citra): selisih akurasi {nm(par['abs_diff_accuracy'], 3) if par else '-'}, "
         f"{par['confusion_cells_moved'] if par else '-'} sel matriks berubah",
         Inches(7.6), TOP, Inches(5.1), h=Inches(1.75), vcolor=MOSS if ok else RED)
    stat(s, f"{nm(lat['single'], 0)} → {nm(lat['tta4'], 0)} ms" if lat else "-",
         "Latensi klasifikasi per crop di CPU: tunggal → TTA 4 view",
         Inches(7.6), TOP + Inches(2.0), Inches(5.1), h=Inches(1.75))
    stat(s, pc(td["class_accuracy"]), "Akurasi 9 kelas pada test set (TTA 4 view)",
         Inches(7.6), TOP + Inches(4.0), Inches(5.1), h=Inches(1.4))

    # 8 ---------------------------------------------------------------- keputusan bin
    vf = vd["final"]
    s = d.slide("Keputusan level bin dengan opsi REJECT", notes=(
        "Alih-alih ambang pada kelas teratas, probabilitas kelas dijumlahkan per bin. Misalnya Metal 0,4 dan "
        "Glass 0,35 sama-sama ke LOGAM_KACA, jadi P(bin) 0,75 dan objek tetap diterima. Ambang dipilih di validation: "
        "nilai terkecil yang mempertahankan akurasi bin diterima baseline."))
    box(s, MX, TOP, Inches(5.6), Inches(1.3), fill=DARK)
    text(s, "P(bin) = Σ P(kelas ∈ bin)", MX + Inches(0.3), TOP, Inches(5.0), Inches(1.3), size=28, bold=True,
         color=WHITE, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
    text(s, [("Aturan:", {"bold": True, "color": DARK, "size": 17}),
             (f"bin* = argmax P(bin); jika P(bin*) < τ = {nm(thr, 2)} → REJECT", {"size": 16}),
             ("Pemilihan di validation:", {"bold": True, "color": DARK, "size": 17}),
             (f"target akurasi bin diterima ≥ baseline ({pc(vd['target_bin_accuracy'])}); "
              f"cakupan naik {pc(vd['baseline']['coverage'])} → {pc(vf['coverage'])}", {"size": 16})],
         MX, TOP + Inches(1.6), Inches(5.6), Inches(2.6))
    image(s, EVAL / "fig_val_decision_curve.png", Inches(6.5), TOP + Inches(0.3), Inches(6.25), Inches(3.9))
    text(s, "Kurva akurasi bin vs cakupan tiap varian aturan (validation)", Inches(6.5), TOP + Inches(4.3),
         Inches(6.25), Inches(0.4), size=12, color=MUTED, align=PP_ALIGN.CENTER)

    # 9 ---------------------------------------------------------------- robot
    rb = CFG.get("robot") or CFG.get("arm") or {}
    s = d.slide("Lengan robot 2-DOF (simulasi)", notes=(
        "Kinematika balik analitik untuk lengan planar dua link, konfigurasi elbow-up. Trajektori kubik di ruang "
        "sendi agar kecepatan awal dan akhir nol. State machine mengatur urutan ambil, angkat, pindah, lepas, pulang."))
    image(s, FIG / "simulasi_lengan.png", MX, TOP, W - 2 * MX, Inches(2.3))
    cards = [("Kinematika balik", f"L1 = {rb.get('link1', '-')}, L2 = {rb.get('link2', '-')} px; "
              "θ2 = acos((x²+y²−L1²−L2²) / 2L1L2), konfigurasi elbow-up"),
             ("Trajektori kubik", "q(t) = a0 + a1t + a2t² + a3t³, q̇(0) = q̇(T) = 0 → gerak halus"),
             ("State machine", "IDLE → ambil → angkat → pindah ke bin → lepas → pulang; REJECT: diam")]
    cw = (W - 2 * MX - 2 * Inches(0.3)) / 3
    for i, (h, b) in enumerate(cards):
        x = MX + i * (cw + Inches(0.3))
        box(s, x, Inches(4.2), cw, Inches(2.1))
        text(s, [(h, {"bold": True, "size": 18, "color": DARK, "after": 10}), (b, {"size": 15})],
             x + Inches(0.3), Inches(4.4), cw - Inches(0.6), Inches(1.8))

    # 10 --------------------------------------------------------------- hasil test
    s = d.slide("Hasil pada test set RealWaste", notes=(
        "Test set 712 citra, aturan dan ambang dikunci dari validation. Konfigurasi akhir TTA 4 view: akurasi bin "
        "pada objek yang diterima sekitar 91%, salah bin turun karena keraguan dialihkan ke REJECT. "
        "Catatan jujur: test sudah dipakai tiga kali, tidak ada parameter yang dipilih di test."))
    bm = tm["bin_metrics"]
    stat(s, pc(td["bin_accuracy_on_accepted"]), "Akurasi bin pada objek diterima", MX, TOP, Inches(3.8))
    stat(s, pc(td["coverage_accepted"]), "Cakupan (tidak REJECT)", MX + Inches(4.1), TOP, Inches(3.8))
    stat(s, pc(td["wrong_bin_rate_with_reject"]), "Salah bin (dari semua objek)", MX + Inches(8.2), TOP,
         Inches(3.9), vcolor=RED)
    rows = [["Aturan kelas (awal), τ 0,60", pc(tm["class_metrics"]["accuracy"]), nm(tm["class_metrics"]["macro_f1"]),
             pc(bm["coverage_accepted"]), pc(bm["bin_accuracy_on_accepted"]), pc(bm["wrong_bin_rate_with_reject"])],
            [f"Bin-sum + TTA 3 view, τ {nm(thr, 2)}", pc(td3["class_accuracy"]), "–",
             pc(td3["coverage_accepted"]), pc(td3["bin_accuracy_on_accepted"]), pc(td3["wrong_bin_rate_with_reject"])],
            [f"Bin-sum + TTA 4 view, τ {nm(thr, 2)} (final)", pc(td["class_accuracy"]), nm(td["class_macro_f1"]),
             pc(td["coverage_accepted"]), pc(td["bin_accuracy_on_accepted"]), pc(td["wrong_bin_rate_with_reject"])]]
    table(s, ["Konfigurasi (test, n = 712)", "Akurasi kelas", "F1 macro", "Cakupan", "Akurasi bin diterima",
              "Salah bin"], rows, MX, TOP + Inches(1.95), W - 2 * MX, col_w=[3.4, 1.3, 1.1, 1.1, 1.6, 1.1],
          size=15, highlight_row=2)
    text(s, "Aturan, ambang, dan jumlah view dikunci dari validation; test hanya konfirmasi "
            "(sudah dipakai 3 kali, tidak ada parameter dipilih di test).",
         MX, TOP + Inches(4.15), W - 2 * MX, Inches(0.6), size=14, color=MUTED, italic=True)

    # 11 --------------------------------------------------------------- confusion
    s = d.slide("Confusion matrix: kelas dan bin", notes=(
        "Kiri 9 kelas: kesalahan dominan antar kelas yang mirip secara visual, misalnya Paper dan Cardboard, "
        "Plastic dan Metal. Kanan level bin: kesalahan antar kelas dalam bin yang sama tidak lagi dihitung salah."))
    image(s, EVAL / "fig_test_confusion_9kelas.png", MX, TOP - Inches(0.1), Inches(6.3), Inches(5.3))
    image(s, EVAL / "fig_test_confusion_bin.png", Inches(7.1), TOP - Inches(0.1), Inches(5.6), Inches(4.4))
    cm, bn = bm["confusion_matrix"], bm["bins"]
    wi, wj = max(((i, j) for i in range(len(bn)) for j in range(len(bn)) if i != j), key=lambda t: cm[t[0]][t[1]])
    text(s, f"Salah bin terbesar: {bn[wi]} → {bn[wj]} ({cm[wi][wj]} citra). Paper↔Cardboard dan Metal↔Glass "
            "satu bin, sehingga tidak merugikan.", Inches(7.1), Inches(5.95), Inches(5.6), Inches(0.8), size=14,
         color=MUTED, italic=True)

    # 12 --------------------------------------------------------------- grad-cam
    s = d.slide("Grad-CAM: apa yang dilihat model", notes=(
        "Grad-CAM pada lapisan konvolusi terakhir. Pada prediksi benar, perhatian jatuh pada objek. Pada prediksi "
        "salah, perhatian sering tersebar ke latar atau tekstur, yang menjelaskan masalah domain shift di webcam."))
    image(s, EVAL / "fig_gradcam_examples.png", MX, TOP, W - 2 * MX, Inches(3.8))
    bullets(s, [("Benar:", "perhatian terpusat pada badan objek (bentuk, label, tekstur bahan)."),
                ("Salah:", "perhatian tersebar ke latar atau pantulan; dipakai untuk mendiagnosis kesalahan.")],
            MX, Inches(5.55), W - 2 * MX, Inches(1.2), size=16)

    # 13 --------------------------------------------------------------- benchmark segmentasi
    o = seg["overall"]
    L, E = o["legacy"], o["enhanced"]
    s = d.slide("Peningkatan segmentasi: awal vs enhanced", notes=(
        "Benchmark sintetis 80 adegan dengan tekstur dari split validation, empat kasus sulit. Segmentasi enhanced "
        "menaikkan IoU mask dari 0,34 ke 0,89, menghapus deteksi palsu pada frame kosong, dan menekan objek terlewat."))
    rows = [("IoU mask", nm(L["mask_iou_f10"]), nm(E["mask_iou_f10"])),
            ("Deteksi palsu (frame kosong)", pc(L["false_positive_rate_empty"], 0), pc(E["false_positive_rate_empty"], 0)),
            ("Objek terlewat", pc(L["missed_rate_object_present"], 0), pc(E["missed_rate_object_present"], 0)),
            ("Waktu per frame", f"{nm(L['ms'], 1)} ms", f"{nm(E['ms'], 1)} ms")]
    for i, (lab, a, b) in enumerate(rows):
        y = TOP + i * Inches(0.95)
        box(s, MX, y, Inches(5.7), Inches(0.8))
        text(s, lab, MX + Inches(0.25), y, Inches(2.6), Inches(0.8), size=15, color=INK, anchor=MSO_ANCHOR.MIDDLE)
        text(s, a, MX + Inches(2.85), y, Inches(1.1), Inches(0.8), size=18, color=MUTED, align=PP_ALIGN.RIGHT,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, "→", MX + Inches(4.0), y, Inches(0.4), Inches(0.8), size=18, color=MUTED, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, b, MX + Inches(4.4), y, Inches(1.15), Inches(0.8), size=20, bold=True, color=MOSS,
             anchor=MSO_ANCHOR.MIDDLE)
    text(s, f"{E['n_scenes']} adegan sintetis, tekstur split validation (test tidak dipakai)",
         MX, TOP + Inches(3.9), Inches(5.7), Inches(0.5), size=12, color=MUTED, italic=True)
    image(s, EVAL / "fig_segmentation_compare.png", Inches(6.6), TOP, Inches(6.1), Inches(4.2))

    # 14 --------------------------------------------------------------- pipeline benchmark
    A0, B0, B1 = pb["set_A"], pb["set_B"]["varian"]["saat_ini"], pb["set_B"]["varian"]["gabungan"]
    s = d.slide("Uji end-to-end mirip webcam: domain shift", notes=(
        "Citra validation ditempel ke adegan mirip webcam lalu melewati seluruh pipeline. Segmentasi baik, "
        "tetapi akurasi kelas turun tajam dibanding citra asli. Kesimpulan: hambatan utama adalah domain shift, "
        "bukan segmentasi. Perbaikan crop menaikkan akurasi bin dan menurunkan salah bin, namun objek tersortir "
        "benar belum naik; ini dilaporkan apa adanya."))
    stat(s, nm(A0["segmentasi"]["mask_iou"], 2), "IoU mask di adegan uji (segmentasi bukan hambatan)",
         MX, TOP, Inches(3.8))
    stat(s, f"{pc(A0['segmentasi']['akurasi_kelas_citra_asli'], 0)} → {pc(A0['varian']['saat_ini']['akurasi_kelas'], 0)}",
         "Akurasi kelas: citra asli → melalui pipeline (set A)", MX + Inches(4.1), TOP, Inches(3.8), vcolor=RED, size=34)
    stat(s, f"{nm(lat['tta4'], 0)} ms" if lat else "-", "Klasifikasi TTA 4 view per crop (CPU)",
         MX + Inches(8.2), TOP, Inches(3.9))
    rows = [["Konfigurasi crop awal", pc(B0["akurasi_bin"], 1), pc(B0["cakupan"], 1), pc(B0["salah_bin"], 1),
             pc(B0["tersortir_benar"], 1)],
            ["Isi latar RealWaste + pad 0,05 (dipakai)", pc(B1["akurasi_bin"], 1), pc(B1["cakupan"], 1),
             pc(B1["salah_bin"], 1), pc(B1["tersortir_benar"], 1)]]
    table(s, ["Set B (konfirmasi, n = 200)", "Akurasi bin", "Cakupan", "Salah bin", "Tersortir benar"], rows,
          MX, TOP + Inches(2.0), W - 2 * MX, col_w=[3.6, 1.3, 1.3, 1.3, 1.5], size=15, highlight_row=1)
    text(s, "Salah bin turun, tetapi objek tersortir benar belum naik: perlu data webcam berlabel.",
         MX, TOP + Inches(3.75), W - 2 * MX, Inches(0.5), size=15, color=MUTED, italic=True)

    # 15 --------------------------------------------------------------- webcam nyata
    g = fw["gabungan_loso"]
    ma, kh = g["model_asli"], g["kepala_webcam"]
    thr07 = next((r for r in kh["ambang_bukan_sampah"] if abs(r["ambang"] - 0.7) < 1e-6), kh["ambang_bukan_sampah"][-1])
    s = d.slide("Uji webcam nyata dan kepala webcam", notes=(
        f"Lima sesi webcam, {fw['n_deteksi']} deteksi dilabeli; {ma['n_palsu']} di antaranya bukan sampah "
        "(wajah, dinding, lampu). Kepala Linear 10 kelas dilatih di atas backbone beku, divalidasi leave-one-session-out. "
        "Filter bukan sampah efektif. Namun pada objek baru, kepala belum menggeneralisasi: 1 dari 7 vs 2 dari 7 "
        "untuk model asli, sehingga mode default hanya objectness."))
    stat(s, f"{fw['n_deteksi']}", f"Deteksi webcam berlabel (5 sesi); {ma['n_palsu']} bukan sampah",
         MX, TOP, Inches(3.8))
    stat(s, pc(thr07["palsu_ditolak"], 0), f"Deteksi palsu ditolak kepala webcam (ambang 0,7); objek hilang "
         f"{pc(thr07['objek_hilang'], 1)}", MX + Inches(4.1), TOP, Inches(3.8), vcolor=MOSS)
    stat(s, f"{pc(ma['terpilah_benar'], 0)} → {pc(kh['terpilah_benar'], 0)}",
         "Tersortir benar (LOSO): model asli → kepala webcam", MX + Inches(8.2), TOP, Inches(3.9), size=34)
    box(s, MX, TOP + Inches(1.95), W - 2 * MX, Inches(2.0), fill=RGBColor(0xFB, 0xEB, 0xD0))
    text(s, [("Catatan kejujuran", {"bold": True, "size": 17, "color": INK}),
             ("Angka LOSO optimistis karena objek fisik yang sama muncul di beberapa sesi. Pada uji objek baru, "
              "kepala webcam memilah benar 1/7 objek baru (model asli 2/7) tetapi 5/6 objek yang pernah dilihat "
              "(model asli 1/6): kepala menghafal objek, belum menggeneralisasi.", {"size": 15}),
             ("Keputusan: mode objectness (hanya filter bukan sampah) sebagai default; 9 kelas tetap dari EXP-10.",
              {"size": 15, "bold": True, "color": DARK})],
         MX + Inches(0.3), TOP + Inches(2.15), W - 2 * MX - Inches(0.6), Inches(1.7))
    if (OUTPUT_DIR / "screenshot_app.png").exists():
        pass  # tangkapan layar ditampilkan di slide demo

    # 16 --------------------------------------------------------------- tugas + jadwal
    s = d.slide("Pembagian tugas dan jadwal kerja", notes=(
        "Pembagian tugas sesuai modul. Jadwal 20 November sampai 4 Desember 2026."))
    roles = [("Try", "Klasifikasi, keputusan bin, integrasi aplikasi, evaluasi"),
             ("Aar", "Segmentasi, log dan pelabelan webcam, kepala webcam"),
             ("Rizki", "Simulasi lengan robot, video demonstrasi"),
             ("Bersama", "Laporan, presentasi, uji fungsional")]
    for i, (n, t) in enumerate(roles):
        y = TOP + i * Inches(1.2)
        badge(s, n[0], MX, y + Inches(0.1), d=Inches(0.7), fill=DARK if i < 3 else AMBER, size=20)
        text(s, [(n, {"bold": True, "size": 17, "color": DARK, "after": 2}), (t, {"size": 15})],
             MX + Inches(0.95), y + Inches(0.05), Inches(4.4), Inches(1.0))
    sched = [["20 Nov", "Pembentukan kelompok dan tema"],
             ["23–27 Nov", "Perancangan sistem; pemilihan model EXP-10"],
             ["28 Nov", "Modul inti, evaluasi test, draf laporan"],
             ["29 Nov", "Keputusan bin + TTA, segmentasi enhanced, paritas DL"],
             ["30 Nov", "Log deteksi nyata, label webcam, kepala webcam, progres"],
             ["1–3 Des", "A/B model EXP-10/12/14 × TTA, laporan final, slide"],
             ["4 Des", "Penyerahan laporan, presentasi dan demo video"]]
    table(s, ["Tanggal", "Kegiatan"], sched, Inches(6.0), TOP, Inches(6.73), col_w=[1.3, 5.0], size=14,
          row_h=Inches(0.56), left_cols=2)

    # 17 --------------------------------------------------------------- kesimpulan
    s = d.slide("Kesimpulan dan saran", notes=(
        "Tutup dengan tiga hal yang berhasil, keterbatasan yang jujur, dan langkah lanjut yang konkret."))
    cols = [("Berhasil", MOSS, [
                "Pipeline visi → keputusan → robot berjalan real-time di CPU.",
                f"Test: akurasi bin {pc(td['bin_accuracy_on_accepted'], 0)} pada objek diterima, "
                f"salah bin {pc(td['wrong_bin_rate_with_reject'], 1)}.",
                f"Segmentasi IoU {nm(E['mask_iou_f10'], 2)}, tanpa deteksi palsu (sintetis).",
                "Paritas inferensi dengan proyek DL terbukti identik."]),
            ("Keterbatasan", RED, [
                "Domain shift RealWaste → webcam menurunkan akurasi tajam.",
                "Data webcam berlabel sedikit (5 objek inti).",
                "Robot masih simulasi, belum perangkat keras.",
                "Test set sudah dipakai 3 kali (dicatat)."]),
            ("Saran", AMBER, [
                "Rekam ±20 deteksi/kelas dari ≥ 3 objek berbeda.",
                "Fine-tune dengan validasi objek baru (bukan hanya LOSO).",
                "Latar dan pencahayaan seragam pada stasiun pemilah.",
                "Uji pada lengan servo nyata."])]
    cw = (W - 2 * MX - 2 * Inches(0.3)) / 3
    for i, (h, c, items) in enumerate(cols):
        x = MX + i * (cw + Inches(0.3))
        box(s, x, TOP, cw, Inches(4.9))
        badge(s, "✓" if i == 0 else ("!" if i == 1 else "→"), x + Inches(0.3), TOP + Inches(0.3), fill=c, size=18)
        text(s, h, x + Inches(1.05), TOP + Inches(0.32), cw - Inches(1.3), Inches(0.5), size=20, bold=True,
             color=DARK, anchor=MSO_ANCHOR.MIDDLE)
        bullets(s, items, x + Inches(0.3), TOP + Inches(1.15), cw - Inches(0.6), Inches(3.6), size=15)

    # 18 --------------------------------------------------------------- demo + penutup
    s = d.slide(dark=True, notes=(
        "Putar video demo: kalibrasi latar, objek diletakkan, status STABIL, Grad-CAM, lengan memindahkan ke bin, "
        "satu contoh REJECT. Lalu buka sesi tanya jawab."))
    text(s, "DEMONSTRASI", MX, Inches(1.0), Inches(6), Inches(0.4), size=14, bold=True, color=AMBER)
    text(s, "Video demo sistem dan sesi tanya jawab", MX, Inches(1.5), Inches(6.3), Inches(1.8), size=38,
         bold=True, color=WHITE, font=HEAD)
    bullets(s, ["Kalibrasi latar → objek diletakkan → status STABIL",
                "Klasifikasi + Grad-CAM → keputusan bin / REJECT",
                "Lengan 2-DOF memindahkan objek ke bin"],
            MX, Inches(3.6), Inches(6.2), Inches(1.8), size=17, color=WHITE)
    text(s, "Terima kasih", MX, Inches(5.9), Inches(6), Inches(0.7), size=28, bold=True, color=AMBER, font=HEAD)
    shot = OUTPUT_DIR / "screenshot_app.png"
    if shot.exists():
        image(s, shot, Inches(7.2), Inches(1.0), Inches(5.5), Inches(5.5))
    else:  # tempat video: tempel/sisipkan video demo final di sini
        box(s, Inches(7.2), Inches(1.4), Inches(5.5), Inches(3.6), fill=RGBColor(0x2A, 0x4D, 0x3A))
        tri = s.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE, Inches(9.6), Inches(2.65), Inches(0.9), Inches(0.9))
        tri.rotation = 90
        tri.fill.solid()
        tri.fill.fore_color.rgb = AMBER
        tri.line.fill.background()
        tri.shadow.inherit = False
        text(s, "Putar video demo", Inches(7.2), Inches(5.2), Inches(5.5), Inches(0.5), size=16,
             color=RGBColor(0xC9, 0xDE, 0xC6), align=PP_ALIGN.CENTER)

    d.prs.save(OUT)
    return OUT


if __name__ == "__main__":
    print(build())
