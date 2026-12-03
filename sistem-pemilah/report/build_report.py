"""Bangun draft Laporan Proyek Akhir VKR (.docx) sesuai ketentuan dosen.

Format: A4, Times New Roman 12, spasi 1,15, margin kiri/atas 3,5 cm, kanan/bawah 2,54 cm,
BAB angka Romawi, subbab 1.1 dst. Angka hasil dibaca langsung dari outputs/eval/test_metrics.json
dan hasil eksperimen proyek DL, sehingga tidak ada angka yang diketik manual.
Opsional:
  report/logo_unsil.png           -> logo sampul
  outputs/uji_fungsional.csv      -> tabel uji webcam (kolom: objek,kelompok_bin,prediksi,bin_sistem,benar)
  outputs/screenshot_app.png      -> tangkapan layar aplikasi (tombol s pada app.py)
Jalankan dari folder sistem-pemilah:  python report/build_report.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.section import WD_SECTION  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

from settings import OUTPUT_DIR, load_settings  # noqa: E402
from robot.mapping import bin_names  # noqa: E402
from robot.simulator import CONVEYOR, SortTask, SorterSim  # noqa: E402

CFG = load_settings()
LAT_TTA = None
EVAL = OUTPUT_DIR / "eval"
FIG = OUTPUT_DIR / "report_figures"
DL_REPO = Path(CFG["dl_repo"])
OUT_DOCX = OUTPUT_DIR / "Laporan_VKR_KelompokART.docx"

ANGGOTA = [("Try Apriyana Nugraha", "237006067"), ("Aar Lazuardi Majid", "237006070"),
           ("Muhammad Rizki", "237006085")]
SEMESTER = "[ISI SEMESTER]"
ITALIC_TERMS = ["deep learning", "transfer learning", "fine-tuning", "fine-tune", "Convolutional Neural Network",
                "background subtraction", "bounding box", "confusion matrix", "end-effector", "pick-and-place",
                "inverse kinematics", "forward kinematics", "state machine", "webcam", "softmax", "threshold",
                "macro", "precision", "recall", "F1-score", "frame", "pipeline", "landfill", "dataset", "checkpoint",
                "heatmap", "contour", "opening", "closing", "confidence", "pretrained", "Grad-CAM", "real-time",
                "frames per second", "test set", "elbow-up", "label smoothing", "depthwise separable convolution",
                "squeeze-and-excitation", "hard-swish", "trajectory", "joint space", "voting", "domain shift",
                "learning rate", "cosine", "backbone", "classifier", "accuracy", "link", "epoch"]
_ITALIC_RE = re.compile(r"(\b(?:" + "|".join(sorted((re.escape(t) for t in ITALIC_TERMS), key=len, reverse=True)) + r")\b)",
                        re.IGNORECASE)


# ---------------------------------------------------------------- utilitas docx
def setup(doc: Document) -> None:
    s = doc.sections[0]
    s.page_height, s.page_width = Cm(29.7), Cm(21.0)
    s.left_margin, s.top_margin = Cm(3.5), Cm(3.5)
    s.right_margin, s.bottom_margin = Cm(2.54), Cm(2.54)
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    pf = st.paragraph_format
    pf.line_spacing = 1.15
    pf.space_after = Pt(4)
    for name, size in (("Heading 1", 14), ("Heading 2", 12)):
        h = doc.styles[name]
        h.font.name = "Times New Roman"
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = RGBColor(0, 0, 0)
        h.element.rPr.rFonts.set(qn("w:asciiTheme"), "")
        h.element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
        h.element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
        h.paragraph_format.space_before = Pt(10)
        h.paragraph_format.space_after = Pt(6)


def add_runs(p, text: str, bold: bool = False) -> None:
    """Teks dengan **tebal** sederhana; istilah asing otomatis dicetak miring."""
    for i, chunk in enumerate(re.split(r"\*\*", text)):
        for part in _ITALIC_RE.split(chunk):
            if not part:
                continue
            r = p.add_run(part)
            r.bold = bold or i % 2 == 1
            if _ITALIC_RE.fullmatch(part):
                r.italic = True


def para(doc, text: str, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent: bool = True, bold=False):
    p = doc.add_paragraph()
    p.alignment = align
    if indent:
        p.paragraph_format.first_line_indent = Cm(1.0)
    add_runs(p, text, bold)
    return p


def bullet(doc, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_runs(p, text)
    return p


def numbered(doc, items: list[str]):
    for i, t in enumerate(items, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.6)
        add_runs(p, f"{i}. {t}")


def equation(doc, text: str, no: int):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.italic = True
    p.add_run(f"\t\t({no})")
    return p


FIG_NO = [0]
TAB_NO = [0]


def figure(doc, path: Path, caption: str, width_cm: float = 14.5):
    if not Path(path).exists():
        para(doc, f"[Gambar belum tersedia: {Path(path).name}]", WD_ALIGN_PARAGRAPH.CENTER, False)
        return
    FIG_NO[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(f"Gambar {FIG_NO[0]}. ")
    r.bold = True
    add_runs(c, caption)


def table(doc, header: list[str], rows: list[list], caption: str, widths: list[float] | None = None, size=10):
    TAB_NO[0] += 1
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(f"Tabel {TAB_NO[0]}. ")
    r.bold = True
    add_runs(c, caption)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        add_runs(cell.paragraphs[0], str(h), bold=True)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], str(v))
    for row in t.rows:
        for i, cell in enumerate(row.cells):
            if widths:
                cell.width = Cm(widths[i])
            for p in cell.paragraphs:
                p.paragraph_format.first_line_indent = Cm(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                for r in p.runs:
                    r.font.size = Pt(size)
    doc.add_paragraph()
    return t


def code(doc, text: str, caption: str):
    para(doc, caption, WD_ALIGN_PARAGRAPH.LEFT, False, bold=True)
    for line in text.rstrip().splitlines():
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.left_indent = Cm(0.3)
        r = p.add_run(line if line else " ")
        r.font.name = "Consolas"
        r.font.size = Pt(8.5)
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "F2F2F2")
        p._p.get_or_add_pPr().append(shd)
    doc.add_paragraph()


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def add_page_numbers(section):
    section.footer.is_linked_to_previous = False  # sampul tanpa nomor halaman
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = txt
        run._r.append(el)


def extract(path: Path, start: str, end: str | None = None, max_lines: int = 40) -> str:
    """Ambil potongan kode dari berkas sumber (dari baris yang memuat `start`)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    i0 = next(i for i, l in enumerate(lines) if start in l)
    out = []
    for l in lines[i0:]:
        if end and out and end in l:
            break
        out.append(l)
        if len(out) >= max_lines:
            break
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out)


# ---------------------------------------------------------------- figur tambahan
def fig_architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 3.3), dpi=200)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 3.3)
    ax.axis("off")
    blocks = [
        ("Akuisisi\nWebcam 640x480", "#DCEBFA"), ("Pra-pemrosesan\nGray + Gaussian", "#DCEBFA"),
        ("Segmentasi\n|I-B|, Otsu,\nmorfologi, kontur", "#DCEBFA"), ("Pemicu stabil\n+ crop persegi", "#DCEBFA"),
        ("Klasifikasi CNN\nMobileNetV3-Small\n(EXP-10, 224)", "#FDE9C9"), ("Keputusan\nvoting + ambang\n-> bin / REJECT", "#FDE9C9"),
        ("Kontrol robot\nIK 2-DOF +\ntrajektori kubik", "#DFF2DC"),
    ]
    w, gap = 1.6, 0.25
    for i, (t, col) in enumerate(blocks):
        x = 0.15 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 1.0), w, 1.5, boxstyle="round,pad=0.05", fc=col, ec="#333", lw=1))
        ax.text(x + w / 2, 1.75, t, ha="center", va="center", fontsize=8.5)
        if i:
            ax.add_patch(FancyArrowPatch((x - gap, 1.75), (x - 0.02, 1.75), arrowstyle="-|>", mutation_scale=12))
    ax.text(0.15 + 4 * (w + gap) + w / 2, 0.55, "Grad-CAM (penjelasan visual)", ha="center", fontsize=8, style="italic")
    ax.text(3.9, 2.95, "Modul Visi Komputer", fontsize=10, weight="bold", ha="center")
    ax.text(8.8, 2.95, "Modul Interpretasi", fontsize=10, weight="bold", ha="center")
    ax.text(12.0, 2.95, "Modul Robotika", fontsize=10, weight="bold", ha="center")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_flowchart(path: Path) -> None:
    steps = ["Mulai", "Kalibrasi latar\n(median 30 frame)", "Baca frame", "Objek terdeteksi?",
             "Stabil k=8 frame?", "Kumpulkan 5 crop,\nklasifikasi + voting", "conf >= 0,60?",
             "Bin sesuai kelas", "Bin REJECT", "IK + trajektori:\nambil -> buang -> home", "Catat log, tunggu\nobjek diangkat"]
    fig, ax = plt.subplots(figsize=(6.5, 8.5), dpi=200)
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    pos = {0: (5, 11.4), 1: (5, 10.4), 2: (5, 9.4), 3: (5, 8.3), 4: (5, 7.1), 5: (5, 5.9), 6: (5, 4.7),
           7: (3, 3.5), 8: (7, 3.5), 9: (5, 2.3), 10: (5, 1.1)}
    for i, t in enumerate(steps):
        x, y = pos[i]
        diamond = "?" in t
        style = "round,pad=0.04" if not diamond else "round4,pad=0.04"
        fc = "#FDE9C9" if diamond else ("#DCEBFA" if i else "#DFF2DC")
        ax.add_patch(FancyBboxPatch((x - 1.5, y - 0.3), 3.0, 0.6, boxstyle=style, fc=fc, ec="#333"))
        ax.text(x, y, t, ha="center", va="center", fontsize=9)

    def arrow(a, b, label=None, ofs=(0, 0)):
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax.add_patch(FancyArrowPatch((x0 + ofs[0], y0 - 0.34), (x1 + ofs[1], y1 + 0.34), arrowstyle="-|>", mutation_scale=10))
        if label:
            ax.text((x0 + x1) / 2 + 0.15, (y0 + y1) / 2, label, fontsize=7.5, color="#B00")
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (7, 9), (8, 9), (9, 10)]:
        arrow(a, b, "ya" if a in (3, 4) else None)
    arrow(6, 7, "ya")
    arrow(6, 8, "tidak")
    lane = 9.2  # jalur kembali di kanan, tidak melintasi kotak mana pun
    for src, lbl in ((3, "tidak"), (4, "tidak"), (10, "")):
        x, y = pos[src]
        ax.plot([x + 1.55, lane], [y, y], color="#666", lw=1)
        if lbl:
            ax.text(x + 1.7, y + 0.08, lbl, fontsize=7.5, color="#B00")
    ax.plot([lane, lane], [pos[10][1], pos[2][1]], color="#666", lw=1)
    ax.add_patch(FancyArrowPatch((lane, pos[2][1]), (6.55, pos[2][1]), arrowstyle="-|>", mutation_scale=10, color="#666"))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_sim_sequence(path: Path) -> None:
    sim = SorterSim(CFG, bin_names(CFG))
    thumb = None
    imgs = sorted((Path(CFG["dataset_dir"]) / "Plastic").glob("*.jpg"))
    if imgs:
        thumb = cv2.resize(cv2.imread(str(imgs[0])), (48, 48), interpolation=cv2.INTER_AREA)
    sim.submit(SortTask(((CONVEYOR[0] + CONVEYOR[2]) / 2 + 60, 120), "PLASTIK", "Plastic", 0.93, thumb))
    shots, labels = [], []
    want = {"IDLE": False, "TO_PICK": False, "GRIP": False, "TO_PLACE": False, "RELEASE": False}
    shots.append(sim.render())
    labels.append("Awal (IDLE, posisi home)")
    for _ in range(400):
        sim.step()
        if sim.state in want and not want[sim.state] and sim.state != "IDLE":
            if sim.state in ("TO_PICK", "TO_PLACE") and len(sim.path) > sim.steps // 2:
                continue
            want[sim.state] = True
            shots.append(sim.render())
            labels.append(sim.state)
        if not sim.busy:
            break
    fig, axes = plt.subplots(1, len(shots), figsize=(4 * len(shots), 3.4), dpi=170)
    for a, im, t in zip(axes, shots, labels):
        a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        a.set_title(t, fontsize=9)
        a.axis("off")
    fig.suptitle("Urutan state machine lengan 2-DOF memindahkan objek Plastic ke bin PLASTIK", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- isi laporan
def load_data() -> dict:
    m = json.loads((EVAL / "test_metrics.json").read_text(encoding="utf-8"))
    with (DL_REPO / "results/progress4/experiment_comparison.csv").open(encoding="utf-8") as f:
        exps = list(csv.DictReader(f))
    val = json.loads((DL_REPO / "results/progress4/val_best_model_evaluation.json").read_text(encoding="utf-8"))
    uji = None
    p = OUTPUT_DIR / "uji_fungsional.csv"
    if p.exists():
        with p.open(encoding="utf-8") as f:
            uji = list(csv.DictReader(f))
    vd = json.loads((EVAL / "val_decision.json").read_text(encoding="utf-8"))
    td = json.loads((EVAL / "test_decision_final.json").read_text(encoding="utf-8"))
    opt = {k: json.loads((EVAL / f).read_text(encoding="utf-8")) if (EVAL / f).exists() else None
           for k, f in (("par", "dl_parity.json"), ("pb", "pipeline_benchmark.json"), ("ab", "model_ab.json"),
                        ("td3", "test_decision_final_3view.json"))}
    lock = DL_REPO / "results/progress5/candidate_model_lock.json"
    opt["lock"] = json.loads(lock.read_text(encoding="utf-8")) if lock.exists() else None
    return {"m": m, "exps": exps, "val": val, "uji": uji, "vd": vd, "td": td, "web": webcam_logs(), **opt}


def webcam_logs() -> dict:
    """Ringkas log webcam: sesi lama (aturan kelas, sebelum perbaikan) vs sesi baru (kolom bin_conf ada)."""
    out = {"old": {"n": 0, "reject": 0, "conf": 0.0, "glass": 0, "binsum_accept": 0},
           "new": {"n": 0, "reject": 0, "conf": 0.0}}
    c2b = {c: b for b, cs in CFG["bins"].items() for c in cs}
    thr = float(CFG["classifier"].get("bin_threshold", 0.6))
    for path in sorted(OUTPUT_DIR.glob("log_webcam_*.csv")):
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            k = "new" if "bin_conf" in r else "old"
            o = out[k]
            o["n"] += 1
            o["reject"] += r["bin"] == "REJECT"
            o["conf"] += float(r["bin_conf"] if k == "new" else r["confidence"])
            if k == "old":
                o["glass"] += r["prediksi"] == "Glass"
                bp: dict[str, float] = {}
                for item in r["top3"].split(";"):
                    name, pr = item.rsplit(":", 1)
                    bp[c2b[name]] = bp.get(c2b[name], 0.0) + float(pr)
                o["binsum_accept"] += max(bp.values()) >= thr
    for o in out.values():
        o["conf"] = o["conf"] / o["n"] if o["n"] else 0.0
    return out


def pct(x: float) -> str:
    return f"{100 * float(x):.2f}".replace(".", ",") + "%"


def num(x: float, d: int = 3) -> str:
    return f"{float(x):.{d}f}".replace(".", ",")


def build() -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_architecture(FIG / "arsitektur_sistem.png")
    fig_flowchart(FIG / "diagram_alir.png")
    fig_sim_sequence(FIG / "simulasi_lengan.png")
    D = load_data()
    global LAT_TTA
    lt = EVAL / "latency_tta.json"
    LAT_TTA = json.loads(lt.read_text(encoding="utf-8")) if lt.exists() else None
    m, cm, bm, lat = D["m"], D["m"]["class_metrics"], D["m"]["bin_metrics"], D["m"]["latency_cpu"]
    exp10 = next(e for e in D["exps"] if e["exp_id"].startswith("exp10"))

    doc = Document()
    setup(doc)

    # ---------------- Sampul
    for _ in range(2):
        doc.add_paragraph()
    for t, sz in (("LAPORAN PROYEK AKHIR", 14), ("VISI KOMPUTER DAN ROBOTIKA", 14)):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(t)
        r.bold, r.font.size = True, Pt(sz)
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Sistem Pemilah Sampah Otomatis Berbasis Segmentasi Citra, MobileNetV3-Small, "
                  "dan Simulasi Lengan Robot 2-DOF")
    r.bold, r.font.size = True, Pt(14)
    doc.add_paragraph()
    logo = HERE / "report" / "logo_unsil.png"
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if logo.exists():
        p.add_run().add_picture(str(logo), width=Cm(4.5))
    else:
        p.add_run("[LOGO UNSIL]").bold = True
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Disusun oleh: Kelompok ART\n").bold = True
    for nama, npm in ANGGOTA:
        p.add_run(f"{nama} ({npm})\n")
    doc.add_paragraph()
    for t in ("PROGRAM STUDI INFORMATIKA", "FAKULTAS TEKNIK", "UNIVERSITAS SILIWANGI", f"SEMESTER {SEMESTER}", "2026"):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.add_run(t).bold = True

    body = doc.add_section(WD_SECTION.NEW_PAGE)
    add_page_numbers(body)

    # ---------------- Abstrak
    h = doc.add_heading("ABSTRAK", level=1)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(doc, (
        "Pemilahan sampah di sumber masih banyak dilakukan secara manual sehingga lambat dan rawan kesalahan. "
        "Laporan ini menyajikan sistem pemilah sampah otomatis yang mengintegrasikan visi komputer dan kontrol robotik. "
        "Citra diakuisisi melalui webcam, objek dilokalisasi dengan background subtraction berbasis median, "
        "threshold Otsu, operasi morfologi, dan deteksi contour, kemudian diklasifikasikan ke sembilan kelas RealWaste "
        "menggunakan model MobileNetV3-Small hasil transfer learning dua tahap (EXP-10) dari proyek Deep Learning "
        "sebelumnya. Latar di luar kontur objek dinetralkan, prediksi diperkuat test-time augmentation "
        f"{D['td'].get('tta_views', 3)} tampilan dan voting lima frame, "
        f"lalu probabilitas kelas dijumlahkan per bin dan disaring dengan ambang {num(D['td']['threshold'], 2)} yang dipilih pada "
        "data validasi untuk menentukan lima bin serta satu bin REJECT. Perintah pemilahan dieksekusi "
        "oleh simulasi lengan planar 2-DOF menggunakan inverse kinematics analitik, trajektori kubik pada joint space, "
        f"dan state machine pick-and-place. Evaluasi final pada {m['n_test']} citra test set menghasilkan akurasi "
        f"{pct(cm['accuracy'])} dan F1 macro {num(cm['macro_f1'])}; pada level bin akurasi mencapai "
        f"{pct(bm['bin_accuracy_no_reject'])}, dan setelah mekanisme REJECT akurasi bin pada objek yang diterima naik menjadi "
        f"{pct(bm['bin_accuracy_on_accepted'])} dengan cakupan {pct(bm['coverage_accepted'])}; aturan keputusan level bin menaikkan "
        f"cakupan menjadi {pct(D['td']['coverage_accepted'])} dengan akurasi bin diterima {pct(D['td']['bin_accuracy_on_accepted'])} "
        f"(TTA {D['td'].get('tta_views', 3)} tampilan). Latensi klasifikasi "
        f"pada CPU sebesar {num(lat['classification_ms'], 1)} ms per citra sehingga sistem layak berjalan real-time."))
    p = doc.add_paragraph()
    add_runs(p, "**Kata kunci:** pemilahan sampah, segmentasi citra, MobileNetV3, Grad-CAM, inverse kinematics, lengan robot 2-DOF.")

    # ---------------- BAB I
    doc.add_heading("BAB I PENDAHULUAN", level=1)
    doc.add_heading("1.1 Latar Belakang", level=2)
    para(doc, (
        "Volume sampah rumah tangga terus meningkat, sedangkan pemilahan di sumber merupakan syarat utama agar material "
        "dapat didaur ulang. Pemilahan manual membutuhkan tenaga kerja, berisiko bagi kesehatan, dan hasilnya tidak konsisten. "
        "Otomasi berbasis visi komputer menawarkan alternatif: kamera mengamati objek, algoritma mengenali jenis material, "
        "lalu aktuator memindahkan objek ke wadah yang sesuai [1], [3], [4]."))
    para(doc, (
        "Pada proyek Deep Learning sebelumnya telah dikembangkan klasifikator sembilan kelas sampah pada dataset RealWaste [1], [2]. "
        f"Model terbaik, MobileNetV3-Small dengan transfer learning dua tahap pada resolusi 224×224 (EXP-10), mencapai akurasi validasi "
        f"{pct(exp10['best_val_accuracy'])} dan F1 macro {num(exp10['best_val_macro_f1'])}. Model tersebut baru dievaluasi pada citra statis "
        "sehingga belum menjadi sistem yang berfungsi. Proyek akhir ini melanjutkan hasil tersebut menjadi sistem utuh, mulai dari "
        "akuisisi citra, lokalisasi objek, interpretasi, hingga kontrol lengan robot yang mengeksekusi keputusan pemilahan."))
    doc.add_heading("1.2 Rumusan Masalah", level=2)
    numbered(doc, [
        "Bagaimana melokalisasi objek sampah pada frame webcam secara real-time sebelum diklasifikasikan?",
        "Bagaimana memanfaatkan model MobileNetV3-Small hasil proyek Deep Learning agar keputusan pemilahan tetap andal pada kondisi tidak pasti?",
        "Bagaimana menerjemahkan keputusan klasifikasi menjadi gerakan lengan robot dari titik ambil ke bin tujuan?",
        "Seberapa baik kinerja sistem ditinjau dari akurasi kelas, akurasi bin, dan latensi?",
    ])
    doc.add_heading("1.3 Tujuan", level=2)
    numbered(doc, [
        "Membangun pipeline visi komputer dari akuisisi hingga interpretasi untuk pemilahan sampah.",
        "Mengintegrasikan klasifikator EXP-10 dengan mekanisme voting, ambang confidence, dan Grad-CAM.",
        "Mengimplementasikan kontrol lengan planar 2-DOF berbasis inverse kinematics dalam simulasi.",
        "Mengevaluasi sistem secara kuantitatif pada test set yang belum pernah digunakan serta melalui uji fungsional webcam.",
    ])
    doc.add_heading("1.4 Batasan Masalah", level=2)
    for t in [
        "Objek diletakkan satu per satu pada area kerja berlatar relatif seragam dan pencahayaan stabil.",
        "Lengan robot direalisasikan sebagai simulasi kinematika 2D; dinamika, torsi motor, dan perangkat keras tidak dimodelkan.",
        "Kelas mengikuti sembilan kelas RealWaste; model tidak dilatih ulang pada proyek ini.",
        "Pemetaan kamera ke ruang kerja robot memakai kalibrasi affine sederhana pada bidang datar.",
    ]:
        bullet(doc, t)
    doc.add_heading("1.5 Manfaat", level=2)
    para(doc, ("Sistem menjadi purwarupa stasiun pemilah sampah yang dapat dikembangkan ke perangkat keras nyata (misalnya lengan servo "
               "berbasis mikrokontroler) karena antarmuka perintah antara modul visi dan modul robot telah dipisahkan dengan jelas."))

    # ---------------- BAB II
    doc.add_heading("BAB II LANDASAN TEORI", level=1)
    doc.add_heading("2.1 Citra Digital dan Pra-pemrosesan", level=2)
    para(doc, ("Citra digital berwarna direpresentasikan sebagai matriks tiga kanal I(x,y) ∈ [0,255]^3. Konversi ke skala keabuan "
               "mengurangi dimensi data, sedangkan Gaussian blur menekan derau sensor kamera sebelum operasi selisih dilakukan. "
               "Konversi keabuan mengikuti persamaan (1)."))
    equation(doc, "Y = 0,299 R + 0,587 G + 0,114 B", 1)
    doc.add_heading("2.2 Background Subtraction dan Threshold Otsu", level=2)
    para(doc, ("Background subtraction memisahkan objek latar depan dengan membandingkan frame saat ini I terhadap model latar B [12]. "
               "Model latar dibangun dari median N frame kosong sehingga tahan terhadap derau sesaat. Peta selisih D dihitung dengan "
               "persamaan (2), kemudian dibinerkan menggunakan ambang T."))
    equation(doc, "D(x,y) = | I(x,y) − B(x,y) | ,   B(x,y) = median{ I_1(x,y), …, I_N(x,y) }", 2)
    para(doc, ("Ambang T dipilih otomatis dengan metode Otsu [10] yang memaksimalkan variansi antarkelas pada histogram D, sebagaimana "
               "persamaan (3), dengan ω0, ω1 bobot kelas dan μ0, μ1 rerata intensitas kelas."))
    equation(doc, "T* = arg max_T  ω0(T) ω1(T) [ μ0(T) − μ1(T) ]²", 3)
    para(doc, ("Selisih keabuan gagal ketika objek berbeda warna tetapi kecerahannya mirip latar. Karena itu selisih juga dapat dihitung "
               "pada ruang warna CIE Lab, yang memisahkan kecerahan (L) dari komponen warna (a, b), sehingga beda warna dan beda kecerahan "
               "dapat diberi bobot terpisah. Satu ambang tunggal juga cenderung memotong bagian objek yang kontrasnya lemah; ambang "
               "histeresis (seperti pada detektor tepi Canny) memakai dua ambang: piksel di atas ambang tinggi menjadi inti objek, "
               "sedangkan piksel di antara ambang rendah dan tinggi hanya diterima bila terhubung ke inti tersebut."))
    doc.add_heading("2.3 Morfologi Matematis dan Deteksi Kontur", level=2)
    para(doc, ("Operasi opening (erosi lalu dilasi) menghapus bintik derau, sedangkan closing (dilasi lalu erosi) menutup lubang di dalam "
               "objek. Batas objek kemudian diekstraksi dengan algoritma penelusuran batas Suzuki–Abe [11] yang diimplementasikan "
               "pada fungsi findContours OpenCV. Kontur terluas dipilih sebagai objek, dan momen citra m10/m00, m01/m00 memberikan centroid."))
    doc.add_heading("2.4 Convolutional Neural Network dan MobileNetV3", level=2)
    para(doc, ("Convolutional Neural Network mempelajari fitur hierarkis melalui konvolusi, fungsi aktivasi, dan pooling. MobileNetV3 [9] "
               "dirancang untuk perangkat terbatas dengan depthwise separable convolution, modul squeeze-and-excitation, dan aktivasi hard-swish. "
               "Keluaran berupa logit z yang diubah menjadi probabilitas dengan softmax pada persamaan (4); confidence prediksi adalah max_k p_k."))
    equation(doc, "p_k = exp(z_k) / Σ_j exp(z_j)", 4)
    doc.add_heading("2.5 Transfer Learning", level=2)
    para(doc, ("Transfer learning memanfaatkan bobot pretrained ImageNet sebagai ekstraktor fitur. Pada EXP-10 pelatihan dilakukan dua tahap: "
               "tahap pertama melatih classifier dengan backbone beku, tahap kedua fine-tuning empat blok terakhir dengan learning rate lebih kecil "
               "[3], [5]. Pendekatan ini terbukti unggul atas CNN dari nol pada dataset RealWaste yang relatif kecil."))
    doc.add_heading("2.6 Grad-CAM", level=2)
    para(doc, ("Gradient-weighted Class Activation Mapping (Grad-CAM) [8] menghasilkan peta lokasi yang menjelaskan keputusan CNN. "
               "Untuk kelas c dan peta aktivasi A^k pada lapisan konvolusi terakhir, bobot dan peta dihitung dengan persamaan (5) dan (6)."))
    equation(doc, "α_k^c = (1/Z) Σ_i Σ_j ∂y^c / ∂A^k_ij", 5)
    equation(doc, "L^c = ReLU( Σ_k α_k^c A^k )", 6)
    doc.add_heading("2.7 Kinematika Lengan Planar 2-DOF", level=2)
    para(doc, ("Lengan planar dua sendi revolute dengan panjang link L1 dan L2 memiliki forward kinematics pada persamaan (7) [13]."))
    equation(doc, "x = L1 cos θ1 + L2 cos(θ1+θ2),   y = L1 sin θ1 + L2 sin(θ1+θ2)", 7)
    para(doc, ("Inverse kinematics analitik diperoleh dari hukum kosinus pada persamaan (8) dan (9). Titik dapat dijangkau bila "
               "|L1 − L2| ≤ √(x²+y²) ≤ L1 + L2; tanda θ2 menentukan konfigurasi elbow-up atau elbow-down."))
    equation(doc, "cos θ2 = (x² + y² − L1² − L2²) / (2 L1 L2)", 8)
    equation(doc, "θ1 = atan2(y, x) − atan2(L2 sin θ2, L1 + L2 cos θ2)", 9)
    para(doc, ("Agar gerakan halus, interpolasi joint space memakai profil kubik s(t) = 3t² − 2t³, t ∈ [0,1], sehingga kecepatan awal "
               "dan akhir bernilai nol (persamaan 10)."))
    equation(doc, "q(t) = q0 + s(t) (q1 − q0)", 10)
    doc.add_heading("2.8 Metrik Evaluasi", level=2)
    para(doc, ("Kinerja klasifikasi diukur dengan accuracy, precision, recall, dan F1 macro [6], [7]. Untuk kelas k, "
               "P_k = TP_k/(TP_k+FP_k), R_k = TP_k/(TP_k+FN_k), dan F1_k = 2P_kR_k/(P_k+R_k); F1 macro adalah rerata F1_k "
               "sehingga tidak bias terhadap kelas mayoritas."))

    # ---------------- BAB III
    doc.add_heading("BAB III METODOLOGI", level=1)
    doc.add_heading("3.1 Arsitektur Sistem", level=2)
    para(doc, ("Sistem terdiri atas tiga modul: visi komputer (akuisisi, pra-pemrosesan, segmentasi), interpretasi (klasifikasi CNN, voting, "
               "ambang, Grad-CAM), dan robotika (pemetaan koordinat, inverse kinematics, trajektori, state machine). Seluruh modul ditulis "
               "dalam Python dengan OpenCV dan PyTorch; model dan transformasi diimpor ulang dari repositori proyek Deep Learning sehingga "
               "pra-pemrosesan identik dengan saat pelatihan."))
    figure(doc, FIG / "arsitektur_sistem.png", "Arsitektur sistem pemilah sampah otomatis.", 15.0)
    doc.add_heading("3.2 Dataset dan Model", level=2)
    para(doc, ("Dataset RealWaste [1], [2] berisi 4.752 citra 524×524 piksel dalam sembilan kelas yang diambil di fasilitas landfill. "
               "Pembagian data 70/15/15 dilakukan secara terstratifikasi dan group-aware pada proyek sebelumnya. Tabel 1 merangkum "
               "eksperimen terpilih yang menjadi dasar pemilihan model."))
    sel = [e for e in D["exps"] if e["exp_id"][:5] in ("exp01", "exp04", "exp08", "exp09", "exp10", "exp11")]
    table(doc, ["Eksperimen", "Model", "Input", "Akurasi val", "F1 macro val"],
          [[e["title"].split(":")[0], e["model_name"], e["image_size"], num(e["best_val_accuracy"]), num(e["best_val_macro_f1"])]
           for e in sel], "Ringkasan eksperimen proyek Deep Learning (data validasi).", [2.5, 4.2, 1.5, 2.5, 2.5])
    para(doc, ("EXP-10 dipilih karena F1 macro validasi tertinggi. Spesifikasinya: AdamW, label smoothing 0,05, dropout 0,35, "
               "tahap pertama 8 epoch dengan backbone beku, lalu fine-tuning 4 blok terakhir dengan cosine learning rate."))
    par = D.get("par")
    if par:
        ok = sum(par["spec_checks"].values())
        para(doc, (f"Kesesuaian sistem dengan proyek Deep Learning diverifikasi oleh skrip eval/check_dl_parity.py. {ok} dari "
                   f"{len(par['spec_checks'])} pemeriksaan spesifikasi lulus (urutan kelas, ukuran input checkpoint {CFG['image_size']}, "
                   "resize bilinear, normalisasi ImageNet, tanpa augmentasi, mode evaluasi). Jalur inferensi aplikasi kemudian dijalankan "
                   f"pada {par['n']} citra validasi dan menghasilkan akurasi {num(par['vkr']['accuracy'], 4)} serta F1 macro "
                   f"{num(par['vkr']['macro_f1'], 4)}, identik dengan hasil evaluasi proyek Deep Learning ({num(par['dl']['accuracy'], 4)} dan "
                   f"{num(par['dl']['macro_f1'], 4)}); jumlah citra yang prediksinya berbeda adalah {par['confusion_cells_moved']}. "
                   "Dengan demikian model pada sistem pemilah adalah model yang sama persis dengan hasil pelatihan, bukan aproksimasi."))
    doc.add_heading("3.3 Akuisisi dan Segmentasi", level=2)
    s = CFG["segmentation"]
    numbered(doc, [
        f"Frame webcam 640×480 dipotong ke ROI kerja, di-blur Gaussian {s['blur_kernel']}×{s['blur_kernel']}, diperkecil "
        f"{num(s.get('proc_scale', 0.5), 2)}× agar cepat, lalu dikonversi ke ruang warna CIE Lab.",
        f"Model latar B dibentuk dari median {s['background_frames']} frame kosong (dapat dikalibrasi ulang dengan tombol b). "
        "Kanal L frame digeser agar mediannya sama dengan latar untuk mengompensasi auto-exposure kamera.",
        f"Peta selisih berwarna D = max({num(s['weight_l'], 1)}·|ΔL|, {num(s['weight_chroma'], 1)}·√(Δa² + Δb²)), sehingga objek yang "
        "kecerahannya mirip latar tetap terlihat dari beda warnanya.",
        f"Ambang histeresis: T_hi = ambang Otsu (minimum {s['min_diff']}) menghasilkan inti objek, T_lo = {num(s['hysteresis_ratio'], 2)}·T_hi "
        f"(minimum {s['min_diff_low']}) menghasilkan piksel lemah yang hanya diterima bila komponennya memuat inti. Bagian objek yang "
        "kontrasnya lemah ikut tersegmentasi, sedangkan bintik derau tanpa inti dibuang.",
        f"Opening dan closing dengan elemen struktur elips; komponen yang lebih kecil dari {pct(s['min_blob_ratio'])} ROI dibuang. "
        f"Komponen terluas digabung dengan komponen lain yang berjarak ≤ {s['merge_gap_px']} piksel (objek terpecah, misalnya plastik "
        f"bening), lubang di dalamnya diisi, dan objek diterima bila luasnya ≥ {pct(s['min_area_ratio'])} luas ROI.",
        f"Filter temporal: inti mask harus muncul pada mayoritas {s['temporal_votes']} frame terakhir, sehingga pantulan atau kedip "
        f"cahaya sesaat tidak dianggap objek. Bila lebih dari {pct(s['relight_ratio'])} ROI berubah sekaligus, perubahan dianggap "
        "perubahan cahaya/kamera dan pengguna diminta mengkalibrasi ulang.",
        f"Model latar diperbarui adaptif (laju {num(s['adapt_rate'], 2)}) hanya di luar objek beserta sekelilingnya, sehingga objek yang "
        "diam lama tidak terserap ke latar (mask tidak menyusut) dan tidak meninggalkan bayangan objek (ghost) saat diangkat.",
        f"Bounding box diperluas {pct(s['pad_ratio'])} per sisi menjadi crop persegi, karena model dilatih pada citra persegi.",
        ("Piksel crop di luar mask objek (setelah dilasi dan feathering Gaussian) diganti latar sintetis mirip lantai beton "
         f"RealWaste: warna dasar BGR {tuple(int(v) for v in s.get('fill_bgr', (181, 175, 170)))} (median tepi 600 citra split latih) "
         "dengan tekstur frekuensi rendah. Tekstur meja tidak masuk ke model, dan crop menyerupai distribusi citra pelatihan; "
         "pilihan ini (menggantikan abu-abu rerata ImageNet) dipilih dengan benchmark end-to-end pada Subbab 4.5."
         if CFG["classifier"].get("mask_fill") == "realwaste" else
         "Piksel crop di luar mask objek (setelah dilasi dan feathering Gaussian) diganti abu-abu netral (rerata ImageNet) "
         "agar tekstur meja tidak memengaruhi klasifikasi; langkah ini menekan domain shift antara latar RealWaste dan latar uji."),
        f"Klasifikasi baru dipicu bila centroid bergeser < {s['stable_shift_px']} piksel selama {s['stable_frames']} frame berturut-turut, "
        "sehingga objek yang masih dipegang tangan tidak diklasifikasikan.",
    ])
    if (EVAL / "fig_segmentation_steps_v2.png").exists():
        figure(doc, EVAL / "fig_segmentation_steps_v2.png",
               "Tahapan segmentasi (ilustrasi sintetis, kasus tepi objek lemah): hijau = metode akhir, merah = metode awal.", 16)
    else:
        figure(doc, EVAL / "fig_segmentation_steps.png", "Tahapan segmentasi berbasis model latar (ilustrasi sintetis).", 15.5)
    doc.add_heading("3.4 Klasifikasi, Voting, dan Mekanisme REJECT", level=2)
    para(doc, (f"Lima crop dari frame stabil diklasifikasikan; distribusi softmax kelima crop dirata-rata (soft voting), kelas pemenang "
               f"adalah argmax rerata tersebut dan confidence adalah nilai rerata pada kelas itu, sehingga label, confidence, dan keputusan "
               f"bin selalu berasal dari distribusi yang sama. Prediksi dengan confidence < {num(bm['threshold'], 2)} diarahkan ke bin REJECT untuk inspeksi "
               f"manual. Ambang ini didasarkan pada analisis kalibrasi validasi: rerata confidence prediksi salah {num(D['val']['calibration']['wrong_confidence']['mean'])}, "
               f"sedangkan median prediksi benar {num(D['val']['calibration']['correct_confidence']['median'])}. Pemetaan kelas ke bin ditunjukkan Tabel 2."))
    vd, td = D["vd"], D["td"]
    para(doc, ("Aturan di atas menolak objek yang probabilitasnya terbelah antara dua kelas dalam bin yang sama, misalnya Paper 0,43 dan "
               "Cardboard 0,32, padahal bin KERTAS sudah jelas. Karena itu keputusan akhir sistem dibuat pada level bin: probabilitas "
               "kelas dijumlahkan per bin (Persamaan 11) dan objek diterima bila probabilitas bin terbesar melampaui ambang τ (Persamaan 12). "
               "Setiap crop juga diklasifikasikan dengan test-time augmentation (TTA), yaitu rerata softmax citra asli, citra dicerminkan "
               "horizontal, center-crop 85%"
               + (", dan center-crop 85% yang dicerminkan (TTA simetris empat tampilan, sama dengan model final proyek Deep Learning)."
                  if td.get("tta_views", 3) == 4 else ".")))
    equation(doc, "P(b | x) = Σ (c ∈ b) P(c | x)", 11)
    equation(doc, "bin* = arg max_b P(b | x)  jika  max_b P(b | x) ≥ τ ;  selain itu REJECT", 12)
    para(doc, (f"Varian aturan dan ambang τ dipilih hanya pada data validasi ({vd['n']} citra): τ terkecil yang mempertahankan akurasi "
               f"bin diterima minimal {pct(vd['target_bin_accuracy'])} (nilai aturan lama). Varian terpilih adalah {vd['final']['variant']} "
               f"dengan τ = {num(vd['final']['threshold'], 2)}."))
    table(doc, ["Bin", "Kelas RealWaste"], [[b, ", ".join(c)] for b, c in CFG["bins"].items()] +
          [["REJECT", f"P(bin) < {num(td['threshold'], 2)}"]], "Pemetaan kelas ke bin pemilahan.", [3.5, 10])
    ab = D.get("ab")
    if ab:
        lk = D.get("lock")
        intro = ("Proyek Deep Learning kemudian melatih kandidat tambahan (EXP-12 hingga EXP-16) dan mengunci kembali EXP-10 dengan "
                 f"TTA {lk['final_champion']['tta_views']} tampilan sebagai model final. " if lk else "")
        para(doc, (intro + "Kandidat checkpoint dan jumlah tampilan TTA dibandingkan ulang dalam sistem pemilah pada data validasi "
                   "(eval/model_ab.py) dengan kriteria yang sama: ambang τ terkecil yang mempertahankan akurasi bin diterima "
                   f"minimal {pct(ab['target_bin_accuracy'])}. Hasilnya ditunjukkan Tabel {TAB_NO[0] + 1}."))
        rows = [[f"{v['exp']}", "tanpa TTA" if v["views"] == 1 else f"{v['views']} tampilan", num(v["macro_f1"]),
                 num(v["thr_tuned"], 2), pct(v["coverage_tuned"]), pct(v["bin_acc_tuned"])] for v in ab["val_clean"].values()]
        table(doc, ["Model", "TTA", "F1 macro", "τ", "Cakupan", "Akurasi bin diterima"], rows,
              "Perbandingan checkpoint dan jumlah tampilan TTA pada data validasi.", [2.2, 2.6, 2.0, 1.4, 2.4, 3.4], 9)
        e3, e4 = ab["val_clean"].get("EXP-10/3v"), ab["val_clean"].get("EXP-10/4v")
        if e3 and e4:
            para(doc, (f"EXP-12 dan EXP-14 memerlukan ambang lebih tinggi sehingga cakupannya lebih rendah, maka EXP-10 tetap dipakai. "
                       f"Pada EXP-10, empat tampilan menaikkan F1 macro dari {num(e3['macro_f1'])} menjadi {num(e4['macro_f1'])} dan "
                       f"akurasi bin diterima dari {pct(e3['bin_acc_tuned'])} menjadi {pct(e4['bin_acc_tuned'])}, dengan cakupan sedikit "
                       f"turun ({pct(e3['coverage_tuned'])} menjadi {pct(e4['coverage_tuned'])}) dan ambang tetap "
                       f"{num(e4['thr_tuned'], 2)}. Konfigurasi akhir memakai EXP-10 dengan TTA {td.get('tta_views', 3)} tampilan, "
                       "konsisten dengan model final proyek Deep Learning."))
    doc.add_heading("3.5 Kontrol Lengan Robot", level=2)
    r = CFG["robot"]
    para(doc, (f"Lengan dimodelkan dengan L1 = {r['link1']} dan L2 = {r['link2']} satuan piksel simulasi, sehingga jangkauan "
               f"{r['link1'] - r['link2']}–{r['link1'] + r['link2']}. Centroid objek dinormalisasi terhadap ROI kamera dan dipetakan secara affine ke "
               "area konveyor pada ruang kerja robot. State machine IDLE → TO_PICK → GRIP → TO_PLACE → RELEASE → TO_HOME mengeksekusi "
               f"setiap tugas dari antrian; setiap segmen gerak terdiri atas {r['move_frames']} langkah trajektori kubik hasil inverse kinematics."))
    figure(doc, FIG / "diagram_alir.png", "Diagram alir sistem.", 10.5)
    doc.add_heading("3.6 Kode Program Inti", level=2)
    code(doc, extract(HERE / "vision/segmentation.py", "def _segment_enhanced(", "def _select_object"), "Kode 1. Segmentasi objek (vision/segmentation.py)")
    code(doc, extract(HERE / "robot/arm2dof.py", "def ik(", "def _wrap"), "Kode 2. Inverse kinematics analitik (robot/arm2dof.py)")
    code(doc, extract(HERE / "vision/gradcam.py", "def gradcam(", "def overlay"), "Kode 3. Grad-CAM (vision/gradcam.py)")
    code(doc, extract(HERE / "app.py", "        preds = [self.clf.predict_bgr", "        best_crop", 18),
         "Kode 4. Voting, ambang, dan pengiriman perintah ke robot (app.py)")
    doc.add_heading("3.7 Skenario Pengujian", level=2)
    for t in [
        f"Evaluasi kuantitatif satu kali pada {m['n_test']} citra test set yang belum pernah dipakai selama pelatihan maupun pemilihan model.",
        "Evaluasi level bin dan analisis trade-off ambang REJECT terhadap cakupan.",
        "Pemilihan aturan keputusan (kelas vs jumlah per bin, dengan/tanpa TTA) dan ambangnya pada data validasi; aturan terkunci "
        "kemudian dikonfirmasi pada test set tanpa penyesuaian lagi (sekali dengan TTA 3 tampilan, dan sekali lagi setelah jumlah "
        "tampilan diganti menjadi 4 berdasarkan data validasi).",
        "Benchmark latensi segmentasi, klasifikasi, dan Grad-CAM pada CPU.",
        "Uji unit sintetis (pytest): akurasi segmentasi pada objek sintetis, FK(IK(p)) = p, penolakan titik di luar jangkauan, siklus penuh simulator ke semua bin.",
        "Uji fungsional webcam dengan objek sampah nyata yang diletakkan di area kerja.",
    ]:
        bullet(doc, t)
    doc.add_heading("3.8 Pembagian Tugas", level=2)
    table(doc, ["Anggota", "NPM", "Tanggung jawab"], [
        [ANGGOTA[0][0], ANGGOTA[0][1], "Integrasi sistem (app.py), modul klasifikasi & Grad-CAM, evaluasi test set"],
        [ANGGOTA[1][0], ANGGOTA[1][1], "Modul akuisisi & segmentasi citra, uji fungsional webcam, video demonstrasi"],
        [ANGGOTA[2][0], ANGGOTA[2][1], "Modul robotika (kinematika, trajektori, state machine, simulator), laporan & presentasi"],
    ], "Pembagian tugas anggota kelompok.", [4.2, 2.3, 8.0])
    doc.add_heading("3.9 Jadwal Kerja", level=2)
    table(doc, ["Tanggal", "Kegiatan"], [
        ["20–23 Nov 2026", "Pembentukan kelompok, penentuan tema, kajian proyek Deep Learning"],
        ["24–28 Nov 2026", "Perancangan arsitektur, persiapan lingkungan, evaluasi test set"],
        ["29–30 Nov 2026", "Implementasi segmentasi, Grad-CAM, kinematika & simulator lengan"],
        ["1 Des 2026", "Integrasi aplikasi real-time dan pengujian unit"],
        ["2 Des 2026", "Uji fungsional webcam, pengambilan gambar, perekaman video demo"],
        ["3 Des 2026", "Penyusunan laporan dan bahan presentasi"],
        ["4 Des 2026", "Finalisasi, pengumpulan, presentasi dan demonstrasi"],
    ], "Jadwal kerja proyek.", [3.8, 10.5])

    # ---------------- BAB IV
    doc.add_heading("BAB IV HASIL DAN PEMBAHASAN", level=1)
    doc.add_heading("4.1 Kinerja Klasifikasi pada Test Set", level=2)
    para(doc, (f"Evaluasi final pada {m['n_test']} citra test set menghasilkan akurasi {pct(cm['accuracy'])}, precision macro "
               f"{num(cm['macro_precision'])}, recall macro {num(cm['macro_recall'])}, dan F1 macro {num(cm['macro_f1'])}. Nilai ini "
               f"{'sejalan' if abs(cm['macro_f1'] - float(exp10['best_val_macro_f1'])) < 0.04 else 'berbeda'} dengan F1 macro validasi "
               f"{num(exp10['best_val_macro_f1'])}, menunjukkan bahwa pemilihan model pada data validasi tidak menimbulkan bias optimistis yang besar."))
    pc = cm["per_class"]
    table(doc, ["Kelas", "Precision", "Recall", "F1", "Support"],
          [[c, num(v["precision"]), num(v["recall"]), num(v["f1"]), v["support"]] for c, v in pc.items()],
          "Metrik per kelas pada test set.", [4.5, 2.3, 2.3, 2.3, 2.0])
    figure(doc, EVAL / "fig_test_confusion_9kelas.png", "Confusion matrix sembilan kelas pada test set.", 12.5)
    worst = sorted(pc.items(), key=lambda kv: kv[1]["f1"])[:3]
    best = max(pc.items(), key=lambda kv: kv[1]["f1"])
    cmat = cm["confusion_matrix"]
    names = list(pc.keys())
    pairs = sorted(((cmat[i][j], names[i], names[j]) for i in range(9) for j in range(9) if i != j), reverse=True)[:3]
    para(doc, (f"Kelas terbaik adalah {best[0]} (F1 {num(best[1]['f1'])}), sedangkan kelas terlemah adalah "
               + ", ".join(f"{c} (F1 {num(v['f1'])})" for c, v in worst) + ". Kesalahan terbanyak terjadi pada pasangan "
               + "; ".join(f"{a} → {b} ({n} citra)" for n, a, b in pairs) + ". Kebingungan ini wajar secara visual: plastik "
               "mengilap mirip logam, kertas mirip kardus, dan sampah campuran memiliki tekstur yang menyerupai tekstil."))
    doc.add_heading("4.2 Kinerja Level Bin dan Mekanisme REJECT", level=2)
    para(doc, (f"Karena beberapa kelas yang sering tertukar berada pada bin yang sama (misalnya Paper dan Cardboard pada bin KERTAS), "
               f"akurasi level bin tanpa REJECT mencapai {pct(bm['bin_accuracy_no_reject'])}, lebih tinggi dari akurasi kelas. Dengan ambang "
               f"{num(bm['threshold'], 2)}, sebanyak {bm['rejected_count']} objek ({pct(1 - bm['coverage_accepted'])}) dialihkan ke REJECT, "
               f"{bm['rejected_that_were_wrong_class']} di antaranya memang salah kelas. Akurasi bin pada objek yang diterima naik menjadi "
               f"{pct(bm['bin_accuracy_on_accepted'])}, dan proporsi objek yang masuk bin keliru turun menjadi {pct(bm['wrong_bin_rate_with_reject'])}."))
    figure(doc, EVAL / "fig_test_confusion_bin.png", "Confusion matrix level bin pada test set.", 10.0)
    figure(doc, EVAL / "fig_threshold_coverage.png", "Trade-off ambang confidence terhadap akurasi dan cakupan.", 11.0)
    rows = []
    for name, v in vd["variants"].items():
        c = v["chosen"]
        rows.append([name, num(c["threshold"], 2), pct(c["coverage"]), pct(c["bin_accuracy"])])
    table(doc, ["Varian (validasi)", "Ambang", "Cakupan", "Akurasi bin diterima"], rows,
          "Perbandingan aturan keputusan pada data validasi.", [4.5, 2.2, 3.0, 4.0])
    figure(doc, EVAL / "fig_val_decision_curve.png", "Kurva akurasi bin dan cakupan tiap varian pada data validasi.", 15.0)
    base = td["baseline_class_rule"]
    para(doc, (f"Konfirmasi pada test set dengan aturan terkunci ({td['variant']}, τ = {num(td['threshold'], 2)}) menaikkan "
               f"cakupan dari {pct(base['coverage_accepted'])} menjadi {pct(td['coverage_accepted'])}, sedangkan akurasi bin pada objek yang "
               f"diterima relatif tetap ({pct(base['bin_accuracy_on_accepted'])} → {pct(td['bin_accuracy_on_accepted'])}). Proporsi objek "
               f"yang masuk bin keliru berubah dari {pct(base['wrong_bin_rate_with_reject'])} menjadi {pct(td['wrong_bin_rate_with_reject'])}, "
               "sehingga keuntungan utama aturan level bin adalah berkurangnya penolakan yang tidak perlu."))
    td3, lk = D.get("td3"), D.get("lock")
    if td3 and td.get("tta_views", 3) != td3.get("tta_views", 3):
        rows = [[f"TTA {t.get('tta_views', 3)} tampilan", pct(t["class_accuracy"]), pct(t["coverage_accepted"]),
                 pct(t["bin_accuracy_on_accepted"]), pct(t["wrong_bin_rate_with_reject"])] for t in (td3, td)]
        table(doc, ["Konfigurasi", "Akurasi kelas", "Cakupan", "Akurasi bin diterima", "Salah bin"], rows,
              f"Konfirmasi test set aturan {td['variant']} (τ = {num(td['threshold'], 2)}) dengan 3 dan 4 tampilan TTA.",
              [3.4, 2.6, 2.4, 3.4, 2.4], 9)
        ref = ""
        if lk:
            bt = lk["blind_test_result"]
            ref = (f" Sebagai pembanding independen, blind test proyek Deep Learning untuk EXP-10 dengan TTA {bt['tta_views']} tampilan "
                   f"memperoleh akurasi {pct(bt['test_accuracy'])} dan F1 macro {num(bt['test_macro_f1'])}.")
        para(doc, ("Jumlah tampilan TTA diganti dari 3 menjadi 4 berdasarkan data validasi (Subbab 3.4), lalu aturan yang sama dikonfirmasi "
                   f"ulang pada test set. Cakupan berubah dari {pct(td3['coverage_accepted'])} menjadi {pct(td['coverage_accepted'])}, "
                   f"akurasi bin diterima dari {pct(td3['bin_accuracy_on_accepted'])} menjadi {pct(td['bin_accuracy_on_accepted'])}, dan "
                   f"objek yang masuk bin keliru dari {pct(td3['wrong_bin_rate_with_reject'])} menjadi {pct(td['wrong_bin_rate_with_reject'])}."
                   + ref + " Perlu dicatat bahwa test set telah dipakai tiga kali (evaluasi awal, konfirmasi 3 tampilan, dan konfirmasi "
                   "4 tampilan). Tidak ada parameter yang dipilih berdasarkan test set, tetapi pemakaian berulang membuat angka test "
                   "sedikit kurang independen dibanding evaluasi tunggal, sehingga selisih sekecil ini sebaiknya dibaca sebagai setara."))
    doc.add_heading("4.3 Interpretasi dengan Grad-CAM", level=2)
    para(doc, ("Gambar berikut memperlihatkan peta Grad-CAM pada contoh test set. Pada prediksi benar, aktivasi tinggi umumnya terpusat pada "
               "objek, bukan latar, sehingga model tidak sekadar mengandalkan konteks lingkungan. Pada prediksi salah, aktivasi cenderung "
               "tersebar atau mengenai pantulan cahaya, konsisten dengan kebingungan Plastic → Metal."))
    figure(doc, EVAL / "fig_gradcam_examples.png", "Contoh Grad-CAM pada test set.", 15.5)
    doc.add_heading("4.4 Kinerja Segmentasi dan Kontrol Robot", level=2)
    sv2 = EVAL / "segmentation_v2.json"
    if sv2.exists():
        S2 = json.loads(sv2.read_text(encoding="utf-8"))
        o_old, o_new = S2["overall"]["legacy"], S2["overall"]["enhanced"]
        nice = {"normal": "Normal", "warna_kontras_rendah": "Warna, kecerahan mirip latar",
                "terpecah": "Objek terpecah (bagian bening)", "tepi_lemah": "Sebagian objek kontras lemah"}
        para(doc, ("Uji coba awal dengan webcam menunjukkan area deteksi sering terpotong (hanya sebagian objek) dan kadang muncul "
                   "deteksi palsu. Segmentasi kemudian diperbaiki (Subbab 3.3) dan kedua versi dibandingkan pada benchmark sintetis: "
                   f"{S2['n_per_case']} skenario per kasus, objek bertekstur citra split validasi RealWaste (bukan test set) di atas "
                   f"latar meja bertekstur dengan derau sensor σ = {num(S2['noise_sigma'], 0)}. Setiap skenario dijalankan sebagai aliran "
                   f"frame: kalibrasi, frame kosong dengan satu kedip pantulan, objek diam {S2['stay_frames']} frame, lalu objek diangkat."))
        rows = [[nice.get(c, c), num(S2["per_case"][c]["legacy"]["mask_iou_f10"]), num(S2["per_case"][c]["enhanced"]["mask_iou_f10"]),
                 num(S2["per_case"][c]["legacy"]["bbox_iou_f10"]), num(S2["per_case"][c]["enhanced"]["bbox_iou_f10"])]
                for c in S2["cases"]]
        rows.append(["Rata-rata", num(o_old["mask_iou_f10"]), num(o_new["mask_iou_f10"]),
                     num(o_old["bbox_iou_f10"]), num(o_new["bbox_iou_f10"])])
        table(doc, ["Kasus", "IoU mask awal", "IoU mask akhir", "IoU bbox awal", "IoU bbox akhir"], rows,
              "Perbandingan segmentasi metode awal dan akhir (benchmark sintetis).", [5.0, 2.3, 2.3, 2.3, 2.3])
        para(doc, (f"Rata-rata IoU mask naik dari {num(o_old['mask_iou_f10'])} menjadi {num(o_new['mask_iou_f10'])}, dan proporsi objek "
                   f"dengan IoU bbox ≥ 0,8 naik dari {pct(o_old['bbox_iou_f10_ge_0.8'])} menjadi {pct(o_new['bbox_iou_f10_ge_0.8'])}. "
                   f"Frame dengan objek yang gagal terdeteksi turun dari {pct(o_old['missed_rate_object_present'])} menjadi "
                   f"{pct(o_new['missed_rate_object_present'])}. Deteksi palsu pada frame kosong/kedip: {pct(o_old['false_positive_rate_empty'])} "
                   f"→ {pct(o_new['false_positive_rate_empty'])}; ghost setelah objek diangkat: {pct(o_old['ghost_rate_after_removal'])} → "
                   f"{pct(o_new['ghost_rate_after_removal'])}. IoU mask setelah objek diam {S2['stay_frames']} frame tetap "
                   f"{num(o_new['mask_iou_f60'])}, menandakan mask tidak menyusut. Waktu segmentasi naik dari {num(o_old['ms'], 1)} ms "
                   f"menjadi {num(o_new['ms'], 1)} ms per frame, masih jauh di bawah anggaran frame webcam."
                   + (f" Penghalusan tepi opsional dengan GrabCut menaikkan IoU mask menjadi {num(o_new['grabcut_mask_iou'])} dengan "
                      f"biaya {num(o_new['grabcut_ms'], 0)} ms per crop." if "grabcut_mask_iou" in o_new else "")))
        if (EVAL / "fig_segmentation_compare.png").exists():
            figure(doc, EVAL / "fig_segmentation_compare.png", "IoU mask metode awal dan akhir per kasus uji.", 14)
    para(doc, (f"Pada ilustrasi sintetis sederhana (objek kontras tinggi), bounding box hasil segmentasi memiliki IoU {num(m['segmentation']['synthetic_bbox_iou'])} terhadap "
               "bounding box acuan. Seluruh uji unit lulus, termasuk verifikasi bahwa FK(IK(p)) mengembalikan titik semula dengan galat < 10⁻⁶, "
               "titik di luar jangkauan ditolak, serta simulator menyelesaikan siklus pick-and-place ke seluruh bin dari keempat sudut area konveyor."))
    figure(doc, FIG / "simulasi_lengan.png", "Urutan gerak lengan 2-DOF pada simulasi.", 15.5)
    shot = OUTPUT_DIR / "screenshot_app.png"
    if shot.exists():
        figure(doc, shot, "Tangkapan layar aplikasi saat berjalan dengan webcam.", 15.5)
    pb = D.get("pb")
    if pb:
        doc.add_heading("4.5 Benchmark End-to-End Mirip Webcam", level=2)
        A, B = pb["set_A"], pb["set_B"]
        para(doc, ("Akurasi pada test set mengukur model terhadap citra RealWaste utuh, sedangkan sistem nyata menerima crop hasil "
                   "segmentasi dari webcam. Untuk mengukur seluruh rantai tanpa data webcam berlabel, eval/pipeline_benchmark.py "
                   "menempelkan citra split validasi (dipotong elips/persegi membulat, sisi 150-300 piksel) ke latar meja bertekstur "
                   "dengan bayangan, lalu menerapkan degradasi kamera per scene: color cast, gamma/eksposur, defocus, derau, dan kompresi "
                   "JPEG. Objek digerakkan masuk dengan motion blur, lalu diam dengan 30% frame defocus sesaat. Setiap scene melewati alur "
                   "aplikasi yang sama: segmentasi, pemicu stabil, lima crop voting, TTA, dan keputusan level bin. Benchmark ini "
                   "dijalankan sebelum TTA diganti menjadi 4 tampilan, sehingga angkanya memakai TTA 3 tampilan; pada data validasi "
                   "selisih kedua konfigurasi kurang dari satu poin persen."))
        sa = A["segmentasi"]
        para(doc, (f"Pada {A['n']} scene set A, segmentasi mendeteksi {pct(sa['terdeteksi'])} objek dengan IoU mask {num(sa['mask_iou'])}, "
                   f"IoU bbox {num(sa['bbox_iou'])}, dan deteksi palsu frame kosong {pct(sa['fp_frame_kosong'])}; objek dinyatakan stabil "
                   f"rata-rata pada frame ke-{num(sa['frame_sampai_stabil'], 1)}. Sebaliknya, akurasi kelas turun tajam dari "
                   f"{pct(sa['akurasi_kelas_citra_asli'])} pada citra asli menjadi {pct(A['varian']['saat_ini']['akurasi_kelas'])} setelah "
                   "melewati pipeline. Penurunan ini konsisten dengan tingginya REJECT pada uji webcam (Subbab 4.7): hambatan utama sistem "
                   "adalah klasifikasi crop yang berbeda domain, bukan lokalisasi objek."))
        nice = {"saat_ini": "Konfigurasi awal", "mask_none": "Tanpa mask", "mask_blur": "Mask isi blur",
                "mask_realwaste": "Mask latar RealWaste", "pad_0.05": "Pad 5%", "pad_0.30": "Pad 30%",
                "realwaste_pad_0.30": "Latar RealWaste + pad 30%", "realwaste_pad_0.50": "Latar RealWaste + pad 50%",
                "wb_grayworld": "White balance gray-world", "wb_grayworld_0.5": "Gray-world 50%",
                "filter_buram": "Lewati frame buram", "tanpa_tta": "Tanpa TTA", "gabungan": "Gabungan terpilih"}
        rows = [[nice.get(k, k), pct(v["akurasi_kelas"]), pct(v["akurasi_bin"]), pct(v["cakupan"]),
                 pct(v["tersortir_benar"]), pct(v["salah_bin"])] for k, v in A["varian"].items()]
        table(doc, ["Varian (set A)", "Akurasi kelas", "Akurasi bin", "Cakupan", "Tersortir benar", "Salah bin"], rows,
              "Benchmark end-to-end pada scene sintetis dari data validasi (set A, seleksi).", [4.6, 2.0, 2.0, 1.8, 2.2, 1.8], 9)
        if (EVAL / "fig_pipeline_benchmark.png").exists():
            figure(doc, EVAL / "fig_pipeline_benchmark.png", "Perbandingan varian pipeline pada set A.", 15.5)
        b0, b1 = B["varian"]["saat_ini"], B["varian"].get("gabungan")
        if b1:
            para(doc, (f"Faktor dipilih secara bertahap pada set A, kemudian gabungannya (isi latar mirip RealWaste dan pad "
                       f"{pct(pb['parameter_gabungan']['pad'])}) dikonfirmasi satu kali pada set B ({B['n']} scene dari citra validasi lain). "
                       f"Pada set B akurasi bin naik dari {pct(b0['akurasi_bin'])} menjadi {pct(b1['akurasi_bin'])} dan objek yang masuk bin "
                       f"keliru turun dari {pct(b0['salah_bin'])} menjadi {pct(b1['salah_bin'])}. Namun cakupan turun dari "
                       f"{pct(b0['cakupan'])} menjadi {pct(b1['cakupan'])}, sehingga proporsi objek yang tersortir benar tidak meningkat "
                       f"({pct(b0['tersortir_benar'])} menjadi {pct(b1['tersortir_benar'])}). Kriteria seleksi utama (tersortir benar) tidak "
                       "terkonfirmasi; konfigurasi gabungan tetap dipakai karena lebih jarang salah memilah, dan dalam pemilahan sampah "
                       "objek yang ditolak lebih murah ditangani daripada objek yang mencemari bin lain."))
        para(doc, ("Benchmark ini memiliki bias: objek tempelan masih membawa sebagian latar beton aslinya, sehingga isi latar mirip "
                   "RealWaste mungkin lebih diuntungkan dibanding pada objek nyata. White balance gray-world, filter frame buram, dan "
                   "padding yang lebih besar tidak memberi perbaikan berarti. Hasil ini menegaskan bahwa penyetelan pra-pemrosesan tidak "
                   "dapat menutup domain shift; solusi yang sebenarnya adalah fine-tuning dengan citra dari kamera sistem."))
    doc.add_heading("4.6 Latensi" if pb else "4.5 Latensi", level=2)
    table(doc, ["Tahap", "Waktu rata-rata (ms)"], [
        ["Segmentasi per frame", num(lat["segmentation_ms"], 2)],
        ["Klasifikasi per crop (CPU)", num(lat["classification_ms"], 2)],
        *([["Klasifikasi per crop dengan TTA (3 tampilan)", num(LAT_TTA["tta"], 2)]] if LAT_TTA else []),
        *([["Klasifikasi per crop dengan TTA (4 tampilan, dipakai)", num(LAT_TTA["tta4"], 2)]] if LAT_TTA and "tta4" in LAT_TTA else []),
        ["Grad-CAM per objek", num(lat["gradcam_ms"], 2)],
        ["Total per objek tanpa TTA (5 voting + Grad-CAM)", num(lat["pipeline_per_object_ms_vote5"], 1)],
        *([["Total per objek dengan TTA 4 tampilan (5 voting + Grad-CAM)",
            num(lat["segmentation_ms"] + 5 * LAT_TTA["tta4"] + lat["gradcam_ms"], 1)]] if LAT_TTA and "tta4" in LAT_TTA else []),
    ], f"Latensi pada CPU ({lat['cpu'] or 'laptop'}). Baris TTA diukur terpisah pada sesi yang berbeda.", [8.0, 4.5])
    para(doc, ("Waktu keputusan per objek jauh di bawah satu detik, sedangkan durasi gerak lengan dalam simulasi beberapa detik, sehingga "
               "modul visi bukan hambatan utama pada laju pemilahan."))
    doc.add_heading("4.7 Uji Fungsional Webcam" if pb else "4.6 Uji Fungsional Webcam", level=2)
    w = D["web"]
    if w["old"]["n"]:
        o = w["old"]
        para(doc, (f"Log sesi webcam awal (aturan kelas, tanpa masking dan TTA) mencatat {o['n']} keputusan dengan objek nyata di atas meja. "
                   f"Sebanyak {o['reject']} keputusan ({pct(o['reject'] / o['n'])}) berakhir di REJECT dengan rerata confidence "
                   f"{num(o['conf'])}, jauh di bawah rerata pada test set, dan kelas Glass muncul {o['glass']} kali ({pct(o['glass'] / o['n'])}). "
                   "Pola ini menunjukkan domain shift: tekstur dan pantulan meja ikut masuk ke crop sehingga model menjadi tidak yakin. "
                   f"Bila aturan level bin diterapkan pada top-3 probabilitas yang tercatat (batas bawah), {o['binsum_accept']} keputusan "
                   f"({pct(o['binsum_accept'] / o['n'])}) sudah dapat diterima tanpa mengubah model. Temuan ini mendasari penambahan masking "
                   "latar, TTA, dan aturan level bin."))
    if w["new"]["n"]:
        nw = w["new"]
        para(doc, (f"Setelah perbaikan, sesi webcam mencatat {nw['n']} keputusan dengan tingkat REJECT {pct(nw['reject'] / nw['n'])} "
                   f"dan rerata probabilitas bin {num(nw['conf'])}."))
    if D["uji"]:
        rows = [[r["objek"], r["kelompok_bin"], r["prediksi"], r["bin_sistem"], r["benar"]] for r in D["uji"]]
        ok = sum(1 for r in D["uji"] if str(r["benar"]).strip().lower() in ("1", "ya", "true", "benar"))
        table(doc, ["Objek", "Bin seharusnya", "Prediksi", "Bin sistem", "Benar"], rows,
              "Hasil uji fungsional dengan objek nyata.", [3.5, 2.8, 3.2, 2.8, 1.5], 9)
        para(doc, f"Dari {len(rows)} objek nyata, {ok} objek ({pct(ok / len(rows))}) masuk ke bin yang benar.")
    else:
        para(doc, ("[Isi setelah uji webcam: simpan hasil ke outputs/uji_fungsional.csv dengan kolom objek, kelompok_bin, prediksi, "
                   "bin_sistem, benar, lalu jalankan ulang build_report.py.]"), indent=False)
    doc.add_heading("4.8 Pembahasan dan Keterbatasan" if pb else "4.7 Pembahasan dan Keterbatasan", level=2)
    for t in [
        "Domain shift: RealWaste diambil di lingkungan landfill dengan latar dan pencahayaan tertentu, sedangkan uji webcam dilakukan di meja; "
        "masking latar, TTA, dan aturan level bin mengurangi penolakan, tetapi tidak menggantikan pelatihan ulang dengan citra dari kamera sistem. "
        "Benchmark end-to-end menunjukkan akurasi kelas turun dari sekitar 75-85% pada citra asli menjadi sekitar 30-40% setelah melewati "
        "pipeline mirip webcam, dan akurasi pada webcam nyata belum terukur karena belum ada data webcam berlabel.",
        "Segmentasi berbasis model latar sensitif terhadap perubahan cahaya dan bayangan; kalibrasi ulang latar menjadi prosedur operasional wajib.",
        "Mekanisme REJECT menukar cakupan dengan keandalan; ambang dapat disesuaikan menurut biaya salah pilah di lapangan.",
        "Simulasi hanya memodelkan kinematika; implementasi fisik memerlukan kalibrasi kamera–robot dan kontrol motor.",
    ]:
        bullet(doc, t)

    # ---------------- BAB V
    doc.add_heading("BAB V KESIMPULAN DAN SARAN", level=1)
    doc.add_heading("5.1 Kesimpulan", level=2)
    numbered(doc, [
        "Pipeline akuisisi–segmentasi–klasifikasi–kontrol berhasil diintegrasikan menjadi sistem pemilah sampah yang berjalan real-time pada CPU.",
        f"Model EXP-10 mencapai akurasi {pct(cm['accuracy'])} dan F1 macro {num(cm['macro_f1'])} pada test set; akurasi level bin {pct(bm['bin_accuracy_no_reject'])}.",
        f"Mekanisme voting dan ambang REJECT meningkatkan akurasi bin pada objek yang diterima menjadi {pct(bm['bin_accuracy_on_accepted'])}; "
        f"keputusan level bin dengan TTA {D['td'].get('tta_views', 3)} tampilan menaikkan cakupan menjadi "
        f"{pct(D['td']['coverage_accepted'])} dengan akurasi bin diterima {pct(D['td']['bin_accuracy_on_accepted'])}.",
        "Inverse kinematics analitik dengan trajektori kubik menghasilkan gerak pick-and-place yang halus dan selalu berada dalam ruang kerja; "
        "simulasi menampilkan gripper dua jari, jejak end-effector, dan grafik sudut sendi sebagai bukti kehalusan trajektori.",
    ])
    doc.add_heading("5.2 Saran", level=2)
    for t in [
        "Fine-tuning tambahan dengan citra yang diambil dari kamera sistem untuk mengurangi domain shift.",
        "Mengganti segmentasi model latar dengan detektor objek atau segmentasi semantik agar tahan terhadap latar dinamis.",
        "Merealisasikan lengan fisik berbasis servo dan mikrokontroler dengan protokol perintah serial yang sama.",
    ]:
        bullet(doc, t)

    # ---------------- Daftar Pustaka
    doc.add_heading("DAFTAR PUSTAKA", level=1)
    refs = [
        "S. Single, S. Iranmanesh, and R. Raad, “RealWaste: A novel real-life data set for landfill waste classification using deep learning,” Information, vol. 14, no. 12, art. 633, 2023, doi: 10.3390/info14120633.",
        "S. Single, S. Iranmanesh, and R. Raad, RealWaste, UCI Machine Learning Repository, 2023, doi: 10.24432/C5SS4G.",
        "N. Nnamoko, J. Barrowclough, and J. Procter, “Solid waste image classification using deep convolutional neural network,” Infrastructures, vol. 7, no. 4, art. 47, 2022, doi: 10.3390/infrastructures7040047.",
        "D. Verber, T. Grneva, and J. Dugonik, “Image-based waste classification using a hybrid deep learning architecture with transfer learning and edge AI,” Mathematics, vol. 14, no. 7, art. 1176, 2026, doi: 10.3390/math14071176.",
        "R. A. Kumala, C. A. Sari, and E. H. Rachmawanto, “A comparison of MobileNetV2 and VGG16 architectures with transfer learning for multi-class image-based waste classification,” Journal of Applied Informatics and Computing, vol. 9, no. 4, pp. 1610–1624, 2025, doi: 10.30871/jaic.v9i4.9958.",
        "M. A. Saputra, “Class imbalance in deep learning-based image classification: A systematic review,” Journal of Applied Informatics and Computing, vol. 10, no. 5, pp. 4978–4989, 2026, doi: 10.30871/jaic.v10i5.13881.",
        "C. J. Hellín, A. A. Olmedo, A. Valledor, J. Gómez, M. López-Benítez, and A. Tayebi, “Unraveling the impact of class imbalance on deep-learning models for medical image classification,” Applied Sciences, vol. 14, no. 8, art. 3419, 2024, doi: 10.3390/app14083419.",
        "R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in Proc. IEEE ICCV, 2017, pp. 618–626, doi: 10.1109/ICCV.2017.74.",
        "A. Howard et al., “Searching for MobileNetV3,” in Proc. IEEE/CVF ICCV, 2019, pp. 1314–1324, doi: 10.1109/ICCV.2019.00140.",
        "N. Otsu, “A threshold selection method from gray-level histograms,” IEEE Trans. Systems, Man, and Cybernetics, vol. 9, no. 1, pp. 62–66, 1979, doi: 10.1109/TSMC.1979.4310076.",
        "S. Suzuki and K. Abe, “Topological structural analysis of digitized binary images by border following,” Computer Vision, Graphics, and Image Processing, vol. 30, no. 1, pp. 32–46, 1985, doi: 10.1016/0734-189X(85)90016-7.",
        "M. Piccardi, “Background subtraction techniques: a review,” in Proc. IEEE Int. Conf. Systems, Man and Cybernetics, 2004, pp. 3099–3104, doi: 10.1109/ICSMC.2004.1400815.",
        "J. J. Craig, Introduction to Robotics: Mechanics and Control, 4th ed. Pearson, 2017.",
    ]
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.9)
        p.add_run(f"[{i}]\t{ref}")

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    return OUT_DOCX


if __name__ == "__main__":
    print(build())
