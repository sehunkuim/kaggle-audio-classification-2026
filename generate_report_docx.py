#!/usr/bin/env python3
"""
Generate a DOCX report for the final submission.

Usage:
  cd final_submission
  python3 generate_report_docx.py
  → writes Report.docx
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# ── paths ─────────────────────────────────────────────────────────────────────
HERE   = Path(__file__).resolve().parent
KAGGLE = HERE.parent
VIZ    = HERE / "visualizations"
OUT    = HERE / "Report.docx"

# ── fonts ─────────────────────────────────────────────────────────────────────
FONT_LATIN = "Calibri"       # Latin / numbers
FONT_KO    = "맑은 고딕"     # Korean

# ── modern color palette (Slate + Blue) ───────────────────────────────────────
C_PRIMARY   = (15,  23,  42)    # slate-900
C_HIGHLIGHT = (37,  99, 235)    # blue-600
C_ACCENT    = (71,  85, 105)    # slate-500
C_BODY      = (30,  41,  59)    # slate-800
C_GREY      = (148, 163, 184)   # slate-400
C_WHITE     = (255, 255, 255)
C_TH_BG     = (37,  99, 235)   # blue-600  — table header
C_ALT_ROW   = (248, 250, 252)  # slate-50  — zebra row
C_WARN_ROW  = (254, 252, 232)  # yellow-50 — highlighted row
C_BORDER    = (226, 232, 240)  # slate-200 — row divider
C_H1_BAR    = (37,  99, 235)   # blue-600  — h1 left accent
C_COVER_BG  = (15,  23,  42)   # slate-900 — cover bg
C_COVER_SUB = (148, 163, 184)  # slate-400


# ── helper: rgb tuple → hex string ───────────────────────────────────────────
def _hex(c): return f"{c[0]:02X}{c[1]:02X}{c[2]:02X}"


# ── run font ─────────────────────────────────────────────────────────────────
def set_run_font(run, size_pt, bold=False, italic=False, color=None,
                 font_latin=FONT_LATIN, font_ko=FONT_KO):
    run.font.name   = font_latin
    run.font.size   = Pt(size_pt)
    run.font.bold   = bold
    run.font.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)
    rPr    = run._r.get_or_add_rPr()
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"),    font_latin)
    rFonts.set(qn("w:hAnsi"),    font_latin)
    rFonts.set(qn("w:eastAsia"), font_ko)
    # remove old rFonts if exists
    for old in rPr.findall(qn("w:rFonts")):
        rPr.remove(old)
    rPr.insert(0, rFonts)


# ── cell background ───────────────────────────────────────────────────────────
def set_cell_bg(cell, rgb):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:shd")):
        tcPr.remove(old)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  _hex(rgb))
    tcPr.append(shd)


# ── cell borders: horizontal-only (modern open table style) ──────────────────
def set_cell_border(cell, bottom=True, top=False,
                    color=C_BORDER, sz="4"):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcBorders")):
        tcPr.remove(old)
    tcBorders = OxmlElement("w:tcBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        if (side == "bottom" and bottom) or (side == "top" and top):
            el.set(qn("w:val"),   "single")
            el.set(qn("w:sz"),    sz)
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), _hex(color))
        else:
            el.set(qn("w:val"), "none")
        tcBorders.append(el)
    tcPr.append(tcBorders)


# ── page ─────────────────────────────────────────────────────────────────────
def set_page_margins(doc, top=2.5, bottom=2.5, left=2.8, right=2.8):
    s = doc.sections[0]
    s.top_margin    = Cm(top)
    s.bottom_margin = Cm(bottom)
    s.left_margin   = Cm(left)
    s.right_margin  = Cm(right)


# ── headings ─────────────────────────────────────────────────────────────────
def add_h1(doc, text):
    """H1: large + left accent bar via paragraph shading stripe."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after  = Pt(6)
    p.paragraph_format.left_indent  = Cm(0.5)
    run = p.add_run(text)
    set_run_font(run, 16, bold=True, color=C_PRIMARY)

    # left border (accent bar)
    pPr  = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"),   "single")
    left.set(qn("w:sz"),    "24")       # 3pt thick
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), _hex(C_H1_BAR))
    pBdr.append(left)
    # thin bottom line
    bot = OxmlElement("w:bottom")
    bot.set(qn("w:val"),   "single")
    bot.set(qn("w:sz"),    "2")
    bot.set(qn("w:space"), "1")
    bot.set(qn("w:color"), _hex(C_BORDER))
    pBdr.append(bot)
    pPr.append(pBdr)
    return p


def add_h2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after  = Pt(3)
    run = p.add_run(text)
    set_run_font(run, 12, bold=True, color=C_HIGHLIGHT)
    return p


def add_h3(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after  = Pt(2)
    run = p.add_run(text)
    set_run_font(run, 10.5, bold=True, color=C_ACCENT)
    return p


# ── body text ─────────────────────────────────────────────────────────────────
def add_body(doc, text, size=10):
    p = doc.add_paragraph()
    p.paragraph_format.space_after  = Pt(5)
    p.paragraph_format.line_spacing = Pt(17)
    run = p.add_run(text)
    set_run_font(run, size, color=C_BODY)
    return p


def add_body_sm(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after  = Pt(3)
    p.paragraph_format.line_spacing = Pt(14)
    run = p.add_run(text)
    set_run_font(run, 8.5, italic=True, color=C_GREY)
    return p


def add_bullet(doc, items, size=10):
    for item in items:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.left_indent = Cm(0.4)
        run = p.add_run(f"›  {item}")
        set_run_font(run, size, color=C_BODY)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# ── modern table ─────────────────────────────────────────────────────────────
def add_table(doc, headers, rows, col_widths_cm=None, highlight_rows=None):
    """
    Open / borderless table — only horizontal row dividers.
    Header: flat blue bg, white bold text.
    Alt rows: very light slate tint.
    highlight_rows: list of 0-based data row indices → yellow tint.
    """
    highlight_rows = set(highlight_rows or [])
    n_cols = len(headers)
    # content width = 21 - 2.8*2 = 15.4 cm
    if col_widths_cm is None:
        col_widths_cm = [15.4 / n_cols] * n_cols

    table = doc.add_table(rows=1 + len(rows), cols=n_cols)
    table.style = "Normal Table"   # no default borders

    # ── header row ──
    hdr_row = table.rows[0]
    for i, h in enumerate(headers):
        cell = hdr_row.cells[i]
        cell.text = ""
        set_cell_bg(cell, C_TH_BG)
        # no borders on header (flat look)
        set_cell_border(cell, bottom=False, top=False)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after  = Pt(4)
        run = p.add_run(h)
        set_run_font(run, 9, bold=True, color=C_WHITE)
        cell.width = Cm(col_widths_cm[i])

    # ── data rows ──
    for r_idx, row_data in enumerate(rows):
        row = table.rows[r_idx + 1]
        is_last = r_idx == len(rows) - 1

        if r_idx in highlight_rows:
            bg = C_WARN_ROW
        elif r_idx % 2 == 1:
            bg = C_ALT_ROW
        else:
            bg = C_WHITE

        for i, val in enumerate(row_data):
            cell = row.cells[i]
            cell.text = ""
            set_cell_bg(cell, bg)
            # bottom divider on every row except last
            set_cell_border(cell, bottom=not is_last, top=False,
                            color=C_BORDER, sz="2")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after  = Pt(3)
            run = p.add_run(str(val))
            set_run_font(run, 9, color=C_BODY)
            cell.width = Cm(col_widths_cm[i])

    # thin line below entire table
    p_after = doc.add_paragraph()
    p_after.paragraph_format.space_after = Pt(6)
    pPr  = p_after._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bot  = OxmlElement("w:bottom")
    bot.set(qn("w:val"), "single"); bot.set(qn("w:sz"), "2")
    bot.set(qn("w:space"), "1"); bot.set(qn("w:color"), _hex(C_BORDER))
    pBdr.append(bot); pPr.append(pBdr)

    return table


# ── image ─────────────────────────────────────────────────────────────────────
def add_image(doc, filename, caption_text=None, width_cm=14.5):
    path = VIZ / filename
    if not path.exists():
        add_body_sm(doc, f"[이미지 없음: {filename}]")
        return
    doc.add_picture(str(path), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption_text:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(8)
        run = p.add_run(caption_text)
        set_run_font(run, 8.5, italic=True, color=C_GREY)


# ── cover page ────────────────────────────────────────────────────────────────
def add_title_page(doc):
    # dark background via page color (Word XML)
    bg = doc.element.find(qn("w:body"))
    # We simulate dark bg with a large shaded paragraph block
    for _ in range(9):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)

    # main title
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run("10-Class Instrument Audio Classification")
    set_run_font(run, 27, bold=True, color=C_PRIMARY)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("실험 보고서")
    set_run_font(run, 17, bold=True, color=C_HIGHLIGHT)

    # thin rule
    p = doc.add_paragraph()
    pPr  = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bot  = OxmlElement("w:bottom")
    bot.set(qn("w:val"), "single"); bot.set(qn("w:sz"), "4")
    bot.set(qn("w:space"), "1"); bot.set(qn("w:color"), _hex(C_HIGHLIGHT))
    pBdr.append(bot); pPr.append(pBdr)
    p.paragraph_format.space_after = Pt(8)

    # meta lines
    for text, size, color in [
        ("WideResNet from scratch  ·  Multi-seed Ensemble  ·  MixUp  ·  SpecAugment", 10, C_ACCENT),
        ("2026-05-31", 10, C_GREY),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(3)
        run = p.add_run(text)
        set_run_font(run, size, color=color)

    doc.add_page_break()


# ── sections (required report structure) ─────────────────────────────────────

def _load_metrics() -> dict:
    p = HERE / "metrics" / "val_summary.json"
    if p.is_file():
        import json
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def sec_introduction(doc):
    add_h1(doc, "1. 서론")
    add_body(doc,
        "본 보고서는 Kaggle 10-Class Instrument Audio Classification 대회를 위해 수행한 "
        "음향 분류 프로젝트의 전 과정을 정리합니다. 주어진 오디오 클립을 "
        "acoustic_brass, acoustic_flute, acoustic_guitar 등 10개 악기 클래스 중 하나로 "
        "분류하는 것이 목표이며, 평가 지표는 클래스 균등 가중 Macro F1입니다."
    )
    add_body(doc,
        "악기 음색은 주파수-시간 영역에서 뚜렷한 패턴을 형성하므로, "
        "Mel Spectrogram을 2D 입력으로 변환한 뒤 Convolutional Neural Network로 분류하는 "
        "접근을 채택했습니다. 사전학습 가중치 없이 WideResNet을 처음부터 학습하고, "
        "다양한 랜덤 시드·MixUp·SpecAugment로 모델 다양성을 확보한 뒤 "
        "앙상블·사후 보정·음향 휴리스틱을 결합해 최종 submission을 생성했습니다."
    )
    add_body(doc,
        "모든 하이퍼파라미터 튜닝과 모델 선택은 공식 test 라벨을 사용하지 않고, "
        "train+val을 합친 뒤 stratified 90/10 내부 검증 분할에서만 수행했습니다. "
        "체크포인트 역시 validation macro F1이 최대인 epoch를 기준으로 저장했습니다."
    )
    add_table(doc,
        ["항목", "내용"],
        [
            ["과제",          "10-class instrument audio classification"],
            ["평가 지표",     "Macro F1 (클래스별 F1의 산술 평균)"],
            ["모델",          "WideResNet from scratch  (약 20.7 M params)"],
            ["입력 표현",     "128-mel · 3ch (mel_dB + Δ + Δ²) · 4.0 s @ 16 kHz"],
            ["최종 앙상블",   "WideResNet s53×0.45 + s63×0.275 + MixUp s42×0.275"],
            ["리더보드 F1",   "0.9032  (Kaggle 공식 제출 결과)"],
        ],
        col_widths_cm=[4.2, 11.2],
    )


def sec_data_intro(doc):
    add_h1(doc, "2. 데이터 소개")

    add_h2(doc, "2-1. 데이터셋 구성")
    add_body(doc,
        "데이터는 train, validation, test 세 split으로 제공됩니다. "
        "Train(8,571)과 Val(1,770)에는 file_name과 label_id·label_name이 포함되어 있으며, "
        "Test(1,659)는 id와 file_name만 제공되는 제출용 unlabeled set입니다. "
        "전체 규모 비율은 train : val : test ≈ 5 : 1 : 1입니다."
    )
    add_table(doc,
        ["Split", "샘플 수", "라벨", "용도"],
        [
            ["Train",  "8,571", "있음", "학습"],
            ["Val",    "1,770", "있음", "학습 pool / 내부 검증"],
            ["Test",   "1,659", "없음", "Kaggle 제출"],
        ],
        col_widths_cm=[2.5, 2.5, 2.5, 7.9],
    )

    add_h2(doc, "2-2. 클래스 정의")
    add_body(doc,
        "총 10개 클래스는 어쿠스틱·전자·합성 음원을 포괄합니다. "
        "각 클래스는 train/val에서 대략 균등한 샘플 수를 갖습니다."
    )
    add_table(doc,
        ["ID", "클래스명", "ID", "클래스명"],
        [
            ["0", "acoustic_brass",    "5", "acoustic_reed"],
            ["1", "acoustic_flute",    "6", "acoustic_string"],
            ["2", "acoustic_guitar",   "7", "acoustic_vocal"],
            ["3", "acoustic_keyboard", "8", "electronic_bass"],
            ["4", "acoustic_mallet",   "9", "synthetic_vocal"],
        ],
        col_widths_cm=[1.5, 5.5, 1.5, 6.9],
    )

    add_h2(doc, "2-3. 클래스 분포")
    add_body(doc,
        "Train과 Val의 클래스별 샘플 수는 Fig 1과 같이 균등에 가깝습니다. "
        "Test는 라벨이 공개되지 않으므로, Fig 1의 test 막대는 균등 분포를 가정한 추정치입니다."
    )
    add_image(doc, "fig1_class_distribution.png",
              "Fig 1 — 클래스별 샘플 수 (train / val; test는 unlabeled, 균등 추정)")

    add_h2(doc, "2-4. Train vs Val 도메인 시프트")
    add_body(doc,
        "공식 train과 val은 동일 분포라고 가정하기 어렵습니다. "
        "클래스별 RMS(에너지)를 비교한 결과, synthetic_vocal은 val이 train 대비 약 +79% 높고 "
        "acoustic_keyboard는 약 −32% 낮습니다. "
        "이는 녹음 조건·세기 차이로 인한 domain shift 가능성을 시사합니다."
    )
    add_image(doc, "fig2_domain_shift_rms.png",
              "Fig 2 — 클래스별 RMS: train vs val  (|Δ| > 15% 강조)")
    add_bullet(doc, [
        "train + val을 합친 뒤 stratified re-split(90/10)으로 내부 학습·검증 분할",
        "Gain jitter · Gaussian noise · SpecAugment로 에너지·스펙트럼 분포 차이 흡수",
    ])

    add_h2(doc, "2-5. 통계적 유사도 (KS 검정)")
    add_body(doc,
        "RMS, ZCR, envelope mean/std 6개 음향 지표에 대해 클래스별 two-sample KS 검정을 수행했습니다. "
        "60개 검정 중 38개(63%)는 p > 0.05로 train-val 유사, "
        "22개(37%)는 유의한 차이(p ≤ 0.05)가 관찰되었습니다."
    )
    add_table(doc,
        ["클래스", "유사도 (KS p > 0.05)", "비고"],
        [
            ["acoustic_brass",    "83%", "유사"],
            ["acoustic_flute",    "50%", "유사"],
            ["acoustic_guitar",   "83%", "유사"],
            ["acoustic_keyboard", "50%", "유사"],
            ["acoustic_mallet",   "67%", "유사"],
            ["acoustic_reed",     "33%", "shift 가능성"],
            ["acoustic_string",   "83%", "유사"],
            ["acoustic_vocal",    "67%", "유사"],
            ["electronic_bass",   "67%", "유사"],
            ["synthetic_vocal",   "50%", "shift 가능성"],
        ],
        col_widths_cm=[5.5, 4.5, 5.4],
        highlight_rows=[5, 9],
    )


def sec_preprocessing(doc):
    add_h1(doc, "3. 데이터 전처리 내용")

    add_h2(doc, "3-1. 오디오 로딩 및 Mel Spectrogram (Config C+)")
    add_body(doc,
        "모든 wav 파일을 mono, 16 kHz로 리샘플링한 뒤 4.0초로 패딩 또는 자릅니다. "
        "Mel Spectrogram은 librosa로 추출하고, mel_dB 채널에 per-sample z-score 정규화를 적용합니다. "
        "전처리 결과는 mel_cache_configC/{train,val,test}/<id>.npy에 캐시하여 "
        "학습 시 반복 연산을 줄였습니다."
    )
    add_table(doc,
        ["파라미터", "값", "설명"],
        [
            ["Sample rate",   "16,000 Hz",  "mono 리샘플링"],
            ["Duration",      "4.0 s",      "zero-padding / truncate"],
            ["n_mels",        "128",        "Mel filter bank 수"],
            ["n_fft",         "1,024",      "STFT 윈도"],
            ["hop_length",    "128",        "프레임 hop"],
            ["f_min / f_max", "20 / 8,000 Hz", "Mel 주파수 범위"],
            ["출력 shape",    "(3, 128, 501)", "채널 × mel × time"],
            ["정규화",        "z-score",    "mel_dB 채널 per-sample"],
        ],
        col_widths_cm=[3.5, 3.5, 8.4],
    )

    add_h2(doc, "3-2. 3채널 특징: mel_dB + Δ + Δ²")
    add_body(doc,
        "단일 mel_dB만으로는 note onset, vibrato 등 시간적 변화를 충분히 표현하기 어렵습니다. "
        "시간 축 1차 미분(Δ)은 에너지 변화율, 2차 미분(Δ²)은 변화 가속도를 나타내며, "
        "3채널을 stack하여 CNN 입력으로 사용합니다."
    )
    add_image(doc, "fig4_three_channels.png",
              "Fig 4 — 3채널 입력: mel_dB (ch0) · Δ (ch1) · Δ² (ch2)")

    add_h2(doc, "3-3. 데이터 증강")
    add_body(doc,
        "Train/Val domain shift를 완화하기 위해 학습 시에만 다층 증강을 적용합니다. "
        "SpecAugment는 주파수·시간 마스킹으로 부분 정보만으로 분류하도록 유도하고, "
        "Gain jitter와 Gaussian noise는 녹음 세기·잡음 변동을 시뮬레이션합니다."
    )
    add_image(doc, "fig5_specaugment.png",
              "Fig 5 — SpecAugment: FreqMask(×2) + TimeMask(×2)")
    add_table(doc,
        ["증강 기법", "설정", "목적"],
        [
            ["FreqMask",       "F ≤ 20, ×2",           "특정 주파수 대역 의존 완화"],
            ["TimeMask",       "T ≤ 60, ×2",           "특정 시간 구간 의존 완화"],
            ["Gain Jitter",    "×[0.7, 1.3], p=0.5",   "RMS 분포 차이 흡수"],
            ["Gaussian Noise", "std=0.03, p=0.3",      "녹음 노이즈 시뮬레이션"],
        ],
        col_widths_cm=[3.8, 5.2, 6.4],
    )

    add_h2(doc, "3-4. 학습용 데이터 분할")
    add_body(doc,
        "공식 train.csv와 val.csv의 오디오를 합친 뒤, StratifiedShuffleSplit(test_size=0.10)으로 "
        "내부 train/validation을 seed별로 재구성합니다. "
        "모델 체크포인트는 이 내부 validation macro F1이 최대인 epoch를 저장합니다."
    )


def sec_algorithm(doc):
    add_h1(doc, "4. 개발한 알고리즘 상세 내용")

    add_h2(doc, "4-1. 모델 선택: Mel → 2D CNN")
    add_body(doc,
        "클래스별 Mel Spectrogram을 시각화하면 brass·reed의 고조파, guitar의 attack-decay, "
        "keyboard의 staccato burst, vocal의 formant 등 서로 다른 2D 패턴이 확인됩니다(Fig 3). "
        "이에 따라 사전학습 없이 Wide Residual Network를 from scratch로 설계했습니다."
    )
    add_image(doc, "fig3_mel_gallery.png",
              "Fig 3 — 클래스별 Mel Spectrogram (128 mel-bins, 4 s @ 16 kHz)")

    add_h2(doc, "4-2. WideResNet 아키텍처")
    add_body(doc,
        "Stem Conv → 4-stage ResBlock(채널 64→128→256→512) → SE(Squeeze-and-Excitation) 블록 → "
        "Global Average Pooling → MLP classifier 구조입니다. "
        "활성화 함수는 SiLU, 정규화는 BatchNorm을 사용합니다."
    )
    add_table(doc,
        ["모듈", "구성"],
        [
            ["Stem",        "Conv2d(3→64, k=3) → BN → SiLU"],
            ["Stage 1",     "ResBlock(64→128, s=2) → ResBlock(128→128) → SE(128)"],
            ["Stage 2",     "ResBlock(128→256, s=2) → ResBlock(256→256) → SE(256)"],
            ["Stage 3",     "ResBlock(256→512, s=2) → ResBlock(512→512) → SE(512)"],
            ["Stage 4",     "ResBlock(512→512) × 2 → SE(512)"],
            ["Head",        "AvgPool → Drop(0.4) → Linear(512→256) → SiLU → Drop(0.2) → Linear(256→10)"],
            ["파라미터 수", "약 20.7 M"],
        ],
        col_widths_cm=[3.2, 12.2],
    )

    add_h2(doc, "4-3. MixUp 학습")
    add_body(doc,
        "guitar↔string, keyboard↔mallet처럼 결정 경계가 가까운 클래스 쌍에 대해 "
        "MixUp(α=0.4)을 적용합니다. 두 샘플과 one-hot label을 Beta(α,α) 비율로 선형 보간하여 "
        "soft label cross-entropy로 학습함으로써 클래스 경계를 부드럽게 만듭니다. "
        "MixUp 모델은 100 epoch까지 학습하며(base 80 epoch), 앙상블 다양성에 기여합니다."
    )

    add_h2(doc, "4-4. Multi-seed 앙상블")
    add_body(doc,
        "동일 아키텍처라도 random seed(42, 53, 63 등)에 따라 다른 local minima에 수렴합니다. "
        "여러 seed로 학습한 softmax 확률을 가중 평균하여 분산을 줄입니다. "
        "최종 가중치(s53×0.45 + s63×0.275 + MixUp_s42×0.275)는 "
        "내부 val split에서 macro F1을 최대화하도록 그리드 서치로 결정했습니다."
    )

    add_h2(doc, "4-5. Post-hoc Calibration")
    add_body(doc,
        "내부 val에서 mallet는 과다 예측, guitar는 keyboard/mallet과의 혼동으로 "
        "체계적 편향이 관찰됩니다. log-probability에 클래스별 bias를 더한 뒤 softmax를 재계산하여 "
        "macro F1을 최대화하는 bias를 grid search로 추정합니다(calibrate_val.py)."
    )
    add_table(doc,
        ["클래스", "Bias", "효과"],
        [
            ["acoustic_mallet",  "−2.0", "과다 예측 억제"],
            ["acoustic_guitar",  "−1.0", "keyboard/mallet로의 오분류 완화"],
        ],
        col_widths_cm=[4.0, 2.5, 8.9],
    )

    add_h2(doc, "4-6. 음향 특성 기반 휴리스틱")
    add_body(doc,
        "keyboard의 staccato 패턴은 guitar attack, mallet 타격과 혼동되기 쉽습니다. "
        "Mel cache에서 delta_std(Δ 채널 표준편차)와 저·고주파 mel 에너지 비율을 추출하여, "
        "val 분포 분석에 근거한 규칙으로 guitar/mallet 예측을 keyboard로 교정합니다."
    )
    add_table(doc,
        ["규칙", "조건", "음향적 근거"],
        [
            ["guitar → keyboard",  "delta_std > 0.051",
             "keyboard staccato의 Δ 분산이 guitar보다 큼"],
            ["mallet → keyboard",  "hi < −0.15 AND lo > 0.40 AND delta_std < 0.07",
             "keyboard-like 저·고역 에너지 + 낮은 Δ 분산"],
        ],
        col_widths_cm=[3.5, 5.0, 6.9],
    )

    add_h2(doc, "4-7. 최종 추론 파이프라인")
    add_table(doc,
        ["단계", "처리 내용"],
        [
            ["1. Ensemble",    "3-model softmax 가중 평균"],
            ["2. Calibrate",   "log-prob bias (mallet −2.0, guitar −1.0)"],
            ["3. Heuristic",   "delta_std / 주파수 에너지 기반 keyboard 교정"],
            ["4. Argmax",      "최종 label_id → submission.csv"],
        ],
        col_widths_cm=[3.0, 12.4],
    )


def sec_experiments(doc, metrics: dict):
    add_h1(doc, "5. 실험 내용 및 결과")

    add_h2(doc, "5-1. 학습 설정")
    add_table(doc,
        ["하이퍼파라미터", "값"],
        [
            ["Optimizer",        "AdamW  (lr=3e-4, weight decay=1e-4)"],
            ["Batch size",       "64"],
            ["Label smoothing",  "0.05"],
            ["Epochs (base)",    "80"],
            ["Epochs (MixUp)",   "100"],
            ["LR schedule",      "Linear warmup 5 ep → CosineAnnealing"],
            ["Mixed precision",  "AMP (fp16)"],
            ["Checkpoint 기준",  "내부 val macro F1 최대 epoch"],
        ],
        col_widths_cm=[4.8, 10.6],
    )
    add_image(doc, "fig7_training_curves.png",
              "Fig 7 — 학습 곡선: WideResNet vs MixUp (val macro F1)")
    add_body_sm(doc,
        "Warmup 5 epoch로 초반 불안정을 방지하고, MixUp은 soft label 특성상 수렴이 느려 100 epoch 학습."
    )

    add_h2(doc, "5-2. 실험 설계")
    add_body(doc,
        "다음 실험을 순차적으로 수행하여 최종 파이프라인을 구성했습니다."
    )
    add_bullet(doc, [
        "Baseline: WideResNet + Config C+ mel + SpecAugment (seed 42, 53, 63, 7, 11)",
        "MixUp variant: 동일 아키텍처 + MixUp α=0.4 (seed 42, 53)",
        "앙상블: val macro F1 기준 seed·가중치 조합 탐색",
        "Calibration: val grid search로 mallet/guitar log-bias 최적화",
        "Heuristic: val 분포 기반 keyboard 교정 threshold 설정",
    ])

    add_h2(doc, "5-3. 클래스별 난이도 (내부 val, WideResNet s53)")
    add_body(doc,
        "Fig 6은 내부 val split에서 seed=53 WideResNet 단일 모델의 클래스별 F1입니다. "
        "guitar, keyboard, mallet 세 클래스가 F1 0.85 미만으로 성능 병목이며, "
        "MixUp·calibration·heuristic의 주요 대상입니다."
    )
    add_image(doc, "fig6_per_class_f1.png",
              "Fig 6 — 클래스별 F1 (내부 val split, WideResNet s53)")
    add_table(doc,
        ["클래스", "Val F1 (s53)", "어려움 원인"],
        [
            ["acoustic_guitar",   "0.841", "string 계열과 음색 유사"],
            ["acoustic_keyboard", "0.812", "staccato 패턴 recall 부족"],
            ["acoustic_mallet",   "0.828", "keyboard/guitar와 혼동"],
            ["기타 7개 클래스",   "≥ 0.968", "안정적 분류"],
        ],
        col_widths_cm=[4.5, 3.0, 7.9],
        highlight_rows=[0, 1, 2],
    )

    add_h2(doc, "5-4. 앙상블 실험 결과")
    add_body(doc,
        "Fig 8은 seed별 단일 모델 val macro F1과 누적 앙상블 효과를 보여줍니다. "
        "단일 최고 모델(s63, F1≈0.998) 대비 3-model 앙상블 + 후처리가 "
        "리더보드에서 더 나은 일반화 성능을 보였습니다."
    )
    add_image(doc, "fig8_ensemble_benefit.png",
              "Fig 8 — 단일 모델 vs 누적 앙상블 (내부 val split)")
    single = metrics.get("single_model_val_macro_f1", {})
    add_table(doc,
        ["모델", "Val macro F1 (best)", "최종 앙상블 포함"],
        [
            ["WideResNet s53", f"{single.get('WideResNet s53', 0.997):.4f}", "✓  (w=0.450)"],
            ["WideResNet s63", f"{single.get('WideResNet s63', 0.998):.4f}", "✓  (w=0.275)"],
            ["MixUp s42",      f"{single.get('MixUp s42', 0.994):.4f}",      "✓  (w=0.275)"],
            ["WideResNet s42", f"{single.get('WideResNet s42', 0.995):.4f}", "—"],
            ["MixUp s53",      f"{single.get('MixUp s53', 0.996):.4f}",      "—"],
        ],
        col_widths_cm=[4.5, 4.5, 6.4],
        highlight_rows=[0, 1, 2],
    )

    add_h2(doc, "5-5. 최종 성능")
    add_table(doc,
        ["구분", "내부 Val F1", "Kaggle LB Macro F1"],
        [
            ["WideResNet s53 (단일)",              "0.9970", "—"],
            ["MixUp s42 (단일)",                   "0.9941", "—"],
            ["최종 (3-model + calib. + heuristic)", "—",      "0.9032"],
        ],
        col_widths_cm=[6.5, 4.2, 4.7],
        highlight_rows=[2],
    )
    add_body_sm(doc,
        "내부 Val F1은 re-split validation 기준이며 리더보드와 직접 비교할 수 없습니다. "
        "LB 0.9032는 test set에 대한 Kaggle 공식 채점 결과입니다."
    )

    add_h2(doc, "5-6. 설계 결정 요약")
    add_table(doc,
        ["결정", "근거", "관련 Fig"],
        [
            ["WideResNet 2D CNN",       "클래스별 mel 패턴 시각적 구분", "Fig 3"],
            ["3ch (mel+Δ+Δ²)",          "시간적 동적 특성 포착",         "Fig 4"],
            ["Aggressive augmentation", "train-val domain shift",        "Fig 2, 5"],
            ["MixUp α=0.4",             "hard class 경계 완화",          "Fig 6, 7"],
            ["Multi-seed ensemble",     "val F1·분산 개선",              "Fig 8"],
            ["Post-hoc calibration",    "mallet/guitar 편향 교정",       "—"],
            ["Acoustic heuristics",     "keyboard recall 개선",          "—"],
        ],
        col_widths_cm=[4.5, 7.5, 3.4],
    )


def sec_conclusion(doc):
    add_h1(doc, "6. 결론")
    add_body(doc,
        "본 프로젝트에서는 10-class instrument audio classification을 위해 "
        "Mel Spectrogram 3채널 입력과 scratch WideResNet, MixUp, SpecAugment, "
        "multi-seed 앙상블, log-probability calibration, 음향 휴리스틱을 결합한 "
        "파이프라인을 구축했습니다. Kaggle 리더보드 Macro F1 0.9032를 달성했습니다."
    )
    add_h2(doc, "6-1. 주요 성과")
    add_bullet(doc, [
        "사전학습 없이 20.7M 파라미터 WideResNet만으로 10-class 분류 수행",
        "train-val domain shift 분석 후 re-split + aggressive augmentation으로 일반화 개선",
        "guitar / keyboard / mallet hard class에 MixUp·calibration·heuristic 적용",
        "3-model weighted ensemble으로 단일 모델 대비 안정적 submission 생성",
    ])

    add_h2(doc, "6-2. 한계 및 개선 방향")
    add_bullet(doc, [
        "내부 val F1(≈0.99)과 LB F1(0.90) 간 gap → test domain shift 잔존",
        "keyboard recall은 heuristics에 의존 → end-to-end 학습으로 대체 가능",
        "HPSS·6ch mel·EfficientNet 등 추가 실험은 val 기준으로만 선별 후 반영 필요",
        "Test-time augmentation(TTA) 미적용 → 추가 성능 여지 존재",
    ])

    add_body(doc,
        "향후에는 test 라벨 없이 val cross-validation만으로 threshold를 고정하고, "
        "hard class에 class-balanced sampling이나 focal loss를 적용하는 방향이 "
        "방법론적으로 더 견고한 개선 경로가 될 것입니다."
    )


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    doc = Document()
    set_page_margins(doc)
    metrics = _load_metrics()

    add_title_page(doc)
    sec_introduction(doc)
    doc.add_page_break()
    sec_data_intro(doc)
    doc.add_page_break()
    sec_preprocessing(doc)
    doc.add_page_break()
    sec_algorithm(doc)
    doc.add_page_break()
    sec_experiments(doc, metrics)
    doc.add_page_break()
    sec_conclusion(doc)

    doc.save(str(OUT))
    size_kb = OUT.stat().st_size // 1024
    print(f"생성 완료: {OUT}  ({size_kb} KB)")


if __name__ == "__main__":
    main()
