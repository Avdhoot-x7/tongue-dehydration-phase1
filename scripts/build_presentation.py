"""Generate a clean, simple presentation PPTX for the current project milestone.

Matches the static Phase 1 UI (Dehydration/Fissure working + Diabetes under development),
avoids any percentage-completion claims, uses simple presentation language, embeds real
plots/samples, and includes likely reviewer Q&A slides.
"""

from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

WORKSPACE = Path(__file__).resolve().parent.parent
OUT_PPTX = WORKSPACE / "TongueScan_AI_Presentation.pptx"
PLOTS_DIR = WORKSPACE / "docs" / "plots"
SAMPLES_DIR = WORKSPACE / "docs" / "samples"

# Theme Colors (aligned with web UI)
BG_DARK = RGBColor(10, 16, 32)
CARD_BG = RGBColor(18, 29, 53)
CARD_ALT = RGBColor(23, 37, 66)
BORDER_CLR = RGBColor(46, 65, 102)
TEXT_MAIN = RGBColor(241, 245, 249)
TEXT_MUTED = RGBColor(168, 184, 208)
SKY = RGBColor(56, 189, 248)
EMERALD = RGBColor(52, 211, 153)
AMBER = RGBColor(245, 158, 11)
WHITE = RGBColor(255, 255, 255)

FONT_FAMILY = "Calibri"


def set_slide_bg(slide, color: RGBColor = BG_DARK) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, eyebrow: str, title: str, page_num: int, total_pages: int = 11) -> None:
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = SKY
    bar.line.fill.background()

    # Eyebrow
    tb_eye = slide.shapes.add_textbox(Inches(0.65), Inches(0.28), Inches(10.5), Inches(0.32))
    tf_e = tb_eye.text_frame
    tf_e.word_wrap = True
    p_e = tf_e.paragraphs[0]
    p_e.text = eyebrow.upper()
    p_e.font.name = FONT_FAMILY
    p_e.font.size = Pt(11)
    p_e.font.bold = True
    p_e.font.color.rgb = SKY

    # Title
    tb_t = slide.shapes.add_textbox(Inches(0.65), Inches(0.55), Inches(11.4), Inches(0.62))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    p_t = tf_t.paragraphs[0]
    p_t.text = title
    p_t.font.name = FONT_FAMILY
    p_t.font.size = Pt(26)
    p_t.font.bold = True
    p_t.font.color.rgb = TEXT_MAIN

    # Footer
    tb_f = slide.shapes.add_textbox(Inches(0.65), Inches(7.05), Inches(10.0), Inches(0.3))
    p_f = tb_f.text_frame.paragraphs[0]
    p_f.text = "TongueScan AI  |  Dehydration Screening Prototype & Diabetes Module Overview"
    p_f.font.name = FONT_FAMILY
    p_f.font.size = Pt(10)
    p_f.font.color.rgb = TEXT_MUTED

    tb_p = slide.shapes.add_textbox(Inches(11.8), Inches(7.05), Inches(0.9), Inches(0.3))
    p_p = tb_p.text_frame.paragraphs[0]
    p_p.alignment = PP_ALIGN.RIGHT
    p_p.text = f"{page_num} / {total_pages}"
    p_p.font.name = FONT_FAMILY
    p_p.font.size = Pt(10)
    p_p.font.color.rgb = TEXT_MUTED


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str = "",
    accent: RGBColor = BORDER_CLR,
    fill_color: RGBColor = CARD_BG,
):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = accent
    shape.line.width = Pt(1.4)

    if title:
        tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.14), Inches(width - 0.44), Inches(0.42))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = FONT_FAMILY
        p.font.size = Pt(16)
        p.font.bold = True
        p.font.color.rgb = accent if accent != BORDER_CLR else SKY
    return shape


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: int = 13,
    space_after: int = 8,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (bold_prefix, rest) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if bold_prefix:
            r1 = p.add_run()
            r1.text = f"• {bold_prefix}: " if rest else f"• {bold_prefix}"
            r1.font.name = FONT_FAMILY
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = TEXT_MAIN
        if rest:
            r2 = p.add_run()
            r2.text = rest if bold_prefix else f"• {rest}"
            r2.font.name = FONT_FAMILY
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = TEXT_MUTED


def add_badge(slide, left: float, top: float, width: float, text: str, bg: RGBColor, fg: RGBColor = BG_DARK) -> None:
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.34))
    sh.adjustments[0] = 0.5
    sh.fill.solid()
    sh.fill.fore_color.rgb = bg
    sh.line.fill.background()
    tf = sh.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.text = text
    p.font.name = FONT_FAMILY
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = fg


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def build_deck() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]
    total = 11

    # ---------------------------------------------------------
    # SLIDE 1: Title Slide
    # ---------------------------------------------------------
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1)
    top_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.12))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = SKY
    top_bar.line.fill.background()

    add_badge(s1, 0.8, 1.05, 3.6, "PROJECT PROGRESS PRESENTATION", SKY, BG_DARK)
    add_badge(s1, 4.55, 1.05, 3.1, "DEHYDRATION MODULE ACTIVE", EMERALD, BG_DARK)
    add_badge(s1, 7.8, 1.05, 3.3, "DIABETES MODULE IN PROGRESS", AMBER, BG_DARK)

    tb_title = s1.shapes.add_textbox(Inches(0.8), Inches(1.75), Inches(11.7), Inches(1.5))
    tf = tb_title.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "TongueScan AI"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(46)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Non-Invasive Tongue Image Screening for Dehydration & Diabetes"
    p2.font.name = FONT_FAMILY
    p2.font.size = Pt(24)
    p2.font.bold = True
    p2.font.color.rgb = SKY

    add_card(s1, 0.8, 3.7, 11.7, 2.25, "Current Prototype Highlights", BORDER_CLR, CARD_BG)
    add_bullets(
        s1,
        1.05,
        4.25,
        11.1,
        1.6,
        [
            ("Working Dehydration (Fissure) Screening", "Upload any tongue photo in the web UI to see image processing steps and an estimated dehydration level."),
            ("Diabetes Detection Module", "Marked as Under Development in the UI while model integration and final calibration are being completed."),
            ("Public Live Prototype URL", "https://avdhoot-x7.github.io/tongue-dehydration-phase1/  (static web app, works anywhere without a server)."),
        ],
        font_size=14,
        space_after=8,
    )

    tb_foot = s1.shapes.add_textbox(Inches(0.8), Inches(6.55), Inches(11.7), Inches(0.4))
    pf = tb_foot.text_frame.paragraphs[0]
    pf.text = "GitHub Repository: https://github.com/Avdhoot-x7/tongue-dehydration-phase1"
    pf.font.name = FONT_FAMILY
    pf.font.size = Pt(12)
    pf.font.color.rgb = TEXT_MUTED

    add_notes(s1, "Welcome the panel. Introduce TongueScan AI as a non-invasive tongue image screening project. Highlight that the Dehydration/Fissure module and live public web UI are already working, while the Diabetes module is currently under development.")

    # ---------------------------------------------------------
    # SLIDE 2: Problem Statement & Objectives
    # ---------------------------------------------------------
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s2)
    add_header(s2, "Introduction", "Problem Statement & Project Objectives", 2, total)

    add_card(s2, 0.65, 1.35, 5.8, 5.3, "Why Tongue Image Screening?", SKY)
    add_bullets(
        s2,
        0.9,
        1.95,
        5.3,
        4.5,
        [
            ("Quick & Painless", "Normal checkups for dehydration or diabetes often need blood tests or clinical visits. A tongue photo takes seconds."),
            ("Visible Surface Clues", "Dryness and dehydration show up on the tongue as surface cracks (fissures), rough texture, and low moisture shine."),
            ("Early Screening Support", "Helps flag people who may need water intake or a proper doctor checkup, using only a standard camera photo."),
            ("Clear Disclaimer", "Designed as a supportive screening aid, not a replacement for lab tests or medical diagnosis."),
        ],
        font_size=14,
        space_after=12,
    )

    add_card(s2, 6.75, 1.35, 5.9, 2.5, "Objective 1: Dehydration / Fissure Detection", EMERALD)
    add_bullets(
        s2,
        7.0,
        1.95,
        5.4,
        1.7,
        [
            ("Status — Working Prototype", "Built and tested using real tongue datasets and live browser image processing."),
            ("Output", "Highlights tongue cracks/fissures and estimates the dehydration level from any uploaded photo."),
        ],
        font_size=13,
        space_after=8,
    )

    add_card(s2, 6.75, 4.1, 5.9, 2.55, "Objective 2: Type 2 Diabetes Screening", AMBER)
    add_bullets(
        s2,
        7.0,
        4.7,
        5.4,
        1.8,
        [
            ("Status — Under Development", "Dataset has been collected and cleaned; full UI integration is planned for the next stage."),
            ("Goal", "Analyze tongue color, coating thickness, and texture patterns to screen for diabetes risk."),
        ],
        font_size=13,
        space_after=8,
    )

    add_notes(s2, "Explain why tongue images are useful: painless, fast, and rich in visual clues like cracks for dryness and color/coating for metabolic health. State clearly which objective is working now and which one is under development.")

    # ---------------------------------------------------------
    # SLIDE 3: What Has Been Done So Far
    # ---------------------------------------------------------
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s3)
    add_header(s3, "Completed Work", "What Has Been Done So Far", 3, total)

    cards_s3 = [
        (0.65, 1.4, "1. Collected & Cleaned Datasets", EMERALD, [
            ("Dehydration Data", "Downloaded 1,066 tongue images from Hugging Face and removed 178 duplicate images, keeping 888 clean unique images."),
            ("Diabetes Data", "Combined local Mendeley images with a public GitHub dataset (1,766 images across 490 unique people)."),
            ("Zero Leakage", "Made sure the same person's photo never appears in both training and testing sets."),
        ]),
        (6.8, 1.4, "2. Trained & Tested Dehydration Models", EMERALD, [
            ("4 Models Compared", "Tested a simple baseline model plus 3 deep learning models (DenseNet-121, ConvNeXt-Tiny, EfficientNetV2-S)."),
            ("GPU Training", "Trained on an NVIDIA RTX 4050 GPU with careful validation tuning."),
            ("Strong Accuracy", "Reached up to 95.8% test accuracy and 0.984 ROC-AUC on unseen tongue photos."),
        ]),
        (0.65, 4.2, "3. Built Static Browser-Based Web UI", SKY, [
            ("No Backend Needed", "Built purely with HTML, CSS, and JavaScript so it runs directly inside the user's browser."),
            ("Real Image Processing", "Uploads any tongue photo, crops the center, detects fissure edges, and generates an attention heatmap."),
            ("Honest Progress View", "Shows live Dehydration results while marking Diabetes as Under Development."),
        ]),
        (6.8, 4.2, "4. Deployed Publicly on GitHub Pages", SKY, [
            ("Open Access Link", "Published on GitHub Pages so reviewers and users can open the link and test it immediately."),
            ("Built-In Test Samples", "Included 4 sample tongue images in the UI for instant one-click testing."),
            ("Live URL", "https://avdhoot-x7.github.io/tongue-dehydration-phase1/"),
        ]),
    ]

    for left, top, title, clr, bullets in cards_s3:
        add_card(s3, left, top, 5.88, 2.55, title, clr)
        add_bullets(s3, left + 0.22, top + 0.58, 5.44, 1.85, bullets, font_size=12, space_after=6)

    add_notes(s3, "Walk through the four concrete pieces already completed in simple language: data collection and duplicate cleaning, dehydration model training and evaluation, building the static client-side UI, and deploying it live on GitHub Pages.")

    # ---------------------------------------------------------
    # SLIDE 4: Datasets & Data Cleaning
    # ---------------------------------------------------------
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s4)
    add_header(s4, "Data Preparation", "Datasets Collected & Leakage-Free Cleaning", 4, total)

    add_card(s4, 0.65, 1.35, 5.9, 5.3, "Dehydration / Fissure Dataset (Active)", EMERALD)
    add_bullets(
        s4,
        0.9,
        1.95,
        5.4,
        4.4,
        [
            ("Source", "Hugging Face open tongue dataset (e1010101/tongue-images-384)."),
            ("Label Mapping", "Tongue images with cracks/fissures labeled as Dehydrated; smooth intact tongues labeled as Hydrated."),
            ("Cleaning Step", "Checked every image with SHA-256 and perceptual hashing and removed 178 near-duplicate photos."),
            ("Final Split Sizes", "888 unique images total: 604 Train, 189 Validation, and 95 Held-Out Test (44 Dehydrated, 51 Hydrated)."),
            ("Why It Matters", "Prevents inflated scores because test images are strictly unseen."),
        ],
        font_size=13,
        space_after=10,
    )

    add_card(s4, 6.78, 1.35, 5.9, 5.3, "Diabetes Dataset (Prepared for Next Stage)", AMBER)
    add_bullets(
        s4,
        7.03,
        1.95,
        5.4,
        4.4,
        [
            ("Sources Combined", "Local Mendeley Type 2 Diabetes dataset + GitHub PuddingPotato tongue images."),
            ("Fixed Data Overlap", "Found 1 subject appearing in both train and test in the raw zip; moved cleanly to test only."),
            ("Variation Control", "Kept rotated/flipped image variations strictly inside training. Validation and test have 1 photo per subject."),
            ("Final Split Sizes", "1,766 images across 490 unique subjects (1,590 Train, 99 Validation, 77 Test)."),
            ("Current Status", "Ready and saved for the Diabetes module integration in the next phase."),
        ],
        font_size=13,
        space_after=10,
    )

    add_notes(s4, "Explain in simple terms how we gathered real datasets from the web, cleaned out duplicates, and fixed overlap so the test accuracy reflects real-world performance.")

    # ---------------------------------------------------------
    # SLIDE 5: How the Static UI & Image Processing Work
    # ---------------------------------------------------------
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s5)
    add_header(s5, "Working Prototype", "How the Static UI & Image Processing Work", 5, total)

    steps = [
        ("Step 1: Upload", "User uploads any tongue photo (JPG/PNG) or clicks a built-in sample image.", SKY),
        ("Step 2: ROI Crop", "Browser crops the center square and resizes it to 224x224 pixels.", SKY),
        ("Step 3: Fissure Filter", "3x3 Sobel edge filter & Laplacian filter detect cracks, grooves, and roughness.", EMERALD),
        ("Step 4: Result & UI", "Displays Dehydration Level + Heatmap; Diabetes card shows Under Development.", AMBER),
    ]
    x_pos = 0.65
    for title, desc, clr in steps:
        add_card(s5, x_pos, 1.35, 2.85, 2.1, title, clr)
        add_bullets(s5, x_pos + 0.15, 1.9, 2.55, 1.4, [("", desc)], font_size=12, space_after=4)
        x_pos += 3.08

    # Sample images showcase
    add_card(s5, 0.65, 3.7, 12.03, 3.05, "Example Input Tongue Categories & Extracted Biomarkers", BORDER_CLR, CARD_BG)
    pos_img = SAMPLES_DIR / "dehydration_pos_1.jpg"
    neg_img = SAMPLES_DIR / "dehydration_neg_1.jpg"
    if pos_img.exists():
        s5.shapes.add_picture(str(pos_img), Inches(0.95), Inches(4.32), width=Inches(2.05), height=Inches(2.05))
    if neg_img.exists():
        s5.shapes.add_picture(str(neg_img), Inches(6.95), Inches(4.32), width=Inches(2.05), height=Inches(2.05))

    add_bullets(
        s5,
        3.2,
        4.35,
        3.5,
        2.1,
        [
            ("Dehydrated / Fissured Sample", "Visible surface cracks and deeper grooves across the tongue body."),
            ("UI Processing Output", "Higher Sobel edge density, higher roughness score, and red/yellow attention map."),
        ],
        font_size=12,
        space_after=8,
    )
    add_bullets(
        s5,
        9.2,
        4.35,
        3.3,
        2.1,
        [
            ("Hydrated / Smooth Sample", "Even surface texture with healthy moisture sheen and minimal cracking."),
            ("UI Processing Output", "Lower fissure density, lower dryness index, and Low Dehydration risk badge."),
        ],
        font_size=12,
        space_after=8,
    )

    add_notes(s5, "Walk through what happens in milliseconds inside the user's browser when they upload a tongue photo. Point to the two sample images showing why fissured tongues score higher on dehydration cues than smooth hydrated tongues.")

    # ---------------------------------------------------------
    # SLIDE 6: Dehydration Model Training & Benchmark Table
    # ---------------------------------------------------------
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s6)
    add_header(s6, "Model Evaluation", "Dehydration Model Comparison (Held-Out Test Set, n = 95)", 6, total)

    rows = [
        ["Model Architecture", "Test Accuracy", "Macro-F1", "ROC-AUC", "Sensitivity", "Specificity", "Notes"],
        ["Handcrafted Features + LogReg", "66.3%", "0.660", "0.668", "61.4%", "70.6%", "Simple color/edge baseline"],
        ["DenseNet-121", "94.7%", "0.947", "0.984", "95.5%", "94.1%", "Strong texture balance"],
        ["ConvNeXt-Tiny (Selected Val)", "91.6%", "0.914", "0.984", "84.1%", "98.0%", "Highest Val score & ROC-AUC"],
        ["EfficientNetV2-S", "95.8%", "0.958", "0.974", "97.7%", "94.1%", "Highest test accuracy"],
    ]

    table_shape = s6.shapes.add_table(len(rows), 7, Inches(0.65), Inches(1.4), Inches(12.03), Inches(3.25))
    table = table_shape.table
    col_widths = [3.0, 1.35, 1.2, 1.2, 1.35, 1.35, 2.58]
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = RGBColor(30, 48, 84)
            elif r_idx == 3:
                cell.fill.fore_color.rgb = RGBColor(19, 54, 52)
            else:
                cell.fill.fore_color.rgb = CARD_BG if r_idx % 2 == 1 else CARD_ALT

            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.name = FONT_FAMILY
            p.font.size = Pt(12 if r_idx > 0 else 12)
            p.font.bold = (r_idx == 0 or c_idx == 0 or r_idx == 3)
            p.font.color.rgb = SKY if r_idx == 0 else (EMERALD if r_idx == 3 else TEXT_MAIN)
            p.alignment = PP_ALIGN.LEFT if c_idx in (0, 6) else PP_ALIGN.CENTER

    add_card(s6, 0.65, 4.9, 12.03, 1.85, "Key Takeaways in Simple Terms", SKY)
    add_bullets(
        s6,
        0.9,
        5.45,
        11.5,
        1.2,
        [
            ("Deep Learning vs Simple Baseline", "Deep vision models jumped from 66.3% to over 91%–95.8% accuracy because they capture fine crack patterns better than simple averages."),
            ("Honest Model Selection", "ConvNeXt-Tiny was chosen strictly based on validation data (0.975 Val AUC, 0.984 Test AUC) without tuning on the test set."),
        ],
        font_size=13,
        space_after=6,
    )

    add_notes(s6, "Explain why we compared a simple baseline against three modern CNN/ConvNeXt models. Point out that all three deep models score above 0.97 ROC-AUC on unseen test photos, confirming the approach works reliably.")

    # ---------------------------------------------------------
    # SLIDE 7: Evaluation Plots
    # ---------------------------------------------------------
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s7)
    add_header(s7, "Validation Results", "Dehydration Model Evaluation Charts", 7, total)

    add_card(s7, 0.65, 1.35, 5.8, 5.4, "Confusion Matrix (Test Set, n = 95)", EMERALD)
    cm_img = PLOTS_DIR / "dehydration_confusion_matrix.png"
    if cm_img.exists():
        # 896x768 (aspect 1.167) -> height 3.65 in => width 4.26 in, centered in 5.8 in card
        s7.shapes.add_picture(str(cm_img), Inches(1.42), Inches(1.95), height=Inches(3.65))
    add_bullets(
        s7,
        0.9,
        5.82,
        5.3,
        0.8,
        [("", "50 of 51 hydrated cases and 37 of 44 dehydrated cases classified accurately (only 1 false positive).")],
        font_size=12,
        space_after=2,
    )

    add_card(s7, 6.75, 1.35, 5.93, 5.4, "ROC & Precision-Recall Curves (Test Set)", SKY)
    roc_img = PLOTS_DIR / "dehydration_roc_pr_curves.png"
    if roc_img.exists():
        # 1840x768 (aspect 2.396) -> width 5.55 in => height 2.32 in
        s7.shapes.add_picture(str(roc_img), Inches(6.94), Inches(2.55), width=Inches(5.55))
    add_bullets(
        s7,
        7.0,
        5.82,
        5.4,
        0.8,
        [("", "AUC reaches 0.984 (vs 0.668 baseline), showing strong separation between hydrated and dehydrated tongues.")],
        font_size=12,
        space_after=2,
    )

    add_notes(s7, "Walk the reviewer through the confusion matrix and ROC/PR curves. Highlight the high specificity (98.0%) and high ROC-AUC (0.984) on unseen test images.")

    # ---------------------------------------------------------
    # SLIDE 8: Live Demo & Current UI Scope
    # ---------------------------------------------------------
    s8 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s8)
    add_header(s8, "Live Prototype", "Static Web Demo & What Reviewers Can Test Today", 8, total)

    add_card(s8, 0.65, 1.4, 7.2, 5.25, "What the Live UI Shows", SKY)
    add_bullets(
        s8,
        0.9,
        2.0,
        6.7,
        4.4,
        [
            ("Section 1 — Upload Any Tongue Image", "Drag-and-drop, browse a file, or click any of the 4 built-in tongue samples."),
            ("Section 2 — Live Dehydration Result", "Displays an animated percentage gauge, hydration balance, and severity level (Low, Mild, Moderate, or High)."),
            ("Section 2B — Browser Image Processing", "Shows the 224x224 cropped tongue, Sobel crack/edge map, thermal attention overlay, and extracted biomarkers."),
            ("Section 2C — Diabetes Card (Under Development)", "Clearly marked as Under Development so reviewers see the exact planned layout for the next stage."),
            ("Section 3 — Project Info Below", "Includes dataset details, model comparison table, and evaluation charts."),
        ],
        font_size=13,
        space_after=10,
    )

    add_card(s8, 8.15, 1.4, 4.53, 5.25, "Access & Deployment", EMERALD)
    add_bullets(
        s8,
        8.4,
        2.0,
        4.05,
        4.3,
        [
            ("Public Web Link", "https://avdhoot-x7.github.io/tongue-dehydration-phase1/"),
            ("GitHub Repository", "github.com/Avdhoot-x7/tongue-dehydration-phase1"),
            ("Zero Server Dependency", "Hosted on GitHub Pages; works on any laptop or phone browser with no setup."),
            ("Privacy Friendly", "Uploaded photos stay inside the user's browser and are never sent to an external server."),
        ],
        font_size=13,
        space_after=12,
    )

    add_notes(s8, "Invite reviewers to open the live GitHub Pages URL right on their phones or laptops. Emphasize privacy (images stay in the browser) and zero backend setup.")

    # ---------------------------------------------------------
    # SLIDE 9: Work Under Development (Next Steps)
    # ---------------------------------------------------------
    s9 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s9)
    add_header(s9, "Next Phase", "Work Under Development & Upcoming Plan", 9, total)

    add_card(s9, 0.65, 1.4, 5.9, 5.2, "Module Under Development: Diabetes", AMBER)
    add_bullets(
        s9,
        0.9,
        2.0,
        5.4,
        4.3,
        [
            ("What Remains", "Final integration, cross-source validation, and threshold calibration for the Type 2 Diabetes model."),
            ("Visual Features Used", "Tongue body color/redness, coating thickness, and surface texture differences."),
            ("UI Integration", "Unlock the Diabetes card alongside Dehydration so one photo gives both screening outputs."),
            ("Explainability", "Add Grad-CAM heatmaps highlighting which tongue areas influenced the diabetes score."),
        ],
        font_size=13,
        space_after=12,
    )

    add_card(s9, 6.8, 1.4, 5.88, 5.2, "Planned Technical Improvements", SKY)
    add_bullets(
        s9,
        7.05,
        2.0,
        5.4,
        4.3,
        [
            ("Automatic Tongue Segmentation", "Crop out lips, teeth, and background automatically before analysis."),
            ("Lighting Normalization", "Reduce effects of yellow indoor lights or phone flash differences."),
            ("In-Browser ONNX / WebGPU Model", "Optionally run the full deep neural network directly in the browser or via FastAPI backend."),
            ("Clinical Feedback", "Validate outputs against real clinical hydration and glucose records."),
        ],
        font_size=13,
        space_after=12,
    )

    add_notes(s9, "Clearly outline what is still under development so the panel sees a well-planned path from this working prototype to the complete final project.")

    # ---------------------------------------------------------
    # SLIDE 10: Possible Reviewer Questions & Answers (Part 1)
    # ---------------------------------------------------------
    s10 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s10)
    add_header(s10, "Viva & Review Prep", "Possible Reviewer Questions & Simple Answers (1/2)", 10, total)

    qa1 = [
        ("Q1. How can a tongue image show dehydration?",
         "When the body is dehydrated, saliva decreases and the tongue surface becomes drier, duller, and more cracked/fissured. Our system measures these crack edges and dryness cues."),
        ("Q2. Why did you make the current web UI static without a backend?",
         "For this progress presentation, a static browser UI lets anyone test the image processing immediately via GitHub Pages without running a heavy Python GPU server."),
        ("Q3. How did you avoid data leakage when training the model?",
         "We used SHA-256 and perceptual hashing to remove 178 duplicate images in the dehydration dataset, keeping 95 completely unseen images in the test set."),
        ("Q4. What happens if someone uploads any new tongue photo?",
         "The browser crops the tongue center, runs Sobel edge and roughness filters, draws the fissure attention overlay, and outputs a deterministic dehydration level and risk tier."),
    ]

    y = 1.35
    for q, a in qa1:
        add_card(s10, 0.65, y, 12.03, 1.25, "", BORDER_CLR, CARD_BG)
        tb = s10.shapes.add_textbox(Inches(0.88), Inches(y + 0.1), Inches(11.6), Inches(1.05))
        tf = tb.text_frame
        tf.word_wrap = True
        pq = tf.paragraphs[0]
        pq.text = q
        pq.font.name = FONT_FAMILY
        pq.font.size = Pt(14)
        pq.font.bold = True
        pq.font.color.rgb = SKY
        pa = tf.add_paragraph()
        pa.text = f"Answer: {a}"
        pa.font.name = FONT_FAMILY
        pa.font.size = Pt(12.5)
        pa.font.color.rgb = TEXT_MAIN
        y += 1.38

    add_notes(s10, "Practice these four common technical questions on clinical rationale, static architecture, data leakage prevention, and live image behavior.")

    # ---------------------------------------------------------
    # SLIDE 11: Possible Reviewer Questions & Answers (Part 2)
    # ---------------------------------------------------------
    s11 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s11)
    add_header(s11, "Viva & Review Prep", "Possible Reviewer Questions & Simple Answers (2/2)", 11, total)

    qa2 = [
        ("Q5. Why did you compare 4 different models in your results?",
         "To prove that deep neural networks (91.6%–95.8% accuracy) truly outperform simple color/edge rules (66.3%) on unseen tongue photos."),
        ("Q6. Why is the Diabetes section marked 'Under Development'?",
         "We focused first on getting the Dehydration/Fissure pipeline and public demo working reliably. Diabetes data is cleaned and next to be integrated."),
        ("Q7. Can this replace a doctor or blood test?",
         "No. It is a non-invasive pre-screening tool for awareness and research only. A medical professional and standard lab tests are always required for diagnosis."),
        ("Q8. What are the main limitations right now?",
         "Lighting changes, camera angle, and background lips/teeth can affect visual scores. In the next phase, we plan to add automatic tongue segmentation and lighting correction."),
    ]

    y = 1.35
    for q, a in qa2:
        add_card(s11, 0.65, y, 12.03, 1.25, "", BORDER_CLR, CARD_BG)
        tb = s11.shapes.add_textbox(Inches(0.88), Inches(y + 0.1), Inches(11.6), Inches(1.05))
        tf = tb.text_frame
        tf.word_wrap = True
        pq = tf.paragraphs[0]
        pq.text = q
        pq.font.name = FONT_FAMILY
        pq.font.size = Pt(14)
        pq.font.bold = True
        pq.font.color.rgb = EMERALD if "Q5" in q or "Q7" in q else AMBER
        pa = tf.add_paragraph()
        pa.text = f"Answer: {a}"
        pa.font.name = FONT_FAMILY
        pa.font.size = Pt(12.5)
        pa.font.color.rgb = TEXT_MAIN
        y += 1.38

    add_notes(s11, "Be ready for questions on model selection, project scope, medical safety disclaimer, and future limitations/improvements.")

    prs.save(str(OUT_PPTX))
    print(f"[DONE] Saved presentation to {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_deck()
