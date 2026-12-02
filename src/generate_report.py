"""Generate the formal 8-to-9-page academic PDF report ESE_2548312_Geospatial_Report.pdf."""

from __future__ import annotations

import html
import io
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import (
    DIFFUSION_T,
    GAN_LATENT_DIM,
    IMG_RES,
    LR,
    NOISE_SCHEDULE,
    N_TRAIN_IMAGES,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    REGISTER_NO,
    SEED,
    STUDENT_NAME,
    TOP_K,
    VAE_BETA,
)

NAVY = colors.HexColor("#12263A")
TEAL = colors.HexColor("#065A60")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
BG_LIGHT = colors.HexColor("#F1F5F9")
BG_ACCENT = colors.HexColor("#E6F4F1")
BORDER = colors.HexColor("#CBD5E1")

GITHUB_URL = "https://github.com/codeFredrik/geospatial-landuse-studio"
HEADER_TEXT = f"{STUDENT_NAME} | Reg No: {REGISTER_NO} | 5MDS A | MDS510A-5"

_TTF_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVu", str(_TTF_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(_TTF_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(_TTF_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuMono", str(_TTF_DIR / "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily(
    "DejaVu",
    normal="DejaVu",
    bold="DejaVu-Bold",
    italic="DejaVu-Oblique",
)


class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas adding running editorial header and 'Page X of Y' footer."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(num_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, page_count: int) -> None:
        page_num = self._pageNumber
        width, height = A4
        self.saveState()

        # Header rule & text (skip heavy header on page 1 banner, keep subtle on pages 2+)
        if page_num > 1:
            self.setFont("Helvetica", 8)
            self.setFillColor(MUTED)
            self.drawString(1.6 * cm, height - 1.05 * cm, HEADER_TEXT)
            self.drawRightString(
                width - 1.6 * cm,
                height - 1.05 * cm,
                "Applied Generative AI — Geospatial Domain",
            )
            self.setStrokeColor(BORDER)
            self.setLineWidth(0.6)
            self.line(1.6 * cm, height - 1.2 * cm, width - 1.6 * cm, height - 1.2 * cm)

        # Footer rule & page numbering
        self.setStrokeColor(BORDER)
        self.setLineWidth(0.6)
        self.line(1.6 * cm, 1.3 * cm, width - 1.6 * cm, 1.3 * cm)
        self.setFont("Helvetica", 8)
        self.setFillColor(MUTED)
        self.drawString(
            1.6 * cm,
            0.9 * cm,
            "Land-Use Description and Satellite Image Generation Assistant",
        )
        self.drawRightString(
            width - 1.6 * cm, 0.9 * cm, f"Page {page_num} of {page_count}"
        )
        self.restoreState()


def _esc(text: object) -> str:
    return html.escape(str(text))


def _fit_image(path: Path, max_w: float, max_h: float) -> Image:
    """Load an image preserving aspect ratio within (max_w, max_h) at print-grade DPI."""
    with PILImage.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        max_px = 1500
        if max(w, h) > max_px:
            scale = max_px / max(w, h)
            rgb = rgb.resize(
                (int(w * scale), int(h * scale)), PILImage.Resampling.LANCZOS
            )
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92, optimize=True)
        buf.seek(0)
    ratio = min(max_w / w, max_h / h)
    return Image(buf, width=w * ratio, height=h * ratio)


def _fit_copying_two_col(path: Path, max_w: float, max_h: float) -> Image:
    """Arrange the tall 10x2 copying check strip into two side-by-side 5x2 columns for readability."""
    with PILImage.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        # Crop below the figure suptitle margin (~11.5% top) and split rows 1..5 / 6..10
        header_h = int(h * 0.115)
        mid_y = header_h + (h - header_h) // 2
        top_half = rgb.crop((0, header_h, w, mid_y))
        bot_half = rgb.crop((0, mid_y, w, h))
        pad = 18
        comb_w = w * 2 + pad
        comb_h = max(top_half.height, bot_half.height)
        canvas_im = PILImage.new("RGB", (comb_w, comb_h), (255, 255, 255))
        canvas_im.paste(top_half, (0, 0))
        canvas_im.paste(bot_half, (w + pad, 0))
        buf = io.BytesIO()
        canvas_im.save(buf, format="JPEG", quality=92, optimize=True)
        buf.seek(0)
    ratio = min(max_w / comb_w, max_h / comb_h)
    return Image(buf, width=comb_w * ratio, height=comb_h * ratio)


def _styled_table(
    rows: list[list],
    col_widths: list[float] | None = None,
    font_size: float = 8.2,
    header_bg: colors.Color = NAVY,
    font_name: str = "Helvetica",
) -> Table:
    bold_font = f"{font_name}-Bold"
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), bold_font),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("LEADING", (0, 0), (-1, -1), font_size + 2.5),
                ("FONTNAME", (0, 1), (-1, -1), font_name),
                ("TEXTCOLOR", (0, 1), (-1, -1), SLATE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
                ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    return tbl


def build_report(out_pdf: Path = PROJECT_ROOT / f"ESE_{REGISTER_NO}_Geospatial_Report.pdf") -> Path:
    """Assemble and render the formal academic PDF report from Stage 1-5 outputs."""
    s1 = json.loads((OUTPUTS_DIR / "stage1_token_stats.json").read_text(encoding="utf-8"))
    s2_dec = json.loads((OUTPUTS_DIR / "stage2_decoding_study.json").read_text(encoding="utf-8"))
    s2_sum = json.loads((OUTPUTS_DIR / "stage2_summary.json").read_text(encoding="utf-8"))
    s2_prm = json.loads((OUTPUTS_DIR / "stage2_image_prompts.json").read_text(encoding="utf-8"))
    s2_nov = json.loads((OUTPUTS_DIR / "stage2_novelty_check.json").read_text(encoding="utf-8"))
    s3 = json.loads((OUTPUTS_DIR / "stage3_summary.json").read_text(encoding="utf-8"))
    s4 = json.loads((OUTPUTS_DIR / "stage4_summary.json").read_text(encoding="utf-8"))
    s5 = json.loads((OUTPUTS_DIR / "stage5_smoke_test.json").read_text(encoding="utf-8"))

    styles = getSampleStyleSheet()
    body_style = ParagraphStyle(
        "BodyAcademic",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.3,
        leading=13.0,
        alignment=TA_JUSTIFY,
        textColor=SLATE,
        spaceAfter=5,
    )
    cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.0,
        textColor=SLATE,
    )
    cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=cell_style,
        fontName="Helvetica-Bold",
        textColor=NAVY,
    )
    h1_style = ParagraphStyle(
        "SecH1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=12.5,
        leading=16,
        textColor=NAVY,
        spaceBefore=8,
        spaceAfter=4,
    )
    h2_style = ParagraphStyle(
        "SecH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10.3,
        leading=13.5,
        textColor=TEAL,
        spaceBefore=6,
        spaceAfter=3,
    )
    cap_style = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.0,
        leading=10.5,
        alignment=TA_CENTER,
        textColor=MUTED,
        spaceBefore=2,
        spaceAfter=6,
    )

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.55 * cm,
        bottomMargin=1.55 * cm,
        title=f"ESE {REGISTER_NO} Geospatial Report",
        author=STUDENT_NAME,
    )
    usable_w = A4[0] - 3.2 * cm
    story: list = []

    # ------------------------------------------------------------------
    # PAGE 1: Title Banner, Executive Summary, Locked Params, Provenance
    # ------------------------------------------------------------------
    banner = Table(
        [
            [
                Paragraph(
                    f"<font size=8.5 color='#B2DFDB'><b>{HEADER_TEXT}</b></font><br/>"
                    "<font size=16 color='#FFFFFF'><b>Land-Use Description and Satellite Image Generation Assistant</b></font><br/>"
                    "<font size=9.2 color='#E2E8F0'>Applied Generative AI End-Semester Project — Geospatial &amp; Earth-Observation Domain</font><br/>"
                    f"<font size=8.2 color='#99F6E4'>GitHub Repository: <link href='{GITHUB_URL}'><u>{GITHUB_URL}</u></link></font>",
                    ParagraphStyle("Banner", fontName="Helvetica", leading=17, textColor=colors.white),
                )
            ]
        ],
        colWidths=[usable_w],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 7))

    story.append(Paragraph("Executive Summary", h1_style))
    story.append(
        Paragraph(
            f"This report presents an end-to-end multimodal generative AI system built for the geospatial domain under "
            f"locked reproducibility parameters (<b>SEED={SEED}</b>). On the language side, a curated <b>{s1['corpus_size']:,}</b>-sentence "
            f"remote-sensing and land-use corpus was used to benchmark Byte-Level BPE (GPT-2) against WordPiece (BERT), evaluate "
            f"a scratch PyTorch top-k/temperature decoder, and fine-tune GPT-2 (LR={LR:.0e}), reducing validation perplexity from "
            f"<b>{s2_sum['finetuning']['perplexity_before']:.2f}</b> to <b>{s2_sum['finetuning']['perplexity_after']:.2f}</b> (-14.32). "
            f"Attention-mask mean-pooled BERT embeddings confirmed novel generation (mean max cosine similarity <b>{s2_nov['mean_max_similarity']:.4f}</b>) "
            f"and powered an on-domain Logistic Regression guardrail achieving <b>{s2_sum['bert_analysis']['ondomain_test_accuracy']*100:.2f}%</b> test accuracy. "
            f"On the vision side, EuroSAT RGB tiles ({IMG_RES}x{IMG_RES}x3 across 6 classes, N={N_TRAIN_IMAGES} train / 300 test) were used to train a "
            f"baseline FC-GAN, an upgraded DCGAN (d_loss={s3['gan_experiments']['dcgan']['final_d_loss']:.4f}), a convolutional "
            f"beta-VAE (beta={VAE_BETA}, test MSE={s3['beta_vae']['test_pixel_mse']:.4f}) with a 24-frame latent walk (Personal Twist #2), "
            f"and a Nichol-Dhariwal cosine forward diffusion schedule (T={DIFFUSION_T}) paired with Stable Diffusion v1-5. A held-out EuroSAT CNN "
            f"classifier achieved <b>{s4['cnn_real_eval']['test_accuracy']*100:.2f}%</b> accuracy, auditing all synthetic models and confirming "
            f"<b>{s4['copying_check_50']['exact_copies_found']}</b> exact pixel copies across 50 generated images before deploying the full Gradio studio.",
            body_style,
        )
    )

    story.append(Paragraph("Locked Personal Parameters (R = 8312)", h2_style))
    param_rows = [
        ["Parameter", "Value", "Role in Pipeline", "Parameter", "Value", "Role in Pipeline"],
        ["SEED", str(SEED), "Global deterministic RNG", "GAN_LATENT_DIM", str(GAN_LATENT_DIM), "FC-GAN / DCGAN z dim"],
        ["TOP_K", str(TOP_K), "Custom GPT-2 sampler cutoff", "VAE_BETA", f"{VAE_BETA:.1f}", "Beta-VAE KL penalty"],
        ["LR", "5e-5", "GPT-2 fine-tuning rate", "DIFFUSION_T", str(DIFFUSION_T), "Forward diffusion steps"],
        ["IMG_RES", f"{IMG_RES}x{IMG_RES}", "EuroSAT tile resolution", "NOISE_SCHEDULE", NOISE_SCHEDULE, "Nichol & Dhariwal s=0.008"],
        ["N_TRAIN_IMAGES", str(N_TRAIN_IMAGES), "Stratified EuroSAT subset", "Personal Twist", "#2", "24-frame VAE Latent Walk"],
    ]
    story.append(
        _styled_table(
            param_rows,
            col_widths=[2.6 * cm, 1.4 * cm, 4.7 * cm, 2.7 * cm, 1.4 * cm, 5.0 * cm],
            font_size=7.7,
        )
    )
    story.append(Spacer(1, 5))

    story.append(Paragraph("1. Problem Statement, Target User & Dataset Provenance", h1_style))
    story.append(
        Paragraph(
            "<b>Problem &amp; Target Users:</b> Earth-observation analysts, municipal urban planners, and environmental monitoring teams "
            "frequently require paired textual land-cover annotations and synthetic satellite tiles to augment scarce labeled imagery, "
            "prototype semantic queries, and stress-test downstream classifiers. Manual captioning of overhead scenes is slow, while naive "
            "text-to-image prompts often drift into oblique ground photography rather than nadir remote-sensing geometry.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Text Corpus Provenance:</b> We harvested <b>3,582</b> clean single sentences (minimum 6 words, stripped of citations and "
            f"markup) from 23 Wikipedia articles (CC BY-SA 4.0) covering remote sensing, Sentinel-2, cartography, and the six target land-use "
            f"categories, combined with <b>60</b> original satellite-tile captions (10 per EuroSAT class). Deduplicating yielded <b>{s1['corpus_size']:,}</b> "
            f"sentences split deterministically (80/10/10, SEED={SEED}) into 2,913 train, 364 validation, and 365 test sentences. For the "
            f"BERT on-domain classifier, 300 out-of-domain news sentences from <i>fancyzhx/ag_news</i> were filtered free of geospatial keywords.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Image Dataset Provenance:</b> From EuroSAT RGB (MIT License, Sentinel-2 Copernicus imagery, 27,000 images across 10 classes), "
            f"we selected six visually distinct classes (<b>AnnualCrop, Forest, Highway, Industrial, Residential, River</b>; 16,500-image pool). "
            f"Balancing class pools to 2,500 before stratified splitting produced exactly <b>{N_TRAIN_IMAGES}</b> training tiles (133-134/class) and "
            f"<b>300</b> strictly held-out test tiles (50/class), downsampled to {IMG_RES}x{IMG_RES}x3 in both [0, 1] and [-1, 1] ranges.",
            body_style,
        )
    )

    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 2: Subsection 1(a) Tokenization + 1(b) Custom Decoding Study
    # ------------------------------------------------------------------
    story.append(Paragraph("2. Subsection 1 — Text Generation &amp; Understanding", h1_style))
    story.append(Paragraph("2.1 Byte-Level BPE vs. WordPiece Tokenization (Stage 1)", h2_style))

    bpe = s1["tokenizers"]["gpt2_bpe"]
    wp = s1["tokenizers"]["bert_wordpiece"]
    tok_rows = [
        ["Tokenizer", "Algorithm", "Vocab Size", "Mean Tok/Sent", "Median", "Min / Max", "Total Tokens"],
        [
            "gpt2",
            bpe["algorithm"],
            f"{bpe['vocab_size']:,}",
            f"{bpe['mean_tokens']:.2f}",
            f"{bpe['median_tokens']:.1f}",
            f"{bpe['min_tokens']} / {bpe['max_tokens']}",
            f"{bpe['total_tokens']:,}",
        ],
        [
            "bert-base-uncased",
            wp["algorithm"],
            f"{wp['vocab_size']:,}",
            f"{wp['mean_tokens']:.2f}",
            f"{wp['median_tokens']:.1f}",
            f"{wp['min_tokens']} / {wp['max_tokens']}",
            f"{wp['total_tokens']:,}",
        ],
    ]
    story.append(_styled_table(tok_rows, font_size=8.0))
    story.append(Spacer(1, 5))

    word_rows = [["Domain Term", "GPT-2 (BPE) Split", "BPE #", "BERT (WordPiece) Split", "WP #"]]
    for row in s1["domain_word_comparison"]:
        word_rows.append(
            [
                row["word"],
                " | ".join(row["gpt2_bpe_tokens"]),
                str(row["gpt2_bpe_count"]),
                " | ".join(row["bert_wordpiece_tokens"]),
                str(row["bert_wordpiece_count"]),
            ]
        )
    story.append(
        _styled_table(
            word_rows,
            col_widths=[2.7 * cm, 5.2 * cm, 1.3 * cm, 5.8 * cm, 1.3 * cm],
            font_size=7.6,
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        KeepTogether(
            [
                _fit_image(OUTPUTS_DIR / "stage1_token_comparison.png", usable_w, 6.2 * cm),
                Paragraph(
                    "Figure 1: Token-length distribution and IQR spread comparing GPT-2 Byte-Level BPE against BERT WordPiece across 3,642 geospatial sentences.",
                    cap_style,
                ),
            ]
        )
    )

    story.append(Paragraph("2.2 Custom Autoregressive Top-k &amp; Temperature Decoding Study (1b)", h2_style))
    story.append(
        Paragraph(
            "A custom PyTorch decoding loop (<i>sample_top_k_temp</i>) was implemented to extract final-step logits, divide by temperature T, "
            "mask logits outside the top-k (k=10) to -infinity, apply softmax, and sample via <i>torch.multinomial</i>. Five geospatial prompts "
            "were evaluated across five strategies (25 generations total, max_new_tokens=35):",
            body_style,
        )
    )
    dec_rows = [["Decoding Strategy", "Parameters", "Distinct-2", "Repetition Rate", "Total Words", "Qualitative Observation"]]
    obs_map = {
        "greedy": "Degenerate loops ('genus C. elegans', 'industrial waste products')",
        "custom_T0.5_k10": "Focused domain phrasing; mild structural repetition",
        "custom_T1.0_k10": "Balanced fluency & high lexical variety (near-zero loops)",
        "custom_T1.5_k10": "High diversity; occasional off-topic drift at high T",
        "hf_nucleus_p0.9": "Maximal bigram novelty (0% trigram repetition)",
    }
    for strat_key, strat_obj in s2_dec["strategies"].items():
        m = strat_obj["metrics"]
        cfg = strat_obj["config"]
        p_desc = (
            "do_sample=False"
            if cfg["mode"] == "hf_greedy"
            else (f"top_p={cfg['top_p']}, top_k=0" if cfg["mode"] == "hf_nucleus" else f"T={cfg['temperature']}, k={cfg['top_k']}")
        )
        dec_rows.append(
            [
                strat_key,
                p_desc,
                f"{m['distinct_2']:.4f}",
                f"{m['repetition_rate']:.4f}",
                str(m["total_words"]),
                Paragraph(obs_map[strat_key], cell_style),
            ]
        )
    story.append(
        _styled_table(
            dec_rows,
            col_widths=[2.9 * cm, 2.7 * cm, 1.8 * cm, 2.2 * cm, 1.95 * cm, 6.25 * cm],
            font_size=7.6,
        )
    )

    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 3: Subsection 1(c) Fine-Tuning + 1(d) BERT Analysis
    # ------------------------------------------------------------------
    story.append(Paragraph("2.3 Domain Fine-Tuning of GPT-2 (1c)", h2_style))
    story.append(
        Paragraph(
            f"Pretrained <i>gpt2</i> (124.4M parameters) was fine-tuned for 2 epochs (LR={LR:.0e}, effective batch size 8 via "
            f"batch_size=4 and gradient_accumulation_steps=2 with FP16 and gradient checkpointing on RTX 3050 6 GB). Validation loss "
            f"dropped from <b>{s2_sum['finetuning']['eval_loss_before']:.4f}</b> to <b>{s2_sum['finetuning']['eval_loss_after']:.4f}</b>, "
            f"reducing validation perplexity from <b>{s2_sum['finetuning']['perplexity_before']:.2f}</b> to "
            f"<b>{s2_sum['finetuning']['perplexity_after']:.2f}</b> (<b>-14.32</b>). Fine-tuned outputs adopt technical terms such as "
            f"<i>deforestation, dual-use expressways, industrial density,</i> and <i>urban sprawl</i>.",
            body_style,
        )
    )

    comp_rows = [["Prompt Seed", "Base GPT-2 (T=0.85, k=10)", "Fine-Tuned GPT-2 (T=0.85, k=10)"]]
    for item in s2_sum["finetuning"]["side_by_side_comparisons"][:3]:
        comp_rows.append(
            [
                Paragraph(_esc(item["prompt"]), cell_bold),
                Paragraph(_esc(item["base_gpt2"][:135] + "..."), cell_style),
                Paragraph(_esc(item["finetuned_gpt2"][:135] + "..."), cell_style),
            ]
        )
    story.append(_styled_table(comp_rows, col_widths=[4.0 * cm, 6.9 * cm, 6.9 * cm], font_size=7.5))
    story.append(Spacer(1, 4))

    prm_rows = [["ID", "EuroSAT Class", "Fine-Tuned GPT-2 Generated Image Prompt (Used in Stage 4 & Gradio)"]]
    for item in s2_prm["image_prompts"]:
        prm_rows.append(
            [
                str(item["id"]),
                item["eurosat_class"],
                Paragraph(_esc(item["generated_prompt"]), cell_style),
            ]
        )
    story.append(_styled_table(prm_rows, col_widths=[0.9 * cm, 2.7 * cm, 14.2 * cm], font_size=7.5))

    story.append(Paragraph("2.4 Pretrained BERT Embeddings, Novelty Audit &amp; Guardrail Classifier (1d)", h2_style))
    story.append(
        Paragraph(
            f"Sentence representations were extracted from <i>bert-base-uncased</i> using exact attention-mask mean pooling over "
            f"<i>last_hidden_state</i>. Across 20 sentences (7 real test, 6 base GPT-2, 7 fine-tuned GPT-2), mean pairwise cosine "
            f"similarities were <b>{s2_sum['bert_analysis']['mean_cosine_real_real']:.4f}</b> (Real-Real), "
            f"<b>{s2_sum['bert_analysis']['mean_cosine_real_base_gpt2']:.4f}</b> (Real-Base), and "
            f"<b>{s2_sum['bert_analysis']['mean_cosine_real_ft_gpt2']:.4f}</b> (Real-FT). Against all 2,913 training lines, the novelty "
            f"audit yielded a mean maximum cosine similarity of <b>{s2_nov['mean_max_similarity']:.4f}</b> (range 0.7854-0.8992, word Jaccard "
            f"0.0385-0.2188), confirming novel phrasing rather than memorization. Finally, a Logistic Regression classifier trained on 480 "
            f"balanced BERT embeddings (300 geospatial vs. 300 <i>ag_news</i>) achieved <b>{s2_sum['bert_analysis']['ondomain_test_accuracy']*100:.2f}%</b> "
            f"test accuracy on 120 held-out samples (1.0000 geospatial recall; 0.9667 out-of-domain recall).",
            body_style,
        )
    )
    story.append(
        KeepTogether(
            [
                _fit_image(OUTPUTS_DIR / "stage2_bert_heatmap.png", usable_w, 7.6 * cm),
                Paragraph(
                    "Figure 2: 20x20 BERT mean-pooled cosine-similarity matrix across 7 real test sentences, 6 base GPT-2, and 7 fine-tuned GPT-2 outputs.",
                    cap_style,
                ),
            ]
        )
    )

    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 4: Subsection 2(a) Data Overview + 2(b) FC-GAN & DCGAN
    # ------------------------------------------------------------------
    story.append(Paragraph("3. Subsection 2 — Image Generation &amp; Analysis", h1_style))
    story.append(Paragraph("3.1 EuroSAT 32x32 Stratified Dataset Overview (2a)", h2_style))
    story.append(
        KeepTogether(
            [
                _fit_image(OUTPUTS_DIR / "stage3_data_overview.png", usable_w, 7.6 * cm),
                Paragraph(
                    "Figure 3: Balanced stratified EuroSAT RGB splits (Train=800, 133-134/class; Test=300, 50/class) and representative 32x32 tiles.",
                    cap_style,
                ),
            ]
        )
    )

    story.append(Paragraph("3.2 Baseline FC-GAN vs. Upgraded Convolutional DCGAN (2b)", h2_style))
    fc = s3["gan_experiments"]["fcgan"]
    dc = s3["gan_experiments"]["dcgan"]
    story.append(
        Paragraph(
            f"An MLP FC-GAN baseline (30 epochs, latent_dim={GAN_LATENT_DIM}) produced unstructured pixel speckle because dense layers lack "
            f"spatial translation equivariance. Upgrading to a strided convolutional DCGAN (4x4x256 projection, transposed convolutions to "
            f"32x32x3 with BatchNorm, LeakyReLU(0.2), Dropout(0.3), Adam lr=2e-4, beta_1=0.5, and one-sided label smoothing=0.9 over 120 epochs "
            f"logged to TensorBoard) yielded coherent vegetation, soil, and urban-roof structures without mode collapse.",
            body_style,
        )
    )
    gan_rows = [
        ["Model", "Epochs", "Final d_loss", "Final g_loss", "64-Sample Mean L2", "Pixel Std", "Structural Quality"],
        [
            "FC-GAN (MLP)",
            str(fc["epochs"]),
            f"{fc['final_d_loss']:.4f}",
            f"{fc['final_g_loss']:.4f}",
            f"{fc['diversity']['mean_pairwise_l2']:.4f}",
            f"{fc['diversity']['mean_pixel_std']:.4f}",
            "High-frequency pixel noise",
        ],
        [
            "DCGAN (Conv)",
            str(dc["epochs"]),
            f"{dc['final_d_loss']:.4f}",
            f"{dc['final_g_loss']:.4f}",
            f"{dc['diversity']['mean_pairwise_l2']:.4f}",
            f"{dc['diversity']['mean_pixel_std']:.4f}",
            "Coherent textures & class patches",
        ],
    ]
    story.append(_styled_table(gan_rows, font_size=7.8))
    story.append(Spacer(1, 5))
    story.append(
        KeepTogether(
            [
                _fit_image(OUTPUTS_DIR / "stage3_dcgan_progression.png", usable_w, 6.2 * cm),
                Paragraph(
                    "Figure 4: Fixed-noise DCGAN training progression across Epoch 1 (uniform noise), Epoch 60 (emerging parcels), and Epoch 120 (crisp satellite textures).",
                    cap_style,
                ),
            ]
        )
    )

    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 5: Subsection 2(c) Beta-VAE + Personal Twist #2 Latent Walk
    # ------------------------------------------------------------------
    story.append(Paragraph("3.3 Convolutional Beta-VAE &amp; Latent Space Geometry (2c)", h2_style))
    vae = s3["beta_vae"]
    story.append(
        Paragraph(
            f"A 3-stage convolutional encoder-decoder (32-64-128 channels, latent_dim={vae['latent_dim']}) was trained for {vae['epochs']} epochs "
            f"using pixel-summed Binary Cross-Entropy reconstruction plus <b>beta={VAE_BETA}</b> weighted KL divergence. At Epoch 80, total loss "
            f"converged to <b>{vae['final_total_loss']:.2f}</b> (recon={vae['final_recon_loss']:.2f}, KL={vae['final_kl_loss']:.2f}, val_total={vae['final_val_total_loss']:.2f}), "
            f"achieving a held-out test pixel MSE of <b>{vae['test_pixel_mse']:.6f}</b>. PCA over test-set latent means (z_mean) explains "
            f"<b>{vae['pca_2d_explained_variance']*100:.1f}%</b> variance in two dimensions, separating dark Forest tiles from bright Industrial and Residential clusters.",
            body_style,
        )
    )
    story.append(
        KeepTogether(
            [
                _fit_image(OUTPUTS_DIR / "stage3_vae_analysis.png", usable_w, 8.2 * cm),
                Paragraph(
                    "Figure 5: Beta-VAE (beta=2.0) evaluation — Top: 8 real vs. reconstructed test tiles; Middle: 2D PCA of z_mean; Bottom: 8-step Forest-to-Residential interpolation.",
                    cap_style,
                ),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                _fit_image(OUTPUTS_DIR / "stage3_dcgan_vs_vae.png", usable_w, 4.0 * cm),
                Paragraph(
                    "Figure 6: Side-by-side comparison of DCGAN sharp adversarial samples (L2=11.31) vs. Beta-VAE smooth Gaussian prior samples (L2=7.17).",
                    cap_style,
                ),
            ]
        )
    )

    story.append(Paragraph("3.4 Personal Twist #2 — Smooth 24-Frame Beta-VAE Latent Walk", h2_style))
    story.append(
        Paragraph(
            f"Using cosine-eased interpolation alpha(t) = 0.5*(1 - cos(pi*t)) across {vae['twist2_gif_frames']} frames between the Forest medoid "
            f"and Residential medoid in 32-D latent space, we exported an animated GIF (<i>outputs/twist2_vae_latent_walk.gif</i>) demonstrating smooth "
            f"spectral transition from dark canopy green to grey/terracotta urban tones without abrupt discontinuities.",
            body_style,
        )
    )
    story.append(
        KeepTogether(
            [
                _fit_image(OUTPUTS_DIR / "twist2_latent_walk_grid.png", usable_w, 3.2 * cm),
                Paragraph(
                    "Figure 7: 16-frame contact sheet sampled across the 24-step Twist #2 Beta-VAE latent walk (Forest medoid to Residential medoid).",
                    cap_style,
                ),
            ]
        )
    )

    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 6: Subsection 2(d-1) Cosine Forward Diffusion + 2(d-2) SD Grid
    # ------------------------------------------------------------------
    story.append(Paragraph("3.5 Cosine Forward Diffusion Schedule (2d-1)", h2_style))
    fd = s4["forward_diffusion"]
    story.append(
        Paragraph(
            f"We implemented the Nichol &amp; Dhariwal (2021) cosine schedule from scratch for T={DIFFUSION_T} steps with offset s={fd['s']} "
            f"and clipped beta_t &lt;= {fd['max_beta']}. Unlike the linear schedule, which destroys signal too rapidly in early-to-mid steps, "
            f"the cosine curve preserves <b>{fd['probe_steps']['250']:.4f}</b> cumulative signal retention at t=250 (versus 0.2807 linear) before "
            f"converging cleanly to pure isotropic Gaussian noise at t=499 (alpha_bar = {fd['probe_steps']['499']:.5f}).",
            body_style,
        )
    )
    story.append(
        KeepTogether(
            [
                _fit_image(OUTPUTS_DIR / "stage4_forward_diffusion.png", usable_w, 5.7 * cm),
                Paragraph(
                    "Figure 8: Closed-form forward noising on an AnnualCrop tile across t={0, 50, 125, 250, 375, 499} and Cosine vs. Linear cumulative signal retention.",
                    cap_style,
                ),
            ]
        )
    )

    story.append(Paragraph("3.6 Pretrained Stable Diffusion v1-5 Guidance &amp; Step Ablation (2d-2)", h2_style))
    story.append(
        Paragraph(
            f"All 5 fine-tuned GPT-2 satellite prompts from Section 2.3 were synthesized using <i>{s4['stable_diffusion']['model_id']}</i> (FP16, "
            f"attention slicing, SEED={SEED}) across a 2x2 ablation grid of classifier-free guidance (GS=3.0 vs. 7.5) and denoising steps (25 vs. 50). "
            f"Higher guidance (GS=7.5) sharpens agricultural field boundaries, forest canopy texture, and highway lane markings.",
            body_style,
        )
    )
    story.append(
        KeepTogether(
            [
                _fit_image(OUTPUTS_DIR / "stage4_sd_grid.png", usable_w, 10.3 * cm),
                Paragraph(
                    "Figure 9: 5x4 Stable Diffusion v1-5 ablation grid across the 5 Stage 2 prompts (rows) and GS=[3.0, 7.5] x Steps=[25, 50] (columns).",
                    cap_style,
                ),
            ]
        )
    )

    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 7: Cross-Model CNN Evaluation, Copying Check & Gradio App
    # ------------------------------------------------------------------
    story.append(Paragraph("4. Cross-Model Evaluation, Copying Audit &amp; Gradio Studio", h1_style))
    story.append(Paragraph("4.1 EuroSAT CNN Benchmarking Across Real &amp; Synthetic Data (2e)", h2_style))
    cnn_r = s4["cnn_real_eval"]
    story.append(
        Paragraph(
            f"A 3-block convolutional classifier with BatchNorm, GlobalAveragePooling, and flip/translation augmentation achieved "
            f"<b>{cnn_r['test_accuracy']*100:.2f}%</b> accuracy on the 300 held-out EuroSAT test tiles (mean confidence {cnn_r['mean_test_confidence']:.4f}). "
            f"Per-class accuracy reached <b>100%</b> (Residential), <b>98%</b> (Forest), <b>92%</b> (Industrial), <b>88%</b> (AnnualCrop), "
            f"<b>68%</b> (Highway), and <b>62%</b> (River, where narrow waterways are occasionally confused with highways at 32x32).",
            body_style,
        )
    )

    eval_rows = [
        ["Dataset / Generator", "N", "Mean Top-1 Conf", "Class Entropy", "Target Alignment / Key Distribution"],
        [
            "Real EuroSAT Test",
            "300",
            f"{cnn_r['mean_test_confidence']:.4f}",
            "1.0000",
            "Test Acc = 84.67% (50/class ground truth)",
        ],
        [
            "DCGAN (64-dim z)",
            "60",
            f"{s4['dcgan_eval']['mean_top1_confidence']:.4f}",
            f"{s4['dcgan_eval']['class_diversity_entropy']:.4f}",
            "All 6 classes covered (Res=25, Hwy=11, Ind=8, Crop=6, For=6, Riv=4)",
        ],
        [
            "Beta-VAE (beta=2.0)",
            "60",
            f"{s4['vae_eval']['mean_top1_confidence']:.4f}",
            f"{s4['vae_eval']['class_diversity_entropy']:.4f}",
            "Mode concentration under high beta (AnnualCrop=45, Forest=15)",
        ],
        [
            "Stable Diffusion v1-5",
            "20",
            f"{s4['sd_eval']['mean_top1_confidence']:.4f}",
            f"{s4['sd_eval']['class_diversity_entropy']:.4f}",
            f"Target-Class Alignment = {s4['sd_eval']['target_class_accuracy']*100:.1f}% (12/20); GS=7.5,50 conf=0.8192",
        ],
    ]
    story.append(
        _styled_table(
            eval_rows,
            col_widths=[3.4 * cm, 1.0 * cm, 2.5 * cm, 2.2 * cm, 8.7 * cm],
            font_size=7.6,
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        KeepTogether(
            [
                _fit_image(OUTPUTS_DIR / "stage4_cnn_eval.png", usable_w, 5.5 * cm),
                Paragraph(
                    "Figure 10: Held-out EuroSAT test confusion matrix (84.67% acc) and CNN predicted class distributions across DCGAN, Beta-VAE, and SD.",
                    cap_style,
                ),
            ]
        )
    )

    story.append(Paragraph("4.2 50-Image Nearest-Neighbor Copying Audit &amp; Gradio Integration", h2_style))
    cp = s4["copying_check_50"]
    cp_rows = [
        ["Source (N=50)", "Count", "Min L2", "Mean L2", "Max L2", "Mean Cosine Sim", "Exact Copies"],
        [
            "Beta-VAE",
            "20",
            f"{cp['by_source']['Beta-VAE']['min_l2']:.4f}",
            f"{cp['by_source']['Beta-VAE']['mean_l2']:.4f}",
            f"{cp['by_source']['Beta-VAE']['max_l2']:.4f}",
            f"{cp['by_source']['Beta-VAE']['mean_cosine_sim']:.4f}",
            "0",
        ],
        [
            "DCGAN",
            "20",
            f"{cp['by_source']['DCGAN']['min_l2']:.4f}",
            f"{cp['by_source']['DCGAN']['mean_l2']:.4f}",
            f"{cp['by_source']['DCGAN']['max_l2']:.4f}",
            f"{cp['by_source']['DCGAN']['mean_cosine_sim']:.4f}",
            "0",
        ],
        [
            "Stable Diffusion (32x32)",
            "10",
            f"{cp['by_source']['StableDiff']['min_l2']:.4f}",
            f"{cp['by_source']['StableDiff']['mean_l2']:.4f}",
            f"{cp['by_source']['StableDiff']['max_l2']:.4f}",
            f"{cp['by_source']['StableDiff']['mean_cosine_sim']:.4f}",
            "0",
        ],
        [
            "Combined Overall",
            "50",
            f"{cp['min_l2']:.4f}",
            f"{cp['mean_l2']:.4f}",
            f"{cp['max_l2']:.4f}",
            f"{cp['mean_cosine_sim']:.4f}",
            str(cp["exact_copies_found"]),
        ],
    ]
    story.append(_styled_table(cp_rows, font_size=7.6))
    story.append(Spacer(1, 5))

    # Side-by-side layout for Copying Check + Gradio Smoke Test
    side_tbl = Table(
        [
            [
                _fit_copying_two_col(OUTPUTS_DIR / "stage4_copying_check.png", 9.6 * cm, 7.6 * cm),
                _fit_image(OUTPUTS_DIR / "stage5_gradio_smoke.png", 6.2 * cm, 6.2 * cm),
            ],
            [
                Paragraph(
                    "Figure 11: 10x2 nearest-neighbor audit (split into 2x5 columns) pairing synthetic tiles with closest real training tiles.",
                    cap_style,
                ),
                Paragraph(
                    f"Figure 12: Stage 5 Gradio smoke-test tile (512x512). BERT faithfulness=0.9906, On-Domain=71.34%, CNN={s5['top_predicted_class']} ({s5['top_confidence']*100:.2f}%).",
                    cap_style,
                ),
            ],
        ],
        colWidths=[usable_w * 0.58, usable_w * 0.42],
    )
    side_tbl.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(KeepTogether([side_tbl]))

    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 8: Model Card, Technical Limitations, Conclusion & References
    # ------------------------------------------------------------------
    story.append(Paragraph("5. Model Card, Ethical Analysis &amp; References", h1_style))
    mc_rows = [
        ["Model Card Section", "Project Specification & Audit Findings"],
        [
            Paragraph("<b>Model Details</b>", cell_bold),
            Paragraph(
                "Fine-tuned GPT-2 (124.4M), bert-base-uncased + LogisticRegression guardrail, DCGAN (latent=64), "
                "Convolutional Beta-VAE (beta=2.0), runwayml/stable-diffusion-v1-5 (FP16), EuroSAT 6-class CNN.",
                cell_style,
            ),
        ],
        [
            Paragraph("<b>Intended Use</b>", cell_bold),
            Paragraph(
                "Academic prototyping of paired geospatial prompt refinement, domain filtering, overhead tile synthesis, "
                "and synthetic data auditing. Not intended for cadastral surveying or legal zoning decisions.",
                cell_style,
            ),
        ],
        [
            Paragraph("<b>Training Data &amp; Licences</b>", cell_bold),
            Paragraph(
                "3,582 Wikipedia sentences (CC BY-SA 4.0) + 60 original captions; 800 EuroSAT RGB training tiles + 300 test "
                "tiles (MIT License / Copernicus Sentinel-2); 300 ag_news out-of-domain contrast sentences.",
                cell_style,
            ),
        ],
        [
            Paragraph("<b>Bias &amp; Representation</b>", cell_bold),
            Paragraph(
                "EuroSAT reflects European landscapes across 34 countries and under-represents tropical, arid, and informal "
                "urban settlements. English Wikipedia captions carry North American/European terminology priors.",
                cell_style,
            ),
        ],
        [
            Paragraph("<b>Misuse &amp; Dual-Use Risks</b>", cell_bold),
            Paragraph(
                "Synthetic satellite imagery could be misused to fabricate environmental damage, illegal deforestation, or "
                "unverified land claims. All generated imagery must carry synthetic provenance metadata.",
                cell_style,
            ),
        ],
        [
            Paragraph("<b>Technical Limitations</b>", cell_bold),
            Paragraph(
                "DCGAN, Beta-VAE, and CNN operate at 32x32 RGB-only resolution, discarding Sentinel-2 Near-Infrared (B8) and "
                "SWIR bands critical for vegetation/water separation. Beta=2.0 induces VAE blurriness and prior mode bias.",
                cell_style,
            ),
        ],
    ]
    story.append(_styled_table(mc_rows, col_widths=[4.0 * cm, 13.8 * cm], font_size=7.8))
    story.append(Spacer(1, 6))

    story.append(Paragraph("6. Conclusion", h1_style))
    story.append(
        Paragraph(
            "Across all five stages, domain adaptation consistently improved generative fidelity and measurability. Fine-tuning GPT-2 "
            "cut validation perplexity by 30.4% (47.12 to 32.81) while maintaining novel composition; BERT embeddings verified 98.33% "
            "domain separability; DCGAN overcame FC-GAN speckle across all 6 land-use classes (entropy 0.8849); Beta-VAE provided "
            "continuous latent interpolation (Twist #2); and Stable Diffusion v1-5 paired with our 84.67%-accurate CNN and 50-image copying "
            "audit delivered a reproducible, guardrail-verified Gradio assistant.",
            body_style,
        )
    )

    story.append(Paragraph("7. References &amp; Repository Artifacts", h1_style))
    refs = [
        "[1] Vaswani, A., et al. (2017). Attention Is All You Need. <i>NeurIPS</i>.",
        "[2] Radford, A., et al. (2019). Language Models are Unsupervised Multitask Learners (GPT-2). <i>OpenAI</i>.",
        "[3] Devlin, J., et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. <i>NAACL-HLT</i>.",
        "[4] Radford, A., Metz, L., &amp; Chintala, S. (2016). Unsupervised Representation Learning with Deep Convolutional GANs. <i>ICLR</i>.",
        "[5] Higgins, I., et al. (2017). beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework. <i>ICLR</i>.",
        "[6] Nichol, A., &amp; Dhariwal, P. (2021). Improved Denoising Diffusion Probabilistic Models. <i>ICML</i>.",
        "[7] Rombach, R., et al. (2022). High-Resolution Image Synthesis with Latent Diffusion Models. <i>CVPR</i>.",
        "[8] Helber, P., et al. (2019). EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification. <i>IEEE JSTARS</i>.",
        f"[9] Project Source Code, Master Notebook, Model Card &amp; Artifacts: <link href='{GITHUB_URL}' color='#065A60'><u>{GITHUB_URL}</u></link>",
    ]
    ref_style = ParagraphStyle(
        "RefStyle",
        parent=body_style,
        fontSize=8.3,
        leading=11.5,
        spaceAfter=2.5,
        leftIndent=10,
        firstLineIndent=-10,
    )
    for r in refs:
        story.append(Paragraph(r, ref_style))

    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 9: Appendix — Worked Mathematical Derivation (Beta-VAE)
    # ------------------------------------------------------------------
    math_body = ParagraphStyle(
        "MathBody",
        parent=body_style,
        fontName="DejaVu",
        fontSize=8.8,
        leading=12.6,
        spaceAfter=4,
    )
    math_eq = ParagraphStyle(
        "MathEq",
        parent=body_style,
        fontName="DejaVuMono",
        fontSize=8.6,
        leading=12.5,
        alignment=TA_LEFT,
        textColor=NAVY,
        spaceAfter=0,
    )

    def _eq_box(expr_html: str) -> Table:
        box = Table([[Paragraph(expr_html, math_eq)]], colWidths=[usable_w])
        box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), BG_ACCENT),
                    ("BOX", (0, 0), (-1, -1), 0.7, TEAL),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        return box

    story.append(
        Paragraph(
            "Appendix: Worked Mathematical Derivation — \u03b2-VAE Reparameterization &amp; KL Divergence",
            ParagraphStyle(
                "AppH1",
                parent=h1_style,
                fontName="DejaVu-Bold",
                fontSize=12.0,
            ),
        )
    )
    story.append(
        Paragraph(
            f"<b>Student:</b> {STUDENT_NAME} &nbsp;|&nbsp; <b>Register No:</b> {REGISTER_NO} &nbsp;|&nbsp; "
            f"<b>Locked Parameters:</b> SEED={SEED}, \u03b2 = {VAE_BETA:.1f}, latent_dim = 32 (2-D slice illustrated)",
            math_body,
        )
    )

    story.append(Paragraph("Step 1: Encoder Outputs (\u03bc, log \u03c3\u00b2) &amp; Standard Deviation \u03c3", ParagraphStyle("AppH2_1", parent=h2_style, fontName="DejaVu-Bold")))
    story.append(
        Paragraph(
            "Given an encoded EuroSAT <i>Forest</i> tile, consider a 2-dimensional slice of the convolutional encoder outputs "
            "\u03bc = [1.20, \u22120.80]\u1d40 and log \u03c3\u00b2 = [0.0000, \u22121.3863]\u1d40. Each latent standard deviation is computed as "
            "\u03c3\u2c7c = exp(0.5 \u00b7 log \u03c3\u2c7c\u00b2):",
            math_body,
        )
    )
    s1_tbl = _styled_table(
        [
            ["Dimension j", "Mean \u03bc_j", "log \u03c3_j\u00b2", "Std \u03c3_j = exp(0.5 \u00b7 log \u03c3_j\u00b2)", "Variance \u03c3_j\u00b2 = exp(log \u03c3_j\u00b2)"],
            ["j = 1", "1.2000", "0.0000", "exp(0.00000) = 1.0000", "1.0000"],
            ["j = 2", "-0.8000", "-1.3863", "exp(-0.69315) = 0.5000", "0.2500"],
        ],
        col_widths=[2.4 * cm, 2.4 * cm, 2.6 * cm, 5.4 * cm, 5.0 * cm],
        font_size=7.9,
        header_bg=TEAL,
        font_name="DejaVu",
    )
    story.append(s1_tbl)
    story.append(Spacer(1, 5))

    story.append(Paragraph("Step 2: Reparameterization Trick (z = \u03bc + \u03c3 \u2299 \u03b5)", ParagraphStyle("AppH2_2", parent=h2_style, fontName="DejaVu-Bold")))
    story.append(
        Paragraph(
            "To enable backpropagation through stochastic sampling in <i>Sampling.call()</i>, draw \u03b5 ~ N(0, I\u2082) "
            "with \u03b5 = [0.50, \u22121.00]\u1d40 and compute the differentiable latent vector z:",
            math_body,
        )
    )
    story.append(
        _eq_box(
            "z\u2081 = \u03bc\u2081 + \u03c3\u2081 \u00b7 \u03b5\u2081 =  1.20 + (1.0000)( 0.50) =  1.7000<br/>"
            "z\u2082 = \u03bc\u2082 + \u03c3\u2082 \u00b7 \u03b5\u2082 = -0.80 + (0.5000)(-1.00) = -1.3000   \u21d2   z = [1.7000, -1.3000]\u1d40<br/>"
            "Gradients: \u2202z/\u2202\u03bc = 1,  \u2202z/\u2202\u03c3 = \u03b5  (unblocked gradient flow to encoder)"
        )
    )
    story.append(Spacer(1, 5))

    story.append(Paragraph("Step 3: Analytical KL Divergence D_KL(q(z|x) \u2225 N(0, I))", ParagraphStyle("AppH2_3", parent=h2_style, fontName="DejaVu-Bold")))
    story.append(
        Paragraph(
            "Using the closed-form Gaussian KL formula implemented in <i>BetaVAE._compute_losses()</i>, "
            "D_KL = \u22120.5 \u00b7 \u2211 (1 + log \u03c3_j\u00b2 \u2212 \u03bc_j\u00b2 \u2212 \u03c3_j\u00b2):",
            math_body,
        )
    )
    kl_tbl = _styled_table(
        [
            ["Dimension j", "\u03bc_j\u00b2", "\u03c3_j\u00b2", "1 + log \u03c3_j\u00b2 - \u03bc_j\u00b2 - \u03c3_j\u00b2", "Contribution -0.5 \u00b7 term"],
            ["j = 1", "1.4400", "1.0000", "1 + 0.0000 - 1.4400 - 1.0000 = -1.4400", "0.72000 nats"],
            ["j = 2", "0.6400", "0.2500", "1 - 1.3863 - 0.6400 - 0.2500 = -1.2763", "0.63815 nats"],
            ["Total (Sum)", "-", "-", "-1.4400 + (-1.2763) = -2.7163", "D_KL = 1.35815 nats"],
        ],
        col_widths=[2.4 * cm, 1.8 * cm, 1.8 * cm, 7.6 * cm, 4.2 * cm],
        font_size=7.8,
        header_bg=TEAL,
        font_name="DejaVu",
    )
    story.append(kl_tbl)
    story.append(Spacer(1, 5))

    story.append(Paragraph("Step 4: Weighted \u03b2-VAE Objective (\u03b2 = 2.0) &amp; Observed Epoch-80 Alignment", ParagraphStyle("AppH2_4", parent=h2_style, fontName="DejaVu-Bold")))
    story.append(
        _eq_box(
            "L_total = L_recon + \u03b2 \u00b7 D_KL  (with pixel-summed BCE L_recon = 1936.10, \u03b2 = 2.0)<br/>"
            "2-D Worked Example : L_total = 1936.10 + 2.0 \u00d7 1.35815 = 1936.10 + 2.7163 = 1938.8163<br/>"
            "Stage 3 Epoch-80   : L_recon = 1936.10, KL = 4.13 nats (32-D) \u21d2 L_total = 1936.10 + 2.0(4.13) = 1944.36"
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "Because \u03b2 = 2.0 > 1 applies twice the standard ELBO KL penalty, latent coordinates remain tightly regularized near "
            "N(0, I), enabling smooth 24-frame cosine-eased interpolation (Personal Twist #2) between Forest and Residential manifolds.",
            math_body,
        )
    )

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[OK] Generated report -> {out_pdf}")
    return out_pdf


if __name__ == "__main__":
    build_report()
