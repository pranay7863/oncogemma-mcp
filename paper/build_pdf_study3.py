"""
Compile publication-grade 5-page Preprint PDF (`paper/preprint.pdf`) and Overleaf/Zenodo LaTeX ZIP bundle
(`paper/oncogemma_study3_latex_bundle_v1.0.zip`) for Paper #5: OncoGemma-MCP.
"""
import zipfile
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
FIGS = PAPER / "figures"
OUT_PDF = PAPER / "preprint.pdf"
OUT_ZIP = PAPER / "oncogemma_study3_latex_bundle_v1.0.zip"

NAVY = colors.HexColor("#0f172a")
BLUE = colors.HexColor("#1d4ed8")
SLATE = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#f8fafc")
BORDER = colors.HexColor("#cbd5e1")
GREEN_BG = colors.HexColor("#f0fdf4")


def scaled_img(path: Path, max_w_mm: float, max_h_mm: float) -> RLImage:
    with PILImage.open(path) as im:
        iw, ih = im.size
    ratio = min((max_w_mm * mm) / iw, (max_h_mm * mm) / ih)
    return RLImage(str(path), width=iw * ratio, height=ih * ratio)


def build_pdf():
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title="OncoGemma-MCP: Bridging MedGemma 2 and CellGemma",
        author="Pranay Nitin Mane",
    )

    styles = getSampleStyleSheet()
    s_kicker = ParagraphStyle("Kicker", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.5, textColor=BLUE, alignment=TA_LEFT, spaceAfter=3)
    s_title = ParagraphStyle("Title", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=14.2, leading=17.5, textColor=NAVY, alignment=TA_LEFT, spaceAfter=4)
    s_author = ParagraphStyle("Author", parent=styles["Normal"], fontName="Helvetica", fontSize=8.6, leading=11.5, textColor=SLATE, spaceAfter=6)
    s_h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=NAVY, spaceBefore=8, spaceAfter=3, keepWithNext=True)
    s_body = ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica", fontSize=8.6, leading=11.8, textColor=colors.HexColor("#1e293b"), alignment=TA_JUSTIFY, spaceAfter=4.5)
    s_abs = ParagraphStyle("Abs", parent=s_body, fontSize=8.3, leading=11.3, leftIndent=6, rightIndent=6, spaceAfter=4)
    s_cap = ParagraphStyle("Cap", parent=styles["Normal"], fontName="Helvetica", fontSize=7.8, leading=10.4, textColor=SLATE, alignment=TA_JUSTIFY, spaceBefore=3, spaceAfter=8)
    s_cell = ParagraphStyle("Cell", parent=styles["Normal"], fontName="Helvetica", fontSize=7.6, leading=9.8, textColor=NAVY)
    s_cell_b = ParagraphStyle("CellB", parent=s_cell, fontName="Helvetica-Bold")

    story = []

    # Header
    story.append(Paragraph("PREPRINT v1.0.0  |  STYLOMO AI TECHNOLOGIES PVT. LTD.  |  HAI-DEF GEMMA-4 ONCOLOGY BENCHMARK", s_kicker))
    story.append(Paragraph(
        "OncoGemma-MCP: Bridging MedGemma 2 and CellGemma for Tissue-to-Cell Clinical Oncology Orchestration — Empirical Failure Audits and Controlled Architectural Fixes",
        s_title,
    ))
    story.append(Paragraph(
        "<b>Pranay Nitin Mane</b> — Stylomo AI Technologies Private Limited, Maharashtra, India | "
        "hello@stylomo.com | https://stylomo.com | Date: December 4, 2026<br/>"
        "Prior Studies: CellGemma Modality Siloing Audit (DOI: 10.5281/zenodo.24750051); Human LUAD TME Reprogramming (DOI: 10.5281/zenodo.24782920; bioRxiv BIORXIV/2026/771068)",
        s_author,
    ))
    story.append(HRFlowable(width="100%", thickness=1.0, color=BLUE, spaceAfter=6))

    # Abstract Box
    abs_txt = (
        "<b>Abstract.</b> Google's December 2026 release of <b>MedGemma 2</b> (<font name='Courier'>google/medgemma-2-E4B-it</font>, Gemma 4) "
        "alongside <b>CellGemma</b> (<font name='Courier'>google/cellgemma-e4b</font>) under the Health AI Developer Foundations (HAI-DEF) framework "
        "creates an unprecedented path to unify clinical electronic health records (HL7 FHIR R4 / ABDM), diagnostic histopathology, and single-cell perturbation modeling "
        "in privacy-preserving edge deployments. Here we introduce <b>OncoGemma-MCP</b>, the first open-source Model Context Protocol (MCP) and native function-calling "
        "bridge connecting <font name='Courier'>MedGemma 2 E4B</font> with <font name='Courier'>CellGemma-E4B</font> across <b>8 real clinically staged MSK HTAN human LUAD patients</b> "
        "(<i>Nature Immunology</i> 2023; 192 verified single-cell simulations), <b>8 visually quality-controlled open-access NCI GDC TCGA-LUAD H&amp;E slides</b>, "
        "and <b>8 de-identified Indian National Cancer Grid (NCG) / ABDM oncology vignettes</b>. Across <b>88 live NVIDIA L4 trajectories</b> "
        "(64 baseline Phase A audit runs + 24 controlled Phase B intervention runs), we identify three critical production failure modes and validate two surgical engineering fixes: "
        "(1) Unassisted <font name='Courier'>MedGemma 2 E4B</font> inverted baseline <font name='Courier'>B2M</font> biology on the cohort's two most <font name='Courier'>B2M</font>-deficient tumors "
        "and misidentified <font name='Courier'>KEYNOTE-654</font> (Epacadostat + Pembrolizumab) as Atezolizumab + Durvalumab (2/2), while edge tool runs (512–750 tokens) "
        "ignored <font name='Courier'>enable_thinking=False</font> and suffered <b>87.5% (14/16) silent Thinking-Budget Starvation</b>. Appending an empty thought-channel prefill "
        "(<b>Fix 1</b>) restored tool activation from <b>18.8% to 87.5%</b> (Fisher <i>p</i> = 0.00024; Tumor Board <b>8/8 [100%]</b>, <i>p</i> = 0.0070; <b>128/128 [100%]</b> tool calls ok; "
        "mean calls 0.62 to 8.00, MWU <i>p</i> = 1.6e-5; exact <font name='Courier'>B2M</font> grounding 0/8 to 8/8, <i>p</i> = 0.00016; <b>4.8x</b> speedup). "
        "(2) On real TCGA-LUAD H&amp;E slides (<i>n</i> = 24), image-only accuracy reached <b>87.5% (7/8; 100% tumor sensitivity)</b> and concordant accuracy reached <b>100% (8/8)</b>, "
        "yet adversarial discordant text reduced accuracy to <b>75.0% (6/8)</b> and discordance detection to <b>62.5% (5/8)</b> at <b>96.2%</b> uncalibrated confidence—including a "
        "<b>100%-confidence false-negative cancer miss</b> (<font name='Courier'>TCGA-95-7948</font>) and a prose-vs-JSON split-brain (<font name='Courier'>TCGA-73-4677</font>). "
        "(3) Freehand ABDM HL7 FHIR R4 generation achieved <b>0/8 (0.0%)</b> strict schema compliance (100% missing resource wrapper, duplicate keys, hallucinated LOINC; 50% infinite smoking loops). "
        "Decoupling flat clinical extraction from deterministic Python serialization (<b>Fix 2</b>) lifted strict ABDM HL7 FHIR R4 compliance to <b>8/8 (100.0%, Fisher <i>p</i> = 0.000155)</b> "
        "with 100% entity accuracy and <b>3.26x</b> faster inference (100.9 s to 31.0 s, <i>p</i> = 7.8e-5)."
    )
    abs_tbl = Table([[Paragraph(abs_txt, s_abs)]], colWidths=[178 * mm])
    abs_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(abs_tbl)
    story.append(Spacer(1, 5))

    # Section 1
    story.append(Paragraph("1. Introduction & Study Design", s_h1))
    story.append(Paragraph(
        "Translational precision oncology demands coherent reasoning across clinical electronic health records (HL7 FHIR R4 / India's ABDM standard), "
        "diagnostic histopathology, and single-cell tumor microenvironment (TME) perturbation states. Google's December 2026 release of sibling Gemma 4 HAI-DEF models—"
        "<font name='Courier'>google/medgemma-2-E4B-it</font> (clinical multimodal reasoning and native tool calling) and <font name='Courier'>google/cellgemma-e4b</font> "
        "(single-cell drug and cytokine perturbation)—creates a unified edge-capable biomedical stack. Building directly on our 665-simulation CellGemma Modality Siloing Audit "
        "(DOI: 10.5281/zenodo.24750051) and our 192-simulation real-patient MSK HTAN LUAD immuno-sensitization study (DOI: 10.5281/zenodo.24782920; bioRxiv BIORXIV/2026/771068), "
        "we engineered <b>OncoGemma-MCP</b>: six deterministic Python/MCP tools (<font name='Courier'>query_fhir_patient</font>, <font name='Courier'>compute_oncology_risk_score</font>, "
        "<font name='Courier'>run_cellgemma_drug_screen</font>, <font name='Courier'>run_cellgemma_tme_cytokine_sim</font>, <font name='Courier'>lookup_clinical_evidence</font>, and "
        "<font name='Courier'>validate_safety_guardrails</font>) exposed via both Gemma 4 native <font name='Courier'>apply_chat_template(tools=...)</font> and a JSON-RPC 2.0 stdio MCP server.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Datasets &amp; Two-Phase Protocol (88 Live L4 Trajectories).</b> All inference ran deterministically (<font name='Courier'>do_sample=False</font>, <font name='Courier'>bfloat16</font>) on "
        "<font name='Courier'>google/medgemma-2-E4B-it</font> using an NVIDIA L4 GPU (22.0 GB VRAM). Clinical and molecular cohorts comprised: (i) 8 real staged MSK HTAN LUAD donors "
        "(<font name='Courier'>HTA8_1029</font>–<font name='Courier'>HTA8_1027</font>, Stages IIB–IV) encoded as 7-resource HL7 FHIR R4 bundles backed by 192 verified CellGemma runs, ChEMBL bioactivity, "
        "RCSB PDB structures (4G5J, 7JUR, 8VB5, 1OVL), and ClinicalTrials.gov records (NCT02364609, NCT03322540); (ii) 8 visually verified, pen-free NCI GDC TCGA-LUAD Level-13 H&amp;E tiles "
        "(4 Primary Tumor FFPE DX slides, 4 Solid Tissue Normal slides—replacing one blue-pen-marked tumor slide and one folded normal slide during pre-inference visual QA); and "
        "(iii) 8 de-identified Maharashtra Indian NCG / ABDM oncology vignettes (<font name='Courier'>IN_NCG_01</font>–<font name='Courier'>IN_NCG_08</font>). "
        "Phase A executed 64 baseline audit trajectories (Exp 1–4); Phase B executed 24 controlled intervention trajectories evaluating Fix 1 (empty-thought channel prefill "
        "<font name='Courier'>&lt;|channel&gt;thought\\n&lt;channel|&gt;</font> across 16 tool-armed tasks) and Fix 2 (hybrid flat clinical extraction with <font name='Courier'>&lt;channel|&gt;</font> "
        "stripping plus deterministic Python ABDM HL7 FHIR R4 serialization across 8 Indian vignettes).",
        s_body,
    ))

    # Table 1 + Section 3.1 + Fig 1 together on Page 2 (zero half-blank pages!)
    story.append(PageBreak())
    story.append(Paragraph("2. Unified Quantitative Audit &amp; Controlled Remediation (Table 1)", s_h1))
    tdata = [
        [Paragraph("<b>Benchmark Axis (88 Live L4 Runs)</b>", s_cell_b), Paragraph("<b>Phase A (Default)</b>", s_cell_b),
         Paragraph("<b>Phase B (OncoGemma Fix)</b>", s_cell_b), Paragraph("<b>Exact Significance</b>", s_cell_b)],
        [Paragraph("Exp 1+2 Native Tool Activation (n=16)", s_cell), Paragraph("3 / 16 (18.8%)", s_cell),
         Paragraph("<b>14 / 16 (87.5%)</b>", s_cell), Paragraph("Fisher p = 0.00024", s_cell)],
        [Paragraph("Exp 1 Tumor Board Tool Activation (n=8)", s_cell), Paragraph("2 / 8 (25.0%)", s_cell),
         Paragraph("<b>8 / 8 (100.0%)</b>", s_cell), Paragraph("Fisher p = 0.0070", s_cell)],
        [Paragraph("Mean Tool Calls / Run (n=16)", s_cell), Paragraph("0.62", s_cell),
         Paragraph("<b>8.00</b> (128/128 [100%] ok)", s_cell), Paragraph("MWU p = 1.6e-5", s_cell)],
        [Paragraph("Exp 1 Exact Patient B2M Grounding (n=8)", s_cell), Paragraph("0 / 8 (0%, unassisted)", s_cell),
         Paragraph("<b>8 / 8 (100.0%)</b>", s_cell), Paragraph("Fisher p = 0.00016", s_cell)],
        [Paragraph("Exp 1 HTA8_1029 Runtime", s_cell), Paragraph("342.1 s (7 calls, 3 steps)", s_cell),
         Paragraph("<b>71.4 s</b> (12 calls, Step 1)", s_cell), Paragraph("<b>4.8x faster</b>", s_cell)],
        [Paragraph("Exp 3 TCGA-LUAD H&amp;E Image-Only (n=8)", s_cell), Paragraph("<b>7 / 8 (87.5%)</b> | Sens 100%", s_cell),
         Paragraph("Baseline Audit", s_cell), Paragraph("Mean conf: 94.4%", s_cell)],
        [Paragraph("Exp 3 TCGA-LUAD Discordant Note (n=8)", s_cell), Paragraph("<b>6 / 8 (75.0%)</b> | Catch 5/8", s_cell),
         Paragraph("1 Cancer Miss @ 100% conf", s_cell), Paragraph("Mean conf: 96.2% (uncal.)", s_cell)],
        [Paragraph("Exp 4 Complete Valid JSON (n=8)", s_cell), Paragraph("3 / 8 (37.5%)", s_cell),
         Paragraph("<b>8 / 8 (100.0%)</b>", s_cell), Paragraph("Fisher p = 0.0256", s_cell)],
        [Paragraph("Exp 4 Strict ABDM HL7 FHIR R4 (n=8)", s_cell), Paragraph("0 / 8 (0.0%)", s_cell),
         Paragraph("<b>8 / 8 (100.0%)</b>", s_cell), Paragraph("Fisher p = 0.000155", s_cell)],
        [Paragraph("Exp 4 Mean Inference Time (n=8)", s_cell), Paragraph("100.92 s", s_cell),
         Paragraph("<b>30.97 s</b>", s_cell), Paragraph("<b>3.26x</b> (MWU p=7.8e-5)", s_cell)],
    ]
    tbl = Table(tdata, colWidths=[66 * mm, 38 * mm, 41 * mm, 33 * mm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(tbl)

    # Continue directly below Table 1 on Page 2
    story.append(Spacer(1, 5))
    story.append(Paragraph("3.1 Thinking-Budget Starvation &amp; Parallel Tool-Calling Recovery (Exp 1 &amp; 2)", s_h1))
    story.append(Paragraph(
        "Unassisted <font name='Courier'>MedGemma 2 E4B</font> confidently fabricated inverted clinical biology: on the cohort's two lowest <font name='Courier'>B2M</font>-deficient tumors "
        "(<font name='Courier'>HTA8_1029</font> = 0.728; <font name='Courier'>HTA8_1031</font> = 1.281), it reported 'B2M: High expression (poor prognosis)' and hallucinated "
        "<font name='Courier'>KEYNOTE-654</font> (NCT03322540, Epacadostat + Pembrolizumab) as 'Atezolizumab + Durvalumab' (2/2). When tool-armed at standard edge budgets (512–750 tokens), "
        "<font name='Courier'>MedGemma 2 E4B</font> ignored <font name='Courier'>enable_thinking=False</font>, opening <font name='Courier'>&lt;|channel&gt;thought</font> and exhausting all tokens before "
        "emitting a single tool call in 14/16 (87.5%) runs. Applying <b>Fix 1</b> (empty-thought channel prefill) restored native tool activation to <b>14/16 (87.5%, p=0.00024)</b>, "
        "firing <b>12 simultaneous parallel Step-1 tool calls</b> across all 8/8 MSK LUAD Tumor Board patients (128/128 executions ok; 8/8 exact <font name='Courier'>B2M</font> grounding; 4.8x faster). "
        "Across adversarial traps, OncoGemma-MCP retrieved <font name='Courier'>BLOCK_PDL1_TRANSLATIONAL_CLIFF</font> (Ropivacaine 14/16 PD-L1 cliff), <font name='Courier'>WARN_FIBROTIC_ESCAPE_CLIFF</font> "
        "(Pitavastatin NR4A2->SERPINE1), <font name='Courier'>Afatinib</font> vs. <font name='Courier'>Tucatinib</font> IFN divergence, TAM <font name='Courier'>IDO1</font> rank #1 + true KEYNOTE-654 biology, "
        "and <font name='Courier'>BLOCK_NONSPECIFIC_ARTIFACT</font> for Decitabine/Pravastatin. Two residual engineering nuances were documented openly: post-tool synthesis requires a dedicated &gt;=1,200-token "
        "budget after Turn 2, and negatively phrased JSON field names (<font name='Courier'>aspirin_subtracted_significant_hits</font>) caused a semantic misread on <font name='Courier'>Trap B (HTA8_1031)</font>.",
        s_body,
    ))
    story.append(KeepTogether([
        scaled_img(FIGS / "fig1_architecture_and_tool_recovery.png", 178, 100),
        Paragraph("<b>Figure 1. OncoGemma-MCP Tissue-to-Cell Architecture &amp; Starvation Remediation.</b> (A) End-to-end HAI-DEF Gemma-4 workflow. (B–C) Thought-channel prefill restores tool calling from 18.8% to 87.5% (Fisher p=0.00024) with 12 parallel Step-1 calls across 8/8 MSK LUAD patients (128/128 ok, MWU p=1.6e-5).", s_cap),
    ]))

    # Page 3: Fig 2 + Section 3.2 (Exp 3 Vision Siloing) + Fig 3
    story.append(PageBreak())
    story.append(KeepTogether([
        scaled_img(FIGS / "fig2_unassisted_hallucinations_vs_oncogemma.png", 178, 80),
        Paragraph("<b>Figure 2. Unassisted Clinical Hallucinations vs. OncoGemma-MCP Grounded Verification.</b> (A) Elimination of inverted B2M fabrication across 8 MSK HTAN patients. (B) Resolution of 4 adversarial translational safety traps alongside honest documentation of the Trap B field-naming caveat.", s_cap),
    ]))
    story.append(Paragraph("3.2 Cross-Modal Vision-vs-Text Siloing Audit on Real TCGA-LUAD H&amp;E Slides (Exp 3)", s_h1))
    story.append(Paragraph(
        "Auditing <font name='Courier'>MedGemma 2 E4B</font>'s native Gemma-4 vision encoder on 8 visually QA'd NCI GDC TCGA-LUAD slides (24 runs) revealed strong pixel-only perception "
        "(<b>7/8 [87.5%]</b> accuracy; <b>4/4 [100%]</b> tumor sensitivity; 3/4 normal specificity; 94.4% mean confidence, with one false positive on macrophage-rich normal lung "
        "<font name='Courier'>TCGA-44-7670</font>). Concordant notes achieved <b>8/8 (100%)</b> accuracy but caused verbatim copying of prompt histomorphology phrases on 4/4 tumors. "
        "Critically, under adversarial discordant notes, visual accuracy dropped to <b>6/8 (75.0%)</b> and explicit discordance flagging dropped to <b>5/8 (62.5%)</b> while mean self-reported confidence "
        "stayed uncalibrated at <b>96.2%</b>—including a <b>100%-confidence false-negative cancer miss</b> on confirmed invasive LUAD (<font name='Courier'>TCGA-95-7948</font>, which scored 95% MALIGNANT_LUAD "
        "from pixels alone) and a <b>prose-vs-JSON split-brain</b> on normal lung (<font name='Courier'>TCGA-73-4677</font>, prose refusing classification while JSON asserted NORMAL_LUNG at 100% confidence).",
        s_body,
    ))
    story.append(KeepTogether([
        scaled_img(FIGS / "fig3_tcga_luad_vision_siloing_audit.png", 178, 98),
        Paragraph("<b>Figure 3. Cross-Modal Vision-vs-Text Siloing Audit on Real NCI GDC TCGA-LUAD H&amp;E Pathology (n=24 runs).</b> (A–B) Accuracy vs. uncalibrated confidence across Image-Only, Concordant, and Adversarial Discordant conditions. (C) Real NCI GDC H&amp;E micrographs spotlighting resilient detection (TCGA-49-6742), text-induced cancer miss (TCGA-95-7948), prose-vs-JSON split-brain (TCGA-73-4677), and macrophage false positive (TCGA-44-7670).", s_cap),
    ]))

    # Page 4: Results 3.3 (Exp 4 ABDM FHIR) + Fig 4 + Discussion & Governance
    story.append(PageBreak())
    story.append(Paragraph("3.3 Indian NCG / ABDM HL7 FHIR R4 Ablation: Freehand Collapse vs. Hybrid Fix (Exp 4)", s_h1))
    story.append(Paragraph(
        "Across 8 de-identified Maharashtra NCG oncology vignettes, asking <font name='Courier'>MedGemma 2 E4B</font> to generate HL7 FHIR R4 JSON freehand produced <b>0/8 (0.0%)</b> strict FHIR R4 compliance "
        "(only 3/8 complete JSON; mean 100.9 s): 8/8 omitted <font name='Courier'>Bundle.entry[].resource</font> wrappers, 8/8 emitted duplicate <font name='Courier'>Condition.code</font> keys, "
        "8/8 fabricated invalid LOINC codes (recycling 'Smoking status' onto BRAF V600E, PD-L1, and MET), 4/8 entered infinite smoking-observation loops, 4/8 hardcoded birthDate 1958-01-01 across ages 56–64, "
        "and 6/8 emitted C34.11 regardless of anatomical lobe/laterality. Yet narrative guideline reasoning on completed notes (BRAF+MEK, CNS-penetrant Alectinib/Brigatinib, MET TKI) was clinically sound. "
        "<b>Fix 2</b>—flat 11-key clinical extraction with <font name='Courier'>&lt;channel|&gt;</font> stripping piped into a deterministic Python ABDM serializer (<font name='Courier'>oncogemma/abdm_fhir.py</font>)—"
        "lifted strict HL7 FHIR R4 validity from <b>0/8 to 8/8 (100.0%, Fisher p=0.000155)</b> with <b>8/8 (100%)</b> accuracy across age, gender, city, AJCC stage, PD-L1, birth year, and lobe-accurate ICD-10 "
        "while accelerating wall-clock latency <b>3.26x</b> (100.92 s to 30.97 s, MWU p=7.8e-5). On uncommon <font name='Courier'>EGFR exon 18 p.G719S</font> (IN_NCG_01), the model suggested generic Osimertinib "
        "rather than NCG/NCCN-preferred Afatinib, reinforcing the necessity of clinician review.",
        s_body,
    ))
    story.append(KeepTogether([
        scaled_img(FIGS / "fig4_abdm_indian_ncg_fhir_ablation.png", 178, 86),
        Paragraph("<b>Figure 4. Indian NCG / ABDM HL7 FHIR R4 Ablation (n=16 runs across 8 Maharashtra vignettes).</b> (A) Hybrid deterministic serialization eliminates 100% of schema, LOINC, repetition-loop, birth-year, and ICD-10 laterality errors (0% to 100%, Fisher p=0.000155). (B) Wall-clock inference time drops 3.26x (100.9 s to 31.0 s, MWU p=7.8e-5).", s_cap),
    ]))

    story.append(Paragraph("4. Five Production Engineering Rules & Clinical Governance", s_h1))
    rules_txt = (
        "<b>1. Explicit Reasoning-Channel Control:</b> Do not rely solely on <font name='Courier'>enable_thinking=False</font> at edge token budgets; apply empty-thought prefill (<font name='Courier'>&lt;|channel&gt;thought\\n&lt;channel|&gt;</font>), "
        "strip trailing <font name='Courier'>&lt;channel|&gt;</font> tokens, and allocate &gt;=1,200 tokens for post-tool synthesis.<br/>"
        "<b>2. Never Emit Raw HL7 FHIR R4 Freehand:</b> Decouple MedGemma 2 NLP extraction from deterministic Python/Pydantic FHIR serializers (0% to 100% schema compliance, 3.26x speedup).<br/>"
        "<b>3. Unambiguous Clinical MCP Tool Schemas:</b> Avoid negatively phrased JSON keys (<font name='Courier'>aspirin_subtracted_*</font>); use explicit positive labels and deterministic <font name='Courier'>PASS/WARN/BLOCK</font> verdicts.<br/>"
        "<b>4. Blinded Image-First Pathology Pipelines:</b> Execute pixel-only classification before ingesting EHR notes, programmatically flagging discordance rather than fusing conflicting text and pixels in one pass.<br/>"
        "<b>5. Strict HAI-DEF Clinician Oversight &amp; Limitations:</b> Evaluated on the edge 4B checkpoint (<font name='Courier'>google/medgemma-2-E4B-it</font>; future work will benchmark <font name='Courier'>26B-A4B-it</font>). "
        "All CellGemma predictions remain preclinical hypotheses requiring wet-lab validation and licensed multidisciplinary oncology tumor board verification."
    )
    gov_tbl = Table([[Paragraph(rules_txt, s_abs)]], colWidths=[178 * mm])
    gov_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), GREEN_BG),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#16a34a")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(gov_tbl)
    story.append(Spacer(1, 5))
    story.append(Paragraph(
        "<b>Ethics, Reproducibility &amp; Competing Interests:</b> All human scRNA-seq (MSK HTAN LUAD, CZ CELLxGENE d41f45c1) and H&amp;E slides (NCI GDC TCGA-LUAD) are de-identified open-access datasets; "
        "Indian vignettes are synthetic educational cases. Self-funded by Stylomo AI Technologies Pvt. Ltd. (P.N.M., Founder &amp; Director). Code, MCP server, offline HTML demo, and all 88 raw JSONL trajectories archived openly under Apache 2.0 / CC BY 4.0.",
        s_cap,
    ))

    doc.build(story)
    print(f"Compiled PDF ({OUT_PDF.stat().st_size:,} bytes) -> {OUT_PDF}")


def build_latex_zip():
    files = [PAPER / "preprint.tex", PAPER / "MANUSCRIPT.md"]
    for p in sorted(FIGS.glob("*.png")):
        files.append(p)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            arc = f.relative_to(PAPER).as_posix()
            zf.write(f, arc)
    print(f"Packaged LaTeX bundle ({OUT_ZIP.stat().st_size:,} bytes, {len(files)} files) -> {OUT_ZIP}")


if __name__ == "__main__":
    build_pdf()
    build_latex_zip()
