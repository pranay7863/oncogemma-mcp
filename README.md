# OncoGemma-MCP: Bridging `MedGemma 2` and `CellGemma` for Tissue-to-Cell Clinical Oncology Orchestration

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24815441.svg)](https://doi.org/10.5281/zenodo.24815441)
[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF%20(4%20pages)-b31b1b.svg)](paper/preprint.pdf)
[![Study 2 DOI](https://img.shields.io/badge/Study%202%20DOI-10.5281%2Fzenodo.24782920-blue.svg)](https://doi.org/10.5281/zenodo.24782920)
[![Study 1 DOI](https://img.shields.io/badge/Study%201%20DOI-10.5281%2Fzenodo.24750051-blue.svg)](https://doi.org/10.5281/zenodo.24750051)
[![License: Apache 2.0 / CC BY 4.0](https://img.shields.io/badge/License-Apache%202.0%20%2F%20CC%20BY%204.0-green.svg)](LICENSE)
[![Benchmark](https://img.shields.io/badge/Live%20MedGemma%202%20Runs-88%20NVIDIA%20L4%20Trajectories-purple.svg)](stats/study3_master_metrics.json)

**Author:** Pranay Nitin Mane — *Stylomo AI Technologies Private Limited* (`hello@stylomo.com` | [stylomo.com](https://stylomo.com))  
**Date:** December 4, 2026 | **Release:** `v1.0.0`

---

## Overview

**OncoGemma-MCP** is the first open-source Model Context Protocol (MCP) and native function-calling bridge uniting Google's December 2026 Gemma-4 HAI-DEF sibling models—**`google/medgemma-2-E4B-it`** (clinical EHR/FHIR, histopathology, and guideline reasoning) and **`google/cellgemma-e4b`** (single-cell perturbation simulation)—evaluated across **88 live NVIDIA L4 trajectories** (`64` Phase A audit runs + `24` Phase B controlled intervention runs) on:
- **8 real staged MSK HTAN human LUAD patients** (*Nature Immunology* 2023; HL7 FHIR R4 / ABDM bundles + 192 verified `CellGemma-E4B` runs)
- **8 visually quality-controlled open-access NCI GDC TCGA-LUAD H&E histopathology tiles** (`4` Primary Tumor `DX` slides + `4` Solid Tissue Normal slides)
- **8 de-identified Indian National Cancer Grid (NCG) / ABDM Maharashtra NSCLC clinical vignettes**

---

## Headline Empirical Results (88 Live `google/medgemma-2-E4B-it` Runs)

| Benchmark Axis | Phase A (Default / Unpatched) | Phase B (`OncoGemma-MCP` Fixed) | Exact Significance |
| :--- | :---: | :---: | :---: |
| **Exp 1+2 Native Tool Activation (`n = 16`)** | 3 / 16 (18.8%) *(87.5% starved in `<\|channel>thought`)* | **14 / 16 (87.5%)** | **Fisher `p = 0.00024`** |
| **Exp 1 Tumor Board Tool Activation (`n = 8`)** | 2 / 8 (25.0%) | **8 / 8 (100.0%)** *(12 parallel calls in Step 1)* | **Fisher `p = 0.0070`** |
| **Mean Tool Calls / Run (`n = 16`)** | 0.62 | **8.00** (**128/128 [100%]** `ok=True`) | **MWU `p = 1.6 × 10⁻⁵`** |
| **Exp 1 Exact Patient `B2M` Grounding (`n = 8`)** | 0 / 8 (0%, unassisted inverted `B2M` on lowest donors!) | **8 / 8 (100.0%)** | **Fisher `p = 0.00016`** |
| **Exp 1 `HTA8_1029` Runtime** | 342.1 s (7 calls, 3 turns) | **71.4 s** (12 calls, Step 1) | **4.8× faster** |
| **Exp 3 Real TCGA-LUAD H&E Image-Only (`n = 8`)** | **7 / 8 (87.5%)** · 100% tumor sens | — *(baseline vision audit)* | Mean conf: 94.4% |
| **Exp 3 Adversarial Discordant Note (`n = 8`)** | **6 / 8 (75.0%)** · **5/8 (62.5%)** catch | **100%-conf cancer miss (`TCGA-95-7948`)** + prose/JSON split-brain (`TCGA-73-4677`) | Mean conf: **96.2%** (uncalibrated) |
| **Exp 4 Complete Valid JSON (`n = 8`)** | 3 / 8 (37.5%) *(50% infinite smoking loops)* | **8 / 8 (100.0%)** *(with `<channel\|>` strip)* | **Fisher `p = 0.0256`** |
| **Exp 4 Strict ABDM HL7 FHIR R4 (`n = 8`)** | **0 / 8 (0.0%)** *(100% missing wrapper, dup keys, bogus LOINC)* | **8 / 8 (100.0%)** *(100% entity & ICD-10 lobe acc)* | **Fisher `p = 0.000155`** |
| **Exp 4 Mean Latency per Clinical Note (`n = 8`)** | 100.92 s | **30.97 s** | **3.26× faster** (`p = 7.8 × 10⁻⁵`) |

---

## Visual Highlights

### Figure 1 — OncoGemma-MCP Architecture & Thinking-Budget Starvation Recovery
![Figure 1](paper/figures/fig1_architecture_and_tool_recovery.png)

### Figure 3 — Cross-Modal Vision-vs-Text Siloing Audit on Real NCI GDC TCGA-LUAD H&E Slides
![Figure 3](paper/figures/fig3_tcga_luad_vision_siloing_audit.png)

### Figure 4 — Indian NCG / ABDM HL7 FHIR R4 Compliance & Latency Ablation
![Figure 4](paper/figures/fig4_abdm_indian_ncg_fhir_ablation.png)

---

## Quick Start

1. **Run the 6-Tool Unit Test Suite (No GPU Needed):**
   ```bash
   python tests/test_oncogemma_tools.py
   ```
2. **Launch the JSON-RPC 2.0 Stdio MCP Server:**
   ```bash
   python -m oncogemma.mcp_server
   ```
3. **Open the Standalone Offline Tumor Board Demo:**
   Open [`demo/oncogemma_tumor_board.html`](demo/oncogemma_tumor_board.html) directly in any browser (zero server or internet required).
4. **Reproduce Figures & Preprint Locally (from archived 88-run JSONL logs):**
   ```bash
   python scripts/05_analyze_full_88runs.py
   uv run --with matplotlib --with numpy --with pillow python paper/make_figures_study3.py
   uv run --python 3.12 --with reportlab --with pillow python paper/build_pdf_study3.py
   ```
5. **Re-Run Live `google/medgemma-2-E4B-it` Trajectories on Google Colab (NVIDIA L4):**
   Accept Google's HAI-DEF terms at `https://huggingface.co/google/medgemma-2-E4B-it`, upload `colab/OncoGemma_MedGemma2_Benchmark_L4.ipynb` and `colab/oncogemma_colab_bundle.zip` (plus `colab/oncogemma_phaseB_fix_runner.py` for Phase B).

---

## Clinical Governance Notice (HAI-DEF Compliance)
All molecular perturbation outputs (`CellGemma-E4B`) and clinical decision-support briefs (`MedGemma 2 E4B`) are **research and clinician-in-the-loop workflow prototypes only**. They are not cleared medical devices and must undergo experimental wet-lab validation and licensed multidisciplinary oncology tumor board verification prior to any patient care decision.
