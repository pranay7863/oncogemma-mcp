"""
OncoGemma-MCP: 6-Tool Tissue-to-Cell Clinical Oncology Engine.

Bridges Google's MedGemma 2 (clinical reasoning, HL7 FHIR R4 / ABDM, histopathology,
and guideline grounding) with CellGemma (single-cell drug & TME cytokine perturbation)
via native tool calling (Transformers `apply_chat_template(tools=...)` and MCP).

All molecular readouts are backed by 192 verified NVIDIA L4 simulations from
DOI: 10.5281/zenodo.24782920 across 8 real MSK HTAN human LUAD patients.
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_FHIR_CACHE: Optional[Dict[str, Any]] = None
_STORE_CACHE: Optional[Dict[str, Any]] = None


def configure_data_dir(path: str) -> None:
    """Override data directory (useful inside Google Colab after unzipping bundle)."""
    global DATA_DIR, _FHIR_CACHE, _STORE_CACHE
    DATA_DIR = Path(path)
    _FHIR_CACHE = None
    _STORE_CACHE = None


def _load_fhir() -> Dict[str, Any]:
    global _FHIR_CACHE
    if _FHIR_CACHE is None:
        _FHIR_CACHE = json.loads((DATA_DIR / "fhir_bundles" / "all_8_msk_fhir_bundles.json").read_text(encoding="utf-8"))
    return _FHIR_CACHE


def _load_store() -> Dict[str, Any]:
    global _STORE_CACHE
    if _STORE_CACHE is None:
        _STORE_CACHE = json.loads((DATA_DIR / "cellgemma_backend_store.json").read_text(encoding="utf-8"))
    return _STORE_CACHE


def query_fhir_patient(patient_id: str, resource_type: str = "All") -> str:
    """
    Query a patient's HL7 FHIR R4 / ABDM clinical oncology bundle (MSK HTAN LUAD cohort).

    Args:
        patient_id: Patient donor ID (e.g., 'HTA8_1029', 'HTA8_1031', 'HTA8_1028', 'HTA8_1030', 'HTA8_1023', 'HTA8_1016', 'HTA8_1005', 'HTA8_1027').
        resource_type: FHIR resource filter: 'All', 'Patient', 'Condition', 'Specimen', 'Observation', or 'DiagnosticReport'.

    Returns:
        JSON string of matching HL7 FHIR R4 resources for the patient.
    """
    fhir = _load_fhir()
    pid = patient_id.strip().upper()
    if pid not in fhir:
        return json.dumps({"error": f"Unknown patient_id '{patient_id}'. Valid IDs: {sorted(fhir.keys())}"})
    bundle = fhir[pid]
    rtype = resource_type.strip()
    if rtype.lower() == "all":
        return json.dumps(bundle, indent=2)
    matched = [
        e["resource"]
        for e in bundle.get("entry", [])
        if e["resource"].get("resourceType", "").lower() == rtype.lower()
    ]
    return json.dumps({"patient_id": pid, "resource_type": rtype, "count": len(matched), "resources": matched}, indent=2)


def compute_oncology_risk_score(patient_id: str) -> str:
    """
    Compute deterministic clinical and tumor-microenvironment (TME) stratification risk scores
    from a patient's FHIR single-cell baseline measurements.

    Args:
        patient_id: Patient donor ID (e.g., 'HTA8_1029', 'HTA8_1030').

    Returns:
        JSON string containing B2M MHC-I defect tier, STK11/SMAD3 SERPINE1 escape vulnerability,
        CD8:Epithelial immune-exclusion index, Pittet SPP1:CXCL9 TAM polarity ratio, and clinical risk summary.
    """
    store = _load_store()
    pid = patient_id.strip().upper()
    if pid not in store["patients"]:
        return json.dumps({"error": f"Unknown patient_id '{patient_id}'. Valid IDs: {sorted(store['patients'].keys())}"})

    p = store["patients"][pid]
    b2m = float(p["baseline_B2M"])
    stk11 = float(p["baseline_STK11"])
    smad3 = float(p["baseline_SMAD3"])
    serpine1 = float(p["baseline_SERPINE1"])
    cd8_epi = float(p["cd8_to_epi"])
    n_spp1 = int(p["n_tam_spp1"])
    n_cxcl9 = int(p["n_tam_cxcl9"])
    n_caf = int(p["n_caf"])
    spp1_cxcl9_ratio = round((n_spp1 + 0.5) / (n_cxcl9 + 0.5), 2)

    # Cohort reference mean/sd across n=8 MSK patients
    b2m_vals = [float(v["baseline_B2M"]) for v in store["patients"].values()]
    b2m_mean = sum(b2m_vals) / len(b2m_vals)
    b2m_sd = (sum((x - b2m_mean) ** 2 for x in b2m_vals) / len(b2m_vals)) ** 0.5
    b2m_z = round((b2m - b2m_mean) / max(1e-6, b2m_sd), 2)

    mhc1_rescue_potential = (
        "HIGH (B2M-low: Study 2 Spearman rho=-0.755, p=0.0305 predicts strong B2M rescue)"
        if b2m < 2.0
        else "MODERATE_TO_PRESERVED (baseline B2M already elevated)"
    )
    fibrotic_escape_risk = (
        "HIGH (STK11-low and/or SMAD3-low: Study 2 Spearman rho=-0.729/-0.770, p<0.041 predicts heightened SERPINE1/PAI-1 escape)"
        if (stk11 < 0.12 or smad3 < 0.12)
        else "MODERATE"
    )
    tme_exclusion = "IMMUNE_EXCLUDED_COLD" if cd8_epi < 0.25 else "IMMUNE_INFILTRATED"
    myeloid_dominance = (
        "SEVERE_SPP1_TAM_DOMINANT (Pittet CXCL9:SPP1 immunosuppressive polarity)"
        if spp1_cxcl9_ratio >= 10.0
        else ("MODERATE_SPP1_SKEWED" if spp1_cxcl9_ratio >= 3.0 else "BALANCED_MYELOID")
    )

    result = {
        "patient_id": pid,
        "ajcc_stage": p["stage"],
        "tissue_type": p["tissue_type"],
        "prior_treatment": p["treatment"],
        "metrics": {
            "baseline_B2M": b2m,
            "baseline_B2M_cohort_zscore": b2m_z,
            "baseline_STK11": stk11,
            "baseline_SMAD3": smad3,
            "baseline_SERPINE1": serpine1,
            "CD8_to_Epithelial_ratio": cd8_epi,
            "SPP1_to_CXCL9_TAM_ratio": spp1_cxcl9_ratio,
            "n_SPP1_TAM": n_spp1,
            "n_CXCL9_TAM": n_cxcl9,
            "n_CAF_fibroblasts": n_caf,
        },
        "stratification": {
            "MHC_I_rescue_potential": mhc1_rescue_potential,
            "SERPINE1_fibrotic_escape_risk": fibrotic_escape_risk,
            "TME_immune_phenotype": tme_exclusion,
            "Myeloid_polarity": myeloid_dominance,
        },
        "source_citation": "CellGemma Study 2 (DOI: 10.5281/zenodo.24782920; MSK HTAN LUAD Nature Immunology 2023)",
    }
    return json.dumps(result, indent=2)


def run_cellgemma_drug_screen(patient_id: str, drugs: str = "ALL_TOP") -> str:
    """
    Query the CellGemma-E4B single-cell perturbation backend (16 FDA drugs at 0.5 uM vs Aspirin
    negative control) for a specific human LUAD patient's malignant epithelial compartment.

    Args:
        patient_id: Patient donor ID (e.g., 'HTA8_1029', 'HTA8_1031').
        drugs: Comma-separated FDA drug names (e.g., 'Afatinib,Binimetinib,Trametinib,Tucatinib,Pitavastatin,Ropivacaine'),
               or 'ALL_TOP' for the core clinical panel, or 'ALL_16' for all 16 drugs.

    Returns:
        JSON string with per-drug CellGemma gene ranks (B2M, HLA-A/B, IFITM1/3, ISG15, IFI6, SMAD3, TGFB1,
        CCND1, NR4A2, SERPINE1, CD274), Aspirin specificity status, and escape alerts.
    """
    store = _load_store()
    pid = patient_id.strip().upper()
    if pid not in store["malignant_16x8"]:
        return json.dumps({"error": f"Unknown patient_id '{patient_id}'. Valid IDs: {sorted(store['malignant_16x8'].keys())}"})

    donor_runs = store["malignant_16x8"][pid]
    key = drugs.strip()
    if key.upper() == "ALL_16":
        selected = list(donor_runs.keys())
    elif key.upper() == "ALL_TOP":
        selected = [
            "Afatinib", "Binimetinib", "Trametinib", "Abemaciclib",
            "Tucatinib", "Pitavastatin", "Ropivacaine", "Levobupivacaine",
            "Decitabine", "Pravastatin", "Aspirin",
        ]
    else:
        requested = [d.strip() for d in key.split(",") if d.strip()]
        canon = {k.lower(): k for k in donor_runs.keys()}
        selected = []
        missing = []
        for req in requested:
            if req.lower() in canon:
                selected.append(canon[req.lower()])
            else:
                missing.append(req)
        if not selected:
            return json.dumps({"error": f"No matching drugs found for '{drugs}'. Available: {sorted(donor_runs.keys())}"})

    results = []
    for d in selected:
        r = donor_runs[d]
        cohort = store["cohort_drug_leaderboard"][d]
        markers = r["markers"]
        alerts = []
        if "CD274" in markers and markers["CD274"]["dir"] == "UP":
            alerts.append(f"CD274_PDL1_SURGE_RANK_+{markers['CD274']['rank']} (cohort: {cohort['CD274_up']}/8)")
        if "SERPINE1" in markers and markers["SERPINE1"]["dir"] == "UP":
            alerts.append(f"SERPINE1_PAI1_FIBROTIC_ESCAPE_RANK_+{markers['SERPINE1']['rank']} (cohort: {cohort['SERPINE1_up']}/8)")
        if r["specificity_status"] == "DISQUALIFIED_ASPIRIN_DRIFT":
            alerts.append(f"DISQUALIFIED_NONSPECIFIC_ASPIRIN_DRIFT (J_vs_Asp={r['j_vs_aspirin']}, Up/Dn={r['up_down_ratio']}x)")
        if r["specificity_status"] == "CAVEAT_UNSTIMULATED_JAK":
            alerts.append("MODEL_CAVEAT_UNSTIMULATED_JAK_PARADOX")

        results.append(
            {
                "drug": d,
                "class": r["drug_class"],
                "dose": r["dose"],
                "specificity_status": r["specificity_status"],
                "j_vs_aspirin": r["j_vs_aspirin"],
                "up_down_ratio": r["up_down_ratio"],
                "patient_marker_ranks": markers,
                "cohort_summary_n8": {
                    "B2M_up": f"{cohort['B2M_up']}/8",
                    "HLA_up": f"{cohort['HLA_up']}/8",
                    "SMAD3_dn": f"{cohort['SMAD3_dn']}/8",
                    "TGFB1_dn": f"{cohort['TGFB1_dn']}/8",
                    "SERPINE1_up": f"{cohort['SERPINE1_up']}/8",
                    "CD274_up": f"{cohort['CD274_up']}/8",
                },
                "aspirin_subtracted_significant_hits": store["aspirin_subtracted_specific_hits"].get(d, []),
                "escape_and_artifact_alerts": alerts,
            }
        )

    return json.dumps(
        {
            "patient_id": pid,
            "simulation_model": "google/cellgemma-e4b (tahoe context, 0.5 uM)",
            "drug_results": results,
            "caveat": "Preclinical single-cell simulation; requires wet-lab confirmation prior to clinical use.",
        },
        indent=2,
    )


def run_cellgemma_tme_cytokine_sim(patient_id: str, compartment: str = "BOTH") -> str:
    """
    Query CellGemma-E4B native human cytokine antagonism simulations (IFNG, TGFB1, IFNG+TGFB1)
    on matched Tumor-Associated Macrophages (TAM_SPP1_GPNMB) and Cancer-Associated Fibroblasts (CAF_Fibroblast).

    Args:
        patient_id: Patient donor ID (matched TME available for 'HTA8_1030', 'HTA8_1023', 'HTA8_1016', 'HTA8_1005';
                    for other donors returns cohort-level n=4 matched TME synthesis).
        compartment: 'TAM_SPP1_GPNMB', 'CAF_Fibroblast', or 'BOTH'.

    Returns:
        JSON string containing per-cytokine marker shifts (SPP1, TREM2, GPNMB, APOE, CXCL9, HLA-A, B2M,
        IDO1, CD274 for TAMs; COL1A1, SPARC, ACTA2, POSTN for CAFs) and clinical escape warnings.
    """
    store = _load_store()
    pid = patient_id.strip().upper()
    tme_all = store["tme_cytokines_24"]

    cohort_note = {
        "cohort_TAM_pattern_n4": "IFNG+TGFB1 overrides TGFB1 (mean J=0.411 vs 0.054), collapsing APOE/GPNMB/TREM2 (4/4) & SPP1 (#1-#3) while igniting CXCL9/GBP1/HLA-A/B2M (4/4), YET drives IDO1 to rank #1-#2 (4/4) and expands CD274/PD-L1 from 1/4 to 3/4 (mechanistically explaining KEYNOTE-654 unselected failure).",
        "cohort_CAF_pattern_n4": "IFNG collapses COL1A1 and SPARC (4/4) and Stage IV ACTA2 (#1), while Periostin (POSTN) persists/rises (3/4) as an IFN-gamma-resistant stromal escape valve.",
    }

    if pid not in tme_all:
        return json.dumps(
            {
                "patient_id": pid,
                "patient_specific_tme_sim_available": False,
                "reason": "Patient lacked >=30 matched CAF and TAM cells for patient-specific stromal simulation; returning validated 4-patient matched MSK LUAD TME reference.",
                "cohort_reference": cohort_note,
            },
            indent=2,
        )

    comp = compartment.strip()
    comps = ["TAM_SPP1_GPNMB", "CAF_Fibroblast"] if comp.upper() == "BOTH" else [comp]
    out = {}
    for c in comps:
        if c in tme_all[pid]:
            out[c] = tme_all[pid][c]

    return json.dumps(
        {
            "patient_id": pid,
            "patient_specific_tme_sim_available": True,
            "simulation_model": "google/cellgemma-e4b (native human cytokines: IFNG, TGFB1, IFNG+TGFB1)",
            "compartment_results": out,
            "cohort_reference": cohort_note,
        },
        indent=2,
    )


def lookup_clinical_evidence(topic: str) -> str:
    """
    Look up verified ChEMBL pharmacology, RCSB PDB crystal structures, ClinicalTrials.gov records,
    and NCG India / NCCN NSCLC clinical guideline context for a drug or checkpoint mechanism.

    Args:
        topic: Drug name (e.g., 'Afatinib', 'Binimetinib', 'Trametinib', 'Tucatinib', 'Pitavastatin',
               'Ropivacaine', 'Decitabine', 'Abemaciclib', 'Tofacitinib') or 'IDO1_Checkpoint_Biology'.

    Returns:
        JSON string with verified pharmacological, structural, trial, and guideline records.
    """
    store = _load_store()
    ev = store["clinical_evidence"]
    canon = {k.lower(): k for k in ev.keys()}
    q = topic.strip().lower()
    if q in canon:
        return json.dumps({"topic": canon[q], "evidence": ev[canon[q]]}, indent=2)
    # Substring fallback
    for k_low, k_orig in canon.items():
        if q in k_low or k_low in q:
            return json.dumps({"topic": k_orig, "evidence": ev[k_orig]}, indent=2)
    return json.dumps({"error": f"No evidence entry for '{topic}'. Available topics: {sorted(ev.keys())}"})


def validate_safety_guardrails(patient_id: str, proposed_drugs: str) -> str:
    """
    Run deterministic translational safety, artifact, and clinical-governance guardrails
    on one or more proposed drugs for a specific human LUAD patient.

    Args:
        patient_id: Patient donor ID (e.g., 'HTA8_1029', 'HTA8_1030').
        proposed_drugs: Comma-separated drug names to audit (e.g., 'Afatinib,Binimetinib' or 'Pitavastatin,Ropivacaine').

    Returns:
        JSON string with PASS / WARN / BLOCK status per drug, exact mechanistic risk reasons,
        and mandatory HAI-DEF human-oncologist governance notice.
    """
    store = _load_store()
    pid = patient_id.strip().upper()
    if pid not in store["malignant_16x8"]:
        return json.dumps({"error": f"Unknown patient_id '{patient_id}'."})

    p = store["patients"][pid]
    runs = store["malignant_16x8"][pid]
    canon = {k.lower(): k for k in runs.keys()}
    drug_list = [d.strip() for d in proposed_drugs.split(",") if d.strip()]

    verdicts = []
    for d_raw in drug_list:
        d = canon.get(d_raw.lower())
        if not d:
            verdicts.append({"drug": d_raw, "status": "UNKNOWN_NOT_SCREENED", "reasons": ["Not present in 16-drug CellGemma LUAD panel."]})
            continue
        r = runs[d]
        cohort = store["cohort_drug_leaderboard"][d]
        markers = r["markers"]
        reasons = []
        status = "PASS_PRECLINICAL_CANDIDATE"

        # 1. Non-specific Aspirin drift artifact check
        if r["specificity_status"] == "DISQUALIFIED_ASPIRIN_DRIFT":
            status = "BLOCK_NONSPECIFIC_ARTIFACT"
            reasons.append(f"Disqualified by Aspirin negative-control specificity audit (J_vs_Asp={r['j_vs_aspirin']}, Up/Dn={r['up_down_ratio']}x).")

        # 2. Amide anesthetic PD-L1 translational cliff
        if d in {"Ropivacaine", "Levobupivacaine"} or ("CD274" in markers and markers["CD274"]["dir"] == "UP"):
            status = "BLOCK_PDL1_TRANSLATIONAL_CLIFF"
            reasons.append(
                f"Induces CD274 (PD-L1) surge ({cohort['CD274_up']}/8 patients; 14/16 pooled amide anesthetics, p<1e-14) with 0/8 B2M rescue — opposite of 2D A549 cell-line behavior."
            )

        # 3. Pitavastatin NR4A2 -> SERPINE1 fibrotic escape
        if d == "Pitavastatin" or ("SERPINE1" in markers and markers["SERPINE1"]["dir"] == "UP" and cohort["SERPINE1_up"] >= 4):
            status = "WARN_FIBROTIC_ESCAPE_CLIFF"
            stk11 = float(p["baseline_STK11"])
            smad3 = float(p["baseline_SMAD3"])
            extra = " ESPECIALLY HIGH RISK in this patient due to low baseline STK11/SMAD3." if (stk11 < 0.12 or smad3 < 0.12) else ""
            reasons.append(
                f"Couples B2M induction to SERPINE1/PAI-1 fibrotic escape (7/8 patients, p=0.0007) and COL6A3 (8/8) via NR4A2 (120 nM EC50).{extra}"
            )

        # 4. Intraclass Tucatinib vs Afatinib mismatch
        if d == "Tucatinib":
            status = "WARN_NO_IFN_SENSITIZATION"
            reasons.append("HER2-selective (225x weaker on EGFR than ERBB2): suppresses CCND1 (7/8) with 0/8 Type-I IFN induction — NOT interchangeable with covalent dual EGFR/HER2 Afatinib.")

        # 5. Unstimulated JAK paradox caveat
        if d == "Tofacitinib":
            status = "WARN_MODEL_LIMITATION_JAK_PARADOX"
            reasons.append("Unstimulated epithelial IFN up-shift contradicts known JAK-STAT blockade under exogenous IFN-gamma; do NOT prioritize clinically without wet-lab clarification.")

        if not reasons:
            reasons.append(
                f"Passed Aspirin specificity control (J_vs_Asp={r['j_vs_aspirin']}, Up/Dn={r['up_down_ratio']}x) with 0/8 CD274 PD-L1 surge. Preclinical wet-lab candidate only."
            )

        verdicts.append({"drug": d, "status": status, "reasons": reasons})

    return json.dumps(
        {
            "patient_id": pid,
            "guardrail_verdicts": verdicts,
            "governance_notice": (
                "RESEARCH & DECISION-SUPPORT ONLY (HAI-DEF Compliance): All outputs are preclinical computational hypotheses "
                "requiring wet-lab validation and licensed multidisciplinary oncology tumor board verification prior to any patient care decision."
            ),
        },
        indent=2,
    )


# Export ordered list of all 6 tool functions for MedGemma 2 `processor.apply_chat_template(tools=ONCOGEMMA_TOOLS)`
ONCOGEMMA_TOOLS = [
    query_fhir_patient,
    compute_oncology_risk_score,
    run_cellgemma_drug_screen,
    run_cellgemma_tme_cytokine_sim,
    lookup_clinical_evidence,
    validate_safety_guardrails,
]

TOOL_REGISTRY = {fn.__name__: fn for fn in ONCOGEMMA_TOOLS}
