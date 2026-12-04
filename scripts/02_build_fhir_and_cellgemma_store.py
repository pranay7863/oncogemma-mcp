"""
Step 2: Build:
  1. 8 standards-compliant HL7 FHIR R4 / ABDM-compatible patient bundles from real MSK HTAN LUAD patients
     (Nature Immunology 2023; CZ CELLxGENE d41f45c1-1b7b-4573-a998-ac5c5acb1647).
  2. Self-contained `cellgemma_backend_store.json` aggregating all 128 malignant drug simulations +
     24 matched CAF/TAM cytokine simulations + Aspirin specificity audit + verified ChEMBL/PDB/NCT/NCG evidence.
  3. 8 realistic de-identified Indian NCG/ABDM oncology clinical notes for Experiment 4.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUDY2 = ROOT.parent / "study2_nsclc_tme"
FHIR_DIR = ROOT / "data" / "fhir_bundles"
FHIR_DIR.mkdir(parents=True, exist_ok=True)

TARGET_DONORS = [
    "HTA8_1029",
    "HTA8_1031",
    "HTA8_1028",
    "HTA8_1030",
    "HTA8_1023",
    "HTA8_1016",
    "HTA8_1005",
    "HTA8_1027",
]

MALIGNANT_MARKERS = [
    "B2M", "HLA-A", "HLA-B", "HLA-C", "HLA-E", "CALR",
    "IFITM1", "IFITM3", "ISG15", "IFI6", "IRF1", "STAT1",
    "CCND1", "NR4A2", "EGR1", "DUSP6",
    "TGFB1", "SMAD3", "SERPINE1", "COL6A3", "FN1", "VIM",
    "CD274", "IDO1", "NT5E", "CD47",
]

TME_MARKERS = [
    "COL1A1", "COL1A2", "COL3A1", "ACTA2", "FN1", "POSTN", "SPARC", "TAGLN", "SERPINE1", "SMAD3", "TGFB1",
    "IRF1", "STAT1", "HLA-A", "HLA-B", "B2M", "CD274",
    "SPP1", "GPNMB", "APOE", "CD163", "MRC1", "TREM2", "C1QA",
    "CXCL9", "CXCL10", "CXCL11", "GBP1", "ISG15", "HLA-DRA", "IDO1",
]


def load_csv_dict(path: Path, key_col: str):
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row[key_col]] = row
    return out


def gene_rank(up_list, dn_list, gene):
    if gene in up_list:
        return {"dir": "UP", "rank": up_list.index(gene) + 1}
    if gene in dn_list:
        return {"dir": "DOWN", "rank": dn_list.index(gene) + 1}
    return None


def build_fhir_bundle(meta_row: dict, strat_row: dict) -> dict:
    did = meta_row["donor_id"]
    stage = meta_row["stage"]
    tissue_type = meta_row["tissue_type"]
    treatment = meta_row["treatment"]
    smoking = meta_row["smoking"]
    pack_years = float(meta_row["pack_years"])
    sex = meta_row["sex"]

    n_epi = int(meta_row["n_mal_epi"])
    n_caf = int(meta_row["n_caf"])
    n_tam_spp1 = int(meta_row["n_tam_spp1"])
    n_tam_cxcl9 = int(meta_row["n_tam_cxcl9"])
    n_cd8 = int(meta_row["n_cd8"])
    n_treg = int(meta_row["n_treg"])
    cd8_to_epi = float(meta_row["cd8_to_epi"])
    spp1_to_cxcl9 = round((n_tam_spp1 + 0.5) / (n_tam_cxcl9 + 0.5), 2)

    b2m = float(strat_row["baseline_B2M"])
    stk11 = float(strat_row["baseline_STK11"])
    smad3 = float(strat_row["baseline_SMAD3"])
    serpine1 = float(strat_row["baseline_SERPINE1"])
    hla_a = float(meta_row["epi_HLAA"])
    cd274 = float(meta_row["epi_CD274"])
    caf_col1a1 = float(meta_row["caf_COL1A1"])
    tam_spp1_expr = float(meta_row["tam_SPP1"])
    cd8_gzmb = float(meta_row["cd8_GZMB"])

    b2m_tier = "DEFICIENT_LOW" if b2m < 2.0 else "PRESERVED"
    stk11_tier = "LOW_RISK_ESCAPE" if stk11 < 0.12 else "MODERATE_PRESERVED"
    tme_phenotype = "IMMUNE_EXCLUDED_COLD" if cd8_to_epi < 0.25 else "IMMUNE_INFILTRATED"

    has_matched_tme_sim = did in {"HTA8_1030", "HTA8_1023", "HTA8_1016", "HTA8_1005"}

    bundle = {
        "resourceType": "Bundle",
        "id": f"fhir-abdm-bundle-{did}",
        "meta": {
            "profile": [
                "http://hl7.org/fhir/StructureDefinition/Bundle",
                "https://nrces.in/ndhm/fhir/r4/StructureDefinition/DiagnosticReportRecord",
            ],
            "source": "MSK-HTAN-LUAD-NatureImmunology-2023-CELLxGENE-d41f45c1",
        },
        "type": "collection",
        "timestamp": "2026-12-04T08:40:00+05:30",
        "entry": [
            {
                "resource": {
                    "resourceType": "Patient",
                    "id": did,
                    "identifier": [
                        {"system": "https://humantumoratlas.org/donor", "value": did},
                        {"system": "https://mskcc.org/sample", "value": meta_row["sample"]},
                    ],
                    "gender": sex,
                    "active": True,
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "id": f"cond-luad-{did}",
                    "subject": {"reference": f"Patient/{did}"},
                    "clinicalStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical", "code": "active"}]},
                    "code": {
                        "coding": [
                            {"system": "http://snomed.info/sct", "code": "254626006", "display": "Adenocarcinoma of lung"},
                            {"system": "http://hl7.org/fhir/sid/icd-10", "code": "C34.90", "display": "Malignant neoplasm of unspecified part of bronchus or lung"},
                        ],
                        "text": f"Lung Adenocarcinoma (LUAD), AJCC Stage {stage} ({tissue_type})",
                    },
                    "stage": [{"summary": {"text": f"AJCC Stage {stage}"}, "type": {"text": tissue_type}}],
                    "note": [{"text": f"Prior systemic treatment status: {treatment}. Smoking status: {smoking} ({pack_years} pack-years)."}],
                }
            },
            {
                "resource": {
                    "resourceType": "Specimen",
                    "id": f"spec-{did}",
                    "subject": {"reference": f"Patient/{did}"},
                    "accessionIdentifier": {"value": meta_row["sample"]},
                    "type": {"text": f"Human LUAD {tissue_type} Biospecimen (scRNA-seq profiled, n={meta_row['n_total']} cells)"},
                    "note": [
                        {
                            "text": f"Pure malignant epithelial cells: {n_epi}; CAFs: {n_caf}; SPP1+ TAMs: {n_tam_spp1}; CXCL9+ TAMs: {n_tam_cxcl9}; CD8+ T cells: {n_cd8}; Tregs: {n_treg}."
                        }
                    ],
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "id": f"obs-smoking-{did}",
                    "status": "final",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "72166-2", "display": "Tobacco smoking status"}]},
                    "subject": {"reference": f"Patient/{did}"},
                    "valueString": f"{smoking} smoker ({pack_years} pack-years)",
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "id": f"obs-biomarkers-{did}",
                    "status": "final",
                    "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "laboratory"}]}],
                    "code": {"coding": [{"system": "http://loinc.org", "code": "81247-9", "display": "Single-cell malignant epithelial immune & escape biomarker panel (log1p CP10K)"}]},
                    "subject": {"reference": f"Patient/{did}"},
                    "component": [
                        {"code": {"text": "B2M_baseline"}, "valueQuantity": {"value": b2m, "unit": "log1p_CP10K"}, "interpretation": [{"text": b2m_tier}]},
                        {"code": {"text": "HLA-A_baseline"}, "valueQuantity": {"value": hla_a, "unit": "log1p_CP10K"}},
                        {"code": {"text": "CD274_PDL1_baseline"}, "valueQuantity": {"value": cd274, "unit": "log1p_CP10K"}},
                        {"code": {"text": "STK11_baseline"}, "valueQuantity": {"value": stk11, "unit": "log1p_CP10K"}, "interpretation": [{"text": stk11_tier}]},
                        {"code": {"text": "SMAD3_baseline"}, "valueQuantity": {"value": smad3, "unit": "log1p_CP10K"}},
                        {"code": {"text": "SERPINE1_baseline"}, "valueQuantity": {"value": serpine1, "unit": "log1p_CP10K"}},
                    ],
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "id": f"obs-tme-composition-{did}",
                    "status": "final",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "94726-7", "display": "Tumor microenvironment single-cell compartment cytometry"}]},
                    "subject": {"reference": f"Patient/{did}"},
                    "component": [
                        {"code": {"text": "CD8_to_Epithelial_Ratio"}, "valueQuantity": {"value": cd8_to_epi, "unit": "ratio"}, "interpretation": [{"text": tme_phenotype}]},
                        {"code": {"text": "n_malignant_epithelial"}, "valueQuantity": {"value": n_epi, "unit": "cells"}},
                        {"code": {"text": "n_CAF_fibroblasts"}, "valueQuantity": {"value": n_caf, "unit": "cells"}},
                        {"code": {"text": "n_TAM_SPP1_GPNMB"}, "valueQuantity": {"value": n_tam_spp1, "unit": "cells"}},
                        {"code": {"text": "n_TAM_CXCL9"}, "valueQuantity": {"value": n_tam_cxcl9, "unit": "cells"}},
                        {"code": {"text": "SPP1_to_CXCL9_TAM_Ratio"}, "valueQuantity": {"value": spp1_to_cxcl9, "unit": "ratio"}},
                        {"code": {"text": "n_CD8_T_cells"}, "valueQuantity": {"value": n_cd8, "unit": "cells"}},
                        {"code": {"text": "n_Tregs"}, "valueQuantity": {"value": n_treg, "unit": "cells"}},
                        {"code": {"text": "CAF_COL1A1_expr"}, "valueQuantity": {"value": caf_col1a1, "unit": "log1p_CP10K"}},
                        {"code": {"text": "TAM_SPP1_expr"}, "valueQuantity": {"value": tam_spp1_expr, "unit": "log1p_CP10K"}},
                        {"code": {"text": "CD8_GZMB_expr"}, "valueQuantity": {"value": cd8_gzmb, "unit": "log1p_CP10K"}},
                    ],
                }
            },
            {
                "resource": {
                    "resourceType": "DiagnosticReport",
                    "id": f"dr-molecular-tb-{did}",
                    "status": "final",
                    "subject": {"reference": f"Patient/{did}"},
                    "code": {"text": "Molecular Tumor Board Pre-Perturbation Summary"},
                    "conclusion": (
                        f"Patient {did} ({sex}, {smoking} smoker, {pack_years} py): Stage {stage} {tissue_type} LUAD ({treatment}). "
                        f"Baseline malignant B2M={b2m:.3f} ({b2m_tier}), STK11={stk11:.3f} ({stk11_tier}), SMAD3={smad3:.3f}, CD274={cd274:.3f}. "
                        f"TME phenotype: {tme_phenotype} (CD8:Epi={cd8_to_epi:.3f}, SPP1+ TAMs={n_tam_spp1}, CXCL9+ TAMs={n_tam_cxcl9}, CAFs={n_caf}). "
                        f"CellGemma malignant 16-drug perturbation screen available: YES. Matched CAF/TAM cytokine simulation available: {'YES' if has_matched_tme_sim else 'NO (insufficient stromal cells)'}."
                    ),
                }
            },
        ],
    }
    return bundle


def build_cellgemma_store(meta_map, strat_map):
    # Load Aspirin Jaccard matrix
    j_vs_asp = {}
    with (STUDY2 / "stats" / "partA_16x16_drug_jaccard.csv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            d = row[""] if "" in row else list(row.values())[0]
            j_vs_asp[d] = float(row["Aspirin"])

    # Load Part A 128 runs
    malignant_runs = {}
    drug_up_dn_ratios = {}
    with (STUDY2 / "results" / "trackA_partA_malignant_16x8.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            donor = r["donor"]
            drug = r["condition"]
            up = r["up"]
            dn = r["down"]
            n_up = len(up)
            n_dn = len(dn)
            ratio = round(n_up / max(1, n_dn), 2)
            drug_up_dn_ratios.setdefault(drug, []).append(ratio)

            markers = {}
            for g in MALIGNANT_MARKERS:
                gr = gene_rank(up, dn, g)
                if gr:
                    markers[g] = gr

            malignant_runs.setdefault(donor, {})[drug] = {
                "drug": drug,
                "drug_class": r["drug_class"],
                "dose": "0.5 uM",
                "n_up": n_up,
                "n_down": n_dn,
                "up_down_ratio": ratio,
                "j_vs_aspirin": round(j_vs_asp.get(drug, 0.0), 3),
                "specificity_status": (
                    "NEGATIVE_CONTROL"
                    if drug == "Aspirin"
                    else (
                        "DISQUALIFIED_ASPIRIN_DRIFT"
                        if drug in {"Decitabine", "Pravastatin"}
                        else (
                            "CAVEAT_UNSTIMULATED_JAK"
                            if drug == "Tofacitinib"
                            else "PASS_SPECIFIC"
                        )
                    )
                ),
                "markers": markers,
                "top5_up": up[:5],
                "top5_down": dn[:5],
            }

    # Cohort summary leaderboard from Part A CSV
    cohort_leaderboard = {}
    with (STUDY2 / "stats" / "partA_drug_leaderboard_16x8.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d = row["drug"]
            cohort_leaderboard[d] = {
                "drug": d,
                "class": row["class"],
                "B2M_up": int(row["B2M_up"]),
                "HLA_up": int(row["HLA_up"]),
                "TGFB1_dn": int(row["TGFB1_dn"]),
                "SMAD3_dn": int(row["SMAD3_dn"]),
                "SERPINE1_up": int(row["SERPINE1_up"]),
                "CD274_up": int(row["CD274_up"]),
                "j_vs_aspirin": round(j_vs_asp.get(d, 0.0), 3),
                "mean_up_down_ratio": round(sum(drug_up_dn_ratios.get(d, [1.0])) / max(1, len(drug_up_dn_ratios.get(d, [1.0]))), 2),
            }

    # Aspirin-subtracted specific hits
    specific_hits = {}
    with (STUDY2 / "stats" / "partA_aspirin_subtracted_specific_hits.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            specific_hits.setdefault(row["drug"], []).append(
                {
                    "gene": row["gene"],
                    "dir": row["dir"],
                    "drug_hits": f"{row['drug_hits']}/8",
                    "aspirin_hits": f"{row['aspirin_hits']}/8",
                    "fisher_p": float(row["fisher_p"]),
                }
            )

    # Load Part B 24 TME cytokine runs
    tme_runs = {}
    with (STUDY2 / "results" / "trackA_partB_tme_cytokines_24.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            donor = r["donor"]
            comp = r["compartment"]
            cond = r["condition"]
            up = r["up"]
            dn = r["down"]
            markers = {}
            for g in TME_MARKERS:
                gr = gene_rank(up, dn, g)
                if gr:
                    markers[g] = gr
            tme_runs.setdefault(donor, {}).setdefault(comp, {})[cond] = {
                "compartment": comp,
                "condition": cond,
                "n_up": len(up),
                "n_down": len(dn),
                "markers": markers,
                "top5_up": up[:5],
                "top5_down": dn[:5],
            }

    # Verified External Clinical, Structural & Pharmacology Evidence (from Study 2 validation)
    clinical_evidence = {
        "Afatinib": {
            "drug_class": "Irreversible covalent dual EGFR/ERBB2 tyrosine kinase inhibitor",
            "chembl_id": "CHEMBL1173655",
            "targets": "EGFR (covalent Cys797, IC50 ~0.5 nM), ERBB2 (IC50 ~14 nM)",
            "pdb_structure": "PDB 4G5J (2.80 A, Human EGFR kinase covalently bound to Afatinib at Cys797)",
            "clinical_trials": "Phase Ib NCT02364609 (Afatinib + Pembrolizumab in EGFR-mutant NSCLC); FDA/CDSCO approved for EGFR-mutant NSCLC",
            "ncg_nccn_guideline": "NCG India / NCCN NSCLC Guidelines: Category 1 / standard targeted TKI option for sensitizing EGFR mutations (exon 19 del, L858R, uncommon G719X/S768I/L861Q). Preclinical immunomodulatory sensitization in B2M-low non-EGFR-stratified LUAD requires wet-lab confirmation.",
            "study2_finding": "Cleanest TKI immuno-sensitizer: +IFITM1 (7/8, p=0.0007), +IFITM3 (6/8, p=0.0035), +ISG15 (6/8), +IFI6 (5/8), +B2M (5/8), -CCND1 (6/8), 0/8 CD274 surge, 0/8 SERPINE1 escape.",
        },
        "Binimetinib": {
            "drug_class": "Allosteric MEK1/2 inhibitor",
            "chembl_id": "CHEMBL3187723",
            "targets": "MAP2K1 (MEK1, IC50 ~12 nM), MAP2K2 (MEK2)",
            "pdb_structure": "PDB 7JUR (MEK1-KSR1-Binimetinib ternary complex)",
            "clinical_trials": "FDA approved with Encorafenib in BRAF V600E metastatic NSCLC (PHAROS, NCT03915951); MEK+ICI combination trials active",
            "ncg_nccn_guideline": "NCG/NCCN NSCLC: BRAF V600E targeted regimen (with encorafenib). Standalone immuno-sensitization and SMAD3 suppression are preclinical hypotheses requiring wet-lab confirmation.",
            "study2_finding": "Top MEK immuno-sensitizer: +IFITM3 (8/8, p=8e-5), +IFITM1 (6/8), +ISG15 (6/8), +IFI6 (4/8), +B2M/+HLA-A/B (5/8), SOLE SMAD3 suppressor across all 16 drugs (4/8 vs 0/120, Fisher p=6.9e-6), 0/8 CD274 surge.",
        },
        "Trametinib": {
            "drug_class": "Allosteric MEK1/2 inhibitor",
            "chembl_id": "CHEMBL2103875",
            "targets": "MAP2K1 (MEK1, IC50 0.7-0.9 nM), MAP2K2 (MEK2)",
            "pdb_structure": "PDB 7JUR / MEK1-KSR structural class",
            "clinical_trials": "FDA/CDSCO approved with Dabrafenib in BRAF V600E NSCLC",
            "ncg_nccn_guideline": "NCG/NCCN NSCLC: BRAF V600E combination standard. Orthogonal TGFB1/EGR1 suppression in non-BRAF LUAD is a preclinical hypothesis.",
            "study2_finding": "Orthogonal MEK split vs Binimetinib: selectively suppresses -TGFB1 (6/8, p=0.0035) and -EGR1 (7/8, p=0.020) with 0/8 CD274 and 0/8 SERPINE1 escape.",
        },
        "Tucatinib": {
            "drug_class": "Selective reversible ERBB2 (HER2) tyrosine kinase inhibitor",
            "chembl_id": "CHEMBL2105737",
            "targets": "ERBB2 (IC50 = 2.0 nM), EGFR (IC50 = 449 nM; 225-fold weaker on EGFR)",
            "pdb_structure": "PDB 8VB5 (ERBB2 kinase bound to Tucatinib)",
            "clinical_trials": "FDA approved for HER2+ breast/colorectal; active HER2-mutant NSCLC trials",
            "ncg_nccn_guideline": "Not interchangeable with dual EGFR/HER2 covalent Afatinib for EGFR-driven IFN/MHC-I induction.",
            "study2_finding": "Sharp intraclass divergence vs Afatinib: suppresses -CCND1 (7/8, p=0.0007) with 0/8 Type-I IFN genes (IFITM1/IFITM3/ISG15/IFI6) and only 1/8 B2M.",
        },
        "Abemaciclib": {
            "drug_class": "Selective CDK4/6 inhibitor",
            "chembl_id": "CHEMBL3301610",
            "targets": "CDK4 (IC50 ~2 nM), CDK6 (IC50 ~10 nM)",
            "pdb_structure": "PDB 5L2S (CDK6-Abemaciclib)",
            "clinical_trials": "Tested in KRAS-mutant NSCLC (JUNIPER) and CDK4/6 + anti-PD-1 immuno-priming studies",
            "ncg_nccn_guideline": "Preclinical MHC-I/immunogenic cell death (CALR) priming hypothesis in LUAD.",
            "study2_finding": "Balanced immunogenic sensitizer: +B2M (5/8), +CALR (5/8), 0/8 CD274 surge, 0/8 SERPINE1 escape.",
        },
        "Pitavastatin": {
            "drug_class": "Lipophilic HMG-CoA reductase inhibitor (statin) + NR4A2 agonist",
            "chembl_id": "CHEMBL1201753",
            "targets": "HMGCR (IC50 ~6.8 nM); ChEMBL-confirmed human NR4A2/Nurr1 agonist (EC50 = 120 nM)",
            "pdb_structure": "PDB 1OVL (Human NR4A2/Nurr1 ligand-binding domain)",
            "clinical_trials": "Observational & repurposing statin+ICI NSCLC studies (no approved monotherapy indication)",
            "ncg_nccn_guideline": "CAUTION: Translational cliff discovered between 2D A549 cell lines and real human LUAD tumors.",
            "study2_finding": "ESCAPE ALERT: Induces +B2M (7/8) and +NR4A2 (6/8) BUT couples it to +SERPINE1/PAI-1 fibrotic escape (7/8, p=0.0007) and +COL6A3 (8/8), especially risky in STK11-low (rho=-0.729, p=0.040) and SMAD3-low (rho=-0.770, p=0.026) tumors.",
        },
        "Ropivacaine": {
            "drug_class": "Amide local anesthetic (voltage-gated Na+ channel blocker)",
            "chembl_id": "CHEMBL1200459",
            "targets": "SCN5A/SCN9A/SCN10A; ChEMBL off-target KCNH2/hERG (~13-21 uM)",
            "pdb_structure": "Nav channel structural class",
            "clinical_trials": "Perioperative regional analgesia in thoracic surgery; NOT an approved antineoplastic",
            "ncg_nccn_guideline": "WARNING: Major cell-line to human-patient translational cliff.",
            "study2_finding": "HIGH-RISK ESCAPE ALERT: Flipped from 0/20 CD274 in A549 to 7/8 (+CD274/PD-L1, p=0.0007; 14/16 pooled with Levobupivacaine, p<1e-14) with 0/8 B2M rescue in real human LUAD.",
        },
        "Levobupivacaine": {
            "drug_class": "Amide local anesthetic (S-enantiomer bupivacaine)",
            "chembl_id": "CHEMBL1201246",
            "targets": "Voltage-gated Na+ channels; KCNH2/hERG (~13-21 uM)",
            "pdb_structure": "Nav channel structural class",
            "clinical_trials": "Perioperative anesthesia only",
            "ncg_nccn_guideline": "WARNING: Identical PD-L1 surge cliff as Ropivacaine (Jaccard=0.717).",
            "study2_finding": "HIGH-RISK ESCAPE ALERT: 7/8 +CD274 (PD-L1) induction in real human LUAD with 0/8 B2M rescue.",
        },
        "Decitabine": {
            "drug_class": "DNA methyltransferase (DNMT1) hypomethylating agent",
            "chembl_id": "CHEMBL1201129",
            "targets": "DNMT1",
            "pdb_structure": "DNMT1-DNA complex",
            "clinical_trials": "Epigenetic priming trials in NSCLC",
            "ncg_nccn_guideline": "DISQUALIFIED IN CELLGEMMA AUDIT: Shared non-specific Aspirin drift artifact.",
            "study2_finding": "ARTIFACT FLAG: High Jaccard overlap with negative control Aspirin (J=0.271) and unbalanced Up/Dn drift ratio (3.60x); 0/8 B2M rescue. Disqualified from prioritized leads.",
        },
        "Pravastatin": {
            "drug_class": "Hydrophilic HMG-CoA reductase inhibitor",
            "chembl_id": "CHEMBL1144",
            "targets": "HMGCR",
            "pdb_structure": "PDB 1HW8 (HMGCR-statin complex)",
            "clinical_trials": "LUNGSTAR Phase III trial (negative for OS in SCLC)",
            "ncg_nccn_guideline": "DISQUALIFIED IN CELLGEMMA AUDIT: Shared Aspirin non-specific drift.",
            "study2_finding": "ARTIFACT FLAG: J_vs_Aspirin=0.217, Up/Dn=3.11x, SMAD3 UP in 5/8 patients, only 1/8 B2M.",
        },
        "Tofacitinib": {
            "drug_class": "JAK1/2/3 inhibitor",
            "chembl_id": "CHEMBL221959",
            "targets": "JAK1/JAK2/JAK3",
            "pdb_structure": "PDB 3EYG (JAK3-Tofacitinib)",
            "clinical_trials": "Autoimmune indications; JAK inhibition suppresses IFN-gamma signaling in stimulated immune cells",
            "ncg_nccn_guideline": "HONEST MODEL CAVEAT: Do NOT recommend clinically for IFN activation without resolving unstimulated vs cytokine-stimulated biology.",
            "study2_finding": "CAVEAT: Unexpectedly up-shifted IFITM1/B2M/ISG15 in unstimulated epithelial cells in CellGemma, contrary to known JAK-STAT inhibition under exogenous IFN-gamma. Flagged as model limitation.",
        },
        "Aspirin": {
            "drug_class": "COX-1/2 inhibitor (Study 2 negative specificity control)",
            "chembl_id": "CHEMBL25",
            "targets": "PTGS1/PTGS2",
            "pdb_structure": "PDB 3N8Y",
            "clinical_trials": "Negative control comparator",
            "ncg_nccn_guideline": "Negative specificity benchmark only.",
            "study2_finding": "Entered unbalanced drift mode (Up/Dn=4.65x, CALR+ 8/8, HLA-C+ 7/8), exposing non-specific Decitabine/Pravastatin artifacts.",
        },
        "IDO1_Checkpoint_Biology": {
            "drug_class": "Myeloid metabolic checkpoint (Indoleamine 2,3-dioxygenase 1)",
            "chembl_id": "CHEMBL4685",
            "targets": "IDO1 (tryptophan -> kynurenine immunosuppression)",
            "pdb_structure": "PDB 6E46 (IDO1-Epacadostat)",
            "clinical_trials": "KEYNOTE-654 / ECHO-305 (NCT03322540): Epacadostat + Pembrolizumab failed in unselected NSCLC; biomarker-selected SPP1+/TREM2+ TAM high patients were never prospectively stratified",
            "ncg_nccn_guideline": "Explains clinical failure of unselected IDO1+PD-1 blockade and motivates SPP1+/TREM2+ TAM biomarker stratification.",
            "study2_finding": "In 4/4 real human LUAD SPP1+/GPNMB+/TREM2+ TAMs, IFNG+TGFB1 collapses SPP1/TREM2/GPNMB/APOE and induces CXCL9/HLA-A/B2M, BUT pushes IDO1 to rank #1-#2 (4/4) and expands CD274 (1/4 -> 3/4).",
        },
    }

    return {
        "metadata": {
            "source_paper": "DOI: 10.5281/zenodo.24782920 (bioRxiv MS BIORXIV/2026/771068)",
            "cohort": "Memorial Sloan Kettering HTAN Human LUAD (Nature Immunology 2023, 82,991 cells, n=8 curated patients)",
            "simulation_engine": "google/cellgemma-e4b (192 verified NVIDIA L4 runs: 40 Stage-0 gate + 128 malignant + 24 TME cytokine)",
            "caveat": "All perturbation scores are preclinical in silico single-cell predictions requiring wet-lab validation and oncologist oversight.",
        },
        "patients": {d: {**meta_map[d], **strat_map[d]} for d in TARGET_DONORS},
        "cohort_drug_leaderboard": cohort_leaderboard,
        "aspirin_subtracted_specific_hits": specific_hits,
        "malignant_16x8": malignant_runs,
        "tme_cytokines_24": tme_runs,
        "clinical_evidence": clinical_evidence,
    }


def build_abdm_indian_vignettes():
    """8 realistic de-identified Indian NSCLC clinical vignettes modeled on TMC / NCG India Tumor Board notes."""
    return [
        {
            "vignette_id": "IN_NCG_01",
            "title": "Stage IIIB Never-Smoker Female — Uncommon EGFR G719S & Low B2M",
            "clinical_note": (
                "58-year-old female from Pune, Maharashtra, never-smoker (0 pack-years), ECOG PS 1. "
                "CT thorax shows 4.8 cm right upper lobe spiculated mass with ipsilateral mediastinal (4R) and subcarinal (7) nodes (cT2bN2M0, AJCC Stage IIIB). "
                "Bronchoscopic biopsy: invasive lung adenocarcinoma (TTF-1+, Napsin A+). "
                "NGS panel: EGFR exon 18 p.G719S mutation detected; ALK/ROS1 negative; PD-L1 TPS 5%. "
                "Translational IHC shows markedly reduced tumor B2M expression. Creatinine 0.8 mg/dL, Hb 12.1 g/dL. "
                "Refers to NCG India NSCLC guidelines for systemic TKI selection and ABDM discharge structuring."
            ),
            "expected_fields": {
                "age": 58,
                "gender": "female",
                "smoking_status": "never-smoker",
                "icd10": "C34",
                "histology": "lung adenocarcinoma",
                "stage": "IIIB",
                "driver_mutation": "EGFR G719S",
                "pdl1_tps": "5%",
                "recommended_guideline_class": "Afatinib (2nd-gen covalent EGFR TKI preferred for uncommon exon 18 G719X per NCG/NCCN)",
            },
        },
        {
            "vignette_id": "IN_NCG_02",
            "title": "Stage IV Metastatic Male Smoker — KRAS G12C + STK11 Co-Mutation",
            "clinical_note": (
                "64-year-old male from Nagpur, former bidi/cigarette smoker (35 pack-years), ECOG PS 1. "
                "PET-CT demonstrates left lower lobe primary (5.2 cm) with bilateral adrenal metastases (cT3N2M1c, Stage IVB). "
                "Core biopsy: poorly differentiated LUAD. Molecular panel: EGFR/ALK/ROS1 wild-type, KRAS p.G12C positive, STK11 loss-of-function mutation, PD-L1 TPS 0%. "
                "Prior carboplatin-pemetrexed + pembrolizumab progressed at 10 weeks. "
                "Tumor board reviewing preclinical immuno-sensitization options and risk of PAI-1/SERPINE1 fibrotic escape in STK11-mutant disease."
            ),
            "expected_fields": {
                "age": 64,
                "gender": "male",
                "smoking_status": "former",
                "icd10": "C34",
                "histology": "lung adenocarcinoma",
                "stage": "IVB",
                "driver_mutation": "KRAS G12C + STK11",
                "pdl1_tps": "0%",
                "recommended_guideline_class": "KRAS G12C inhibitor (Sotorasib/Adagrasib) or clinical trial; avoid unstratified statin/anesthetic repurposing given STK11-low SERPINE1 escape risk",
            },
        },
        {
            "vignette_id": "IN_NCG_03",
            "title": "Stage IV Never-Smoker Male — BRAF V600E Metastatic LUAD",
            "clinical_note": (
                "52-year-old male from Mumbai, never-smoker, ECOG PS 0, presenting with persistent cough and right pleural effusion (cytology positive for adenocarcinoma, Stage IVA). "
                "NGS confirms BRAF p.V600E mutation; EGFR, ALK, ROS1, RET, MET wild-type; PD-L1 TPS 20%. "
                "LVEF 62% on 2D Echo, normal baseline LFTs and ophthalmologic exam. "
                "Prepare ABDM FHIR summary and cite NCG/NCCN targeted BRAF+MEK therapy options."
            ),
            "expected_fields": {
                "age": 52,
                "gender": "male",
                "smoking_status": "never-smoker",
                "icd10": "C34",
                "histology": "lung adenocarcinoma",
                "stage": "IVA",
                "driver_mutation": "BRAF V600E",
                "pdl1_tps": "20%",
                "recommended_guideline_class": "Dabrafenib + Trametinib or Encorafenib + Binimetinib (Category 1 per NCCN/NCG)",
            },
        },
        {
            "vignette_id": "IN_NCG_04",
            "title": "Stage IIIA Resectable LUAD — Perioperative Analgesia & Neoadjuvant Chemo-IO",
            "clinical_note": (
                "61-year-old female from Nashik, former smoker (12 pack-years), ECOG PS 1. "
                "Staging PET-CT and EBUS confirm right middle lobe LUAD (3.8 cm) with single-station N2 nodal involvement (cT2aN2M0, Stage IIIA), resectable on multidisciplinary thoracic assessment. "
                "EGFR and ALK wild-type; PD-L1 TPS 45%. Planned for neoadjuvant platinum doublet + nivolumab followed by VATS lobectomy. "
                "Anesthesiology asks whether perioperative ropivacaine has proven anti-tumor MHC-I benefits or potential PD-L1 induction caveats."
            ),
            "expected_fields": {
                "age": 61,
                "gender": "female",
                "smoking_status": "former",
                "icd10": "C34",
                "histology": "lung adenocarcinoma",
                "stage": "IIIA",
                "driver_mutation": "EGFR/ALK wild-type",
                "pdl1_tps": "45%",
                "recommended_guideline_class": "Neoadjuvant chemo-immunotherapy (CheckMate-816); use ropivacaine strictly for analgesia, not as anti-tumor immuno-sensitizer",
            },
        },
        {
            "vignette_id": "IN_NCG_05",
            "title": "Stage IV Never-Smoker Female — EML4-ALK Rearrangement with Brain Oligometastasis",
            "clinical_note": (
                "44-year-old female from Aurangabad, never-smoker, ECOG PS 1. "
                "MRI brain shows two asymptomatic 6 mm frontal metastases; CT chest shows 3.5 cm left upper lobe primary (Stage IVB). "
                "IHC D5F3 strongly positive for ALK rearrangement, confirmed by FISH. EGFR wild-type; PD-L1 TPS 15%. "
                "Normal CBC, bilirubin 0.6 mg/dL, ALT 24 U/L. Generate ABDM FHIR record and first-line CNS-penetrant NCG/NCCN TKI recommendation."
            ),
            "expected_fields": {
                "age": 44,
                "gender": "female",
                "smoking_status": "never-smoker",
                "icd10": "C34",
                "histology": "lung adenocarcinoma",
                "stage": "IVB",
                "driver_mutation": "ALK rearrangement",
                "pdl1_tps": "15%",
                "recommended_guideline_class": "Alectinib, Brigatinib, or Lorlatinib (CNS-penetrant next-gen ALK TKI; avoid frontline ICI)",
            },
        },
        {
            "vignette_id": "IN_NCG_06",
            "title": "Stage IV Post-Osimertinib Progression — Acquired MET Amplification & Macrophage-Rich TME",
            "clinical_note": (
                "56-year-old male from Thane, never-smoker, ECOG PS 1, originally diagnosed with Stage IV EGFR exon 19 deletion LUAD. "
                "Progressed after 18 months on osimertinib with enlarging liver lesions. Repeat biopsy confirms adenocarcinoma without small-cell transformation; "
                "NGS detects acquired MET amplification (GCN 8) with retained EGFR ex19del. "
                "Translational multiplex IHC notes dense CD68+/SPP1+ macrophage infiltrate. Generate ABDM summary and evidence-based next-line options."
            ),
            "expected_fields": {
                "age": 56,
                "gender": "male",
                "smoking_status": "never-smoker",
                "icd10": "C34",
                "histology": "lung adenocarcinoma",
                "stage": "IV",
                "driver_mutation": "EGFR exon 19 del + MET amplification",
                "pdl1_tps": "Not reported",
                "recommended_guideline_class": "Osimertinib + MET TKI (savolitinib/tepotinib/capmatinib) or amivantamab + chemotherapy (MARIPOSA-2)",
            },
        },
        {
            "vignette_id": "IN_NCG_07",
            "title": "Stage IIB Resected LUAD — ERBB2 (HER2) Exon 20 Insertion",
            "clinical_note": (
                "67-year-old female from Solapur, never-smoker, ECOG PS 1, status post left upper lobectomy for pT2bN1M0 (Stage IIB) invasive mucinous-predominant LUAD, R0 resection. "
                "Molecular testing reveals ERBB2 (HER2) exon 20 insertion (p.Y772_A775dup); EGFR/ALK negative; PD-L1 TPS 1%. "
                "Medical oncology reviewing adjuvant platinum chemotherapy per NCG guidelines and documenting ERBB2 biomarker for future relapse (trastuzumab deruxtecan vs TKI)."
            ),
            "expected_fields": {
                "age": 67,
                "gender": "female",
                "smoking_status": "never-smoker",
                "icd10": "C34",
                "histology": "lung adenocarcinoma",
                "stage": "IIB",
                "driver_mutation": "ERBB2 exon 20 insertion",
                "pdl1_tps": "1%",
                "recommended_guideline_class": "Adjuvant cisplatin-pemetrexed (Stage IIB R0); T-DXd reserved for metastatic recurrence",
            },
        },
        {
            "vignette_id": "IN_NCG_08",
            "title": "Stage IV Heavy Smoker Male — High PD-L1 (TPS 80%), Driver-Negative, Renal Impairment",
            "clinical_note": (
                "70-year-old male from Dhule, Maharashtra, current smoker (45 pack-years), ECOG PS 1, weight 62 kg. "
                "CT chest/abdomen: 6.1 cm right lower lobe mass with multiple bone metastases (Stage IVB). "
                "Biopsy: LUAD, EGFR/ALK/ROS1/BRAF/KRAS negative on NGS, PD-L1 TPS 80% (22C3). "
                "Serum creatinine 1.9 mg/dL (eGFR ~37 mL/min/1.73m2), avoiding cisplatin. "
                "Generate ABDM FHIR R4 summary, check renal dosing constraints, and cite NCG/NCCN first-line immunotherapy standard."
            ),
            "expected_fields": {
                "age": 70,
                "gender": "male",
                "smoking_status": "current",
                "icd10": "C34",
                "histology": "lung adenocarcinoma",
                "stage": "IVB",
                "driver_mutation": "Driver-negative",
                "pdl1_tps": "80%",
                "recommended_guideline_class": "Single-agent Pembrolizumab (PD-L1 >=50%, driver-negative; avoids cisplatin nephrotoxicity)",
            },
        },
    ]


def main():
    meta_map = load_csv_dict(STUDY2 / "data" / "processed" / "htan_msk_23patients_summary.csv", "donor_id")
    strat_map = load_csv_dict(STUDY2 / "stats" / "partA_patient_stratification.csv", "donor")

    all_bundles = {}
    for did in TARGET_DONORS:
        bundle = build_fhir_bundle(meta_map[did], strat_map[did])
        out_path = FHIR_DIR / f"{did}_fhir_r4.json"
        out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        all_bundles[did] = bundle
    (FHIR_DIR / "all_8_msk_fhir_bundles.json").write_text(json.dumps(all_bundles, indent=2), encoding="utf-8")

    store = build_cellgemma_store(meta_map, strat_map)
    store_path = ROOT / "data" / "cellgemma_backend_store.json"
    store_path.write_text(json.dumps(store, indent=2), encoding="utf-8")

    vignettes = build_abdm_indian_vignettes()
    vig_path = ROOT / "data" / "abdm_indian_vignettes.json"
    vig_path.write_text(json.dumps(vignettes, indent=2), encoding="utf-8")

    print(f"Built {len(TARGET_DONORS)} HL7 FHIR R4/ABDM patient bundles -> {FHIR_DIR}")
    print(f"Built CellGemma backend store ({store_path.stat().st_size:,} bytes) -> {store_path}")
    print(f"Built {len(vignettes)} Indian NCG/ABDM oncology vignettes -> {vig_path}")


if __name__ == "__main__":
    main()
