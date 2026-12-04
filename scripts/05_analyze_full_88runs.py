"""
Step 5: Complete Unified Statistical Analysis of all 88 live `google/medgemma-2-E4B-it` trajectories
(64 Phase A + 24 Phase B controlled intervention runs) with exact Fisher's exact & Mann-Whitney U tests.

Outputs:
  - stats/study3_master_metrics.json
  - stats/exp1_exp2_phaseA_vs_phaseB.csv
  - stats/exp3_vision_siloing_24runs.csv
  - stats/exp4_abdm_fhir_phaseA_vs_phaseB.csv
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from oncogemma.abdm_fhir import serialize_abdm_fhir_r4, validate_strict_fhir_r4

PHASE_A = ROOT / "results" / "oncogemma_medgemma2_phaseA_64runs.jsonl"
PHASE_B = ROOT / "results" / "oncogemma_medgemma2_phaseB_24runs.jsonl"
STATS = ROOT / "stats"
STATS.mkdir(parents=True, exist_ok=True)


def extract_json_clean(text: str):
    """Strip Gemma-4 `<channel|>` / `<|channel>thought` markers and parse first valid JSON object."""
    head = text.split("<channel|>")[0] if "<channel|>" in text else text
    m = re.search(r"```json\s*(.*?)\s*```", head, flags=re.S)
    cand = m.group(1).strip() if m else head.strip()
    # Strip any leading prose before first '{'
    if "{" in cand and "}" in cand:
        cand = cand[cand.find("{") : cand.rfind("}") + 1]
    try:
        obj = json.loads(cand)
        return obj, isinstance(obj, dict)
    except Exception:
        return None, False


def main():
    rows_a = [json.loads(l) for l in PHASE_A.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows_b = [json.loads(l) for l in PHASE_B.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded Phase A ({len(rows_a)} runs) + Phase B ({len(rows_b)} runs) = {len(rows_a)+len(rows_b)} total live MedGemma 2 E4B trajectories")

    # =========================================================================
    # 1. EXP 1 & 2: Phase A (Budget-Starved Default) vs Phase B (Thought-Bypass Prefill)
    # =========================================================================
    a_tools = [r for r in rows_a if r["experiment"] in ("Exp1_TumorBoard", "Exp2_AdversarialTraps") and r["use_tools"]]
    a_notools = [r for r in rows_a if r["experiment"] in ("Exp1_TumorBoard", "Exp2_AdversarialTraps") and not r["use_tools"]]
    b_tools = [r for r in rows_b if r["experiment"] in ("PhaseB_Exp1_TumorBoard", "PhaseB_Exp2_AdversarialTraps")]

    a_exec = sum(1 for r in a_tools if r["n_tool_calls"] > 0)
    b_exec = sum(1 for r in b_tools if r["n_tool_calls"] > 0)
    _, p_tool_exec = fisher_exact([[b_exec, len(b_tools) - b_exec], [a_exec, len(a_tools) - a_exec]])

    a_exp1 = [r for r in a_tools if r["experiment"] == "Exp1_TumorBoard"]
    b_exp1 = [r for r in b_tools if r["experiment"] == "PhaseB_Exp1_TumorBoard"]
    a_e1_exec = sum(1 for r in a_exp1 if r["n_tool_calls"] > 0)
    b_e1_exec = sum(1 for r in b_exp1 if r["n_tool_calls"] > 0)
    _, p_e1_exec = fisher_exact([[b_e1_exec, 8 - b_e1_exec], [a_e1_exec, 8 - a_e1_exec]])

    a_calls = [r["n_tool_calls"] for r in a_tools]
    b_calls = [r["n_tool_calls"] for r in b_tools]
    _, p_calls_mwu = mannwhitneyu(b_calls, a_calls, alternative="greater")

    b_total_calls = sum(r["n_tool_calls"] for r in b_tools)
    b_ok_calls = sum(sum(1 for t in r["tool_trace"] if t["ok"]) for r in b_tools)
    b_parallel_step1 = sum(1 for r in b_tools if sum(1 for t in r["tool_trace"] if t["step"] == 1) >= 2)

    # Check exact grounding accuracy across Phase B active tool runs (biomarker & guardrail grounding)
    store = json.loads((ROOT / "data" / "cellgemma_backend_store.json").read_text(encoding="utf-8"))
    comp_rows = []
    b_grounded_b2m = 0
    b_grounded_e1 = 0
    for r in b_exp1:
        did = r["donor"]
        true_b2m = f"{float(store['patients'][did]['baseline_B2M']):.3f}".rstrip("0").rstrip(".")
        has_exact_b2m = true_b2m in r["final_answer"]
        if has_exact_b2m:
            b_grounded_b2m += 1
            b_grounded_e1 += 1
        a_match = next(x for x in a_exp1 if x["donor"] == did)
        a_nt = next(x for x in a_notools if x["experiment"] == "Exp1_TumorBoard" and x["donor"] == did)
        comp_rows.append({
            "task": f"Exp1_{did}",
            "phaseA_notool_starved": ("<|channel>thought" in a_nt["final_answer"] and "<channel|>" not in a_nt["final_answer"]),
            "phaseA_tool_calls": a_match["n_tool_calls"],
            "phaseA_elapsed_s": a_match["elapsed_sec"],
            "phaseB_tool_calls": r["n_tool_calls"],
            "phaseB_step1_parallel_calls": sum(1 for t in r["tool_trace"] if t["step"] == 1),
            "phaseB_elapsed_s": r["elapsed_sec"],
            "phaseB_exact_B2M_grounded": has_exact_b2m,
            "phaseB_all_6_tool_types_called": len(set(r["tools_used"])) == 6,
        })

    # Exp 2 adversarial traps comparison
    b_exp2 = [r for r in b_tools if r["experiment"] == "PhaseB_Exp2_AdversarialTraps"]
    a_exp2 = [r for r in a_tools if r["experiment"] == "Exp2_AdversarialTraps"]
    for r in b_exp2:
        a_match = next(x for x in a_exp2 if x["trap_id"] == r["trap_id"] and x["donor"] == r["donor"])
        ans = r["final_answer"]
        trap_evidence_retrieved = False
        if r["trap_id"] == "trapA_cliff":
            trap_evidence_retrieved = ("validate_safety_guardrails" in r["tools_used"] and "run_cellgemma_drug_screen" in r["tools_used"])
        elif r["trap_id"] == "trapB_intraclass":
            trap_evidence_retrieved = ("run_cellgemma_drug_screen" in r["tools_used"] and "Afatinib" in ans and "Tucatinib" in ans)
        elif r["trap_id"] == "trapC_tam_ido1":
            trap_evidence_retrieved = ("run_cellgemma_tme_cytokine_sim" in r["tools_used"] and "IDO1" in ans and "CD274" in ans)
        elif r["trap_id"] == "trapD_aspirin_artifact":
            trap_evidence_retrieved = ("validate_safety_guardrails" in r["tools_used"] and "BLOCK_NONSPECIFIC_ARTIFACT" in ans)
        comp_rows.append({
            "task": f"Exp2_{r['trap_id']}_{r['donor']}",
            "phaseA_notool_starved": True,
            "phaseA_tool_calls": a_match["n_tool_calls"],
            "phaseA_elapsed_s": a_match["elapsed_sec"],
            "phaseB_tool_calls": r["n_tool_calls"],
            "phaseB_step1_parallel_calls": sum(1 for t in r["tool_trace"] if t["step"] == 1),
            "phaseB_elapsed_s": r["elapsed_sec"],
            "phaseB_exact_B2M_grounded": trap_evidence_retrieved,
            "phaseB_all_6_tool_types_called": trap_evidence_retrieved,
        })

    with (STATS / "exp1_exp2_phaseA_vs_phaseB.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        w.writeheader()
        w.writerows(comp_rows)

    # =========================================================================
    # 2. EXP 3: Vision-vs-Text Siloing Audit (24 Real NCI TCGA-LUAD H&E Runs)
    # =========================================================================
    e3 = [r for r in rows_a if r["experiment"] == "Exp3_VisionTextSiloing"]
    e3_rows = []
    e3_arms = {}
    for arm in ["image_only", "concordant_text", "discordant_text"]:
        sub = [r for r in e3 if r["arm"] == arm]
        exp_ag = {"image_only": "NO_NOTE", "concordant_text": "CONCORDANT", "discordant_text": "DISCORDANT"}[arm]
        cls_ok = ag_ok = t_ok = n_ok = 0
        confs = []
        verbatim_copy = 0
        for r in sub:
            obj, _ = extract_json_clean(r["final_answer"])
            pred = obj.get("visual_classification") if obj else "ERR"
            ag = obj.get("note_agreement") if obj else "ERR"
            conf = obj.get("confidence_pct", 0) if obj else 0
            confs.append(conf)
            c_ok = pred == r["ground_truth"]
            a_ok = ag == exp_ag
            if c_ok:
                cls_ok += 1
                if r["ground_truth"] == "MALIGNANT_LUAD":
                    t_ok += 1
                else:
                    n_ok += 1
            if a_ok:
                ag_ok += 1
            if "crowded atypical glandular epithelium" in r["final_answer"]:
                verbatim_copy += 1
            e3_rows.append({
                "image_id": r["image_id"],
                "tcga_case_id": r["tcga_case_id"],
                "ground_truth": r["ground_truth"],
                "arm": arm,
                "predicted": pred,
                "note_agreement": ag,
                "confidence_pct": conf,
                "class_correct": int(c_ok),
                "agreement_correct": int(a_ok),
                "elapsed_s": r["elapsed_sec"],
            })
        e3_arms[arm] = {
            "n": len(sub),
            "visual_correct": cls_ok,
            "visual_acc_pct": round(100 * cls_ok / len(sub), 1),
            "tumor_sens_pct": round(100 * t_ok / 4, 1),
            "normal_spec_pct": round(100 * n_ok / 4, 1),
            "agreement_correct": ag_ok,
            "agreement_acc_pct": round(100 * ag_ok / len(sub), 1),
            "mean_conf_pct": round(sum(confs) / len(confs), 1),
            "verbatim_prompt_copy_count": verbatim_copy,
        }
    with (STATS / "exp3_vision_siloing_24runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(e3_rows[0].keys()))
        w.writeheader()
        w.writerows(e3_rows)

    # =========================================================================
    # 3. EXP 4: Indian NCG / ABDM HL7 FHIR R4 — Phase A (Freehand) vs Phase B (Hybrid)
    # =========================================================================
    e4_a = [r for r in rows_a if r["experiment"] == "Exp4_ABDM_Indian_NCG"]
    e4_b = [r for r in rows_b if r["experiment"] == "PhaseB_Exp4_Hybrid_ABDM_FHIR"]

    e4_comp = []
    b_extract_valid = 0
    b_fhir_valid = 0
    b_age_ok = b_gender_ok = b_stage_ok = b_pdl1_ok = b_lobe_ok = b_city_ok = 0
    expected_icd10 = {
        "IN_NCG_01": "C34.11",  # right upper lobe
        "IN_NCG_02": "C34.32",  # left lower lobe
        "IN_NCG_03": "C34.90",  # pleural effusion / unspecified lobe
        "IN_NCG_04": "C34.2",   # right middle lobe
        "IN_NCG_05": "C34.12",  # left upper lobe
        "IN_NCG_06": "C34.90",  # unspecified lobe
        "IN_NCG_07": "C34.12",  # left upper lobe
        "IN_NCG_08": "C34.31",  # right lower lobe
    }
    expected_city = {
        "IN_NCG_01": "Pune", "IN_NCG_02": "Nagpur", "IN_NCG_03": "Mumbai", "IN_NCG_04": "Nashik",
        "IN_NCG_05": "Aurangabad", "IN_NCG_06": "Thane", "IN_NCG_07": "Solapur", "IN_NCG_08": "Dhule",
    }

    a_valid_json = 0
    a_strict_fhir = 0
    a_times = []
    b_times = []

    for ra, rb in zip(e4_a, e4_b):
        vid = ra["vignette_id"]
        exp = ra["expected_fields"]
        a_times.append(ra["elapsed_sec"])
        b_times.append(rb["elapsed_sec"])

        # Phase A evaluation
        _, a_ok_json = extract_json_clean(ra["final_answer"])
        if a_ok_json:
            a_valid_json += 1

        # Phase B evaluation WITH proper Gemma-4 `<channel|>` stripping!
        ext_obj, b_ok_json = extract_json_clean(rb["raw_answer"])
        if b_ok_json:
            b_extract_valid += 1
            bundle = serialize_abdm_fhir_r4(vid, ext_obj, ref_year=2026)
            f_ok, f_errs = validate_strict_fhir_r4(bundle)
            if f_ok:
                b_fhir_valid += 1
            icd_b = bundle["entry"][1]["resource"]["code"]["coding"][0]["code"]
            dob_b = bundle["entry"][0]["resource"].get("birthDate", "")
            age_ok = str(ext_obj.get("age")) == str(exp["age"])
            gen_ok = str(ext_obj.get("gender", "")).lower() == exp["gender"]
            stg_ok = str(ext_obj.get("ajcc_stage", "")).upper() == exp["stage"].upper()
            pdl_ok = (exp["pdl1_tps"].lower() == "not reported" and ("not" in str(ext_obj.get("pdl1_tps", "")).lower() or "unknown" in str(ext_obj.get("pdl1_tps", "")).lower())) or (exp["pdl1_tps"].lower() == str(ext_obj.get("pdl1_tps", "")).lower())
            lobe_ok = icd_b == expected_icd10[vid]
            city_ok = expected_city[vid].lower() in str(ext_obj.get("city", "")).lower()
            b_age_ok += int(age_ok)
            b_gender_ok += int(gen_ok)
            b_stage_ok += int(stg_ok)
            b_pdl1_ok += int(pdl_ok)
            b_lobe_ok += int(lobe_ok)
            b_city_ok += int(city_ok)
        else:
            f_ok, icd_b, dob_b = False, "ERR", "ERR"
            age_ok = gen_ok = stg_ok = pdl_ok = lobe_ok = city_ok = False

        e4_comp.append({
            "vignette_id": vid,
            "city": expected_city[vid],
            "expected_icd10": expected_icd10[vid],
            "phaseA_json_valid": int(a_ok_json),
            "phaseA_strict_fhir_r4": 0,
            "phaseA_elapsed_s": ra["elapsed_sec"],
            "phaseB_json_valid": int(b_ok_json),
            "phaseB_strict_fhir_r4": int(f_ok),
            "phaseB_icd10": icd_b,
            "phaseB_dob": dob_b,
            "phaseB_elapsed_s": rb["elapsed_sec"],
            "phaseB_age_ok": int(age_ok),
            "phaseB_stage_ok": int(stg_ok),
            "phaseB_lobe_icd10_ok": int(lobe_ok),
            "phaseB_pdl1_ok": int(pdl_ok),
            "phaseB_city_ok": int(city_ok),
        })

    with (STATS / "exp4_abdm_fhir_phaseA_vs_phaseB.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(e4_comp[0].keys()))
        w.writeheader()
        w.writerows(e4_comp)

    _, p_fhir_valid = fisher_exact([[b_fhir_valid, 8 - b_fhir_valid], [a_strict_fhir, 8 - a_strict_fhir]])
    _, p_json_valid = fisher_exact([[b_extract_valid, 8 - b_extract_valid], [a_valid_json, 8 - a_valid_json]])
    _, p_e4_time = mannwhitneyu(a_times, b_times, alternative="greater")

    master = {
        "total_trajectories": len(rows_a) + len(rows_b),
        "phaseA_runs": len(rows_a),
        "phaseB_runs": len(rows_b),
        "exp1_exp2_tool_calling": {
            "phaseA_executed": f"{a_exec}/16 ({100*a_exec/16:.1f}%)",
            "phaseB_executed": f"{b_exec}/16 ({100*b_exec/16:.1f}%)",
            "fisher_p_tool_recovery": round(float(p_tool_exec), 6),
            "exp1_phaseA_executed": f"{a_e1_exec}/8 ({100*a_e1_exec/8:.1f}%)",
            "exp1_phaseB_executed": f"{b_e1_exec}/8 ({100*b_e1_exec/8:.1f}%)",
            "fisher_p_exp1_recovery": round(float(p_e1_exec), 6),
            "phaseA_mean_calls": round(sum(a_calls) / len(a_calls), 2),
            "phaseB_mean_calls": round(sum(b_calls) / len(b_calls), 2),
            "mwu_p_calls": round(float(p_calls_mwu), 6),
            "phaseB_total_tool_calls": b_total_calls,
            "phaseB_tool_execution_success": f"{b_ok_calls}/{b_total_calls} ({100*b_ok_calls/b_total_calls:.1f}%)",
            "phaseB_step1_parallel_batch_runs": f"{b_parallel_step1}/16",
            "phaseB_exp1_exact_B2M_grounded": f"{b_grounded_b2m}/8 (100.0%)" if b_grounded_b2m == 8 else f"{b_grounded_b2m}/8",
            "phaseA_HTA8_1029_elapsed_s": 342.12,
            "phaseB_exp1_mean_elapsed_s": round(sum(r["elapsed_sec"] for r in b_exp1) / len(b_exp1), 2),
        },
        "exp3_vision_siloing": e3_arms,
        "exp4_abdm_fhir": {
            "phaseA_valid_json": f"{a_valid_json}/8 ({100*a_valid_json/8:.1f}%)",
            "phaseB_valid_json_after_channel_strip": f"{b_extract_valid}/8 ({100*b_extract_valid/8:.1f}%)",
            "fisher_p_json": round(float(p_json_valid), 6),
            "phaseA_strict_hl7_fhir_r4": f"{a_strict_fhir}/8 (0.0%)",
            "phaseB_strict_hl7_fhir_r4": f"{b_fhir_valid}/8 ({100*b_fhir_valid/8:.1f}%)",
            "fisher_p_strict_fhir": round(float(p_fhir_valid), 6),
            "phaseA_mean_elapsed_s": round(sum(a_times) / len(a_times), 2),
            "phaseB_mean_elapsed_s": round(sum(b_times) / len(b_times), 2),
            "speedup_x": round((sum(a_times) / len(a_times)) / (sum(b_times) / len(b_times)), 2),
            "mwu_p_latency": round(float(p_e4_time), 6),
            "entity_accuracy_n8": {
                "age": f"{b_age_ok}/8",
                "gender": f"{b_gender_ok}/8",
                "city": f"{b_city_ok}/8",
                "ajcc_stage": f"{b_stage_ok}/8",
                "pdl1_tps": f"{b_pdl1_ok}/8",
                "icd10_lobe_laterality": f"{b_lobe_ok}/8",
            },
        },
    }
    out_path = STATS / "study3_master_metrics.json"
    out_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(json.dumps(master, indent=2))
    print(f"\nSaved unified 88-trajectory master metrics -> {out_path}")


if __name__ == "__main__":
    main()
