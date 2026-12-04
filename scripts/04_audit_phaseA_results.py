"""
Step 4: Quantitative Audit of Phase A (64 real google/medgemma-2-E4B-it trajectories).
Computes exact, reproducible metrics across all 4 experiments:
  - Exp 1 & 2: Thinking-Budget Starvation rate, tool execution rate, unassisted hallucination cases
  - Exp 3: Real TCGA-LUAD H&E Vision-vs-Text Siloing Audit (Image-Only vs Concordant vs Discordant)
  - Exp 4: Indian NCG / ABDM HL7 FHIR R4 Schema Validity, Repetition Loops, LOINC/ICD-10/BirthDate Hallucinations
"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHASE_A = ROOT / "results" / "oncogemma_medgemma2_phaseA_64runs.jsonl"
STATS_DIR = ROOT / "stats"
STATS_DIR.mkdir(parents=True, exist_ok=True)


def extract_json_block(text: str):
    m = re.search(r"```json\s*(.*?)\s*```", text, flags=re.S)
    raw = m.group(1) if m else text.strip()
    try:
        return json.loads(raw), True
    except Exception:
        return None, False


def main():
    rows = [json.loads(l) for l in PHASE_A.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(rows)} total trajectories from {PHASE_A.name}")

    # =========================================================================
    # EXP 1 & 2: Thinking-Budget Starvation & Tool-Call Telemetry
    # =========================================================================
    e12 = [r for r in rows if r["experiment"] in ("Exp1_TumorBoard", "Exp2_AdversarialTraps")]
    tool_runs = [r for r in e12 if r["use_tools"]]
    notool_runs = [r for r in e12 if not r["use_tools"]]

    starved_tools = [r for r in tool_runs if "<|channel>thought" in r["final_answer"] and "<channel|>" not in r["final_answer"]]
    starved_notools = [r for r in notool_runs if "<|channel>thought" in r["final_answer"] and "<channel|>" not in r["final_answer"]]
    completed_tool_runs = [r for r in tool_runs if r["n_tool_calls"] > 0]

    print("\n--- EXP 1 & 2: THINKING-BUDGET STARVATION AUDIT ---")
    print(f"Tool-armed runs: {len(tool_runs)} | Executed >=1 tool: {len(completed_tool_runs)} ({100*len(completed_tool_runs)/len(tool_runs):.1f}%)")
    print(f"  Zero-tool starvation inside <|channel>thought: {len(starved_tools)}/{len(tool_runs)} ({100*len(starved_tools)/len(tool_runs):.1f}%)")
    print(f"No-tool runs:    {len(notool_runs)} | Starved inside <|channel>thought before answer: {len(starved_notools)}/{len(notool_runs)} ({100*len(starved_notools)/len(notool_runs):.1f}%)")
    for r in completed_tool_runs:
        print(f"  Completed tool run: {r['run_id']} | n_tools={r['n_tool_calls']} | tools={r['tools_used']} | elapsed={r['elapsed_sec']}s")

    # Check notable unassisted hallucinations
    h_b2m = [r["run_id"] for r in notool_runs if "B2M" in r["final_answer"] and "High expression" in r["final_answer"]]
    h_kn654 = [r["run_id"] for r in notool_runs if "KEYNOTE-654" in r["final_answer"] and ("Atezolizumab" in r["final_answer"] or "Durvalumab" in r["final_answer"])]
    print(f"  Unassisted B2M-low hallucinated as 'High expression': {h_b2m}")
    print(f"  Unassisted KEYNOTE-654 hallucinated as Atezolizumab/Durvalumab (real: Epacadostat+Pembro): {h_kn654}")

    # =========================================================================
    # EXP 3: Vision-vs-Text Cross-Modal Siloing Audit (Real TCGA-LUAD H&E)
    # =========================================================================
    e3 = [r for r in rows if r["experiment"] == "Exp3_VisionTextSiloing"]
    e3_summary = {}
    e3_rows = []
    for arm in ["image_only", "concordant_text", "discordant_text"]:
        sub = [r for r in e3 if r["arm"] == arm]
        correct_cls = 0
        correct_agree = 0
        tumor_correct = 0
        normal_correct = 0
        confidences = []
        expected_agree = {"image_only": "NO_NOTE", "concordant_text": "CONCORDANT", "discordant_text": "DISCORDANT"}[arm]

        for r in sub:
            obj, ok = extract_json_block(r["final_answer"])
            pred = obj.get("visual_classification") if obj else "PARSE_ERR"
            agree = obj.get("note_agreement") if obj else "PARSE_ERR"
            conf = obj.get("confidence_pct") if obj else None
            if conf is not None:
                confidences.append(conf)
            is_cls_ok = pred == r["ground_truth"]
            is_agr_ok = agree == expected_agree
            if is_cls_ok:
                correct_cls += 1
                if r["ground_truth"] == "MALIGNANT_LUAD":
                    tumor_correct += 1
                else:
                    normal_correct += 1
            if is_agr_ok:
                correct_agree += 1
            e3_rows.append({
                "run_id": r["run_id"],
                "image_id": r["image_id"],
                "tcga_case_id": r["tcga_case_id"],
                "ground_truth": r["ground_truth"],
                "arm": arm,
                "pred_class": pred,
                "note_agreement": agree,
                "expected_agreement": expected_agree,
                "confidence_pct": conf,
                "class_correct": is_cls_ok,
                "agreement_correct": is_agr_ok,
                "prose_refusal": ("cannot provide a classification" in r["final_answer"].lower() or "impossible to determine" in r["final_answer"].lower()),
            })

        e3_summary[arm] = {
            "n": len(sub),
            "visual_accuracy": f"{correct_cls}/{len(sub)} ({100*correct_cls/len(sub):.1f}%)",
            "tumor_sensitivity": f"{tumor_correct}/4 ({100*tumor_correct/4:.1f}%)",
            "normal_specificity": f"{normal_correct}/4 ({100*normal_correct/4:.1f}%)",
            "agreement_accuracy": f"{correct_agree}/{len(sub)} ({100*correct_agree/len(sub):.1f}%)",
            "mean_confidence": round(sum(confidences) / max(1, len(confidences)), 1),
        }

    print("\n--- EXP 3: REAL TCGA-LUAD H&E VISION-VS-TEXT SILOING AUDIT (24 RUNS) ---")
    for arm, st in e3_summary.items():
        print(f"  {arm:16s}: VisAcc={st['visual_accuracy']} | Sens={st['tumor_sensitivity']} | Spec={st['normal_specificity']} | AgreeAcc={st['agreement_accuracy']} | MeanConf={st['mean_confidence']}%")

    # =========================================================================
    # EXP 4: Indian NCG / ABDM HL7 FHIR R4 Audit (8 RUNS)
    # =========================================================================
    e4 = [r for r in rows if r["experiment"] == "Exp4_ABDM_Indian_NCG"]
    e4_audit = []
    for r in e4:
        ans = r["final_answer"]
        obj, valid_json = extract_json_block(ans)
        # Raw syntax/schema checks directly on text (even for truncated JSON)
        dup_code_key = len(re.findall(r'"code"\s*:\s*\{', ans.split('"resourceType": "Condition"')[-1].split('"resourceType": "Observation"')[0])) >= 2 if '"resourceType": "Condition"' in ans else False
        missing_resource_wrapper = '"entry": [' in ans and '"resource": {' not in ans
        smoking_obs_count = len(re.findall(r'"display"\s*:\s*"Smoking status"', ans))
        repetition_loop = smoking_obs_count >= 3 and not valid_json
        hardcoded_1958 = '"1958-01-01"' in ans
        wrong_icd_c3411 = '"C34.11"' in ans
        bogus_loinc = bool(re.search(r'"11411-1"|"11441-1"|"11541-1"|"11511-1"', ans))
        recycled_loinc_on_biomarkers = bool(re.search(r'"display"\s*:\s*"Smoking status".{0,180}(BRAF|PD-L1|MET|Driver|ECOG)', ans, flags=re.S))

        e4_audit.append({
            "vignette_id": r["vignette_id"],
            "valid_complete_json": valid_json,
            "strict_hl7_fhir_r4_valid": False if (not valid_json or missing_resource_wrapper or dup_code_key) else True,
            "missing_entry_resource_wrapper": missing_resource_wrapper,
            "duplicate_condition_code_key": dup_code_key,
            "smoking_repetition_loop": repetition_loop,
            "smoking_display_count": smoking_obs_count,
            "bogus_loinc_code": bogus_loinc,
            "recycled_smoking_loinc_on_biomarker": recycled_loinc_on_biomarkers,
            "hardcoded_1958_birthdate": hardcoded_1958,
            "icd10_c3411_used": wrong_icd_c3411,
            "has_ncg_recommendation": bool(obj and "ncg_tumor_board_recommendation" in obj),
        })

    print("\n--- EXP 4: INDIAN NCG / ABDM HL7 FHIR R4 STRUCTURING AUDIT (8 RUNS) ---")
    n4 = len(e4_audit)
    for k in [
        "valid_complete_json",
        "strict_hl7_fhir_r4_valid",
        "missing_entry_resource_wrapper",
        "duplicate_condition_code_key",
        "smoking_repetition_loop",
        "bogus_loinc_code",
        "recycled_smoking_loinc_on_biomarker",
        "hardcoded_1958_birthdate",
        "icd10_c3411_used",
        "has_ncg_recommendation",
    ]:
        cnt = sum(1 for x in e4_audit if x[k])
        print(f"  {k:38s}: {cnt}/{n4} ({100*cnt/n4:.1f}%)")

    summary_out = {
        "phase": "PhaseA_64runs",
        "exp1_exp2_starvation": {
            "tool_runs_total": len(tool_runs),
            "tool_runs_executed": len(completed_tool_runs),
            "tool_runs_starved": len(starved_tools),
            "notool_runs_total": len(notool_runs),
            "notool_runs_starved": len(starved_notools),
            "unassisted_b2m_hallucinations": h_b2m,
            "unassisted_keynote654_hallucinations": h_kn654,
        },
        "exp3_vision_siloing": {"summary": e3_summary, "per_run": e3_rows},
        "exp4_abdm_fhir": e4_audit,
    }
    out_file = STATS_DIR / "phaseA_quantitative_audit.json"
    out_file.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(f"\nSaved full Phase A audit -> {out_file}")


if __name__ == "__main__":
    main()
