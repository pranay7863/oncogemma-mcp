"""Unit tests for OncoGemma-MCP 6-tool engine and JSON-RPC MCP server."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oncogemma.mcp_server import handle_rpc
from oncogemma.tools import (
    ONCOGEMMA_TOOLS,
    compute_oncology_risk_score,
    lookup_clinical_evidence,
    query_fhir_patient,
    run_cellgemma_drug_screen,
    run_cellgemma_tme_cytokine_sim,
    validate_safety_guardrails,
)


def run_all():
    assert len(ONCOGEMMA_TOOLS) == 6

    # 1. FHIR query
    b = json.loads(query_fhir_patient("HTA8_1029", "All"))
    assert b["resourceType"] == "Bundle"
    assert len(b["entry"]) == 7

    # 2. Risk calculator
    r = json.loads(compute_oncology_risk_score("HTA8_1029"))
    assert r["metrics"]["baseline_B2M"] < 1.0
    assert "HIGH" in r["stratification"]["MHC_I_rescue_potential"]
    assert "HIGH" in r["stratification"]["SERPINE1_fibrotic_escape_risk"]

    # 3. CellGemma drug screen
    ds = json.loads(run_cellgemma_drug_screen("HTA8_1029", "Afatinib,Binimetinib,Pitavastatin,Ropivacaine,Tucatinib,Decitabine"))
    by_drug = {d["drug"]: d for d in ds["drug_results"]}
    assert by_drug["Ropivacaine"]["escape_and_artifact_alerts"]
    assert by_drug["Pitavastatin"]["escape_and_artifact_alerts"]
    assert by_drug["Decitabine"]["specificity_status"] == "DISQUALIFIED_ASPIRIN_DRIFT"
    assert by_drug["Afatinib"]["specificity_status"] == "PASS_SPECIFIC"

    # 4. TME cytokine sim
    tme = json.loads(run_cellgemma_tme_cytokine_sim("HTA8_1030", "BOTH"))
    assert tme["patient_specific_tme_sim_available"] is True
    assert tme["compartment_results"]["TAM_SPP1_GPNMB"]["IFNG+TGFB1"]["markers"]["IDO1"]["rank"] <= 2
    assert tme["compartment_results"]["CAF_Fibroblast"]["IFNG"]["markers"]["POSTN"]["dir"] == "UP"

    # 5. Evidence lookup
    ev = json.loads(lookup_clinical_evidence("Afatinib"))
    assert "4G5J" in ev["evidence"]["pdb_structure"]

    # 6. Safety guardrails
    g = json.loads(validate_safety_guardrails("HTA8_1029", "Afatinib,Ropivacaine,Pitavastatin,Decitabine,Tucatinib"))
    vmap = {v["drug"]: v["status"] for v in g["guardrail_verdicts"]}
    assert vmap["Afatinib"] == "PASS_PRECLINICAL_CANDIDATE"
    assert vmap["Ropivacaine"] == "BLOCK_PDL1_TRANSLATIONAL_CLIFF"
    assert vmap["Pitavastatin"] == "WARN_FIBROTIC_ESCAPE_CLIFF"
    assert vmap["Decitabine"] == "BLOCK_NONSPECIFIC_ARTIFACT"
    assert vmap["Tucatinib"] == "WARN_NO_IFN_SENSITIZATION"

    # 7. MCP JSON-RPC protocol check
    init = handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init["result"]["serverInfo"]["name"] == "oncogemma-mcp"
    lst = handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert len(lst["result"]["tools"]) == 6
    call = handle_rpc({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "compute_oncology_risk_score", "arguments": {"patient_id": "HTA8_1030"}},
    })
    assert call["result"]["isError"] is False
    parsed_call = json.loads(call["result"]["content"][0]["text"])
    assert parsed_call["patient_id"] == "HTA8_1030"

    print("ALL 7 ONCOGEMMA-MCP UNIT TEST SUITES PASSED 100%!")


if __name__ == "__main__":
    run_all()
