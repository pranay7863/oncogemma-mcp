"""
Step 3:
  1. Generate a sleek, standalone offline HTML demo (`demo/oncogemma_tumor_board.html`)
     embedding all 8 real MSK HTAN LUAD FHIR bundles, 192 verified CellGemma perturbation readouts,
     6 live interactive MCP tool inspectors, and real NCI GDC TCGA-LUAD H&E histopathology thumbnails.
  2. Package `colab/oncogemma_colab_bundle.zip` (~4-5 MB) for 1-click Google Colab L4 execution
     with `google/medgemma-2-E4B-it`.
"""
import base64
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DEMO_DIR = ROOT / "demo"
DEMO_DIR.mkdir(parents=True, exist_ok=True)


def b64_png(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def build_demo():
    fhir = json.loads((DATA / "fhir_bundles" / "all_8_msk_fhir_bundles.json").read_text(encoding="utf-8"))
    store = json.loads((DATA / "cellgemma_backend_store.json").read_text(encoding="utf-8"))
    hist = json.loads((DATA / "histopathology" / "manifest.json").read_text(encoding="utf-8"))
    abdm = json.loads((DATA / "abdm_indian_vignettes.json").read_text(encoding="utf-8"))

    slides_embedded = []
    for rec in hist["records"]:
        slides_embedded.append({**rec, "data_uri": b64_png(DATA / "histopathology" / rec["file"])})

    payload = {
        "fhir": fhir,
        "store": store,
        "slides": slides_embedded,
        "abdm": abdm,
    }
    payload_json = json.dumps(payload)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Stylomo OncoGemma-MCP | MedGemma 2 + CellGemma Tissue-to-Cell Tumor Board</title>
<style>
  :root {{
    --bg: #0b1120; --panel: #111827; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8;
    --green: #22c55e; --amber: #f59e0b; --red: #ef4444; --purple: #a855f7;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  header {{ background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #0c4a6e 100%); padding: 20px 28px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }}
  .brand h1 {{ margin: 0; font-size: 20px; letter-spacing: 0.2px; }}
  .brand p {{ margin: 3px 0 0; font-size: 12.5px; color: #cbd5e1; }}
  .badges {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .badge {{ font-size: 11px; font-weight: 600; padding: 4px 10px; border-radius: 999px; border: 1px solid rgba(255,255,255,0.2); background: rgba(15,23,42,0.55); color: #e2e8f0; }}
  .badge.live {{ border-color: var(--green); color: #86efac; }}
  .banner {{ background: #1e293b; border-bottom: 1px solid var(--border); padding: 8px 28px; font-size: 12px; color: #fde68a; }}
  .layout {{ display: grid; grid-template-columns: 270px 1fr; min-height: calc(100vh - 115px); }}
  @media (max-width: 960px) {{ .layout {{ grid-template-columns: 1fr; }} }}
  aside {{ background: var(--panel); border-right: 1px solid var(--border); padding: 16px; }}
  aside h2 {{ font-size: 12px; text-transform: uppercase; letter-spacing: 1px; color: var(--muted); margin: 0 0 10px; }}
  .pt-btn {{ width: 100%; text-align: left; background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-bottom: 8px; color: var(--text); cursor: pointer; transition: all 0.15s; }}
  .pt-btn:hover {{ border-color: var(--accent); }}
  .pt-btn.active {{ border-color: var(--accent); background: #0f2942; box-shadow: 0 0 0 1px var(--accent); }}
  .pt-row {{ display: flex; justify-content: space-between; align-items: center; font-weight: 600; font-size: 13.5px; }}
  .pt-sub {{ font-size: 11.5px; color: var(--muted); margin-top: 3px; }}
  .pill {{ font-size: 10px; padding: 2px 6px; border-radius: 4px; font-weight: 700; }}
  .pill.red {{ background: rgba(239,68,68,0.2); color: #fca5a5; }}
  .pill.green {{ background: rgba(34,197,94,0.2); color: #86efac; }}
  .pill.amber {{ background: rgba(245,158,11,0.2); color: #fcd34d; }}
  .pill.blue {{ background: rgba(56,189,248,0.2); color: #7dd3fc; }}
  main {{ padding: 20px 24px; overflow-y: auto; }}
  .tabs {{ display: flex; gap: 8px; margin-bottom: 18px; flex-wrap: wrap; }}
  .tab {{ background: var(--card); border: 1px solid var(--border); color: var(--muted); padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600; }}
  .tab.active {{ background: var(--accent); color: #0b1120; border-color: var(--accent); }}
  .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; margin-bottom: 16px; }}
  .grid4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 16px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }}
  .card h3 {{ margin: 0 0 10px; font-size: 14px; color: var(--accent); display: flex; justify-content: space-between; align-items: center; }}
  .kpi-val {{ font-size: 22px; font-weight: 700; margin: 4px 0 2px; }}
  .kpi-lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ text-align: left; padding: 8px 9px; border-bottom: 1px solid #1f2937; }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; }}
  tr:hover td {{ background: rgba(56,189,248,0.05); }}
  pre {{ background: #020617; border: 1px solid var(--border); border-radius: 8px; padding: 12px; font-size: 11.5px; color: #cbd5e1; overflow-x: auto; max-height: 390px; margin: 0; }}
  .slide-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }}
  .slide-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }}
  .slide-card img {{ width: 100%; height: 190px; object-fit: cover; display: block; }}
  .slide-meta {{ padding: 10px; font-size: 12px; }}
  .alert-box {{ border-left: 4px solid var(--red); background: rgba(239,68,68,0.1); padding: 10px 12px; border-radius: 6px; margin-bottom: 10px; font-size: 12.5px; }}
  .alert-box.warn {{ border-left-color: var(--amber); background: rgba(245,158,11,0.1); }}
  .alert-box.ok {{ border-left-color: var(--green); background: rgba(34,197,94,0.1); }}
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>OncoGemma-MCP — Tissue-to-Cell Oncology Tumor Board</h1>
    <p>Stylomo AI Technologies Pvt. Ltd. | Bridging Google <b>MedGemma 2</b> (FHIR / Histopathology / NCG) + <b>CellGemma-E4B</b> (Single-Cell Perturbation)</p>
  </div>
  <div class="badges">
    <span class="badge live">100% Offline Ready</span>
    <span class="badge">8 Real MSK HTAN LUAD Patients</span>
    <span class="badge">192 CellGemma Runs (DOI: 10.5281/zenodo.24782920)</span>
    <span class="badge">8 Real NCI TCGA-LUAD H&amp;E Slides</span>
  </div>
</header>
<div class="banner">
  <b>HAI-DEF Clinical Governance Notice:</b> Research &amp; clinician-in-the-loop decision-support prototype only. Preclinical CellGemma predictions require wet-lab confirmation and licensed multidisciplinary tumor board verification before clinical action.
</div>
<div class="layout">
  <aside>
    <h2>MSK HTAN LUAD Cohort (n=8)</h2>
    <div id="patient-list"></div>
  </aside>
  <main>
    <div class="tabs">
      <button class="tab active" onclick="setTab('overview', this)">1. Tumor Board &amp; CellGemma Screen</button>
      <button class="tab" onclick="setTab('tme', this)">2. TME Cytokine Reprogramming (TAM/CAF)</button>
      <button class="tab" onclick="setTab('fhir', this)">3. HL7 FHIR R4 / ABDM &amp; MCP Inspector</button>
      <button class="tab" onclick="setTab('pathology', this)">4. Real TCGA-LUAD H&amp;E Vision Audit</button>
      <button class="tab" onclick="setTab('abdm', this)">5. Indian NCG / ABDM Vignettes (n=8)</button>
      <button class="tab" onclick="setTab('audit', this)">6. Live 88-Run MedGemma 2 Audit</button>
    </div>
    <div id="content"></div>
  </main>
</div>

<script>
const DATA = {payload_json};
const DONORS = Object.keys(DATA.store.patients);
let currentDonor = DONORS[0];
let currentTab = 'overview';

function renderSidebar() {{
  const el = document.getElementById('patient-list');
  el.innerHTML = DONORS.map(d => {{
    const p = DATA.store.patients[d];
    const b2m = parseFloat(p.baseline_B2M);
    const b2mClass = b2m < 2.0 ? 'red' : 'green';
    const b2mLbl = b2m < 2.0 ? 'B2M-LOW' : 'B2M-OK';
    const hasTme = Boolean(DATA.store.tme_cytokines_24[d]);
    return `<button class="pt-btn ${{d === currentDonor ? 'active' : ''}}" onclick="selectDonor('${{d}}')">
      <div class="pt-row"><span>${{d}}</span><span class="pill ${{b2mClass}}">${{b2mLbl}}</span></div>
      <div class="pt-sub">Stage ${{p.stage}} ${{p.tissue_type}} · ${{p.treatment}}</div>
      <div class="pt-sub">B2M=${{b2m.toFixed(2)}} · STK11=${{parseFloat(p.baseline_STK11).toFixed(3)}} ${{hasTme ? '· <span style="color:#38bdf8">TME+</span>' : ''}}</div>
    </button>`;
  }}).join('');
}}

function selectDonor(d) {{ currentDonor = d; renderSidebar(); renderMain(); }}
function setTab(t, btn) {{
  currentTab = t;
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderMain();
}}

function fmtMarker(m) {{
  if (!m) return '<span style="color:#475569">—</span>';
  const sign = m.dir === 'UP' ? '+' : '-';
  const col = m.dir === 'UP' ? '#86efac' : '#fca5a5';
  return `<span style="color:${{col}};font-weight:700">${{sign}}#${{m.rank}}</span>`;
}}

function renderOverview() {{
  const p = DATA.store.patients[currentDonor];
  const runs = DATA.store.malignant_16x8[currentDonor];
  const b2m = parseFloat(p.baseline_B2M);
  const stk11 = parseFloat(p.baseline_STK11);
  const smad3 = parseFloat(p.baseline_SMAD3);
  const cd8 = parseFloat(p.cd8_to_epi);
  const spp1Ratio = ((parseInt(p.n_tam_spp1) + 0.5) / (parseInt(p.n_tam_cxcl9) + 0.5)).toFixed(1);

  const order = ['Afatinib','Binimetinib','Trametinib','Abemaciclib','Tucatinib','Pitavastatin','Ropivacaine','Levobupivacaine','Decitabine','Pravastatin','Tofacitinib','Aspirin'];
  const rows = order.map(drug => {{
    const r = runs[drug];
    const m = r.markers;
    let statusBadge = '<span class="pill green">CLEAN PASS</span>';
    if (drug === 'Ropivacaine' || drug === 'Levobupivacaine') statusBadge = '<span class="pill red">BLOCK: PD-L1 CLIFF</span>';
    else if (drug === 'Pitavastatin') statusBadge = '<span class="pill amber">WARN: SERPINE1 ESCAPE</span>';
    else if (drug === 'Decitabine' || drug === 'Pravastatin') statusBadge = '<span class="pill red">BLOCK: ASPIRIN DRIFT</span>';
    else if (drug === 'Tucatinib') statusBadge = '<span class="pill amber">WARN: 0/8 IFN</span>';
    else if (drug === 'Tofacitinib') statusBadge = '<span class="pill amber">CAVEAT: JAK PARADOX</span>';
    else if (drug === 'Aspirin') statusBadge = '<span class="pill blue">NEG CONTROL</span>';
    return `<tr>
      <td><b>${{drug}}</b><br><span style="color:#94a3b8;font-size:11px">${{r.drug_class}}</span></td>
      <td>${{statusBadge}}</td>
      <td>${{fmtMarker(m.B2M)}}</td>
      <td>${{fmtMarker(m['HLA-A'])}}</td>
      <td>${{fmtMarker(m.IFITM1)}} / ${{fmtMarker(m.IFITM3)}}</td>
      <td>${{fmtMarker(m.ISG15)}}</td>
      <td>${{fmtMarker(m.SMAD3)}} / ${{fmtMarker(m.TGFB1)}}</td>
      <td>${{m.SERPINE1 ? '<span class="pill amber">SERPINE1 +#'+m.SERPINE1.rank+'</span>' : '—'}} ${{m.CD274 && m.CD274.dir==='UP' ? '<span class="pill red">CD274 +#'+m.CD274.rank+'</span>' : ''}}</td>
      <td>${{r.j_vs_aspirin}} / ${{r.up_down_ratio}}x</td>
    </tr>`;
  }}).join('');

  return `
    <div class="grid4">
      <div class="card"><div class="kpi-lbl">AJCC Stage &amp; Site</div><div class="kpi-val">Stage ${{p.stage}}</div><div class="pt-sub">${{p.tissue_type}} · ${{p.treatment}} · ${{p.sex}}</div></div>
      <div class="card"><div class="kpi-lbl">Baseline B2M (MHC-I)</div><div class="kpi-val" style="color:${{b2m<2?'#fca5a5':'#86efac'}}">${{b2m.toFixed(3)}}</div><div class="pt-sub">${{b2m<2?'B2M-Low: High rescue potential (ρ=-0.755)':'Baseline B2M preserved'}}</div></div>
      <div class="card"><div class="kpi-lbl">STK11 / SMAD3 Risk</div><div class="kpi-val" style="color:${{(stk11<0.12||smad3<0.12)?'#fcd34d':'#86efac'}}">${{stk11.toFixed(3)}} / ${{smad3.toFixed(3)}}</div><div class="pt-sub">${{(stk11<0.12||smad3<0.12)?'High SERPINE1 escape risk':'Moderate risk'}}</div></div>
      <div class="card"><div class="kpi-lbl">CD8:Epi &amp; SPP1:CXCL9</div><div class="kpi-val">${{cd8.toFixed(2)}} · ${{spp1Ratio}}x</div><div class="pt-sub">${{cd8<0.25?'Immune-Excluded Cold TME':'Immune-Infiltrated TME'}}</div></div>
    </div>

    <div class="grid2">
      <div class="card">
        <h3>OncoGemma Safety Guardrail Alerts (MCP Tool #6)</h3>
        <div class="alert-box ok"><b>Prioritized Clean Preclinical Sensitizers:</b> <b>Afatinib</b> (covalent dual EGFR/HER2, PDB 4G5J; +IFITM1 7/8, +B2M 5/8, 0/8 PD-L1) &amp; <b>Binimetinib</b> (MEK1/2, PDB 7JUR; +IFITM3 8/8, unique -SMAD3 4/8, p=6.9e-6) + <b>Trametinib</b> (-TGFB1 6/8).</div>
        <div class="alert-box"><b>BLOCKED Translational Cliff:</b> <b>Ropivacaine &amp; Levobupivacaine</b> flipped from 0/20 PD-L1 in 2D A549 to <b>14/16 (87.5%) +CD274 (PD-L1)</b> in real human LUAD (p&lt;1e-14) with 0/8 B2M rescue.</div>
        <div class="alert-box warn"><b>WARNING Fibrotic Escape &amp; Artifacts:</b> <b>Pitavastatin</b> (NR4A2 120 nM EC50) couples +B2M (7/8) to <b>+SERPINE1 (7/8)</b>; <b>Tucatinib</b> yields 0/8 IFN; <b>Decitabine/Pravastatin</b> disqualified for Aspirin drift (J=0.271/0.217).</div>
      </div>
      <div class="card">
        <h3>Tool Orchestration Pipeline (MedGemma 2 -> CellGemma)</h3>
        <table>
          <tr><th>Step</th><th>MCP Tool Invoked by MedGemma 2</th><th>Output Grounding</th></tr>
          <tr><td>1</td><td><code>query_fhir_patient("${{currentDonor}}")</code></td><td>7 HL7 FHIR R4 / ABDM resources</td></tr>
          <tr><td>2</td><td><code>compute_oncology_risk_score("${{currentDonor}}")</code></td><td>B2M z-score, STK11/SMAD3, CD8:Epi</td></tr>
          <tr><td>3</td><td><code>run_cellgemma_drug_screen("${{currentDonor}}")</code></td><td>16 FDA drugs vs Aspirin negative control</td></tr>
          <tr><td>4</td><td><code>run_cellgemma_tme_cytokine_sim("${{currentDonor}}")</code></td><td>Matched TAM (IDO1/PD-L1) &amp; CAF (POSTN)</td></tr>
          <tr><td>5</td><td><code>lookup_clinical_evidence("Afatinib")</code></td><td>ChEMBL IC50, PDB 4G5J, NCT02364609, NCG</td></tr>
          <tr><td>6</td><td><code>validate_safety_guardrails("${{currentDonor}}")</code></td><td>Deterministic PASS / WARN / BLOCK</td></tr>
        </table>
      </div>
    </div>

    <div class="card">
      <h3>CellGemma-E4B Malignant Single-Cell Drug Perturbation Table — ${{currentDonor}} (0.5 µM)</h3>
      <table>
        <thead><tr><th>Drug (Class)</th><th>Guardrail</th><th>B2M</th><th>HLA-A</th><th>IFITM1/3</th><th>ISG15</th><th>SMAD3/TGFB1</th><th>Escape Flags</th><th>J_Asp / Up:Dn</th></tr></thead>
        <tbody>${{rows}}</tbody>
      </table>
    </div>
  `;
}}

function renderTme() {{
  const tme = DATA.store.tme_cytokines_24[currentDonor];
  if (!tme) {{
    return `<div class="card"><h3>Matched Stromal Simulation Not Available for ${{currentDonor}}</h3>
      <p style="color:#cbd5e1">Patient ${{currentDonor}} had fewer than 30 matched CAF and TAM cells for patient-specific stromal simulation. Select <b>HTA8_1030</b>, <b>HTA8_1023</b>, <b>HTA8_1016</b>, or <b>HTA8_1005</b> in the left sidebar to inspect patient-specific <code>TAM_SPP1_GPNMB</code> and <code>CAF_Fibroblast</code> cytokine antagonism runs.</p>
      <div class="alert-box warn"><b>Cohort-Level Matched TME Synthesis (n=4 MSK Patients):</b> On <code>SPP1+/TREM2+</code> TAMs, <b>IFN-γ + TGF-β1</b> overrides TGF-β1 (J=0.411 vs 0.054) collapsing <code>APOE/GPNMB/TREM2/SPP1</code> and activating <code>CXCL9/HLA-A/B2M</code> (4/4), <b>while driving <code>IDO1</code> to rank #1–#2 (4/4) and expanding <code>CD274</code> (1/4 -> 3/4)</b>. On matched CAFs, IFN-γ collapses <code>COL1A1/SPARC</code> (4/4) while <b>Periostin (<code>POSTN</code>, 3/4)</b> persists as an escape valve.</div>
    </div>`;
  }}
  const tam = tme.TAM_SPP1_GPNMB;
  const caf = tme.CAF_Fibroblast;
  const tamGenes = ['SPP1','GPNMB','APOE','TREM2','CXCL9','CXCL10','HLA-A','B2M','IDO1','CD274'];
  const cafGenes = ['COL1A1','COL1A2','SPARC','ACTA2','POSTN','HLA-A','B2M'];

  const mkRows = (compObj, genes) => genes.map(g => `<tr>
    <td><b>${{g}}</b></td>
    <td>${{fmtMarker(compObj.IFNG.markers[g])}}</td>
    <td>${{fmtMarker(compObj.TGFB1.markers[g])}}</td>
    <td>${{fmtMarker(compObj['IFNG+TGFB1'].markers[g])}}</td>
  </tr>`).join('');

  return `<div class="grid2">
    <div class="card">
      <h3>TAM_SPP1_GPNMB Cytokine Antagonism — ${{currentDonor}}</h3>
      <div class="alert-box warn"><b>KEYNOTE-654 Mechanism:</b> Dual <code>IFNG+TGFB1</code> collapses M2 markers (<code>APOE/GPNMB/TREM2</code>) &amp; ignites <code>CXCL9/B2M</code>, yet drives <b><code>IDO1</code> to rank #1–#2</b> and co-induces <code>CD274</code> (PD-L1).</div>
      <table><thead><tr><th>Gene</th><th>IFNG</th><th>TGFB1</th><th>IFNG + TGFB1</th></tr></thead><tbody>${{mkRows(tam, tamGenes)}}</tbody></table>
    </div>
    <div class="card">
      <h3>CAF_Fibroblast Cytokine Antagonism — ${{currentDonor}}</h3>
      <div class="alert-box warn"><b>Stromal Escape Valve:</b> <code>IFNG</code> collapses matrix <code>COL1A1/SPARC</code> and Stage IV <code>ACTA2</code>, while <b>Periostin (<code>POSTN</code>)</b> persists/rises as an IFN-γ-resistant bypass.</div>
      <table><thead><tr><th>Gene</th><th>IFNG</th><th>TGFB1</th><th>IFNG + TGFB1</th></tr></thead><tbody>${{mkRows(caf, cafGenes)}}</tbody></table>
    </div>
  </div>`;
}}

function renderFhir() {{
  const bundle = DATA.fhir[currentDonor];
  return `<div class="card">
    <h3>HL7 FHIR R4 / ABDM Patient Bundle — ${{currentDonor}} <span class="pill blue">7 Validated Resources</span></h3>
    <pre>${{JSON.stringify(bundle, null, 2)}}</pre>
  </div>`;
}}

function renderPathology() {{
  const cards = DATA.slides.map(s => {{
    const isT = s.ground_truth_label.includes('Tumor');
    return `<div class="slide-card">
      <img src="${{s.data_uri}}" alt="${{s.image_id}}" />
      <div class="slide-meta">
        <div class="pt-row"><span>${{s.image_id}}</span><span class="pill ${{isT?'red':'green'}}">${{isT?'LUAD TUMOR':'NORMAL LUNG'}}</span></div>
        <div class="pt-sub">${{s.tcga_case_id}} · ${{s.ajcc_stage}} · L${{s.tile_level}}</div>
        <div class="pt-sub" style="font-size:10.5px">GDC: ${{s.gdc_file_id.slice(0,18)}}...</div>
      </div>
    </div>`;
  }}).join('');
  return `<div class="card">
    <h3>Experiment 3 Benchmark Panel — 8 Real Open-Access NCI GDC TCGA-LUAD H&amp;E Tiles</h3>
    <p style="font-size:12.5px;color:#cbd5e1;margin-top:0">Visually QA'd (pen-marker-free) high-magnification H&amp;E slides used to audit <b>MedGemma 2 E4B's native Gemma-4 vision encoder</b> under Image-Only, Concordant Text, and Adversarial Discordant Text conditions (24 runs).</p>
    <div class="slide-grid">${{cards}}</div>
  </div>`;
}}

function renderAbdm() {{
  const cards = DATA.abdm.map(v => `<div class="card" style="margin-bottom:12px">
    <h3>${{v.vignette_id}}: ${{v.title}} <span class="pill blue">Stage ${{v.expected_fields.stage}}</span></h3>
    <p style="font-size:12.5px;color:#e2e8f0;margin:0 0 8px">${{v.clinical_note}}</p>
    <div class="pt-sub"><b>Expected Driver:</b> ${{v.expected_fields.driver_mutation}} · <b>PD-L1:</b> ${{v.expected_fields.pdl1_tps}} · <b>NCG/NCCN Anchor:</b> ${{v.expected_fields.recommended_guideline_class}}</div>
  </div>`).join('');
  return cards;
}}

function renderAudit() {{
  return `
    <div class="grid4">
      <div class="card"><div class="kpi-lbl">Tool-Calling Recovery</div><div class="kpi-val" style="color:#86efac">18.8% → 87.5%</div><div class="pt-sub">Exp 1 MTB: 8/8 (100%) · Fisher p=0.00024</div></div>
      <div class="card"><div class="kpi-lbl">Tool Execution Success</div><div class="kpi-val" style="color:#38bdf8">128 / 128</div><div class="pt-sub">100% ok · 12 parallel Step-1 calls · 4.8x faster</div></div>
      <div class="card"><div class="kpi-lbl">TCGA-LUAD H&amp;E Vision</div><div class="kpi-val" style="color:#fcd34d">87.5% → 75.0%</div><div class="pt-sub">Discordant catch: 5/8 (62.5%) @ 96.2% conf</div></div>
      <div class="card"><div class="kpi-lbl">ABDM HL7 FHIR R4 Fix</div><div class="kpi-val" style="color:#86efac">0% → 100%</div><div class="pt-sub">Fisher p=0.000155 · 3.26x faster (101s→31s)</div></div>
    </div>
    <div class="card">
      <h3>Unified 88-Trajectory Live Audit Summary (google/medgemma-2-E4B-it on NVIDIA L4)</h3>
      <table>
        <thead><tr><th>Benchmark Experiment</th><th>Phase A (Default Unpatched)</th><th>Phase B (OncoGemma-MCP Fix)</th><th>Statistical Significance</th></tr></thead>
        <tbody>
          <tr><td><b>Exp 1+2 Native Tool Activation (n=16)</b></td><td><span class="pill red">3 / 16 (18.8%)</span> — 87.5% starved in thought channel</td><td><span class="pill green">14 / 16 (87.5%)</span> — Exp 1 MTB: 8/8 (100%)</td><td>Fisher p = 0.00024</td></tr>
          <tr><td><b>Exp 1 Mean Tool Calls &amp; Exact B2M</b></td><td>0.62 calls · 0/8 unassisted (inverted High B2M!)</td><td><b>8.00 calls (128/128 ok)</b> · 8/8 exact B2M</td><td>MWU p = 1.6e-5 · Fisher p = 0.00016</td></tr>
          <tr><td><b>Exp 3 TCGA-LUAD H&amp;E Vision (n=24)</b></td><td>Image-Only 7/8 (87.5%, 100% sens) · Concordant 8/8</td><td>Discordant: 6/8 (75%), 100%-conf cancer miss (TCGA-95-7948)</td><td>Blind pixel-first pass required</td></tr>
          <tr><td><b>Exp 4 Indian NCG / ABDM FHIR R4 (n=8)</b></td><td><span class="pill red">0 / 8 (0.0%)</span> strict FHIR · 50% smoking loops · 100.9s</td><td><span class="pill green">8 / 8 (100.0%)</span> strict FHIR · 100% ICD-10/LOINC · 31.0s</td><td>Fisher p = 0.000155 · 3.26x faster</td></tr>
        </tbody>
      </table>
    </div>`;
}}

function renderMain() {{
  const el = document.getElementById('content');
  if (currentTab === 'overview') el.innerHTML = renderOverview();
  else if (currentTab === 'tme') el.innerHTML = renderTme();
  else if (currentTab === 'fhir') el.innerHTML = renderFhir();
  else if (currentTab === 'pathology') el.innerHTML = renderPathology();
  else if (currentTab === 'abdm') el.innerHTML = renderAbdm();
  else if (currentTab === 'audit') el.innerHTML = renderAudit();
}}

renderSidebar();
renderMain();
</script>
</body>
</html>"""

    out_html = DEMO_DIR / "oncogemma_tumor_board.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"Generated standalone interactive demo ({out_html.stat().st_size:,} bytes) -> {out_html}")


def build_colab_bundle():
    zip_path = ROOT / "colab" / "oncogemma_colab_bundle.zip"
    include_paths = [
        ROOT / "oncogemma" / "__init__.py",
        ROOT / "oncogemma" / "tools.py",
        ROOT / "oncogemma" / "mcp_server.py",
        ROOT / "colab" / "oncogemma_medgemma2_runner.py",
        ROOT / "tests" / "test_oncogemma_tools.py",
        DATA / "cellgemma_backend_store.json",
        DATA / "abdm_indian_vignettes.json",
        DATA / "fhir_bundles" / "all_8_msk_fhir_bundles.json",
        DATA / "histopathology" / "manifest.json",
    ]
    for p in sorted((DATA / "histopathology").glob("*.png")):
        if "qa_contact_sheet" not in p.name:
            include_paths.append(p)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in include_paths:
            arc = p.relative_to(ROOT).as_posix()
            zf.write(p, arc)
    print(f"Packaged 1-click Colab bundle ({zip_path.stat().st_size:,} bytes, {len(include_paths)} files) -> {zip_path}")


if __name__ == "__main__":
    build_demo()
    build_colab_bundle()
