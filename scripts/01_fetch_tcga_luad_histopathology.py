"""
Step 1: Fetch 8 real, open-access NCI GDC TCGA-LUAD diagnostic H&E histopathology tiles
(4 Primary LUAD Tumor + 4 Solid Tissue Normal Lung) and generate a visual QA contact sheet.

Provenance: National Cancer Institute (NCI) Genomic Data Commons (GDC) open-access TCGA-LUAD
whole-slide image tile endpoint (https://api.gdc.cancer.gov/tile/<file_id>).
"""
import io
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "histopathology"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def query_gdc_slides(sample_type: str, size: int = 30):
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": ["TCGA-LUAD"]}},
            {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
            {"op": "in", "content": {"field": "access", "value": ["open"]}},
            {"op": "in", "content": {"field": "cases.samples.sample_type", "value": [sample_type]}},
        ],
    }
    params = urllib.parse.urlencode(
        {
            "filters": json.dumps(filters),
            "fields": "file_id,file_name,cases.submitter_id,cases.samples.sample_type,cases.diagnoses.ajcc_pathologic_stage",
            "size": str(size),
        }
    )
    url = f"https://api.gdc.cancer.gov/files?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "StylomoOncoGemma/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["data"]["hits"]


def tissue_score(img: Image.Image) -> float:
    """Estimate H&E tissue richness: fraction of non-white, non-black purple/pink stained pixels."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    not_white = gray < 220
    not_black = gray > 25
    # H&E stains have R and B elevated relative to G (eosin pink + hematoxylin purple)
    he_tint = ((r - g) > 8) | ((b - g) > 6)
    mask = not_white & not_black & he_tint
    return float(mask.mean())


def fetch_best_tile(file_id: str, levels=(13, 12, 11, 10)):
    """Probe pyramid levels from high-magnification downward to find a sharp tissue-rich 512x512 H&E tile."""
    best = None
    for level in levels:
        # Probe central grid coordinates around tissue center
        coords = [(2, 2), (3, 3), (4, 3), (3, 4), (1, 1), (2, 1), (1, 2), (0, 0)]
        for x, y in coords:
            url = f"https://api.gdc.cancer.gov/tile/{file_id}?level={level}&x={x}&y={y}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "StylomoOncoGemma/1.0"})
                with urllib.request.urlopen(req, timeout=12) as resp:
                    raw = resp.read()
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                if min(img.size) < 200:
                    continue
                score = tissue_score(img)
                if best is None or score > best["score"]:
                    best = {"img": img, "score": score, "level": level, "x": x, "y": y, "url": url}
                if score >= 0.65 and level >= 12:
                    return best
            except Exception:
                continue
        if best and best["score"] >= 0.50:
            return best
    return best


def collect_class(sample_type: str, prefix: str, target_n: int = 4, prefer_dx: bool = True):
    hits = query_gdc_slides(sample_type, size=50)
    if prefer_dx:
        # Prefer diagnostic FFPE (DX) slides, then tissue slides (TS/BS)
        dx = [h for h in hits if "-DX" in h.get("file_name", "")]
        other = [h for h in hits if "-DX" not in h.get("file_name", "")]
        hits = dx + other

    selected = []
    seen_cases = set()
    for h in hits:
        if len(selected) >= target_n:
            break
        case = h["cases"][0]
        case_id = case["submitter_id"]
        if case_id in seen_cases:
            continue
        fid = h["file_id"]
        fname = h["file_name"]
        # Ensure normal slides actually have -11A/-11B barcode, tumor slides have -01A/-01Z
        if sample_type == "Solid Tissue Normal" and "-11" not in fname:
            continue
        if sample_type == "Primary Tumor" and "-01" not in fname:
            continue

        print(f"Probing {sample_type} | {case_id} | {fname} ({fid})...")
        tile = fetch_best_tile(fid)
        if tile is None or tile["score"] < 0.35:
            print(f"  -> Skipped (low tissue score: {None if tile is None else round(tile['score'], 3)})")
            continue

        idx = len(selected) + 1
        img = tile["img"].resize((512, 512), Image.Resampling.LANCZOS)
        out_name = f"{prefix}_{idx:02d}.png"
        img.save(OUT_DIR / out_name)

        stage = "Unknown"
        if case.get("diagnoses"):
            stage = case["diagnoses"][0].get("ajcc_pathologic_stage") or "Unknown"

        rec = {
            "image_id": f"{prefix}_{idx:02d}",
            "file": out_name,
            "ground_truth_label": "LUAD_Primary_Tumor" if sample_type == "Primary Tumor" else "Normal_Lung_Parenchyma",
            "sample_type": sample_type,
            "tcga_case_id": case_id,
            "ajcc_stage": stage,
            "gdc_file_id": fid,
            "gdc_slide_name": fname,
            "tile_level": tile["level"],
            "tile_xy": [tile["x"], tile["y"]],
            "he_tissue_fraction": round(tile["score"], 4),
            "source_url": tile["url"],
            "license": "NCI GDC / TCGA Open-Access Public Data",
        }
        selected.append(rec)
        seen_cases.add(case_id)
        print(f"  -> SAVED {out_name} (level={tile['level']}, xy=({tile['x']},{tile['y']}), H&E score={tile['score']:.3f})")
    return selected


def build_contact_sheet(records):
    cols, rows = 4, 2
    tile_w, tile_h = 384, 384
    header_h = 54
    pad = 14
    W = cols * tile_w + (cols + 1) * pad
    H = rows * (tile_h + header_h) + (rows + 1) * pad + 36
    canvas = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), "NCI GDC Open-Access TCGA-LUAD Histopathology QA Contact Sheet (Top: Primary LUAD Tumor | Bottom: Normal Lung)", fill=(15, 23, 42))

    for i, rec in enumerate(records):
        r = i // cols
        c = i % cols
        x0 = pad + c * (tile_w + pad)
        y0 = 36 + pad + r * (tile_h + header_h + pad)
        img = Image.open(OUT_DIR / rec["file"]).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(img, (x0, y0))
        color = (185, 28, 28) if "Tumor" in rec["ground_truth_label"] else (21, 128, 61)
        draw.rectangle([x0, y0 + tile_h, x0 + tile_w, y0 + tile_h + header_h], fill=(255, 255, 255), outline=(203, 213, 225))
        draw.text((x0 + 8, y0 + tile_h + 6), f"{rec['image_id']} | {rec['tcga_case_id']} ({rec['ajcc_stage']})", fill=color)
        draw.text((x0 + 8, y0 + tile_h + 26), f"{rec['ground_truth_label']} | L{rec['tile_level']} H&E={rec['he_tissue_fraction']:.2f}", fill=(51, 65, 85))

    qa_path = OUT_DIR / "qa_contact_sheet_8slides.png"
    canvas.save(qa_path)
    print(f"\nSaved visual QA contact sheet -> {qa_path}")


if __name__ == "__main__":
    tumors = collect_class("Primary Tumor", "luad_tumor", target_n=4, prefer_dx=True)
    normals = collect_class("Solid Tissue Normal", "normal_lung", target_n=4, prefer_dx=False)
    all_recs = tumors + normals
    manifest = {
        "dataset": "NCI GDC TCGA-LUAD Open-Access Diagnostic & Normal Lung H&E Histopathology Tiles",
        "n_tumor": len(tumors),
        "n_normal": len(normals),
        "records": all_recs,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    build_contact_sheet(all_recs)
    print(f"DONE: {len(tumors)} tumor + {len(normals)} normal tiles saved.")
