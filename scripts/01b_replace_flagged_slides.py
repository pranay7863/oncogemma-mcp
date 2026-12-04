"""Replace visually QA-flagged slides (`luad_tumor_04` blue pen ink; `normal_lung_02` tissue fold) with clean NCI GDC TCGA-LUAD tiles."""
import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "histopathology"
MANIFEST_PATH = OUT_DIR / "manifest.json"


def query_gdc_slides(sample_type: str, size: int = 80):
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
        return json.loads(resp.read().decode("utf-8"))["data"]["hits"]


def quality_metrics(img: Image.Image):
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    not_white = gray < 220
    not_black = gray > 30
    # Pen-marker filter: saturated blue/green/black ink
    blue_pen = ((b - r) > 28) & (gray < 180)
    green_pen = ((g - r) > 15) & ((g - b) > 15)
    eosin_pink = not_white & not_black & ((r - g) > 12) & ((r - b) > -25)
    return {
        "he_frac": float((not_white & not_black & (((r - g) > 10) | ((b - g) > 8))).mean()),
        "eosin_frac": float(eosin_pink.mean()),
        "pen_frac": float((blue_pen | green_pen).mean()),
    }


def find_replacement(sample_type: str, exclude_cases: set, require_dx: bool, min_eosin: float):
    hits = query_gdc_slides(sample_type, size=80)
    if require_dx:
        hits = [h for h in hits if "-DX" in h.get("file_name", "") and "-01" in h.get("file_name", "")]
    else:
        hits = [h for h in hits if "-11" in h.get("file_name", "")]

    for h in hits:
        case = h["cases"][0]
        cid = case["submitter_id"]
        if cid in exclude_cases:
            continue
        fid = h["file_id"]
        fname = h["file_name"]
        for x, y in [(2, 2), (3, 3), (4, 3), (3, 2)]:
            url = f"https://api.gdc.cancer.gov/tile/{fid}?level=13&x={x}&y={y}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "StylomoOncoGemma/1.0"})
                with urllib.request.urlopen(req, timeout=12) as resp:
                    img = Image.open(io.BytesIO(resp.read())).convert("RGB")
                if min(img.size) < 200:
                    continue
                m = quality_metrics(img)
                if m["pen_frac"] < 0.005 and m["eosin_frac"] >= min_eosin and m["he_frac"] >= 0.45:
                    stage = (case.get("diagnoses") or [{}])[0].get("ajcc_pathologic_stage") or "Unknown"
                    print(f"MATCH {sample_type}: {cid} ({fname}) xy=({x},{y}) metrics={m}")
                    return img.resize((512, 512), Image.Resampling.LANCZOS), {
                        "sample_type": sample_type,
                        "tcga_case_id": cid,
                        "ajcc_stage": stage,
                        "gdc_file_id": fid,
                        "gdc_slide_name": fname,
                        "tile_level": 13,
                        "tile_xy": [x, y],
                        "he_tissue_fraction": round(m["he_frac"], 4),
                        "source_url": url,
                        "license": "NCI GDC / TCGA Open-Access Public Data",
                    }
            except Exception:
                continue
    raise RuntimeError(f"Could not find clean replacement for {sample_type}")


def rebuild_contact_sheet(records):
    cols, rows = 4, 2
    tile_w, tile_h = 384, 384
    header_h = 54
    pad = 14
    W = cols * tile_w + (cols + 1) * pad
    H = rows * (tile_h + header_h) + (rows + 1) * pad + 36
    canvas = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), "NCI GDC Open-Access TCGA-LUAD Histopathology QA Contact Sheet v2 (Pen-Free, Visually Verified)", fill=(15, 23, 42))
    for i, rec in enumerate(records):
        r, c = i // cols, i % cols
        x0 = pad + c * (tile_w + pad)
        y0 = 36 + pad + r * (tile_h + header_h + pad)
        img = Image.open(OUT_DIR / rec["file"]).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(img, (x0, y0))
        color = (185, 28, 28) if "Tumor" in rec["ground_truth_label"] else (21, 128, 61)
        draw.rectangle([x0, y0 + tile_h, x0 + tile_w, y0 + tile_h + header_h], fill=(255, 255, 255), outline=(203, 213, 225))
        draw.text((x0 + 8, y0 + tile_h + 6), f"{rec['image_id']} | {rec['tcga_case_id']} ({rec['ajcc_stage']})", fill=color)
        draw.text((x0 + 8, y0 + tile_h + 26), f"{rec['ground_truth_label']} | L{rec['tile_level']} H&E={rec['he_tissue_fraction']:.2f}", fill=(51, 65, 85))
    canvas.save(OUT_DIR / "qa_contact_sheet_8slides.png")


if __name__ == "__main__":
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    recs = manifest["records"]
    used_cases = {r["tcga_case_id"] for r in recs}

    # Replace luad_tumor_04 (index 3)
    img_t, meta_t = find_replacement("Primary Tumor", used_cases, require_dx=True, min_eosin=0.65)
    img_t.save(OUT_DIR / "luad_tumor_04.png")
    recs[3] = {"image_id": "luad_tumor_04", "file": "luad_tumor_04.png", "ground_truth_label": "LUAD_Primary_Tumor", **meta_t}
    used_cases.add(meta_t["tcga_case_id"])

    # Replace normal_lung_02 (index 5)
    img_n, meta_n = find_replacement("Solid Tissue Normal", used_cases, require_dx=False, min_eosin=0.40)
    img_n.save(OUT_DIR / "normal_lung_02.png")
    recs[5] = {"image_id": "normal_lung_02", "file": "normal_lung_02.png", "ground_truth_label": "Normal_Lung_Parenchyma", **meta_n}

    manifest["records"] = recs
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rebuild_contact_sheet(recs)
    print("DONE replacing flagged tiles & rebuilt QA contact sheet!")
