#!/usr/bin/env python3
"""Convert Flipbook Excel into product-wise JSON sections.

This script reads the Flipbook Excel (xlsx) and generates a section per
Acme product with competitor names/features kept alongside the product.
It avoids mixed-product chunks and improves competitor routing accuracy.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import zipfile
import xml.etree.ElementTree as ET


NS = {"m": "http://api.example.com/spreadsheetml/2006/main"}
REL_NS = {"r": "http://api.example.com/package/2006/relationships"}


def _load_shared_strings(z: zipfile.ZipFile) -> List[str]:
    if "xl/sharedStrings.xml" not in z.namelist():
        return []
    ss = ET.fromstring(z.read("xl/sharedStrings.xml"))
    strings = []
    for si in ss.findall("m:si", NS):
        t = si.find("m:t", NS)
        if t is not None:
            strings.append(t.text or "")
        else:
            parts = [t2.text or "" for t2 in si.findall(".//m:t", NS)]
            strings.append("".join(parts))
    return strings


def _workbook_sheets(z: zipfile.ZipFile) -> List[Tuple[str, str]]:
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    id_to_target = {
        r.get("Id"): r.get("Target") for r in rels.findall(".//r:Relationship", REL_NS)
    }
    sheets = []
    for s in wb.findall(".//m:sheets/m:sheet", NS):
        name = s.get("name")
        rid = s.get("{http://api.example.com/officeDocument/2006/relationships}id")
        target = id_to_target.get(rid)
        if name and target:
            sheets.append((name, f"xl/{target}"))
    return sheets


def _cell_value(cell: ET.Element, strings: List[str]) -> Optional[str]:
    t = cell.get("t")
    if t == "inlineStr":
        inline = cell.find("m:is/m:t", NS)
        if inline is not None:
            return inline.text or ""
    v = cell.find("m:v", NS)
    if v is None:
        return None
    val = v.text or ""
    if t == "s":
        try:
            return strings[int(val)]
        except Exception:
            return val
    return val


def _parse_sheet(z: zipfile.ZipFile, sheet_path: str, strings: List[str]) -> List[Tuple[int, Dict[str, str]]]:
    sheet = ET.fromstring(z.read(sheet_path))
    rows = []
    for r in sheet.findall(".//m:row", NS):
        row_idx = int(r.get("r"))
        values: Dict[str, str] = {}
        for c in r.findall("m:c", NS):
            ref = c.get("r") or ""
            col = re.sub(r"[0-9]", "", ref)
            val = _cell_value(c, strings)
            if val is not None and val != "":
                values[col] = val
        if values:
            rows.append((row_idx, values))
    return rows


def _split_features(text: str) -> List[str]:
    if not text:
        return []
    parts = re.split(r"[\n;]+", text)
    return [p.strip(" •-\t") for p in parts if p and p.strip()]


def _infer_family(product_name: str) -> str:
    name = product_name.lower()
    if "calista" in name:
        return "Calista"
    if re.search(r"\bone\b", name):
        return "One"
    if "style" in name:
        return "Style"
    if "prime" in name:
        return "Prime"
    if "alldry" in name or "all dry" in name:
        return "AllDry"
    if "allwood" in name:
        return "Allwood"
    return "Unknown"


def _build_sections(sheet_name: str, rows: List[Tuple[int, Dict[str, str]]], start_index: int) -> List[dict]:
    # Header row defines product columns
    header = next((vals for row_idx, vals in rows if row_idx == 1), {})
    product_cols = [(col, name) for col, name in header.items() if col != "A" and name]

    # Build list of rows in order for scanning competitor blocks
    ordered = sorted(rows, key=lambda x: x[0])

    sections = []
    seq = start_index

    for col, product_name in product_cols:
        product_name = str(product_name).strip()
        if not product_name:
            continue

        # Acme product details
        product_brief = ""
        top_diff = ""
        coverage = ""
        shades = ""
        bases = ""

        for _, vals in ordered:
            label = (vals.get("A") or "").strip()
            if label == "Product Brief":
                product_brief = vals.get(col, "")
            elif label == "Top Differentiators":
                top_diff = vals.get(col, "")
            elif label == "Coverage":
                coverage = vals.get(col, "")
            elif label == "Shades":
                shades = vals.get(col, "")
            elif label == "Bases":
                bases = vals.get(col, "")

        features = []
        if product_brief:
            features.append(product_brief.strip())
        features.extend(_split_features(top_diff))
        if coverage:
            features.append(f"Coverage: {coverage}")
        if shades:
            features.append(f"Shades: {shades}")
        if bases:
            features.append(f"Bases: {bases}")

        # Competitors
        competitors = []
        for idx, (_, vals) in enumerate(ordered):
            label = (vals.get("A") or "").strip().lower()
            if label.startswith("competitor") and "product name" in label:
                comp_name = (vals.get(col) or "").strip()
                comp_features: List[str] = []
                for j in range(idx + 1, min(idx + 5, len(ordered))):
                    next_label = (ordered[j][1].get("A") or "").strip().lower()
                    if next_label == "features":
                        comp_features = _split_features(ordered[j][1].get(col, ""))
                        break
                    if next_label.startswith("competitor"):
                        break
                if comp_name:
                    competitors.append({"name": comp_name, "features": comp_features})

        # Build section content
        lines = [f"## {product_name}", f"Category: {sheet_name}"]
        if features:
            lines.append("Features:")
            lines.extend([f"- {f}" for f in features if f])
        if competitors:
            lines.append("Competitors:")
            for comp in competitors:
                cname = comp.get("name", "").strip()
                cfeat = comp.get("features") or []
                if cname:
                    if cfeat:
                        lines.append(f"- {cname}: " + "; ".join(cfeat))
                    else:
                        lines.append(f"- {cname}")

        sections.append(
            {
                "page_number": seq,
                "title": product_name,
                "content_type": "product",
                "content": "\n".join(lines).strip(),
                "product_name": product_name,
                "product_family": _infer_family(product_name),
                "competitors": competitors,
                "category": sheet_name,
            }
        )
        seq += 1

    return sections


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Flipbook Excel to JSON")
    parser.add_argument("--xlsx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not args.xlsx.exists():
        raise SystemExit(f"Excel file not found: {args.xlsx}")

    sections: List[dict] = []
    with zipfile.ZipFile(args.xlsx) as z:
        strings = _load_shared_strings(z)
        sheets = _workbook_sheets(z)
        seq = 1
        for sheet_name, sheet_path in sheets:
            rows = _parse_sheet(z, sheet_path, strings)
            if not rows:
                continue
            new_sections = _build_sections(sheet_name, rows, seq)
            sections.extend(new_sections)
            seq += len(new_sections)

    output = {
        "source_file": args.xlsx.name,
        "document_type": "flipbook_competitor",
        "access_level": "dealer_restricted",
        "extracted_sections": len(sections),
        "sections": sections,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(sections)} sections to {args.output}")


if __name__ == "__main__":
    main()
