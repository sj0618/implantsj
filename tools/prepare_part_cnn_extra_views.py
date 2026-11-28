"""Recover training-only phantom views while preserving the original CNN evaluation sets."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image

from train_part_attribute_cnn import MANIFEST, ROOT, WORKBOOK


def specimen_key(path):
    return path.parent.name, re.sub(r"\s*\(\d+\)\s*$", "", path.stem).strip()


def read_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def autocrop(image):
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    _, mask = cv2.threshold(blurred, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    inner = [(x, y, w, h, area) for x, y, w, h, area in stats[1:]
             if x > 0 and y > 0 and x + w < image.width and y + h < image.height]
    if not inner:
        raise ValueError("No inner foreground component")
    x, y, w, h, _ = max(inner, key=lambda row: row[-1])
    side = math.ceil(1.15 * max(w, h))
    left, top = round(x + w / 2 - side / 2), round(y + h / 2 - side / 2)
    return image.crop((left, top, left + side, top + side)).resize((256, 256), Image.Resampling.BILINEAR)


def digest(image):
    # Include dimensions to distinguish equal byte strings representing different shapes.
    return hashlib.sha256(repr(image.size).encode() + image.tobytes()).hexdigest()


def dhash(image):
    small = np.asarray(image.convert("L").resize((17, 16), Image.Resampling.LANCZOS))
    return (small[:, 1:] > small[:, :-1]).reshape(-1)


def orientation_hashes(image):
    methods = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270,
               Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM,
               Image.Transpose.TRANSPOSE, Image.Transpose.TRANSVERSE)
    return [dhash(image if method is None else image.transpose(method)) for method in methods]


def prepare(source, output):
    with MANIFEST.open(newline="") as stream:
        base = list(csv.DictReader(stream))
    groups_by_key = {}
    base_sources, seen_pixels, ref_hashes = set(), set(), []
    for row in base:
        prior = Path(row["source_image"])
        raw_path = source / prior.parent.name / prior.name
        key, identity = specimen_key(raw_path), (row["label"], row["group"])
        if groups_by_key.setdefault(key, identity) != identity:
            raise ValueError(f"Conflicting group for {key}")
        base_sources.add(raw_path)
        raw = read_image(raw_path)
        original_crop = read_image(row["path"])
        recovered_crop = autocrop(raw)
        seen_pixels.update((digest(raw), digest(original_crop), digest(recovered_crop)))
        ref_hashes.append(orientation_hashes(original_crop) + orientation_hashes(recovered_crop))
    references = np.asarray(ref_hashes)
    crop_dir = output / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    records, status = [], Counter()
    for path in sorted(source.glob("*/*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        status["raw_files"] += 1
        if path in base_sources:
            continue
        identity = groups_by_key.get(specimen_key(path))
        if identity is None:
            status["unmatched_group"] += 1
            continue
        label, group = identity
        raw = read_image(path)
        crop = autocrop(raw)
        keys = {digest(raw), digest(crop)}
        if seen_pixels & keys:
            status["exact_duplicate"] += 1
            continue
        close = np.flatnonzero((references != dhash(crop)).sum(axis=2).min(axis=1) <= 12)
        if any(base[i]["label"] != label for i in close):
            status["different_product_near_duplicate"] += 1
            continue
        seen_pixels.update(keys)
        near_groups = sorted({base[i]["group"] for i in close})
        name = hashlib.sha256(str(path.relative_to(source)).encode()).hexdigest()[:16]
        target = crop_dir / f"extra_{name}.png"
        crop.save(target)
        records.append(dict(path=str(target.resolve()), label=label, group=group, domain="phantom_extra",
                            source_image=str(path.resolve()), near_groups="|".join(near_groups)))
        status["near_existing_view"] += bool(near_groups)
    if not records:
        raise ValueError("No usable views recovered")
    with (output / "extra_views.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = dict(status, base_files=len(base_sources), extra_views=len(records),
                  represented_products=len({r["label"] for r in records}), represented_groups=len({r["group"] for r in records}),
                  near_duplicate_hamming_threshold=12)
    assert report["raw_files"] == report["base_files"] + sum(report.get(k, 0) for k in (
        "unmatched_group", "exact_duplicate", "different_product_near_duplicate", "extra_views"))
    (output / "data_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=WORKBOOK.parent / "AI Hub Data")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/part_attribute_cnn_more_views_20261120")
    args = parser.parse_args()
    prepare(args.source, args.output)
