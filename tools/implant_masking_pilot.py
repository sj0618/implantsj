"""Controlled, group-disjoint masking on the product-labeled Track S phantom crops."""

import argparse
import csv
from itertools import combinations, product
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from patch_matching_local import BACKBONES


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT.parent / "data/fewshot_local/trackS/manifest.csv"
PAIRS = {"US II/III": ("osstem_usii", "osstem_usiii"), "SS II/III": ("osstem_ssii", "osstem_ssiii")}
BANDS = {"lower": 0.72, "upper": 0.25, "middle": 0.48}
SIZE = 224
SHOTS = 2


def variants(image, patch):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count == 1:
        raise ValueError("No foreground in phantom crop")
    foreground = labels == (1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    ys = np.where(foreground)[0]
    grid = SIZE // patch
    present = foreground.reshape(grid, patch, grid, patch).mean((1, 3)) >= 0.10
    fill = np.median(image[~foreground], axis=0).astype(np.uint8)
    crops = {"original": (image, present.flatten())}
    bands = {}
    for name, fraction in BANDS.items():
        start = int(round((ys.min() + fraction * (ys.max() - ys.min())) / patch - 1))
        start = min(max(start, 0), grid - 2)
        first, last = start * patch, (start + 2) * patch
        masked = image.copy()
        masked[first:last] = fill
        keep = present.copy()
        keep[start:start + 2] = False
        if keep.sum() == present.sum() or not keep.any():
            raise ValueError(f"Mask must remove some but not all foreground tokens: {name}")
        crops[name] = (masked, keep.flatten())
        bands[name] = (first, last)
    if len(set(bands.values())) != len(bands):
        raise ValueError("Mask bands must be distinct")
    return crops, bands


def class_score(per_image, support):
    return float(np.stack([per_image[i] for i in support]).max(axis=0).mean())


def measure_pair(rows, tokens, pair):
    groups = {label: {} for label in pair}
    for i, row in enumerate(rows):
        groups[row["label"]].setdefault(row["group"], []).append(i)

    conditions = [("original", "original")]
    conditions.extend((band, "original") for band in BANDS)
    conditions.extend(("original", band) for band in BANDS)
    result = []
    for actual, competitor in (pair, pair[::-1]):
        for group, queries in groups[actual].items():
            same_options = list(combinations([ids[0] for g, ids in groups[actual].items() if g != group], SHOTS))
            other_options = list(combinations([ids[0] for ids in groups[competitor].values()], SHOTS))
            episodes = list(product(same_options, other_options))
            assert episodes and all(len({rows[i]["group"] for i in (*a, *b)}) == 2 * SHOTS for a, b in episodes)
            assert all(group != rows[i]["group"] for a, b in episodes for i in (*a, *b))
            support_indices = sorted({i for a, b in episodes for i in (*a, *b)})

            for q_mode, s_mode in conditions:
                margins = []
                for query in queries:
                    q = tokens[query][q_mode]
                    per_image = {i: (q @ tokens[i][s_mode].T).max(axis=1) for i in support_indices}
                    margins.extend(class_score(per_image, a) - class_score(per_image, b) for a, b in episodes)
                result.append(dict(label=actual, group=group, n_query=len(queries), support_draws=len(episodes),
                                   query_mask=q_mode, support_mask=s_mode, margin=float(np.mean(margins)),
                                   accuracy=float(np.mean(np.sign(margins) * 0.5 + 0.5))))
    return result


def run(backbone, output):
    import timm
    from torchvision import transforms as T

    labels = {name for pair in PAIRS.values() for name in pair}
    with MANIFEST.open(newline="") as stream:
        rows = sorted((r for r in csv.DictReader(stream) if r["label"] in labels), key=lambda r: r["source_image"])
    assert rows and all(r["domain"] == "phantom" for r in rows)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = timm.create_model(BACKBONES[backbone], pretrained=True, num_classes=0, img_size=SIZE).eval().to(device)
    patch = model.patch_embed.patch_size[0]
    cfg = timm.data.resolve_data_config({}, model=model)
    transform = T.Compose([T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
    tokens, token_only, examples, audit = [], [], {}, []
    for row in rows:
        with Image.open(row["path"]) as source:
            image = np.array(source.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR))
        crops, bands = variants(image, patch)
        inputs = torch.stack([transform(crop) for crop, _ in crops.values()]).to(device)
        with torch.inference_mode():
            vec = model.forward_features(inputs)[:, model.num_prefix_tokens:]
            vec = F.normalize(vec.float(), dim=-1).cpu().numpy()
        tokens.append({key: embedding[keep] for (key, (_, keep)), embedding in zip(crops.items(), vec)})
        token_only.append({key: vec[0][keep] for key, (_, keep) in crops.items()})
        examples.setdefault(row["label"], crops)
        for name, (first, last) in bands.items():
            audit.append(dict(label=row["label"], group=row["group"], file=Path(row["path"]).name, mask=name,
                              first_row=first, last_row=last, masked_pixels=(last - first) * SIZE,
                              removed_tokens=int(crops["original"][1].sum() - crops[name][1].sum())))

    results, sensitivity = [], []
    for name, pair in PAIRS.items():
        keep = [i for i, row in enumerate(rows) if row["label"] in pair]
        results.extend(dict(pair=name, **row) for row in measure_pair([rows[i] for i in keep], [tokens[i] for i in keep], pair))
        sensitivity.extend(dict(pair=name, **row) for row in measure_pair([rows[i] for i in keep], [token_only[i] for i in keep], pair))
    output.mkdir(parents=True, exist_ok=True)
    for filename, data in ((f"margins_{backbone}.csv", results), (f"token_removal_{backbone}.csv", sensitivity),
                           (f"mask_audit_{backbone}.csv", audit)):
        with (output / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    sheet = Image.new("RGB", (4 * 152, len(examples) * 173), "#222222")
    draw = ImageDraw.Draw(sheet)
    for i, (label, crops) in enumerate(examples.items()):
        for j, (name, (crop, _)) in enumerate(crops.items()):
            sheet.paste(Image.fromarray(crop).resize((152, 152)), (j * 152, i * 173))
            draw.text((j * 152 + 2, i * 173 + 154), f"{label} / {name}", fill="white")
    sheet.save(output / f"mask_examples_{backbone}.png")
    print(f"{backbone}: {len(rows)} images, {len(results)} group/condition rows")


def selfcheck():
    image = np.zeros((SIZE, SIZE, 3), np.uint8)
    image[16:208, 80:144] = 200
    crops, bands = variants(image, 16)
    assert len({last - first for first, last in bands.values()}) == 1
    assert bands["upper"][0] < bands["middle"][0] < bands["lower"][0]
    for name, (first, last) in bands.items():
        masked, _ = crops[name]
        assert np.array_equal(masked[:first], image[:first]) and np.array_equal(masked[last:], image[last:])
        assert not masked[first:last].any()
    assert np.isclose(class_score({0: np.array([0.4, 0.7]), 1: np.array([0.8, 0.6])}, (0, 1)), 0.75)
    print("mask and score selfcheck passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=BACKBONES, default="vits")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/implant_masking_pilot_20261120")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    selfcheck() if args.selfcheck else run(args.backbone, args.output)
