"""Train three local ResNet18 part classifiers from the original Excel specification table."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np
from openpyxl import load_workbook
from PIL import Image, ImageDraw
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
import timm
import torch
from torch import nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data"
MANIFEST = DATA / "fewshot_local/trackS/manifest.csv"
WORKBOOK = DATA / "drive-download-20260914T181940Z-1-001/임플란트 라벨링.xlsx"
BACKBONE = "resnet18.a1_in1k"
SIZE = 128
PARTS = {
    "neck": ((0.00, 0.34), ("System", "Connection(1)", "Conection(2)", "Flange", "Collar", "Microthread")),
    "body": ((0.20, 0.95), ("Body Shape", "Body Type", "Thread Shape")),
    "apex": ((0.68, 1.00), ("Apex Shape", "Apex Hole")),
}
ATTRIBUTES = tuple(attr for _, attrs in PARTS.values() for attr in attrs)


def product_key(value):
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def read_specs(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook["Sheet1"].values
        columns = {cell: i for i, cell in enumerate(next(rows)) if isinstance(cell, str)}
        specs = {}
        for row in rows:
            company, name = row[columns["Company"]], row[columns["Name"]]
            if not isinstance(company, str) or not isinstance(name, str):
                continue
            key = product_key(company + name)
            values = {attr: str(row[columns[attr]]).strip() if row[columns[attr]] is not None else None
                      for attr in ATTRIBUTES}
            if key in specs and specs[key] != values:
                raise ValueError(f"Conflicting rows for {company} {name}")
            specs[key] = values
        return specs
    finally:
        workbook.close()


def part_crops(image):
    """Crop fixed ranges along the upright fixture, preserving aspect ratio."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count == 1:
        raise ValueError("No foreground in crop")
    ys, xs = np.where(labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    length = int(ys.max() - ys.min() + 1)
    pad = max(2, round(0.08 * length))
    crops = {}
    for part, ((lo, hi), _) in PARTS.items():
        top, bottom = int(ys.min() + lo * length), int(np.ceil(ys.min() + hi * length))
        cols = xs[(ys >= top) & (ys < bottom)]
        if not cols.size:
            raise ValueError(f"Empty foreground in {part}")
        left, right = max(0, cols.min() - pad), min(image.shape[1], cols.max() + pad + 1)
        crop = Image.fromarray(image[top:bottom, left:right])
        scale = SIZE / max(crop.size)
        crop = crop.resize(tuple(max(1, round(side * scale)) for side in crop.size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (SIZE, SIZE))
        canvas.paste(crop, ((SIZE - crop.width) // 2, (SIZE - crop.height) // 2))
        crops[part] = canvas
    return crops


def fit(images, targets, train, test, sizes, device, epochs, seed, samples_per_epoch=None):
    torch.manual_seed(seed)
    random = torch.Generator().manual_seed(seed)
    model = timm.create_model(BACKBONE, pretrained=True, num_classes=sum(sizes)).to(device).eval()
    model.requires_grad_(False)
    model.layer4.requires_grad_(True)
    model.get_classifier().requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": model.layer4.parameters(), "lr": 1e-4},
        {"params": model.get_classifier().parameters(), "lr": 1e-3},
    ], weight_decay=1e-3)
    counts = [torch.bincount(targets[train, i][targets[train, i] >= 0], minlength=size)
              for i, size in enumerate(sizes)]
    weights = [c.clamp_min(1).float().rsqrt().to(device) for c in counts]
    present = [(c > 0).to(device) for c in counts]
    for _ in range(epochs):
        order = torch.randperm(len(train), generator=random)[:samples_per_epoch]
        for batch in torch.as_tensor(train)[order].split(24):
            x, y = images[batch].to(device), targets[batch].to(device)
            flip = (torch.rand(len(batch), generator=random) < 0.5).to(device)
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
            logits = model(x).split(sizes, dim=1)
            # Sum then divide by actual weight, including batches with no valid labels for a head.
            losses = [F.cross_entropy(z.masked_fill(~p, -1e4), y[:, i], weight=w, ignore_index=-1,
                                      reduction="sum") / (w[y[:, i].clamp_min(0)] * (y[:, i] >= 0)).sum().clamp_min(1e-8)
                      for i, (z, p, w) in enumerate(zip(logits, present, weights))]
            loss = torch.stack(losses).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.inference_mode():
        predictions = []
        for batch in torch.as_tensor(test).split(24) if len(test) else ():
            logits = model(images[batch].to(device)).split(sizes, dim=1)
            predictions.extend(torch.stack([z.masked_fill(~p, -1e4).argmax(1) for z, p in zip(logits, present)], 1).cpu().tolist())
    return model, predictions, counts


def summary(predictions):
    result = []
    for protocol in dict.fromkeys(r["protocol"] for r in predictions):
        for attr in ATTRIBUTES:
            rows = [r for r in predictions if r["protocol"] == protocol and r["attribute"] == attr]
            if not rows:
                continue
            y = [r["target"] for r in rows]
            pred = [r["predicted"] for r in rows]
            baseline = [r["majority"] for r in rows]
            result.append(dict(protocol=protocol, part=rows[0]["part"], attribute=attr, n=len(y),
                               n_products=len({r["product"] for r in rows}),
                               accuracy=float(np.mean(np.equal(y, pred))),
                               majority_accuracy=float(np.mean(np.equal(y, baseline))),
                               macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
                               majority_macro_f1=float(f1_score(y, baseline, average="macro", zero_division=0)),
                               n_values_not_in_train=sum(not r["target_in_training"] for r in rows)))
    return result


def holdout_90_10(rows):
    from prepare_part_cnn_extra_views import orientation_hashes, read_image

    hashes = np.asarray([orientation_hashes(read_image(row["path"])) for row in rows])
    parent = {row["group"]: row["group"] for row in rows}

    def root(group):
        while group != parent[group]:
            group = parent[group]
        return group

    for i, row in enumerate(rows):
        groups = [g for g in row.get("near_groups", "").split("|") if g]
        close = np.flatnonzero((hashes != hashes[i, 0]).sum(axis=2).min(axis=1) <= 12)
        groups.extend(rows[j]["group"] for j in close)
        for group in groups:
            parent[root(group)] = root(row["group"])

    components = defaultdict(list)
    for i, row in enumerate(rows):
        components[root(row["group"])].append(i)
    counts = Counter(row["label"] for row in rows)
    target = round(len(rows) / 10)
    candidates = [ids for ids in components.values() if len(ids) <= target]
    rng = np.random.default_rng(42)
    best, best_score = [], (target, 0)
    # Choose by test size and number of represented products before any training.
    for _ in range(512):
        test, held = [], Counter()
        for idx in rng.permutation(len(candidates)):
            ids = candidates[idx]
            proposed = held + Counter(rows[i]["label"] for i in ids)
            if len(test) + len(ids) > target or any(n >= counts[p] for p, n in proposed.items()):
                continue
            test.extend(ids)
            held = proposed
        score = (target - len(test), -len(held))
        if score < best_score:
            best, best_score = test, score
    if not best:
        raise ValueError("Could not form a group-disjoint holdout")
    test = np.asarray(sorted(best))
    train = np.setdiff1d(np.arange(len(rows)), test)
    assert not ({root(rows[i]["group"]) for i in train} & {root(rows[i]["group"]) for i in test})
    assert len(train) + len(test) == len(rows)
    return train, test


def run(workbook, output, epochs, extra_manifest=None, match_training_budget=False, holdout=False):
    specs = read_specs(workbook)
    with MANIFEST.open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: (r["label"], r["group"], r["path"]))
    assert rows and {r["domain"] for r in rows} == {"phantom"}
    base_products = np.array([r["label"] for r in rows])
    base_groups = np.array([r["group"] for r in rows])
    rng = np.random.default_rng(42)
    held = [rng.choice(unique) for label in np.unique(base_products)
            if len(unique := np.unique(base_groups[base_products == label])) >= 2]
    seen_test = np.isin(base_groups, held)
    splits = [("seen_group", 0, np.flatnonzero(~seen_test), np.flatnonzero(seen_test))]
    splits.extend(("unseen_product", i, train, test) for i, (train, test) in enumerate(
        GroupKFold(n_splits=5).split(rows, groups=base_products)))
    base_count = len(rows)
    if extra_manifest is not None:
        with extra_manifest.open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    if len({r["path"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image path")
    missing = {r["label"] for r in rows if product_key(r["label"]) not in specs}
    if missing:
        raise ValueError(f"Unmatched products: {sorted(missing)}")
    values = [specs[product_key(r["label"])] for r in rows]
    vocab = {a: sorted({v[a] for v in values[:base_count] if v[a] is not None}) for a in ATTRIBUTES}
    products = np.array([r["label"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    prepared_splits = []
    training_counts = []
    for protocol, fold, train, test in splits:
        test_groups = set(groups[test])
        train_products = set(products[train])
        eligible = [i for i in range(base_count, len(rows)) if products[i] in train_products and groups[i] not in test_groups
                    and not (set(rows[i].get("near_groups", "").split("|")) & test_groups)]
        base_train_count = len(train)
        train = np.concatenate((train, np.asarray(eligible, dtype=int)))
        assert not (set(groups[train]) & set(groups[test]))
        if protocol == "unseen_product":
            assert not (set(products[train]) & set(products[test]))
        else:
            assert set(products[test]) <= set(products[train])
        prepared_splits.append((protocol, fold, train, test, base_train_count))
        training_counts.append({"protocol": protocol, "fold": fold, "base_train": base_train_count, "test": len(test),
                                "added": dict(Counter(rows[i]["domain"] for i in eligible))})

    output.mkdir(parents=True, exist_ok=True)
    if holdout:
        train, test = holdout_90_10(rows)
        assert set(products[test]) <= set(products[train])
        prepared_splits = [("holdout_90_10", 0, train, test, len(train))]
        training_counts = [{"protocol": "holdout_90_10", "fold": 0, "train": len(train), "test": len(test),
                            "train_products": len(set(products[train])), "test_products": len(set(products[test]))}]
        with (output / "split.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("split", "path", "product", "group", "domain"))
            for name, indices in (("train", train), ("test", test)):
                writer.writerows((name, rows[i]["path"], products[i], groups[i], rows[i]["domain"]) for i in indices)
        print(f"90/10 split: train={len(train)} test={len(test)}, test products={len(set(products[test]))}", flush=True)
    crops = []
    for row in rows:
        with Image.open(row["path"]) as image:
            crops.append(part_crops(np.asarray(image.convert("RGB"))))
    sheet = Image.new("RGB", (3 * SIZE, 6 * (SIZE + 18)), "#252525")
    draw = ImageDraw.Draw(sheet)
    for j, i in enumerate(np.linspace(0, len(rows) - 1, 6, dtype=int)):
        for k, (part, crop) in enumerate(crops[i].items()):
            sheet.paste(crop, (k * SIZE, j * (SIZE + 18)))
            draw.text((k * SIZE + 2, j * (SIZE + 18) + SIZE), f"{rows[i]['label']} {part}", fill="white")
    sheet.save(output / "part_examples.png")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(4)
    sha = hashlib.sha256(workbook.read_bytes()).hexdigest()
    predictions = []
    for part, (_, attrs) in PARTS.items():
        attrs = [attr for attr in attrs if len(vocab[attr]) > 1]
        sizes = [len(vocab[a]) for a in attrs]
        index = {attr: {v: i for i, v in enumerate(vocab[attr])} for attr in attrs}
        images = torch.as_tensor(np.stack([np.asarray(row[part]) for row in crops])).permute(0, 3, 1, 2).float() / 255
        images = (images - torch.tensor([.485, .456, .406])[None, :, None, None]) / torch.tensor([.229, .224, .225])[None, :, None, None]
        targets = torch.tensor([[index[a].get(v[a], -1) for a in attrs] for v in values])
        for protocol, fold, train, test, base_train_count in prepared_splits:
            model, pred, counts = fit(images, targets, train, test, sizes, device, epochs, 42 + fold,
                                      base_train_count if match_training_budget else None)
            for r, p in zip(test, pred):
                for j, attr in enumerate(attrs):
                    target = int(targets[r, j])
                    if target >= 0:
                        predictions.append(dict(protocol=protocol, fold=fold, part=part, attribute=attr, product=products[r],
                                                group=groups[r], file=Path(rows[r]["path"]).name,
                                                target=vocab[attr][target], predicted=vocab[attr][p[j]],
                                                majority=vocab[attr][int(counts[j].argmax())],
                                                target_in_training=bool(counts[j][target])))
            print(f"{part} {protocol} fold={fold} train={len(train)} test={len(test)}", flush=True)
        if not match_training_budget and not holdout:
            model, _, _ = fit(images, targets, np.arange(len(rows)), np.array([], dtype=int), sizes, device, epochs, 42)
        if not match_training_budget:
            torch.save({"backbone": BACKBONE, "input_size": SIZE, "part": part, "attributes": attrs,
                        "vocab": {a: vocab[a] for a in attrs}, "excel_sha256": sha,
                        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, output / f"{part}.pt")
            print(f"{part} {'holdout' if holdout else 'full-data'} checkpoint saved", flush=True)

    for name, data in (("predictions.csv", predictions), ("metrics.csv", summary(predictions))):
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (output / "run.json").write_text(json.dumps({"excel": str(workbook), "excel_sha256": sha, "images": len(rows),
                                                "base_images": base_count, "extra_manifest": str(extra_manifest) if extra_manifest else None,
                                                "match_training_budget": match_training_budget, "training_counts": training_counts,
                                                "products": len(set(products)), "groups": len(set(groups)), "epochs": epochs,
                                                "vocab": vocab, "constant_attributes": {a: v for a, v in vocab.items() if len(v) < 2},
                                                "attribute_product_counts": {a: dict(Counter(specs[product_key(x)][a] for x in set(products)))
                                                                             for a in ATTRIBUTES}}, ensure_ascii=False, indent=2))


def selfcheck():
    image = np.zeros((160, 80, 3), np.uint8)
    image[15:145, 23:57] = 220
    assert all(c.size == (SIZE, SIZE) and np.asarray(c)[SIZE // 2, SIZE // 2, 0] > 200 for c in part_crops(image).values())
    assert product_key("Osstem_US II") == product_key("OsstemUSII")
    assert read_specs(WORKBOOK)["osstemusiii"]["Body Shape"] == "Non-tapered"
    print("Excel mapping and ROI checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--excel", type=Path, default=WORKBOOK)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/part_attribute_cnn_20261120")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--extra-manifest", type=Path)
    parser.add_argument("--match-training-budget", action="store_true")
    parser.add_argument("--holdout-90-10", action="store_true")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.match_training_budget and args.extra_manifest is None:
        parser.error("--match-training-budget requires --extra-manifest")
    if args.match_training_budget and args.holdout_90_10:
        parser.error("--holdout-90-10 cannot be combined with --match-training-budget")
    selfcheck() if args.selfcheck else run(args.excel, args.output, args.epochs, args.extra_manifest,
                                         args.match_training_budget, args.holdout_90_10)
