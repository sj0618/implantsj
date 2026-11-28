"""Compare body cropping and spec labels on the fixed local implant splits."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

import train_part_attribute_cnn as cnn
from prepare_part_cnn_extra_views import orientation_hashes


OUT = cnn.ROOT / "outputs"
SOURCES = cnn.DATA / "body_shape_source_collection_20261120"
SPLIT = OUT / "part_attribute_cnn_90_10_20261120/split.csv"
EXTRA = OUT / "part_attribute_cnn_more_views_20261120/extra_views.csv"
UNSEEN = EXTRA.parent / "12_epochs/predictions.csv"
BODY = "Body Shape"
THREAD = "Thread Shape"
LABELS = {"excel": "body_shape_workbook", "reviewed": "body_shape_reviewed"}
EPOCHS = 12


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_splits(rows, base_size):
    files = np.array([Path(r["path"]).name for r in rows])
    products = np.array([r["label"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    fixed = {r["path"]: r["split"] for r in read_csv(SPLIT)}
    assert len(fixed) == len(rows) == len(set(files)) == 183
    test_flag = np.array([fixed[r["path"]] == "test" for r in rows])
    splits = [("holdout_90_10", 0, np.flatnonzero(~test_flag), np.flatnonzero(test_flag))]
    prior = {r["file"]: int(r["fold"]) for r in read_csv(UNSEEN)
             if r["protocol"] == "unseen_product" and r["attribute"] == BODY}
    assert set(prior) == set(files[:base_size])
    for fold in range(5):
        test = np.array([i for i, name in enumerate(files[:base_size]) if prior[name] == fold])
        keep = np.array([i for i, name in enumerate(files[:base_size]) if prior[name] != fold])
        test_groups, test_products = set(groups[test]), set(products[test])
        extra = [i for i in range(base_size, len(rows)) if products[i] not in test_products and groups[i] not in test_groups
                 and not (test_groups & set(rows[i]["near_groups"].split("|")))]
        train = np.concatenate([keep, np.asarray(extra, dtype=int)])
        assert set(products[train]).isdisjoint(test_products)
        assert set(groups[train]).isdisjoint(test_groups)
        splits.append(("unseen_product", fold, train, test))
    assert (len(splits[0][2]), len(splits[0][3])) == (165, 18)
    return splits


def width_profile(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        raise ValueError("Cannot measure width without a foreground component")
    y, x = np.nonzero(labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    points = np.column_stack((x, y))
    _, eigenvectors = np.linalg.eigh(np.cov(points.T))
    axis = eigenvectors[:, 1]
    if axis[1] < 0:
        axis = -axis
    along = points @ axis
    along = (along - along.min()) / (along.max() - along.min())
    across = points @ np.array([axis[1], -axis[0]])
    widths = []
    edges = np.linspace(0.20, 1.001, 17)
    for lo, hi in zip(edges, edges[1:]):
        band = across[(along >= lo) & (along < hi)]
        if len(band) < 8:
            raise ValueError("Insufficient foreground in an axial bin")
        low, high = np.quantile(band, [0.05, 0.95])
        widths.append(high - low)
    return np.asarray(widths) / np.median(widths[4:10])


def remove_close_training_views(splits, images):
    fingerprints = np.asarray([orientation_hashes(Image.fromarray(im)) for im in images])
    clean = []
    removals = []
    for protocol, fold, train, test in splits:
        distances = (fingerprints[test, 0][:, None, None, :] != fingerprints[train][None]).sum(axis=-1)
        near = distances.min(axis=(0, 2)) <= 12
        if protocol == "holdout_90_10":
            assert not near.any()
        clean.append((protocol, fold, train[~near], test))
        removals.append(int(near.sum()))
    return clean, removals


def cnn_inputs(images, end):
    original = cnn.PARTS["body"]
    cnn.PARTS["body"] = ((original[0][0], end), original[1])
    try:
        crops = np.stack([np.asarray(cnn.part_crops(im)["body"]) for im in images])
    finally:
        cnn.PARTS["body"] = original
    arr = torch.as_tensor(crops).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor([.485, .456, .406])[None, :, None, None]
    std = torch.tensor([.229, .224, .225])[None, :, None, None]
    return (arr - mean) / std


def score(records, arms, classes):
    summary = []
    for method, training_labels in arms:
        for protocol in ("holdout_90_10", "unseen_product"):
            rows = [r for r in records if (r["method"], r["training_labels"], r["protocol"]) == (method, training_labels, protocol)]
            for reference in LABELS:
                y = np.array([r[f"target_{reference}"] for r in rows])
                pred = np.array([r["prediction"] for r in rows])
                n = len(y)
                item = dict(method=method, training_labels=training_labels, protocol=protocol, reference_labels=reference,
                            n=n, correct=int((y == pred).sum()), accuracy=float((y == pred).mean()),
                            macro_f1=float(f1_score(y, pred, labels=classes, average="macro", zero_division=0)))
                for name, tag in zip(classes, ("straight", "apex", "body")):
                    item[f"{tag}_n"] = int((y == name).sum())
                    item[f"{tag}_correct"] = int(((y == name) & (pred == name)).sum())
                summary.append(item)
    return summary


def run(output):
    base = sorted(read_csv(cnn.MANIFEST), key=lambda r: (r["label"], r["group"], r["path"]))
    rows = base + read_csv(EXTRA)
    splits = load_splits(rows, len(base))
    specs = cnn.read_specs(cnn.WORKBOOK)
    verified = {Path(r["crop_path"]).name: r for r in read_csv(SOURCES / "verified_phantom.csv")}
    metadata = [verified[Path(r["path"]).name] for r in rows]
    assert all(r["label"] == m["product"] and r["group"] == m["group"] and
               specs[cnn.product_key(r["label"])][BODY] == m[LABELS["excel"]] for r, m in zip(rows, metadata))
    images = []
    for row in rows:
        with Image.open(row["path"]) as image:
            images.append(np.asarray(image.convert("RGB")))
    splits, removals = remove_close_training_views(splits, images)
    print(f"dHash-close training views removed by split: {removals}", flush=True)
    geometry = np.stack([width_profile(im) for im in images])
    assert np.isfinite(geometry).all()
    classes = sorted({m[LABELS["excel"]] for m in metadata})
    assert classes == ["Non-tapered", "Tapered apex", "Tapered body"]
    thread = [specs[cnn.product_key(row["label"])][THREAD] for row in rows]
    thread_vocab = sorted(set(thread))
    targets = {name: torch.tensor([[classes.index(m[label]), thread_vocab.index(value)]
                                   for m, value in zip(metadata, thread)]) for name, label in LABELS.items()}
    arms = [(method, labels) for method in ("crop_20_95", "crop_20_100", "width_profile") for labels in LABELS]
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    predictions = []
    for method in ("crop_20_95", "crop_20_100", "width_profile"):
        images_input = cnn_inputs(images, .95 if method == "crop_20_95" else 1.0) if method != "width_profile" else None
        for label_name, target in targets.items():
            for protocol, fold, train, test in splits:
                if images_input is None:
                    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500))
                    model.fit(geometry[train], target[train, 0].numpy())
                    pred = model.predict(geometry[test])
                else:
                    model, result, _ = cnn.fit(images_input, target, train, test, [len(classes), len(thread_vocab)], device, EPOCHS, 42 + fold)
                    pred = [item[0] for item in result]
                    if protocol == "holdout_90_10":
                        torch.save(dict(backbone=cnn.BACKBONE, vocab={BODY: classes, THREAD: thread_vocab},
                                        attributes=[BODY, THREAD], input_size=cnn.SIZE,
                                        crop_end=.95 if method == "crop_20_95" else 1.0, training_labels=label_name,
                                        state_dict={k: v.cpu() for k, v in model.state_dict().items()}),
                                   output / f"{method}_{label_name}.pt")
                assert len(pred) == len(test)
                for i, p in zip(test, pred):
                    predictions.append(dict(method=method, training_labels=label_name, protocol=protocol, fold=fold,
                                            file=Path(rows[i]["path"]).name, product=rows[i]["label"], group=rows[i]["group"],
                                            target_excel=metadata[i][LABELS["excel"]], target_reviewed=metadata[i][LABELS["reviewed"]],
                                            prediction=classes[int(p)]))
                print(f"{method} {label_name} {protocol} fold={fold} train={len(train)} test={len(test)}", flush=True)
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "metrics.csv", score(predictions, arms, classes))
    (output / "run.json").write_text(json.dumps(dict(images=len(rows), epochs=EPOCHS, seed=42, folds=[
        dict(protocol=p, fold=f, train=len(a), test=len(b), near_views_removed=n)
        for (p, f, a, b), n in zip(splits, removals)]), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT / "body_shape_crop_ab_20261121")
    args = parser.parse_args()
    run(args.output)
