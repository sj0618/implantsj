"""Compare product-held-out and image-held-out Track S attribute predictions."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from fewshot_pool_transfer import (
    Adapter, DATA, MODELS, OUT, PARTS, SEED, attributes, fingerprint, read_image,
)


def main():
    s = pd.read_csv(DATA / "trackS/manifest.csv")
    assert s.source_image.is_unique
    assert len({fingerprint(read_image(path)) for path in s.path}) == len(s)
    rng = np.random.default_rng(SEED)
    fold_order = rng.permutation(5)
    fold_ids = np.empty(len(s), dtype=int)
    offset = 0
    for indices in s.groupby("label").indices.values():
        assert len(indices) >= 2
        order = rng.permutation(indices)
        fold_ids[order] = fold_order[(offset + np.arange(len(order))) % 5]
        offset += len(order)
    folds = [(np.flatnonzero(fold_ids != k), np.flatnonzero(fold_ids == k)) for k in range(5)]
    results = []
    for arch in MODELS:
        with np.load(OUT / f"features_{arch}.npz") as cache:
            features = {part: torch.from_numpy(cache[part]) for part in PARTS}
        model = Adapter(features["body"].shape[1])
        model.load_state_dict(torch.load(OUT / f"{arch}_split0.pt", weights_only=True))
        model.eval()
        with torch.inference_mode():
            adapted = {part: model(x).numpy() for part, x in features.items()}
        results.extend(attributes(s, {"trained": adapted}, arch, folds=folds))
    pred = pd.DataFrame(results)
    old = pd.read_csv(OUT / "attribute_predictions.csv").query("method == 'trained'")
    keys = ["arch", "attribute", "product", "file", "target"]
    paired = pred.merge(old[keys + ["pred"]], on=keys, validate="one_to_one",
                        suffixes=("", "_product_holdout"))
    assert len(paired) == len(old) == len(pred)
    summary = []
    for (arch, attribute), rows in paired.groupby(["arch", "attribute"]):
        metrics = {"arch": arch, "attribute": attribute, "images": len(rows)}
        for col in ["pred_product_holdout", "pred", "majority"]:
            metrics[f"{col}_acc"] = (rows.target == rows[col]).mean()
            metrics[f"{col}_macro_f1"] = f1_score(rows.target, rows[col], average="macro")
        summary.append(metrics)
    dest = OUT.parent / "known_product_attributes_20261124"
    dest.mkdir(parents=True, exist_ok=True)
    paired.to_csv(dest / "predictions.csv", index=False)
    pd.DataFrame(summary).to_csv(dest / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
