"""Fine-tune the final image block on the existing five known-product Track S folds."""
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F

from fewshot_pool_transfer import Adapter, DATA, DEVICE, MODELS, OUT, PARTS, SEED, fingerprint, read_image
from train_part_attribute_cnn import WORKBOOK, part_crops, product_key, read_specs
from train_part_attribute_vit import cache_prefix, tensor

BASE = OUT.parent / "known_product_attributes_20261124"
DEST = OUT.parent / "finetuned_known_product_attributes_20261124"
EPOCHS = 12


def cnn_prefix(net, x):
    x = net.maxpool(net.act1(net.bn1(net.conv1(x))))
    return net.layer4[0](net.layer3(net.layer2(net.layer1(x))))


def fit_heads(features, labels, train, sizes):
    heads = nn.ModuleList()
    weights = []
    for col, size in enumerate(sizes):
        y = labels[train, col]
        fit = LogisticRegression(C=1, class_weight="balanced", max_iter=400).fit(features[train], y)
        assert np.array_equal(fit.classes_, np.arange(size))
        w, b = fit.coef_, fit.intercept_
        if size == 2:
            w, b = np.vstack([np.zeros_like(w), w]), np.r_[0., b]
        head = nn.Linear(features.shape[1], size)
        with torch.no_grad():
            head.weight.copy_(torch.from_numpy(w))
            head.bias.copy_(torch.from_numpy(b))
        heads.append(head)
        weights.append(torch.tensor(len(y) / (size * np.bincount(y)), device=DEVICE, dtype=torch.float))
    return heads.to(DEVICE), weights


def run():
    DEST.mkdir(exist_ok=True)
    base = pd.read_csv(BASE / "predictions.csv", keep_default_na=False)
    s = pd.read_csv(DATA / "trackS/manifest.csv")
    s["file"] = s.path.map(lambda p: Path(p).name)
    assignment = base[["file", "product", "fold"]].drop_duplicates()
    s = s.merge(assignment, left_on=["file", "label"], right_on=["file", "product"],
                validate="one_to_one", how="left")
    assert s.fold.notna().all() and s.source_image.is_unique
    pixels = [read_image(p) for p in s.path]
    assert len({fingerprint(x) for x in pixels}) == len(s)
    crops = [part_crops(x) for x in pixels]
    specs = read_specs(WORKBOOK)
    results = []
    for arch, name in MODELS.items():
        vit = arch == "ViT"
        net = timm.create_model(name, pretrained=True, num_classes=0, **({"img_size": 128} if vit else {}))
        net.to(DEVICE).eval().requires_grad_(False)
        tail = nn.ModuleList([net.blocks[-1], net.norm] if vit else [net.layer4[-1]])
        tail.requires_grad_(True)
        original = {k: v.detach().cpu().clone() for k, v in tail.state_dict().items()}
        adapter = Adapter(net.num_features)
        adapter.load_state_dict(torch.load(OUT / f"{arch}_split0.pt", weights_only=True))
        adapter.to(DEVICE).eval().requires_grad_(False)

        def features(z):
            z = tail[0](z.contiguous())
            x = net.forward_head(tail[1](z)) if vit else net.global_pool(z)
            return adapter(F.normalize(x, dim=1))

        with np.load(OUT / f"features_{arch}.npz") as cache:
            for part, (_, names) in PARTS.items():
                vocab = {a: sorted({specs[product_key(p)][a] for p in s.label}) for a in names}
                vocab = {a: v for a, v in vocab.items() if len(v) > 1}
                sizes = [len(v) for v in vocab.values()]
                labels = np.array([[v.index(specs[product_key(p)][a]) for a, v in vocab.items()] for p in s.label])
                y = torch.from_numpy(labels).to(DEVICE)
                images = tensor([np.asarray(row[part]) for row in crops], net)
                with torch.no_grad():
                    prefix = (cache_prefix(net, images) if vit else
                              torch.cat([cnn_prefix(net, x.to(DEVICE)).cpu() for x in images.split(24)]))
                    fixed = adapter(torch.from_numpy(cache[part]).to(DEVICE)).cpu().numpy()

                for fold in range(5):
                    tr = np.flatnonzero(s.fold != fold)
                    te = np.flatnonzero(s.fold == fold)
                    assert set(s.label[te]) <= set(s.label[tr])
                    tail.load_state_dict(original)
                    heads, weights = fit_heads(fixed, labels, tr, sizes)
                    opt = torch.optim.AdamW([{"params": tail.parameters(), "lr": 1e-5 if vit else 3e-5},
                                             {"params": heads.parameters(), "lr": 5e-4}], weight_decay=1e-3)
                    rng = np.random.default_rng(SEED + fold)

                    def predict():
                        with torch.no_grad():
                            z = torch.cat([features(x.to(DEVICE)) for x in prefix[te].split(24)])
                            return np.stack([head(z).argmax(1).cpu().numpy() for head in heads], axis=1)

                    before = predict()
                    initial = {k: v.detach().cpu().clone() for k, v in tail.named_parameters()}
                    for _ in range(EPOCHS):
                        for batch in torch.from_numpy(rng.permutation(tr)).split(24):
                            z = features(prefix[batch].to(DEVICE))
                            target = y[batch.to(DEVICE)]
                            loss = torch.stack([F.cross_entropy(head(z), target[:, j], weight=weights[j])
                                                for j, head in enumerate(heads)]).mean()
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            opt.step()
                    assert any(not torch.equal(p.detach().cpu(), initial[k]) for k, p in tail.named_parameters())
                    after = predict()
                    torch.save({"arch": name, "adapter_source": str(OUT / f"{arch}_split0.pt"),
                                "part": part, "fold": fold, "vocab": vocab,
                                "tail": {k: v.cpu() for k, v in tail.state_dict().items()},
                                "heads": {k: v.cpu() for k, v in heads.state_dict().items()}},
                               DEST / f"{arch}_{part}_fold{fold}.pt")
                    for pos, ix in enumerate(te):
                        for j, (attr, values) in enumerate(vocab.items()):
                            results.append(dict(arch=arch, part=part, file=s.file[ix], product=s.label[ix],
                                                attribute=attr, fold=fold, target=values[labels[ix, j]],
                                                initial=values[before[pos, j]], finetuned=values[after[pos, j]]))
                    print(arch, part, fold, flush=True)
    keys = ["arch", "file", "product", "attribute", "fold", "target"]
    out = pd.DataFrame(results).merge(base[keys + ["pred"]], on=keys, validate="one_to_one")
    assert len(out) == len(base) == len(results) and (out.initial == out.pred).all()
    out.to_csv(DEST / "predictions.csv", index=False)
    records = []
    for (arch, attr), d in out.groupby(["arch", "attribute"]):
        scores = dict(arch=arch, attribute=attr, images=len(d))
        for method in ["initial", "finetuned"]:
            scores[method + "_f1"] = f1_score(d.target, d[method], average="macro")
            scores[method + "_acc"] = (d.target == d[method]).mean()
        scores["delta_pp"] = 100 * (scores["finetuned_f1"] - scores["initial_f1"])
        records.append(scores)
    print(pd.DataFrame(records).to_string(index=False))
    pd.DataFrame(records).to_csv(DEST / "metrics.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(3)
    run()
