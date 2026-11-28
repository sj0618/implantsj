"""Hold out source groups before training Track B manufacturer and specification heads."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.nn import functional as F

from fewshot_pool_transfer import DATA, DEVICE, MODELS, OUT, read_image, fingerprint
from finetune_known_product_attributes import cnn_prefix
from train_part_attribute_cnn import ATTRIBUTES, WORKBOOK, product_key, read_specs
from train_part_attribute_vit import cache_prefix, tensor
from PIL import Image

DEST = OUT.parent / "trackb_full_holdout_20261124"
MATCH = {"exact_catalog_model_name", "exact_model_name_in_filename", "catalog_model_or_code", "catalog_model_code"}
EPOCHS = 10


def prepare():
    rows = pd.read_csv(DATA / "trackB/manifest_full.csv")
    roles = pd.read_csv(OUT / "roles.csv.gz").query("view=='full'")
    rows = rows.merge(roles[["path", "component"]], on="path", validate="one_to_one")
    refs = pd.read_csv(DATA.parent / "body_shape_source_collection_20261120/review_images.csv")
    lookup = {}
    for r in refs[refs.evidence.isin(MATCH)].itertuples():
        for rel in r.source_variants.split("|"):
            item = (r.original_manufacturer_annotation, product_key(r.candidate_company+r.candidate_product), r.evidence)
            assert lookup.setdefault(rel, item) == item
    specs = read_specs(WORKBOOK)
    matches = [lookup.get(str(Path(r.source_image).relative_to(DATA.parent))) for r in rows.itertuples()]
    for r, match in zip(rows.itertuples(), matches):
        if match:
            assert match[0] == r.label and match[1] in specs
    rows["product"] = [m[1] if m else "" for m in matches]
    rows["evidence"] = [m[2] if m else "" for m in matches]
    for a in ATTRIBUTES:
        rows[a] = [specs[m[1]][a] if m else "" for m in matches]
    rows["digest"] = [fingerprint(read_image(p)) for p in rows.path]
    assert len(rows) == 6993 and rows.groupby("digest").component.nunique().max() == 1
    assert rows.groupby("source_image").component.nunique().max() == 1
    # Balance image counts per manufacturer and matched product using only label metadata.
    onehot = pd.concat([pd.get_dummies(rows.label), pd.get_dummies(rows["product"]).drop(columns="")], axis=1)
    counts = onehot.groupby(rows.component).sum().to_numpy(dtype=int)
    groups = np.sort(rows.component.unique())
    singleton = (counts > 0).sum(0) == 1
    free = np.flatnonzero(~(counts[:, singleton] > 0).any(1))
    ns = rows.groupby("component").size().to_numpy()
    total = counts.sum(0)
    rng = np.random.default_rng(42)
    best_score = float("inf")
    for _ in range(6000):
        chosen = rng.choice(free, round(len(groups)*0.2), replace=False)
        held = counts[chosen].sum(0)
        missing = np.sum((held == 0) & ~singleton) + np.sum(held == total)
        score = 100*missing + abs(ns[chosen].sum()-round(len(rows)*.2))/10 + np.abs(held/total-.2).mean()
        if score < best_score:
            best_score, best = score, chosen
    # Refine the grouped allocation to match 80/20 for the whole pool and each labeled product.
    product_cols = np.arange(rows.label.nunique(), counts.shape[1])
    def balance_score(h, n):
        missing = np.sum((h == 0) & ~singleton, axis=-1) + np.sum(h == total, axis=-1)
        ratios = np.abs(h / total - .2)
        return (100 * missing + abs(n - round(len(rows)*.2)) / len(rows) * 5
                + ratios.mean(axis=-1) + ratios[..., product_cols].mean(axis=-1))
    chosen = np.zeros(len(groups), dtype=bool)
    chosen[best] = True
    for _ in range(300):
        held = counts[chosen].sum(0)
        n = ns[chosen].sum()
        sign = np.where(chosen[free], -1, 1)
        costs = balance_score(held + counts[free]*sign[:,None], n + ns[free]*sign)
        idx = costs.argmin()
        if costs[idx] >= balance_score(held, n) - 1e-12:
            break
        chosen[free[idx]] = ~chosen[free[idx]]
    best = np.flatnonzero(chosen)
    rows["split"] = np.where(rows.component.isin(groups[best]), "test", "train")
    assert rows.groupby("component").split.nunique().max() == 1
    assert set(rows[rows.split=="test"].label) <= set(rows[rows.split=="train"].label)
    DEST.mkdir(exist_ok=True)
    rows.to_csv(DEST / "split.csv", index=False)
    print(rows.groupby("split").agg(images=("path","size"), makers=("label","nunique"), groups=("component","nunique")))
    print(rows[rows["product"]!=""].groupby(["product","split"]).size().unstack(fill_value=0))


def train(arch):
    rows = pd.read_csv(DEST / "split.csv", keep_default_na=False)
    tr, te = [np.flatnonzero(rows.split == which) for which in ("train","test")]
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    vit = arch == "ViT"
    name = MODELS[arch]
    net = timm.create_model(name, pretrained=True, num_classes=0, **({"img_size":128} if vit else {}))
    net.to(DEVICE).eval().requires_grad_(False)
    tail = nn.ModuleList([net.blocks[-1],net.norm] if vit else [net.layer4[-1]]).requires_grad_(True)
    # Only cache outputs of the fixed ImageNet layers, with no fitting on test images.
    blocks = []
    for start in range(0,len(rows),48):
        ims = []
        for path in rows.path.iloc[start:start+48]:
            with Image.open(path) as im:
                ims.append(np.asarray(im.convert("RGB").resize((128,128),Image.Resampling.BILINEAR)))
        x = tensor(ims,net)
        with torch.no_grad():
            prefix = cache_prefix(net,x) if vit else cnn_prefix(net,x.to(DEVICE)).cpu()
        blocks.append(prefix.half())
    cache = torch.cat(blocks)
    del blocks
    attrs = ["label", *ATTRIBUTES]
    valid = lambda v: v not in ("", "확인 불가")
    vocab = {a: sorted({v for v in rows[a].iloc[tr] if valid(v)}) for a in attrs}
    active = [a for a in attrs if len(vocab[a]) >= 2]
    heads = nn.ModuleDict({a: nn.Linear(net.num_features,len(vocab[a])) for a in active}).to(DEVICE)
    targets, weights = {}, {}
    for a in active:
        ids = {v:i for i,v in enumerate(vocab[a])}
        y = np.asarray([ids.get(v,-1) for v in rows[a]])
        targets[a] = torch.from_numpy(y).to(DEVICE)
        freq = np.bincount(y[tr][y[tr]>=0])
        weights[a] = torch.from_numpy(1 / np.sqrt(freq)).float().to(DEVICE)
    opt = torch.optim.AdamW([{"params":tail.parameters(),"lr": 2e-5 if vit else 5e-5},
                             {"params":heads.parameters(),"lr": 7e-4}],weight_decay=1e-3)

    def features(ids):
        z = tail[0](cache[ids].to(DEVICE,dtype=torch.float32).contiguous())
        return net.forward_head(tail[1](z)) if vit else net.global_pool(z)

    matched = tr[rows["product"].to_numpy()[tr] != ""]
    for epoch in range(EPOCHS):
        for start, ids in enumerate(np.array_split(rng.permutation(tr), int(np.ceil(len(tr)/48)))):
            extra = rng.choice(matched, 12,replace=False)
            z = features(np.r_[ids,extra])
            maker = F.cross_entropy(heads["label"](z[:len(ids)]),targets["label"][ids],weight=weights["label"])
            aux = []
            for a in active[1:]:
                # Additional matched examples in each batch supply the sparse attribute targets.
                y = targets[a][extra]
                keep = y>=0
                if keep.any():
                    aux.append(F.cross_entropy(heads[a](z[len(ids):])[keep],y[keep],weight=weights[a]))
            opt.zero_grad(set_to_none=True)
            (maker + torch.stack(aux).mean()).backward()
            opt.step()
        print(arch,epoch+1,flush=True)
    torch.save(dict(backbone=name,tail={k:v.cpu() for k,v in tail.state_dict().items()},
                    heads={k:v.cpu() for k,v in heads.state_dict().items()},vocab=vocab,epochs=EPOCHS),
               DEST / f"{arch}.pt")
    preds = []
    with torch.no_grad():
        for ids in np.array_split(te,int(np.ceil(len(te)/64))):
            z=features(ids)
            for a in attrs:
                if not vocab[a]:
                    continue
                pred = heads[a](z).argmax(1).cpu().numpy() if a in active else np.zeros(len(ids),int)
                for i,j in zip(ids,pred):
                    if valid(rows[a][i]):
                        preds.append(dict(arch=arch,component=rows.component[i],path=rows.path[i],
                                          attribute=a,target=rows[a][i],pred=vocab[a][j]))
    predictions=pd.DataFrame(preds)
    predictions.to_csv(DEST / f"{arch}_predictions.csv",index=False)
    records=[]
    for a,g in predictions.groupby("attribute"):
        maj=rows[a].iloc[tr].loc[lambda s:s.map(valid)].mode().iat[0]
        baseline=np.repeat(maj,len(g))
        records.append(dict(arch=arch,attribute=a,n=len(g),groups=g.component.nunique(),
                            train_values=len(vocab[a]),test_values=g.target.nunique(),accuracy=accuracy_score(g.target,g.pred),
                            macro_f1=f1_score(g.target,g.pred,average="macro",labels=sorted(g.target.unique()),zero_division=0),
                            majority_acc=accuracy_score(g.target,baseline), majority_f1=f1_score(g.target,baseline,labels=sorted(g.target.unique()),average="macro",zero_division=0)))
    pd.DataFrame(records).to_csv(DEST / f"{arch}_metrics.csv",index=False)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["split",*MODELS])
    stage=parser.parse_args().stage
    torch.set_num_threads(3)
    prepare() if stage=="split" else train(stage)
