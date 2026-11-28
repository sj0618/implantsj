"""Matched product SupCon and manufacturer-aware SupCon on saved AI-Hub scores."""
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from train_cov_regularized_embedding import Embedding, load_data, NEW, SEEDS, REPO

OUT = REPO / "outputs/aihub_hierarchical_supcon_20261127"
MAKER = runpy.run_path(str(REPO / "outputs/registration_pilot_20261119/run.py"))["MAKER"]
STEPS, SHOTS, DRAWS = 200, 5, 30


def train(x, y, old, seed, hierarchical):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Embedding(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    pool = [np.flatnonzero(y == c) for c in old]
    cls = np.repeat(old, 4)
    brands = np.array([MAKER[c] for c in cls])
    same = torch.from_numpy(cls[:, None] == cls)
    eye = torch.eye(len(cls), dtype=torch.bool)
    positive = same & ~eye
    sibling = torch.from_numpy(brands[:, None] == brands) & ~same
    cross = ~(same | sibling)
    weights = torch.ones(same.shape)
    if hierarchical:
        weights[sibling] = .5
    log_weights = weights.log().masked_fill(eye, -torch.inf)
    for _ in range(STEPS):
        ids = np.concatenate([rng.choice(p, 4, replace=False) for p in pool])
        z = model(torch.from_numpy(x[ids]))
        similarity = z @ z.T
        logits = similarity / .1
        loss = ((logits + log_weights).logsumexp(1) - (logits * positive).sum(1) / positive.sum(1)).mean()
        if hierarchical:
            # Require each sibling to be closer than the most similar other-brand item.
            hard_cross = similarity.masked_fill(~cross, -torch.inf).amax(1)
            loss = loss + F.relu(.10 + hard_cross[:, None] - similarity)[sibling].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def distances(q, truth, labels):
    rng = np.random.default_rng(141)
    groups = [q[rng.choice(ix, min(48, len(ix)), replace=False)] for c in labels
              for ix in [np.flatnonzero(truth == c)]]
    pairs = {"same_product": [], "sibling": [], "cross_maker": []}
    for i, a in enumerate(groups):
        for j in range(i, len(groups)):
            d = cdist(a, groups[j])
            if i == j:
                if len(a) > 1:
                    pairs["same_product"].append(d[np.triu_indices(len(a), 1)].mean())
            else:
                key = "sibling" if MAKER[labels[i]] == MAKER[labels[j]] else "cross_maker"
                pairs[key].append(d.mean())
    return {k: np.mean(v) for k, v in pairs.items()}


def evaluate(z, q, y, truth, labels, old, draws, name, seed):
    base = np.stack([z[y == c].mean(0) for c in old])
    n = len(labels)
    brand = np.array([MAKER[c] for c in labels])
    _, brand_ids = np.unique(brand, return_inverse=True)
    n_makers = brand_ids.max() + 1
    ix = np.array([labels.index(c) for c in truth])
    out = []
    for draw, idx in enumerate(draws):
        centers = np.concatenate([base, z[idx].mean(1)])
        pred = (2 * q @ centers.T - (centers ** 2).sum(1)).argmax(1)
        cm = np.bincount(n*ix+pred, minlength=n*n).reshape(n,n)
        f = 2 * cm.diagonal() / np.maximum(cm.sum(0) + cm.sum(1), 1)
        maker_cm = np.zeros((n_makers, n_makers), dtype=int)
        np.add.at(maker_cm, (brand_ids[:, None], brand_ids[None, :]), cm)
        maker_f1 = 2 * maker_cm.diagonal() / np.maximum(maker_cm.sum(0) + maker_cm.sum(1), 1)
        out.append(dict(method=name, seed=seed, draw=draw, f1=f.mean(), maker_f1=maker_f1.mean(), old_f1=f[:len(old)].mean(),
                        new_f1=f[len(old):].mean(), sibling_error=((ix!=pred)&(brand[ix]==brand[pred])).mean(),
                        cross_maker_error=(brand[ix]!=brand[pred]).mean()))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    (x,y),(q,truth) = load_data()
    old = sorted(set(y) - NEW)
    labels = old + sorted(NEW)
    assert len(old) == 26 and set(labels) == set(y) == set(truth) == set(MAKER)
    mask = np.isin(y, old)
    scale = np.median(np.linalg.norm(x[mask], axis=1))
    x, q = x/scale, q/scale
    rng = np.random.default_rng(20261123)
    pool = [np.flatnonzero(y == c) for c in sorted(NEW)]
    draws = [np.stack([rng.choice(ids, SHOTS, replace=False) for ids in pool]) for _ in range(DRAWS)]
    rows, geo = [], []
    for seed in SEEDS:
        for name in ["supcon", "hierarchical"]:
            model = train(x[mask], y[mask], old, seed, name == "hierarchical")
            torch.save(dict(state_dict=model.state_dict(), input_scale=float(scale)), OUT/f"{name}_{seed}.pt")
            with torch.no_grad():
                z = model(torch.from_numpy(x)).numpy()
                zq = model(torch.from_numpy(q)).numpy()
            rows.extend(evaluate(z,zq,y,truth,labels,old,draws,name,seed))
            geo.append(dict(method=name,seed=seed,**distances(zq,truth,labels)))
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT/"scores.csv", index=False)
    pd.DataFrame(geo).to_csv(OUT/"distances.csv", index=False)
    setup = dict(old=old, novel=sorted(NEW), old_train=int(mask.sum()), test=len(q), seeds=SEEDS,
                 steps=STEPS, draws=DRAWS, shots=SHOTS, products_per_batch=len(old), images_per_product=4,
                 temperature=.1, sibling_weight=.5, cosine_margin=.1, maker=MAKER, score_input_dim=x.shape[1])
    (OUT/"setup.json").write_text(json.dumps(setup,indent=2))
    print(scores.groupby(["method","seed"]).mean().round(5))
    print(pd.DataFrame(geo).groupby("method").mean().round(5))


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
