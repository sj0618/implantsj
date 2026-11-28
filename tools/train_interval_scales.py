"""Learn positive piecewise-linear slopes on frozen, pretrained ViT-S features."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from seen_cov_transfer_local import means_and_residuals, oas_cov

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'outputs' / 'seen_cov_transfer_20261114'
OUT = ROOT / 'outputs' / 'interval_scales_20261123'
SEEDS = [12, 24, 36]
DRAWS = 30
STEPS = 180


class Scaler(nn.Module):
    def __init__(self, knots, piecewise):
        super().__init__()
        self.register_buffer('knots', torch.as_tensor(knots, dtype=torch.float32))
        self.log_scale = nn.Parameter(torch.zeros(3 if piecewise else 1, knots.shape[1]))

    def forward(self, x):
        slopes = self.log_scale.clamp(-2, 2).exp()
        result = slopes[0] * x
        if len(slopes) == 3:
            low, high = self.knots
            result = result + (slopes[1] - slopes[0]) * F.relu(x-low)
            result = result + (slopes[2] - slopes[1]) * F.relu(x-high)
        return result


def group_pools(labels, groups, indices):
    pools = {}
    for i in indices:
        pools.setdefault(labels[i], {}).setdefault(groups[i], []).append(i)
    return {c: list(group.values()) for c, group in pools.items()}


def sample(pools, classes, n, rng):
    return np.array([[rng.choice(pools[c][k]) for k in rng.choice(len(pools[c]), n, replace=False)]
                     for c in classes])


def fit(z, pools, knots, seed, piecewise):
    rng = np.random.default_rng(seed)
    labels = sorted(c for c in pools if len(pools[c]) >= 9)
    model = Scaler(knots, piecewise)
    optimizer = torch.optim.Adam([model.log_scale], lr=.015)
    for _ in range(STEPS):
        batch = rng.choice(labels, min(8, len(labels)), replace=False)
        ids = sample(pools, batch, 9, rng)
        emb = model(z[ids])
        centers = emb[:, :5].mean(1)
        queries = emb[:, 5:].flatten(0, 1)
        scores = -torch.cdist(queries, centers).square() / (z.shape[1] / 16)
        target = torch.arange(len(batch)).repeat_interleave(4)
        loss = F.cross_entropy(scores, target) + .025 * model.log_scale.square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


def evaluate(features, y, old, new, tr, query, supports, tag, seed, split, *, cosine=False):
    labels = old + new
    idx = {c:i for i,c in enumerate(labels)}
    true = np.array([idx[c] for c in y[query]])
    is_new = true >= len(old)
    old_centers = np.stack([features[tr[y[tr] == c]].mean(0) for c in old])
    q = features[query]
    records = []
    for draw, ids in enumerate(supports):
        centers = np.vstack([old_centers, features[ids].mean(1)])
        if cosine:
            # Callers supply unit query vectors. Normalize the class means as well.
            centers = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
            scores = q @ centers.T
        else:
            scores = 2*q@centers.T - np.square(centers).sum(1)
        for joint in (True, False):
            if joint:
                truth, pred = true, scores.argmax(1)
                selected = np.arange(len(old), len(labels))
            else:
                truth = true[is_new]-len(old)
                pred = scores[is_new,len(old):].argmax(1)
                selected = np.arange(len(new))
            k = len(labels) if joint else len(new)
            cm = np.bincount(k*truth+pred, minlength=k*k).reshape(k,k)
            total = cm.sum(1)
            f1 = 2*cm.diagonal()/np.maximum(total+cm.sum(0),1)
            rec = dict(split=split,seed=seed,draw=draw,method=tag,joint=joint,
                       new_f1=f1[selected].mean(),new_acc=cm.diagonal()[selected].sum()/total[selected].sum())
            if joint:
                has_query = total[:len(old)] > 0
                rec['old_f1'] = f1[:len(old)][has_query].mean()
            records.append(rec)
    return records


def run(split, epoch, output):
    d = np.load(CACHE/f'emb_split{split}_ep{epoch}.npz')
    x, y, g, r = (d[k] for k in ('x','y','group','role'))
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    tr = np.flatnonzero(r=='seen_train')
    ga = np.flatnonzero(r=='unseen_gallery')
    eligible = (r=='seen_test') | (r=='unseen_query')
    query = np.flatnonzero(eligible & ~np.isin(g, np.unique(g[np.r_[tr,ga]])))
    assert not set(g[query]) & set(g[np.r_[tr,ga]])
    old = sorted(set(y[tr]))
    gallery = group_pools(y,g,ga)
    new = sorted(c for c in set(y[query]) & set(gallery) if len(gallery[c])>=5)
    query = query[np.isin(y[query],old+new)]
    rng = np.random.default_rng(9200+split)
    supports = [sample(gallery,new,5,rng) for _ in range(DRAWS)]
    # Draw training support/query from distinct originals, including across labels.
    mixed = set(pd.DataFrame({'g':g[tr], 'y':y[tr]}).groupby('g').y.nunique().loc[lambda s:s>1].index)
    pools = group_pools(y,g,tr[~np.isin(g[tr],list(mixed))])
    _, resid = means_and_residuals(x[tr].astype(float),y[tr],old)
    vals, vecs = np.linalg.eigh(oas_cov(resid))
    mean = x[tr].mean(0)
    white = (vecs / np.sqrt(vals)).astype('float32')
    z = torch.from_numpy((x-mean)@white)
    knots = np.quantile(z[tr].numpy(), [.25,.75], axis=0).astype('float32')
    def score(data, method, seed=-1):
        return evaluate(data,y,old,new,tr,query,supports,method,seed,split)
    rows = score(x,'euclidean') + score(z.numpy(),'mahalanobis')
    for seed in SEEDS:
        for name, piecewise in [('axis_scale',False),('interval_scale',True)]:
            model = fit(z,pools,knots,seed,piecewise)
            with torch.no_grad():
                features = model(z).numpy()
            assert np.isfinite(features).all()
            rows += score(features,name,seed)
            np.savez_compressed(output/f'split{split}_{name}_{seed}.npz', mean=mean,white=white,
                                knots=knots,log_scale=model.log_scale.detach().numpy())
    print(f'finished split {split}',flush=True)
    return rows, dict(split=split,train=len(tr),seen=len(old),novel=len(new),test=len(query),
                      excluded_overlap=int(eligible.sum()-np.sum(eligible & ~np.isin(g,np.unique(g[np.r_[tr,ga]])))))


def main(epoch):
    output = OUT if epoch == 0 else OUT.with_name(f"{OUT.name}_ep{epoch}")
    output.mkdir(parents=True,exist_ok=True)
    records, details = [], []
    for split in range(5):
        rows, info = run(split, epoch, output)
        records.extend(rows)
        details.append(info)
    df = pd.DataFrame(records)
    assert np.isfinite(df[['new_f1','new_acc']]).all().all()
    df.to_csv(output/'scores.csv',index=False)
    summary = df.groupby(['joint','method','split'])[['new_f1','new_acc','old_f1']].mean()
    summary.to_csv(output/'by_split.csv')
    (output/'settings.json').write_text(json.dumps(dict(backbone_epoch=epoch, seeds=SEEDS, steps=STEPS, draws=DRAWS, splits=details),indent=2))
    print(summary.groupby(['joint','method']).mean().to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", type=int, choices=[0, 1, 5], default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main(args.epoch)
