"""Test a low-rank bilinear embedding against a matched additive head on Track B."""
import json
import math

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from train_interval_scales import CACHE, DRAWS, ROOT, SEEDS, evaluate, group_pools, sample

OUT = ROOT / 'outputs' / 'feature_interactions_20261123'
STEPS = 200
RANK = 64
MARGIN = 0.2


class PairHead(nn.Module):
    def __init__(self, dim, multiply):
        super().__init__()
        self.left = nn.Linear(dim, RANK, bias=False)
        self.right = nn.Linear(dim, RANK, bias=False)
        self.out = nn.Linear(RANK, dim, bias=False)
        nn.init.zeros_(self.out.weight)
        self.multiply = multiply

    def forward(self, x):
        # Unit input has coordinate RMS 1/sqrt(dim). Normalize branch magnitudes.
        scaled = x * math.sqrt(x.shape[-1])
        left = F.layer_norm(self.left(scaled), (RANK,))
        right = F.layer_norm(self.right(scaled), (RANK,))
        pair = left * right if self.multiply else (left + right) / math.sqrt(2)
        return F.normalize(scaled + self.out(pair), dim=-1)


def train(x, y, groups, train_ids, old, seed, multiply):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PairHead(x.shape[1], multiply)
    centers = nn.Parameter(F.normalize(torch.randn(len(old), x.shape[1]), dim=1))
    opt = torch.optim.AdamW([*model.parameters(), centers], lr=.001)
    pools = group_pools(y,groups,train_ids)
    for step in range(STEPS):
        # Equal product weights; rare classes sample groups with replacement.
        classes = rng.choice(len(old), 12, replace=False)
        ids = []
        for c in classes:
            pool = pools[old[c]]
            chosen = rng.choice(len(pool), 6, replace=len(pool)<6)
            ids.extend(rng.choice(pool[i]) for i in chosen)
        target = torch.from_numpy(classes).repeat_interleave(6)
        z = model(x[ids])
        logits = (z @ F.normalize(centers,dim=1).T).clamp(-1+1e-6, 1-1e-6)
        pos = logits.gather(1, target[:,None])
        margin_pos = pos * math.cos(MARGIN) - (1-pos.square()).sqrt() * math.sin(MARGIN)
        # Standard monotonic ArcFace fallback close to pi.
        margin_pos = torch.where(pos > -math.cos(MARGIN), margin_pos, pos - MARGIN*math.sin(MARGIN))
        loss = F.cross_entropy(24 * logits.scatter(1, target[:,None], margin_pos), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    return model.eval()


def run(split):
    with np.load(CACHE/f'emb_split{split}_ep5.npz') as data:
        raw,y,groups,role = (data[k] for k in ('x','y','group','role'))
    x = F.normalize(torch.from_numpy(raw),dim=1)
    tr = np.flatnonzero(role=='seen_train')
    ga = np.flatnonzero(role=='unseen_gallery')
    eligible = (role=='seen_test') | (role=='unseen_query')
    query = np.flatnonzero(eligible & ~np.isin(groups, np.unique(groups[np.r_[tr,ga]])))
    old = sorted(set(y[tr]))
    gallery = group_pools(y,groups,ga)
    new = sorted(c for c in set(y[query]) & set(gallery) if len(gallery[c])>=5)
    assert len(new)==15 and len(old)==27 and set(new).isdisjoint(old)
    assert set(groups[query]).isdisjoint(groups[np.r_[tr,ga]])
    rng = np.random.default_rng(9200+split)
    draws = [sample(gallery,new,5,rng) for _ in range(DRAWS)]
    def measure(z, name, seed):
        assert torch.isfinite(z).all()
        return evaluate(z.numpy(),y,old,new,tr,query,draws,name,seed,split,cosine=True)
    rows = measure(x,'frozen_cosine',-1)
    for seed in SEEDS:
        for name in ['add','multiply']:
            model = train(x,y,groups,tr,old,seed,name=='multiply')
            with torch.no_grad():
                rows.extend(measure(model(x),name,seed))
            torch.save(model.state_dict(),OUT/f'split{split}_{name}_{seed}.pt')
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows = []
    for split in range(5):
        rows.extend(run(split))
        print('completed',split,flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'scores.csv',index=False)
    by_split = df.groupby(['joint','method','split'])[['new_f1','new_acc','old_f1']].mean()
    by_split.to_csv(OUT/'by_split.csv')
    (OUT/'settings.json').write_text(json.dumps(dict(backbone='ViT-S/16 ep5',seeds=SEEDS,
        rank=RANK,margin=MARGIN,steps=STEPS,draws=DRAWS),indent=2))
    print(by_split.groupby(['joint','method']).mean())


if __name__ == '__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
