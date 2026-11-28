"""Compare a covariance-regularized embedding with matched controls on saved AI-Hub ViT scores."""
from pathlib import Path
import json
import tarfile

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import OAS
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[1]
ARCHIVE = REPO.parent / 'archives/server_exports/07_download_1.tar'
OUT = REPO / 'outputs/cov_embedding_20261123'
NEW = set('sl ss3 rep lu 3i gs3 tsv xin scl co1 bio ank sim ati sv'.split())
SEEDS = (12, 24, 36)
STEPS = 200
DRAWS = 30


def load_data():
    frames = []
    with tarfile.open(ARCHIVE) as archive:
        for split in ('train', 'test'):
            members = [m for m in archive if '/new__' in m.name
                       and '__vit_full_closed27_open15_c001__' in m.name
                       and f'manifest_full42_{split}_head__logits.csv' in m.name]
            assert len(members) == 1
            frames.append(pd.read_csv(archive.extractfile(members[0])))
    train, test = frames
    assert all(f.sample_id.is_unique for f in frames)
    assert set(train.sample_id).isdisjoint(test.sample_id)
    cols = [c for c in train if c.startswith('logits_')]
    assert len(cols) == 27
    hashes = [pd.util.hash_pandas_object(df[cols], index=False) for df in frames]
    cleaned = [train.loc[~hashes[0].duplicated()], test.loc[~hashes[1].duplicated() & ~hashes[1].isin(hashes[0])]]
    arrays = []
    for df in cleaned:
        y = df.label.str.extract(r'\(([^()]*)\)\s*$')[0].replace({'it': 'in'})
        x = df[cols].to_numpy(dtype='float32')
        assert y.notna().all() and np.isfinite(x).all()
        arrays.append((x, y.to_numpy()))
    return arrays


class Embedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mapping = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, dim))
        nn.init.zeros_(self.mapping[-1].weight)
        nn.init.zeros_(self.mapping[-1].bias)

    def forward(self, x):
        return F.normalize(x + self.mapping(x), dim=-1)


def train_head(x, y, old, seed, weight):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Embedding(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    idx = {label: np.flatnonzero(y == label) for label in old}
    rows = []
    xt = torch.from_numpy(x)
    for step in range(STEPS):
        classes = rng.choice(old, 12, replace=False)
        ids = np.stack([rng.choice(idx[label], 12, replace=False) for label in classes])
        z = model(xt[ids])
        centers = F.normalize(z[:, :5].mean(1), dim=-1)
        scores = 16 * z[:, 5:].reshape(-1, x.shape[1]) @ centers.T
        cls = F.cross_entropy(scores, torch.arange(len(classes)).repeat_interleave(7))
        # Penalize within-product correlations, after removing each product mean.
        r = (z - z.mean(1, keepdim=True)).flatten(0, 1)
        r = F.normalize(r, dim=0, eps=1e-6)
        corr = r.T @ r
        penalty = (corr - torch.diag(corr.diag())).square().sum() / corr.shape[0]
        loss = cls + weight * penalty
        opt.zero_grad()
        loss.backward()
        opt.step()
        rows.append([step + 1, cls.item(), penalty.item()])
    model.eval()
    return model, rows


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def evaluate(x, y, q, truth, labels, support, method, seed, metric):
    nold = len(labels) - len(NEW)
    base = np.stack([x[y == c].mean(0) for c in labels[:nold]])
    true_idx = np.array([labels.index(v) for v in truth])
    records = []
    for draw, indices in enumerate(support):
        means = np.concatenate((base, x[indices].mean(1)))
        if metric == 'cosine':
            pred = (q @ unit(means).T).argmax(1)
        else:
            pred = (2 * q @ means.T - (means*means).sum(1)).argmax(1)
        k = len(labels)
        cm = np.bincount(k*true_idx + pred, minlength=k*k).reshape(k,k)
        tp = cm.diagonal()
        denom = cm.sum(0) + cm.sum(1)
        f1 = 2 * tp / np.maximum(denom, 1)
        pair = cm[labels.index('ex'),labels.index('in')] + cm[labels.index('in'),labels.index('ex')]
        records.append(dict(method=method,seed=seed,draw=draw,overall_f1=f1.mean(),
                            old_f1=f1[:nold].mean(),new_f1=f1[nold:].mean(),
                            old_acc=tp[:nold].sum()/cm[:nold].sum(),
                            new_acc=tp[nold:].sum()/cm[nold:].sum(), warantec_errors=pair))
    return records


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (x,y),(q,truth) = load_data()
    old = sorted(set(y)-NEW)
    labels = old + sorted(NEW)
    assert len(old)==26 and set(labels)==set(truth)==set(y)
    old_mask = np.isin(y,old)
    xold, yold = x[old_mask], y[old_mask]
    rng = np.random.default_rng(20261123)
    pool = [np.flatnonzero(y==c) for c in labels[len(old):]]
    draws = [np.stack([rng.choice(ids,5,replace=False) for ids in pool]) for _ in range(DRAWS)]
    results = evaluate(unit(x), y, unit(q), truth, labels, draws, 'cosine', -1, 'cosine')
    residuals = np.concatenate([xold[yold==c] - xold[yold==c].mean(0) for c in old])
    cov = OAS(assume_centered=True).fit(residuals).covariance_
    chol = np.linalg.cholesky(cov)
    white = np.linalg.inv(chol.T)
    results += evaluate(x@white, y, q@white, truth, labels, draws, 'mahalanobis', -1, 'euclidean')
    # A single scale preserves the raw unit directions at initialisation.
    scale = float(np.median(np.linalg.norm(xold, axis=1)))
    x, q = x/scale, q/scale
    log = []
    for seed in SEEDS:
        for name, weight in [('metric',0.),('metric_cov',0.25)]:
            model, trace = train_head(x[old_mask], yold, old, seed, weight)
            torch.save({'state_dict':model.state_dict(),'input_scale':scale,'dim':x.shape[1]}, OUT/f'{name}_{seed}.pt')
            with torch.no_grad():
                z = model(torch.from_numpy(x)).numpy()
                zq = model(torch.from_numpy(q)).numpy()
            results += evaluate(z,y,zq,truth,labels,draws,name,seed,'cosine')
            log.extend(dict(method=name,seed=seed,step=s,ce=a,cov_penalty=b) for s,a,b in trace)
    df = pd.DataFrame(results)
    df.to_csv(OUT/'scores.csv',index=False)
    pd.DataFrame(log).to_csv(OUT/'training.csv',index=False)
    (OUT/'setup.json').write_text(json.dumps(dict(old=old,new=sorted(NEW),train_old=int(old_mask.sum()),
        test=len(q),test_old=int(np.isin(truth,old).sum()),test_new=int(np.isin(truth,list(NEW)).sum()),
        seeds=SEEDS,steps=STEPS,draws=DRAWS,scale=scale),indent=2))
    print(df.groupby('method').mean(numeric_only=True).to_string(),flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
