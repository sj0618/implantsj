"""Paired product and maker distance comparison for the rigid-translation experiment."""
import json

import numpy as np
import pandas as pd
import torch
from scipy.linalg import solve_triangular
from sklearn.covariance import OAS
from threadpoolctl import threadpool_limits

from eval_aihub_maker_translation import ALPHAS, CHECKPOINT, OUT as PREVIOUS, encode, nearest
from train_aihub_hierarchical_supcon import DRAWS, MAKER, SHOTS
from train_cov_regularized_embedding import load_data, NEW, REPO, SEEDS

OUT = REPO / "outputs/aihub_translation_mahalanobis_20261127"


def whitening(z, groups):
    residuals = z.astype(np.float64)
    for label in np.unique(groups):
        mask = groups == label
        residuals[mask] -= residuals[mask].mean(axis=0)
    fit = OAS(assume_centered=True).fit(residuals)
    lower = np.linalg.cholesky(fit.covariance_)
    transform = solve_triangular(lower, np.eye(len(lower)), lower=True).T
    assert np.allclose(transform @ transform.T, fit.precision_)
    return transform, float(fit.shrinkage_)


def main():
    OUT.mkdir(exist_ok=True)
    (x,y),(q,truth) = load_data()
    old = sorted(set(y)-NEW)
    labels = old + sorted(NEW)
    target = np.array([labels.index(c) for c in truth])
    known = np.isin(y,old)
    old_makers = np.array([MAKER[c] for c in y[known]])
    makers, owners = np.unique([MAKER[c] for c in labels],return_inverse=True)
    membership = np.arange(len(makers))[:,None] == owners
    average = membership / membership.sum(1,keepdims=True)
    scale = json.loads((CHECKPOINT/"setup.json").read_text())["scale"]
    x,q = torch.from_numpy(x/scale), torch.from_numpy(q/scale)
    rng = np.random.default_rng(20261123)
    pool = [np.flatnonzero(y==c) for c in sorted(NEW)]
    draws = [np.stack([rng.choice(a,SHOTS,replace=False) for a in pool]) for _ in range(DRAWS)]
    rows, estimates = [], []
    for seed in SEEDS:
        zp,qp = encode(x,q,["product_stage1","stack_product_product"],seed)
        zm,qm = encode(x,q,["maker_stage1"],seed)
        wp,lp = whitening(zp[known], y[known])
        wm,lm = whitening(zm[known], old_makers)
        estimates.append(dict(seed=seed,product_oas=lp,maker_oas=lm))
        qp_white,qm_white = qp@wp,qm@wm
        base_p = np.stack([zp[y==c].mean(0) for c in old])
        base_m = np.stack([zm[y==c].mean(0) for c in old])
        for draw,ids in enumerate(draws):
            centers = np.concatenate([base_p,zp[ids].mean(1)])
            gate_centers = average @ np.concatenate([base_m,zm[ids].mean(1)])
            assignments = {"euclidean": nearest(qm,gate_centers),
                           "mahalanobis": nearest(qm_white,gate_centers@wm)}
            for product_metric, query, prototypes in [
                ("euclidean",qp,centers),("mahalanobis",qp_white,centers@wp)
            ]:
                maker_centers = average @ prototypes
                direction = maker_centers - maker_centers.mean(0)
                for alpha in ALPHAS:
                    offsets = alpha*direction
                    moved = prototypes + offsets[owners]
                    for gate_metric, assigned in assignments.items():
                        pred = nearest(query,prototypes) if alpha==0 else nearest(query+offsets[assigned],moved)
                        n = len(labels)
                        cm = np.bincount(n*target+pred,minlength=n*n).reshape(n,n)
                        f = 2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1)
                        rows.append(dict(seed=seed,draw=draw,spacing=1+alpha,gate=gate_metric,product=product_metric,
                                         accuracy=(pred==target).mean(),f1=f.mean(),old_f1=f[:len(old)].mean(),
                                         new_f1=f[len(old):].mean(),gate_accuracy=(assigned==owners[target]).mean()))
    df = pd.DataFrame(rows)
    keys = ['seed','draw','spacing']
    prev = pd.read_csv(PREVIOUS/'scores.csv').assign(spacing=lambda d:1+d.alpha)
    matched = df.query("gate=='euclidean' and product=='euclidean'").merge(prev,on=keys,validate='one_to_one')
    assert len(matched) == len(ALPHAS)*len(SEEDS)*DRAWS and np.allclose(matched.f1_x,matched.f1_y,rtol=0,atol=1e-12)
    assert len(df)==4*len(matched) and df.notna().all().all()
    df.to_csv(OUT/'scores.csv',index=False)
    metrics = ['accuracy','f1','old_f1','new_f1','gate_accuracy']
    groups = ['spacing','gate','product']
    per_seed = df.groupby(groups+['seed'])[metrics].mean().mul(100)
    per_seed.to_csv(OUT/'by_seed.csv')
    summary = per_seed.groupby(groups).mean()
    summary.to_csv(OUT/'summary.csv')
    pd.DataFrame(estimates).to_csv(OUT/'covariance_fit.csv',index=False)
    print(summary.round(3).to_string())


if __name__ == '__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
