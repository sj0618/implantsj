"""Compare product/manufacturer SupCon order, a frozen embedding stack and continued training."""
from copy import deepcopy
import json

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from train_aihub_hierarchical_supcon import MAKER, distances, evaluate, SHOTS, DRAWS, STEPS
from train_cov_regularized_embedding import Embedding, load_data, NEW, SEEDS, REPO

OUT = REPO / "outputs/aihub_two_stage_supcon_20261127"


def batches(pool, seed):
    rng = np.random.default_rng(seed)
    return [np.concatenate([rng.choice(p, 4, replace=False) for p in pool]) for _ in range(STEPS)]


def fit(model, x, indices, targets):
    positive = torch.from_numpy(targets[:, None] == targets)
    diag = torch.eye(len(targets), dtype=torch.bool)
    positive &= ~diag
    weights = positive / positive.sum(1, keepdim=True)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    model.train()
    for idx in indices:
        z = model(x[idx])
        logits = z @ z.T / .1
        loss = (logits.masked_fill(diag, -torch.inf).logsumexp(1) - (logits*weights).sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def main():
    OUT.mkdir(exist_ok=True)
    (x,y),(q,truth) = load_data()
    old = sorted(set(y)-NEW)
    labels = old + sorted(NEW)
    assert set(labels) == set(truth) == set(MAKER)
    keep = np.isin(y, old)
    scale = float(np.median(np.linalg.norm(x[keep], axis=1)))
    x,q = torch.from_numpy(x/scale),torch.from_numpy(q/scale)
    pool = [np.flatnonzero(y==c) for c in old]
    targets = {"product":np.repeat(old,4), "maker":np.repeat([MAKER[c] for c in old],4)}
    rng = np.random.default_rng(20261123)
    support = [np.flatnonzero(y==c) for c in sorted(NEW)]
    draws = [np.stack([rng.choice(ix, SHOTS, replace=False) for ix in support]) for _ in range(DRAWS)]
    scores, geometry = [], []
    for seed in SEEDS:
        indices = [batches(pool,seed), batches(pool,seed+1000)]
        for first in ["product","maker"]:
            torch.manual_seed(seed)
            initial = fit(Embedding(x.shape[1]),x,indices[0],targets[first])
            with torch.no_grad():
                z, zq = initial(x), initial(q)
            first_name = f"{first}_stage1"
            torch.save(initial.state_dict(),OUT/f"{first_name}_{seed}.pt")
            scores.extend(evaluate(z.numpy(),zq.numpy(),y,truth,labels,old,draws,first_name,seed))
            seconds = ["maker","product"] if first == "product" else ["product"]
            for second in seconds:
                for mode in ["stack","continue"]:
                    torch.manual_seed(seed+1000)
                    if mode == "stack":
                        model = Embedding(x.shape[1])
                        tx, tq = z, zq
                    else:
                        model = deepcopy(initial)
                        tx, tq = x, q
                    name = f"{mode}_{first}_{second}"
                    fit(model,tx,indices[1],targets[second])
                    torch.save(model.state_dict(),OUT/f"{name}_{seed}.pt")
                    with torch.no_grad():
                        end, query = model(tx).numpy(), model(tq).numpy()
                    scores.extend(evaluate(end,query,y,truth,labels,old,draws,name,seed))
                    geometry.append(dict(method=name,seed=seed,**distances(query,truth,labels)))
    df = pd.DataFrame(scores)
    df.to_csv(OUT/"scores.csv", index=False)
    metrics = ["f1","old_f1","new_f1","maker_f1","sibling_error","cross_maker_error"]
    assert len(df) == len(SEEDS)*8*DRAWS and not df[metrics].isna().any().any()
    summary = df.groupby(["method","seed"])[metrics].mean().mul(100)
    summary.to_csv(OUT/"by_seed.csv")
    summary.groupby("method").mean().to_csv(OUT/"summary.csv")
    pd.DataFrame(geometry).to_csv(OUT/"distances.csv", index=False)
    setup = dict(input="AI-Hub closed27 ViT logits", scale=scale, old=old, new=sorted(NEW),
                 n_train_old=int(keep.sum()), n_test=len(q), n_old_test=int(np.isin(truth, old).sum()),
                 seeds=SEEDS, steps_per_stage=STEPS, draws=DRAWS, shots=SHOTS, temperature=.1,
                 optimizer="AdamW", lr=.002, batch="4 samples per known product", makers=MAKER,
                 stack="freeze stage 1; train a residual head on its normalized embeddings",
                 continued_training="update the same head; reset optimizer between stages",
                 classifier="nearest Euclidean product centroid; derive maker from predicted product")
    (OUT/"setup.json").write_text(json.dumps(setup,indent=2))
    print(summary.groupby("method").mean().round(3).to_string(),flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
