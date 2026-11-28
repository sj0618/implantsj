"""Paired frozen-embedding SupCon pilot on the existing Track B manufacturer split."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import OAS
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F

from trackb_predicted_tokens import SOURCE, load_model, read_views

OUT = SOURCE.parent / "trackb_covariance_supcon_20261125"


def extract(rows):
    model = load_model(SOURCE.parent / "trackb_predicted_tokens_long_20261124/manufacturer.pt")
    embeddings = []
    def collect(module, args):
        embeddings.append(args[0].cpu())
    handle = model.classifier.register_forward_pre_hook(collect)
    with torch.inference_mode():
        for start in range(0,len(rows),48):
            model(read_views(rows.path.iloc[start:start+48]))
    handle.remove()
    return F.normalize(torch.cat(embeddings), dim=1)


def main():
    OUT.mkdir(exist_ok=True)
    rows = pd.read_csv(SOURCE / "split.csv")
    tr, te = (np.flatnonzero(rows.split==tag) for tag in ("train","test"))
    assert set(rows.component[tr]).isdisjoint(rows.component[te])
    labels, y = np.unique(rows.label, return_inverse=True)
    x = extract(rows)
    pools = [tr[y[tr]==i] for i in range(len(labels))]
    centers = torch.stack([x[ix].mean(0) for ix in pools])
    residual = x[tr] - centers[y[tr]]
    cov = OAS(assume_centered=True).fit(residual.numpy()).covariance_
    eig, vec = np.linalg.eigh(cov.astype(np.float64))
    white = torch.tensor((vec/np.sqrt(eig))@vec.T,dtype=torch.float32)
    # Match average squared pair distance on training images to isolate directional effects.
    centered = x[tr] - x[tr].mean(0)
    white *= centered.norm() / (centered@white).norm()
    records = []
    pred = rows.iloc[te][["path","label"]].copy()

    def evaluate(z, name, seed):
        centers = torch.stack([z[ix].mean(0) for ix in pools])
        for metric in ("euclidean","mahalanobis"):
            a,b = z[te],centers
            if metric=="mahalanobis":
                a,b = a@white,b@white
            guess = torch.cdist(a,b).argmin(1).numpy()
            pred[f"{name}_{seed}_{metric}"] = labels[guess]
            records.append(dict(loss=name,seed=seed,metric=metric,accuracy=np.mean(guess==y[te]),
                                macro_f1=f1_score(y[te],guess,labels=np.unique(y[te]),average="macro",zero_division=0)))

    evaluate(x, "no_training", 0)
    for seed in (12,24,36):
        for name in ("euclidean","mahalanobis"):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            head = nn.Sequential(nn.Linear(x.shape[1],96),nn.GELU(),nn.Linear(96,x.shape[1]))
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            opt=torch.optim.AdamW(head.parameters(),lr=0.0003,weight_decay=.001)
            for _ in range(200):
                ids=np.concatenate([rng.choice(pools[i],3,replace=False) for i in rng.choice(len(labels),16,replace=False)])
                z=F.normalize(x[ids]+head(x[ids]), dim=1)
                u=z@white if name=="mahalanobis" else z
                eye=torch.eye(len(ids),dtype=torch.bool)
                positives=torch.from_numpy(y[ids,None]==y[ids][None,:]) & ~eye
                logp=(-torch.cdist(u,u).square()/(2*.1)).masked_fill(eye,-torch.inf).log_softmax(1)
                loss=-logp[positives].mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                evaluate(F.normalize(x+head(x),dim=1),name,seed)
    pred.to_csv(OUT/"predictions.csv",index=False)
    metrics=pd.DataFrame(records)
    metrics.to_csv(OUT/"metrics.csv",index=False)
    print(metrics.groupby(["loss","metric"])[["accuracy","macro_f1"]].mean().to_string())


if __name__=="__main__":
    torch.set_num_threads(2)
    main()
