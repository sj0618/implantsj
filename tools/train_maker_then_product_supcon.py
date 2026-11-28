"""Reverse the two SupCon stages with the previous initialization, batches and test draws."""
import argparse

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F
from sklearn.metrics import f1_score

from train_product_then_maker_supcon import (
    AI_START, DRAWS, Embedding, ImageEncoder, MAKER, NEW, OUT as FORWARD,
    REPO, SEEDS, embed, groups, initial_whitening, load_data, supcon,
)

OUT = REPO / "outputs/maker_then_product_supcon_20261127"


def run(dataset):
    folder = OUT / dataset
    folder.mkdir(parents=True, exist_ok=True)
    track = dataset == "trackb"
    if track:
        from ensemble_manufacturer_product_vit import product_vit, OUT as TRACK_START
        from trackb_predicted_tokens import SOURCE, read_views, tensor
        rows = pd.read_csv(SOURCE/"split.csv",keep_default_na=False).query("product!=''")
        tr,te = (rows[rows.split==s] for s in ["train","test"])
        assert set(tr.component).isdisjoint(te.component) and set(tr.digest).isdisjoint(te.digest)
        y,ty = tr["product"].to_numpy(),te["product"].to_numpy()
        old = labels = sorted(set(y))
        owner = tr[["product","label"]].drop_duplicates().set_index("product").label.to_dict()
        dummy = product_vit(len(labels),False)
        x,q = tensor(read_views(tr.path),dummy),tensor(read_views(te.path),dummy)
        del dummy
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        steps,k,batch,lr1,lr2,wd1 = 26,3,24,1e-5,1e-5,.001
    else:
        (a,y),(b,ty) = load_data()
        old = sorted(set(y)-NEW)
        labels = old+sorted(NEW)
        owner = MAKER
        scale = np.median(np.linalg.norm(a[np.isin(y,old)],axis=1))
        x,q = torch.from_numpy(a/scale),torch.from_numpy(b/scale)
        dev = "cpu"
        steps,k,batch,lr1,lr2,wd1 = 200,4,2048,.002,.0005,.01
    known = np.flatnonzero(np.isin(y,old))
    idx = torch.tensor([labels.index(i) for i in y])
    truth = np.array([labels.index(i) for i in ty])
    active = np.unique(truth)
    makers,owners = np.unique([owner[c] for c in labels],return_inverse=True)
    brands = torch.tensor(owners)[idx]
    base_ids = [np.flatnonzero(y==c) for c in old]
    extra = [np.flatnonzero(y==c) for c in labels[len(old):]]
    rng = np.random.default_rng(20261123)
    draws = [base_ids+[rng.choice(ix,5,replace=False) for ix in extra] for _ in range(DRAWS if extra else 1)]
    rows,log = [],[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        if track:
            vit = product_vit(len(labels),False)
            vit.reset_classifier(0)
            ck = torch.load(TRACK_START/f"product_{seed}.pt",map_location="cpu",weights_only=True)
            assert ck["products"]==labels
            vit.load_state_dict({k:v for k,v in ck["weights"].items() if not k.startswith("head.")})
            model = ImageEncoder(vit).to(dev)
        else:
            model = Embedding(x.shape[1]).to(dev)
        start = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        ref = embed(model,x,dev,batch)
        white = initial_whitening(ref[known],owners[idx[known].numpy()]).to(dev)
        batches = [[known[g] for g in groups(idx[known].numpy(),s,steps,k,track)] for s in [seed,seed+1000]]
        for method in ["standard_euclidean","standard_mahalanobis","shared_euclidean","shared_mahalanobis"]:
            model.load_state_dict(start)
            shared = method.startswith("shared")
            maha = method.endswith("mahalanobis")
            if not track and method == "standard_euclidean":
                model.load_state_dict(torch.load(AI_START/f"maker_stage1_{seed}.pt",weights_only=True))
            else:
                model.train()
                opt = torch.optim.AdamW(model.parameters(),lr=lr1,weight_decay=wd1)
                for ids in batches[0]:
                    z = model(x[ids].to(dev))
                    brand = brands[ids].to(dev)
                    if shared:
                        r = ref[ids].to(dev)
                        membership = F.one_hot(brand,len(makers)).float()
                        delta = (membership.T@(z-r))/membership.sum(0).clamp_min(1)[:,None]
                        z = F.normalize(r + delta[brand], dim=1)
                    loss = supcon(z,brand,white if maha else None)
                    opt.zero_grad(); loss.backward(); opt.step()
                log.append(dict(seed=seed,method=method,stage=1,last_loss=loss.item()))
            stage1 = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            for maha_product in ([False,True] if method=="standard_euclidean" else [False]):
                name = "mahalanobis_in_second" if maha_product else method
                model.load_state_dict(stage1)
                w2 = initial_whitening(embed(model,x[known],dev,batch),idx[known].numpy()).to(dev) if maha_product else None
                opt = torch.optim.AdamW(model.parameters(),lr=lr2,weight_decay=.001)
                model.train()
                for ids in batches[1]:
                    loss = supcon(model(x[ids].to(dev)),idx[ids].to(dev),w2)
                    opt.zero_grad(); loss.backward(); opt.step()
                assert torch.isfinite(loss) and any(not torch.equal(v.detach().cpu(),stage1[k]) for k,v in model.named_parameters())
                log.append(dict(seed=seed,method=name,stage=2,last_loss=loss.item()))
                torch.save(model.state_dict(),folder/f"{name}_{seed}.pt")
                z,query = embed(model,x,dev,batch).numpy(),embed(model,q,dev,batch).numpy()
                for draw,reg in enumerate(draws):
                    centers = np.stack([z[ix].mean(0) for ix in reg])
                    pred = (2*query@centers.T-(centers**2).sum(1)).argmax(1)
                    fs = f1_score(truth,pred,labels=active,average=None,zero_division=0)
                    row = dict(method=name,seed=seed,draw=draw,f1=fs.mean(),accuracy=(truth==pred).mean())
                    if extra:
                        row.update(old_f1=fs[active<len(old)].mean(),new_f1=fs[active>=len(old)].mean())
                    rows.append(row)
                print(dataset,seed,name,flush=True)
        pd.DataFrame(rows).to_csv(folder/"scores.csv",index=False)
        pd.DataFrame(log).to_csv(folder/"training.csv",index=False)
    scores=pd.DataFrame(rows)
    assert len(scores)==len(SEEDS)*5*len(draws) and scores.notna().all().all()
    scores.groupby(["method","seed"]).mean().drop(columns="draw").to_csv(folder/"by_seed.csv")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=["trackb","aihub"])
    args=parser.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(2):
        run(args.dataset)
