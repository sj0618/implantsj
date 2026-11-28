"""Predict a Track B manufacturer, then route its embedding to that manufacturer's products."""
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F

from finetune_trackb_covariance_supcon import Embedding, OUT as RUN, SEEDS, START, prepare_inputs
from trackb_predicted_tokens import SOURCE, load_model

OUT = SOURCE.parent / "trackb_hierarchical_products_20261125"


def product_scores(z, maker_centers, product_centers, owners, scales=None):
    # Each product is a prototype in its manufacturer's local coordinates.
    center = maker_centers[owners] + product_centers
    if scales is None:
        return -torch.cdist(z, center).square()
    delta = (z[:,None,:] - center[None,:,:]) * scales[owners]
    return -delta.square().sum(-1)


def route(z, centers, offsets, owners, scales=None):
    maker = torch.cdist(z, centers).argmin(1)
    scores = product_scores(z, centers, offsets, owners, scales)
    candidates = owners[None,:] == maker[:,None]
    chosen = scores.masked_fill(~candidates, -torch.inf).argmax(1)
    return maker, torch.where(candidates.any(1), chosen, -1), scores


def fit_stage(z, train, maker_y, product_y, owners, maker_count):
    centers = torch.stack([z[train[maker_y[train]==i]].mean(0) for i in range(maker_count)])
    labeled = train[product_y[train]>=0]
    means = torch.stack([z[labeled[product_y[labeled]==j]].mean(0) for j in range(len(owners))])
    initial = means-centers[owners]
    offsets = nn.Parameter(initial.clone())
    log_scales = nn.Parameter(torch.zeros_like(centers))
    has_competition = torch.bincount(owners, minlength=maker_count)>1
    active = labeled[has_competition[maker_y[labeled]]]
    if len(active):
        ys = product_y[active]
        weight = torch.bincount(ys, minlength=len(owners)).clamp_min(1).float().reciprocal()
        same_maker = owners[None,:]==maker_y[active,None]
        opt=torch.optim.Adam([offsets,log_scales],lr=.001)
        for _ in range(100):
            logits=product_scores(z[active],centers,offsets,owners,log_scales.exp())/.1
            loss=F.cross_entropy(logits.masked_fill(~same_maker,-torch.inf),ys,weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return centers,initial,offsets.detach(),log_scales.detach().exp()


def get_encoder(source, ckpt):
    e=Embedding(source.vit)
    e.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True)["weights"])
    return e.to(next(source.parameters()).device).eval()


def name_lookup(names, ix):
    return [names[i] if i >= 0 else "unregistered" for i in ix]


def run():
    OUT.mkdir(exist_ok=True)
    rows=pd.read_csv(SOURCE/"split.csv",keep_default_na=False)
    tr,te=(np.flatnonzero(rows.split==s) for s in ("train","test"))
    makers=sorted(set(rows.label.iloc[tr]))
    products=sorted(set(rows["product"].iloc[tr])-{""})
    labeled=rows.iloc[tr].query("product!=''")[["product","label"]].drop_duplicates().set_index("product")
    assert labeled.index.is_unique
    owners=torch.tensor([makers.index(labeled.loc[p,"label"]) for p in products])
    mids=torch.tensor([makers.index(m) for m in rows.label])
    pids=torch.tensor([products.index(p) if p in products else -1 for p in rows["product"]])
    assert set(rows["product"].iloc[te]) <= set(products)|{""}
    majority=torch.full((len(makers),),-1)
    for m in owners.unique():
        registered=tr[(mids[tr]==m) & (pids[tr]>=0)]
        majority[m]=torch.bincount(pids[registered],minlength=len(products)).argmax()
    known=te[pids[te]>=0]
    multiple=(torch.bincount(owners,minlength=len(makers))[mids[known]]>=2).numpy()
    assert set(rows.component[tr]).isdisjoint(rows.component[te])
    source=load_model(START)
    device=next(source.parameters()).device
    images,tokens=prepare_inputs(source,rows.path,device)
    table=rows.iloc[known][["path","component","label","product"]].copy()
    stats=[]
    trio_stats=[]
    trio_makers=[makers.index(m) for m in ("bego","bicon","straumann")]
    trio_test=te[rows.dataset.iloc[te].isin(["FULL_Bego_Bicon_ITI_3label","Dental Implants 2.0.v3i.yolov8"]).to_numpy()]
    trio_table=rows.iloc[trio_test][["path","label","component"]].copy()
    for seed in SEEDS:
        for mode in ("supcon","cov_supcon"):
            tag=f"{mode}_{seed}"
            ckpt=RUN/f"{tag}.pt"
            encoder=get_encoder(source,ckpt)
            with torch.no_grad():
                z=torch.cat([encoder(images[ix].to(device),tokens[ix].to(device)).cpu()
                             for ix in np.array_split(np.arange(len(rows)),int(np.ceil(len(rows)/48)))])
            centers,initial,offsets,scales=fit_stage(z,tr,mids,pids,owners,len(makers))
            maker,which,scores=route(z[known],centers,offsets,owners,scales)
            # Stage 1 must match the separately run manufacturer evaluation on every test file.
            all_makers=torch.cdist(z[te],centers).argmin(1).tolist()
            earlier=pd.read_csv(RUN/"predictions.csv")
            assert list(earlier[tag])==name_lookup(makers,all_makers) and list(rows.iloc[te].path)==list(earlier.path)
            for candidates in (list(range(len(makers))),trio_makers):
                cids=torch.tensor(candidates)
                g=cids[torch.cdist(z[trio_test],centers[cids]).argmin(1)].numpy()
                truth=mids[trio_test].numpy()
                trio_stats.append(dict(mode=mode,seed=seed,candidates=len(cids),images=len(g),
                                       accuracy=np.mean(g==truth),macro_f1=f1_score(truth,g,labels=trio_makers,
                                       average="macro",zero_division=0)))
                trio_table[f"{tag}_{len(cids)}"]=name_lookup(makers,g)
            oracle=scores.masked_fill(owners[None,:]!=mids[known,None],-torch.inf).argmax(1)
            base=route(z[known],centers,initial,owners)[1]
            flat=product_scores(z[known],centers,initial,owners).argmax(1)
            table[tag+"_maker"]=name_lookup(makers,maker.tolist())
            for label,yp in (("flat_centers",flat),("routed_majority",majority[maker]),("true_maker_majority",majority[mids[known]]),("routed_centers",base),("routed_learned",which),("true_maker_learned",oracle)):
                guesses=name_lookup(products,yp.tolist())
                table[tag+"_"+label]=guesses
                for subset,mask in (("all",np.ones(len(known),bool)),("multiple_choices",multiple),("osstem",table.label.to_numpy()=="osstem")):
                    truth=table["product"].to_numpy()[mask]
                    g=np.array(guesses)[mask]
                    stats.append(dict(mode=mode,seed=seed,method=label,subset=subset,n=len(g),
                                      correct=int(np.sum(truth==g)),accuracy=np.mean(truth==g),
                                      macro_f1=f1_score(truth,g,labels=np.unique(truth),average="macro",zero_division=0)))
            torch.save(dict(encoder=str(ckpt),makers=makers,products=products,owners=owners,
                            maker_centers=centers,product_offsets=offsets,scales=scales), OUT/f"{tag}.pt")
            print("product stage", tag, flush=True)
            pd.DataFrame(stats).to_csv(OUT/"metrics.csv",index=False)
            table.to_csv(OUT/"predictions.csv",index=False)
            pd.DataFrame(trio_stats).to_csv(OUT/"trio_metrics.csv",index=False)
            trio_table.to_csv(OUT/"trio_predictions.csv",index=False)


def predict(path, checkpoint):
    stage=torch.load(checkpoint, map_location="cpu",weights_only=True)
    source=load_model(START)
    device=next(source.parameters()).device
    x,t=prepare_inputs(source,pd.Series([path]),device)
    encoder=get_encoder(source,stage["encoder"])
    with torch.inference_mode():
        z=encoder(x.to(device),t.to(device)).cpu()
        m,p,_=route(z,stage["maker_centers"],stage["product_offsets"],stage["owners"],stage["scales"])
    print(stage["makers"][m.item()],name_lookup(stage["products"],p.tolist())[0])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--image")
    parser.add_argument("--checkpoint")
    args=parser.parse_args()
    torch.set_num_threads(3)
    if args.image:
        if not args.checkpoint:
            parser.error("--checkpoint required for prediction")
        predict(args.image,args.checkpoint)
    else:
        run()
