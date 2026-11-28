"""Score registered Track B products with independent product and manufacturer ViTs."""
import argparse

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F

from trackb_hierarchical_products import OUT as STAGES, get_encoder
from finetune_trackb_covariance_supcon import SOURCE, START, SEEDS, TEMP, prepare_inputs
from trackb_predicted_tokens import MODELS, load_model, read_views, tensor

OUT = SOURCE.parent / "trackb_two_vit_ensemble_20261125"
EPOCHS = 15


def product_vit(n, pretrained):
    return timm.create_model(MODELS["ViT"], pretrained=pretrained, num_classes=n, img_size=128)


def fit_product(x, y, names, seed, device):
    torch.manual_seed(seed)
    model = product_vit(len(names), True).to(device).train()
    opt = torch.optim.AdamW([{"params":[p for n,p in model.named_parameters() if not n.startswith("head.")],"lr":2e-5},
                             {"params":model.head.parameters(),"lr":1e-3}], weight_decay=.01)
    weights = torch.bincount(y).float().rsqrt().to(device)
    rng = np.random.default_rng(seed)
    initial_patch = model.patch_embed.proj.weight.detach().cpu().clone()
    for _ in range(EPOCHS):
        for ids in np.array_split(rng.permutation(len(y)),int(np.ceil(len(y)/24))):
            loss=F.cross_entropy(model(x[ids].to(device)),y[ids].to(device),weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    assert not torch.equal(initial_patch,model.patch_embed.proj.weight.detach().cpu())
    torch.save(dict(products=names, weights={k:v.cpu() for k,v in model.state_dict().items()}),OUT/f"product_{seed}.pt")
    return model.eval()


@torch.inference_mode()
def maker_logits(source, stage, x, tokens):
    encoder=get_encoder(source,stage["encoder"])
    device=next(source.parameters()).device
    z=torch.cat([encoder(images.to(device),parts.to(device)).cpu()
                 for images,parts in zip(x.split(24),tokens.split(24))])
    return -torch.cdist(z,stage["maker_centers"]).square()/(2*TEMP)


def methods(p,m,owners):
    per_product=m[:,owners]
    gate=m.argmax(1)[:,None]==owners
    known_gate=per_product==per_product.max(1,keepdim=True).values
    return {"product_only":p.argmax(1),
            "hard_42":torch.where(gate.any(1),p.masked_fill(~gate,-torch.inf).argmax(1),-1),
            "hard_registered":p.masked_fill(~known_gate,-torch.inf).argmax(1),
            "soft_ensemble":(p.log_softmax(1)+m.log_softmax(1)[:,owners]).argmax(1)}


def run():
    OUT.mkdir(exist_ok=True)
    rows=pd.read_csv(SOURCE/"split.csv",keep_default_na=False)
    assert set(rows.query("split=='train'").component).isdisjoint(rows.query("split=='test'").component)
    assert rows.groupby("digest").split.nunique().max()==1
    tr=rows.query("split=='train' and product!=''").reset_index(drop=True)
    te=rows.query("split=='test' and product!=''").reset_index(drop=True)
    names=sorted(tr["product"].unique())
    y=torch.tensor([names.index(p) for p in tr["product"]])
    assert set(te["product"])<=set(names)
    source=load_model(START)
    device=next(source.parameters()).device
    xtr=tensor(read_views(tr.path),source.vit)
    xt,tokens=prepare_inputs(source,te.path,device)
    result=te[["path","component","product","label"]].copy()
    stats=[]
    for seed in SEEDS:
        model=fit_product(xtr,y,names,seed,device)
        with torch.inference_mode():
            p=torch.cat([model(x.to(device)).cpu() for x in xt.split(24)])
        del model
        for loss in ("supcon","cov_supcon"):
            stage=torch.load(STAGES/f"{loss}_{seed}.pt",map_location="cpu",weights_only=True)
            assert names==stage["products"]
            m=maker_logits(source,stage,xt,tokens)
            for method,idx in methods(p,m,stage["owners"]).items():
                pred=np.array([names[j] if j>=0 else "unregistered" for j in idx.tolist()])
                result[f"{loss}_{seed}_{method}"]=pred
                for subset,mask in (("all",np.ones(len(te),bool)),("osstem",te.label.eq("osstem").to_numpy())):
                    truth=te["product"].to_numpy()[mask]
                    stats.append(dict(seed=seed,maker=loss,method=method,subset=subset,n=len(truth),
                                      correct=int((truth==pred[mask]).sum()),accuracy=np.mean(truth==pred[mask]),
                                      macro_f1=f1_score(truth,pred[mask],labels=np.unique(truth),average="macro",zero_division=0)))
        result.to_csv(OUT/"predictions.csv",index=False)
        pd.DataFrame(stats).to_csv(OUT/"metrics.csv",index=False)
        print("finished seed",seed,flush=True)


def predict(image, seed, maker):
    source=load_model(START)
    device=next(source.parameters()).device
    stage=torch.load(STAGES/f"{maker}_{seed}.pt",map_location="cpu",weights_only=True)
    ck=torch.load(OUT/f"product_{seed}.pt",map_location="cpu",weights_only=True)
    assert stage["products"]==ck["products"]
    model=product_vit(len(ck["products"]),False).eval().to(device)
    model.load_state_dict(ck["weights"])
    x,tokens=prepare_inputs(source,pd.Series([image]),device)
    with torch.inference_mode():
        p=model(x.to(device)).cpu()
        m=maker_logits(source,stage,x,tokens)
        idx=methods(p,m,stage["owners"])["soft_ensemble"].item()
    print(stage["makers"][stage["owners"][idx]],stage["products"][idx])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--image")
    parser.add_argument("--seed",type=int,default=12,choices=SEEDS)
    parser.add_argument("--maker",choices=["supcon","cov_supcon"],default="cov_supcon")
    args=parser.parse_args()
    torch.set_num_threads(3)
    if args.image:
        predict(args.image,args.seed,args.maker)
    else:
        run()
