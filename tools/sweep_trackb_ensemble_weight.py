"""Find all constant-prediction intervals for weighted manufacturer/product score fusion."""
import numpy as np
import pandas as pd
import torch

from ensemble_manufacturer_product_vit import OUT as TRAINED, SEEDS, SOURCE, STAGES, START, load_model, maker_logits, prepare_inputs, product_vit

OUT = SOURCE.parent / "trackb_ensemble_weight_20261127"


def scoring(y, guess, n):
    matrix=np.bincount(y*n+guess,minlength=n*n).reshape(n,n)
    supported=matrix.sum(1)>0
    return (2*matrix.diagonal()[supported]/(matrix.sum(1)+matrix.sum(0))[supported]).mean()


def boundaries(p, slopes):
    crossings={0.,1.}
    for a,b in zip(p,slopes):
        left,right=np.triu_indices(len(a),1)
        diff=b[left]-b[right]
        valid=diff!=0
        t=(a[right][valid]-a[left][valid])/diff[valid]
        for v in t[(t>0)&(t<1)]:
            scores=a+v*b
            # Only crossings on the upper envelope can change argmax.
            if np.count_nonzero(np.isclose(scores,scores.max(),rtol=0,atol=1e-10))>1:
                crossings.add(v)
    return crossings


def main():
    OUT.mkdir(exist_ok=True)
    test=pd.read_csv(SOURCE/"split.csv",keep_default_na=False).query("split=='test' and product!=''").reset_index(drop=True)
    old=pd.read_csv(TRAINED/"predictions.csv")
    assert test.path.equals(old.path)
    source=load_model(START)
    device=next(source.parameters()).device
    x,tokens=prepare_inputs(source,test.path,device)
    scores={}
    for seed in SEEDS:
        ck=torch.load(TRAINED/f"product_{seed}.pt",weights_only=True,map_location="cpu")
        names=ck["products"]
        y=np.array([names.index(t) for t in test["product"]])
        model=product_vit(len(names),False).to(device).eval()
        model.load_state_dict(ck["weights"])
        with torch.inference_mode():
            p=torch.cat([model(batch.to(device)).cpu() for batch in x.split(24)]).double().numpy()
        for mode in ["supcon","cov_supcon"]:
            stage=torch.load(STAGES/f"{mode}_{seed}.pt",weights_only=True,map_location="cpu")
            assert names==stage["products"]
            slope=maker_logits(source,stage,x,tokens)[:,stage["owners"]].double().numpy()
            for w,method in [(0,"product_only"),(1,"soft_ensemble")]:
                assert np.array_equal(np.asarray(names)[(p+w*slope).argmax(1)],old[f"{mode}_{seed}_{method}"])
            scores[mode,seed]=(p,slope)
    records=[]
    for mode in ["supcon","cov_supcon"]:
        cut=sorted(set.union(*(boundaries(*scores[mode,seed]) for seed in SEEDS)))
        for lo,hi in zip(cut[:-1],cut[1:]):
            v=(lo+hi)/2
            rec=dict(maker=mode,lower=lo,upper=hi)
            for seed in SEEDS:
                p,b=scores[mode,seed]
                rec[f"f1_{seed}"]=scoring(y,(p+v*b).argmax(1),len(names))
            rec["avg_f1"]=np.mean([rec[f"f1_{seed}"] for seed in SEEDS])
            records.append(rec)
    intervals=pd.DataFrame(records)
    intervals.to_csv(OUT/"intervals.csv",index=False)
    grid=[]
    for mode in ["supcon","cov_supcon"]:
        for w in np.linspace(0,1,1001):
            rec=dict(maker=mode,weight=w)
            for seed in SEEDS:
                p,b=scores[mode,seed]; pred=(p+w*b).argmax(1)
                rec[f"f1_{seed}"]=scoring(y,pred,len(names))
            rec["avg_f1"]=np.mean([rec[f"f1_{seed}"] for seed in SEEDS])
            grid.append(rec)
    pd.DataFrame(grid).to_csv(OUT/"sweep.csv",index=False)


if __name__=="__main__":
    torch.set_num_threads(3)
    main()
