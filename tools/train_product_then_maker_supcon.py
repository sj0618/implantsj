"""Product SupCon, then maker SupCon with a shared within-maker translation in its loss."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import OAS
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from train_aihub_two_stage_supcon import OUT as AI_START
from train_aihub_hierarchical_supcon import MAKER, DRAWS
from train_cov_regularized_embedding import Embedding, load_data, NEW, REPO, SEEDS

OUT = REPO/'outputs/product_then_maker_supcon_20261127'


def supcon(z, labels, white=None):
    if white is not None:
        z = z @ white
    sq = z.square().sum(1)
    scores = -(sq[:,None]+sq[None,:]-2*z@z.T)/.2
    diag = torch.eye(len(z),device=z.device,dtype=torch.bool)
    positive = (labels[:,None]==labels) & ~diag
    assert positive.any(1).all()
    logp = scores.masked_fill(diag,-torch.inf).log_softmax(1)
    return -(logp.masked_fill(~positive,0).sum(1)/positive.sum(1)).mean()


def initial_whitening(z,y):
    r = z.numpy().astype('float64')
    for c in np.unique(y):
        mask = y==c
        r[mask] -= r[mask].mean(0)
    cov = OAS(assume_centered=True).fit(r).covariance_
    w = np.linalg.inv(np.linalg.cholesky(cov).T)
    z0 = z.numpy() - z.numpy().mean(0)
    return torch.tensor(w * (np.linalg.norm(z0)/np.linalg.norm(z0@w)),dtype=torch.float32)


def groups(y,seed,steps,k,cover=False):
    rng=np.random.default_rng(seed)
    pools=[np.flatnonzero(y==c) for c in sorted(set(y))]
    if cover:
        batches=[]
        while len(batches)<steps:
            queues=[rng.permutation(ids) for ids in pools]
            for i in range(int(np.ceil(max(map(len,pools))/k))):
                block=[]
                for ids,queue in zip(pools,queues):
                    part=queue[i*k:(i+1)*k]
                    if len(part)<k:
                        extra=rng.choice(np.setdiff1d(ids,part), k-len(part), replace=False)
                        part=np.concatenate((part,extra))
                    block.extend(part)
                batches.append(np.array(block))
        return batches[:steps]
    return [np.concatenate([rng.choice(p,k,replace=False) for p in pools]) for _ in range(steps)]


class ImageEncoder(torch.nn.Module):
    def __init__(self,vit):
        super().__init__()
        self.vit=vit

    def forward(self,x):
        return F.normalize(self.vit(x),dim=1)


@torch.no_grad()
def embed(model,x,device,batch):
    model.eval()
    return torch.cat([model(chunk.to(device)).cpu() for chunk in x.split(batch)])


def run(dataset, plain=False):
    folder=OUT/dataset
    if plain:
        folder=folder/'standard_supcon'
    folder.mkdir(parents=True,exist_ok=True)
    if dataset=='trackb':
        from ensemble_manufacturer_product_vit import product_vit, OUT as TRACK_START
        from trackb_predicted_tokens import read_views,tensor,SOURCE
        df=pd.read_csv(SOURCE/'split.csv',keep_default_na=False).query("product!=''")
        tr=df[df.split=='train']; te=df[df.split=='test']
        assert set(tr.component).isdisjoint(te.component) and set(tr.digest).isdisjoint(te.digest)
        y,yt=tr['product'].to_numpy(),te['product'].to_numpy()
        owner=df[['product','label']].drop_duplicates().set_index('product').label.to_dict()
        labels=sorted(set(y)); old=labels
        device='mps' if torch.backends.mps.is_available() else 'cpu'
        dummy=product_vit(len(labels),False)
        x=tensor(read_views(tr.path),dummy); q=tensor(read_views(te.path),dummy)
        del dummy
        steps,k,batch,lr=26,3,24,1e-5
    else:
        (a,y),(b,yt)=load_data()
        old=sorted(set(y)-NEW); labels=old+sorted(NEW); owner=MAKER
        a0=np.median(np.linalg.norm(a[np.isin(y,old)],axis=1))
        x,q=torch.from_numpy(a/a0),torch.from_numpy(b/a0)
        device='cpu'
        steps,k,batch,lr=200,4,2048,.0005
    known=np.flatnonzero(np.isin(y,old))
    yc=np.array([labels.index(i) for i in y])
    ty=np.array([labels.index(i) for i in yt])
    makers,owners=np.unique([owner[c] for c in labels], return_inverse=True)
    target=torch.tensor(yc)
    owner_tensor=torch.tensor(owners)
    rng=np.random.default_rng(20261123)
    pool=[np.flatnonzero(y==c) for c in labels[len(old):]]
    draws=[[rng.choice(p,5,replace=False) for p in pool] for _ in range(DRAWS if pool else 1)]
    baseids=[np.flatnonzero(y==c) for c in old]
    records=[]; fits=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        def build():
            if dataset=='trackb':
                vit=product_vit(len(labels),False)
                vit.reset_classifier(0)
                return ImageEncoder(vit).to(device)
            return Embedding(x.shape[1]).to(device)
        model=build()
        if dataset=='trackb' and plain:
            model.load_state_dict(torch.load(folder.parent/f'product_{seed}.pt',map_location='cpu',weights_only=True))
        elif dataset=='trackb':
            ck=torch.load(TRACK_START/f'product_{seed}.pt',map_location='cpu',weights_only=True)
            assert ck['products']==labels
            model.vit.load_state_dict({k:v for k,v in ck['weights'].items() if not k.startswith('head.')})
            opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.001)
            model.train()
            for ids in groups(yc,seed,steps,k,True):
                loss=supcon(model(x[ids].to(device)),target[ids].to(device))
                opt.zero_grad(); loss.backward(); opt.step()
            torch.save(model.state_dict(),folder/f'product_{seed}.pt')
        else:
            model.load_state_dict(torch.load(AI_START/f'product_stage1_{seed}.pt',weights_only=True))
        initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        base=embed(model,x,device,batch)
        white=initial_whitening(base[known],owners[yc[known]]).to(device)
        indices=[known[g] for g in groups(yc[known],seed+1000,steps,k,dataset=='trackb')]
        for method in ['product_only','maker_euclidean','maker_mahalanobis']:
            model.load_state_dict(initial)
            if method!='product_only':
                model.train()
                opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.001)
                for step,ids in enumerate(indices):
                    z=model(x[ids].to(device))
                    ref=base[ids].to(device)
                    brand=owner_tensor[target[ids]].to(device)
                    membership=F.one_hot(brand,num_classes=len(makers)).float()
                    # Every product supplies k images, so each product has equal weight in its maker mean.
                    delta=(membership.T @ (z-ref))/membership.sum(0).clamp_min(1)[:,None]
                    translated=F.normalize(ref+delta[brand],dim=1)
                    loss=supcon(z if plain else translated,brand,white if method=='maker_mahalanobis' else None)
                    opt.zero_grad(); loss.backward(); opt.step()
                    if step in (0, len(indices)-1):
                        fits.append(dict(seed=seed,method=method,step=step+1,loss=loss.item()))
                assert any(not torch.equal(v.detach().cpu(),initial[k]) for k,v in model.named_parameters())
                torch.save(model.state_dict(),folder/f'{method}_{seed}.pt')
            z=embed(model,x,device,batch) if method!='product_only' else base
            query=embed(model,q,device,batch).numpy()
            for draw,extra in enumerate(draws):
                reg=baseids+extra
                centers=np.stack([base[ids].numpy().mean(0) for ids in reg])
                current=np.stack([z[ids].numpy().mean(0) for ids in reg])
                mean_shift=np.stack([(current-centers)[owners==i].mean(0) for i in range(len(makers))])
                moved=centers+mean_shift[owners]
                siblings=(owners[:,None]==owners)&~np.eye(len(labels),dtype=bool)
                assert np.allclose((moved[:,None]-moved)[siblings],(centers[:,None]-centers)[siblings],atol=2e-6)
                prototypes=current if plain else F.normalize(torch.from_numpy(moved),dim=1).numpy()
                pred=(2*query@prototypes.T-(prototypes*prototypes).sum(1)).argmax(1)
                active=np.unique(ty)
                fs=f1_score(ty,pred,labels=active,average=None,zero_division=0)
                rec=dict(seed=seed,method=method,draw=draw,accuracy=(pred==ty).mean(),f1=fs.mean(),
                         maker_acc=(owners[pred]==owners[ty]).mean(),avg_shift=np.linalg.norm(mean_shift,axis=1).mean())
                if extra:
                    rec.update(old_f1=fs[active<len(old)].mean(),new_f1=fs[active>=len(old)].mean())
                records.append(rec)
            pd.DataFrame(records).to_csv(folder/'scores.csv',index=False)
            pd.DataFrame(fits).to_csv(folder/'train_loss.csv',index=False)
            print(dataset,seed,method,flush=True)
    scores=pd.DataFrame(records)
    scores.groupby(['method','seed']).mean().drop(columns='draw').to_csv(folder/'by_seed.csv')
    print(scores.groupby('method').mean().round(5).to_string(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=['aihub','trackb'])
    parser.add_argument('--plain',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(2):
        run(args.dataset,args.plain)
