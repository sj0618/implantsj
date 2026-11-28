"""Train manufacturer embedding adapters on both Track B views; evaluate novel manufacturers and transfer to Track S."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import timm
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from seen_cov_transfer_local import UNSEEN
from train_part_attribute_cnn import ROOT, PARTS, WORKBOOK, part_crops, product_key, read_specs

DATA=ROOT.parent/'data/fewshot_local'
OUT=ROOT/'outputs/fewshot_pool_transfer_20261124'
MODELS={'CNN':'resnet18.a1_in1k','ViT':'vit_small_patch16_224.augreg_in21k_ft_in1k'}
DEVICE='mps' if torch.backends.mps.is_available() else 'cpu'
SEED=42


def read_image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'))


def get_data():
    b=pd.concat([pd.read_csv(DATA/f'trackB/manifest_{v}.csv').assign(view=v) for v in ('full','crop')],ignore_index=True)
    s=pd.read_csv(DATA/'trackS/manifest.csv')
    return b,s


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()+str(x.shape).encode()).hexdigest()


def describe_groups(b,s):
    # Unite originals, supplied group IDs, and identical decoded files across views.
    parent={}
    def find(a):
        parent.setdefault(a,a)
        while a!=parent[a]:
            parent[a]=parent[parent[a]]
            a=parent[a]
        return a
    def unite(a,b):
        p,q=find(a),find(b)
        if p!=q: parent[q]=p
    tracks=set()
    for row in s.itertuples():
        tracks.add('hash:'+fingerprint(read_image(row.path)))
    for row in b.itertuples():
        key='group:'+row.group
        unite(key,'source:'+row.source_image)
        unite(key,'hash:'+fingerprint(read_image(row.path)))
    gids=pd.factorize(np.array([find('group:'+g) for g in b.group]))[0]
    forbidden={find(a) for a in tracks}
    overlap=np.array([find('group:'+g) in forbidden for g in b.group])
    return gids,overlap


@torch.inference_mode()
def extract(b,s,arch):
    opts={'img_size':128} if arch=='ViT' else {}
    net=timm.create_model(MODELS[arch],pretrained=True,num_classes=0,**opts).eval().to(DEVICE)
    mean=torch.tensor(net.pretrained_cfg['mean'])[None,:,None,None].to(DEVICE)
    std=torch.tensor(net.pretrained_cfg['std'])[None,:,None,None].to(DEVICE)
    def embed(ims):
        x=torch.from_numpy(np.stack(ims)).permute(0,3,1,2).to(DEVICE).float()/255
        return F.normalize(net((x-mean)/std),dim=1).cpu().numpy()
    bx=[]
    paths=b.path.tolist()
    for i in range(0,len(paths),96):
        batch=[cv2.resize(read_image(p),(128,128),interpolation=cv2.INTER_AREA) for p in paths[i:i+96]]
        bx.append(embed(batch))
        if i%(96*50)==0: print(arch,'extract',i,'/',len(b),flush=True)
    crop=[part_crops(read_image(p)) for p in s.path]
    out={'b':np.concatenate(bx)}
    for part in PARTS:
        out[part]=np.concatenate([embed([np.asarray(row[part]) for row in crop[i:i+64]]) for i in range(0,len(crop),64)])
    return out


class Adapter(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(dim,128),nn.GELU(),nn.Linear(128,dim))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self,x):
        return F.normalize(x+self.mlp(x),dim=1)


def fit_adapter(x,y,tr,classes,seed):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    model=Adapter(x.shape[1])
    head=nn.Linear(x.shape[1],len(classes),bias=False)
    opt=torch.optim.AdamW([*model.parameters(),*head.parameters()],lr=.001,weight_decay=.001)
    ids=[tr[y[tr]==c] for c in classes]
    for _ in range(350):
        picked=rng.choice(len(classes),min(16,len(classes)),replace=False)
        batch=np.concatenate([rng.choice(ids[k],8,replace=len(ids[k])<8) for k in picked])
        z=model(x[batch])
        loss=F.cross_entropy(20*z@F.normalize(head.weight,dim=1).T,torch.from_numpy(picked).repeat_interleave(8))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def make_split(b,group,blocked,k):
    y=b.label.to_numpy()
    new=UNSEEN[k].split()
    old=sorted(set(y)-set(new))
    valid=~blocked
    new_groups=np.unique(group[np.isin(y,new)&valid])
    # Groups containing a novel label are excluded from old training and testing.
    old_ok=valid & ~np.isin(group,new_groups)
    # Assign whole groups jointly; protect training representation for rare old labels.
    rng=np.random.default_rng(431+k)
    gt=np.unique(group[old_ok]); rng.shuffle(gt)
    oq=set(gt[:int(.20*len(gt))])
    for c in old:
        gc=np.unique(group[old_ok & (y==c)])
        if len(gc) and all(int(g) in oq for g in gc): oq.remove(int(gc[0]))
    nt=new_groups.copy(); rng.shuffle(nt)
    nq=set(nt[:int(.30*len(nt))])
    for c in new:
        gc=np.unique(group[valid & (y==c)])
        if len(gc)<6: raise ValueError((c,len(gc)))
        for g in gc:
            if sum(int(i) not in nq for i in gc)>=5: break
            nq.discard(int(g))
        if not any(int(i) in nq for i in gc):
            nq.add(int(gc[-1]))
    role=np.full(len(y),'excluded',dtype=object)
    role[old_ok]='train'
    role[old_ok & np.isin(group,list(oq))]='old_query'
    is_new=valid & np.isin(y,new)
    role[is_new]='gallery'
    role[is_new & np.isin(group,list(nq))]='new_query'
    for c in new:
        assert len(np.unique(group[(role=='gallery')&(y==c)]))>=5 and np.any((role=='new_query')&(y==c))
    assert set(group[np.isin(role,['train','gallery'])]).isdisjoint(group[np.isin(role,['old_query','new_query'])])
    return old,new,role


def fewshot(b,x,group,role,old,new,k,arch,name):
    y=b.label.to_numpy();v=b.view.to_numpy()
    pools=[]
    for c in new:
        ids=np.flatnonzero((y==c)&(role=='gallery'))
        pools.append([ids[group[ids]==g] for g in np.unique(group[ids])])
    means=np.stack([x[(role=='train')&(y==c)].mean(0) for c in old])
    rng=np.random.default_rng(765+k)
    q=np.flatnonzero(np.isin(role,['old_query','new_query']));is_new=role[q]=='new_query'
    labels=old+new; true=np.array([labels.index(c) for c in y[q]])
    records=[]
    for draw in range(30):
        rows=[[rng.choice(pool[j]) for j in rng.choice(len(pool),5,replace=False)] for pool in pools]
        proto=np.vstack([means,x[rows].mean(1)])
        scores=x[q]@(proto/np.linalg.norm(proto,axis=1,keepdims=True)).T
        for view in ('full','crop'):
            mask=v[q]==view
            for joint in (False,True):
                chosen=mask if joint else mask&is_new
                target=true[chosen];vals=scores[chosen]
                pred=vals.argmax(1) if joint else len(old)+vals[:,len(old):].argmax(1)
                unseen=target>=len(old)
                test_labels=np.arange(len(old),len(labels))
                f=f1_score(target,pred,labels=test_labels,average=None,zero_division=0)
                represented=np.isin(test_labels,np.unique(target))
                records.append(dict(arch=arch,method=name,split=k,draw=draw,view=view,joint=joint,
                                    represented=represented.sum(),n_new=unseen.sum(),new_acc=np.mean(pred[unseen]==target[unseen]),
                                    new_f1=f[represented].mean()))
    return records


def attributes(s,features,arch,folds=None):
    specs=read_specs(WORKBOOK); products=s.label.to_numpy()
    digest=np.array([fingerprint(read_image(p)) for p in s.path])
    results=[]
    product_holdout = folds is None
    if product_holdout:
        folds = GroupKFold(n_splits=5).split(s,groups=products)
    for fold,(tr,te) in enumerate(folds):
        tr=tr[~np.isin(digest[tr],digest[te])]
        assert set(digest[tr]).isdisjoint(digest[te])
        if product_holdout:
            assert set(products[tr]).isdisjoint(products[te])
        else:
            assert set(products[te]).issubset(products[tr])
        for part,(_,attrs) in PARTS.items():
            for a in attrs:
                y=np.array([specs[product_key(c)].get(a) for c in products])
                lab=[v for v in set(y) if v and v!='확인 불가']
                if len(lab)<2:continue
                train=tr[np.isin(y[tr],lab)];test=te[np.isin(y[te],lab)]
                majority=pd.Series(y[train]).mode()[0]
                for method,fmaps in features.items():
                    x=fmaps[part]
                    lr=LogisticRegression(C=1,class_weight='balanced',max_iter=400)
                    if len(set(y[train]))==1:pred=np.repeat(y[train[0]],len(test))
                    else: pred=lr.fit(x[train],y[train]).predict(x[test])
                    for i,p in zip(test,pred):
                        results.append(dict(arch=arch,method=method,fold=fold,file=Path(s.iloc[i].path).name,
                                            product=products[i],attribute=a,target=y[i],pred=p,majority=majority))
    return results


def main():
    OUT.mkdir(parents=True,exist_ok=True); b,s=get_data()
    group,blocked=describe_groups(b,s)
    splits=[make_split(b,group,blocked,k) for k in range(5)]
    roles=b[['path','source_image','group','label','view']].copy()
    roles['component']=group
    for k,(_,_,role) in enumerate(splits): roles[f'split{k}']=role
    roles.to_csv(OUT/'roles.csv.gz',index=False)
    report=dict(full=int((b.view=='full').sum()),crop=int((b.view=='crop').sum()),s=len(s),
                source_paths=b.source_image.nunique(),b_groups=len(np.unique(group)),cross_track_blocked=int(blocked.sum()),
                excluded_by_split=[pd.Series(r).value_counts().to_dict() for _,_,r in splits])
    (OUT/'setup.json').write_text(json.dumps(report,indent=2))
    results=[];predictions=[]
    for arch in MODELS:
        cache=OUT/f'features_{arch}.npz'
        if not cache.exists():np.savez_compressed(cache,**extract(b,s,arch))
        with np.load(cache) as saved: arrays={key:saved[key] for key in saved}
        x=torch.from_numpy(arrays['b'])
        for k,(old,new,role) in enumerate(splits):
            model=fit_adapter(x,b.label.to_numpy(),np.flatnonzero(role=='train'),old,SEED+k)
            with torch.inference_mode(): z=model(x).numpy()
            for name,vec in [('pretrained',arrays['b']),('trained',z)]:
                results.extend(fewshot(b,vec,group,role,old,new,k,arch,name))
            torch.save(model.state_dict(),OUT/f'{arch}_split{k}.pt')
            if k==0:
                with torch.inference_mode():trans={part:model(torch.from_numpy(arrays[part])).numpy() for part in PARTS}
                predictions.extend(attributes(s,{'pretrained':arrays,'trained':trans},arch))
            print(arch,'complete',k,flush=True)
        pd.DataFrame(results).to_csv(OUT/'fewshot.csv',index=False)
        df=pd.DataFrame(predictions); df.to_csv(OUT/'attribute_predictions.csv',index=False)
    agg=[]
    for (arch,method,a),d in df.groupby(['arch','method','attribute']):
        agg.append(dict(arch=arch,method=method,attribute=a,n=len(d),accuracy=np.mean(d.pred==d.target),
                        f1=f1_score(d.target,d.pred,average='macro'),majority_acc=np.mean(d.majority==d.target),
                        majority_f1=f1_score(d.target,d.majority,average='macro')))
    pd.DataFrame(agg).to_csv(OUT/'attributes.csv',index=False)
    summ=pd.DataFrame(results).groupby(['arch','method','view','joint'])[['new_acc','new_f1']].mean()
    summ.to_csv(OUT/'fewshot_summary.csv')
    print(summ.to_string(),flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    main()
