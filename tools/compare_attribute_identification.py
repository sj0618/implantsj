"""Match Track S out-of-fold attribute predictions to independent whole-image identifications."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from torch.nn import functional as F

from fewshot_pool_transfer import DATA, OUT as SOURCE, MODELS, DEVICE, Adapter, read_image, fingerprint

OUT=SOURCE.parent/'attribute_id_agreement_20261124'
ATTRS={'connection':'Connection(1)','geometry':'Conection(2)','thread':'Thread Shape'}


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


@torch.inference_mode()
def embed(images,arch):
    opts={'img_size':128} if arch=='ViT' else {}
    model=timm.create_model(MODELS[arch],pretrained=True,num_classes=0,**opts).eval().to(DEVICE)
    mean=torch.tensor(model.pretrained_cfg['mean'])[None,:,None,None].to(DEVICE)
    std=torch.tensor(model.pretrained_cfg['std'])[None,:,None,None].to(DEVICE)
    x=torch.from_numpy(np.stack([cv2.resize(im,(128,128),interpolation=cv2.INTER_AREA) for im in images])).permute(0,3,1,2)
    orig=torch.cat([F.normalize(model((v.to(DEVICE).float()/255-mean)/std),dim=1).cpu() for v in x.split(32)])
    adapter=Adapter(orig.shape[1]).eval()
    adapter.load_state_dict(torch.load(SOURCE/f'{arch}_split0.pt',weights_only=True,map_location='cpu'))
    return adapter(orig).numpy()


def identify(meta,z,attrs,arch):
    labels=np.array(sorted(meta.label.unique()))
    makers=np.array([v.split('_')[0] for v in labels])
    brands=np.unique(makers)
    correct_specs=attrs.drop_duplicates('product').set_index('product')
    rows=[]
    for i,q in meta.iterrows():
        gallery=meta[(meta.group!=q.group)&(meta.digest!=q.digest)]
        if not set(labels)<=set(gallery.label):
            continue
        # Average views within the same specification before averaging across specs.
        group_centers=gallery.groupby(['label','group'],sort=True).indices
        centers={}
        for (c,_),idx in group_centers.items():
            centers.setdefault(c,[]).append(z[gallery.index[idx]].mean(0))
        product_vectors=unit(np.stack([np.mean(centers[c],axis=0) for c in labels]))
        maker_vectors=unit(np.stack([product_vectors[makers==b].mean(0) for b in brands]))
        pp=labels[(product_vectors@z[i]).argmax()]
        bp=brands[(maker_vectors@z[i]).argmax()]
        name=Path(q.path).name
        ref=attrs.loc[name]
        maker=q.label.split('_')[0]
        row=dict(arch=arch,file=name,group=q.group,product=q.label,maker=maker,pred_product=pp,pred_maker=bp,
                 product_ok=pp==q.label,maker_ok=bp==maker)
        for key in ATTRS:
            row[key]=ref[key+'_ok']
            row[key+'_both_wrong_same_spec']=correct_specs.loc[pp,key+'_true']==ref[key+'_true']
        row['all3']=all(row[key] for key in ATTRS)
        rows.append(row)
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    s=pd.read_csv(DATA/'trackS/manifest.csv')
    images=[read_image(p) for p in s.path]
    s['digest']=[fingerprint(im) for im in images]
    attr=pd.read_csv(SOURCE/'attribute_predictions.csv').query("method=='trained'")
    allrows=[]
    for arch in MODELS:
        a=attr[attr.arch==arch].copy()
        pivot=a[['file','product']].drop_duplicates().set_index('file')
        for key,name in ATTRS.items():
            values=a[a.attribute==name].set_index('file')
            pivot[key+'_true']=values.target
            pivot[key+'_ok']=values.target==values.pred
        allrows+=identify(s,embed(images,arch),pivot,arch)
    d=pd.DataFrame(allrows)
    d.to_csv(OUT/'paired.csv',index=False)
    stats=[]
    for arch,a in d.groupby('arch'):
        for key in list(ATTRS)+['all3']:
            for outcome in ['maker_ok','product_ok']:
                b=a.groupby(key)[outcome].agg(['size','sum','mean'])
                diff=b.loc[True,'mean']-b.loc[False,'mean']
                # Cluster bootstrap products; effective sample is the number of products, not images.
                cluster=a.assign(hit=a[key]&a[outcome],miss=~a[key]&a[outcome],yes=a[key].astype(int),no=(~a[key]).astype(int)).groupby('product')[['hit','miss','yes','no']].sum().to_numpy()
                rng=np.random.default_rng(20261124)
                sim=cluster[rng.integers(len(cluster),size=(10000,len(cluster)))].sum(1)
                sim=sim[(sim[:,2]>0)&(sim[:,3]>0)]
                lo,hi=np.quantile(sim[:,0]/sim[:,2]-sim[:,1]/sim[:,3],[.025,.975])
                stats.append(dict(arch=arch,attribute=key,outcome=outcome,when_right=b.loc[True,'mean'],when_wrong=b.loc[False,'mean'],
                                  n_right=b.loc[True,'size'],n_wrong=b.loc[False,'size'],diff=diff,lo=lo,hi=hi))
    v=pd.DataFrame(stats); v.to_csv(OUT/'summary.csv',index=False)
    print('samples',d.groupby('arch').agg(images=('file','size'),products=('product','nunique'),makers=('maker','nunique'),product_ok=('product_ok','sum'),maker_ok=('maker_ok','sum')))
    print(v.round(3).to_string(index=False))
    for arch,a in d.groupby('arch'):
        b=a[~a.product_ok]
        print(arch,'incorrect product, same true attribute',b[[c for c in b if c.endswith('_same_spec')]].sum().to_dict(),'of',len(b))

if __name__=='__main__':
    torch.set_num_threads(3)
    main()
