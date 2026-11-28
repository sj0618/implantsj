"""Train part-specific ViT-S/16 heads against the existing fixed CNN holdout."""
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.metrics import f1_score
import timm
import torch
from torch.nn import functional as F

from attribute_gradcam_audit import NAMES, SOURCE, label
from train_part_attribute_cnn import PARTS, ROOT, WORKBOOK, part_crops, product_key, read_specs

NAME = 'vit_small_patch16_224.augreg_in21k_ft_in1k'
OUT = ROOT / 'outputs/part_attribute_vit_20261124'
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'


def tensor(ims, model):
    x = torch.from_numpy(np.stack(ims)).permute(0,3,1,2).float()/255
    mean = torch.tensor(model.pretrained_cfg['mean'])[None,:,None,None]
    std = torch.tensor(model.pretrained_cfg['std'])[None,:,None,None]
    return (x-mean)/std


@torch.no_grad()
def cache_prefix(model, inputs):
    batches = []
    for x in inputs.split(20):
        z = model.norm_pre(model.patch_drop(model._pos_embed(model.patch_embed(x.to(DEVICE)))))
        for block in list(model.blocks)[:-1]:
            z = block(z)
        batches.append(z.cpu())
    return torch.cat(batches)


def last(model, z):
    return model.forward_head(model.norm(model.blocks[-1](z)))


def train(model, ims, targets, tr, sizes):
    model.requires_grad_(False)
    opt = torch.optim.AdamW([{'params': model.blocks[-1].requires_grad_(True).parameters(),'lr':1e-4},
                             {'params': model.norm.requires_grad_(True).parameters(),'lr':1e-4},
                             {'params': model.head.requires_grad_(True).parameters(),'lr':1e-3}],weight_decay=1e-3)
    images = tensor(ims,model)
    cache = torch.stack([cache_prefix(model, images[tr]),cache_prefix(model,images[tr].flip(-1))])
    rng = torch.Generator().manual_seed(42)
    weights = []
    for j, n in enumerate(sizes):
        y = targets[tr,j]
        counts = torch.bincount(y[y>=0],minlength=n)
        weights.append((counts.clamp_min(1).float().rsqrt().to(DEVICE),(counts>0).to(DEVICE)))
    for epoch in range(12):
        for ix in torch.randperm(len(tr),generator=rng).split(24):
            flip = (torch.rand(len(ix),generator=rng)<.5).long()
            scores = last(model,cache[flip,ix].to(DEVICE)).split(sizes,dim=1)
            ys = targets[tr[ix]].to(DEVICE)
            losses = []
            for j,(z,(w,present)) in enumerate(zip(scores,weights)):
                y = ys[:,j]
                losses.append(F.cross_entropy(z.masked_fill(~present,-1e4),y,weight=w,ignore_index=-1,reduction='sum')
                              /(w[y.clamp_min(0)]*(y>=0)).sum().clamp_min(1e-8))
            opt.zero_grad()
            torch.stack(losses).mean().backward()
            opt.step()
    return [p.cpu() for _,p in weights]


@torch.no_grad()
def blur_effects(model, im):
    # Change one input patch at a time; fixed blur and all other pixels identical.
    blur = cv2.GaussianBlur(im,(0,0),4)
    batch = [im]
    for r in range(8):
        for c in range(8):
            b=im.copy()
            tile=np.s_[16*r:16*r+16,16*c:16*c+16]
            b[tile]=blur[tile]
            batch.append(b)
    scores=torch.cat([model(x.to(DEVICE)).cpu() for x in tensor(batch,model).split(20)])
    return scores[0],scores[:1]-scores[1:]


def figure(rows, path, title):
    w,h=348,212
    fig=Image.new('RGB',(2*w+24,98+h*((len(rows)+1)//2)),'#f8f8f6')
    d=ImageDraw.Draw(fig)
    label(d,(13,8),title,24)
    label(d,(13,43),'왼쪽은 입력, 오른쪽은 16×16 패치를 흐렸을 때 예측 점수가 떨어진 위치',16)
    label(d,(13,66),'노랑일수록 감소 폭이 큼 · 영상별 정규화 · 수직·수평 한 칸이 패치 한 개',15)
    for j,(row,im,delta) in enumerate(rows):
        x=14+w*(j%2); y=98+h*(j//2)
        drop=np.maximum(delta,0)
        a=cv2.resize(drop/max(float(drop.max()),1e-8),(128,128),interpolation=cv2.INTER_NEAREST)
        rgb=cv2.applyColorMap(np.uint8(255*a),cv2.COLORMAP_INFERNO)[:,:,::-1]
        blend=np.uint8(im*(1-.72*a[:,:,None])+rgb*.72*a[:,:,None])
        label(d,(x,y),NAMES[row['attribute']]+' · '+row['product'].replace('_',' '),18)
        for k,arr in enumerate((im,blend)):
            fig.paste(Image.fromarray(arr),(x+k*132,y+27))
        label(d,(x,y+159),'정답 '+row['target']+'  /  예측 '+row['vit'],16)
        label(d,(x,y+181),'일치' if row['vit']==row['target'] else '오분류',15)
    fig.save(path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    split=pd.read_csv(SOURCE/'split.csv')
    tr,te=[np.flatnonzero(split.split==v) for v in ('train','test')]
    assert (len(tr),len(te))==(165,18) and set(split.group[tr]).isdisjoint(split.group[te])
    specs=read_specs(WORKBOOK)
    vocab=json.loads((SOURCE/'run.json').read_text())['vocab']
    cnn=pd.read_csv(SOURCE/'predictions.csv',keep_default_na=False).set_index(['file','attribute'])
    crops=[]
    for path in split.path:
        with Image.open(path) as im:
            crops.append(part_crops(np.asarray(im.convert('RGB'))))
    pictures,rows=[],[]
    for part,(_,names) in PARTS.items():
        attrs=[a for a in names if len(vocab[a])>1]
        sizes=[len(vocab[a]) for a in attrs]
        targets=torch.tensor([[vocab[a].index(specs[product_key(p)][a]) if specs[product_key(p)][a] in vocab[a] else -1
                               for a in attrs] for p in split['product']])
        ims=[np.asarray(c[part]) for c in crops]
        torch.manual_seed(42)
        model=timm.create_model(NAME,pretrained=True,img_size=128,num_classes=sum(sizes)).to(DEVICE).eval()
        masks=train(model,ims,targets,tr,sizes)
        torch.save(dict(name=NAME,img_size=128,attributes=attrs,vocab={a:vocab[a] for a in attrs},
                        present=[x.tolist() for x in masks],state_dict=model.cpu().state_dict()),OUT/f'{part}.pt')
        model.to(DEVICE)
        for i in te:
            scores,effects=blur_effects(model,ims[i])
            start=0
            for a,n,mask in zip(attrs,sizes,masks):
                source=cnn.loc[(Path(split.path[i]).name,a)]
                pred_index=int(scores[start:start+n].masked_fill(~mask,-1e4).argmax())
                row=dict(file=Path(split.path[i]).name,product=split['product'][i],attribute=a,
                         target=source.target,cnn=source.predicted,vit=vocab[a][pred_index],majority=source.majority)
                assert source.target==specs[product_key(row['product'])][a]
                pictures.append((row,ims[i],effects[:,start+pred_index].numpy().reshape(8,8)))
                rows.append(row)
                start+=n
        print('finished',part,flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==162 and not df.duplicated(['file','attribute']).any()
    df.to_csv(OUT/'predictions.csv',index=False)
    summary=[]
    for a,g in df.groupby('attribute',sort=False):
        row=dict(attribute=a,n=len(g))
        for method in ('cnn','vit','majority'):
            row[method+'_correct']=int((g.target==g[method]).sum())
            row[method+'_f1']=f1_score(g.target,g[method],average='macro',zero_division=0)
        summary.append(row)
    metrics=pd.DataFrame(summary)
    metrics.to_csv(OUT/'metrics.csv',index=False)
    sample=[]
    with zipfile.ZipFile(OUT/'maps.zip','w',zipfile.ZIP_DEFLATED) as z:
        for a in NAMES:
            subset=[p for p in pictures if p[0]['attribute']==a]
            f=OUT/(a.replace('(','').replace(')','').replace(' ','_')+'.png')
            figure(subset,f,NAMES[a]+' | ViT-S/16 평가 영상 18장')
            z.write(f,f.name)
            if a in ('Connection(1)','Body Shape','Apex Shape'):
                hit=[p for p in subset if p[0]['target']==p[0]['vit']]
                miss=[p for p in subset if p[0]['target']!=p[0]['vit']]
                sample.append((hit or subset)[0])
                alternate=[p for p in subset if p[0]['target']!=sample[-1][0]['target']]
                sample.append((miss or alternate or subset[1:])[0])
    figure(sample,OUT/'examples.png','ViT-S/16 속성 모델 | 패치별 흐림 실험')
    print(metrics.to_string(index=False))

if __name__=='__main__':
    torch.set_num_threads(4)
    main()
