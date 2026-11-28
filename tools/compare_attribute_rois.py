"""Paired anatomical ROI audit of saved CNN and ViT attribute heads on unchanged phantom holdout."""
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageDraw

from attribute_gradcam_audit import SOURCE, label, norm
from train_part_attribute_cnn import ROOT, part_crops
from train_part_attribute_vit import OUT as VIT, tensor, NAMES

OUT = ROOT/'outputs/attribute_roi_20261124'
ATTRS = {'neck':['Connection(1)','Conection(2)'],'body':['Thread Shape']}
DEVICE='mps' if torch.backends.mps.is_available() else 'cpu'


def masks(roi,part):
    slots=[roi.connection_polygon] if part=='neck' else [roi.thread_left_polygon,roi.thread_right_polygon]
    polys=[np.array([list(map(int,pt.split(':'))) for pt in s.split()],np.int32) for s in slots if s]
    m=np.zeros((128,128),np.uint8)
    if polys:
        cv2.fillPoly(m,polys,1)
    return m,polys


def classifier(arch,part):
    ck=torch.load((SOURCE if arch=='CNN' else VIT)/f'{part}.pt',map_location='cpu',weights_only=True)
    attrs=ck['attributes']
    sizes=[len(ck['vocab'][a]) for a in attrs]
    if arch=='ViT':
        net=timm.create_model(ck['name'],pretrained=False,img_size=128,num_classes=sum(sizes))
    else:
        net=timm.create_model(ck['backbone'],pretrained=False,num_classes=sum(sizes))
    net.load_state_dict(ck['state_dict'])
    return net.to(DEVICE).eval(),ck


def perturb(im,mask):
    blurred=cv2.GaussianBlur(im,(0,0),4)
    images=[im]
    for i in range(64):
        r,c=divmod(i,8)
        tile=np.s_[16*r:16*r+16,16*c:16*c+16]
        img=im.copy()
        img[tile]=blurred[tile]
        images.append(img)
    images.append(np.where(mask[:,:,None]>0,blurred,im).astype('uint8'))
    return images


def score_map(drops,mask,im):
    # Integrate each tile's positive change in proportion to its annotated area.
    positive=np.repeat(np.repeat(drops.reshape(8,8).clip(0),16,axis=0),16,axis=1)
    assert positive.sum()>0
    mass=(positive*mask).sum()/positive.sum()
    # Sensitivity analysis restricted to the bright fixture and its immediate edge.
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    _,fg=cv2.threshold(gray,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    n,comp,stats,_=cv2.connectedComponentsWithStats(fg)
    assert n>1
    fixture=cv2.dilate((comp==(1+stats[1:,cv2.CC_STAT_AREA].argmax())).astype('uint8'),
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
    inside=mask*fixture
    frac=inside.sum()/fixture.sum()
    cond=np.sum(positive*inside)/np.sum(positive*fixture) if np.sum(positive*fixture)>0 else np.nan
    return dict(area=mask.mean(),mass=mass,enrichment=mass/mask.mean(),
                fixture_area=frac,fixture_mass=cond,fixture_enrichment=cond/frac)


def colored(im,polys,heat=None):
    arr=im.copy()
    if heat is not None:
        t=heat.reshape(8,8).clip(0)
        t=np.repeat(np.repeat(t/t.max(),16,axis=0),16,axis=1)
        rgb=cv2.applyColorMap((t*255).astype('uint8'),cv2.COLORMAP_INFERNO)[:,:,::-1]
        arr=np.uint8(arr*(1-.78*t[:,:,None])+rgb*.78*t[:,:,None])
    cv2.polylines(arr,polys,True,(10,235,196),1,lineType=cv2.LINE_AA)
    return Image.fromarray(arr).resize((156,156),Image.Resampling.NEAREST)


def figure(keys, visuals, file):
    fig=Image.new('RGB',(522,100+len(keys)*201),'#faf9f7')
    d=ImageDraw.Draw(fig)
    label(d,(12,9),'수동 표시 영역과 모델별 패치 반응',25)
    label(d,(12,44),'청록 선 = 표시한 영역   ·   노랑 = 흐렸을 때 예측 점수가 가장 많이 감소',14)
    for j,text in enumerate(('수동 표시','CNN','ViT-S/16')):
        label(d,(12+j*170,70),text,16)
    for i,key in enumerate(keys):
        v=visuals[key]
        y=99+201*i
        label(d,(12,y),f"{key[0]:02}  {v['product'].replace('_',' ')}   ·   {NAMES[key[1]]}",17)
        for j,arch in enumerate(('region','CNN','ViT')):
            fig.paste(colored(v['im'],v['polys'],v.get(arch)),(12+j*170,y+25))
        label(d,(12,y+182),'정답 '+v['target'],14)
        for j,arch in enumerate(('CNN','ViT'),1):
            label(d,(12+j*170,y+182),'예측 '+v[arch+'_label'],14)
    fig.save(file)


@torch.inference_mode()
def main():
    annotations=pd.read_csv(OUT/'manual_rois.csv',keep_default_na=False)
    test=pd.read_csv(SOURCE/'split.csv').query("split=='test'").reset_index(drop=True)
    preds=pd.read_csv(VIT/'predictions.csv',keep_default_na=False).set_index(['file','attribute'])
    assert annotations.filename.tolist()==[Path(p).name for p in test.path] and len(test)==18
    visuals,rows={},[]
    for part,attrs in ATTRS.items():
        models={k:classifier(k,part) for k in ['CNN','ViT']}
        for ix,row in test.iterrows():
            mask,polys=masks(annotations.iloc[ix],part)
            if not polys: continue
            with Image.open(row.path) as img:
                im=np.array(part_crops(np.asarray(img.convert('RGB')))[part])
            images=perturb(im,mask)
            for arch,(model,ck) in models.items():
                batch=norm(images) if arch=='CNN' else tensor(images,model)
                all_z=torch.cat([model(x.to(DEVICE)).cpu() for x in batch.split(16)]).numpy()
                for attr in attrs:
                    meta=preds.loc[(Path(row.path).name,attr)]
                    v=ck['vocab'][attr]
                    s=sum(len(ck['vocab'][a]) for a in ck['attributes'][:ck['attributes'].index(attr)])
                    z=all_z[:,s:s+len(v)]
                    pred=meta[arch.lower()]
                    assert v[int(z[0].argmax())]==pred
                    for ref,cls in [('predicted',pred),('truth',meta.target)]:
                        k=v.index(cls)
                        drops=z[0,k]-z[1:65,k]
                        stats=score_map(drops,mask,im)
                        rows.append(dict(id=ix+1,file=Path(row.path).name,product=row['product'],attribute=attr,
                                         architecture=arch,target_type=ref,label=cls,correct=pred==meta.target,
                                         exact_roi_logit_drop=float(z[0,k]-z[65,k]),**stats))
                        if ref=='predicted':
                            example=visuals.setdefault((ix+1,attr),dict(im=im,polys=polys,product=row['product'],target=meta.target))
                            example[arch]=drops
                            example[arch+'_label']=pred
    df=pd.DataFrame(rows)
    assert len(df)==120
    df.to_csv(OUT/'per_image.csv',index=False)
    df['above_area']=df.mass>df.area
    df['roi_blur_lowers_score']=df.exact_roi_logit_drop>0
    s=df.groupby(['target_type','attribute','architecture']).agg(n=('id','size'),area=('area','mean'),mass=('mass','mean'),
        above_area=('above_area','sum'),fixture_area=('fixture_area','mean'),fixture_mass=('fixture_mass','mean'),
        roi_blur_lowers_score=('roi_blur_lowers_score','sum')).reset_index()
    s.to_csv(OUT/'summary.csv',index=False)
    print(s.round(3).to_string(index=False))
    keys=[(1,'Connection(1)'),(11,'Connection(1)'),(1,'Thread Shape'),(11,'Thread Shape')]
    figure(keys,visuals,OUT/'examples.png')
    with zipfile.ZipFile(OUT/'roi_audit.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for part,attrs in ATTRS.items():
            for a in attrs:
                keys=sorted(k for k in visuals if k[1]==a)
                for j in range(0,len(keys),6):
                    dest=OUT/(a.replace('(','').replace(')','').replace(' ','_')+f'_{j//6+1}.png')
                    figure(keys[j:j+6],visuals,dest)
                    archive.write(dest,dest.name)
        for name in ('manual_rois.csv','per_image.csv','summary.csv'):
            archive.write(OUT/name,name)

if __name__=='__main__':
    torch.set_num_threads(3)
    main()
