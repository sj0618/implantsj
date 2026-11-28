"""Reproduce held-out part-head predictions, render class-specific Grad-CAMs and test local blur."""
from pathlib import Path
import zipfile

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

from train_part_attribute_cnn import ROOT, part_crops

SOURCE = ROOT / 'outputs/part_attribute_cnn_90_10_20261120'
OUT = ROOT / 'outputs/attribute_gradcam_20261123'
NAMES = {'System':'식립 레벨', 'Connection(1)':'연결 방식', 'Conection(2)':'연결 형상',
         'Flange':'플랜지', 'Collar':'칼라', 'Microthread':'미세나사산', 'Body Shape':'몸체 형상',
         'Thread Shape':'나사산 형상', 'Apex Shape':'끝 형상'}
FONT = '/System/Library/Fonts/AppleSDGothicNeo.ttc'
MEAN = torch.tensor([.485,.456,.406])[None,:,None,None]
STD = torch.tensor([.229,.224,.225])[None,:,None,None]


def norm(batch):
    return (torch.from_numpy(np.stack(batch)).permute(0,3,1,2).float()/255 - MEAN)/STD


def blur_tiles(im):
    blur = cv2.GaussianBlur(im,(0,0),6)
    batch = []
    for r in range(4):
        for c in range(4):
            copy = im.copy()
            tile = np.s_[32*r:32*(r+1),32*c:32*(c+1)]
            copy[tile] = blur[tile]
            batch.append(copy)
    return norm(batch)


def overlay(im, values):
    interp = cv2.resize(values,(128,128),interpolation=cv2.INTER_LINEAR)
    strength = interp/max(float(interp.max()),1e-12)
    rgb = cv2.applyColorMap(np.uint8(255*strength),cv2.COLORMAP_INFERNO)[:,:,::-1]
    alpha = .62*strength[:,:,None]
    return np.uint8((1-alpha)*im + alpha*rgb)


def label(draw, xy, text, size=18, color='#202c36'):
    draw.text(xy,text,font=ImageFont.truetype(FONT,size),fill=color)


def panel(entries, dest, title, columns, thumb):
    w,h = 2*thumb+36, thumb+103
    image = Image.new('RGB',(columns*w+24,110+((len(entries)+columns-1)//columns)*h),'#f8f9f8')
    d = ImageDraw.Draw(image)
    label(d,(18,8),title,28)
    label(d,(18,49),'왼쪽  CNN 입력     오른쪽  예측값의 Grad-CAM     밝은 노랑 = 해당 영상에서 기여도가 높은 위치',18)
    label(d,(18,75),'각 지도는 개별 정규화 · 마지막 합성곱층 4×4를 확대',15,'#46545d')
    for i,(row,pair) in enumerate(entries):
        x=14+(i%columns)*w
        y=110+(i//columns)*h
        status='정답' if row['target']==row['predicted'] else '오답'
        label(d,(x,y),NAMES[row['attribute']]+'  ·  '+status,19,'#166652' if status=='정답' else '#a33a32')
        for j,im in enumerate(pair):
            image.paste(Image.fromarray(im).resize((thumb,thumb),Image.Resampling.BILINEAR),(x+j*(thumb+4),y+28))
        label(d,(x,y+thumb+31),row['product'].replace('_',' ')+'  ·  '+str(row['image_id']),16)
        label(d,(x,y+thumb+54),f"정답 {row['target']}  /  예측 {row['predicted']}",16)
    image.save(dest)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    truth = pd.read_csv(SOURCE/'predictions.csv',keep_default_na=False).set_index(['file','attribute'])
    test = pd.read_csv(SOURCE/'split.csv').query("split=='test'").reset_index(drop=True)
    all_maps, records = {}, []
    for part in ('neck','body','apex'):
        ck = torch.load(SOURCE/f'{part}.pt',map_location='cpu',weights_only=True)
        attrs,vocab = ck['attributes'],ck['vocab']
        model=timm.create_model(ck['backbone'],pretrained=False,num_classes=sum(len(vocab[a]) for a in attrs))
        model.load_state_dict(ck['state_dict'])
        model.eval()
        for idx,sample in test.iterrows():
            path=Path(sample.path)
            with Image.open(path) as image:
                im=np.asarray(part_crops(np.asarray(image.convert('RGB')))[part])
            with torch.no_grad():
                perturbed = model(blur_tiles(im))
            acts = model.forward_features(norm([im])).detach().requires_grad_()
            scores = model.forward_head(acts)
            offset=0
            for a in attrs:
                row=truth.loc[(path.name,a)]
                pred=int(scores[0,offset:offset+len(vocab[a])].argmax())
                assert vocab[a][pred]==row.predicted
                k=offset+pred
                grad,=torch.autograd.grad(scores[0,k],acts,retain_graph=True)
                cam=F.relu((grad.mean((2,3),keepdim=True)*acts).sum(1))[0].detach().numpy()
                assert cam.shape==(4,4) and np.isfinite(cam).all()
                drops=(scores[0,k].detach()-perturbed[:,k]).numpy()
                peak=int(cam.argmax())
                defined=cam.max()>0 and np.ptp(cam)>1e-12
                # Compare the highest Grad-CAM cell against the 15 other equal-size tiles.
                record=dict(image_id=idx+1,file=path.name,product=sample['product'],part=part,attribute=a,
                            target=row.target,predicted=row.predicted,cam_defined=bool(defined),
                            peak_row=peak//4 if defined else None,peak_col=peak%4 if defined else None,
                            peak_logit_drop=float(drops[peak]) if defined else np.nan,
                            mean_other_drop=float(np.delete(drops,peak).mean()) if defined else np.nan)
                records.append(record)
                all_maps[(idx+1,a)]=(record,(im,overlay(im,cam)))
                offset+=len(vocab[a])
    df=pd.DataFrame(records)
    assert len(df)==len(truth)==162 and len(test)==18
    df.to_csv(OUT/'per_image.csv',index=False)
    files=[]
    for a in NAMES:
        f=OUT/(a.replace('(','').replace(')','').replace(' ','_')+'.png')
        panel([all_maps[(i,a)] for i in range(1,19)],f,NAMES[a]+'  |  평가 영상 18장',3,142)
        files.append(f)
    selection=[]
    for a in ['Connection(1)','Body Shape','Apex Shape']:
        part=df[df.attribute==a]
        hits=part[part.target==part.predicted]
        misses=part[part.target!=part.predicted]
        second=misses.iloc[0] if len(misses) else hits[hits.target!=hits.iloc[0].target].iloc[0]
        selection.extend([all_maps[(int(r.image_id),a)] for r in (hits.iloc[0],second)])
    panel(selection,OUT/'examples.png','임플란트 속성 CNN  |  평가 영상의 Grad-CAM',2,165)
    with zipfile.ZipFile(OUT/'all_maps.zip','w',zipfile.ZIP_DEFLATED) as z:
        for file in files+[OUT/'per_image.csv']:
            z.write(file,file.name)
    df['hit']=df.predicted==df.target
    df['above_other']=df.peak_logit_drop>df.mean_other_drop
    print(df.groupby('attribute')[['hit','cam_defined','above_other']].sum().to_string())
    print('Example rows:',[(r['image_id'],r['attribute'],r['target'],r['predicted']) for r,_ in selection])


if __name__=='__main__':
    torch.set_num_threads(3)
    main()
