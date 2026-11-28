"""Recheck old manual ROI annotations where the same files occur in Track S."""
from pathlib import Path
import numpy as np
import pandas as pd
import timm
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from compare_attribute_rois import OUT as LABELS, ATTRS, masks, perturb, score_map, figure
from fewshot_pool_transfer import OUT, MODELS, DEVICE, Adapter, read_image, DATA
from train_part_attribute_cnn import WORKBOOK, read_specs, product_key, part_crops
from train_part_attribute_vit import tensor


@torch.inference_mode()
def main():
    s=pd.read_csv(DATA/'trackS/manifest.csv')
    ids={Path(p).name:i for i,p in enumerate(s.path)}
    rois=pd.read_csv(LABELS/'manual_rois.csv',keep_default_na=False)
    annotations=[row for _,row in rois.iterrows() if row.filename in ids]
    truth=pd.read_csv(OUT/'attribute_predictions.csv',keep_default_na=False)
    specs=read_specs(WORKBOOK)
    products=s.label.to_numpy()
    import hashlib
    from fewshot_pool_transfer import fingerprint
    hashes=np.array([fingerprint(read_image(p)) for p in s.path])
    rows=[]; visual={}
    for arch,model_name in MODELS.items():
        opts={'img_size':128} if arch=='ViT' else {}
        net=timm.create_model(model_name,pretrained=True,num_classes=0,**opts).to(DEVICE).eval()
        with np.load(OUT/f'features_{arch}.npz') as saved:
            feat={k:torch.from_numpy(saved[k]) for k in ('neck','body')}
        adapter=Adapter(feat['neck'].shape[1])
        adapter.load_state_dict(torch.load(OUT/f'{arch}_split0.pt',map_location='cpu',weights_only=True))
        adapter.eval()
        z={k:adapter(x).numpy() for k,x in feat.items()}
        for fold,(tr,te) in enumerate(GroupKFold(n_splits=5).split(s,groups=products)):
            tr=tr[~np.isin(hashes[tr],hashes[te])]
            for part,attrs in ATTRS.items():
                models={}
                for attr in attrs:
                    y=np.array([specs[product_key(p)][attr] for p in products])
                    ix=tr[(y[tr]!='확인 불가') & (y[tr]!=None)]
                    assert len(np.unique(y[ix]))>1
                    models[attr]=LogisticRegression(C=1,class_weight='balanced',max_iter=400).fit(z[part][ix],y[ix])
                for roi in annotations:
                    i=ids[roi.filename];mask,polys=masks(roi,part)
                    if i not in te or not polys:continue
                    im=np.asarray(part_crops(read_image(s.path[i]))[part])
                    batch=tensor(perturb(im,mask),net)
                    raw=torch.cat([F.normalize(net(x.to(DEVICE)),dim=1).cpu() for x in batch.split(16)])
                    features=adapter(raw).numpy()
                    for attr,lr in models.items():
                        flat=truth[(truth.file==roi.filename)&(truth.arch==arch)&(truth.method=='trained')&(truth.attribute==attr)].iloc[0]
                        prob=lr.predict_proba(features); ind=prob[0].argmax()
                        assert lr.classes_[ind]==flat.pred
                        effects=prob[0,ind]-prob[1:65,ind]
                        values=score_map(effects,mask,im)
                        rows.append(dict(file=roi.filename,arch=arch,attribute=attr,exact_roi_drop=prob[0,ind]-prob[-1,ind],**values))
                        v=visual.setdefault((roi.id,attr),dict(im=im,polys=polys,product=products[i],target=flat.target))
                        v[arch]=effects;v[arch+'_label']=flat.pred
    d=pd.DataFrame(rows);d.to_csv(OUT/'roi_per_image.csv',index=False)
    print(d.groupby(['arch','attribute'])[['area','mass','exact_roi_drop']].agg(['size','mean']))
    figure([(1,'Connection(1)'),(11,'Connection(1)'),(1,'Thread Shape'),(11,'Thread Shape')],visual,OUT/'roi_examples.png')

if __name__=='__main__':
    torch.set_num_threads(3)
    main()
