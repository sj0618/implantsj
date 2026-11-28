"""Audit attribute support using the Track B split, product workbook and Track S labels."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fewshot_pool_transfer import DATA, fingerprint, read_image
from trackb_predicted_tokens import DEST as SHORT_RUN, SOURCE, load_model, read_views
from train_part_attribute_cnn import ATTRIBUTES, WORKBOOK, product_key, read_specs

OUT = SOURCE.parent / "trackb_feature_coverage_20261124"
MODEL = SHORT_RUN.parent / "trackb_predicted_tokens_long_20261124/manufacturer_all_images.pt"


def main():
    OUT.mkdir(exist_ok=True)
    b = pd.read_csv(SOURCE / "split.csv", keep_default_na=False)
    s = pd.read_csv(DATA / "trackS/manifest.csv")
    crops = pd.read_csv(DATA / "trackB/manifest_crop.csv")
    excel = pd.DataFrame.from_dict(read_specs(WORKBOOK), orient="index")
    labels = b[b["product"] != ""]
    tr = b[b.split == "train"]
    known = labels[labels.split == "train"]
    st = excel.loc[s.label.map(product_key)].reset_index(drop=True)
    assert not set(b.digest).intersection(fingerprint(read_image(p)) for p in s.path)
    tables = {"B_full": b, "B_train": tr, "B_test": b[b.split == "test"], "B_linked_train": known,
              "B_linked_test": labels[labels.split == "test"], "B_crops": crops}
    for field in ("domain", "label"):
        pd.concat({name:d[field].value_counts() for name,d in tables.items()},axis=1).fillna(0).astype(int).to_csv(OUT / f"{field}_counts.csv")
    count_tables = dict(excel_products=excel, B_train_images=known, B_test_images=labels[labels.split=="test"], S_images=st)
    counts = []
    for attr in ATTRIBUTES:
        counts.append(pd.concat({name:d[attr].fillna("(missing)").value_counts() for name,d in count_tables.items()},axis=1).fillna(0).astype(int).rename_axis("value").reset_index().assign(attribute=attr))
    pd.concat(counts).to_csv(OUT/"feature_values.csv",index=False)
    pd.concat({"B_train":known["product"].value_counts(),"B_test":labels[labels.split=="test"]["product"].value_counts(),
               "S_images":s.label.map(product_key).value_counts()},axis=1).reindex(excel.index).fillna(0).astype(int).rename_axis("product").to_csv(OUT/"products.csv")
    model = load_model(MODEL)
    attrs = torch.load(MODEL, weights_only=True,map_location="cpu")["attrs"]
    rows=[]
    predictions=[]
    with torch.no_grad():
        for ix in range(0,len(s),32):
            _,p=model.encode(read_views(s.path[ix:ix+32]))
            predictions.append(p.cpu())
    by_attr = torch.cat(predictions).split(model.sizes,dim=1)
    for (attr,vocab),p in zip(attrs.items(),by_attr):
        guess=np.asarray(vocab)[p.argmax(1)]
        assert set(vocab)==set(known.loc[~known[attr].isin(["","확인 불가"]),attr])
        for i,(truth,yhat) in enumerate(zip(st[attr],guess)):
            rows.append(dict(path=s.path[i], product=s.label[i],attribute=attr,truth=truth,
                             supported=truth in vocab,predicted=yhat))
    pred=pd.DataFrame(rows)
    pred.to_csv(OUT/"trackS_attribute_predictions.csv",index=False)
    ok=pred.truth==pred.predicted
    print(pred.assign(hit=ok).groupby("attribute").agg(n=("hit","size"),supported=("supported","sum"),correct=("hit","sum")))
    for name,d in {"excel":excel,"S":st}.items():
        support=np.array([d[a].isin(v).to_numpy() for a,v in attrs.items()])
        complete=d[list(attrs)].apply(lambda col:col.notna() & ~col.isin(["","확인 불가"])).all(axis=1)
        print(name, 'complete',sum(complete),'all in vocabulary',support.all(0).sum(), 'known out-of-vocab',sum(np.any(np.array([d[a].notna() & ~d[a].isin(["","확인 불가",*v]) for a,v in attrs.items()]),axis=0)))
    print('feature subset overlap S products',len(set(known['product']) & set(s.label.map(product_key))))
    print('extra Excel products with Track S',len(set(s.label.map(product_key))-set(known['product'])))
    print(pd.read_csv(OUT/'domain_counts.csv').to_string(index=False))


if __name__ == "__main__":
    main()
