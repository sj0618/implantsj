"""Train and evaluate Track B ViT manufacturer classifiers with predicted attribute tokens."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
import timm
import torch
from torch import nn
from torch.nn import functional as F

from train_trackb_full_holdout import DEST as SOURCE, DEVICE, MODELS, cnn_prefix
from train_part_attribute_vit import tensor

DEST = SOURCE.parent / "trackb_predicted_tokens_20261124"
MODES = ("image", "constant_tokens", "predicted_tokens")
EPOCHS = 5


def read_views(paths):
    views = []
    for path in paths:
        with Image.open(path) as image:
            views.append(np.asarray(image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)))
    return views


class ManufacturerModel(nn.Module):
    def __init__(self, attrs, labels, pretrained):
        super().__init__()
        self.cnn = timm.create_model(MODELS["CNN"], pretrained=pretrained, num_classes=0)
        self.vit = timm.create_model(MODELS["ViT"], pretrained=pretrained, num_classes=0, img_size=128)
        self.attr_heads = nn.ModuleDict({a: nn.Linear(self.cnn.num_features, len(values)) for a, values in attrs.items()})
        self.projections = nn.ModuleDict({a: nn.Linear(len(values), self.vit.num_features) for a, values in attrs.items()})
        self.classifier = nn.Linear(self.vit.num_features, len(labels))
        self.sizes = [len(values) for values in attrs.values()]
        self.register_buffer("mean_probs", torch.zeros(1, sum(self.sizes)))

    @torch.no_grad()
    def encode(self, views):
        device = self.mean_probs.device
        x = tensor(views, self.vit).to(device)
        z = self.vit.norm_pre(self.vit.patch_drop(self.vit._pos_embed(self.vit.patch_embed(x))))
        for block in self.vit.blocks[:-1]:
            z = block(z)
        x = tensor(views, self.cnn).to(device)
        x = cnn_prefix(self.cnn, x).half().float().contiguous()
        x = self.cnn.global_pool(self.cnn.layer4[-1](x))
        probs = torch.cat([head(x).softmax(1) for head in self.attr_heads.values()], dim=1)
        return z.half(), probs

    def classify(self, z, probs, mode):
        z = z.float()
        if mode != "image":
            inputs = self.mean_probs.expand_as(probs) if mode == "constant_tokens" else probs
            tokens = [projection(p) for projection, p in zip(self.projections.values(), inputs.split(self.sizes,1))]
            z = torch.cat([z, torch.stack(tokens, dim=1)], dim=1)
        z = self.vit.blocks[-1](z)
        return self.classifier(self.vit.forward_head(self.vit.norm(z)))

    def forward(self, views):
        return self.classify(*self.encode(views), "predicted_tokens")


def train(epochs=EPOCHS, output=DEST, full_epochs=0):
    output.mkdir(exist_ok=True)
    rows = pd.read_csv(SOURCE / "split.csv", keep_default_na=False)
    tr, te = (np.flatnonzero(rows.split == key) for key in ("train", "test"))
    assert set(rows.component[tr]).isdisjoint(rows.component[te]) and set(rows.digest[tr]).isdisjoint(rows.digest[te])
    cnn, vit = [torch.load(SOURCE / f"{arch}.pt", weights_only=True, map_location="cpu") for arch in ("CNN", "ViT")]
    labels = vit["vocab"]["label"]
    attrs = {a:v for a,v in cnn["vocab"].items() if a != "label" and len(v)>1}
    assert len(attrs) == 8 and set(labels) == set(rows.label[tr])
    torch.manual_seed(42)
    model = ManufacturerModel(attrs, labels, pretrained=True).eval()
    model.cnn.layer4[-1].load_state_dict({k[2:]:v for k,v in cnn["tail"].items() if k.startswith("0.")})
    model.attr_heads.load_state_dict({k:v for k,v in cnn["heads"].items() if not k.startswith("label.")})
    tail = nn.ModuleList([model.vit.blocks[-1], model.vit.norm])
    tail.load_state_dict(vit["tail"])
    model.classifier.load_state_dict({k[6:]:v for k,v in vit["heads"].items() if k.startswith("label.")})
    model.to(DEVICE).requires_grad_(False)
    enc, features = [], []
    for start in range(0,len(rows),32):
        z, p = model.encode(read_views(rows.path.iloc[start:start+32]))
        enc.append(z.cpu())
        features.append(p.cpu())
    enc, features = torch.cat(enc), torch.cat(features)
    assert torch.isfinite(features).all()
    model.mean_probs.copy_(features[tr].mean(0,keepdim=True))
    for p in model.projections.values():
        nn.init.normal_(p.weight,std=.02)
        nn.init.normal_(p.bias,std=.02)
    trainable = nn.ModuleList([tail, model.classifier, model.projections]).requires_grad_(True)
    start_state = {k:v.detach().cpu().clone() for k,v in trainable.state_dict().items()}
    target = torch.tensor([labels.index(v) for v in rows.label], device=DEVICE)
    predictions = rows.loc[te, ["path","component","label"]].copy()
    metrics = []
    def fit(mode, indices, num_epochs, seed):
        rng = np.random.default_rng(seed)
        class_weights = torch.bincount(target[indices], minlength=len(labels)).float().rsqrt()
        opt = torch.optim.AdamW([{"params":tail.parameters(),"lr":1e-5},
                                 {"params":model.classifier.parameters(),"lr":3e-4},
                                 {"params":model.projections.parameters(),"lr":3e-4}],weight_decay=1e-3)
        for epoch in range(num_epochs):
            total_loss = 0.
            for ids in np.array_split(rng.permutation(indices),int(np.ceil(len(indices)/48))):
                logits=model.classify(enc[ids].to(DEVICE),features[ids].to(DEVICE),mode)
                loss=F.cross_entropy(logits,target[ids],weight=class_weights)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total_loss += float(loss.detach())*len(ids)
            history.append({"mode":mode,"images":len(indices),"epoch":epoch+1,"train_loss":total_loss/len(indices)})
            pd.DataFrame(history).to_csv(output/"training.csv",index=False)
            if (epoch+1)%5==0 or epoch+1==num_epochs:
                print(mode,len(indices),epoch+1,round(total_loss/len(indices),4),flush=True)

    def save_and_verify(path, expected):
        torch.save(dict(attrs=attrs,labels=labels,weights={k:v.cpu() for k,v in model.state_dict().items()}),path)
        restored=load_model(path)
        with torch.no_grad():
            actual=restored(read_views(rows.path.iloc[te[:6]])).cpu()
        assert torch.equal(actual.argmax(1),expected.argmax(1)) and torch.allclose(actual,expected,rtol=.01,atol=.03)

    history = []
    for mode in MODES:
        trainable.load_state_dict(start_state)
        fit(mode, tr, epochs, 42)
        with torch.no_grad():
            logits=torch.cat([model.classify(enc[ids].to(DEVICE),features[ids].to(DEVICE),mode).cpu()
                              for ids in np.array_split(te,int(np.ceil(len(te)/48)))])
        guesses=np.asarray(labels)[logits.argmax(1).numpy()]
        predictions[mode]=guesses
        metrics.append(dict(mode=mode,accuracy=accuracy_score(rows.label[te],guesses),
                            macro_f1=f1_score(rows.label[te],guesses,labels=sorted(set(rows.label[te])),average="macro",zero_division=0)))
        if mode == "predicted_tokens":
            save_and_verify(output/"manufacturer.pt", logits[:6])
    predictions.to_csv(output/"predictions.csv",index=False)
    pd.DataFrame(metrics).to_csv(output/"metrics.csv",index=False)
    print(pd.DataFrame(metrics).to_string(index=False),flush=True)
    if full_epochs:
        assert mode == "predicted_tokens"
        fit(mode, np.arange(len(rows)), full_epochs, 43)
        with torch.no_grad():
            expected = model.classify(enc[te[:6]].to(DEVICE),features[te[:6]].to(DEVICE),mode).cpu()
        save_and_verify(output/"manufacturer_all_images.pt",expected)



def load_model(path=DEST/"manufacturer.pt"):
    ck=torch.load(path,weights_only=True,map_location="cpu")
    model=ManufacturerModel(ck["attrs"],ck["labels"],pretrained=False)
    model.load_state_dict(ck["weights"])
    model.labels=ck["labels"]
    return model.to(DEVICE).eval()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--image",type=Path,help="Predict manufacturer from a single image using the trained fusion model")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--full-epochs", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--checkpoint", type=Path, help="Model file for single image inference")
    args=parser.parse_args()
    if args.epochs < 1 or args.full_epochs < 0:
        parser.error("epochs must be positive and full-epochs nonnegative")
    torch.set_num_threads(3)
    if args.image:
        model=load_model(args.checkpoint or args.output/"manufacturer.pt")
        with torch.inference_mode():
            prob=model(read_views([args.image])).softmax(1)[0]
        for i in prob.argsort(descending=True)[:3].tolist():
            print(model.labels[i],float(prob[i]))
    else:
        train(args.epochs, args.output, args.full_epochs)
