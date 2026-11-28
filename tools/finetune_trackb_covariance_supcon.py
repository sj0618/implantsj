"""Paired end-to-end Track B ViT-S/16 SupCon fine-tuning, evaluated with Euclidean prototypes."""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import OAS
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F

from trackb_predicted_tokens import SOURCE, cnn_prefix, load_model, read_views, tensor

OUT = SOURCE.parent / "trackb_vit_full_supcon_20261125"
START = SOURCE.parent / "trackb_predicted_tokens_long_20261124/manufacturer.pt"
SEEDS = (12, 24, 36)
EPOCHS = 2
BATCH = 48
TEMP = 0.1


def prepare_inputs(model, paths, device):
    images, tokens = [], []
    with torch.no_grad():
        for start in range(0, len(paths), BATCH):
            views = read_views(paths.iloc[start:start+BATCH])
            images.append(tensor(views, model.vit))
            x = cnn_prefix(model.cnn, tensor(views, model.cnn).to(device)).half().float().contiguous()
            x = model.cnn.global_pool(model.cnn.layer4[-1](x))
            tokens.append(torch.stack([model.projections[a](head(x).softmax(1))
                                       for a, head in model.attr_heads.items()], dim=1).cpu())
    return torch.cat(images), torch.cat(tokens)


class Embedding(nn.Module):
    def __init__(self, vit):
        super().__init__()
        self.vit = vit
        dim = vit.num_features
        self.head = nn.Sequential(nn.Linear(dim, 96), nn.GELU(), nn.Linear(96, dim))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, tokens):
        v = self.vit
        z = v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x))))
        for block in v.blocks[:-1]:
            z = block(z)
        z = v.blocks[-1](torch.cat([z.half().float(), tokens], dim=1))
        z = F.normalize(v.forward_head(v.norm(z)), dim=1)
        return F.normalize(z + self.head(z), dim=1)


def batches(pools, rng):
    # Keep triples together so every anchor has positives. Include every training image.
    triples = []
    for pool in pools:
        ids = rng.permutation(pool)
        padding = (-len(ids)) % 3
        if padding:
            ids = np.r_[ids, rng.choice(ids[:len(ids)-len(ids)%3], padding, replace=False)]
        triples.extend(ids.reshape(-1, 3))
    triples = np.asarray(triples)
    ordered = triples[rng.permutation(len(triples))]
    return [chunk.ravel() for chunk in np.array_split(ordered, int(np.ceil(len(triples)/(BATCH//3))))]


def contrastive(z, y, white):
    u = z if white is None else z @ white
    sq = u.square().sum(1)
    logits = -(sq[:,None] + sq[None,:] - 2*u@u.T)/(2*TEMP)
    diagonal = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positives = (y[:,None] == y[None,:]) & ~diagonal
    logp = logits.masked_fill(diagonal,-torch.inf).log_softmax(1)
    return -(logp.masked_fill(~positives,0).sum(1) / positives.sum(1)).mean()


def run():
    OUT.mkdir(exist_ok=True)
    rows = pd.read_csv(SOURCE/"split.csv",keep_default_na=False)
    tr, te = (np.flatnonzero(rows.split==s) for s in ("train","test"))
    assert len(tr)==5594 and len(te)==1399 and set(rows.digest[tr]).isdisjoint(rows.digest[te])
    assert set(rows.component[tr]).isdisjoint(rows.component[te])
    labels, y = np.unique(rows.label, return_inverse=True)
    pools = [tr[y[tr]==j] for j in range(len(labels))]
    source = load_model(START)
    device = next(source.parameters()).device
    images, tokens = prepare_inputs(source,rows.path,device)
    vit = source.vit
    del source
    initial = {k:v.detach().cpu().clone() for k,v in vit.state_dict().items()}
    targets = torch.tensor(y,device=device)
    rows_out = rows.iloc[te][["path","component","label"]].copy()
    metrics = []
    training = []

    @torch.no_grad()
    def embed(model, indices):
        model.eval()
        return torch.cat([model(images[ix].to(device),tokens[ix].to(device)).cpu()
                          for ix in np.array_split(indices, int(np.ceil(len(indices)/BATCH)))])

    def evaluate(model, name, seed):
        all_z = embed(model, np.arange(len(rows)))
        centers = torch.stack([all_z[pool].mean(0) for pool in pools])
        pred = torch.cdist(all_z[te], centers).argmin(1).numpy()
        rows_out[f"{name}_{seed}"] = labels[pred]
        rec = dict(loss=name,seed=seed,correct=int((pred==y[te]).sum()),accuracy=float((pred==y[te]).mean()),
                   macro_f1=f1_score(y[te],pred,labels=np.unique(y[te]),average="macro",zero_division=0))
        metrics.append(rec)
        pd.DataFrame(metrics).to_csv(OUT/"metrics.csv",index=False)
        rows_out.to_csv(OUT/"predictions.csv",index=False)
        print(rec,flush=True)
        return all_z[tr]

    z = evaluate(Embedding(vit).to(device), "initial", 0)
    res = z.clone()
    for j in range(len(labels)):
        mask = y[tr]==j
        res[mask] -= z[mask].mean(0)
    c = OAS(assume_centered=True).fit(res.numpy()).covariance_
    ev,vec = np.linalg.eigh(c.astype(np.float64))
    white = torch.from_numpy(((vec/np.sqrt(ev))@vec.T).astype(np.float32))
    centered = z-z.mean(0)
    white = (white * (centered.norm()/(centered@white).norm())).to(device)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        epoch_batches = [batches(pools,rng) for _ in range(EPOCHS)]
        assert all(set(np.concatenate(epoch))==set(tr) for epoch in epoch_batches)
        for name in ("supcon","cov_supcon"):
            torch.manual_seed(seed)
            vit.load_state_dict(initial)
            model = Embedding(vit).to(device)
            model.requires_grad_(True).train()
            opt = torch.optim.AdamW([{"params":vit.parameters(),"lr":1e-5},
                                     {"params":model.head.parameters(),"lr":3e-4}],weight_decay=.001)
            for epoch, groups in enumerate(epoch_batches, start=1):
                loss_sum = torch.zeros((), device=device)
                for ix in groups:
                    out = model(images[ix].to(device),tokens[ix].to(device))
                    loss = contrastive(out,targets[ix],white if name=="cov_supcon" else None)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    loss_sum += loss.detach()
                mean_loss = float(loss_sum/len(groups))
                assert np.isfinite(mean_loss)
                training.append(dict(loss=name,seed=seed,epoch=epoch,updates=len(groups),unique_images=len(tr),
                                     train_loss=mean_loss))
                pd.DataFrame(training).to_csv(OUT/"training.csv",index=False)
                print(name,seed,"epoch",epoch,mean_loss,flush=True)
            for key in ["patch_embed.proj.weight",*[f"blocks.{j}.attn.qkv.weight" for j in range(len(vit.blocks))]]:
                assert not torch.equal(vit.state_dict()[key].detach().cpu(), initial[key]),key
            evaluate(model,name,seed)
            torch.save(dict(weights={k:v.detach().cpu() for k,v in model.state_dict().items()},
                            source=str(START),loss=name,seed=seed),OUT/f"{name}_{seed}.pt")
    (OUT/"setup.json").write_text(json.dumps(dict(source=str(START),seeds=SEEDS,epochs=EPOCHS,
        lr_vit=1e-5,lr_head=3e-4,temp=TEMP,train=len(tr),test=len(te),train_classes=len(labels),
        scored_classes=len(np.unique(y[te])),device=str(device),frozen="CNN and attribute token projections",
        covariance="OAS on initial class-centered normalized train embeddings, held fixed",
        decision="Euclidean to arithmetic class means of normalized embeddings"),indent=2))


if __name__ == "__main__":
    torch.set_num_threads(3)
    run()
