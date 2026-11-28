"""임플란트 부위(coronal / body / apex) 분할 U-Net (2026-11-14).

  python tools/unet_implant_parts_local.py train
  python tools/unet_implant_parts_local.py paint

부위 라벨은 사람이 칠한 것이 아니라 규칙으로 만든다: 몸체 마스크의 주축(PCA)을 따라 t∈[0,1]로 펴고,
넓은 쪽 끝을 coronal로 본다(방향 판정). t<0.20 coronal(1), 0.20~0.85 body(2), >=0.85 apex(3), 배경 0.
경계 비율은 임의 값이다. 11label은 기존 seg_masks로 라벨을 만들고, 그 U-Net으로 다른 폴더를 칠한다.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unet_implant_seg_local as base  # noqa: E402

OUT = base.OUT.parent / "unet_implant_parts_20261114"
CUT = (0.20, 0.85)
NAMES = ["bg", "coronal", "body", "apex"]
COLORS = np.array([[0, 0, 0], [255, 0, 0], [0, 200, 0], [0, 100, 255]], dtype=np.uint8)


def parts_from_mask(m):
    """m: HxW bool -> (HxW int64 라벨, 방향 확신도 = 좁은 끝/넓은 끝 폭 비)."""
    lab = np.zeros(m.shape, np.int64)
    ys, xs = np.nonzero(m)
    if len(ys) < 50:
        return lab, 1.0
    P = np.stack([xs, ys], 1).astype(np.float32)
    c = P.mean(0)
    w, v = np.linalg.eigh(np.cov((P - c).T))
    ax, perp = v[:, 1], v[:, 0]
    t = (P - c) @ ax
    t = (t - t.min()) / max(t.max() - t.min(), 1e-6)
    s = (P - c) @ perp
    w0 = s[t < 0.25].std() + 1e-6
    w1 = s[t > 0.75].std() + 1e-6
    if w0 < w1:  # 넓은 쪽을 t=0(coronal)으로
        t = 1 - t
    conf = min(w0, w1) / max(w0, w1)
    lab[ys, xs] = np.where(t < CUT[0], 1, np.where(t < CUT[1], 2, 3))
    return lab, float(conf)


class DS(torch.utils.data.Dataset):
    def __init__(self, items, aug):
        self.x = [base.load_img(i) for i, _ in items]
        self.y = []
        for _, m in items:
            mk = np.asarray(Image.open(m).convert("L").resize((base.SIZE, base.SIZE), Image.BILINEAR)) / 255.0 > 0.5
            self.y.append(torch.from_numpy(parts_from_mask(mk)[0]))
        self.aug = aug

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x, y = self.x[i], self.y[i]
        if self.aug:
            if random.random() < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if random.random() < 0.5:
                x, y = x.flip(-2), y.flip(-2)
            x = (x * random.uniform(0.8, 1.2) + random.uniform(-0.1, 0.1)).clamp(0, 1)
        return x, y


def make_model():
    import segmentation_models_pytorch as smp
    return smp.Unet("resnet18", encoder_weights=None, in_channels=1, classes=4).to(base.DEV)


@torch.no_grad()
def evaluate(model, dl):
    model.eval()
    inter = torch.zeros(4); union = torch.zeros(4)
    for x, y in dl:
        p = model(x.to(base.DEV)).argmax(1).cpu()
        for k in range(4):
            inter[k] += ((p == k) & (y == k)).sum(); union[k] += ((p == k) | (y == k)).sum()
    iou = (inter / union.clamp(min=1)).tolist()
    return {"iou": dict(zip(NAMES, iou)), "mean_iou_fg": sum(iou[1:]) / 3}


def train(a):
    OUT.mkdir(parents=True, exist_ok=True)
    random.seed(0); torch.manual_seed(0)
    dls = {s: torch.utils.data.DataLoader(DS(base.pairs(s), s == "train"), batch_size=16, shuffle=s == "train")
           for s in ("train", "valid", "test")}
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    best, log = -1, []
    for ep in range(a.epochs):
        model.train()
        for x, y in dls["train"]:
            loss = F.cross_entropy(model(x.to(base.DEV)), y.to(base.DEV))
            opt.zero_grad(); loss.backward(); opt.step()
        v = evaluate(model, dls["valid"])
        log.append({"epoch": ep + 1, "valid_mean_iou_fg": v["mean_iou_fg"]})
        print(log[-1], flush=True)
        if v["mean_iou_fg"] > best:
            best = v["mean_iou_fg"]; torch.save(model.state_dict(), OUT / "unet_parts.pt")
    model.load_state_dict(torch.load(OUT / "unet_parts.pt"))
    # 규칙 방향 판정 확신도 분포 (11label 전체)
    confs = []
    for s in ("train", "valid", "test"):
        for _, m in base.pairs(s):
            mk = np.asarray(Image.open(m).convert("L").resize((base.SIZE, base.SIZE))) / 255.0 > 0.5
            confs.append(parts_from_mask(mk)[1])
    confs = np.array(confs)
    res = {"valid": evaluate(model, dls["valid"]), "test": evaluate(model, dls["test"]), "epochs": a.epochs,
           "cut": CUT, "labels": "규칙 라벨(주축 3분할), 사람 정답 아님",
           "orientation_conf": {"n": len(confs), "ratio_gt_0.9(방향 모호)": float((confs > 0.9).mean()),
                                "ratio_gt_0.8": float((confs > 0.8).mean())}, "log": log}
    (OUT / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print({k: res[k] for k in ("valid", "test", "orientation_conf")})


@torch.no_grad()
def paint(a):
    model = make_model(); model.load_state_dict(torch.load(OUT / "unet_parts.pt")); model.eval()
    summary = {}
    for d in base.PAINT_DIRS:
        root = base.DATA / d
        files = [p for p in sorted(root.rglob("*")) if p.suffix.lower() in base.EXT and "mask" not in str(p.relative_to(root)).lower()]
        if a.limit:
            files = files[: a.limit]
        frac = []
        for i in range(0, len(files), 32):
            chunk = files[i:i + 32]
            pr = model(torch.stack([base.load_img(p) for p in chunk]).to(base.DEV)).argmax(1).cpu().numpy().astype(np.uint8)
            for p, pm in zip(chunk, pr):
                w, h = Image.open(p).size
                dst = OUT / "masks" / d / p.relative_to(root).with_suffix(".png")
                dst.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pm).resize((w, h), Image.NEAREST).save(dst)
                fg = max((pm > 0).sum(), 1)
                frac.append([(pm == k).sum() / fg for k in (1, 2, 3)])
        summary[d] = {"n": len(files), "part_fraction_mean(coronal,body,apex)": np.mean(frac, 0).round(3).tolist()}
        print(d, summary[d], flush=True)
        pick = random.Random(0).sample(files, min(8, len(files)))
        tiles = []
        for p in pick:
            im = np.asarray(Image.open(p).convert("RGB").resize((160, 160)))
            m = np.asarray(Image.open(OUT / "masks" / d / p.relative_to(base.DATA / d).with_suffix(".png")).resize((160, 160), Image.NEAREST))
            ov = np.where((m > 0)[..., None], (0.5 * im + 0.5 * COLORS[m]).astype(np.uint8), im)
            tiles.append(np.vstack([im, ov]))
        Image.fromarray(np.hstack(tiles)).save(OUT / f"sheet_{d}.png")
    (OUT / "paint_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--epochs", type=int, default=30)
    p = sub.add_parser("paint"); p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"train": train, "paint": paint}[a.cmd](a)
