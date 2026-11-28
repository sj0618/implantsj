"""로컬 크롭 이미지의 임플란트 몸체를 U-Net으로 칠한다 (2026-11-14).

  python tools/unet_implant_seg_local.py train            # 11label 기존 seg_masks로 U-Net 학습, valid/test IoU 기록
  python tools/unet_implant_seg_local.py paint            # 학습된 U-Net으로 로컬 크롭 폴더 전체 칠하기 + 확인용 시트

라벨 주의: seg_masks/*_pred.png는 사람이 칠한 정답이 아니라 이전에 만든 예측 마스크(출처 미확인)다.
따라서 IoU는 "정확도"가 아니라 그 마스크와의 일치도다. 새 출력만 만들고 기존 파일은 건드리지 않는다.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DATA = Path("/Users/yunseojune/TRIA_LAB/implant_project/data")
SRC = DATA / "11label_crop_final_8_1_1"
PAINT_DIRS = ["11label_crop_final_8_1_1", "7label_cropped", "7label_0721_cropped",
              "Bego_Bicon_ITI_3label_cropped", "implant_yolo26_12label_cropped", "realyolo26_cropped"]
OUT = Path(__file__).resolve().parents[1] / "outputs" / "unet_implant_seg_20261114"
SIZE = 256
EXT = {".jpg", ".jpeg", ".png", ".bmp"}
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def load_img(p):
    im = Image.open(p).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0)[None]


def pairs(split):
    out = []
    for img in sorted((SRC / split).rglob("*")):
        if img.suffix.lower() not in EXT:
            continue
        m = SRC / "seg_masks" / split / img.parent.name / f"{img.stem}_pred.png"
        if m.exists():
            out.append((img, m))
    return out


class DS(torch.utils.data.Dataset):
    def __init__(self, items, aug):
        self.x = [load_img(i) for i, _ in items]
        self.y = [(torch.from_numpy(np.asarray(Image.open(m).convert("L").resize((SIZE, SIZE), Image.BILINEAR)) / 255.0 > 0.5)
                   .float()[None]) for _, m in items]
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
    # 가중치 다운로드 없이 처음부터 학습 (encoder_weights=None)
    return smp.Unet("resnet18", encoder_weights=None, in_channels=1, classes=1).to(DEV)


def iou(logit, y):
    p = (logit > 0).float()
    inter = (p * y).sum((1, 2, 3))
    union = ((p + y) > 0).float().sum((1, 2, 3))
    return (inter / union.clamp(min=1)).cpu()


@torch.no_grad()
def evaluate(model, dl):
    model.eval()
    s = []
    for x, y in dl:
        s.append(iou(model(x.to(DEV)), y.to(DEV)))
    s = torch.cat(s)
    return {"mean_iou": float(s.mean()), "median_iou": float(s.median()), "min_iou": float(s.min()), "n": len(s)}


def train(a):
    OUT.mkdir(parents=True, exist_ok=True)
    random.seed(0); torch.manual_seed(0)
    dls = {s: torch.utils.data.DataLoader(DS(pairs(s), s == "train"), batch_size=16, shuffle=s == "train") for s in ("train", "valid", "test")}
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    best, log = -1, []
    for ep in range(a.epochs):
        model.train()
        for x, y in dls["train"]:
            x, y = x.to(DEV), y.to(DEV)
            lg = model(x)
            p = torch.sigmoid(lg)
            dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
            loss = F.binary_cross_entropy_with_logits(lg, y) + dice
            opt.zero_grad(); loss.backward(); opt.step()
        v = evaluate(model, dls["valid"])
        log.append({"epoch": ep + 1, "loss": float(loss), **{f"valid_{k}": x for k, x in v.items()}})
        print(log[-1], flush=True)
        if v["mean_iou"] > best:
            best = v["mean_iou"]
            torch.save(model.state_dict(), OUT / "unet_resnet18.pt")
    model.load_state_dict(torch.load(OUT / "unet_resnet18.pt"))
    res = {"valid": evaluate(model, dls["valid"]), "test": evaluate(model, dls["test"]), "epochs": a.epochs,
           "device": DEV, "size": SIZE, "labels": "기존 seg_masks pred (사람 정답 아님)", "log": log}
    (OUT / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print({k: res[k] for k in ("valid", "test")})


@torch.no_grad()
def paint(a):
    model = make_model()
    model.load_state_dict(torch.load(OUT / "unet_resnet18.pt"))
    model.eval()
    summary = {}
    for d in PAINT_DIRS:
        root = DATA / d
        files = [p for p in sorted(root.rglob("*")) if p.suffix.lower() in EXT and "mask" not in str(p.relative_to(root)).lower()]
        if a.limit:
            files = files[: a.limit]
        ratios = []
        for i in range(0, len(files), 32):
            chunk = files[i:i + 32]
            pr = torch.sigmoid(model(torch.stack([load_img(p) for p in chunk]).to(DEV))).cpu()
            for p, pm in zip(chunk, pr):
                w, h = Image.open(p).size
                m = Image.fromarray((pm[0].numpy() * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
                dst = OUT / "masks" / d / p.relative_to(root).with_suffix(".png")
                dst.parent.mkdir(parents=True, exist_ok=True)
                m.save(dst)
                ratios.append(float((np.asarray(m) > 127).mean()))
        summary[d] = {"n": len(files), "fg_ratio_mean": float(np.mean(ratios)) if ratios else None,
                      "fg_ratio_lt_1pct": sum(r < 0.01 for r in ratios)}
        print(d, summary[d], flush=True)
        # 확인용 시트: 무작위 8장 (원본 / 칠한 결과)
        rng = random.Random(0)
        pick = rng.sample(files, min(8, len(files)))
        tiles = []
        for p in pick:
            im = Image.open(p).convert("RGB").resize((160, 160))
            m = np.asarray(Image.open(OUT / "masks" / d / p.relative_to(root).with_suffix(".png")).resize((160, 160))) > 127
            ov = np.asarray(im).copy(); ov[m] = (0.5 * ov[m] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
            tiles.append(np.vstack([np.asarray(im), ov]))
        Image.fromarray(np.hstack(tiles)).save(OUT / f"sheet_{d}.png")
    (OUT / "paint_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--epochs", type=int, default=30)
    p = sub.add_parser("paint"); p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"train": train, "paint": paint}[a.cmd](a)
