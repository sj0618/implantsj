"""CLS 벡터 대신 패치 토큰으로 비교하면 unseen few-shot이 나아지는가 (로컬 Track B 크롭, 2026-11-14).

  python tools/patch_matching_local.py run --backbone vits     # 사전학습 ViT-S/16 (11·12장과 같은 모델, 학습 없음)
  python tools/patch_matching_local.py run --backbone dinov2   # 사전학습 DINOv2 ViT-B/14, 입력 224
  python tools/patch_matching_local.py run --backbone vits --parts  # 주축 정렬과 부위별 매칭
  python tools/patch_matching_local.py run --backbone vits --parts --quality  # 등록 영상의 부위별 품질 반영
  python tools/patch_matching_local.py selfcheck

학습은 하지 않는다. unseen 클래스끼리만, 클래스당 support K장(서로 다른 원본 영상)으로 판정한다.
분할·gallery/query 나눔은 tools/seen_cov_transfer_local.py 것을 그대로 쓴다.
특징은 메모리에만 두고 저장하지 않는다(패치 토큰은 2×2 평균으로 줄여 float16).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seen_cov_transfer_local as base  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "patch_matching_20261114"
BACKBONES = {"vits": "vit_small_patch16_224.augreg_in21k_ft_in1k", "dinov2": "vit_base_patch14_dinov2.lvd142m"}
SHOTS = (5, 10)
EPISODES = 20
QUERY_CAP = 50  # 클래스당 query 상한(고정 표본). 큰 클래스가 정확도를 지배하지 않게 하고 계산량을 줄인다


def nn_patch_score(q, s):
    """q:(nq,T,d), s:(m,d) 모두 L2 정규화. query 패치마다 클래스 support 패치 중 최대 cosine → 패치 평균."""
    nq, t, d = q.shape
    return (q.reshape(-1, d) @ s.T).max(1).values.reshape(nq, t).mean(1)


def aligned_patch_score(q, proto):
    """q:(nq,T,d), proto:(T,d) 정규화. 같은 위치 패치끼리 cosine → 위치 평균."""
    return (q * proto[None]).sum(-1).mean(1)


def extract(backbone, stride=1, use_parts=False, use_quality=False):
    import timm
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms as T

    rows = list(csv.DictReader(base.MANIFEST.open()))
    idx = list(range(0, len(rows), stride))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = timm.create_model(BACKBONES[backbone], pretrained=True, num_classes=0, img_size=224).eval().to(dev)
    cfg = timm.data.resolve_data_config({}, model=model)
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
    cls, gap, tok, aligned_tok, region_flags, width_ratios = [], [], [], [], [], []
    quality_stats = []
    batch_size = 32 if use_parts else 128
    dataset = base.CropDataset(rows, idx, tf, {})
    if use_parts:
        from PIL import Image
        from implant_patch_alignment import align_crop, region_tokens
        import unet_implant_seg_local as seg

        segmenter = seg.make_model().eval()
        checkpoint = torch.load(seg.OUT / "unet_resnet18.pt", map_location="cpu", weights_only=True)
        segmenter.load_state_dict(checkpoint)
        dataset = base.CropDataset(rows, idx, AlignmentInput(tf), {})

    def features(images):
        f = model.forward_features(images.to(dev)).float()
        p = f[:, model.num_prefix_tokens:]
        side = int(p.shape[1] ** 0.5)
        grid = p.transpose(1, 2).reshape(len(p), -1, side, side)
        pooled = torch.nn.functional.avg_pool2d(grid, 2)
        return f[:, 0], p.mean(1), pooled.flatten(2).transpose(1, 2)

    with torch.no_grad():
        offset = 0
        for x, _ in DataLoader(dataset, batch_size=batch_size, num_workers=4 if use_parts else 6):
            if use_parts:
                x, mask_inputs = x
                masks = (segmenter(mask_inputs.to(dev))[:, 0] > 0).cpu().numpy()
                aligned, regions = [], []
                for row_idx, mask in zip(idx[offset:offset + len(x)], masks):
                    with Image.open(rows[row_idx]["path"]) as image:
                        crop, region, ratio, quality = align_crop(np.asarray(image.convert("RGB")), mask,
                                                                  measure_quality=use_quality)
                    aligned.append(tf(Image.fromarray(crop)))
                    regions.append(region)
                    width_ratios.append(ratio)
                    if use_quality:
                        quality_stats.append(np.full((3, 2), np.nan, dtype=np.float32) if quality is None else quality)
                _, _, tokens = features(torch.stack(aligned))
                aligned_tok.append(tokens.cpu().numpy().astype(np.float16))
                region_flags.append(region_tokens(torch.from_numpy(np.stack(regions)), int(tokens.shape[1] ** 0.5)).numpy())
                offset += len(x)
                if offset % 1024 == 0 or offset == len(idx):
                    print(f"aligned features: {offset}/{len(idx)}", flush=True)
            c, g, t = features(x)
            cls.append(c.cpu().numpy())
            gap.append(g.cpu().numpy())
            tok.append(t.cpu().numpy().astype(np.float16))
    parts = (np.concatenate(aligned_tok), np.concatenate(region_flags), np.asarray(width_ratios)) if use_parts else None
    quality = np.stack(quality_stats) if use_quality else None
    return np.array(idx), np.concatenate(cls), np.concatenate(gap), np.concatenate(tok), parts, quality


class AlignmentInput:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image):
        import torch
        from PIL import Image
        from unet_implant_seg_local import SIZE

        gray = image.convert("L").resize((SIZE, SIZE), Image.BILINEAR)
        return self.transform(image), torch.from_numpy(np.asarray(gray, dtype=np.float32) / 255)[None]


def cmd_run(args):
    import torch
    import torch.nn.functional as F

    idx, cls, gap, tok, parts, quality = extract(args.backbone, args.stride, args.parts, args.quality)
    print(f"features: cls {cls.shape} gap {gap.shape} tokens {tok.shape}", flush=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    norm = lambda a: F.normalize(torch.as_tensor(np.asarray(a, dtype=np.float32)), dim=-1)  # noqa: E731
    vec = {"cls": norm(cls), "patch_mean": norm(gap)}
    vec["cls+patch_mean"] = F.normalize(torch.cat([vec["cls"], vec["patch_mean"]], 1), dim=-1)
    if parts is not None:
        import json
        from implant_patch_alignment import gallery_quality_weights, region_scores

        aligned, flags, ratios = parts
        coverage = {
            "images": len(idx),
            "usable_mask": int(np.isfinite(ratios).sum()),
            "ambiguous_end_width_ratio_ge_0_90": int((ratios >= 0.90).sum()),
            "region_tokens_present": dict(zip(("neck", "body", "apex"), flags.any(axis=1).sum(axis=0).tolist())),
        }
        if quality is not None:
            coverage["regions_touching_crop_border"] = dict(zip(("neck", "body", "apex"), (quality[:, :, 1] > 0).sum(axis=0).tolist()))
        print(f"alignment coverage: {coverage}", flush=True)
    out = []
    for split in range(5):
        rows, roles = base.load_split(split)
        roles = roles[idx]
        y = np.array([rows[i]["label"] for i in idx])
        g = np.array([rows[i]["group"] for i in idx])
        rng = np.random.default_rng(0)
        ga_all, qu_all = np.flatnonzero(roles == "unseen_gallery"), np.flatnonzero(roles == "unseen_query")
        if parts is not None:
            overlap = np.intersect1d(g[ga_all], g[qu_all])
            ga_all = ga_all[~np.isin(g[ga_all], overlap)]
            print(f"split={split} removed {len(overlap)} overlapping gallery groups", flush=True)
        if quality is not None:
            domains = np.array([rows[idx[i]]["domain"] for i in ga_all])
            weights = np.ones((len(idx), 3), dtype=np.float32)
            weights[ga_all] = gallery_quality_weights(quality[ga_all], domains)
        for K in SHOTS:
            ok = [c for c in sorted(set(y[ga_all]) & set(y[qu_all])) if len(set(g[ga_all][y[ga_all] == c])) >= K]
            if len(ok) < 2:
                continue
            qi = np.concatenate([rng.permutation(qu_all[y[qu_all] == c])[:QUERY_CAP] for c in ok])
            qy = y[qi]
            q_tok = norm(tok[qi]).to(dev)
            res = {m: [] for m in ("cls", "patch_mean", "cls+patch_mean", "patch_nn", "patch_aligned")}
            if parts is not None:
                q_aligned = norm(aligned[qi]).to(dev)
                q_regions = torch.from_numpy(flags[qi]).to(dev)
                res.update(aligned_foreground=[], aligned_parts=[])
            if quality is not None:
                res["aligned_parts_quality"] = []
            for _ in range(EPISODES):
                sup = {}
                for c in ok:
                    first = {}
                    for i in rng.permutation(ga_all[y[ga_all] == c]):
                        first.setdefault(g[i], i)
                    sup[c] = rng.choice(list(first.values()), K, replace=False)
                scores = {m: [] for m in res}
                for c in ok:
                    support = sup[c]
                    for m in vec:
                        proto = F.normalize(vec[m][support].mean(0), dim=0)
                        scores[m].append(vec[m][qi] @ proto)
                    s_tok = norm(tok[support]).to(dev)                                   # (K, T, d)
                    nn_score = nn_patch_score(q_tok, s_tok.flatten(0, 1))
                    scores["patch_nn"].append(nn_score.cpu())
                    scores["patch_aligned"].append(aligned_patch_score(q_tok, F.normalize(s_tok.mean(0), dim=-1)).cpu())
                    if parts is not None:
                        s_tok = norm(aligned[support]).flatten(0, 1)
                        s_regions = torch.from_numpy(flags[support]).flatten(0, 1)
                        fg = s_regions.any(dim=-1)
                        support_weights = None
                        if quality is not None:
                            support_weights = torch.from_numpy(weights[support]).repeat_interleave(q_aligned.shape[1], dim=0)
                            support_weights = support_weights[fg].to(dev)
                        foreground, regional, weighted = region_scores(q_aligned, s_tok[fg].to(dev), q_regions,
                                                                        s_regions[fg].to(dev), nn_score, support_weights)
                        scores["aligned_foreground"].append(foreground.cpu())
                        scores["aligned_parts"].append(regional.cpu())
                        if weighted is not None:
                            scores["aligned_parts_quality"].append(weighted.cpu())
                for m, s in scores.items():
                    pred = np.array(ok)[torch.stack(s, 1).argmax(1).numpy()]
                    res[m].append(base.acc_f1(qy, pred, ok))
            for m, v in res.items():
                a, f = np.mean(v, axis=0)
                out.append(dict(backbone=args.backbone, split=split, shots=K, way=len(ok), n_query=len(qi), method=m,
                                acc=float(a), f1=float(f)))
            print(f"split={split} K={K} way={len(ok)} nq={len(qi)} " +
                  " ".join(f"{m}={np.mean(v, axis=0)[0]:.3f}" for m, v in res.items()), flush=True)
    if args.stride > 1:
        return
    output = OUT.with_name("patch_matching_parts_20261120") if args.parts else OUT
    if args.quality:
        output = OUT.with_name("patch_matching_quality_20261120")
    output.mkdir(parents=True, exist_ok=True)
    if parts is not None:
        (output / f"coverage_{args.backbone}.json").write_text(json.dumps(coverage, indent=2) + "\n")
    with (output / f"results_{args.backbone}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote results_{args.backbone}.csv ({len(out)} rows)")


def selfcheck():
    import torch
    import torch.nn.functional as F

    torch.manual_seed(0)
    q = F.normalize(torch.randn(3, 4, 6), dim=-1)
    assert torch.allclose(nn_patch_score(q, q[1]), torch.tensor([nn_patch_score(q[:1], q[1])[0], 1.0, nn_patch_score(q[2:], q[1])[0]]))
    assert torch.allclose(aligned_patch_score(q, q[2])[2], torch.tensor(1.0))
    manual = sum(float(q[0, t] @ q[2, t]) for t in range(4)) / 4
    assert abs(float(aligned_patch_score(q, q[2])[0]) - manual) < 1e-6
    # 패치 순서를 섞어도 nn 점수는 같고(위치 무관), aligned 점수는 달라진다
    perm = torch.tensor([3, 2, 1, 0])
    assert torch.allclose(nn_patch_score(q[:, perm], q[1]), nn_patch_score(q, q[1]))
    assert not torch.allclose(aligned_patch_score(q[:, perm], q[2]), aligned_patch_score(q, q[2]))
    print("selfcheck ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--backbone", choices=list(BACKBONES), required=True)
    r.add_argument("--stride", type=int, default=1, help="동작 확인용: N장마다 1장만 쓰고 저장하지 않는다")
    r.add_argument("--parts", action="store_true", help="긴 축 정렬 후 같은 부위끼리 비교하는 실험 추가")
    r.add_argument("--quality", action="store_true", help="부위별 흐림 및 크롭 경계 접촉을 등록 점수에 반영")
    sub.add_parser("selfcheck")
    args = ap.parse_args()
    if args.cmd == "run" and args.quality and not args.parts:
        r.error("--quality requires --parts")
    cmd_run(args) if args.cmd == "run" else selfcheck()
