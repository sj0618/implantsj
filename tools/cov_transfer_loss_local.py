"""공분산 전이 손실 시험 + 원인 분석 (로컬 Track B 크롭, 2026-11-14).

  python tools/cov_transfer_loss_local.py train --split 0 --arm ce    # CE만 (클래스 균형 배치)
  python tools/cov_transfer_loss_local.py train --split 0 --arm ct    # CE + 공분산 전이 손실
  python tools/cov_transfer_loss_local.py train --split 0 --arm iso   # CE + 같은 손실, 공분산 모양만 등방(대조군)
  python tools/cov_transfer_loss_local.py eval                        # 위 임베딩 평가 → results.csv
  python tools/cov_transfer_loss_local.py analyze                     # 11장 임베딩(epoch 0/1/5)으로 원인 분석 → analysis.csv

데이터 분할·평가는 tools/seen_cov_transfer_local.py 것을 그대로 쓴다.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seen_cov_transfer_local as base  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "cov_transfer_loss_20261114"
ARMS = {"ce": (0.0, 0.5), "ct": (1.0, 0.5), "iso": (1.0, 1.0)}  # arm -> (손실 가중치, 등방 쪽 shrinkage α)
P, K = 16, 8      # 배치 = 클래스 16개 × 8장
GAMMA = 10.0      # 거리 → logit 배율. 고르지 않은 고정값


def episodic_loss(z, y, alpha, gamma=GAMMA):
    """다른 클래스에서 잰 공분산으로 내 클래스를 분류한다.

    배치의 클래스를 반으로 나눠 A의 pooled within-class 공분산 Σ_A를 만들고,
    B는 클래스마다 앞 절반으로 프로토타입, 뒤 절반을 query로 써서 Σ_A 마할라노비스 거리로 CE를 건다. A↔B 대칭.
    alpha=1 이면 Σ_A가 (평균 분산)·I 라서 같은 배율의 유클리드 — 공분산 '모양'만 뺀 대조군.
    """
    import torch
    import torch.nn.functional as F

    classes = y.unique()
    perm = classes[torch.randperm(len(classes))]
    half = len(classes) // 2
    dim = z.shape[1]
    total, correct, count = 0.0, 0, 0
    for cov_cls, epi_cls in ((perm[:half], perm[half:]), (perm[half:], perm[:half])):
        res = torch.cat([z[y == c] - z[y == c].mean(0) for c in cov_cls])
        cov = res.T @ res / len(res)
        cov = (1 - alpha) * cov + alpha * cov.diagonal().mean() * torch.eye(dim, dtype=z.dtype)
        chol = torch.linalg.cholesky(cov)
        protos, queries, targets = [], [], []
        for j, c in enumerate(epi_cls):
            zc = z[y == c]
            h = len(zc) // 2
            protos.append(zc[:h].mean(0))
            queries.append(zc[h:])
            targets += [j] * (len(zc) - h)
        delta = torch.cat(queries)[:, None, :] - torch.stack(protos)[None, :, :]          # (Q, C, d)
        white = torch.linalg.solve_triangular(chol, delta.reshape(-1, dim).T, upper=False)  # (d, Q*C)
        logits = -gamma * white.pow(2).sum(0).reshape(delta.shape[:2]) / dim
        t = torch.tensor(targets)
        total = total + F.cross_entropy(logits, t)
        correct += int((logits.argmax(1) == t).sum())
        count += len(t)
    return total / 2, correct / count


def pk_batches(labels, steps, rng):
    """클래스 P개 × K장 배치. train이 2장 미만인 클래스는 뺀다(세 조건 모두 동일)."""
    by_class = {}
    for i, c in enumerate(labels):
        by_class.setdefault(c, []).append(i)
    by_class = {c: v for c, v in by_class.items() if len(v) >= 2}
    names = sorted(by_class)
    out = []
    for _ in range(steps):
        batch = []
        for c in rng.choice(names, min(P, len(names)), replace=False):
            idx = by_class[c]
            batch += list(rng.choice(idx, K, replace=len(idx) < K))
        out.append([int(i) for i in batch])
    return out, names


def cmd_train(args):
    import timm
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms as T

    lam, alpha = ARMS[args.arm]
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    rows, roles = base.load_split(args.split)
    train_pos = [i for i, r in enumerate(roles) if r == "seen_train"]
    steps_per_epoch = len(train_pos) // (P * K)
    steps = args.max_steps or args.epochs * steps_per_epoch
    local_batches, classes = pk_batches([rows[i]["label"] for i in train_pos], steps, rng)
    cidx = {c: i for i, c in enumerate(classes)}
    norm = T.Normalize((0.5,) * 3, (0.5,) * 3)
    tf_eval = T.Compose([T.Resize((224, 224)), T.ToTensor(), norm])
    tf_train = T.Compose([T.RandomResizedCrop(224, scale=(0.7, 1.0)), T.RandomHorizontalFlip(), T.ToTensor(), norm])
    loader = DataLoader(base.CropDataset(rows, train_pos, tf_train, cidx), batch_sampler=local_batches, num_workers=6)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = timm.create_model(base.MODEL, pretrained=True, num_classes=len(classes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-5, total_steps=steps, pct_start=0.1)
    model.train()
    log = {"ce": [], "epi": [], "epi_acc": []}
    for step, (x, y) in enumerate(loader, 1):
        feat = model.forward_head(model.forward_features(x.to(dev)), pre_logits=True)
        ce = torch.nn.functional.cross_entropy(model.head(feat), y.to(dev))
        z = torch.nn.functional.normalize(feat.float(), dim=1).cpu()  # 선형대수는 CPU에서 (MPS 미지원 연산 회피)
        epi, epi_acc = episodic_loss(z, y, alpha)
        loss = ce + lam * epi.to(dev)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        log["ce"].append(float(ce.detach()))
        log["epi"].append(float(epi.detach()))
        log["epi_acc"].append(epi_acc)
        if step % steps_per_epoch == 0 or step == steps:
            n = steps_per_epoch
            print(f"split={args.split} arm={args.arm} step={step}/{steps} ce={np.mean(log['ce'][-n:]):.4f} "
                  f"epi={np.mean(log['epi'][-n:]):.4f} epi_acc={np.mean(log['epi_acc'][-n:]):.3f}", flush=True)
    if args.max_steps:
        return
    model.eval()
    feats = []
    with torch.no_grad():
        for x, _ in DataLoader(base.CropDataset(rows, list(range(len(rows))), tf_eval, cidx), batch_size=256, num_workers=6):
            feats.append(model.forward_head(model.forward_features(x.to(dev)), pre_logits=True).float().cpu().numpy())
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"emb_split{args.split}_{args.arm}.npz", x=np.concatenate(feats),
                        y=np.array([r["label"] for r in rows]), group=np.array([r["group"] for r in rows]), role=roles)
    print(f"saved split={args.split} arm={args.arm}", flush=True)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def cmd_eval(_):
    rows = []
    for path in sorted(OUT.glob("emb_split*_*.npz")):
        rows += base.evaluate(path)[0]
        print(path.name, flush=True)
    write_csv(OUT / "results.csv", rows)


def cmd_analyze(_):
    """11장 임베딩(epoch 0/1/5)에서: unseen 정보가 남아 있는가, seen 공분산이 unseen과 얼마나 어긋나는가."""
    from sklearn.linear_model import LogisticRegression

    manifest = list(csv.DictReader(base.MANIFEST.open()))
    domain = np.array([r["domain"] for r in manifest])
    out = []
    for path in sorted(base.OUT.glob("emb_split[0-4]_ep*.npz")):
        d = np.load(path)
        x = d["x"].astype(np.float64)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        y, role = d["y"], d["role"]
        tr, ga, qu = (role == r for r in ("seen_train", "unseen_gallery", "unseen_query"))
        seen = sorted(set(y[tr]))
        unseen = sorted(set(y[ga]) & set(y[qu]))
        rec = {"run": path.stem.replace("emb_", "")}
        # (1) unseen 정보: unseen gallery로 선형 분류기를 학습해 unseen query를 맞힌다
        clf = LogisticRegression(C=10.0, max_iter=3000).fit(x[ga], y[ga])
        rec["probe_acc"], rec["probe_f1"] = base.acc_f1(y[qu], clf.predict(x[qu]), unseen)
        # (2) 공분산 어긋남: seen 공분산으로 백색화했을 때 unseen 잔차 분산이 몇 배인가 (1이면 일치)
        _, res_s = base.means_and_residuals(x[tr], y[tr], seen)
        _, res_u = base.means_and_residuals(x[ga], y[ga], unseen)
        cov_s, cov_u = base.oas_cov(res_s), base.oas_cov(res_u)
        w, v = np.linalg.eigh(cov_s)                       # 오름차순
        ratio = np.einsum("ij,jk,ki->i", v.T, cov_u, v) / w  # seen 고유방향별 unseen분산/seen분산
        n = len(w)
        rec["trace_ratio_unseen_over_seen"] = float(np.trace(cov_u) / np.trace(cov_s))
        rec["whitened_inflation_mean"] = float(ratio.mean())
        rec["inflation_top10pct_dirs"] = float(ratio[-n // 10:].mean())     # seen 분산이 큰 방향
        rec["inflation_bottom50pct_dirs"] = float(ratio[: n // 2].mean())   # seen 분산이 작은 방향
        # 대조: seen 클래스를 반으로 나눠 서로에게 같은 계산 (클래스 간 원래 있는 어긋남)
        big = [c for c in seen if (y[tr] == c).sum() >= base.MIN_CLASS_COV]
        rng = np.random.default_rng(0)
        vals = []
        for _ in range(10):
            pm = rng.permutation(big)
            a, b = set(pm[: len(pm) // 2]), set(pm[len(pm) // 2:])
            ma, mb = np.isin(y[tr], list(a)), np.isin(y[tr], list(b))
            ca, cb = base.oas_cov(res_s[ma]), base.oas_cov(res_s[mb])
            wa, va = np.linalg.eigh(ca)
            vals.append(float((np.einsum("ij,jk,ki->i", va.T, cb, va) / wa).mean()))
        rec["whitened_inflation_seen_half_to_half"] = float(np.mean(vals))
        # (3) 영상 종류: 클래스 내부 분산 중 영상 종류(파노라마/치근단/카탈로그) 평균 차이가 차지하는 비율
        for name, mask, cls in (("seen", tr, seen), ("unseen", ga, unseen)):
            between, within = 0.0, 0.0
            for c in cls:
                m = mask & (y == c)
                doms = [dm for dm in set(domain[m]) if (m & (domain == dm)).sum() >= 5]
                if len(doms) < 2:
                    continue
                m = m & np.isin(domain, doms)
                mu = x[m].mean(0)
                within += ((x[m] - mu) ** 2).sum()
                between += sum((m & (domain == dm)).sum() * ((x[m & (domain == dm)].mean(0) - mu) ** 2).sum() for dm in doms)
            rec[f"domain_share_{name}"] = float(between / within) if within else float("nan")
        out.append(rec)
        print(rec, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "analysis.csv", out)


def selfcheck():
    import torch

    torch.manual_seed(0)
    y = torch.arange(4).repeat_interleave(6)
    z = torch.nn.functional.normalize(torch.randn(24, 12) + 3 * torch.nn.functional.one_hot(y, 12), dim=1).requires_grad_()
    loss, acc = episodic_loss(z, y, alpha=0.5)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all() and 0 <= acc <= 1
    # alpha=1: Σ = m·I 이므로 logit = -γ·||q-p||²/(m·d) 와 같아야 한다 (한쪽 방향만 직접 계산해 비교)
    torch.manual_seed(1)
    perm = y.unique()[torch.randperm(4)]
    torch.manual_seed(1)
    got, _ = episodic_loss(z.detach(), y, alpha=1.0)
    want = 0.0
    for cov_cls, epi_cls in ((perm[:2], perm[2:]), (perm[2:], perm[:2])):
        res = torch.cat([z[y == c] - z[y == c].mean(0) for c in cov_cls]).detach()
        m = (res.T @ res / len(res)).diagonal().mean()
        protos = torch.stack([z[y == c][:3].mean(0) for c in epi_cls]).detach()
        q = torch.cat([z[y == c][3:] for c in epi_cls]).detach()
        d2 = (q[:, None] - protos[None]).pow(2).sum(-1)
        want = want + torch.nn.functional.cross_entropy(-GAMMA * d2 / (m * 12), torch.tensor([0] * 3 + [1] * 3))
    assert torch.allclose(got, want / 2, atol=1e-4), (got, want / 2)
    batches, names = pk_batches(["a"] * 10 + ["b"] * 3 + ["c"], 2, np.random.default_rng(0))
    assert names == ["a", "b"] and all(len(b) == 2 * K for b in batches)
    print("selfcheck ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--split", required=True)
    t.add_argument("--arm", choices=list(ARMS), required=True)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--max-steps", type=int, default=0, help="동작 확인용: 이 스텝만 돌고 저장하지 않는다")
    for name in ("eval", "analyze", "selfcheck"):
        sub.add_parser(name)
    args = ap.parse_args()
    {"train": cmd_train, "eval": cmd_eval, "analyze": cmd_analyze}.get(args.cmd, lambda _: selfcheck())(args)
