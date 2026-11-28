"""seen 공분산을 unseen 클래스에 쓰는 방법 비교 (로컬 Track B 크롭, 2026-11-14).

  python tools/seen_cov_transfer_local.py embed --split 0 --epochs 5   # epoch0(사전학습) + seen CE 미세조정 후 임베딩 저장
  python tools/seen_cov_transfer_local.py embed --split big2 --epochs 5  # bicon·osstem 2개로만 학습, 나머지 40개가 unseen
  python tools/seen_cov_transfer_local.py eval                          # 저장된 임베딩 전부 평가 → results_all.csv

분할(unseen 15개 목록)은 docs/reports/fewshot_trackB/REPORT.md 1장의 manifest_crop 행을 그대로 쓴다.
seen/unseen 안의 gallery·query는 group 단위로 나눈다. unseen 라벨과 group을 공유하는 seen 크롭은 버린다.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MANIFEST = Path("/Users/yunseojune/TRIA_LAB/implant_project/data/fewshot_local/trackB/manifest_crop.csv")
OUT = Path(__file__).resolve().parents[1] / "outputs" / "seen_cov_transfer_20261114"
MODEL = "vit_small_patch16_224.augreg_in21k_ft_in1k"
UNSEEN = [
    "3m_espe adin anthogyr bego bicon biomet_3i camlog dentium euroteknika keystone_dental medentika neodent nobel novodent zimmer",
    "3m_espe ags_medikal bicon bilim biohorizons cowellmedi dentsply medentika neoss nobel novodent nucleoss sterngold straumann zimmer",
    "adin anthogyr bicon biohorizons camlog dentium euroteknika keystone_dental neodent neoss nobel noris osstem sterngold straumann",
    "3m_espe adin ags_medikal anthogyr bego biohorizons cowellmedi dentium dentsply keystone_dental medentika mis novodent straumann zimmer",
    "adin bilim biomet_3i camlog cowellmedi euroteknika implant_direct keystone_dental medentika neodent neoss noris osstem sterngold zimmer",
]
FRAC_P = (0.25, 0.5, 0.75)   # 방법 1: Σ^-p (p=0 유클리드, p=1 마할라노비스)
BORROW_K = (1, 3, 5)         # 방법 2: 가까운 seen 클래스 k개의 공분산을 빌림
MIX_LAM = (0.25, 0.5, 0.75)  # 방법 3: (1-λ)Σ_seen + λΣ_support
SHOTS = (5, 10)
EPISODES = 100
MIN_CLASS_COV = 30           # 클래스별 공분산을 따로 잴 최소 장수


BIG2_SEEN = {"bicon", "osstem"}  # 3,000장대 클래스 2개만 seen


def load_split(split, seed: int = 0):
    """role: seen_train / seen_test / unseen_gallery / unseen_query / drop. split: 0~4 또는 'big2'."""
    rows = list(csv.DictReader(MANIFEST.open()))
    if str(split) == "big2":
        unseen = {r["label"] for r in rows} - BIG2_SEEN
    else:
        unseen = set(UNSEEN[int(split)].split())
    group_labels = defaultdict(set)
    for r in rows:
        group_labels[r["group"]].add(r["label"])
    rng = np.random.default_rng(seed)
    class_groups = defaultdict(set)
    for r in rows:
        class_groups[r["label"]].add(r["group"])
    held = {}  # (label, group) -> True면 test/query 쪽
    for label, groups in sorted(class_groups.items()):
        groups = sorted(groups)
        rng.shuffle(groups)
        frac = 0.3 if label in unseen else 0.2
        n_held = int(round(len(groups) * frac)) if len(groups) >= 2 else 0
        for i, g in enumerate(groups):
            held[(label, g)] = i < n_held
    roles = []
    for r in rows:
        is_unseen = r["label"] in unseen
        if not is_unseen and group_labels[r["group"]] & unseen:
            roles.append("drop")  # 같은 원본 영상에 unseen 임플란트가 있는 seen 크롭
        elif is_unseen:
            roles.append("unseen_query" if held[(r["label"], r["group"])] else "unseen_gallery")
        else:
            roles.append("seen_test" if held[(r["label"], r["group"])] else "seen_train")
    return rows, np.array(roles)


class CropDataset:
    """모듈 최상위에 둔다 — macOS의 spawn 방식 DataLoader worker가 pickle할 수 있어야 한다."""

    def __init__(self, rows, idx, tf, cidx):
        self.rows, self.idx, self.tf, self.cidx = rows, idx, tf, cidx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        from PIL import Image
        r = self.rows[self.idx[i]]
        return self.tf(Image.open(r["path"]).convert("RGB")), self.cidx.get(r["label"], -1)


# ---------------------------------------------------------------- embed
def cmd_embed(args):
    import timm
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms as T

    torch.manual_seed(args.seed)
    rows, roles = load_split(args.split)
    seen_classes = sorted({r["label"] for r, role in zip(rows, roles) if role == "seen_train"})
    cidx = {c: i for i, c in enumerate(seen_classes)}
    norm = T.Normalize((0.5,) * 3, (0.5,) * 3)
    tf_eval = T.Compose([T.Resize((224, 224)), T.ToTensor(), norm])
    tf_train = T.Compose([T.RandomResizedCrop(224, scale=(0.7, 1.0)), T.RandomHorizontalFlip(), T.ToTensor(), norm])

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = timm.create_model(MODEL, pretrained=True, num_classes=len(seen_classes)).to(dev)
    all_loader = DataLoader(CropDataset(rows, list(range(len(rows))), tf_eval, cidx), batch_size=256, num_workers=6)

    def save(epoch):
        model.eval()
        feats = []
        with torch.no_grad():
            for x, _ in all_loader:
                f = model.forward_head(model.forward_features(x.to(dev)), pre_logits=True)
                feats.append(f.float().cpu().numpy())
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            OUT / f"emb_split{args.split}_ep{epoch}.npz", x=np.concatenate(feats),
            y=np.array([r["label"] for r in rows]), group=np.array([r["group"] for r in rows]), role=roles,
        )
        print(f"saved split={args.split} epoch={epoch}", flush=True)

    save(0)
    train_idx = [i for i, role in enumerate(roles) if role == "seen_train"]
    loader = DataLoader(CropDataset(rows, train_idx, tf_train, cidx), batch_size=64, shuffle=True, num_workers=6, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-5, total_steps=args.epochs * len(loader), pct_start=0.1)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += len(y)
            correct += int((logits.argmax(1) == y).sum())
            loss_sum += float(loss) * len(y)
        print(f"split={args.split} epoch={epoch} loss={loss_sum / total:.4f} train_acc={correct / total:.4f}", flush=True)
        if epoch in args.save_epochs:
            save(epoch)


# ---------------------------------------------------------------- eval
def oas_cov(residuals):
    from sklearn.covariance import OAS
    return OAS(assume_centered=True).fit(residuals).covariance_


def whitener(cov, p=1.0):
    """T such that ||T(a-b)||^2 = (a-b)^T Σ^-p (a-b)."""
    w, v = np.linalg.eigh(cov)
    return (v * np.clip(w, 1e-12, None) ** (-p / 2)).T


def sqdist(q, protos, T=None):
    if T is not None:
        q, protos = q @ T.T, protos @ T.T
    return (q**2).sum(1)[:, None] + (protos**2).sum(1)[None] - 2 * q @ protos.T


def means_and_residuals(x, y, classes):
    mu = np.stack([x[y == c].mean(0) for c in classes])
    index = {c: i for i, c in enumerate(classes)}
    return mu, x - mu[[index[c] for c in y]]


def class_specific_scores(q, protos, covs):
    """클래스마다 공분산이 다를 때: 거리와 logdet를 따로 돌려준다. 같은 공분산 객체는 한 번만 분해한다."""
    dist = np.empty((len(q), len(protos)))
    logdet = np.empty(len(protos))
    cache = {}
    for j, (mu, cov) in enumerate(zip(protos, covs)):
        if id(cov) not in cache:
            w, v = np.linalg.eigh(cov)
            w = np.clip(w, 1e-12, None)
            cache[id(cov)] = ((v * w**-0.5).T, float(np.log(w).sum()))
        T, logdet[j] = cache[id(cov)]
        dist[:, j] = sqdist(q, mu[None], T)[:, 0]
    assert np.isfinite(dist).all() and np.isfinite(logdet).all()
    return dist, logdet


def acc_f1(y_true, pred, classes):
    from sklearn.metrics import f1_score
    return float((y_true == pred).mean()), float(f1_score(y_true, pred, labels=list(classes), average="macro", zero_division=0))


def evaluate(path: Path):
    d = np.load(path)
    x = d["x"].astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y, role, group = d["y"], d["role"], d["group"]
    tr, te, ga, qu = (role == r for r in ("seen_train", "seen_test", "unseen_gallery", "unseen_query"))
    seen = sorted(set(y[tr]))
    unseen = sorted(set(y[ga]) & set(y[qu]))
    ga = ga & np.isin(y, unseen)  # query가 없는 unseen 클래스(group 1개뿐)는 gallery에서도 뺀다
    mu_s, res_s = means_and_residuals(x[tr], y[tr], seen)
    mu_u, res_u = means_and_residuals(x[ga], y[ga], unseen)
    cov_seen = oas_cov(res_s)
    cov_gallery = oas_cov(np.concatenate([res_s, res_u]))
    cov_unseen = oas_cov(res_u)
    # 방법 2 재료: 장수가 충분한 seen 클래스의 클래스별 공분산(풀링 공분산과 반반)
    eligible = [i for i, c in enumerate(seen) if (y[tr] == c).sum() >= MIN_CLASS_COV]
    class_cov = {i: 0.5 * oas_cov(res_s[y[tr] == seen[i]]) + 0.5 * cov_seen for i in eligible}

    borrow_cache = {}

    def borrowed(protos, k):
        near = np.argsort(sqdist(protos, mu_s[eligible]), axis=1)[:, :k]
        out = []
        for row in near:
            key = tuple(sorted(row))
            if key not in borrow_cache:
                borrow_cache[key] = np.mean([class_cov[eligible[j]] for j in key], axis=0)
            out.append(borrow_cache[key])
        return out

    out = []
    stem = path.stem.replace("emb_", "")

    # --- P1: gallery 전체로 프로토타입, seen+unseen 합쳐 판정 (AI-Hub M1 vs M6와 같은 구도)
    classes = seen + unseen
    protos = np.concatenate([mu_s, mu_u])
    qx = np.concatenate([x[te], x[qu]])
    qy = np.concatenate([y[te], y[qu]])
    is_u = np.isin(qy, unseen)
    scores = {
        "euclid": sqdist(qx, protos),
        "cosine": -(qx @ (protos / np.linalg.norm(protos, axis=1, keepdims=True)).T),
        "seen_cov": sqdist(qx, protos, whitener(cov_seen)),
        "gallery_cov(상한)": sqdist(qx, protos, whitener(cov_gallery)),
    }
    for p in FRAC_P:
        scores[f"m1_frac_p{p}"] = sqdist(qx, protos, whitener(cov_seen, p))
    borrow_k = [k for k in BORROW_K if k <= len(eligible)]  # seen 클래스 수보다 큰 k는 건너뜀
    for k in borrow_k:
        dist, logdet = class_specific_scores(qx, protos, [cov_seen] * len(seen) + borrowed(mu_u, k))
        scores[f"m2_borrow_k{k}"] = dist
        scores[f"m2_borrow_k{k}_logdet"] = dist + logdet[None]
    for name, s in scores.items():
        pred = np.array(classes)[s.argmin(1)]
        for grp, mask, cls in (("unseen", is_u, unseen), ("seen", ~is_u, sorted(set(qy[~is_u]))), ("all", is_u | True, classes)):
            a, f = acc_f1(qy[mask], pred[mask], cls)
            out.append(dict(run=stem, protocol="P1_joint", shots="all", method=name, group=grp, acc=a, f1=f, n=int(mask.sum())))

    # --- P2: unseen끼리만, 클래스당 K장 support (서로 다른 group), query는 고정
    rng = np.random.default_rng(0)
    uq_x, uq_y = x[qu], y[qu]
    gx, gy, gg = x[ga], y[ga], group[ga]
    Ts = {"euclid": None, "seen_cov": whitener(cov_seen), "unseen_gallery_cov(상한)": whitener(cov_unseen)}
    Ts.update({f"m1_frac_p{p}": whitener(cov_seen, p) for p in FRAC_P})
    for K in SHOTS:
        ok = [c for c in unseen if len(set(gg[gy == c])) >= K]
        qmask = np.isin(uq_y, ok)
        acc = defaultdict(list)
        for _ in range(EPISODES):
            sup = []
            for c in ok:
                idx = np.flatnonzero(gy == c)
                first = {}
                for i in rng.permutation(idx):
                    first.setdefault(gg[i], i)
                sup += list(rng.choice(list(first.values()), K, replace=False))
            sup = np.array(sup)
            protos, res = means_and_residuals(gx[sup], gy[sup], ok)
            cov_sup = oas_cov(res)
            ep = {name: sqdist(uq_x[qmask], protos, T) for name, T in Ts.items()}
            ep["support_cov"] = sqdist(uq_x[qmask], protos, whitener(cov_sup))
            for lam in MIX_LAM:
                ep[f"m3_mix_lam{lam}"] = sqdist(uq_x[qmask], protos, whitener((1 - lam) * cov_seen + lam * cov_sup))
            for k in borrow_k:
                dist, logdet = class_specific_scores(uq_x[qmask], protos, borrowed(protos, k))
                ep[f"m2_borrow_k{k}"] = dist
                ep[f"m2_borrow_k{k}_logdet"] = dist + logdet[None]
            for name, s in ep.items():
                acc[name].append(acc_f1(uq_y[qmask], np.array(ok)[s.argmin(1)], ok))
        for name, v in acc.items():
            a, f = np.mean(v, axis=0)
            out.append(dict(run=stem, protocol="P2_unseen_only", shots=K, method=name, group=f"unseen({len(ok)}way)",
                            acc=float(a), f1=float(f), n=int(qmask.sum())))
    info = dict(run=stem, n_seen_train=int(tr.sum()), n_seen_test=int(te.sum()), n_unseen_gallery=int(ga.sum()),
                n_unseen_query=int(qu.sum()), n_drop=int((role == "drop").sum()), seen_classes=len(seen),
                unseen_classes=len(unseen), seen_classes_with_class_cov=len(eligible))
    return out, info


def cmd_eval(args):
    rows, infos = [], []
    for path in sorted(OUT.glob(args.pattern)):
        r, info = evaluate(path)
        rows += r
        infos.append(info)
        print(json.dumps(info, ensure_ascii=False), flush=True)
    with (OUT / f"results_{args.tag}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / f"split_info_{args.tag}.json").write_text(json.dumps(infos, ensure_ascii=False, indent=1))
    print(f"wrote results_{args.tag}.csv ({len(rows)} rows)")


def selfcheck():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(50, 6))
    cov = np.cov(a.T)
    q, p = rng.normal(size=(4, 6)), rng.normal(size=(3, 6))
    ref = np.array([[(qi - pj) @ np.linalg.inv(cov) @ (qi - pj) for pj in p] for qi in q])
    assert np.allclose(sqdist(q, p, whitener(cov, 1.0)), ref), "p=1 은 마할라노비스여야 한다"
    assert np.allclose(sqdist(q, p, whitener(cov, 0.0)), sqdist(q, p)), "p=0 은 유클리드여야 한다"
    dist, logdet = class_specific_scores(q, p, [cov] * 3)
    assert np.allclose(dist, ref) and np.allclose(logdet, np.linalg.slogdet(cov)[1])
    print("selfcheck ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--split", required=True, help="0~4 또는 big2")
    e.add_argument("--epochs", type=int, default=5)
    e.add_argument("--save-epochs", type=int, nargs="+", default=[1, 5])
    e.add_argument("--seed", type=int, default=0)
    v = sub.add_parser("eval")
    v.add_argument("--pattern", default="emb_split*_ep*.npz")
    v.add_argument("--tag", default="all")
    sub.add_parser("selfcheck")
    args = ap.parse_args()
    {"embed": cmd_embed, "eval": cmd_eval, "selfcheck": selfcheck}[args.cmd](*([args] if args.cmd != "selfcheck" else []))
