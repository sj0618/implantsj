"""Rigid manufacturer translations after product SupCon on AI-Hub saved scores."""
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
import torch
from threadpoolctl import threadpool_limits

from train_aihub_two_stage_supcon import OUT as CHECKPOINT
from train_aihub_hierarchical_supcon import MAKER, SHOTS, DRAWS
from train_cov_regularized_embedding import Embedding, load_data, NEW, SEEDS, REPO

OUT = REPO / "outputs/aihub_maker_translation_20261127"
ALPHAS = [0., .25, .5, 1.]


@torch.no_grad()
def encode(x, q, stages, seed):
    for name in stages:
        model = Embedding(x.shape[1])
        model.load_state_dict(torch.load(CHECKPOINT / f"{name}_{seed}.pt", weights_only=True))
        x, q = model.eval()(x), model(q)
    return x.numpy(), q.numpy()


def nearest(q, centers):
    return (2 * q @ centers.T - (centers ** 2).sum(1)).argmax(1)


def main():
    OUT.mkdir(exist_ok=True)
    (x,y),(q,truth) = load_data()
    old = sorted(set(y)-NEW)
    labels = old + sorted(NEW)
    ix = np.array([labels.index(c) for c in truth])
    makers, owners = np.unique([MAKER[c] for c in labels],return_inverse=True)
    membership = (np.arange(len(makers))[:,None] == owners)
    average = membership / membership.sum(1,keepdims=True)
    same_pairs = pdist(owners[:,None],metric="cityblock") == 0
    n = len(labels)
    scale = json.loads((CHECKPOINT/"setup.json").read_text())["scale"]
    x,q = torch.from_numpy(x/scale),torch.from_numpy(q/scale)
    rng = np.random.default_rng(20261123)
    pool = [np.flatnonzero(y == c) for c in sorted(NEW)]
    draws = [np.stack([rng.choice(a,SHOTS,replace=False) for a in pool]) for _ in range(DRAWS)]
    rows = []
    transitions = []
    for seed in SEEDS:
        zp,qp = encode(x,q,["product_stage1","stack_product_product"],seed)
        zm,qm = encode(x,q,["maker_stage1"],seed)
        base_p = np.stack([zp[y==c].mean(0) for c in old])
        base_m = np.stack([zm[y==c].mean(0) for c in old])
        for draw, ids in enumerate(draws):
            centers = np.concatenate([base_p,zp[ids].mean(1)])
            maker_space_products = np.concatenate([base_m,zm[ids].mean(1)])
            assigned = nearest(qm,average @ maker_space_products)
            baseline = nearest(qp, centers)
            gate_correct = assigned == owners[ix]
            original = pdist(centers)
            maker_centers = average @ centers
            for alpha in ALPHAS:
                offsets = alpha * (maker_centers - maker_centers.mean(0))
                moved = centers + offsets[owners]
                pair_dist = pdist(moved)
                err = np.max(np.abs(original[same_pairs] - pair_dist[same_pairs]))
                assert err < 1e-10
                new_mc = average @ moved
                assert np.allclose(pdist(new_mc), (1+alpha)*pdist(maker_centers))
                # Keep the original numerical precision for exact parity with the baseline.
                pred = baseline if alpha == 0 else nearest(qp+offsets[assigned],moved)
                oracle = baseline if alpha == 0 else nearest(qp + offsets[owners[ix]], moved)
                for name, pick in [("correct_maker", gate_correct), ("wrong_maker", ~gate_correct)]:
                    before = baseline[pick] == ix[pick]
                    after = pred[pick] == ix[pick]
                    transitions.append(dict(seed=seed, draw=draw, alpha=alpha, group=name, n=pick.sum(),
                        before=before.sum(), after=after.sum(), lost=(before & ~after).sum(),
                        gained=(~before & after).sum(), oracle_correct=(oracle[pick] == ix[pick]).sum(),
                        baseline_maker_correct=(owners[baseline[pick]] == owners[ix[pick]]).sum()))
                cm = np.bincount(n*ix+pred,minlength=n*n).reshape(n,n)
                f1 = 2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1)
                rows.append(dict(seed=seed,draw=draw,alpha=alpha,f1=f1.mean(),
                    old_f1=f1[:len(old)].mean(),new_f1=f1[len(old):].mean(),
                    same_maker_dist=pair_dist[same_pairs].mean(),other_maker_dist=pair_dist[~same_pairs].mean(),
                    max_internal_change=err, maker_gate_accuracy=(assigned==owners[ix]).mean()))
    df = pd.DataFrame(rows)
    control = pd.read_csv(CHECKPOINT/"scores.csv").query("method=='stack_product_product'").sort_values(["seed","draw"])
    assert np.allclose(df[df.alpha==0].sort_values(["seed","draw"]).f1,control.f1,atol=1e-8)
    assert len(df)==len(SEEDS)*DRAWS*len(ALPHAS)
    transitions = pd.DataFrame(transitions)
    assert (transitions.after - transitions.before == transitions.gained - transitions.lost).all()
    assert (transitions.groupby(["seed","draw","alpha"]).n.sum() == len(truth)).all()
    transitions.to_csv(OUT/"transitions.csv", index=False)
    df.to_csv(OUT/"scores.csv",index=False)
    df.groupby(["alpha","seed"]).mean().drop(columns="draw").to_csv(OUT/"by_seed.csv")
    summary = df.groupby("alpha").mean().drop(columns=["seed","draw"])
    summary.to_csv(OUT/"summary.csv")
    print(summary.to_string())
    print("max internal error",df.max_internal_change.max())


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
