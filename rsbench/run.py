"""Run backbones over datasets x seeds; one JSON per run, resumable.

Example:
  python -m rsbench.run --datasets ml1m --seeds 0-4 --models MF,BPRMF,LightGCN,iALS --tag smoke
Results: results/<tag>/<dataset>/<model>_<protocol>_s<seed>.json
"""
import argparse
import json
import os
import time
import traceback

import numpy as np

from . import config as C
from .data import load_split, set_seed

RATING_TORCH = {"MF", "NeuMFR", "FOCF", "ADV"}
RANKING_TORCH = {"BPRMF", "LightGCN", "NeuMF", "SASRec", "LightGCN-PopCorr"}
NUMPY_MODELS = {"ALS", "iALS"}

HP_FILE = os.path.join(os.path.dirname(__file__), "hparams.json")


def hparams(ds, model):
    with open(HP_FILE) as f:
        hp = json.load(f)
    return dict(hp.get(ds, {}).get(model, {}))


def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def run_one(ds, model, seed, protocol, overrides):
    set_seed(seed)
    split = load_split(ds, seed, protocol)
    t0 = time.perf_counter()
    hp = hparams(ds, model.replace("-xQuAD", ""))
    hp.update(overrides)
    res = {"dataset": ds, "model": model, "seed": seed, "protocol": protocol,
           "hparams": hp, "split": split.summary()}
    if model in RATING_TORCH:
        from .torch_models import evaluate_rating_model, train_rating
        m, info = train_rating(model, split, seed, **hp)
        res["metrics"] = evaluate_rating_model(m, split)
    elif model in RANKING_TORCH or model.endswith("-xQuAD"):
        from .torch_models import evaluate_ranking_model, train_ranking
        base = model.replace("-xQuAD", "")
        lam = hp.pop("xquad_lam", 0.5) if model.endswith("-xQuAD") else None
        m, info = train_ranking(base, split, seed, **hp)
        res["metrics"] = evaluate_ranking_model(m, split, rerank=lam)
    elif model in NUMPY_MODELS:
        from .als import BiasedALS, ImplicitALS
        from .metrics import rating_metrics, ranking_metrics, test_users, topk_from_score_matrix
        if model == "ALS":
            m = BiasedALS(seed=seed, **hp).fit(split)
            te = split.test
            p = np.clip(m.predict(te[:, 0].astype(int), te[:, 1].astype(int)), 1, 5)
            res["metrics"] = rating_metrics(p, te, split)
        else:
            m = ImplicitALS(seed=seed, **hp).fit(split)
            res["metrics"] = {}
        users = test_users(split)
        topk = topk_from_score_matrix(m.score_users, split, users)
        res["metrics"].update(ranking_metrics(topk, users, split, split.test))
        info = {}
    else:
        raise ValueError(model)
    info["wall_sec"] = time.perf_counter() - t0
    res["info"] = info
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="ml1m")
    ap.add_argument("--models", default="MF,BPRMF")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--protocol", default="random", choices=["random", "temporal"])
    ap.add_argument("--tag", default="default")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--set", nargs="*", default=[], help="hparam overrides key=value")
    a = ap.parse_args()
    try:
        import torch
        torch.set_num_threads(a.threads)
    except ImportError:
        pass
    ov = {}
    for kv in a.set:
        k, v = kv.split("=")
        ov[k] = float(v) if any(c in v for c in ".e") else int(v)
    for ds in a.datasets.split(","):
        for model in a.models.split(","):
            for seed in parse_seeds(a.seeds):
                out = os.path.join(C.RESULTS, a.tag, ds, f"{model}_{a.protocol}_s{seed}.json")
                if os.path.exists(out):
                    print("skip", out)
                    continue
                print(f"[{time.strftime('%H:%M:%S')}] {ds} {model} seed {seed}", flush=True)
                try:
                    res = run_one(ds, model, seed, a.protocol, ov)
                except Exception:
                    traceback.print_exc()
                    continue
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with open(out, "w") as f:
                    json.dump(res, f, indent=1, default=float)
                mt = res["metrics"]
                print("   ", {k: round(v, 4) for k, v in mt.items()
                              if k in ("RMSE", "NDCG@10", "APLT", "UGF", "Coverage")},
                      f"{res['info']['wall_sec']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
