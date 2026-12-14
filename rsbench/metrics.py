"""Accuracy, ranking and fairness metrics (full ranking, no negative sampling)."""
import numpy as np
import pandas as pd

from . import config as C


def rating_metrics(pred, data, split):
    y = data[:, 2]
    err = pred - y
    out = {"RMSE": float(np.sqrt(np.mean(err ** 2))), "MAE": float(np.mean(np.abs(err)))}
    u = data[:, 0].astype(int)
    i = data[:, 1].astype(int)
    for gname, garr, idx in [("user", split.user_group, u), ("item", split.item_group, i)]:
        g = garr[idx]
        r1 = np.sqrt(np.mean(err[g == 1] ** 2)) if (g == 1).any() else np.nan
        r0 = np.sqrt(np.mean(err[g == 0] ** 2)) if (g == 0).any() else np.nan
        out[f"RMSE_gap_{gname}"] = float(abs(r1 - r0))
    g = split.user_group[u]
    df = pd.DataFrame({"i": i, "g": g, "p": pred, "y": y})
    m = df.groupby(["i", "g"]).agg(p=("p", "mean"), y=("y", "mean")).unstack().dropna()
    if len(m):
        d1 = m[("p", 1)] - m[("y", 1)]
        d0 = m[("p", 0)] - m[("y", 0)]
        out["U_val"] = float(np.mean(np.abs(d1 - d0)))
        out["U_abs"] = float(np.mean(np.abs(np.abs(d1) - np.abs(d0))))
    return out


def topk_from_score_matrix(score_fn, split, users, k=C.TOPK, exclude=None, batch=1024):
    """score_fn(np.ndarray of user ids) -> np.ndarray (b, n_items)."""
    exclude = exclude if exclude is not None else split.seen_csr(True)
    out = np.zeros((len(users), k), dtype=np.int64)
    for s in range(0, len(users), batch):
        ub = np.asarray(users[s:s + batch])
        sc = np.array(score_fn(ub), dtype=np.float64, copy=True)
        ex = exclude[ub].tocoo()
        sc[ex.row, ex.col] = -np.inf
        top = np.argpartition(-sc, k, axis=1)[:, :k]
        rows = np.arange(len(ub))[:, None]
        order = np.argsort(-sc[rows, top], axis=1)
        out[s:s + len(ub)] = top[rows, order]
    return out


def ranking_metrics(topk, users, split, data, k=C.TOPK, per_user=False):
    rel = data[data[:, 2] >= C.REL_THRESHOLD]
    rel_sets = {}
    for uu, ii in zip(rel[:, 0].astype(int), rel[:, 1].astype(int)):
        rel_sets.setdefault(uu, set()).add(ii)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    P, R, N, M, H, valid = [], [], [], [], [], []
    for row, uu in enumerate(users):
        rs = rel_sets.get(int(uu))
        if not rs:
            continue
        hits = np.array([it in rs for it in topk[row]], dtype=float)
        nh = hits.sum()
        P.append(nh / k)
        R.append(nh / len(rs))
        N.append((hits * disc).sum() / disc[:min(len(rs), k)].sum())
        prec_at = np.cumsum(hits) / np.arange(1, k + 1)
        M.append((prec_at * hits).sum() / min(len(rs), k))
        H.append(float(nh > 0))
        valid.append(row)
    valid = np.array(valid, dtype=int)
    res = {f"P@{k}": np.mean(P), f"R@{k}": np.mean(R), f"NDCG@{k}": np.mean(N),
           f"MAP@{k}": np.mean(M), f"HR@{k}": np.mean(H), "n_eval_users": len(valid)}
    N = np.array(N)
    vu = np.asarray(users)[valid]
    ug = split.user_group[vu]
    res["NDCG_active"] = float(N[ug == 1].mean()) if (ug == 1).any() else np.nan
    res["NDCG_inactive"] = float(N[ug == 0].mean()) if (ug == 0).any() else np.nan
    res["UGF"] = abs(res["NDCG_active"] - res["NDCG_inactive"])
    for gname, garr in split.extra_user_groups.items():
        gg = garr[vu]
        res[f"UGF_{gname}"] = float(abs(N[gg == 1].mean() - N[gg == 0].mean()))
    flat = topk[valid].ravel()
    tail = split.item_group[flat] == 0
    res["APLT"] = float(tail.mean())
    expo = np.bincount(flat, minlength=split.n_items).astype(float)
    res["Coverage"] = float((expo > 0).mean())
    res["Gini"] = gini(expo)
    res["ExpGap"] = float(abs(tail.mean() - (split.item_group == 0).mean()))
    res = {a: float(b) for a, b in res.items()}
    if per_user:
        res["_per_user_ndcg"] = dict(zip(vu.tolist(), N.tolist()))
    return res


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if x.sum() == 0:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)


def eval_users(split, data, cap=None):
    u = np.unique(data[data[:, 2] >= C.REL_THRESHOLD][:, 0].astype(int))
    if cap and len(u) > cap:
        u = np.sort(np.random.default_rng(len(u)).choice(u, cap, replace=False))
    return u


def test_users(split):
    return eval_users(split, split.test, C.MAX_TEST_USERS)


def jaccard_at_k(a, b):
    """Mean per-user Jaccard overlap of two top-K matrices (rows aligned)."""
    out = [len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(a, b)]
    return float(np.mean(out))


def rbo(a, b, p=0.9):
    """Mean rank-biased overlap (Webber et al. 2010), truncated at the list depth."""
    vals = []
    for x, y in zip(a, b):
        s, sx, sy = 0.0, set(), set()
        for d in range(1, len(x) + 1):
            sx.add(x[d - 1]); sy.add(y[d - 1])
            s += p ** (d - 1) * len(sx & sy) / d
        vals.append((1 - p) * s)
    return float(np.mean(vals))
