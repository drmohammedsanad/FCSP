"""Models for the split-protocol fairness study (PyTorch, CPU).

Rating (explicit-feedback) models, trained with MSE on observed ratings:
    MF        biased matrix factorisation (Koren et al. 2009)
    FOCF      MF + value-unfairness penalty (Yao & Huang, NeurIPS 2017)
    ADV       MF + adversarial user-group classifier with gradient reversal
              (Beutel et al. 2017 / Bose & Hamilton 2019 style)
    NeuMFR    NeuMF (He et al. 2017) trained as a rating regressor

Ranking (implicit-feedback) models, trained with BPR / BCE:
    BPRMF     BPR-MF (Rendle et al. 2009)
    NeuMF     NeuMF with BCE and 4 sampled negatives (He et al. 2017)
    LightGCN  (He et al. 2020), 3 layers
    SASRec    self-attentive sequential recommender (Kang & McAuley 2018)
    + PopCorr regulariser on LightGCN (Zhu, Wang & Caverlee, WSDM 2021)
    + xQuAD re-ranking post-processing (Abdollahpouri et al. 2019)
"""
import math

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

import os
import time

from .config import TOPK
from .metrics import eval_users, ranking_metrics, rating_metrics, test_users


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t


def rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 2 ** 20
    except ImportError:
        return float("nan")


def topk_from_scores(score_fn, split, users, k=TOPK, exclude=None, batch=1024):
    """score_fn(LongTensor of users) -> (b, n_items) tensor; seen items excluded."""
    exclude = exclude if exclude is not None else split.seen_csr(True)
    out = np.zeros((len(users), k), dtype=np.int64)
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        with torch.no_grad():
            sc = score_fn(torch.as_tensor(ub, dtype=torch.long)).float().clone()
        ex = exclude[ub].tocoo()
        sc[torch.as_tensor(ex.row, dtype=torch.long),
           torch.as_tensor(ex.col, dtype=torch.long)] = -np.inf
        out[s:s + batch] = torch.topk(sc, k, dim=1).indices.numpy()
    return out


# =============================================================================
# Rating models
# =============================================================================
class BiasedMF(nn.Module):
    def __init__(self, n_users, n_items, k, mean):
        super().__init__()
        self.P = nn.Parameter(torch.randn(n_users, k) * 0.01)
        self.Q = nn.Parameter(torch.randn(n_items, k) * 0.01)
        self.bu = nn.Parameter(torch.zeros(n_users))
        self.bi = nn.Parameter(torch.zeros(n_items))
        self.mean = mean

    def forward(self, u, i):
        return self.mean + self.bu[u] + self.bi[i] + (self.P[u] * self.Q[i]).sum(1)

    def score_all(self, u):
        return self.mean + self.bu[u].unsqueeze(1) + self.bi.unsqueeze(0) + \
            self.P[u] @ self.Q.T


class NeuMFR(nn.Module):
    def __init__(self, n_users, n_items, k, mean, layers=(128, 64, 32)):
        super().__init__()
        self.gu = nn.Embedding(n_users, k)
        self.gi = nn.Embedding(n_items, k)
        self.mu_ = nn.Embedding(n_users, k)
        self.mi = nn.Embedding(n_items, k)
        for e in (self.gu, self.gi, self.mu_, self.mi):
            nn.init.normal_(e.weight, std=0.01)
        mlp, d = [], 2 * k
        for h in layers:
            mlp += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*mlp)
        self.out = nn.Linear(k + d, 1)
        self.mean = mean

    def forward(self, u, i):
        g = self.gu(u) * self.gi(i)
        m = self.mlp(torch.cat([self.mu_(u), self.mi(i)], 1))
        return self.mean + self.out(torch.cat([g, m], 1)).squeeze(1)

    def score_all(self, u, chunk=32):
        n_items = self.gi.num_embeddings
        outs = []
        for s in range(0, len(u), chunk):
            ub = u[s:s + chunk]
            uu = ub.repeat_interleave(n_items)
            ii = torch.arange(n_items).repeat(len(ub))
            outs.append(self.forward(uu, ii).view(len(ub), n_items))
        return torch.cat(outs)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def train_rating(model_name, split, seed, k=64, lr=5e-3, reg=1e-4,
                 fair_w=0.0, batch=2048, max_epochs=40,
                 patience=3, log_curve=False, init_state=None):
    """Train any rating model; early stopping on validation RMSE."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if model_name == "NeuMFR":
        m = NeuMFR(split.n_users, split.n_items, k, split.global_mean)
    else:
        m = BiasedMF(split.n_users, split.n_items, k, split.global_mean)
    if init_state is not None:
        m.load_state_dict(init_state)
    adv = None
    if model_name == "ADV":
        adv = nn.Sequential(nn.Linear(k, 32), nn.ReLU(), nn.Linear(32, 2))
    params = list(m.parameters()) + (list(adv.parameters()) if adv else [])
    opt = torch.optim.Adam(params, lr=lr)
    tr = split.train
    U = torch.as_tensor(tr[:, 0], dtype=torch.long)
    I = torch.as_tensor(tr[:, 1], dtype=torch.long)
    Y = torch.as_tensor(tr[:, 2], dtype=torch.float32)
    ug = torch.as_tensor(split.user_group)
    vu = torch.as_tensor(split.val[:, 0], dtype=torch.long)
    vi = torch.as_tensor(split.val[:, 1], dtype=torch.long)
    best, best_state, bad, curve, epoch_times = 1e9, None, 0, [], []
    peak = rss_mb()
    for ep in range(max_epochs):
        with Timer() as t:
            perm = torch.as_tensor(rng.permutation(len(tr)))
            m.train()
            tot = {"mse": 0.0, "fair": 0.0, "n": 0}
            for s in range(0, len(tr), batch):
                b = perm[s:s + batch]
                u, i, y = U[b], I[b], Y[b]
                pred = m(u, i)
                mse = ((pred - y) ** 2).mean()
                loss = mse
                if model_name != "NeuMFR":
                    loss = loss + reg * ((m.P[u] ** 2).sum(1) + (m.Q[i] ** 2).sum(1)
                                         + m.bu[u] ** 2 + m.bi[i] ** 2).mean()
                else:
                    loss = loss + reg * sum((p ** 2).sum() for p in
                                            [m.gu(u), m.gi(i), m.mu_(u), m.mi(i)]) / len(b)
                f = torch.tensor(0.0)
                if model_name == "FOCF":
                    g = ug[u]
                    if (g == 1).any() and (g == 0).any():
                        e = pred - y
                        f = fair_w * (e[g == 1].mean() - e[g == 0].mean()) ** 2
                elif model_name == "ADV":
                    z = GradReverse.apply(m.P[u], 1.0)
                    f = fair_w * F.cross_entropy(adv(z), ug[u])
                loss = loss + f
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot["mse"] += mse.item() * len(b)
                tot["fair"] += float(f.detach() if torch.is_tensor(f) else f) * len(b)
                tot["n"] += len(b)
        epoch_times.append(t.s)
        peak = max(peak, rss_mb())
        m.eval()
        with torch.no_grad():
            vp = m(vu, vi).clamp(1, 5).numpy()
        vr = float(np.sqrt(np.mean((vp - split.val[:, 2]) ** 2)))
        curve.append({"epoch": ep + 1, "train_mse": tot["mse"] / tot["n"],
                      "train_fair": tot["fair"] / tot["n"], "val_rmse": vr})
        if vr < best - 1e-4:
            best, bad = vr, 0
            best_state = {a: b.clone() for a, b in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state)
    m.eval()
    info = {"epochs": len(curve), "sec_per_epoch": float(np.mean(epoch_times)),
            "train_sec": float(np.sum(epoch_times)), "peak_rss_mb": peak,
            "n_params": int(sum(p.numel() for p in m.parameters())),
            "best_val_rmse": best}
    if log_curve:
        info["curve"] = curve
    return m, info


def evaluate_rating_model(m, split, rank=True):
    te = split.test
    with torch.no_grad():
        p = m(torch.as_tensor(te[:, 0], dtype=torch.long),
              torch.as_tensor(te[:, 1], dtype=torch.long)).clamp(1, 5).numpy()
    res = rating_metrics(p, te, split)
    if rank:
        users = test_users(split)
        topk = topk_from_scores(m.score_all, split, users)
        res.update(ranking_metrics(topk, users, split, te))
    return res


# =============================================================================
# Ranking models
# =============================================================================
def norm_adj(split):
    R = split.train_csr()
    n = split.n_users + split.n_items
    A = sp.bmat([[None, R], [R.T, None]], format="csr")
    d = np.asarray(A.sum(1)).ravel()
    dinv = np.power(d, -0.5, where=d > 0, out=np.zeros_like(d))
    D = sp.diags(dinv)
    L = (D @ A @ D).tocoo()
    idx = torch.as_tensor(np.vstack([L.row, L.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.as_tensor(L.data, dtype=torch.float32),
                                   (n, n)).coalesce().to_sparse_csr()


class SymSpMM(torch.autograd.Function):
    """y = A x for a symmetric sparse A; backward is A g (much faster on CPU
    than the generic sparse backward)."""

    @staticmethod
    def forward(ctx, A, E):
        ctx.A = A
        return A @ E

    @staticmethod
    def backward(ctx, g):
        return None, ctx.A @ g


class EmbRec(nn.Module):
    """BPR-MF (layers=0) or LightGCN (layers>0)."""

    def __init__(self, split, k, layers=0):
        super().__init__()
        self.nu, self.ni, self.layers = split.n_users, split.n_items, layers
        self.P = nn.Parameter(torch.randn(split.n_users, k) * 0.1)
        self.Q = nn.Parameter(torch.randn(split.n_items, k) * 0.1)
        self.A = norm_adj(split) if layers > 0 else None
        self._cache = None

    def propagate(self):
        if self.layers == 0:
            return self.P, self.Q
        E = torch.cat([self.P, self.Q])
        out = [E]
        for _ in range(self.layers):
            E = SymSpMM.apply(self.A, E)
            out.append(E)
        E = torch.stack(out).mean(0)
        return E[:self.nu], E[self.nu:]

    def freeze(self):
        with torch.no_grad():
            self._cache = [t.detach() for t in self.propagate()]

    def score_all(self, u):
        Pu, Qi = self._cache
        return Pu[u] @ Qi.T


class NeuMF(nn.Module):
    def __init__(self, split, k, layers=(128, 64, 32)):
        super().__init__()
        self.m = NeuMFR(split.n_users, split.n_items, k, 0.0, layers)

    def forward(self, u, i):
        return self.m(u, i)

    def freeze(self):
        pass

    def score_all(self, u):
        return self.m.score_all(u)


class SASRec(nn.Module):
    def __init__(self, split, k, max_len=50, n_blocks=2, n_heads=1, drop=0.2):
        super().__init__()
        self.ni, self.max_len = split.n_items, max_len
        self.item = nn.Embedding(split.n_items + 1, k, padding_idx=0)
        self.pos = nn.Embedding(max_len, k)
        layer = nn.TransformerEncoderLayer(k, n_heads, k, drop, batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_blocks)
        self.norm = nn.LayerNorm(k)
        self.drop = nn.Dropout(drop)
        # training sequences ordered by time
        tr = split.train
        order = np.lexsort((split.train_ts, tr[:, 0]))
        u = tr[order, 0].astype(int)
        it = tr[order, 1].astype(int) + 1
        self.seqs = [[] for _ in range(split.n_users)]
        for a, b in zip(u, it):
            self.seqs[a].append(b)
        self._user_repr = None

    def encode(self, seq):            # seq: (b, L) item ids (0 = pad)
        L = seq.shape[1]
        x = self.item(seq) * math.sqrt(self.item.embedding_dim)
        x = self.drop(x + self.pos(torch.arange(L)).unsqueeze(0))
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)
        x = self.enc(x, mask=mask, src_key_padding_mask=(seq == 0))
        return self.norm(x)

    def pad(self, s):
        s = s[-self.max_len:]
        return [0] * (self.max_len - len(s)) + s

    def freeze(self):
        self.eval()
        reps = []
        with torch.no_grad():
            for s in range(0, len(self.seqs), 512):
                seq = torch.tensor([self.pad(x) for x in self.seqs[s:s + 512]])
                reps.append(self.encode(seq)[:, -1])
        self._user_repr = torch.cat(reps)

    def score_all(self, u):
        return self._user_repr[u] @ self.item.weight[1:].T


def sample_neg(rng, csr, users, n_items, n=1):
    neg = rng.integers(0, n_items, size=(len(users), n))
    # resample collisions once (k-core data is sparse, collisions are rare)
    for c in range(n):
        hit = np.asarray(csr[users, neg[:, c]]).ravel() > 0
        neg[hit, c] = rng.integers(0, n_items, size=hit.sum())
    return neg


def train_ranking(model_name, split, seed, k=64, lr=1e-3, reg=1e-4,
                  pop_w=0.0, batch=4096, max_epochs=60,
                  eval_every=2, patience=4, log_curve=False, min_epochs=20):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    csr = split.train_csr()
    if model_name in ("BPRMF",):
        m = EmbRec(split, k, 0)
    elif model_name in ("LightGCN", "LightGCN-PopCorr"):
        m = EmbRec(split, k, 3)
    elif model_name == "NeuMF":
        m = NeuMF(split, k)
    elif model_name == "SASRec":
        m = SASRec(split, k)
    else:
        raise ValueError(model_name)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    pop = torch.as_tensor(np.log1p(split.item_pop), dtype=torch.float32)
    tr = split.train
    U = tr[:, 0].astype(int)
    I = tr[:, 1].astype(int)
    vusers = eval_users(split, split.val)
    if len(vusers) > 3000:      # validation on a fixed 3,000-user sample
        vusers = np.sort(np.random.default_rng(seed).choice(vusers, 3000, replace=False))
    excl_val = split.seen_csr(False)
    best, best_state, bad, curve, times = -1, None, 0, [], []
    n_improve = 0
    peak = rss_mb()
    for ep in range(max_epochs):
        m.train()
        with Timer() as t:
            tot, n = 0.0, 0
            if model_name == "SASRec":
                for _ in range(10):   # one "epoch" = 10 passes over the users
                    a_, b_ = _sasrec_epoch(m, opt, rng, csr, split, reg, batch=256)
                    tot += a_
                    n += b_
            else:
                perm = rng.permutation(len(tr))
                for s in range(0, len(tr), batch):
                    b = perm[s:s + batch]
                    u, i = U[b], I[b]
                    ut, it = torch.as_tensor(u), torch.as_tensor(i)
                    if model_name == "NeuMF":
                        neg = torch.as_tensor(sample_neg(rng, csr, u, split.n_items, 4))
                        uu = ut.repeat_interleave(5)
                        ii = torch.cat([it.unsqueeze(1), neg], 1).view(-1)
                        lab = torch.zeros(len(b), 5)
                        lab[:, 0] = 1
                        loss = F.binary_cross_entropy_with_logits(m(uu, ii), lab.view(-1))
                    else:
                        j = torch.as_tensor(sample_neg(rng, csr, u, split.n_items, 1)[:, 0])
                        Pu, Qi = m.propagate()
                        pu, qi, qj = Pu[ut], Qi[it], Qi[j]
                        xi, xj = (pu * qi).sum(1), (pu * qj).sum(1)
                        loss = -F.logsigmoid(xi - xj).mean()
                        loss = loss + reg * ((m.P[ut] ** 2).sum(1) + (m.Q[it] ** 2).sum(1)
                                             + (m.Q[j] ** 2).sum(1)).mean()
                        if model_name == "LightGCN-PopCorr":
                            # Zhu et al. (2021): penalise correlation between
                            # positive-item scores and item popularity
                            pp = pop[it]
                            a = xi - xi.mean()
                            c = pp - pp.mean()
                            corr = (a * c).sum() / (a.norm() * c.norm() + 1e-8)
                            loss = loss + pop_w * corr.abs()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot += loss.item() * len(b)
                    n += len(b)
        times.append(t.s)
        peak = max(peak, rss_mb())
        rec = {"epoch": ep + 1, "train_loss": tot / max(n, 1)}
        if (ep + 1) % eval_every == 0:
            m.eval()
            m.freeze()
            topk = topk_from_scores(m.score_all, split, vusers, exclude=excl_val)
            v = ranking_metrics(topk, vusers, split, split.val)["NDCG@10"]
            rec["val_ndcg"] = v
            if v > best + 1e-5:
                n_improve += 1
                best, bad = v, 0
                best_state = {a: b.clone() for a, b in m.state_dict().items()}
            elif n_improve >= 2:
                # Patience only counts once validation NDCG has improved on its
                # first evaluation, so a run whose early epochs are flat (slow
                # start from a pooled initialisation) is not stopped before it
                # starts to learn.  For every run that improves after its first
                # evaluation this is identical to plain early stopping.
                bad += 1
                # never stop before min_epochs: on small data some seeds sit
                # on a plateau for the first epochs before they improve
                if bad >= patience and ep + 1 >= min_epochs:
                    curve.append(rec)
                    break
        curve.append(rec)
    if best_state is not None:
        m.load_state_dict(best_state)
    m.eval()
    m.freeze()
    info = {"epochs": len(curve), "sec_per_epoch": float(np.mean(times)),
            "train_sec": float(np.sum(times)), "peak_rss_mb": peak,
            "n_params": int(sum(p.numel() for p in m.parameters())),
            "best_val_ndcg": best}
    if log_curve:
        info["curve"] = curve
    return m, info


def _sasrec_epoch(m, opt, rng, csr, split, reg, batch=256):
    users = rng.permutation(split.n_users)
    tot, n = 0.0, 0
    L = m.max_len
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        seq, pos = [], []
        for u in ub:
            x = m.seqs[u]
            seq.append(m.pad(x[:-1]))
            pos.append(m.pad(x[1:]))
        seq, pos = torch.tensor(seq), torch.tensor(pos)
        neg = torch.as_tensor(rng.integers(1, split.n_items + 1, size=pos.shape))
        h = m.encode(seq)
        lp = (h * m.item(pos)).sum(-1)
        ln = (h * m.item(neg)).sum(-1)
        msk = pos > 0
        loss = (F.binary_cross_entropy_with_logits(lp[msk], torch.ones_like(lp[msk])) +
                F.binary_cross_entropy_with_logits(ln[msk], torch.zeros_like(ln[msk])))
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item() * len(ub)
        n += len(ub)
    return tot, n


def evaluate_ranking_model(m, split, rerank=None):
    te = split.test
    users = test_users(split)
    if rerank is None:
        topk = topk_from_scores(m.score_all, split, users)
    else:
        cand = topk_from_scores(m.score_all, split, users, k=100)
        topk = xquad_rerank(m, split, users, cand, lam=rerank)
    return ranking_metrics(topk, users, split, te)


def xquad_rerank(m, split, users, cand, lam=0.5, k=TOPK):
    """Popularity-aware xQuAD (Abdollahpouri et al., FLAIRS 2019) with the two
    categories head / tail; P(c|u) is the user's head/tail profile share."""
    csr = split.train_csr()
    out = np.zeros((len(users), k), dtype=np.int64)
    for r, u in enumerate(users):
        with torch.no_grad():
            sc = m.score_all(torch.tensor([u]))[0, cand[r]].numpy()
        sc = (sc - sc.min()) / (sc.max() - sc.min() + 1e-12)
        prof = csr[u].indices
        p_head = split.item_group[prof].mean() if len(prof) else 0.5
        pcu = {1: p_head, 0: 1 - p_head}
        grp = split.item_group[cand[r]]
        chosen, covered = [], {0: 0.0, 1: 0.0}
        avail = np.ones(len(cand[r]), bool)
        for _ in range(k):
            div = np.array([pcu[g] * (1.0 if covered[g] == 0 else 0.0) for g in grp])
            f = (1 - lam) * sc + lam * div
            f[~avail] = -np.inf
            j = int(np.argmax(f))
            chosen.append(cand[r][j])
            covered[grp[j]] = 1.0
            avail[j] = False
        out[r] = chosen
    return out
