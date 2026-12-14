"""Closed-form ALS backbones (NumPy).

BiasedALS    r_hat = mu + b_u + b_i + p_u.q_i, alternating ridge regression
ImplicitALS  Hu, Koren & Volinsky (2008), confidence c = 1 + alpha * r

Both expose the exact user fold-in (the last half-step of training is a user
step), which the counterfactual / unlearning / update studies rely on.
"""
import numpy as np


def _csr_views(split):
    tr = split.train
    def csr(rows, cols, vals, n):
        order = np.argsort(rows, kind="stable")
        ptr = np.zeros(n + 1, dtype=np.int64)
        np.add.at(ptr, rows[order] + 1, 1)
        return np.cumsum(ptr), cols[order], vals[order]
    u, i, r = tr[:, 0].astype(np.int64), tr[:, 1].astype(np.int64), tr[:, 2]
    return csr(u, i, r, split.n_users), csr(i, u, r, split.n_items)


class BiasedALS:
    kind = "rating"

    def __init__(self, k=64, lam=10.0, iters=15, seed=0):
        self.k, self.lam, self.iters, self.seed = k, lam, iters, seed

    def fit(self, split, val_cb=None, init=None, mu=None):
        """init: optional (P, Q, bu, bi) warm start; mu: optional fixed global mean."""
        rng = np.random.default_rng(self.seed)
        self.mu = split.global_mean if mu is None else mu
        if init is None:
            self.P = rng.normal(0, 0.1, (split.n_users, self.k))
            self.Q = rng.normal(0, 0.1, (split.n_items, self.k))
            self.bu = np.zeros(split.n_users)
            self.bi = np.zeros(split.n_items)
        else:
            self.P, self.Q, self.bu, self.bi = (np.array(x, copy=True) for x in init)
        (self.up, self.ui, self.ur), (self.ip, self.iu, self.ir) = _csr_views(split)
        self.curve = []
        for it in range(self.iters):
            self.bi, self.Q = self._solve(self.ip, self.iu, self.ir, self.P, self.bu, split.n_items)
            self.bu, self.P = self._solve(self.up, self.ui, self.ur, self.Q, self.bi, split.n_users)
            if val_cb is not None:
                self.curve.append(val_cb(self, it + 1))
        return self

    def _solve(self, ptr, idx, r, F, fb, n):
        k1 = self.k + 1
        lamI = self.lam * np.eye(k1)
        out = np.zeros((n, k1))
        X_all = np.hstack([np.ones((F.shape[0], 1)), F])
        for a in range(n):
            s, e = ptr[a], ptr[a + 1]
            if s == e:
                continue
            j = idx[s:e]
            X = X_all[j]
            y = r[s:e] - self.mu - fb[j]
            out[a] = np.linalg.solve(X.T @ X + lamI, X.T @ y)
        return out[:, 0], out[:, 1:]

    def predict(self, u, i):
        return self.mu + self.bu[u] + self.bi[i] + np.sum(self.P[u] * self.Q[i], axis=-1)

    def score_users(self, users):
        users = np.asarray(users)
        return self.bi[None, :] + self.P[users] @ self.Q.T

    def foldin(self, items, ratings):
        X = np.hstack([np.ones((len(items), 1)), self.Q[items]])
        y = ratings - self.mu - self.bi[items]
        th = np.linalg.solve(X.T @ X + self.lam * np.eye(self.k + 1), X.T @ y)
        return th[0], th[1:]

    # --- interface used by rsbench.cf (exact counterfactuals) ---
    off = 1

    def rank_scores(self, p):
        return self.bi + self.Q @ p

    def foldin_system(self, items, ratings):
        X = np.hstack([np.ones((len(items), 1)), self.Q[items]])
        y = np.asarray(ratings, float) - self.mu - self.bi[items]
        A = X.T @ X + self.lam * np.eye(self.k + 1)
        return A, X.T @ y, X, np.ones(len(items)), y

    def profile(self, u):
        s, e = self.up[u], self.up[u + 1]
        return self.ui[s:e].astype(np.int64), self.ur[s:e]


class FoldInSurrogate:
    """User-side ridge surrogate of any item-factor model (e.g. SGD-trained
    BPR-MF): item factors Q are frozen, and every user vector is the implicit
    ALS fold-in solution on those factors. Counterfactuals computed on it are
    exact *for the surrogate*; its agreement with the original model's top-N
    is reported as fidelity."""
    kind = "ranking"
    off = 0

    def __init__(self, Q, split, lam=10.0, alpha=1.0):
        self.Q = np.asarray(Q, dtype=np.float64)
        self.k = self.Q.shape[1]
        self.lam, self.alpha = lam, alpha
        (self.up, self.ui, self.ur), _ = _csr_views(split)
        G = self.Q.T @ self.Q + lam * np.eye(self.k)
        self.P = np.zeros((split.n_users, self.k))
        for u in range(split.n_users):
            s, e = self.up[u], self.up[u + 1]
            if s == e:
                continue
            X = self.Q[self.ui[s:e]]
            c = 1.0 + alpha * self.ur[s:e]
            self.P[u] = np.linalg.solve(G + (X.T * (c - 1)) @ X, X.T @ c)
        self._bi = np.zeros(self.Q.shape[0])

    @property
    def bi(self):
        return self._bi

    def score_users(self, users):
        return self.P[np.asarray(users)] @ self.Q.T

    def rank_scores(self, p):
        return self.Q @ p

    def foldin_system(self, items, ratings):
        X = self.Q[items]
        c = 1.0 + self.alpha * np.asarray(ratings, float)
        A = self.Q.T @ self.Q + self.lam * np.eye(self.k) + (X.T * (c - 1)) @ X
        return A, X.T @ c, X, c - 1, c

    def profile(self, u):
        s, e = self.up[u], self.up[u + 1]
        return self.ui[s:e].astype(np.int64), self.ur[s:e]


class ImplicitALS:
    kind = "ranking"

    def __init__(self, k=64, lam=10.0, alpha=5.0, iters=15, seed=0):
        self.k, self.lam, self.alpha, self.iters, self.seed = k, lam, alpha, iters, seed

    def fit(self, split, val_cb=None, init=None):
        """init: optional (P, Q) warm start."""
        rng = np.random.default_rng(self.seed)
        if init is None:
            self.P = rng.normal(0, 0.01, (split.n_users, self.k))
            self.Q = rng.normal(0, 0.01, (split.n_items, self.k))
        else:
            self.P, self.Q = (np.array(x, copy=True) for x in init)
        (self.up, self.ui, self.ur), (self.ip, self.iu, self.ir) = _csr_views(split)
        self.curve = []
        for it in range(self.iters):
            self.Q = self._step(self.ip, self.iu, self.ir, self.P, split.n_items)
            self.P = self._step(self.up, self.ui, self.ur, self.Q, split.n_users)
            if val_cb is not None:
                self.curve.append(val_cb(self, it + 1))
        return self

    def _step(self, ptr, idx, r, F, n):
        FtF = F.T @ F + self.lam * np.eye(self.k)
        out = np.zeros((n, self.k))
        for a in range(n):
            s, e = ptr[a], ptr[a + 1]
            if s == e:
                continue
            X = F[idx[s:e]]
            c = 1.0 + self.alpha * r[s:e]
            out[a] = np.linalg.solve(FtF + (X.T * (c - 1)) @ X, X.T @ c)
        return out

    def score_users(self, users):
        return self.P[np.asarray(users)] @ self.Q.T

    def foldin(self, items, ratings):
        X = self.Q[items]
        c = 1.0 + self.alpha * np.asarray(ratings, float)
        A = self.Q.T @ self.Q + self.lam * np.eye(self.k) + (X.T * (c - 1)) @ X
        return np.linalg.solve(A, X.T @ c)

    # --- interface used by rsbench.cf (exact counterfactuals) ---
    off = 0

    @property
    def bi(self):
        return np.zeros(self.Q.shape[0])

    def rank_scores(self, p):
        return self.Q @ p

    def foldin_system(self, items, ratings):
        X = self.Q[items]
        c = 1.0 + self.alpha * np.asarray(ratings, float)
        A = self.Q.T @ self.Q + self.lam * np.eye(self.k) + (X.T * (c - 1)) @ X
        return A, X.T @ c, X, c - 1, c

    def profile(self, u):
        s, e = self.up[u], self.up[u + 1]
        return self.ui[s:e].astype(np.int64), self.ur[s:e]
