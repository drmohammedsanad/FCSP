"""Datasets and splits.

Two split protocols:
  random   per-user random 70/10/20 split; the seed sets the split
  temporal per-user chronological split: oldest 70% train, next 10% val, last 20% test
           (seed only sets initialisation); needed for sequential models and for
           studies of model updates over time.
Groups (head/tail items, active/inactive users) are computed from the training split.
"""
import os
import random
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config as C


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


@dataclass
class Split:
    name: str
    protocol: str
    seed: int
    n_users: int
    n_items: int
    train: np.ndarray            # (n,3) user,item,rating float64
    val: np.ndarray
    test: np.ndarray
    train_ts: np.ndarray
    item_group: np.ndarray       # 1 = head, 0 = tail
    user_group: np.ndarray       # 1 = active, 0 = inactive
    item_pop: np.ndarray
    user_act: np.ndarray
    global_mean: float
    extra_user_groups: dict = field(default_factory=dict)
    item_titles: dict = field(default_factory=dict)
    item_genres: dict = field(default_factory=dict)
    raw_user_ids: np.ndarray = None
    raw_item_ids: np.ndarray = None

    def _csr(self, t):
        return sp.csr_matrix((np.ones(len(t), dtype=np.float32),
                              (t[:, 0].astype(int), t[:, 1].astype(int))),
                             shape=(self.n_users, self.n_items))

    def train_csr(self):
        if not hasattr(self, "_tcsr"):
            self._tcsr = self._csr(self.train)
        return self._tcsr

    def seen_csr(self, include_val=True):
        parts = [self.train] + ([self.val] if include_val else [])
        return self._csr(np.vstack(parts))

    def rating_csr(self, part="train"):
        t = getattr(self, part)
        return sp.csr_matrix((t[:, 2], (t[:, 0].astype(int), t[:, 1].astype(int))),
                             shape=(self.n_users, self.n_items))

    def summary(self):
        return {"dataset": self.name, "protocol": self.protocol, "seed": self.seed,
                "users": self.n_users, "items": self.n_items,
                "train": len(self.train), "val": len(self.val), "test": len(self.test),
                "density": (len(self.train) + len(self.val) + len(self.test))
                / (self.n_users * self.n_items)}


_RAW_CACHE = {}


def _read(name):
    if name not in _RAW_CACHE:
        df = pd.read_csv(os.path.join(C.DATA, f"{name}.csv"))
        _RAW_CACHE[name] = df
    return _RAW_CACHE[name]


def load_split(name, seed, protocol="random", val_frac=0.1, test_frac=0.2):
    df = _read(name)
    uids, u = np.unique(df.user.values, return_inverse=True)
    iids, i = np.unique(df.item.values.astype(str), return_inverse=True)
    r = df.rating.values.astype(np.float64)
    ts = df.ts.values.astype(np.int64)
    rng = np.random.default_rng(seed)
    if protocol == "random":
        order = rng.permutation(len(df))
        u, i, r, ts = u[order], i[order], r[order], ts[order]
        srt = np.argsort(u, kind="stable")
    elif protocol == "temporal":
        # newest first inside each user, ties broken by a fixed (seed-independent) order
        tie = np.random.default_rng(12345).random(len(df))
        srt = np.lexsort((tie, -ts, u))
    else:
        raise ValueError(protocol)
    counts = np.bincount(u)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    pos = np.empty(len(u), dtype=np.int64)
    pos[srt] = np.arange(len(u)) - np.repeat(starts, counts)
    n_u = counts[u]
    n_test = np.maximum(1, np.floor(n_u * test_frac)).astype(int)
    n_val = np.maximum(1, np.floor(n_u * val_frac)).astype(int)
    is_test = pos < n_test
    is_val = (~is_test) & (pos < n_test + n_val)
    is_train = ~(is_test | is_val)
    trn = np.stack([u[is_train], i[is_train], r[is_train]], 1)
    val = np.stack([u[is_val], i[is_val], r[is_val]], 1)
    tst = np.stack([u[is_test], i[is_test], r[is_test]], 1)
    seen_items = np.zeros(len(iids), bool)
    seen_items[trn[:, 1].astype(int)] = True
    val = val[seen_items[val[:, 1].astype(int)]]
    tst = tst[seen_items[tst[:, 1].astype(int)]]

    n_users, n_items = len(uids), len(iids)
    item_pop = np.bincount(trn[:, 1].astype(int), minlength=n_items)
    user_act = np.bincount(trn[:, 0].astype(int), minlength=n_users)
    item_group = np.zeros(n_items, dtype=np.int64)
    item_group[np.argsort(-item_pop, kind="stable")[:int(C.HEAD_SHARE * n_items)]] = 1
    user_group = np.zeros(n_users, dtype=np.int64)
    user_group[np.argsort(-user_act, kind="stable")[:int(C.ACTIVE_SHARE * n_users)]] = 1

    s = Split(name, protocol, seed, n_users, n_items, trn, val, tst, ts[is_train],
              item_group, user_group, item_pop, user_act, float(trn[:, 2].mean()),
              raw_user_ids=uids, raw_item_ids=iids)
    upath = os.path.join(C.DATA, f"{name}_users.csv")
    if os.path.exists(upath):
        us = pd.read_csv(upath)
        if "gender" in us:
            g = dict(zip(us.user, (us.gender == "M").astype(int)))
            s.extra_user_groups["gender"] = np.array([g.get(x, 0) for x in uids])
    tpath = os.path.join(C.DATA, f"{name}_items.csv")
    if os.path.exists(tpath):
        t = pd.read_csv(tpath, dtype={"item": str})
        idx = {x: k for k, x in enumerate(iids)}
        s.item_titles = {idx[a]: b for a, b in zip(t.item, t.title) if a in idx}
        if "genres" in t:
            s.item_genres = {idx[a]: str(g) for a, g in zip(t.item, t.genres) if a in idx}
    return s
