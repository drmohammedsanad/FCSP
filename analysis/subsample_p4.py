"""P4 RQ3: how often does a study with fewer seeds reach the ten-seed verdict?

For n in {3, 5}, every subset of n of the ten seeds is treated as one smaller
study: the paired t-tests of all intervention-metric pairs of a dataset and
protocol are recomputed on those seeds and Holm-corrected within that family,
exactly as for the full study (analysis/agg_p4.py). We report the share of
subsets whose verdict (improves / worsens / no significant change) equals the
ten-seed verdict, per dataset, protocol and verdict type.
Writes analysis/out/p4_subsample.csv and tables/subsample.tex.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rsbench.stats import holm  # noqa: E402
from analysis.agg_p4 import PAIRS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
MS = os.path.join(os.environ.get("PAPER_DIR", os.path.join(ROOT, "paper")))
NAMES = {"ml1m": "MovieLens-1M", "douban": "Douban", "amazon": "Amazon Books", "yelp": "Yelp"}


def verdicts(diffs, seeds):
    """diffs: list of (key, direction, Series indexed by seed). Returns {key: verdict}."""
    ps, keys, signs = [], [], []
    for key, direction, x in diffs:
        v = x.loc[list(seeds)].values.astype(float)
        sd = v.std(ddof=1)
        p = stats.ttest_1samp(v, 0).pvalue if sd > 0 else (0.0 if v.mean() != 0 else 1.0)
        ps.append(p)
        keys.append(key)
        signs.append(np.sign(v.mean()) == np.sign(direction))
    return {k: (("improves" if s else "worsens") if ph < 0.05 else "n.s.")
            for k, s, ph in zip(keys, signs, holm(ps))}


def main():
    df = pd.read_csv(os.path.join(OUT, "p4_raw.csv"))
    rows = []
    for (ds, proto), d in df.groupby(["dataset", "protocol"]):
        diffs = []
        for fm, (base, mets) in PAIRS.items():
            a = d[d.model == fm].set_index("seed")
            b = d[d.model == base].set_index("seed")
            s = sorted(set(a.index) & set(b.index))
            if len(s) < 10:
                continue
            for met, direction in mets.items():
                diffs.append(((fm, met), direction, (a.loc[s, met] - b.loc[s, met])))
        seeds = list(range(10))
        full = verdicts(diffs, seeds)
        for n in (3, 5):
            hits = {k: 0 for k in full}
            subsets = list(itertools.combinations(seeds, n))
            for sub in subsets:
                v = verdicts(diffs, sub)
                for k in full:
                    hits[k] += v[k] == full[k]
            for k in full:
                rows.append({"dataset": ds, "protocol": proto, "method": k[0], "metric": k[1], "n": n,
                             "full_verdict": full[k], "reproduced": hits[k] / len(subsets)})
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "p4_subsample.csv"), index=False)
    R["sig"] = np.where(R.full_verdict == "n.s.", "n.s. with 10 seeds", "significant with 10 seeds")
    T = R.groupby(["dataset", "sig", "n"]).reproduced.mean().unstack("n")
    C = R.groupby(["dataset", "sig"]).size() // 2
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Share of smaller studies (every subset of 3 or 5 of the ten seeds, both protocols) that "
             r"reach the ten-seed verdict, averaged over intervention--metric pairs. $k$: number of pairs "
             r"(over both protocols).}\label{tab:subsample}",
             r"\begin{tabular}{llrrr}\toprule",
             r"Dataset & Ten-seed verdict & $k$ & 3 seeds & 5 seeds\\\midrule"]
    for ds in ["ml1m", "douban", "amazon", "yelp"]:
        for sig in ["significant with 10 seeds", "n.s. with 10 seeds"]:
            if (ds, sig) not in T.index:
                continue
            lab = NAMES[ds] if sig.startswith("significant") else ""
            lines.append(f"{lab} & {sig.split(' with')[0]} & {C.loc[(ds, sig)]} & "
                         f"{T.loc[(ds, sig), 3]:.2f} & {T.loc[(ds, sig), 5]:.2f}\\\\")
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    with open(os.path.join(MS, "tables", "subsample.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(T.round(3))
    print(R.groupby(["sig", "n"]).reproduced.mean().round(3))


if __name__ == "__main__":
    main()
