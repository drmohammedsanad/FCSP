"""Aggregate P4: do fairness conclusions survive the split protocol and the seed?

Input: results/p4/<dataset>/<model>_<protocol>_s<seed>.json (rsbench.run).
Outputs (analysis/out/):
  p4_summary.csv     mean, std, n over seeds per dataset x protocol x model x metric
  p4_effects.csv     each fairness intervention vs its base model, per protocol:
                     paired difference over seeds, d_z, paired t p-value (Holm within
                     dataset x protocol), conclusion (+/-/0), agreement across protocols,
                     and seeds needed for 80% power at the observed d_z
  p4_rankcorr.csv    Kendall tau between model rankings under random vs temporal
  p4_varshare.csv    share of total variance of each metric due to model, protocol,
                     model x protocol and seed (residual), per dataset (sums of squares)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rsbench.stats import holm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
MODELS = ["MF", "FOCF", "ADV", "BPRMF", "LightGCN", "LightGCN-PopCorr", "BPRMF-xQuAD", "NeuMF"]
METRICS = ["RMSE", "NDCG@10", "R@10", "UGF", "APLT", "Coverage", "Gini", "ExpGap",
           "U_val", "U_abs", "RMSE_gap_user", "RMSE_gap_item", "NDCG_active", "NDCG_inactive"]
# fairness intervention -> (base model, metrics on which it claims to help, direction: -1 lower is fairer)
PAIRS = {
    "FOCF": ("MF", {"U_val": -1, "U_abs": -1, "RMSE_gap_user": -1, "RMSE": -1}),
    "ADV": ("MF", {"U_val": -1, "U_abs": -1, "RMSE_gap_user": -1, "RMSE": -1}),
    "LightGCN-PopCorr": ("LightGCN", {"APLT": 1, "Gini": -1, "Coverage": 1, "UGF": -1, "NDCG@10": 1}),
    "BPRMF-xQuAD": ("BPRMF", {"APLT": 1, "Gini": -1, "Coverage": 1, "UGF": -1, "NDCG@10": 1}),
}


def seeds_for_power(dz, alpha=0.05, power=0.8, nmax=200):
    if not np.isfinite(dz) or dz == 0:
        return np.nan
    for n in range(3, nmax + 1):
        df = n - 1
        tcrit = stats.t.ppf(1 - alpha / 2, df)
        nc = abs(dz) * np.sqrt(n)
        pw = 1 - stats.nct.cdf(tcrit, df, nc) + stats.nct.cdf(-tcrit, df, nc)
        if pw >= power:
            return n
    return np.inf


def load(tag="p4"):
    rows = []
    for f in glob.glob(os.path.join(ROOT, "results", tag, "*", "*.json")):
        r = json.load(open(f))
        if r["model"] not in MODELS:
            continue
        rows.append({"dataset": r["dataset"], "model": r["model"], "protocol": r["protocol"],
                     "seed": r["seed"], **{m: r["metrics"].get(m, np.nan) for m in METRICS}})
    return pd.DataFrame(rows)


def main(tag="p4"):
    os.makedirs(OUT, exist_ok=True)
    df = load(tag)
    df.to_csv(os.path.join(OUT, f"{tag}_raw.csv"), index=False)
    summ = df.groupby(["dataset", "protocol", "model"])[METRICS].agg(["mean", "std", "count"])
    summ.to_csv(os.path.join(OUT, f"{tag}_summary.csv"))
    # ---- intervention effects per protocol
    eff = []
    for (ds, proto), d in df.groupby(["dataset", "protocol"]):
        recs, ps = [], []
        for fm, (base, mets) in PAIRS.items():
            a = d[d.model == fm].set_index("seed")
            b = d[d.model == base].set_index("seed")
            s = sorted(set(a.index) & set(b.index))
            if len(s) < 3:
                continue
            for met, direction in mets.items():
                x = (a.loc[s, met] - b.loc[s, met]).values.astype(float)
                if np.all(np.isnan(x)):
                    continue
                sd = x.std(ddof=1)
                dz = x.mean() / sd if sd > 0 else np.nan
                p = stats.ttest_1samp(x, 0).pvalue if sd > 0 else (0.0 if x.mean() != 0 else 1.0)
                recs.append({"dataset": ds, "protocol": proto, "method": fm, "base": base, "metric": met,
                             "direction": direction, "n_seeds": len(s), "base_mean": b.loc[s, met].mean(),
                             "method_mean": a.loc[s, met].mean(), "diff": x.mean(), "sd_diff": sd, "d_z": dz,
                             "p": p, "seeds_for_80pct_power": seeds_for_power(dz)})
                ps.append(p)
        for rr, ph in zip(recs, holm(ps)):
            rr["p_holm"] = ph
            better = np.sign(rr["diff"]) == np.sign(rr["direction"])
            rr["conclusion"] = ("improves" if better else "worsens") if ph < 0.05 else "no significant change"
            eff.append(rr)
    E = pd.DataFrame(eff)
    if len(E):
        piv = E.pivot_table(index=["dataset", "method", "metric"], columns="protocol", values="conclusion",
                            aggfunc="first")
        if {"random", "temporal"} <= set(piv.columns):
            piv["agree"] = piv["random"] == piv["temporal"]
            E = E.merge(piv["agree"].reset_index(), on=["dataset", "method", "metric"], how="left")
    E.to_csv(os.path.join(OUT, f"{tag}_effects.csv"), index=False)
    # ---- ranking agreement across protocols
    rc = []
    for ds, d in df.groupby("dataset"):
        m = d.groupby(["protocol", "model"])[METRICS].mean()
        if not {"random", "temporal"} <= set(m.index.get_level_values(0)):
            continue
        for met in METRICS:
            a, b = m.loc["random", met], m.loc["temporal", met]
            common = a.dropna().index.intersection(b.dropna().index)
            if len(common) >= 4:
                tau = stats.kendalltau(a[common], b[common])
                rc.append({"dataset": ds, "metric": met, "n_models": len(common), "tau": tau.statistic,
                           "p": tau.pvalue,
                           "best_random": a[common].idxmax(), "best_temporal": b[common].idxmax()})
    pd.DataFrame(rc).to_csv(os.path.join(OUT, f"{tag}_rankcorr.csv"), index=False)
    # ---- variance shares (balanced-ish two-way layout, sums of squares)
    vs = []
    for ds, d in df.groupby("dataset"):
        for met in METRICS:
            x = d.dropna(subset=[met])
            if x.protocol.nunique() < 2:
                continue
            g = x[met].mean()
            sst = ((x[met] - g) ** 2).sum()
            if sst == 0:
                continue
            cell = x.groupby(["model", "protocol"])[met].transform("mean")
            mm = x.groupby("model")[met].transform("mean")
            pm = x.groupby("protocol")[met].transform("mean")
            ss_model = ((mm - g) ** 2).sum()
            ss_proto = ((pm - g) ** 2).sum()
            ss_inter = ((cell - mm - pm + g) ** 2).sum()
            ss_seed = ((x[met] - cell) ** 2).sum()
            vs.append({"dataset": ds, "metric": met, "model": ss_model / sst, "protocol": ss_proto / sst,
                       "model_x_protocol": ss_inter / sst, "seed": ss_seed / sst})
    pd.DataFrame(vs).to_csv(os.path.join(OUT, f"{tag}_varshare.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df.groupby(["dataset", "protocol"]).model.value_counts().unstack().fillna(0).astype(int))
    if len(E):
        print(E[["dataset", "protocol", "method", "metric", "diff", "d_z", "p_holm", "conclusion"]]
              .round(4).to_string())


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
