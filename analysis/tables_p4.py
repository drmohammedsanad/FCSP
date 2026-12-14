"""P4 (KAIS) tables and figures from analysis/out/p4_*.csv (run agg_p4.py first)."""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
MS = os.path.join(os.environ.get("PAPER_DIR", os.path.join(ROOT, "paper")))
NAMES = {"ml1m": "MovieLens-1M", "douban": "Douban", "amazon": "Amazon Books", "yelp": "Yelp"}
SHORT = {"improves": "+", "worsens": "$-$", "no significant change": "0"}
MET = {"U_val": "$U_{\\mathrm{val}}$", "U_abs": "$U_{\\mathrm{abs}}$", "RMSE_gap_user": "RMSE gap",
       "RMSE": "RMSE", "APLT": "APLT", "Gini": "Gini", "Coverage": "Coverage", "UGF": "UGF",
       "NDCG@10": "NDCG@10"}


def esc(s):
    return s.replace("_", "\\_")


METHODS = [("FOCF", "MF"), ("ADV", "MF"), ("BPRMF-xQuAD", "BPR-MF"), ("LightGCN-PopCorr", "LightGCN")]
MLAB = {"FOCF": "FOCF", "ADV": "ADV", "BPRMF-xQuAD": "BPR-MF + xQuAD", "LightGCN-PopCorr": "LightGCN + PopCorr"}
METORDER = ["U_val", "U_abs", "RMSE_gap_user", "UGF", "APLT", "Coverage", "Gini", "RMSE", "NDCG@10"]


def verdict_table(E):
    """One row per intervention and metric, one column per dataset: random/temporal verdict."""
    if E.empty or "agree" not in E:
        return None
    V = E.set_index(["method", "metric", "dataset", "protocol"]).conclusion
    rows = []
    for m, base in METHODS:
        mets = [x for x in METORDER if (m, x) in set(zip(E.method, E.metric))]
        for i, met in enumerate(mets):
            cells = []
            for ds in NAMES:
                try:
                    cr, ct = V[(m, met, ds, "random")], V[(m, met, ds, "temporal")]
                except KeyError:
                    cells.append("--")
                    continue
                c = f"{SHORT[cr]}\\,/\\,{SHORT[ct]}"
                cells.append(f"\\textbf{{{c}}}" if cr != ct else c)
            lab = f"{MLAB[m]}" if i == 0 else ""
            rows.append(f"{lab} & {MET.get(met, esc(met))} & " + " & ".join(cells) + "\\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    return ("\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
            "\\caption{Verdict on each fairness intervention relative to its base model, random\\,/\\,temporal "
            "protocol: + improves, $-$ worsens, 0 no significant change (paired $t$ over ten seeds, Holm-corrected "
            "within dataset and protocol). FOCF and ADV are compared with MF, xQuAD with BPR-MF and PopCorr "
            "with LightGCN. RMSE and NDCG@10 give the accuracy cost. Bold: the verdict changes with "
            "the protocol.}\\label{tab:verdicts}\n"
            "\\begin{tabular}{llcccc}\\toprule\nIntervention & Metric & " + " & ".join(NAMES.values())
            + "\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def main():
    os.makedirs(os.path.join(MS, "tables"), exist_ok=True)
    os.makedirs(os.path.join(MS, "figures"), exist_ok=True)
    E = pd.read_csv(os.path.join(OUT, "p4_effects.csv"))
    t = verdict_table(E)
    if t:
        open(os.path.join(MS, "tables", "verdicts.tex"), "w", encoding="utf-8").write(t)
    if "agree" in E:
        a = E.dropna(subset=["agree"]).drop_duplicates(["dataset", "method", "metric"])
        print("verdict agreement:", round(a.agree.mean(), 3), "of", len(a))
    rc = pd.read_csv(os.path.join(OUT, "p4_rankcorr.csv"))
    if len(rc):
        piv = rc.pivot_table(index="metric", columns="dataset", values="tau")
        lines = [f"{MET.get(m, esc(m))} & " + " & ".join(f"{piv.loc[m, d]:.2f}" if d in piv and pd.notna(piv.loc[m, d])
                                                         else "--" for d in NAMES) + "\\\\" for m in piv.index]
        tex = ("\\begin{table}[t]\\centering\\small\n\\caption{Kendall $\\tau$ between the model rankings under the "
               "random and the temporal protocol (means over seeds).}\\label{tab:tau}\n"
               "\\begin{tabular}{l" + "r" * len(NAMES) + "}\\toprule\nMetric & " + " & ".join(NAMES.values())
               + "\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
        open(os.path.join(MS, "tables", "tau.tex"), "w").write(tex)
    vs = pd.read_csv(os.path.join(OUT, "p4_varshare.csv"))
    if len(vs):
        mets = [m for m in ["NDCG@10", "UGF", "APLT", "Gini", "Coverage", "RMSE", "U_val", "RMSE_gap_user"]
                if m in set(vs.metric)]
        dss = [d for d in NAMES if d in set(vs.dataset)]
        fig, axes = plt.subplots(1, len(dss), figsize=(3.2 * len(dss), 3.0), sharey=True)
        axes = np.atleast_1d(axes)
        parts = ["model", "protocol", "model_x_protocol", "seed"]
        cols = ["#4C72B0", "#DD8452", "#937860", "#8C8C8C"]
        for ax, ds in zip(axes, dss):
            d = vs[vs.dataset == ds].set_index("metric").reindex(mets)
            left = np.zeros(len(mets))
            for p, c in zip(parts, cols):
                v = d[p].fillna(0).values
                ax.barh(range(len(mets)), v, left=left, color=c, label=p.replace("_x_", " × "))
                left += v
            ax.set_yticks(range(len(mets)))
            ax.set_yticklabels(mets, fontsize=7)
            ax.set_title(NAMES[ds], fontsize=8)
            ax.set_xlim(0, 1)
            ax.tick_params(labelsize=7)
        axes[0].invert_yaxis()
        axes[-1].legend(fontsize=6, frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(MS, "figures", "varshare.pdf"))
    print("P4 tables/figures written")


if __name__ == "__main__":
    main()
