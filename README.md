# Fairness conclusions under split protocol and random seed

Code for the paper "Sensitivity of fairness conclusions in recommender system evaluation to the split protocol and random seed" (under review).

The scripts train eight recommenders and fairness interventions on four datasets under a random and a temporal split protocol with ten seeds each, and test whether the fairness verdicts agree across protocols and how many seeds a verdict needs.

## Setup

Python 3.12 on CPU. All experiments in the paper ran on one Windows 11 desktop
with 4 to 8 threads.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

On Windows with an MKL build of NumPy you may need `set KMP_DUPLICATE_LIB_OK=TRUE`.
Every script resumes from the result files it finds, so a run can be stopped and
restarted.

## Data

Download the raw files yourself (their licences do not allow redistribution) and
place them under `data/raw/`:

| Dataset | File(s) expected in `data/raw/` | Source |
|---|---|---|
| MovieLens-1M | `ml-1m/ratings.dat`, `ml-1m/movies.dat`, `ml-1m/users.dat` | https://grouplens.org/datasets/movielens/1m/ |
| Amazon Books | `Books_rating.csv` (columns `Id, Title, User_id, review/score, review/time`) | Kaggle, "Amazon Books Reviews": https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews |
| Douban movies | `moviereviews_cleaned.txt` (tab-separated, columns `user_id, movie_id, rating, time`) | Kaggle, "Douban dataset (rating+review+side information)", research use only: https://www.kaggle.com/datasets/fengzhujoey/douban-datasetratingreviewside-information |
| Yelp | `yelp_extracted/yelp_academic_dataset_review.json`, `yelp_extracted/yelp_academic_dataset_business.json` | https://business.yelp.com/data/resources/open-dataset/ |

Then build the processed benchmarks (k-core filtering, Amazon edition merging):

```
python prepare_data.py              # or e.g.  python prepare_data.py ml1m
```

This writes `data/processed/`. Set `RSBENCH_DATA` to use another folder.
Results go to `results/` (set `RSBENCH_RESULTS` to change it).

## Reproducing the paper

`requirements.txt` adds PyTorch (CPU build) for this paper.

```
python -m rsbench.run --datasets ml1m,amazon,douban,yelp --models MF,FOCF,ADV,BPRMF,LightGCN,LightGCN-PopCorr,BPRMF-xQuAD,NeuMF --seeds 0-9 --protocol random --tag p4 --threads 8
python -m rsbench.run --datasets ml1m,amazon,douban,yelp --models MF,FOCF,ADV,BPRMF,LightGCN,LightGCN-PopCorr,BPRMF-xQuAD,NeuMF --seeds 0-9 --protocol temporal --tag p4 --threads 8
```

Hyper-parameters are read from `rsbench/hparams.json`. Aggregation, tests and figures:

```
python analysis/agg_p4.py
python analysis/tables_p4.py
python analysis/subsample_p4.py
```

## Outputs

`analysis/out/` holds the aggregated CSV files. Table and figure scripts write
LaTeX tables and PDF figures to `paper/` (set `PAPER_DIR` to change it). No
number in the paper is typed by hand: every table is produced by these scripts.

## Citation

[Citation to be added after publication.]

## Licence

MIT (see `LICENSE`). The datasets keep their own licences and terms of use.
