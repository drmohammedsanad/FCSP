"""Paths and protocol constants shared by all six studies.

Data location: set RSBENCH_DATA to override. By default the harness reads the
preprocessed CSVs written by prepare_data.py to data/processed/.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.path.dirname(HERE)

DATA = os.environ.get("RSBENCH_DATA", os.path.join(CODE_ROOT, "data", "processed"))
RESULTS = os.environ.get("RSBENCH_RESULTS", os.path.join(CODE_ROOT, "results"))

TOPK = 10
REL_THRESHOLD = 4.0      # a held-out rating >= 4 is relevant
HEAD_SHARE = 0.20        # top-20% items by training popularity = head
ACTIVE_SHARE = 0.20      # top-20% users by training activity = active
MAX_TEST_USERS = 10000   # fixed per-dataset sample for full ranking on large data
DATASETS = ["ml1m", "douban", "amazon", "yelp"]
