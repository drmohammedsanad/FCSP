"""Build the four rating benchmarks from the raw public files.

Protocol:
  1. keep (user, item, rating, timestamp); drop duplicates (keep the latest)
  2. Amazon only: merge the editions of one book (same normalised title, or
     reviews copied between editions), see amazon()
  3. iterative k-core filtering on users and items (20-core for MovieLens-1M,
     10-core otherwise)
  4. if the result has more than MAX_RATINGS ratings, sample users uniformly at
     random (seed 2026, all of their ratings kept) and re-apply the k-core

Raw files go in data/raw/ (see README.md). Output in data/processed/:
  <name>.csv (user,item,rating,ts), <name>_items.csv (item,title[,genres])
  where titles exist, ml1m_users.csv (user,gender,age) and stats.json.
Usage:  python prepare_data.py [ml1m,douban,amazon,yelp]
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.environ.get("RSBENCH_DATA", os.path.join(ROOT, "data", "processed"))
SEED = 2026
MAX_RATINGS = 1_000_000


def k_core(df, k):
    while True:
        n = len(df)
        uc = df.user.map(df.user.value_counts())
        ic = df.item.map(df.item.value_counts())
        df = df[(uc >= k) & (ic >= k)]
        if len(df) == n:
            return df


def finalize(df, k, name):
    df = df.sort_values("ts").drop_duplicates(["user", "item"], keep="last")
    df = k_core(df, k)
    if len(df) > MAX_RATINGS:
        rng = np.random.default_rng(SEED)
        users = df.user.unique()
        frac = MAX_RATINGS / len(df)
        keep = rng.choice(users, size=int(len(users) * frac), replace=False)
        df = k_core(df[df.user.isin(set(keep))], k)
    df = df.reset_index(drop=True)
    print(f"{name}: {len(df):,} ratings, {df.user.nunique():,} users, "
          f"{df.item.nunique():,} items")
    return df


def stats(df, k):
    nu, ni, n = df.user.nunique(), df.item.nunique(), len(df)
    return {"ratings": int(n), "users": int(nu), "items": int(ni),
            "density": n / (nu * ni), "k_core": k,
            "mean_rating": float(df.rating.mean()),
            "ratings_per_user": n / nu, "ratings_per_item": n / ni}


def ml1m():
    d = os.path.join(RAW, "ml-1m")
    r = pd.read_csv(os.path.join(d, "ratings.dat"), sep="::", engine="python",
                    names=["user", "item", "rating", "ts"])
    m = pd.read_csv(os.path.join(d, "movies.dat"), sep="::", engine="python",
                    names=["item", "title", "genres"], encoding="latin-1")
    u = pd.read_csv(os.path.join(d, "users.dat"), sep="::", engine="python",
                    names=["user", "gender", "age", "occ", "zip"])
    df = finalize(r, 20, "ml1m")
    m[m.item.isin(df.item)][["item", "title", "genres"]].to_csv(
        os.path.join(OUT, "ml1m_items.csv"), index=False)
    u[u.user.isin(df.user)][["user", "gender", "age"]].to_csv(
        os.path.join(OUT, "ml1m_users.csv"), index=False)
    return df, 20


def merge_copied_reviews(r, min_co=3, ratio=0.9, max_group=30):
    """Second pass for editions whose titles differ in spelling: two items are
    the same book if, for at least `ratio` of the reviews of the less-reviewed
    item, the same user gave the same rating on the same day to the other item
    (the review was copied between editions).  Merged with union-find."""
    from collections import Counter
    from itertools import combinations
    n_i = r.item.value_counts()
    rr = r[r.item.map(n_i) >= min_co]
    co = Counter()
    for items in rr.groupby(["user", "ts", "rating"]).item.agg(list):
        if 1 < len(items) <= max_group:
            for a, b in combinations(sorted(set(items)), 2):
                co[(a, b)] += 1
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x
    n_pairs = 0
    for (a, b), c in co.items():
        if c >= min_co and c / min(n_i[a], n_i[b]) >= ratio:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
                n_pairs += 1
    if parent:
        r = r.copy()
        r["item"] = r.item.map(lambda x: find(x))
    print(f"amazon: merged {n_pairs} edition pairs by copied reviews")
    return r


def amazon():
    p = os.path.join(RAW, "Books_rating.csv")
    r = pd.read_csv(p, usecols=["Id", "Title", "User_id", "review/score",
                                "review/time"])
    r.columns = ["item", "title", "user", "rating", "ts"]
    r = r.dropna(subset=["item", "user", "rating"])
    # The source lists every edition of a book (hardcover, paperback, audio...)
    # under its own Id and copies the same reviews to each of them, so one
    # review appears several times.  Merge editions: items whose normalised
    # title (lower case, alphanumerics only, subtitle after ':' or '(' dropped)
    # is identical are treated as one book, identified by the first Id seen.
    norm = (r.title.fillna("").str.lower().str.split(r"[:(]").str[0]
            .str.replace(r"[^a-z0-9]+", "", regex=True))
    has_title = norm.str.len() > 0
    canon = r.loc[has_title].groupby(norm[has_title]).item.transform("first")
    r.loc[has_title, "item"] = canon
    r = merge_copied_reviews(r)
    titles = r.drop_duplicates("item")[["item", "title"]]
    df = finalize(r[["user", "item", "rating", "ts"]], 10, "amazon")
    # filtering can expose further copies (their ratio is computed on fewer
    # users), so repeat merge + k-core until nothing changes
    for _ in range(5):
        n0 = df.item.nunique()
        df = merge_copied_reviews(df)
        if df.item.nunique() == n0:
            break
        df = finalize(df, 10, "amazon")
    titles[titles.item.isin(df.item)].to_csv(
        os.path.join(OUT, "amazon_items.csv"), index=False)
    return df, 10


def yelp():
    p = os.path.join(RAW, "yelp_extracted", "yelp_academic_dataset_review.json")
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            rows.append((o["user_id"], o["business_id"], o["stars"], o["date"]))
    r = pd.DataFrame(rows, columns=["user", "item", "rating", "ts"])
    del rows
    r["ts"] = pd.to_datetime(r.ts).astype("int64") // 10**9
    df = finalize(r, 10, "yelp")
    b = os.path.join(RAW, "yelp_extracted", "yelp_academic_dataset_business.json")
    names = []
    keep = set(df.item)
    with open(b, "r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o["business_id"] in keep:
                names.append((o["business_id"], o["name"], o.get("categories")))
    pd.DataFrame(names, columns=["item", "title", "genres"]).to_csv(
        os.path.join(OUT, "yelp_items.csv"), index=False)
    return df, 10


def douban():
    p = os.path.join(RAW, "moviereviews_cleaned.txt")
    r = pd.read_csv(p, sep="\t", usecols=["user_id", "movie_id", "rating", "time"],
                    dtype=str)
    r.columns = ["user", "item", "rating", "ts"]
    r["rating"] = pd.to_numeric(r.rating, errors="coerce")
    r["ts"] = pd.to_datetime(r.ts, errors="coerce")
    r = r.dropna()
    r = r[(r.rating >= 1) & (r.rating <= 5)]
    r["ts"] = r.ts.astype("int64") // 10**9
    df = finalize(r, 10, "douban")
    return df, 10


def main(only=None):
    os.makedirs(OUT, exist_ok=True)
    sp = os.path.join(OUT, "stats.json")
    all_stats = json.load(open(sp)) if (only and os.path.exists(sp)) else {}
    for name, fn in [("ml1m", ml1m), ("douban", douban), ("amazon", amazon),
                     ("yelp", yelp)]:
        if only and name not in only:
            continue
        df, k = fn()
        df[["user", "item", "rating", "ts"]].to_csv(
            os.path.join(OUT, f"{name}.csv"), index=False)
        all_stats[name] = stats(df, k)
    with open(os.path.join(OUT, "stats.json"), "w") as f:
        json.dump(all_stats, f, indent=2)
    print(json.dumps(all_stats, indent=2))


if __name__ == "__main__":
    import sys
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else None)
