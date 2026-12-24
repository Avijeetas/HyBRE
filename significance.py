"""
Paired significance tests between one configuration and the others.

Each pair is scored 1 if the prediction equals the gold label (matched by
`original_index`) and 0 otherwise. Only pairs answered by both configurations
are compared. Reports a paired t-test and an exact McNemar test.

Example:
  python significance.py --input work/cdr_test_ranked.parquet --runs-dir runs --reference hybrid_top3_standard
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats


def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["original_index"]: int(r["answer"]) for r in map(json.loads, filter(str.strip, f))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="parquet produced by rank.py (provides labels)")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--reference", default="hybrid_top3_standard")
    ap.add_argument("--alpha", type=float, default=0.05, help="significance level")
    args = ap.parse_args()

    labels = pd.read_parquet(args.input, columns=["label"])["label"].astype(int).values
    ref = load(os.path.join(args.runs_dir, f"{args.reference}.jsonl"))

    rows = []
    for path in sorted(glob.glob(os.path.join(args.runs_dir, "*.jsonl"))):
        name = os.path.basename(path)[:-len(".jsonl")]
        if name == args.reference:
            continue
        other = load(path)
        idx = sorted(set(ref) & set(other))
        a = np.array([ref[i] == labels[i] for i in idx], dtype=float)
        b = np.array([other[i] == labels[i] for i in idx], dtype=float)
        p_t = stats.ttest_rel(a, b).pvalue
        only_ref, only_other = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
        p_mc = stats.binomtest(only_ref, only_ref + only_other, 0.5).pvalue if only_ref + only_other else 1.0
        rows.append({"vs": name, "n": len(idx), "acc_ref": a.mean(), "acc_other": b.mean(),
                     "p_paired_t": p_t, "p_mcnemar": p_mc, "significant": p_t < args.alpha})

    out = pd.DataFrame(rows)
    print(f"Reference: {args.reference}")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
