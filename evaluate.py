"""
Score generate.py outputs: precision, recall and F1 for the positive (CID) class,
plus support-weighted F1 over both classes.

Labels come from the ranked parquet and are matched to responses by
`original_index`. Pairs without a response (no retrieved chunks, or a failed
LLM call) are excluded and counted under `missing`.

Example:
  python evaluate.py --input work/cdr_test_ranked.parquet --runs-dir runs --output results.csv
"""
import argparse
import glob
import json
import os

import pandas as pd


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def scores(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    p_pos = tp / (tp + fp) if tp + fp else 0.0
    r_pos = tp / (tp + fn) if tp + fn else 0.0
    p_neg = tn / (tn + fn) if tn + fn else 0.0
    r_neg = tn / (tn + fp) if tn + fp else 0.0
    n = tp + fp + fn + tn
    weighted = (f1(p_pos, r_pos) * (tp + fn) + f1(p_neg, r_neg) * (tn + fp)) / n if n else 0.0
    return dict(precision=p_pos, recall=r_pos, f1=f1(p_pos, r_pos), weighted_f1=weighted,
                TP=tp, FP=fp, FN=fn, TN=tn, n=n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="parquet produced by rank.py (provides labels)")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--output", default=None, help="optional CSV path")
    args = ap.parse_args()

    labels = pd.read_parquet(args.input, columns=["label"])["label"].astype(int).tolist()

    rows = []
    for path in sorted(glob.glob(os.path.join(args.runs_dir, "*.jsonl"))):
        preds = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    preds[r["original_index"]] = int(r["answer"])
        idx = sorted(preds)
        res = scores([labels[i] for i in idx], [preds[i] for i in idx])
        res = {"config": os.path.basename(path)[:-len(".jsonl")], **res, "missing": len(labels) - len(idx)}
        rows.append(res)

    out = pd.DataFrame(rows)
    if out.empty:
        print(f"No .jsonl files in {args.runs_dir}")
        return
    print(out.round(4).to_string(index=False))
    if args.output:
        out.to_csv(args.output, index=False)
        print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
