"""
Score generate.py outputs: precision, recall and F1 for the positive (CID) class,
plus support-weighted F1 over both classes.

Labels come from the ranked parquet and are matched to responses by
`original_index`. Pairs without a response (no retrieved chunks, or a failed
LLM call) are excluded and counted under `missing`.

--legacy-positional reproduces the scoring used for the results reported in the
HyBRE poster/abstract. That scoring had a label-alignment error: the k-th
response in the file was compared with the label of the k-th pair of the
dataset, regardless of which pair it answered. Because pairs without retrieved
chunks are skipped, every response after the first skipped pair is scored
against another pair's label. Use it only to reproduce the reported numbers;
the default (index-aligned) scoring is the correct one.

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
    ap.add_argument("--legacy-positional", action="store_true",
                    help="reproduce the reported (label-misaligned) scoring; see module docstring")
    args = ap.parse_args()

    labels = pd.read_parquet(args.input, columns=["label"])["label"].astype(int).tolist()

    rows = []
    for path in sorted(glob.glob(os.path.join(args.runs_dir, "*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        if args.legacy_positional:
            # k-th response in file order vs label of the k-th dataset row (reported results)
            y_pred = [int(r["answer"]) for r in records]
            y_true = labels[:len(y_pred)]
        else:
            preds = {r["original_index"]: int(r["answer"]) for r in records}
            y_true = [labels[i] for i in sorted(preds)]
            y_pred = [preds[i] for i in sorted(preds)]
        res = scores(y_true, y_pred)
        res = {"config": os.path.basename(path)[:-len(".jsonl")], **res,
               "missing": len(labels) - len(y_pred)}
        rows.append(res)

    out = pd.DataFrame(rows)
    if args.legacy_positional:
        print("WARNING: --legacy-positional compares responses with misaligned labels; "
              "these are the reported numbers, not correct scores.\n")
    if out.empty:
        print(f"No .jsonl files in {args.runs_dir}")
        return
    print(out.round(4).to_string(index=False))
    if args.output:
        out.to_csv(args.output, index=False)
        print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
