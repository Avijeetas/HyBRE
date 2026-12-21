"""
Run the LLM on one or more experiment configurations and save its answers.

Requires a running Ollama server (https://ollama.com) with the model pulled:
    ollama pull llama3.1:latest

Each configuration writes <output-dir>/<config>.jsonl with one record per pair:
    {"original_index", "config", "model", "label", "answer", "response"}
Runs are resumable: pairs already in the file are skipped.

Example:
  python generate.py --input work/cdr_test_ranked.parquet --configs hybrid_top3_standard semantic_top1_cot
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from tqdm import tqdm

from prompts import build_prompt

# name -> (chunk column, number of chunks in the prompt, prompting method)
CONFIGS = {
    "hybrid_top1_standard":   ("top_10_chunks_hybrid",   1, "standard"),
    "hybrid_top1_cot":        ("top_10_chunks_hybrid",   1, "cot"),
    "hybrid_top3_standard":   ("top_10_chunks_hybrid",   3, "standard"),
    "hybrid_top5_standard":   ("top_10_chunks_hybrid",   5, "standard"),
    "semantic_top1_standard": ("top_10_chunks_sem_only", 1, "standard"),
    "semantic_top1_cot":      ("top_10_chunks_sem_only", 1, "cot"),
    "reranked_top1_cot":      ("top_3_chunks_reranked",  1, "cot"),
}

SEED = 42


def parse_answer(text: str) -> int:
    """
    Map a free-text response to 1 (YES) / 0 (NO).

    Looks for "Final Answer YES/NO", then "I conclude that YES/NO", then a bare
    YES/NO first line, then an unambiguous yes/no mention. Finally, any
    upper-case "YES" in the response counts as YES. This is the rule used to
    score the paper's runs.
    """
    import re
    if not isinstance(text, str) or not text:
        return 0
    label = 0
    cleaned = text.replace("**", "").replace("YES|NO", "").replace(":", "").strip()
    lower = cleaned.lower()
    m = re.search(r"final\s*answer\s*(yes|no)", lower)
    if m:
        label = int(m.group(1) == "yes")
    else:
        m = re.search(r"i\s+conclude\s+that\s*(yes|no)", lower, re.DOTALL)
        if m:
            label = int(m.group(1) == "yes")
        else:
            lines = cleaned.splitlines()
            first = lines[0].strip().lower() if lines else ""
            if first in ("yes", "no"):
                label = int(first == "yes")
            else:
                n_yes = len(re.findall(r"\byes\b", lower))
                n_no = len(re.findall(r"\bno\b", lower))
                label = int(n_yes > 0 and n_no == 0)
    if label == 0 and "YES" in text:
        label = 1
    return label


def ask(prompt, model, host, num_ctx=None):
    options = {"temperature": 0.0, "seed": SEED}
    if num_ctx:
        options["num_ctx"] = num_ctx
    for attempt in range(3):
        try:
            r = requests.post(f"{host}/api/chat", timeout=600, json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": options,
            })
            r.raise_for_status()
            return r.json()["message"]["content"]
        except Exception as e:
            err = e
    print(f"LLM call failed after 3 attempts: {err}")
    return None


def run_config(df, name, args):
    col, k, method = CONFIGS[name]
    out_path = os.path.join(args.output_dir, f"{name}.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(line)["original_index"] for line in f if line.strip()}

    jobs = []
    for i in range(len(df)):
        if i in done:
            continue
        prompt = build_prompt(df.iloc[i], col, k, method)
        if prompt is not None:
            jobs.append((i, prompt))
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"[{name}] {len(jobs)} prompts to run ({len(done)} already done)")

    with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.parallel) as pool:
        for start in tqdm(range(0, len(jobs), args.parallel), desc=name):
            batch = jobs[start:start + args.parallel]
            responses = list(pool.map(lambda j: ask(j[1], args.model, args.host, args.num_ctx), batch))
            for (i, _), resp in zip(batch, responses):
                if resp is None:
                    continue
                f.write(json.dumps({
                    "original_index": int(i),
                    "config": name,
                    "model": args.model,
                    "label": int(df.iloc[i]["label"]),
                    "answer": parse_answer(resp),
                    "response": resp,
                }, ensure_ascii=False) + "\n")
            f.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="parquet produced by rank.py")
    p.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    p.add_argument("--model", default="llama3.1:latest", help="Ollama model tag")
    p.add_argument("--host", default=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    p.add_argument("--output-dir", default="runs")
    p.add_argument("--parallel", type=int, default=8, help="concurrent requests to Ollama")
    p.add_argument("--num-ctx", type=int, default=None,
                   help="context window passed to Ollama (default: Ollama's own default, as in the paper's runs)")
    p.add_argument("--limit", type=int, default=None, help="only run the first N prompts (smoke test)")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    df = pd.read_parquet(args.input)
    for name in args.configs:
        run_config(df, name, args)


if __name__ == "__main__":
    main()
