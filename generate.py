"""
Run the LLM on one or more experiment configurations and save its answers.

Default backend: Hugging Face Transformers with Llama-3.1-8B-Instruct, greedy
decoding (temperature 0), no fine-tuning. The model is gated: accept its license
on huggingface.co and set HF_TOKEN.

Alternative backend: an Ollama server (--backend ollama, e.g. llama3.1:latest).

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
HF_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
OLLAMA_MODEL = "llama3.1:latest"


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


class HFGenerator:
    """Greedy (temperature 0) chat generation with Hugging Face Transformers."""

    def __init__(self, model_name, max_new_tokens=512, load_in_4bit=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(SEED)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name, token=os.getenv("HF_TOKEN"))
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kwargs = {"torch_dtype": "auto"}
        if load_in_4bit:  # for GPUs with less memory than the bf16 weights need
            from transformers import BitsAndBytesConfig
            kwargs = {"quantization_config": BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)}
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, token=os.getenv("HF_TOKEN"), device_map="auto", **kwargs)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def __call__(self, prompts):
        texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                              add_generation_prompt=True) for p in prompts]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        return [self.tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in out]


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
            if args.backend == "hf":
                responses = args.generator([j[1] for j in batch])
            else:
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
    p.add_argument("--backend", choices=["hf", "ollama"], default="hf",
                   help="hf: Hugging Face Transformers (default); ollama: an Ollama server")
    p.add_argument("--model", default=None,
                   help=f"model id (default: {HF_MODEL} for hf, {OLLAMA_MODEL} for ollama)")
    p.add_argument("--max-new-tokens", type=int, default=512, help="hf backend only")
    p.add_argument("--load-in-4bit", action="store_true",
                   help="hf backend only: 4-bit NF4 weights (needs bitsandbytes and a CUDA GPU)")
    p.add_argument("--host", default=os.getenv("OLLAMA_HOST", "http://localhost:11434"), help="ollama backend only")
    p.add_argument("--output-dir", default="runs")
    p.add_argument("--parallel", type=int, default=8,
                   help="batch size (hf) or concurrent requests (ollama)")
    p.add_argument("--num-ctx", type=int, default=None, help="ollama backend only: context window")
    p.add_argument("--limit", type=int, default=None, help="only run the first N prompts (smoke test)")
    args = p.parse_args()

    args.model = args.model or (HF_MODEL if args.backend == "hf" else OLLAMA_MODEL)
    args.generator = HFGenerator(args.model, args.max_new_tokens, args.load_in_4bit) if args.backend == "hf" else None
    os.makedirs(args.output_dir, exist_ok=True)
    df = pd.read_parquet(args.input)
    for name in args.configs:
        run_config(df, name, args)


if __name__ == "__main__":
    main()
