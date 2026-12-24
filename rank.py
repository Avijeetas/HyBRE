"""
Retrieve PubMed evidence, rank chunks and rerank them for every candidate pair.

Input : CSV from extract_triples.py (or a parquet that already has documents_text)
Output: parquet with, per pair,
          generic_question        "Does chemical <c> directly induce disease <d>?"
          pmids, documents_text   retrieved PubMed abstracts
          top_10_chunks_hybrid    hybrid ranking (alpha, beta, gamma = 0.6, 0.3, 0.1)
          top_10_chunks_sem_only  semantic-only ranking
          top_3_chunks_reranked   cross-encoder reranking of top_10_chunks_hybrid

Example:
  python rank.py --input Data/CDR/processed/cdr_relations_test_rag.csv --output work/cdr_test_ranked.parquet
"""
import argparse
import logging
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

import hybrid_ranker as hr
from Knowledge.utils import collect_documents

logging.basicConfig(filename="hybre.log", level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

OUT_COLS = ["top_10_chunks_hybrid", "top_10_chunks_sem_only", "top_3_chunks_reranked"]

# Query formulation (paper, Problem Formulation)
DEFAULT_QUERY = "Does chemical {chemical} directly induce disease {disease}?"


def load(path):
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def save(df, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    p.add_argument("--chunk-size", type=int, default=300)
    p.add_argument("--chunk-overlap", type=int, default=50,
                   help="tokens shared by consecutive chunks (stride = chunk size - overlap = 250)")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--rerank-top-k", type=int, default=3)
    p.add_argument("--alpha", type=float, default=0.6, help="weight of the semantic signal")
    p.add_argument("--beta", type=float, default=0.3, help="weight of the structural signal")
    p.add_argument("--gamma", type=float, default=0.1, help="weight of the co-occurrence signal")
    p.add_argument("--sigmoid-a", type=float, default=1.5, help="steepness a of the co-occurrence sigmoid")
    p.add_argument("--sigmoid-t", type=float, default=2.0, help="midpoint t of the co-occurrence sigmoid")
    p.add_argument("--query-template", default=DEFAULT_QUERY,
                   help="question template with {chemical} and {disease} (first alias of each)")
    p.add_argument("--save-every", type=int, default=50)
    args = p.parse_args()

    if os.path.exists(args.output):
        df = pd.read_parquet(args.output)
        print(f"Resuming from {args.output}")
    else:
        df = load(args.input).reset_index(drop=True)
        df["chemical_dedup"] = df["chemical"].astype(str).str.split("|").str[0]
        df["disease_dedup"] = df["disease"].astype(str).str.split("|").str[0]
        df["generic_question"] = [args.query_template.format(chemical=c, disease=d)
                                  for c, d in zip(df["chemical_dedup"], df["disease_dedup"])]
        for col in ["pmids", "documents_text"] + OUT_COLS:
            if col not in df.columns:
                df[col] = None
        df["ranked"] = False

    todo = df.index[~df["ranked"]]
    print(f"{len(todo)} / {len(df)} pairs to process")

    for n, i in enumerate(tqdm(todo), 1):
        chem, dis, q = df.at[i, "chemical"], df.at[i, "disease"], df.at[i, "generic_question"]

        docs = df.at[i, "documents_text"]
        if docs is None or (isinstance(docs, float) and np.isnan(docs)):
            docs, pmids = collect_documents(chem, dis)
            df.at[i, "documents_text"], df.at[i, "pmids"] = list(docs), list(pmids)
        docs = [d for d in list(docs) if isinstance(d, str) and d.strip()]

        if docs:
            res = hr.retrieve_top_k(docs, query=q, e1=chem, e2=dis, device=args.device, k=args.k,
                                    chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap,
                                    alpha=args.alpha, beta=args.beta, gamma=args.gamma,
                                    sigmoid_a=args.sigmoid_a, sigmoid_t=args.sigmoid_t)
            hybrid = res["hybrid_chunks"]
            df.at[i, "top_10_chunks_hybrid"] = hybrid or None
            df.at[i, "top_10_chunks_sem_only"] = res["semantic_only_chunks"] or None
            df.at[i, "top_3_chunks_reranked"] = (
                hr.rerank(q, hybrid, device=args.device, top_k=args.rerank_top_k) or None
            )
        df.at[i, "ranked"] = True

        if n % args.save_every == 0:
            save(df, args.output)

    save(df, args.output)
    print(f"Saved {len(df)} rows -> {args.output}; "
          f"{df['top_10_chunks_hybrid'].isna().sum()} pairs without any retrieved chunk")


if __name__ == "__main__":
    main()
