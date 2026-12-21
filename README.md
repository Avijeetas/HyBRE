# HyBRE: A Hybrid Ranking Retrieval Framework for Biomedical Document-Level Relation Extraction

> HyBRE was presented as a poster at the AMIA Annual Symposium.

This is the code for HyBRE. For each chemical–disease pair in a CDR abstract, HyBRE asks an
LLM *"Does chemical X induce disease Y?"* and grounds the answer in evidence retrieved
from PubMed:

1. **Retrieve.**
   - Map each entity to its MeSH term.
   - Take up to 10 PubMed abstracts in which both terms co-occur (in the title or abstract).
   - If there are none, take 5 abstracts per entity instead.
2. **Chunk.** Split the abstracts into windows of 300 words with an overlap of 100 words (stride 200).
3. **Rank.** Score every chunk with three signals. L2-normalise each signal over all chunks
   of the pair, then combine them as `f = α·s_sem + β·s_struct + γ·s_cooc`:
   - **s_sem:** cosine similarity between the question and the chunk, using mean-pooled
     [`pritamdeka/S-BioBert-snli-multinli-stsb`](https://huggingface.co/pritamdeka/S-BioBert-snli-multinli-stsb)
     embeddings (max 512 tokens).
   - **s_struct:** `1 / (1 + d)`.
     - `d` is the shortest path between a chemical token and a disease token in the
       undirected spaCy dependency graph.
     - If either entity is absent, `d = 10^6`.
   - **s_cooc:** `σ(n_chem) · σ(n_dis)`, where `n_chem` and `n_dis` are the entity mention
     counts and `σ(x) = 1 / (1 + e^{-1.5(x-2)})`.
   - Weights: `α, β, γ = 0.6, 0.3, 0.1`.
   - The top 10 chunks are kept, plus a semantic-only top 10 for comparison.
4. **Rerank (optional).** Rescore the hybrid top 10 with
   [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)
   and keep the top 3.
5. **Answer.**
   - Build a standard or chain-of-thought prompt from the query abstract and the top-k chunks.
   - Llama 3.1 8B answers YES or NO (through Ollama; temperature 0, seed 42).

## Files

| File | Role |
|---|---|
| `extract_triples.py` | Converts the CDR `.data`/`.gold` files into one row per chemical–disease candidate pair, with label 1 = CID and 0 = no relation |
| `Knowledge/utils.py` | MeSH resolution, PubMed search and abstract download through NCBI E-utilities (results cached) |
| `hybrid_ranker.py` | Chunking, the three relevance signals, hybrid ranking and cross-encoder reranking |
| `rank.py` | Step 1: retrieval, ranking and reranking for every pair → parquet |
| `prompts.py` | Standard and chain-of-thought prompt templates |
| `generate.py` | Step 2: runs the LLM for each experiment configuration → `runs/<config>.jsonl` |
| `evaluate.py` | Step 3: precision, recall and F1 (CID class), plus weighted F1 |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

cp .env.example .env          # set NCBI_EMAIL; NCBI_API_KEY is optional
set -a; source .env; set +a
```

Install [Ollama](https://ollama.com) for the LLM step and pull the model:

```bash
ollama pull llama3.1:latest
```

A GPU speeds up `rank.py` but is not required. For `generate.py`, a GPU is what Ollama
needs to run Llama 3.1 8B at a usable speed.

## Data

We use the BioCreative V CDR corpus, preprocessed with the
[edge-oriented graph (EoG)](https://github.com/fenchri/edge-oriented-graph) scripts.
They produce `*_filter.data` and `*_filter.gold` files. Build the candidate pairs:

```bash
python extract_triples.py --data Data/CDR/processed/test_filter.data \
                          --gold Data/CDR/processed/test_filter.gold --dataset CDR
# -> Data/CDR/processed/cdr_relations_test_rag.csv  (5,204 pairs: 1,066 CID, 4,138 no relation)
```

This repository does not redistribute the CDR data or the retrieved abstracts.

## Running

```bash
# 1. Retrieval + hybrid ranking + reranking. Resumable; MeSH lookups and abstracts are
#    cached in mesh_cache.json and abstracts_cache.json.
python rank.py --input Data/CDR/processed/cdr_relations_test_rag.csv \
               --output work/cdr_test_ranked.parquet

# 2. LLM answers. Omit --configs to run all of them.
python generate.py --input work/cdr_test_ranked.parquet \
                   --configs hybrid_top3_standard reranked_top1_cot

# 3. Metrics
python evaluate.py --input work/cdr_test_ranked.parquet --runs-dir runs --output results.csv
```

Configurations (`generate.py --configs`):

| Name | Chunks | k | Prompt |
|---|---|---|---|
| `hybrid_top1_standard`, `hybrid_top3_standard`, `hybrid_top5_standard` | hybrid | 1 / 3 / 5 | standard |
| `hybrid_top1_cot` | hybrid | 1 | chain-of-thought |
| `semantic_top1_standard`, `semantic_top1_cot` | semantic only | 1 | standard / chain-of-thought |
| `reranked_top1_cot` | cross-encoder reranked | 1 | chain-of-thought |

For a quick check, `--limit N` runs only the first N prompts of each configuration.

## Evaluation protocol

- Each prediction is matched to its gold label by pair index.
- Pairs without any retrieved chunk get no prompt. They are left out of the metrics, and
  `evaluate.py` reports how many there are (`missing`). On our run this was 9 of 5,204 pairs.
- Responses are mapped to YES or NO by `generate.parse_answer`:
  - first, an explicit "Final Answer: YES/NO";
  - otherwise, a bare YES or NO line, or an unambiguous yes/no mention;
  - finally, any upper-case "YES" in the response counts as YES.

## Reproducibility notes

- PubMed is a live index, so a fresh retrieval can return different abstracts than ours.
  Given the same abstracts, ranking is deterministic.
- The prompt templates are copied character for character from the prompts logged in our
  experiments. This includes a typo in the standard template ("…question with Yproviding…").
  Fixing it would change what the model is sent.
- `rank.py` logs to `hybre.log` in the working directory.

## License

MIT, see [LICENSE](LICENSE).

## Citation

HyBRE was presented as a poster at the AMIA Annual Symposium. Full citation details will be
added here.
