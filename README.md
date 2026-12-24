# HyBRE: A Hybrid Ranking Retrieval Framework for Biomedical Document-Level Relation Extraction

> HyBRE was presented as a poster at the AMIA Annual Symposium.

This is the code for HyBRE. For each chemical–disease pair in a CDR abstract, HyBRE asks an
LLM *"Does chemical X directly induce disease Y?"* and grounds the answer in evidence retrieved
from PubMed:

1. **Retrieve.**
   - Map each entity to its MeSH term.
   - Take up to 10 PubMed abstracts in which both terms co-occur (in the title or abstract).
   - If there are none, take 5 abstracts per entity instead.
2. **Chunk.** Split the abstracts into windows of L = 300 tokens with an overlap of O = 50 (stride 250).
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
   and keep the top 3. The top-ranked chunk c* is used as evidence.
5. **Answer.**
   - Build a standard or chain-of-thought prompt (role, question, query document, supporting
     chunks, answer format; CoT adds step-by-step instructions).
   - Llama-3.1-8B-Instruct, run with Hugging Face Transformers without fine-tuning, answers
     YES or NO at temperature 0 (greedy decoding).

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
| `significance.py` | Paired t-test and McNemar test of one configuration against the others |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

cp .env.example .env          # set NCBI_EMAIL and HF_TOKEN; NCBI_API_KEY is optional
set -a; source .env; set +a
```

`meta-llama/Llama-3.1-8B-Instruct` is gated: accept its license on Hugging Face and put
your token in `HF_TOKEN`. Running it in bf16 takes a GPU with about 16 GB of memory.
A GPU speeds up `rank.py` but is not required.

To use an [Ollama](https://ollama.com) server instead, run
`generate.py --backend ollama` (default model `llama3.1:latest`).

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

# 4. Paired significance tests against HyBRE (hybrid top-3, standard)
python significance.py --input work/cdr_test_ranked.parquet --runs-dir runs --reference hybrid_top3_standard
```

### Settings

The defaults follow the paper. Every setting can be changed on the command line:

| Setting | Default | Option |
|---|---|---|
| Chunk length / overlap | L = 300, O = 50 (stride 250) | `rank.py --chunk-size --chunk-overlap` |
| Weights α, β, γ | 0.6, 0.3, 0.1 | `rank.py --alpha --beta --gamma` |
| Co-occurrence sigmoid a, t | 1.5, 2 | `rank.py --sigmoid-a --sigmoid-t` |
| Question | `Does chemical {chemical} directly induce disease {disease}?` | `rank.py --query-template` |
| Retrieved abstracts | k = 10 | — |
| Reranker output | top 3 of the hybrid top 10 | `rank.py --rerank-top-k` |
| LLM | Llama-3.1-8B-Instruct, Transformers, greedy | `generate.py --backend --model` |

Tokens are whitespace-separated words. Each chemical and disease is matched by all its
surface forms (for example `cytarabine|Ara-C`). The question uses the first one.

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

### Reported results and `--legacy-positional`

The results we reported (AMIA poster and abstract) were scored with a label-alignment
error. The evaluation script compared the k-th response with the label of the k-th
dataset pair. Pairs without retrieved chunks get no response, so in runs that skipped
pairs, every later response was scored against another pair's label. To reproduce the
reported scoring, run:

```bash
python evaluate.py --input work/cdr_test_ranked.parquet --runs-dir runs --legacy-positional
```

The table compares that legacy scoring with the correct, index-aligned scoring of the same
logged Llama 3.1 responses. Use the correct scores. Those logged runs were produced before
this release. Running this code with its defaults gives new responses, so expect different
numbers.

| Configuration | Legacy P / R / F1 / W-F1 | Correct P / R / F1 / W-F1 |
|---|---|---|
| Hybrid top-1, standard | 0.4046 / 0.5910 / 0.4804 / 0.7539 | 0.4515 / 0.6613 / 0.5366 / 0.7809 |
| Hybrid top-3, standard | 0.4082 / 0.6069 / 0.4881 / 0.7556 | 0.4606 / 0.6867 / 0.5514 / 0.7861 |
| Hybrid top-5, standard | 0.3913 / 0.5994 / 0.4735 / 0.7451 | 0.4434 / 0.6811 / 0.5371 / 0.7763 |
| Reranked top-1, CoT | 0.3582 / 0.7144 / 0.4772 / 0.7090 | 0.3984 / 0.7953 / 0.5309 / 0.7390 |
| Hybrid top-1, CoT | 0.2962 / 0.7158 / 0.4190 / 0.6323 | same (no pairs skipped) |
| Semantic top-1, standard | 0.2972 / 0.6538 / 0.4087 / 0.6497 | same (no pairs skipped) |
| Semantic top-1, CoT | 0.3094 / 0.6585 / 0.4210 / 0.6643 | same (no pairs skipped) |

The last three runs used an earlier, topic-based chunking step that is not part of this
code. Re-running them with this code's chunking can give different numbers.

## Reproducibility notes

- PubMed is a live index, so a fresh retrieval can return different abstracts than ours.
  Given the same abstracts, ranking is deterministic.
- Generation is greedy (temperature 0). Outputs can still vary slightly across GPUs and
  library versions.
- `rank.py` logs to `hybre.log` in the working directory.

## License

MIT, see [LICENSE](LICENSE).

## Citation

HyBRE was presented as a poster at the AMIA Annual Symposium. Full citation details will be
added here.
