# HyBRE: A Hybrid Ranking Retrieval Framework for Biomedical Document-Level Relation Extraction

HyBRE extracts chemical-induced disease (CID) relations from biomedical literature. For each
chemical–disease pair in a CDR abstract, it asks an LLM *"Does chemical X directly induce
disease Y?"* and grounds the answer in evidence retrieved from PubMed.

HyBRE was presented as a poster at the AMIA 2026 Annual Symposium.

## Method

1. **Retrieve.** Map each entity to its MeSH term. Take up to k = 10 PubMed abstracts in which
   both terms co-occur in the title or abstract. If there are none, take an equal number of
   abstracts for each entity (5 + 5).
2. **Chunk.** Split the abstracts into windows of L = 300 tokens with an overlap of O = 50
   (stride 250).
3. **Rank.** Score every chunk with three signals. Each signal is L2-normalised over all
   chunks of the pair, and the three are combined as `f = α·s_sem + β·s_struct + γ·s_cooc`,
   with `α, β, γ = 0.6, 0.3, 0.1`:
   - **Semantic, `s_sem`:** cosine similarity between the question and the chunk. Embeddings
     are mean-pooled from
     [`pritamdeka/S-BioBert-snli-multinli-stsb`](https://huggingface.co/pritamdeka/S-BioBert-snli-multinli-stsb),
     max length 512.
   - **Structural, `s_struct`:** `1 / (1 + d)`, where `d` is the shortest path between a
     chemical token and a disease token. It is found by breadth-first search over the
     chunk's undirected spaCy dependency graph.
   - **Co-occurrence, `s_cooc`:** `σ(n_chem) · σ(n_dis)`, where `n` is an entity's mention
     count and `σ(x) = 1 / (1 + e^(−a(x − t)))`, with a = 1.5 and t = 2.
4. **Rerank.** Rescore the hybrid top 10 with the cross-encoder
   [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2).
   The highest-scoring chunk becomes the evidence.
5. **Answer.** Build a standard or chain-of-thought (CoT) prompt from the query document and
   the selected chunks. Llama-3.1-8B-Instruct answers YES or NO at temperature 0. It runs
   through Hugging Face Transformers, with no fine-tuning.

## Repository layout

| File | Role |
|---|---|
| `extract_triples.py` | CDR `.data` / `.gold` files → one row per chemical–disease candidate pair (label 1 = CID, 0 = no relation) |
| `Knowledge/utils.py` | MeSH resolution, PubMed search and abstract download via NCBI E-utilities, with caching |
| `hybrid_ranker.py` | Chunking, the three relevance signals, hybrid ranking, cross-encoder reranking |
| `rank.py` | Retrieval, ranking and reranking for every pair → parquet |
| `prompts.py` | Standard and CoT prompt templates |
| `generate.py` | Runs the LLM for each experiment configuration → `runs/<config>.jsonl` |
| `evaluate.py` | Precision, recall and F1 for the CID class, plus weighted F1 |
| `significance.py` | Paired t-test and McNemar test of one configuration against the others |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

cp .env.example .env    # set NCBI_EMAIL and HF_TOKEN (NCBI_API_KEY is optional)
set -a; source .env; set +a
```

- `meta-llama/Llama-3.1-8B-Instruct` is gated. Accept its license on Hugging Face and put
  your token in `HF_TOKEN`.
- In 16-bit precision the model needs a GPU with about 16 GB of memory. On smaller GPUs,
  add `--load-in-4bit` to `generate.py`.
- To use an [Ollama](https://ollama.com) server instead, pass `--backend ollama`.
- `rank.py` runs on CPU or GPU.

## Data

We use the BioCreative V CDR test set, preprocessed with the
[edge-oriented graph (EoG)](https://github.com/fenchri/edge-oriented-graph) scripts.
Those scripts produce `*_filter.data` and `*_filter.gold`. Build the candidate pairs from them:

```bash
python extract_triples.py --data Data/CDR/processed/test_filter.data \
                          --gold Data/CDR/processed/test_filter.gold --dataset CDR
# -> Data/CDR/processed/cdr_relations_test_rag.csv
```

The CDR data and the retrieved abstracts are not redistributed here.

## Usage

```bash
# 1. Retrieve, rank and rerank. Resumable; MeSH lookups and abstracts are cached.
python rank.py --input Data/CDR/processed/cdr_relations_test_rag.csv \
               --output work/cdr_test_ranked.parquet

# 2. Generate answers (omit --configs to run every configuration)
python generate.py --input work/cdr_test_ranked.parquet --configs hybrid_top3_standard reranked_top1_cot

# 3. Score
python evaluate.py --input work/cdr_test_ranked.parquet --runs-dir runs --output results.csv

# 4. Significance tests against HyBRE (hybrid top-3, standard prompt)
python significance.py --input work/cdr_test_ranked.parquet --runs-dir runs --reference hybrid_top3_standard
```

Add `--limit N` to `generate.py` to run only the first N prompts of each configuration as a
quick check.

### Configurations

| Name | Evidence chunks | k | Prompt |
|---|---|---|---|
| `hybrid_top1_standard`, `hybrid_top3_standard`, `hybrid_top5_standard` | hybrid ranking | 1 / 3 / 5 | standard |
| `hybrid_top1_cot` | hybrid ranking | 1 | CoT |
| `semantic_top1_standard`, `semantic_top1_cot` | semantic similarity only | 1 | standard / CoT |
| `reranked_top1_cot` | cross-encoder reranked | 1 | CoT |

### Settings

| Setting | Default | Option |
|---|---|---|
| Chunk length / overlap | 300 / 50 tokens | `rank.py --chunk-size --chunk-overlap` |
| Weights α, β, γ | 0.6, 0.3, 0.1 | `rank.py --alpha --beta --gamma` |
| Co-occurrence sigmoid a, t | 1.5, 2 | `rank.py --sigmoid-a --sigmoid-t` |
| Question | `Does chemical {chemical} directly induce disease {disease}?` | `rank.py --query-template` |
| Reranked chunks kept | 3 | `rank.py --rerank-top-k` |
| LLM | Llama-3.1-8B-Instruct, greedy decoding | `generate.py --model --backend --load-in-4bit` |

A token here is a whitespace-separated word. Each entity is matched by all of its surface
forms, for example `cytarabine|Ara-C`. The question uses the first form.

## Evaluation

- Predictions are matched to gold labels by pair index.
- Pairs with no retrieved chunk get no prompt. They are excluded from the metrics and
  reported as `missing`.
- Responses are mapped to YES or NO from the "Final Answer" line. If that line is missing,
  the first line or an unambiguous yes/no is used instead. Any upper-case "YES" counts as YES.

**Note on reported scores.** The scores we reported were computed with an earlier
evaluation script that matched responses to labels by position, not by pair index. In runs
that skipped pairs, this shifted the labels. `evaluate.py --legacy-positional` reproduces
that scoring for comparison. The default, index-aligned scoring is the correct one.

## Reproducibility notes

- PubMed is a live index, so a new retrieval can return different abstracts. Ranking is
  deterministic for a fixed set of abstracts.
- Generation is greedy, but outputs can still vary slightly across GPUs and library versions.
- `rank.py` writes a log to `hybre.log` in the working directory.

## Citation

```bibtex
@inproceedings{shil2026hybre,
  title     = {HyBRE: A Hybrid Ranking Retrieval Framework for Biomedical Document Level Relation Extraction},
  author    = {Shil, Avijeet and Jin, Wei},
  booktitle = {AMIA Annual Symposium (poster)},
  year      = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE).
