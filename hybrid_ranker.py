"""
HyBRE hybrid chunk ranking and cross-encoder reranking.

For each query-chunk pair three relevance signals are computed:

  s_sem    cosine similarity of mean-pooled BioBERT sentence embeddings
  s_struct 1 / (1 + d), d = shortest dependency-path distance (BFS over the
           undirected spaCy parse) between any token of entity 1 and entity 2;
           d = 1e6 when either entity has no token in the chunk
  s_cooc   sigmoid(count_e1) * sigmoid(count_e2), sigmoid(x) = 1 / (1 + e^(-a(x - t)))
           with a = 1.5, t = 2

Each signal is L2-normalised over all chunks of the query, then combined as
f = alpha * s_sem + beta * s_struct + gamma * s_cooc (alpha, beta, gamma = 0.6, 0.3, 0.1).
"""
import logging
import math
import time
from collections import defaultdict, deque
from typing import Dict, List

import numpy as np
import spacy
import torch
from numpy.linalg import norm
from transformers import AutoModel, AutoTokenizer

log = logging.getLogger(__name__)

try:
    NLP = spacy.load("en_core_web_sm")
except OSError as e:
    raise RuntimeError("Run: python -m spacy download en_core_web_sm") from e

DEFAULT_ENCODER = "pritamdeka/S-BioBert-snli-multinli-stsb"
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_encoders: Dict[tuple, tuple] = {}
_rerankers: Dict[tuple, object] = {}


def _get_encoder(model_name, device):
    key = (model_name, device)
    if key not in _encoders:
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(device)
        model.eval()
        _encoders[key] = (tok, model)
    return _encoders[key]


def _get_reranker(model_name, device):
    key = (model_name, device)
    if key not in _rerankers:
        from sentence_transformers import CrossEncoder
        _rerankers[key] = CrossEncoder(model_name, device=device)
    return _rerankers[key]


def chunk_text(text: str, chunk_size: int = 300, chunk_overlap: int = 50) -> List[str]:
    """Sliding windows of `chunk_size` whitespace tokens, stride chunk_size - chunk_overlap."""
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        chunk = " ".join(words[start:start + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - chunk_overlap
    return chunks


def _split_aliases(entity: str) -> List[str]:
    return [a.strip() for a in entity.split("|") if a.strip()]


def dep_distance(chunk: str, e1_aliases: List[str], e2_aliases: List[str]) -> float:
    """Shortest undirected dependency-path distance between an e1 token and an e2 token."""
    doc = NLP(chunk)
    adj = defaultdict(list)
    for token in doc:
        if token.head != token:
            adj[token.i].append(token.head.i)
            adj[token.head.i].append(token.i)

    e1_idx = [t.i for t in doc if t.text in e1_aliases]
    e2_idx = [t.i for t in doc if t.text in e2_aliases]
    if not e1_idx or not e2_idx:
        return 1e6

    visited = set()
    queue = deque((i, 0) for i in e1_idx)
    while queue:
        node, dist = queue.popleft()
        if node in e2_idx:
            return dist
        if node in visited:
            continue
        visited.add(node)
        for nb in adj[node]:
            if nb not in visited:
                queue.append((nb, dist + 1))
    return 1e6


def sigmoid(x: float, a: float = 1.5, t: float = 2) -> float:
    return 1 / (1 + math.exp(-a * (x - t)))


def cooccurrence_score(chunk: str, e1_aliases: List[str], e2_aliases: List[str],
                       a: float = 1.5, t: float = 2) -> float:
    c = chunk.lower()
    e1_count = sum(c.count(x.lower()) for x in e1_aliases)
    e2_count = sum(c.count(x.lower()) for x in e2_aliases)
    return sigmoid(e1_count, a, t) * sigmoid(e2_count, a, t)


def retrieve_top_k(
    texts: List[str],
    query: str,
    e1: str,
    e2: str,
    model_name: str = DEFAULT_ENCODER,
    device: str = None,
    chunk_size: int = 300,
    chunk_overlap: int = 50,
    max_length: int = 512,
    k: int = 10,
    alpha: float = 0.6,
    beta: float = 0.3,
    gamma: float = 0.1,
    sigmoid_a: float = 1.5,
    sigmoid_t: float = 2,
) -> Dict[str, List[dict]]:
    """
    Chunk `texts`, score every chunk against `query` and the entity pair (e1, e2),
    and return the top-k chunks under the hybrid score and under semantic similarity alone.
    e1 / e2 may contain several surface forms separated by '|'.
    """
    empty = {"hybrid_chunks": [], "semantic_only_chunks": []}
    if not (isinstance(query, str) and query.strip() and isinstance(e1, str) and e1.strip()
            and isinstance(e2, str) and e2.strip() and isinstance(texts, list)):
        log.warning("Invalid input; returning no chunks")
        return empty

    start = time.time()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = _get_encoder(model_name, device)

    def embed(sentences: List[str]) -> np.ndarray:
        enc = tokenizer(sentences, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {key: v.to(device) for key, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).expand(out[0].size()).float()
        emb = torch.sum(out[0] * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        return torch.nn.functional.normalize(emb, p=2, dim=1).cpu().numpy()

    all_chunks = [c for text in texts for c in chunk_text(text, chunk_size, chunk_overlap)]
    if not all_chunks:
        return empty

    scores_sem = np.dot(embed(all_chunks), embed([query])[0])

    e1_aliases, e2_aliases = _split_aliases(e1), _split_aliases(e2)
    scores_struct = np.array([1 / (1 + dep_distance(c, e1_aliases, e2_aliases)) for c in all_chunks])
    scores_cooc = np.array([cooccurrence_score(c, e1_aliases, e2_aliases, sigmoid_a, sigmoid_t) for c in all_chunks])

    scores_sem = scores_sem / (norm(scores_sem) + 1e-12)
    scores_struct = scores_struct / (norm(scores_struct) + 1e-12)
    scores_cooc = scores_cooc / (norm(scores_cooc) + 1e-12)

    hybrid = alpha * scores_sem + beta * scores_struct + gamma * scores_cooc

    def assemble(indices, final, tag):
        return [{
            "text": all_chunks[i],
            "score": float(final[i]),
            "score_semantic": float(scores_sem[i]),
            "score_structural": float(scores_struct[i]),
            "score_cooccurrence": float(scores_cooc[i]),
            "origin": tag,
        } for i in indices]

    result = {
        "hybrid_chunks": assemble(np.argsort(hybrid)[::-1][:k], hybrid, "Hybrid"),
        "semantic_only_chunks": assemble(np.argsort(scores_sem)[::-1][:k], scores_sem, "SemanticOnly"),
    }
    log.info("Ranked %d chunks in %.2fs", len(all_chunks), time.time() - start)
    return result


def rerank(query: str, chunks: List[dict], model_name: str = DEFAULT_RERANKER,
           device: str = None, top_k: int = 3) -> List[dict]:
    """Rescore (query, chunk) pairs with a cross-encoder and keep the best top_k."""
    if not chunks:
        return []
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    scores = _get_reranker(model_name, device).predict([(query, str(c["text"])) for c in chunks])
    return [{
        "text": str(chunks[i]["text"]),
        "score_reranker": float(scores[i]),
        "origin": chunks[i].get("origin", "Unknown"),
    } for i in np.argsort(scores)[::-1][:top_k]]
