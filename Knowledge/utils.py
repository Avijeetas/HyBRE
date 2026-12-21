"""
PubMed / MeSH utilities used by HyBRE's retrieval step.

- Entity -> MeSH term resolution via NCBI Entrez (cached in mesh_cache.json)
- PubMed title/abstract co-occurrence search with single-entity fallback
- Abstract download with batching, retries and caching (abstracts_cache.json)

Configuration (environment variables):
    NCBI_EMAIL    contact email NCBI asks every E-utilities client to send
    NCBI_API_KEY  optional; raises the NCBI rate limit from 3 to 10 requests/second
"""
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Dict, List

import requests
from Bio import Entrez

log = logging.getLogger(__name__)

Entrez.tool = "HyBRE"
Entrez.email = os.getenv("NCBI_EMAIL")
if not Entrez.email:
    log.warning("NCBI_EMAIL is not set; NCBI asks E-utilities clients to provide a contact email.")

NCBI_API_KEY = os.getenv("NCBI_API_KEY")
if NCBI_API_KEY:
    Entrez.api_key = NCBI_API_KEY
MIN_INTERVAL = 0.11 if NCBI_API_KEY else 0.34

_last_request = 0.0
_lock = threading.Lock()


def _throttle():
    """Keep at least MIN_INTERVAL seconds between NCBI requests."""
    global _last_request
    with _lock:
        wait = MIN_INTERVAL - (time.time() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.time()


# --------------------------------------------------------------------------- #
# MeSH resolution (cached)
# --------------------------------------------------------------------------- #
MESH_CACHE_FILE = Path("mesh_cache.json")
mesh_cache: Dict[str, str] = (
    json.loads(MESH_CACHE_FILE.read_text(encoding="utf-8")) if MESH_CACHE_FILE.exists() else {}
)


def save_mesh_cache():
    MESH_CACHE_FILE.write_text(json.dumps(mesh_cache, ensure_ascii=False, indent=2), encoding="utf-8")


def get_mesh_term(entity: str) -> str:
    """Return the MeSH heading for `entity`, or `entity` itself if none is found."""
    key = entity.lower()
    if key in mesh_cache:
        return mesh_cache[key]
    try:
        _throttle()
        handle = Entrez.esearch(db="mesh", term=entity, retmax=1)
        record = Entrez.read(handle)
        handle.close()
        ids = record.get("IdList", [])
        if not ids:
            title = entity
        else:
            _throttle()
            handle = Entrez.esummary(db="mesh", id=ids[0])
            summary = Entrez.read(handle)
            handle.close()
            title = summary[0].get("Title", entity)
    except Exception:
        title = entity
    mesh_cache[key] = title
    save_mesh_cache()
    return title


# --------------------------------------------------------------------------- #
# PubMed search
# --------------------------------------------------------------------------- #
def sanitize_query(term: str) -> str:
    """Replace '|' with OR, drop characters PubMed rejects, normalise whitespace."""
    if not term:
        return ""
    term = term.replace("|", " OR ")
    term = re.sub(r'[\\/:]', ' ', term)
    return re.sub(r'\s+', ' ', term).strip()


def query_pubmed(term1: str, term2: str = None, retmax: int = 20) -> List[str]:
    """PMIDs whose title/abstract contains term1 (AND term2, if given), in PubMed's default order."""
    q = f"\"{sanitize_query(term1)}\"[Title/Abstract]"
    if term2:
        q += f" AND \"{sanitize_query(term2)}\"[Title/Abstract]"
    params = {"db": "pubmed", "term": q, "retmax": retmax, "retmode": "json", "tool": Entrez.tool}
    if Entrez.email:
        params["email"] = Entrez.email
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY

    for attempt in range(4):
        _throttle()
        r = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                         params=params, timeout=10)
        if r.status_code == 429:
            time.sleep(float(r.headers.get("Retry-After", 2 ** (attempt + 1))))
            continue
        r.raise_for_status()
        return r.json().get("esearchresult", {}).get("idlist", [])
    return []


def retrieve_pmids(h: str, t: str, max_cooccur: int = 10, fallback_each: int = 5) -> List[str]:
    """
    PMIDs for an entity pair (paper, "Preprocessing and Document Retrieval"):

    1. Take the first surface form of each entity and resolve it to a MeSH term.
    2. Return up to `max_cooccur` PMIDs where both terms co-occur in title/abstract.
    3. If there is no co-occurrence hit, return up to `fallback_each` PMIDs for
       each term individually.
    """
    h_mesh = get_mesh_term(h.split("|")[0])
    t_mesh = get_mesh_term(t.split("|")[0])

    pmids = query_pubmed(h_mesh, t_mesh)
    if pmids:
        return pmids[:max_cooccur]

    log.info("No co-occurrence hits for %s / %s; falling back to single-entity searches.", h_mesh, t_mesh)
    h_pmids = query_pubmed(h_mesh)[:fallback_each]
    t_pmids = query_pubmed(t_mesh)[:fallback_each]
    return list(dict.fromkeys(h_pmids + t_pmids))


# --------------------------------------------------------------------------- #
# Abstract download (cached)
# --------------------------------------------------------------------------- #
ABSTRACTS_CACHE_FILE = Path("abstracts_cache.json")
abstracts_cache: Dict[str, str] = (
    json.loads(ABSTRACTS_CACHE_FILE.read_text(encoding="utf-8")) if ABSTRACTS_CACHE_FILE.exists() else {}
)


def save_abstracts_cache():
    tmp = ABSTRACTS_CACHE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(abstracts_cache, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, ABSTRACTS_CACHE_FILE)


def fetch_abstracts(pmids: List[str], batch_size: int = 5, retries: int = 3) -> List[Dict[str, str]]:
    """Return [{"id": pmid, "text": abstract}, ...] for the PMIDs that have an abstract."""
    pmids = [str(p) for p in pmids if str(p).isdigit()]
    results, failed = [], []

    for i in range(0, len(pmids), batch_size):
        batch = pmids[i:i + batch_size]
        uncached = []
        for p in batch:
            if p in abstracts_cache:
                results.append({"id": p, "text": abstracts_cache[p]})
            else:
                uncached.append(p)
        if not uncached:
            continue

        records = None
        for attempt in range(retries):
            try:
                _throttle()
                handle = Entrez.efetch(db="pubmed", id=",".join(uncached), rettype="abstract", retmode="xml")
                records = Entrez.read(handle)
                handle.close()
                break
            except Exception as e:
                log.warning("efetch batch %d attempt %d/%d failed: %s", i, attempt + 1, retries, e)
                time.sleep(1.0)
        if not records:
            failed.extend(uncached)
            continue

        for article in records.get("PubmedArticle", []):
            try:
                pmid = str(article["MedlineCitation"]["PMID"])
                sections = article["MedlineCitation"]["Article"].get("Abstract", {}).get("AbstractText", [])
                text = " ".join(" ".join(str(s).split()) for s in sections)
                if text:
                    results.append({"id": pmid, "text": text})
                    abstracts_cache[pmid] = text
            except Exception:
                continue

    save_abstracts_cache()
    if failed:
        log.warning("Failed to fetch %d PMIDs", len(failed))
    return results


def collect_documents(h: str, t: str):
    """(abstract_texts, pmids) for the entity pair (h, t)."""
    try:
        pmids = retrieve_pmids(h, t)
        return [a["text"] for a in fetch_abstracts(pmids)], pmids
    except Exception as e:
        log.error("PubMed retrieval failed for %s, %s: %s", h, t, e)
        return [], []
