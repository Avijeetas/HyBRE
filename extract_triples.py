"""
Convert CDR (EoG-preprocessed) .data/.gold files into one row per
chemical-disease candidate pair with a binary label (1 = CID, 0 = NR).

Output: <data_dir>/<dataset>_relations_<split>_rag.csv
"""
import argparse
import os
import re
import warnings

import pandas as pd

warnings.filterwarnings('ignore')

# ----------------------
# Utility functions
# ----------------------
def normalize_apostrophes(text: str) -> str:
    """
    Fix cases like: Alzheimer 's → Alzheimer's
    """
    return re.sub(r"\s+'\s*", "'", text)
def dedup_field(value: str) -> str:
    """Remove duplicates and extra spaces from pipe-separated fields."""
    parts = [normalize_apostrophes(v.strip()) for v in value.split('|') if v.strip()]
    unique = list(dict.fromkeys(parts))
    return '|'.join(unique)

def mark_entities_in_text(text: str, chem_name: str, dis_name: str):
    """Safely insert [E1]/[E2] markers for chemical and disease names."""
    chem_escaped = re.escape(chem_name)
    dis_escaped = re.escape(dis_name)
    text, _ = re.subn(rf"\b{chem_escaped}\b", f"[E1]{chem_name}[/E1]", text, count=1)
    text, _ = re.subn(rf"\b{dis_escaped}\b", f"[E2]{dis_name}[/E2]", text, count=1)
    return text

def extract_cd_relations_dynamic(entry, gold_map):
    """Extract chemical-disease relations from a single .data line dynamically."""
    
    if len(entry) < 2:
        # Skip entries that are too short
        return []

    pmid = entry[0]
    text = entry[1].replace('|', ' ')
    examples = []

    # Each relation block starts with a string containing ":"
    rel_indices = [i for i, val in enumerate(entry) if ':' in val]
    
    for idx in rel_indices:
        try:
            chem_mesh = entry[idx + 5]
            chem_name = dedup_field(entry[idx + 6])
            dis_mesh = entry[idx + 11]
            dis_name = dedup_field(entry[idx + 12])
        except IndexError:
            # Skip incomplete blocks
            continue

        # Only keep relations that exist in gold map
        if (pmid, chem_mesh, dis_mesh) not in gold_map:
            continue

        # Binary label: 1 = CID/GDA, 0 = NR
        label = 0 if "1:NR:2" in gold_map[(pmid, chem_mesh, dis_mesh)] else 1
        marked_text = mark_entities_in_text(text, chem_name, dis_name)

        examples.append({
            "pmid": pmid,
            "text": text,
            "marked_text": marked_text,
            "chemical": chem_name,
            "chemical_MeSH": chem_mesh,
            "disease": dis_name,
            "disease_MeSH": dis_mesh,
            "label": label
        })
    
    return examples

# ----------------------
# Main pipeline
# ----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build one row per chemical-disease candidate pair")
    parser.add_argument("--data", type=str, required=True, help="EoG-filtered split, e.g. test_filter.data")
    parser.add_argument("--gold", type=str, required=True, help="matching gold file, e.g. test_filter.gold")
    parser.add_argument("--dataset", type=str, required=True, help="dataset name used in the output file, e.g. CDR")
    args = parser.parse_args()

    # Gold relations: (pmid, chemical MeSH, disease MeSH) -> relation type
    gold_map = {}
    with open(args.gold) as f:
        for line in f:
            pmid, chem_mesh, dis_mesh, cross, rel = line.strip().split("|")
            gold_map[(pmid, chem_mesh, dis_mesh)] = rel

    all_examples = []
    with open(args.data) as f:
        for line in f:
            all_examples.extend(extract_cd_relations_dynamic(line.strip().split("\t"), gold_map))

    df = pd.DataFrame(all_examples)
    split_name = os.path.splitext(os.path.basename(args.data))[0].split("_")[0]  # test_filter.data -> test
    df_path = os.path.join(os.path.dirname(args.data), f"{args.dataset.lower()}_relations_{split_name}_rag.csv")
    df.to_csv(df_path)
    print(f"Saved {len(df)} pairs to {df_path}")
