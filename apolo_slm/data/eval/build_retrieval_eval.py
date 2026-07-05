"""Derive the Sentence-Transformer retrieval mini-benchmark from apolo_extractor_v0.

Run from the `apolo_slm/` directory:

    python3 data/eval/build_retrieval_eval.py

Collects every distinct (name, normalized_name) pair seen across
train/val/test, uses the normalized_name values as the canonical skill
taxonomy, and the (deduplicated) name values -- plus a handful of manually
curated noisy aliases -- as retrieval queries. This piggybacks on the
extraction dataset so the retrieval eval requires no extra labeling effort.
"""
from __future__ import annotations

import json
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parents[1] / "datasets" / "apolo_extractor_v0"
EVAL_DIR = Path(__file__).resolve().parent

# Manually curated noisy/alternate-casing aliases, on top of what the dataset
# itself contains, to make the retrieval task non-trivial (id-like exact
# matches would otherwise inflate Recall@1).
EXTRA_ALIASES = [
    {"query": "K8s", "canonical": "kubernetes"},
    {"query": "Power BI", "canonical": "power bi"},
    {"query": "postgres", "canonical": "postgresql"},
    {"query": "JS", "canonical": "javascript"},
    {"query": "ML", "canonical": "machine learning"},
    {"query": "gestion de proyectos", "canonical": "project management"},
    {"query": "trabajo en equipo", "canonical": "teamwork"},
    {"query": "ingles", "canonical": "english"},
    {"query": "AWS Cloud", "canonical": "aws"},
    {"query": "control de versiones con git", "canonical": "git"},
]


def load_split(name: str) -> list[dict]:
    path = DATASET_DIR / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    pairs: dict[str, str] = {}
    for split in ("train", "val", "test"):
        for row in load_split(split):
            label = json.loads(row["messages"][2]["content"])
            for skill in label["skills"]:
                pairs[skill["name"]] = skill["normalized_name"]

    taxonomy = sorted(set(pairs.values()))
    (EVAL_DIR / "skill_taxonomy.json").write_text(json.dumps(taxonomy, indent=2, ensure_ascii=False) + "\n")

    queries = [{"query": name, "canonical": canonical} for name, canonical in sorted(pairs.items())]
    queries.extend(a for a in EXTRA_ALIASES if a["canonical"] in taxonomy)

    lines = [json.dumps(q, ensure_ascii=False) for q in queries]
    (EVAL_DIR / "skill_retrieval_queries.jsonl").write_text("\n".join(lines) + "\n")

    print(f"Taxonomy size: {len(taxonomy)}")
    print(f"Retrieval queries: {len(queries)}")


if __name__ == "__main__":
    main()
