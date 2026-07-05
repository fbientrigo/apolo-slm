"""Shared metric functions for Apolo evaluation: Sentence-Transformer retrieval
and SLM structured-extraction metrics.

No training-framework dependencies here -- this module only needs
`pydantic`, `rapidfuzz`, `scipy`, and (for the retrieval CLI) `sentence-transformers`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz
from scipy.optimize import linear_sum_assignment

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from schemas.apolo_skill_extraction import ApoloExtraction  # noqa: E402

FUZZY_MATCH_THRESHOLD = 85.0
FAITHFULNESS_THRESHOLD = 90.0


# --------------------------------------------------------------------------
# Sentence-Transformer retrieval metrics
# --------------------------------------------------------------------------

def rank_of_canonical(similarities: list[float], canonical_index: int) -> int:
    """1-indexed rank of the canonical taxonomy entry among all similarities
    (ties broken in the canonical entry's favor, i.e. best case)."""
    canonical_sim = similarities[canonical_index]
    better = sum(1 for i, s in enumerate(similarities) if i != canonical_index and s > canonical_sim)
    return 1 + better


def recall_at_k(ranks: list[int], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r <= k) / len(ranks)


def mean_reciprocal_rank(ranks: list[int]) -> float:
    if not ranks:
        return 0.0
    return sum(1.0 / r for r in ranks) / len(ranks)


def evaluate_retrieval(taxonomy: list[str], queries: list[dict], embed_fn) -> dict[str, Any]:
    """embed_fn: list[str] -> list[list[float]] (e.g. SentenceTransformer.encode).

    queries: list of {"query": str, "canonical": str} (canonical must be in taxonomy).
    """
    taxonomy_index = {name: i for i, name in enumerate(taxonomy)}
    taxonomy_emb = embed_fn(taxonomy)
    query_emb = embed_fn([q["query"] for q in queries])

    def cosine(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(y * y for y in b) ** 0.5
        return dot / (na * nb) if na and nb else 0.0

    ranks = []
    for q_vec, q in zip(query_emb, queries):
        sims = [cosine(q_vec, t_vec) for t_vec in taxonomy_emb]
        ranks.append(rank_of_canonical(sims, taxonomy_index[q["canonical"]]))

    return {
        "n_queries": len(queries),
        "recall_at_1": recall_at_k(ranks, 1),
        "recall_at_3": recall_at_k(ranks, 3),
        "recall_at_5": recall_at_k(ranks, 5),
        "mrr": mean_reciprocal_rank(ranks),
        "ranks": ranks,
    }


# --------------------------------------------------------------------------
# SLM structured-extraction metrics
# --------------------------------------------------------------------------

def parse_and_validate(raw_output: str) -> tuple[dict | None, str | None]:
    """Returns (parsed_dict, error) -- error is None iff raw_output is valid JSON
    that also validates against ApoloExtraction."""
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError as e:
        return None, f"json_decode_error: {e}"
    try:
        ApoloExtraction.model_validate(parsed)
    except Exception as e:  # pydantic ValidationError
        return None, f"schema_validation_error: {e}"
    return parsed, None


def _fuzzy_match(a: str, b: str) -> float:
    a, b = a.strip().lower(), b.strip().lower()
    if a == b:
        return 100.0
    return fuzz.token_sort_ratio(a, b)


def match_skills(pred_skills: list[dict], gold_skills: list[dict]) -> dict[str, Any]:
    """Optimal one-to-one assignment between predicted and gold skills by
    normalized_name similarity (fuzzy, threshold-gated), via the Hungarian
    algorithm on a similarity cost matrix. Returns TP/FP/FN counts."""
    if not pred_skills and not gold_skills:
        return {"tp": 0, "fp": 0, "fn": 0}
    if not pred_skills:
        return {"tp": 0, "fp": 0, "fn": len(gold_skills)}
    if not gold_skills:
        return {"tp": 0, "fp": len(pred_skills), "fn": 0}

    sim_matrix = [
        [_fuzzy_match(p["normalized_name"], g["normalized_name"]) for g in gold_skills]
        for p in pred_skills
    ]
    cost_matrix = [[100.0 - s for s in row] for row in sim_matrix]
    row_idx, col_idx = linear_sum_assignment(cost_matrix)

    matched_pred, matched_gold = set(), set()
    tp = 0
    for r, c in zip(row_idx, col_idx):
        if sim_matrix[r][c] >= FUZZY_MATCH_THRESHOLD:
            tp += 1
            matched_pred.add(r)
            matched_gold.add(c)

    fp = len(pred_skills) - len(matched_pred)
    fn = len(gold_skills) - len(matched_gold)
    return {"tp": tp, "fp": fp, "fn": fn}


def precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def scalar_field_match(pred: dict | None, gold: dict, field: str) -> bool:
    if pred is None:
        return False
    return pred.get(field) == gold.get(field)


def evidence_faithfulness(pred: dict | None, source_text: str) -> tuple[int, int]:
    """Returns (n_faithful, n_total) over all skill + education evidence strings."""
    if pred is None:
        return 0, 0
    evidences = [s.get("evidence", "") for s in pred.get("skills", [])]
    evidences += [e.get("evidence", "") for e in pred.get("education_requirements", [])]
    if not evidences:
        return 0, 0
    n_faithful = 0
    norm_source = " ".join(source_text.split()).lower()
    for ev in evidences:
        norm_ev = " ".join(ev.split()).lower()
        if norm_ev and (norm_ev in norm_source or fuzz.partial_ratio(norm_ev, norm_source) >= FAITHFULNESS_THRESHOLD):
            n_faithful += 1
    return n_faithful, len(evidences)


def evaluate_extraction(predictions: list[str], gold_examples: list[dict], source_texts: list[str]) -> dict[str, Any]:
    """predictions: raw model output strings, one per test example (same order
    as gold_examples/source_texts).
    gold_examples: parsed gold ApoloExtraction dicts.
    source_texts: the original document text each example was extracted from.
    """
    n = len(gold_examples)
    assert len(predictions) == n == len(source_texts)

    valid_flags = []
    scalar_matches = {"document_type": 0, "seniority": 0, "language": 0}
    micro_tp = micro_fp = micro_fn = 0
    macro_f1s = []
    faithful_total = 0
    evidence_total = 0
    per_example = []

    for raw_pred, gold, source in zip(predictions, gold_examples, source_texts):
        parsed, error = parse_and_validate(raw_pred)
        is_valid = error is None
        valid_flags.append(is_valid)

        for field in scalar_matches:
            if scalar_field_match(parsed, gold, field):
                scalar_matches[field] += 1

        pred_skills = parsed.get("skills", []) if parsed else []
        counts = match_skills(pred_skills, gold.get("skills", []))
        micro_tp += counts["tp"]
        micro_fp += counts["fp"]
        micro_fn += counts["fn"]
        macro_f1s.append(precision_recall_f1(**counts)["f1"])

        n_faith, n_ev = evidence_faithfulness(parsed, source)
        faithful_total += n_faith
        evidence_total += n_ev

        per_example.append({
            "valid_json": is_valid,
            "error": error,
            "skill_counts": counts,
            "evidence_faithful": n_faith,
            "evidence_total": n_ev,
        })

    micro = precision_recall_f1(micro_tp, micro_fp, micro_fn)

    return {
        "n_examples": n,
        "json_validity_rate": sum(valid_flags) / n if n else 0.0,
        "scalar_accuracy": {k: v / n if n else 0.0 for k, v in scalar_matches.items()},
        "skill_f1_micro": micro,
        "skill_f1_macro": sum(macro_f1s) / n if n else 0.0,
        "evidence_faithfulness_rate": (faithful_total / evidence_total) if evidence_total else None,
        "per_example": per_example,
    }


def _load_retrieval_eval_set() -> tuple[list[str], list[dict]]:
    eval_dir = Path(__file__).resolve().parents[1] / "data" / "eval"
    taxonomy = json.loads((eval_dir / "skill_taxonomy.json").read_text())
    queries = [json.loads(line) for line in (eval_dir / "skill_retrieval_queries.jsonl").read_text().splitlines() if line.strip()]
    return taxonomy, queries


if __name__ == "__main__":
    # Retrieval eval CLI: python -m eval.metrics [model_name]
    # Default model: a small, CPU-friendly Sentence-Transformer.
    import sys as _sys

    model_name = _sys.argv[1] if len(_sys.argv) > 1 else "sentence-transformers/all-MiniLM-L6-v2"
    from sentence_transformers import SentenceTransformer

    st_model = SentenceTransformer(model_name, device="cpu")
    taxonomy, queries = _load_retrieval_eval_set()
    results = evaluate_retrieval(taxonomy, queries, embed_fn=lambda texts: st_model.encode(texts).tolist())
    print(json.dumps({k: v for k, v in results.items() if k != "ranks"}, indent=2))
