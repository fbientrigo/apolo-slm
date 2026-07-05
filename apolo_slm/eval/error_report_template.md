# Apolo extraction error report

## Run metadata

- **Model / adapter**: `<e.g. qwen3-1.7b-lora-v0-baseline, q4_k_m gguf>`
- **Config**: `<path to configs/train_*.yaml used>`
- **Git commit**: `<sha>`
- **Dataset schema_version**: `<e.g. 0.1.0>`
- **Test split**: `data/datasets/apolo_extractor_v0/test.jsonl` (n=`<count>`)
- **Date**: `<ISO date>`
- **Inference backend**: `<llama.cpp server / llama-cpp-python, thread count, quantization>`

## Summary metrics

| Metric | Value |
|---|---|
| JSON validity rate | |
| Scalar accuracy: document_type | |
| Scalar accuracy: seniority | |
| Scalar accuracy: language | |
| Skill F1 (micro) | |
| Skill F1 (macro) | |
| Evidence faithfulness rate | |
| Tokens/sec (generation) | |
| Seconds/example (avg, warmup-excluded) | |

## False negatives (missed gold skills)

For each: document snippet, missed skill (name/normalized_name/level), likely cause.

```
[example id] — missed "kubernetes" (level: intermediate)
  snippet: "...hands-on experience with Docker and Kubernetes..."
  likely cause: <e.g. model only extracted the first of two co-mentioned skills>
```

## False positives (hallucinated / extra skills)

For each: predicted skill, whether its evidence passed the faithfulness check, likely cause.

```
[example id] — predicted "AWS" (evidence: "...", faithful: yes/no)
  likely cause: <e.g. inferred from unrelated cloud-adjacent wording>
```

## Scalar-field mismatches

| Example id | Field | Gold | Predicted |
|---|---|---|---|
| | | | |

## Confidence-vs-correctness notes

Spot-check whether the model's `confidence` values correlate with actual
correctness (e.g. do low-confidence predictions disproportionately turn out
to be false positives?). Not a formal calibration metric in v0 — qualitative
notes only.

## Recommendations

- <e.g. "consider a larger dataset for E4", "grammar-constrained decoding
  would likely fix N of the M JSON-validity failures", ...>
