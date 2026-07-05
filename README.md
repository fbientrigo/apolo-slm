# apolo-slm

Reproducible ML pipeline for the Apolo project: comparing **Sentence
Transformers** (semantic retrieval/skill-normalization) and **small
generative language models fine-tuned with LoRA/QLoRA** (structured
extraction into JSON) on the task of extracting structured skills, education
requirements, and seniority information from job postings, academic
profiles, and CVs.

Training runs on Google Colab (GPU credits). Deployment and evaluation run
on a CPU-only, many-core, high-RAM server via `llama.cpp`. The project
prioritizes **reproducibility and auditability** over raw benchmark chasing:
frozen test set, versioned schema, versioned configs, checksummed dataset
manifest, human-readable per-run error reports.

All pipeline code lives under [`apolo_slm/`](apolo_slm/).

## Quickstart

```bash
cd apolo_slm
pip install -e ..[dev]              # pydantic, sentence-transformers, rapidfuzz, scipy, nbformat

# Regenerate the dataset (deterministic, seed=3407) and derived retrieval eval set
python3 data/datasets/apolo_extractor_v0/build_dataset.py
python3 data/eval/build_retrieval_eval.py

# Regenerate schema.json from the Pydantic model
python -m schemas.apolo_skill_extraction data/datasets/apolo_extractor_v0/schema.json

# Smoke-test the extraction eval harness (no trained model needed)
python -m eval.eval_extractor --backend stub
```

Training itself happens in `notebooks/colab_train_unsloth.ipynb` on Colab
(requires a GPU runtime + the `train` extra: `unsloth`, `trl`, `peft`, etc.).

## Repository layout

```
apolo_slm/
  data/
    raw/, processed/          # local scratch (gitignored contents)
    datasets/apolo_extractor_v0/   # frozen train/val/test + manifest + schema.json
    eval/                     # ST retrieval taxonomy + query set (derived from the dataset)
  schemas/apolo_skill_extraction.py   # Pydantic v2 schema (ApoloExtraction), SCHEMA_VERSION
  configs/                    # LoRA/QLoRA training configs (Qwen3 1.7B, 4B)
  prompts/                    # teacher-labeling (offline) + runtime inference system prompt
  eval/                       # metrics.py (retrieval + extraction), eval_extractor.py, error report template
  notebooks/colab_train_unsloth.ipynb   # Colab training notebook (Unsloth LoRA/QLoRA -> GGUF)
```

## Data provenance and ethics (v0)

`apolo_extractor_v0` is **fully synthetic and template-generated** — no
scraped or real personal data (e.g. LinkedIn) is used anywhere. Document
text and gold labels are produced together by
`data/datasets/apolo_extractor_v0/build_dataset.py` from the same source
data, so every `evidence` field is a guaranteed literal quote from its
document, and every label is schema-valid by construction. See
`data/datasets/apolo_extractor_v0/README.md` for full provenance notes and
regeneration instructions.

## Schema

`schemas/apolo_skill_extraction.py` defines `ApoloExtraction` (Pydantic v2,
`extra="forbid"`): `document_type`, `language`, `skills[]` (name,
normalized_name, category, level, evidence, confidence), `education_requirements[]`
(degree, required, evidence), `seniority`, `warnings[]`. Current
`SCHEMA_VERSION = "0.1.0"`. `data/datasets/apolo_extractor_v0/schema.json` is
the corresponding JSON Schema export — always regenerate it from the Python
model, never hand-edit it.

## Training configs

`configs/train_qwen3_1p7b_lora.yaml` and `configs/train_qwen3_4b_lora.yaml`
share identical optimization hyperparameters (seed, epochs, effective batch
size 8, LR/schedule, LoRA target modules) — the only structural difference
is the micro-batch/gradient-accumulation split needed to fit each model on a
T4/A100. Both configs document inline which parameters are **frozen** across
every experiment vs. which ones vary per ablation axis.

## Evaluation

- **Sentence-Transformer retrieval**: Recall@1/3/5 and MRR over
  `data/eval/skill_taxonomy.json` (canonical skill names) and
  `skill_retrieval_queries.jsonl` (noisy aliases -> canonical), derived for
  free from the extraction dataset. Run with `python -m eval.metrics
  [model_name]`.
- **SLM extraction**: JSON-validity rate, skill precision/recall/F1 (fuzzy
  + optimal assignment matching), exact-match accuracy on
  `document_type`/`seniority`/`language`, evidence-quotation faithfulness
  (hallucination check), and CPU latency/throughput. Implemented in
  `eval/metrics.py`, run end-to-end against `data/datasets/apolo_extractor_v0/test.jsonl`
  via `eval/eval_extractor.py` (supports a `stub` backend for harness
  smoke-testing and a `llamacpp_server` backend for real runs).
- Fill in `eval/error_report_template.md` per run for an auditable,
  human-readable record (false positives/negatives, scalar mismatches,
  confidence-vs-correctness notes).

## Ablation plan (v0, 4 experiments)

All runs: ≤50 training steps, same frozen test set and eval pipeline, single
documented config delta per experiment.

1. **E1 — Model size**: Qwen3-1.7B vs Qwen3-4B (both QLoRA, r=16). Does the
   larger model improve skill-F1/JSON-validity enough to justify its CPU
   latency cost?
2. **E2 — LoRA rank** (1.7B only): r=8/alpha=16 vs r=32/alpha=64. Does more
   adapter capacity help or overfit on 40 training examples?
3. **E3 — Quantization** (1.7B only): QLoRA (4-bit) vs full-precision LoRA.
   Does 4-bit training cost extraction accuracy?
4. **E4 — Data quality**: `data/datasets/apolo_extractor_v0/train_noisy.jsonl`
   (simulated unreviewed labels — see dataset README) vs. `train.jsonl`,
   same model/hyperparams (1.7B QLoRA r=16 baseline). Does a human review
   pass justify its cost?

Decision metric for each: skill F1 / JSON-validity / evidence-faithfulness on
the frozen test set, read directly off the YAML config diff between the two
runs.

## CPU deployment (llama.cpp)

1. In Colab, export GGUF (`q4_k_m` for deployment, `q8_0` as a high-fidelity
   reference) via Unsloth's `save_pretrained_gguf`.
2. Copy the GGUF + tokenizer to the CPU server.
3. Serve: `llama-server -m model.gguf -c 2048 -t <physical_cores> --parallel 1 --port 8080`
   (use physical core count — CPU decode is bandwidth/compute bound).
4. Optional hardening: derive a GBNF grammar from
   `ApoloExtraction.model_json_schema()` (llama.cpp's
   `json_schema_to_grammar.py`) and pass `--grammar-file` to force
   syntactically valid JSON at decode time.
5. Serve Sentence-Transformers on CPU (`device="cpu"`, optionally exported
   via ONNX/optimum for speed); precompute taxonomy embeddings once.
6. **Combined flow**: SLM extracts structured JSON -> each skill's
   `normalized_name` is cosine-matched by the ST model against the canonical
   taxonomy -> confident matches are canonicalized, low-confidence matches
   are flagged `novel_skill_uncertain` for human review / taxonomy growth.

## Why Sentence Transformers + SLM together

ST embeddings are fast and cheap at fuzzy matching, dedup, and retrieval
(e.g. "K8s" ~ "Kubernetes") but have no generative reasoning: they can't
infer seniority from experience wording or assemble a multi-field structured
record. The SLM reads unstructured prose and produces a full
schema-conformant JSON from many weak signals at once, but is inconsistent
at canonicalizing terminology and can hallucinate evidence. In Apolo, ST
acts as a post-hoc consistency/normalization check on SLM output, while the
SLM's structured output becomes clean input for downstream ST-based
retrieval/matching (e.g. candidate-to-posting similarity) instead of
matching on raw noisy text.
