"""Build train_noisy.jsonl: a deliberately degraded variant of train.jsonl,
used ONLY for ablation E4 (data quality).

Context: the original experiment plan's E4 axis was "unreviewed teacher
labels vs. human-reviewed labels." Because v0's dataset is fully synthetic
and construction-validated (see README.md) rather than teacher-labeled,
there is no real "unreviewed" counterpart to contrast against. This script
honestly simulates what skipping a review pass would plausibly look like --
missed skills, inconsistent normalization, and a few dropped/incorrect
seniority calls -- by injecting a small, fixed amount of label noise into a
copy of train.jsonl. It is NOT a substitute for real human-review data and
should not be used for anything other than the E4 ablation.

Run from the `apolo_slm/` directory:

    python3 data/datasets/apolo_extractor_v0/build_noisy_train_variant.py

Deterministic (fixed seed, derived from but distinct from the main dataset
seed). Document text (`messages[1]`) is left untouched -- only the gold
label (`messages[2]`) is perturbed -- so this file is a same-inputs,
worse-labels ablation, not a different-documents ablation.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from schemas.apolo_skill_extraction import ApoloExtraction  # noqa: E402

DATASET_DIR = Path(__file__).resolve().parent
NOISE_SEED = 3407 + 1  # distinct from, but derived from, the main dataset seed
DROP_SKILL_PROB = 0.12
CASING_NOISE_PROB = 0.15
SENIORITY_FLIP_PROB = 0.08


def perturb_label(label: dict, rng: random.Random) -> dict:
    label = json.loads(json.dumps(label))  # deep copy

    kept_skills = []
    for skill in label["skills"]:
        if rng.random() < DROP_SKILL_PROB:
            continue  # simulate a missed extraction
        if rng.random() < CASING_NOISE_PROB:
            # simulate inconsistent normalization a reviewer would normally catch
            skill["normalized_name"] = skill["normalized_name"].replace(" ", "_").upper()
        kept_skills.append(skill)
    label["skills"] = kept_skills

    if label["seniority"] != "unknown" and rng.random() < SENIORITY_FLIP_PROB:
        label["seniority"] = "unknown"  # simulate an under-confident / skipped call

    return label


def main() -> None:
    rng = random.Random(NOISE_SEED)
    in_path = DATASET_DIR / "train.jsonl"
    out_path = DATASET_DIR / "train_noisy.jsonl"

    rows = [json.loads(line) for line in in_path.read_text().splitlines() if line.strip()]
    out_lines = []
    n_perturbed = 0
    for row in rows:
        label = json.loads(row["messages"][2]["content"])
        noisy_label = perturb_label(label, rng)
        if noisy_label != label:
            n_perturbed += 1
        ApoloExtraction.model_validate(noisy_label)  # must still be schema-valid

        new_row = json.loads(json.dumps(row))
        new_row["messages"][2]["content"] = json.dumps(noisy_label, ensure_ascii=False)
        new_row["meta"]["source"] = "synthetic_noise_injected_for_e4_ablation"
        out_lines.append(json.dumps(new_row, ensure_ascii=False))

    out_path.write_text("\n".join(out_lines) + "\n")
    print(f"Wrote {out_path} ({len(out_lines)} examples, {n_perturbed} perturbed vs. train.jsonl)")


if __name__ == "__main__":
    main()
