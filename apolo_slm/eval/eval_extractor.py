"""SLM structured-extraction evaluation against the frozen test set.

Usage (from the `apolo_slm/` directory):

    # Smoke-test the eval harness itself (no model needed):
    python3 -m eval.eval_extractor --backend stub

    # Real evaluation against a running llama.cpp server
    # (e.g. `llama-server -m model.gguf -c 2048 -t <cores> --port 8080`):
    python3 -m eval.eval_extractor --backend llamacpp_server \\
        --endpoint http://localhost:8080 --run-name qwen3_1p7b_lora_v0_baseline_q4km

Writes `outputs/eval/<run-name>.metrics.json` with the full metrics report
(see eval/metrics.py for definitions) and prints a summary table. Fill in
eval/error_report_template.md by hand from the per-example detail in that
JSON file, or extend this script to auto-populate it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.metrics import evaluate_extraction  # noqa: E402

DATASET_DIR = Path(__file__).resolve().parents[1] / "data" / "datasets" / "apolo_extractor_v0"
PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
WARMUP_EXAMPLES = 3


def load_test_set() -> list[dict]:
    path = DATASET_DIR / "test.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def stub_backend(system_prompt: str, user_prompt: str, gold_json: str) -> tuple[str, float]:
    """Echoes the gold label back. Used only to smoke-test the eval harness
    (should always score ~perfect metrics) before any real model exists."""
    return gold_json, 0.0


def llamacpp_server_backend(endpoint: str):
    import httpx

    def call(system_prompt: str, user_prompt: str, gold_json: str) -> tuple[str, float]:
        start = time.monotonic()
        resp = httpx.post(
            f"{endpoint}/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 1024,
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        data = resp.json()
        elapsed = time.monotonic() - start
        content = data["choices"][0]["message"]["content"]
        return content, elapsed

    return call


def run(backend_name: str, endpoint: str | None, run_name: str) -> None:
    rows = load_test_set()
    gold_examples = [json.loads(r["messages"][2]["content"]) for r in rows]
    source_texts = [r["messages"][1]["content"] for r in rows]

    if backend_name == "stub":
        predict = lambda sys_p, user_p, gold: stub_backend(sys_p, user_p, gold)
    elif backend_name == "llamacpp_server":
        if not endpoint:
            raise SystemExit("--endpoint is required for --backend llamacpp_server")
        predict = llamacpp_server_backend(endpoint)
    else:
        raise SystemExit(f"unknown backend: {backend_name}")

    predictions = []
    latencies = []
    for row in rows:
        system_prompt = row["messages"][0]["content"]
        user_prompt = row["messages"][1]["content"]
        gold_json = row["messages"][2]["content"]
        output, elapsed = predict(system_prompt, user_prompt, gold_json)
        predictions.append(output)
        latencies.append(elapsed)

    timed = latencies[WARMUP_EXAMPLES:] if len(latencies) > WARMUP_EXAMPLES else latencies
    avg_latency = sum(timed) / len(timed) if timed else 0.0

    results = evaluate_extraction(predictions, gold_examples, source_texts)
    results["backend"] = backend_name
    results["avg_seconds_per_example_warmup_excluded"] = avg_latency

    out_dir = Path(__file__).resolve().parents[1] / "outputs" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_name}.metrics.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")

    print(f"n_examples: {results['n_examples']}")
    print(f"json_validity_rate: {results['json_validity_rate']:.3f}")
    print(f"scalar_accuracy: {results['scalar_accuracy']}")
    print(f"skill_f1_micro: {results['skill_f1_micro']}")
    print(f"skill_f1_macro: {results['skill_f1_macro']:.3f}")
    print(f"evidence_faithfulness_rate: {results['evidence_faithfulness_rate']}")
    print(f"avg_seconds_per_example (warmup excluded): {avg_latency:.3f}")
    print(f"Wrote: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["stub", "llamacpp_server"], default="stub")
    parser.add_argument("--endpoint", default=None, help="Base URL for llamacpp_server backend")
    parser.add_argument("--run-name", default="unnamed_run")
    args = parser.parse_args()
    run(args.backend, args.endpoint, args.run_name)


if __name__ == "__main__":
    main()
