"""Re-collect only the 10 G3 questions with the current code (fan-out + gap-sentence fix).

PYTHONPATH=src taskpolicy -b python -m evals.g3_rerun
Writes evals/g3_after_raw.jsonl; leaves answers_raw.jsonl (the 'before' rows) untouched.
Score both with evals.tune.score using the chosen gates in evals/tune_results.json.
"""
import argparse
from pathlib import Path

from . import tune

tune.RAW = Path(__file__).resolve().parent / "g3_after_raw.jsonl"
_orig = tune.sample
tune.sample = lambda items, per_cat, seed=11: [i for i in _orig(items, per_cat, seed) if i.category == "G3"]

if __name__ == "__main__":
    tune.collect(argparse.Namespace(golden=str(tune.ROOT / "golden.jsonl"),
                                    llm="ollama:qwen2.5:7b-instruct", per_cat=10))
