import argparse
from pathlib import Path

import pandas as pd

from contextual_memory.embeddings import encode_texts
from contextual_memory.evaluation import evaluate, summarize
from contextual_memory.retrieval import Model, experiment_texts
from contextual_memory.schema import load_cases


def arguments(description: str, default_output: str = "outputs") -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--cases", type=Path, default=Path("data/cases.json"))
    parser.add_argument("--output-dir", type=Path, default=Path(default_output))
    return parser.parse_args()


def write_results(
    results: pd.DataFrame, output_dir: Path, results_name: str, metrics_name: str,
) -> pd.DataFrame:
    metrics = summarize(results)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in ((results_name, results), (metrics_name, metrics)):
        path = output_dir / f"{name}.csv"
        frame.to_csv(path, index=False, float_format="%.12g")
        print(f"{path} ({len(frame)} rows)")
    return metrics


def run_trials(
    args: argparse.Namespace, models: tuple[Model, ...], results_name: str, metrics_name: str,
) -> pd.DataFrame:
    cases = load_cases(args.cases)
    embeddings = encode_texts(experiment_texts(cases, models))
    results = evaluate(cases, models, embeddings)
    return write_results(results, args.output_dir, results_name, metrics_name)
