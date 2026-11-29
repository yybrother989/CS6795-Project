from collections.abc import Iterable, Mapping, Sequence

import pandas as pd
from numpy.typing import NDArray

from .retrieval import Model, cosine_scores, model_scores
from .schema import Case


def evaluate(
    cases: Iterable[Case], models: Sequence[Model], embeddings: Mapping[str, NDArray],
) -> pd.DataFrame:
    rows = []
    for case in cases:
        neutral = cosine_scores(embeddings, case.cue, case.target.text, case.competitor.text)
        neutral_winner = neutral.winner(case)
        for model in models:
            for condition, context in case.trials:
                scores = model_scores(case, context, model, embeddings, neutral)
                retrieved_id = scores.winner(case)
                correct = retrieved_id == case.target.id
                rows.append({
                    "case_id": case.case_id,
                    "cue": case.cue,
                    "model": model.name,
                    "alpha": model.alpha,
                    "condition": condition,
                    "retrieval_context": context,
                    "target_id": case.target.id,
                    "competitor_id": case.competitor.id,
                    "retrieved_id": retrieved_id,
                    "target_score": scores.target,
                    "competitor_score": scores.competitor,
                    "target_rank": 1 if correct else 2,
                    "correct": correct,
                    "margin": scores.margin,
                    "delta_margin": scores.margin - neutral.margin,
                    "rank_changed": retrieved_id != neutral_winner,
                })
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    return (
        results.groupby(["model", "alpha", "condition"], sort=False, dropna=False)
        .agg(
            n_cases=("case_id", "size"),
            top1_accuracy=("correct", "mean"),
            mean_target_rank=("target_rank", "mean"),
            mean_margin=("margin", "mean"),
            mean_delta_margin=("delta_margin", "mean"),
            positive_delta_cases=("delta_margin", lambda values: (values > 0).sum()),
            negative_delta_cases=("delta_margin", lambda values: (values < 0).sum()),
            rank_flips=("rank_changed", "sum"),
        )
        .reset_index()
    )
