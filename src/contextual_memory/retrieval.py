from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .schema import Case


@dataclass(frozen=True)
class Model:
    name: str
    alpha: float | None


M0 = Model("M0", 1.0)
M1 = Model("M1", 0.7)
M2 = Model("M2", None)
ABLATION = tuple(Model("M1", alpha) for alpha in (1.0, 0.8, 0.6, 0.4))


def combined_query(cue: str, context: str) -> str:
    return f"{cue}. Context: {context}"


def experiment_texts(cases: Iterable[Case], models: Sequence[Model]) -> Iterator[str]:
    needs_context = any(model.alpha is not None and model.alpha < 1 for model in models)
    needs_combined = any(model.alpha is None for model in models)
    for case in cases:
        yield case.cue
        yield case.target.text
        yield case.competitor.text
        if needs_context:
            yield case.target.context
            yield case.competitor.context
        for _, context in case.trials:
            if context and needs_context:
                yield context
            if context and needs_combined:
                yield combined_query(case.cue, context)


@dataclass(frozen=True)
class Scores:
    target: float
    competitor: float

    @property
    def margin(self) -> float:
        return self.target - self.competitor

    def winner(self, case: Case) -> str:
        if self.target == self.competitor:
            return min(case.target.id, case.competitor.id)
        return case.target.id if self.target > self.competitor else case.competitor.id


def cosine_scores(
    embeddings: Mapping[str, NDArray], query: str, target: str, competitor: str,
) -> Scores:
    # The encoder returns unit vectors, so the dot product is cosine similarity.
    vector = embeddings[query]
    return Scores(
        float(np.dot(vector, embeddings[target])),
        float(np.dot(vector, embeddings[competitor])),
    )


def model_scores(
    case: Case,
    context: str,
    model: Model,
    embeddings: Mapping[str, NDArray],
    semantic: Scores,
) -> Scores:
    alpha = model.alpha
    if not context or alpha == 1.0:
        return semantic
    if alpha is None:
        return cosine_scores(
            embeddings, combined_query(case.cue, context), case.target.text, case.competitor.text,
        )

    contextual = cosine_scores(embeddings, context, case.target.context, case.competitor.context)
    return Scores(
        alpha * semantic.target + (1 - alpha) * contextual.target,
        alpha * semantic.competitor + (1 - alpha) * contextual.competitor,
    )
