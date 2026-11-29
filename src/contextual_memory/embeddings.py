from collections.abc import Iterable

from numpy.typing import NDArray

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"


def encode_texts(texts: Iterable[str]) -> dict[str, NDArray]:
    from sentence_transformers import SentenceTransformer

    unique_texts = list(dict.fromkeys(texts))
    encoder = SentenceTransformer(
        MODEL_NAME, revision=MODEL_REVISION, device="cpu",
    )
    vectors = encoder.encode(unique_texts, normalize_embeddings=True)
    return dict(zip(unique_texts, vectors))
