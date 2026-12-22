"""Score authorized query-passage pairs with a local cross-encoder."""

from functools import lru_cache
from threading import Lock

from langsmith import traceable


RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_BATCH_SIZE = 16
_model_lock = Lock()


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL, device="cpu")


@traceable(
    name="ATLAS reranker",
    run_type="retriever",
    process_inputs=lambda inputs: {"candidate_count": len(inputs.get("hits", ()))},
    process_outputs=lambda _: {},
)
def rerank(query: str, hits: list[dict]) -> list[dict]:
    if len(hits) <= 1:
        return hits

    pairs = [(query, hit["metadata"].get("text", "")) for hit in hits]
    try:
        # Serialize a cold cache miss so concurrent requests share one model.
        with _model_lock:
            model = get_reranker()
        scores = model.predict(pairs, batch_size=RERANK_BATCH_SIZE, show_progress_bar=False)
    except Exception as exc:
        raise RuntimeError(f"Reranker inference failed ({type(exc).__name__})") from None
    ranked = sorted(zip(scores, hits, strict=True), key=lambda pair: pair[0], reverse=True)
    return [{**hit, "rerank_score": float(score)} for score, hit in ranked]
