"""Retrieve authorized passages and source references for an ATLAS question."""

import re

from app.aws import embed
from app.config import settings
from app.reranker import rerank
from app.vector import search


TOP_K = 5


def retrieve(state):
    principal = state["principal"]
    question = state["question"].strip()
    prior_questions = [message["content"] for message in state.get("history", []) if message["role"] == "user"]
    word_count = len(question.split())

    # Only follow-ups that depend on the preceding turn need extra context.
    needs_context = word_count <= 6 and bool(re.search(
        r"\b(it|that|those|they|them|there|this|these|one|ones)\b|^(what about|how about|and|also)\b",
        question,
        re.IGNORECASE,
    ))
    needs_context = needs_context or (
        word_count <= 3 and bool(re.fullmatch(r"(why|where|when|how|what)[?.!]*", question, re.IGNORECASE))
    )
    query = question
    if prior_questions and needs_context:
        query = f"{prior_questions[-1]}\nFollow-up: {question}"

    config = settings()
    candidate_limit = config.rerank_candidates if config.rerank_enabled else TOP_K
    hits = search(principal.tenant, embed(query), principal.groups, principal.subject, limit=candidate_limit)
    hits = [hit for hit in hits if hit["score"] >= config.min_relevance]
    if config.rerank_enabled:
        hits = rerank(query, hits)[:TOP_K]
    retrieved_sources = [
        {
            "index": index,
            "document_id": hit["metadata"].get("document_id", ""),
            "title": hit["metadata"].get("title", ""),
            "page": hit["metadata"].get("page", 1),
        }
        for index, hit in enumerate(hits, start=1)
    ]
    return {"passages": hits, "retrieved_sources": retrieved_sources}
