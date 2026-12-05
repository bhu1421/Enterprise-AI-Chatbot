"""Screen chat content with local classifiers before it leaves the app."""

import logging
from functools import lru_cache
from typing import Literal

log = logging.getLogger(__name__)
PRIVACY_MODEL = "Tamarillo/pii-secrets-guard-small"
INJECTION_MODEL = "Tamarillo/injection-span-guard-small"
MODEL_REVISIONS = {
    PRIVACY_MODEL: "3f2f9dcf54f5dc8be83b7993caa24dc8591adecc",
    INJECTION_MODEL: "9f963dda55c4b51c1ff84535cd84753bb3e10e11",
}


class GuardrailBlocked(Exception):
    def __init__(self, source: str):
        super().__init__(source)
        self.source = source


class GuardrailUnavailable(Exception):
    pass


@lru_cache(maxsize=2)
def classifier(model_id: str):
    from transformers import pipeline

    detector = pipeline(
        "token-classification",
        model=model_id,
        revision=MODEL_REVISIONS[model_id],
        device=-1,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    detector.tokenizer.model_max_length = min(detector.tokenizer.model_max_length, 2048)
    return detector


def require_safe(text: str, source: Literal["INPUT", "OUTPUT"]) -> None:
    # Overlap token windows so long prompts are scanned through the last token.
    options = {"aggregation_strategy": "simple", "stride": 128}
    try:
        blocked = bool(classifier(PRIVACY_MODEL)(text, **options))
        if not blocked and source == "INPUT":
            blocked = any(span["score"] >= 0.5 for span in classifier(INJECTION_MODEL)(text, **options))
    except Exception as exc:
        log.warning("Local guardrail check failed (%s)", type(exc).__name__)
        raise GuardrailUnavailable from None

    if blocked:
        raise GuardrailBlocked(source)
