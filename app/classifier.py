"""Thin wrapper around a Hugging Face sentiment-analysis pipeline.

The pipeline is loaded lazily and cached so the (relatively expensive) model
load happens once per process rather than on every request.
"""

import logging
import os
from functools import lru_cache
from typing import List

from transformers import pipeline

logger = logging.getLogger("sentiment.classifier")

# Override with the MODEL_NAME env var to swap in a different HF model.
DEFAULT_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
MODEL_NAME = os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME)


@lru_cache(maxsize=1)
def get_pipeline():
    """Load and cache the sentiment-analysis pipeline for this process."""
    logger.info("Loading sentiment-analysis pipeline for model '%s'...", MODEL_NAME)
    clf = pipeline("sentiment-analysis", model=MODEL_NAME)
    logger.info("Model '%s' loaded successfully.", MODEL_NAME)
    return clf


def classify(texts: List[str]) -> List[dict]:
    """Classify one or more texts.

    Returns a list of dicts shaped like {"label": str, "score": float},
    one per input text, in the same order.
    """
    clf = get_pipeline()
    # The HF pipeline accepts a list and returns a list of results.
    raw_results = clf(texts)
    return [
        {"label": result["label"], "score": float(result["score"])}
        for result in raw_results
    ]
