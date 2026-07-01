"""Pydantic request/response models with input validation."""

from typing import List

from pydantic import BaseModel, Field, field_validator

# Guardrail so a single request can't try to classify a novel's worth of text.
MAX_TEXT_LENGTH = 5_000
MAX_BATCH_SIZE = 100


class AnalyzeRequest(BaseModel):
    """A single piece of text to classify."""

    text: str = Field(
        ...,
        description="The text to run sentiment analysis on.",
        examples=["I absolutely loved this movie!"],
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("text must not be empty or whitespace only")
        if len(stripped) > MAX_TEXT_LENGTH:
            raise ValueError(
                f"text must be at most {MAX_TEXT_LENGTH} characters "
                f"(got {len(stripped)})"
            )
        return stripped


class BatchAnalyzeRequest(BaseModel):
    """A list of texts to classify in one call."""

    texts: List[str] = Field(
        ...,
        description="A non-empty list of texts to classify.",
        examples=[["I love it", "This is terrible", "It was fine"]],
    )

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, values: List[str]) -> List[str]:
        if not values:
            raise ValueError("texts must contain at least one item")
        if len(values) > MAX_BATCH_SIZE:
            raise ValueError(
                f"texts must contain at most {MAX_BATCH_SIZE} items "
                f"(got {len(values)})"
            )

        cleaned: List[str] = []
        for index, item in enumerate(values):
            stripped = item.strip()
            if not stripped:
                raise ValueError(f"texts[{index}] must not be empty or whitespace only")
            if len(stripped) > MAX_TEXT_LENGTH:
                raise ValueError(
                    f"texts[{index}] must be at most {MAX_TEXT_LENGTH} characters "
                    f"(got {len(stripped)})"
                )
            cleaned.append(stripped)
        return cleaned


class SentimentResult(BaseModel):
    """The classification result for a single text."""

    text: str = Field(..., description="The (trimmed) text that was analyzed.")
    label: str = Field(..., description="Predicted sentiment label, e.g. POSITIVE or NEGATIVE.")
    score: float = Field(..., description="Model confidence for the predicted label (0-1).")


class BatchSentimentResponse(BaseModel):
    """Results for a batch request."""

    results: List[SentimentResult]


class HealthResponse(BaseModel):
    status: str
    model: str
    model_loaded: bool
