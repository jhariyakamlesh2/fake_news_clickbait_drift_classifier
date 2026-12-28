from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from src.ai_explanation import AIExplanationError, generate_ai_explanation
from src.gemini_client import GeminiAPIError, GeminiResponse


PREDICTIONS = {
    "Fake-news language risk": {"status": "Real", "confidence": 0.83},
    "Clickbait style": {"status": "Non-Clickbait", "confidence": 0.74},
}


def _gemini_response(text="These are language-model estimates, not a fact check."):
    return GeminiResponse(
        data={"candidates": [{"content": {"parts": [{"text": text}]}}]},
        fetched_at=datetime(2026, 12, 28, tzinfo=timezone.utc),
        cache_hit=False,
    )


def test_ai_explanation_uses_cached_gemini_generation_without_search():
    with patch(
        "src.ai_explanation.generate_content",
        return_value=_gemini_response(),
    ) as call:
        explanation = generate_ai_explanation(
            "A sample headline", PREDICTIONS, api_key="test-key"
        )

    assert explanation.startswith("These are language-model estimates")
    assert call.call_args.kwargs["cache_ttl_seconds"] == 900
    assert "tools" not in call.call_args.kwargs
    assert "not as evidence about whether the story is true" in call.call_args.args[0]


@pytest.mark.parametrize(
    "failure",
    [
        GeminiAPIError("Gemini API rejected the request (HTTP 429)", status_code=429),
        GeminiAPIError("Gemini API rejected the request (HTTP 401)", status_code=401),
        GeminiAPIError("Gemini API rejected the request (HTTP 403)", status_code=403),
        GeminiAPIError("Gemini API rejected the request (HTTP 500)", status_code=500),
        GeminiAPIError("The Gemini API request timed out."),
    ],
)
def test_ai_explanation_api_failures_are_reported_without_crashing(failure):
    with patch("src.ai_explanation.generate_content", side_effect=failure):
        with pytest.raises(AIExplanationError):
            generate_ai_explanation("A sample headline", PREDICTIONS, "test-key")


def test_ai_explanation_rejects_empty_model_response():
    with patch(
        "src.ai_explanation.generate_content",
        return_value=_gemini_response(text=""),
    ):
        with pytest.raises(AIExplanationError, match="empty"):
            generate_ai_explanation("A sample headline", PREDICTIONS, "test-key")
