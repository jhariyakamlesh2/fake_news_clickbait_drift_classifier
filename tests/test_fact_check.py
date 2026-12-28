from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from src.fact_check import FactCheckError, fact_check_claim
from src.gemini_client import GeminiAPIError, GeminiResponse


def _grounded_response(text="Verdict: SUPPORTED\nOfficial sources confirm the event."):
    return {
        "candidates": [
            {
                "content": {"parts": [{"text": text}]},
                "groundingMetadata": {
                    "webSearchQueries": ["official event schedule"],
                    "groundingChunks": [
                        {
                            "web": {
                                "uri": "https://example.com/news",
                                "title": "Example News",
                            }
                        }
                    ],
                },
            }
        ]
    }


def _gemini_response(data):
    return GeminiResponse(
        data=data,
        fetched_at=datetime(2026, 12, 28, tzinfo=timezone.utc),
        cache_hit=False,
    )


def test_fact_check_claim_returns_grounded_verdict_and_source():
    with patch(
        "src.fact_check.generate_content",
        return_value=_gemini_response(_grounded_response()),
    ) as call:
        report = fact_check_claim("The event is happening today.", api_key="test-key")

    assert call.call_args.kwargs["tools"] == [{"google_search": {}}]
    assert call.call_args.kwargs["cache_ttl_seconds"] == 300
    assert report.verdict == "SUPPORTED"
    assert report.sources[0].title == "Example News"
    assert report.sources[0].url == "https://example.com/news"
    assert "official event schedule" in report.search_queries
    assert "[Example News](https://example.com/news)" in report.to_markdown()
    assert report.checked_at == "2026-12-28T00:00:00+00:00"


def test_fact_check_without_grounded_sources_is_unverified():
    response = _grounded_response()
    response["candidates"][0]["groundingMetadata"]["groundingChunks"] = []
    with patch(
        "src.fact_check.generate_content",
        return_value=_gemini_response(response),
    ):
        report = fact_check_claim("A claim", api_key="test-key")

    assert report.verdict == "UNVERIFIED"
    assert not report.sources
    assert "No cited web sources were returned" in report.summary


def test_fact_check_rejects_unrecognized_verdict_labels():
    with patch(
        "src.fact_check.generate_content",
        return_value=_gemini_response(
            _grounded_response("Verdict: TRUE\nThe evidence is mixed.")
        ),
    ):
        report = fact_check_claim("A claim", api_key="test-key")

    assert report.verdict == "UNVERIFIED"
    assert "Verdict: TRUE" not in report.summary
    assert "Verdict: UNVERIFIED" in report.summary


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
def test_fact_check_api_failures_never_return_a_verdict(failure):
    with patch("src.fact_check.generate_content", side_effect=failure):
        with pytest.raises(FactCheckError):
            fact_check_claim("A claim", api_key="test-key")


def test_fact_check_without_api_key_fails_without_a_verdict(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(FactCheckError, match="GEMINI_API_KEY"):
        fact_check_claim("A claim")


@pytest.mark.parametrize("claim", ["", "   ", None])
def test_fact_check_rejects_empty_claims(claim):
    with pytest.raises(ValueError, match="claim"):
        fact_check_claim(claim, api_key="test-key")
