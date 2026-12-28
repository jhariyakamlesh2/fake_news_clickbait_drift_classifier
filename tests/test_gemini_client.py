from io import BytesIO
import json
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

from src import gemini_client
from src.gemini_client import GeminiAPIError, clear_response_cache, generate_content


def _response():
    return BytesIO(
        json.dumps({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}).encode()
    )


def _http_error(status, message, headers=None):
    body = json.dumps({"error": {"message": message}}).encode()
    return HTTPError(
        gemini_client.API_URL,
        status,
        "API error",
        headers or {},
        BytesIO(body),
    )


@pytest.fixture(autouse=True)
def reset_cache():
    clear_response_cache()
    yield
    clear_response_cache()


def test_generate_content_caches_successful_responses():
    with (
        patch("src.gemini_client.urlopen", return_value=_response()) as request,
        patch("src.gemini_client._throttle_request"),
    ):
        first = generate_content("Explain this output.", api_key="test-key", cache_ttl_seconds=60)
        second = generate_content("Explain this output.", api_key="test-key", cache_ttl_seconds=60)

    assert request.call_count == 1
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert second.data["candidates"][0]["content"]["parts"][0]["text"] == "ok"


@pytest.mark.parametrize(
    "error",
    [
        _http_error(401, "invalid key"),
        _http_error(403, "permission denied"),
        _http_error(429, "You exceeded your quota"),
    ],
)
def test_nontransient_http_failures_are_not_retried(error):
    with (
        patch("src.gemini_client.urlopen", side_effect=error) as request,
        patch("src.gemini_client._throttle_request"),
        patch("src.gemini_client.time.sleep") as sleep,
    ):
        with pytest.raises(GeminiAPIError):
            generate_content("A prompt", api_key="test-key")

    assert request.call_count == 1
    sleep.assert_not_called()


def test_server_failure_uses_exponential_backoff_and_recovers():
    with (
        patch(
            "src.gemini_client.urlopen",
            side_effect=[
                _http_error(500, "temporary failure"),
                _http_error(500, "still failing"),
                _response(),
            ],
        ) as request,
        patch("src.gemini_client._throttle_request"),
        patch("src.gemini_client.time.sleep") as sleep,
    ):
        result = generate_content("A prompt", api_key="test-key")

    assert result.data["candidates"]
    assert request.call_count == 3
    assert [call.args[0] for call in sleep.call_args_list] == [0.5, 1.0]


def test_rate_limit_is_not_retried_and_reports_retry_after():
    with (
        patch(
            "src.gemini_client.urlopen",
            side_effect=_http_error(
                429,
                "You exceeded your quota.",
                {"Retry-After": "2"},
            ),
        ) as request,
        patch("src.gemini_client._throttle_request"),
        patch("src.gemini_client.time.sleep") as sleep,
    ):
        with pytest.raises(GeminiAPIError, match="quota exceeded") as error:
            generate_content("A prompt", api_key="test-key")

    assert error.value.status_code == 429
    assert error.value.retry_after_seconds == 2
    assert "retry after at least 2 seconds" in str(error.value).lower()
    request.assert_called_once()
    sleep.assert_not_called()


def test_server_retry_after_is_honored_for_retryable_server_failure():
    with (
        patch(
            "src.gemini_client.urlopen",
            side_effect=[
                _http_error(503, "temporary failure", {"Retry-After": "2"}),
                _response(),
            ],
        ) as request,
        patch("src.gemini_client._throttle_request"),
        patch("src.gemini_client.time.sleep") as sleep,
    ):
        result = generate_content("A prompt", api_key="test-key")

    assert result.data["candidates"]
    assert request.call_count == 2
    sleep.assert_called_once_with(2.0)


def test_rate_limit_failures_are_not_cached():
    with (
        patch(
            "src.gemini_client.urlopen",
            side_effect=[
                _http_error(429, "quota exceeded"),
                _response(),
            ],
        ) as request,
        patch("src.gemini_client._throttle_request"),
    ):
        with pytest.raises(GeminiAPIError):
            generate_content("A prompt", api_key="test-key", cache_ttl_seconds=60)
        result = generate_content(
            "A prompt", api_key="test-key", cache_ttl_seconds=60
        )

    assert result.cache_hit is False
    assert request.call_count == 2


def test_timeouts_retry_with_backoff_then_return_a_clean_error():
    with (
        patch(
            "src.gemini_client.urlopen",
            side_effect=TimeoutError("timeout"),
        ) as request,
        patch("src.gemini_client._throttle_request"),
        patch("src.gemini_client.time.sleep"),
    ):
        with pytest.raises(GeminiAPIError, match="timed out"):
            generate_content("A prompt", api_key="test-key")

    assert request.call_count == gemini_client.MAX_RETRIES + 1


def test_request_throttle_waits_between_calls(monkeypatch):
    monkeypatch.setattr(
        gemini_client,
        "_LAST_REQUEST_AT",
        gemini_client.time.monotonic(),
    )
    with patch("src.gemini_client.time.sleep") as sleep:
        gemini_client._throttle_request()
    sleep.assert_called_once()


def test_missing_key_is_a_clean_api_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(GeminiAPIError, match="GEMINI_API_KEY"):
        generate_content("A prompt", api_key="")
