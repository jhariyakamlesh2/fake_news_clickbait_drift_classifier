"""Shared Gemini transport with bounded caching, throttling, and retries."""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
import os
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODEL = "gemini-helium"
API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{MODEL}:generateContent"
)
REQUEST_TIMEOUT_SECONDS = 20
MIN_REQUEST_INTERVAL_SECONDS = 1.0
MAX_RETRIES = 2
BACKOFF_BASE_SECONDS = 0.5
MAX_BACKOFF_SECONDS = 8.0
MAX_CACHE_ENTRIES = 128


class GeminiAPIError(RuntimeError):
    """A sanitized Gemini transport or response failure."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


@dataclass(frozen=True)
class GeminiResponse:
    data: dict
    fetched_at: datetime
    cache_hit: bool


@dataclass(frozen=True)
class _CacheEntry:
    data: dict
    fetched_at: datetime
    stored_at: float


_RESPONSE_CACHE: OrderedDict[str, _CacheEntry] = OrderedDict()
_CACHE_LOCK = threading.Lock()
_REQUEST_LOCK = threading.Lock()
_LAST_REQUEST_AT = 0.0


def _cache_key(api_key: str, request_body: dict) -> str:
    serialized = json.dumps(
        request_body,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(api_key.encode("utf-8"))
    digest.update(serialized)
    return digest.hexdigest()


def _get_cached_response(cache_key: str, ttl_seconds: float) -> GeminiResponse | None:
    if ttl_seconds <= 0:
        return None
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _RESPONSE_CACHE.get(cache_key)
        if entry is None:
            return None
        if now - entry.stored_at >= ttl_seconds:
            del _RESPONSE_CACHE[cache_key]
            return None
        _RESPONSE_CACHE.move_to_end(cache_key)
        return GeminiResponse(deepcopy(entry.data), entry.fetched_at, True)


def _store_response(cache_key: str, data: dict, fetched_at: datetime) -> None:
    with _CACHE_LOCK:
        _RESPONSE_CACHE[cache_key] = _CacheEntry(
            data=deepcopy(data),
            fetched_at=fetched_at,
            stored_at=time.monotonic(),
        )
        _RESPONSE_CACHE.move_to_end(cache_key)
        while len(_RESPONSE_CACHE) > MAX_CACHE_ENTRIES:
            _RESPONSE_CACHE.popitem(last=False)


def clear_response_cache() -> None:
    """Clear the in-memory response cache."""
    with _CACHE_LOCK:
        _RESPONSE_CACHE.clear()


def _throttle_request() -> None:
    global _LAST_REQUEST_AT
    with _REQUEST_LOCK:
        delay = MIN_REQUEST_INTERVAL_SECONDS - (time.monotonic() - _LAST_REQUEST_AT)
        if delay > 0:
            time.sleep(delay)
        _LAST_REQUEST_AT = time.monotonic()


def _error_details(body: bytes) -> tuple[str, str]:
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "The provider returned an unreadable error.", ""
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return "No additional details.", ""
    message = error.get("message")
    status = error.get("status")
    return (
        message[:300] if isinstance(message, str) else "No additional details.",
        status.lower() if isinstance(status, str) else "",
    )


def _is_retryable_http(status_code: int) -> bool:
    return status_code in (500, 502, 503, 504)


def _retry_after_seconds(headers) -> float | None:
    if not headers:
        return None
    retry_after = next(
        (
            value
            for name, value in headers.items()
            if name.lower() == "retry-after"
        ),
        None,
    )
    if retry_after is None:
        return None
    try:
        seconds = float(retry_after)
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(retry_after)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(
                0.0,
                (retry_at - datetime.now(timezone.utc)).total_seconds(),
            )
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


def _retry_delay(headers, attempt: int) -> float | None:
    delay = BACKOFF_BASE_SECONDS * (2 ** attempt)
    server_delay = _retry_after_seconds(headers)
    if server_delay is not None:
        if server_delay > MAX_BACKOFF_SECONDS:
            return None
        delay = max(delay, server_delay)
    return min(delay, MAX_BACKOFF_SECONDS)


def _wait_before_retry(attempt: int) -> None:
    time.sleep(min(BACKOFF_BASE_SECONDS * (2 ** attempt), MAX_BACKOFF_SECONDS))


def generate_content(
    prompt: str,
    *,
    api_key: str | None = None,
    tools: list[dict] | None = None,
    cache_ttl_seconds: float = 0,
) -> GeminiResponse:
    """Call Gemini, retry transient failures, and optionally cache successes."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Gemini prompt must not be empty.")
    if cache_ttl_seconds < 0:
        raise ValueError("cache_ttl_seconds must be non-negative.")

    key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        raise GeminiAPIError(
            "Gemini is not configured. Add GEMINI_API_KEY to Streamlit secrets "
            "or the environment."
        )

    request_body = {"contents": [{"parts": [{"text": prompt}]}]}
    if tools:
        request_body["tools"] = tools
    cache_key = _cache_key(key, request_body)
    cached = _get_cached_response(cache_key, cache_ttl_seconds)
    if cached is not None:
        return cached

    try:
        encoded_body = json.dumps(request_body).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Gemini request could not be encoded.") from exc
    request = Request(
        API_URL,
        data=encoded_body,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": key,
        },
        method="POST",
    )

    for attempt in range(MAX_RETRIES + 1):
        _throttle_request()
        try:
            with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                response_body = response.read()
        except HTTPError as exc:
            body = exc.read()
            message, _ = _error_details(body)
            if exc.code == 429:
                retry_after_seconds = _retry_after_seconds(exc.headers)
                error_message = (
                    "Gemini quota exceeded or the rate limit was reached "
                    "(HTTP 429)."
                )
                if retry_after_seconds is not None:
                    error_message += (
                        " Retry after at least "
                        f"{math.ceil(retry_after_seconds)} seconds."
                    )
                raise GeminiAPIError(
                    error_message,
                    status_code=exc.code,
                    retry_after_seconds=retry_after_seconds,
                ) from exc
            if _is_retryable_http(exc.code) and attempt < MAX_RETRIES:
                delay = _retry_delay(exc.headers, attempt)
                if delay is not None:
                    time.sleep(delay)
                    continue
            raise GeminiAPIError(
                f"Gemini API rejected the request (HTTP {exc.code}): {message}",
                status_code=exc.code,
            ) from exc
        except TimeoutError as exc:
            if attempt < MAX_RETRIES:
                _wait_before_retry(attempt)
                continue
            raise GeminiAPIError("The Gemini API request timed out.") from exc
        except URLError as exc:
            reason = exc.reason
            if isinstance(reason, TimeoutError) and attempt < MAX_RETRIES:
                _wait_before_retry(attempt)
                continue
            raise GeminiAPIError(f"Could not reach the Gemini API: {reason}") from exc
        except OSError as exc:
            raise GeminiAPIError(
                f"Could not complete the Gemini API request: {exc}"
            ) from exc

        try:
            response_data = json.loads(response_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GeminiAPIError("Gemini returned an unreadable response.") from exc
        if not isinstance(response_data, dict):
            raise GeminiAPIError("Gemini returned an unexpected response format.")

        fetched_at = datetime.now(timezone.utc)
        if cache_ttl_seconds > 0:
            _store_response(cache_key, response_data, fetched_at)
        return GeminiResponse(response_data, fetched_at, False)

    raise GeminiAPIError("The Gemini API request could not be completed.")
