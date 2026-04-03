"""
core/llm_client.py
------------------
A thin, async-first HTTP wrapper around any OpenAI-compatible /v1/chat/completions
endpoint. Handles retries, timeouts, and structured response parsing.

Usage:
    client = LLMClient(endpoint_cfg)
    text = await client.complete(messages=[{"role": "user", "content": "Hello"}])
"""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

import httpx

from config.loader import ModelEndpointConfig

logger = logging.getLogger(__name__)


class LLMClientError(Exception):
    """Raised when an LLM API call fails after all retry attempts."""


class LLMClient:
    """
    Async HTTP client for any OpenAI-compatible chat completions endpoint.
    Uses httpx for async transport with configurable retry logic.
    """

    def __init__(self, config: ModelEndpointConfig, retry_attempts: int = 3, retry_delay: float = 2.0) -> None:
        self.config = config
        self.retry_attempts = retry_attempts
        self.retry_delay = retry_delay

    def _build_headers(self) -> Dict[str, str]:
        api_key = self.config.api_key
        if not api_key:
            raise LLMClientError(
                f"API key not set. Expected env var: {self.config.api_key_env}"
            )
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def _build_payload(
        self,
        messages: List[Dict[str, str]],
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
        }
        if extra:
            payload.update(extra)
        return payload

    async def complete(
        self,
        messages: List[Dict[str, str]],
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Send a chat completion request and return the assistant's text response.
        Retries up to self.retry_attempts times on transient errors.
        """
        # Ensure base_url ends with /v1 for OpenAI-compatible APIs
        base = self.config.base_url.rstrip('/')
        if not base.endswith('/v1'):
            base = f"{base}/v1"
        url = f"{base}/chat/completions"

        logger.info(f"Sending chat completion request to>>>> {url}")
        headers = self._build_headers()
        payload = self._build_payload(messages, extra)

        last_error: Optional[Exception] = None
        for attempt in range(1, self.retry_attempts + 1):
            try:
                async with httpx.AsyncClient(timeout=self.config.timeout_seconds) as client:
                    response = await client.post(url, headers=headers, json=payload)
                    response.raise_for_status()
                    data = response.json()
                    return data["choices"][0]["message"]["content"]

            except httpx.HTTPStatusError as exc:
                logger.warning(
                    "HTTP %s on attempt %d/%d: %s",
                    exc.response.status_code,
                    attempt,
                    self.retry_attempts,
                    exc.response.text[:200],
                )
                last_error = exc
                if exc.response.status_code in (400, 401, 403):
                    # Non-retryable client errors
                    break

            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                logger.warning(
                    "Network error on attempt %d/%d: %s",
                    attempt,
                    self.retry_attempts,
                    str(exc),
                )
                last_error = exc

            if attempt < self.retry_attempts:
                await asyncio.sleep(self.retry_delay * attempt)

        raise LLMClientError(
            f"LLM call to {url} failed after {self.retry_attempts} attempts"
        ) from last_error

    def complete_sync(
        self,
        messages: List[Dict[str, str]],
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Synchronous wrapper around complete() for non-async callers."""
        return asyncio.run(self.complete(messages, extra))
