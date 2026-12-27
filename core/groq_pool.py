"""
core/groq_pool.py — Groq API Key Rotation Pool with Performance Monitoring

Provides a fault-tolerant Groq client wrapper that automatically
rotates through multiple API keys when rate limits (429) or quota
errors are encountered.

Features:
  - Multi-key rotation with automatic failover
  - Exponential backoff with jitter for retryable errors
  - Per-call performance metrics (latency, tokens, model)
  - Modular provider interface for future LLM provider fallbacks

Usage:
    from core.groq_pool import get_groq_client

    client = get_groq_client()
    # Use client.chat.completions.create(...) as normal.

    # Or use the convenience wrapper:
    from core.groq_pool import groq_completion
    response = groq_completion(model=..., messages=[...], temperature=0.3)
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Optional

from groq import Groq

from core.config import get_settings

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════
#  PERFORMANCE METRICS
# ══════════════════════════════════════════════════════════════════════

@dataclass
class LLMCallMetrics:
    """Performance metrics for a single LLM API call."""
    model: str = ""
    latency_ms: float = 0.0
    time_to_first_token_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    retries: int = 0
    api_errors: list[str] = field(default_factory=list)
    success: bool = True


class MetricsCollector:
    """Collects and stores performance metrics across LLM calls."""

    def __init__(self, max_history: int = 100):
        self._history: list[LLMCallMetrics] = []
        self._max_history = max_history

    def record(self, metrics: LLMCallMetrics) -> None:
        self._history.append(metrics)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]

    @property
    def history(self) -> list[LLMCallMetrics]:
        return list(self._history)

    def get_summary(self) -> dict:
        """Return aggregate statistics over recent calls."""
        if not self._history:
            return {"total_calls": 0}

        latencies = [m.latency_ms for m in self._history if m.success]
        total_input = sum(m.input_tokens for m in self._history)
        total_output = sum(m.output_tokens for m in self._history)
        total_retries = sum(m.retries for m in self._history)
        failures = sum(1 for m in self._history if not m.success)

        return {
            "total_calls": len(self._history),
            "successful_calls": len(self._history) - failures,
            "failed_calls": failures,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0,
            "min_latency_ms": round(min(latencies), 1) if latencies else 0,
            "max_latency_ms": round(max(latencies), 1) if latencies else 0,
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_retries": total_retries,
        }


# Module-level metrics collector singleton
_metrics_collector: Optional[MetricsCollector] = None


def get_metrics_collector() -> MetricsCollector:
    """Return the singleton MetricsCollector."""
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()
    return _metrics_collector


# ══════════════════════════════════════════════════════════════════════
#  GROQ KEY POOL
# ══════════════════════════════════════════════════════════════════════

# Retryable HTTP status codes
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# Max retries before giving up
_MAX_RETRIES = 3

# Base delay for exponential backoff (seconds)
_BASE_DELAY = 1.0

# Max delay cap (seconds)
_MAX_DELAY = 30.0


class GroqKeyPool:
    """
    Manages a pool of Groq API keys and rotates through them
    when rate limits are hit.

    Keys are loaded from environment variables:
        GROQ_API_KEY   — Primary key (always required)
        GROQ_API_KEY_2 — Second key (optional)
        GROQ_API_KEY_3 — Third key (optional)
        GROQ_API_KEY_4 — Fourth key (optional)
        GROQ_API_KEY_5..8 — Extra backup keys (optional)
    """

    def __init__(self):
        settings = get_settings()
        self._keys: list[str] = []
        self._clients: dict[int, Groq] = {}
        self._current_index: int = 0
        self._fallback_model: str = settings.llm_fallback_model
        self._model_cooldown: dict[str, float] = {}  # model -> monotonic expiry on daily-quota 429

        # Collect all non-empty unique keys (preserving order)
        all_key_attrs = [
            settings.groq_api_key,
            settings.groq_api_key_2,
            settings.groq_api_key_3,
            settings.groq_api_key_4,
            settings.groq_api_key_5,
            settings.groq_api_key_6,
            settings.groq_api_key_7,
            settings.groq_api_key_8,
        ]

        seen_keys: set[str] = set()
        for key in all_key_attrs:
            clean = key.strip() if key else ""
            if clean and clean not in seen_keys:
                self._keys.append(clean)
                seen_keys.add(clean)

        if self._keys:
            masked = [k[:6] + "..." + k[-4:] for k in self._keys]
            logger.info(
                f"GroqKeyPool initialized with {len(self._keys)} key(s): "
                f"{', '.join(masked)}"
            )
        else:
            logger.warning("GroqKeyPool: No API keys configured!")

    @property
    def has_keys(self) -> bool:
        """Return True if at least one API key is available."""
        return len(self._keys) > 0

    @property
    def num_keys(self) -> int:
        return len(self._keys)

    def get_client(self) -> Optional[Groq]:
        """Return a Groq client for the current active key."""
        if not self._keys:
            return None

        idx = self._current_index
        if idx not in self._clients:
            self._clients[idx] = Groq(api_key=self._keys[idx])

        return self._clients[idx]

    def rotate(self) -> Optional[Groq]:
        """
        Switch to the next API key and return its client.

        Returns None if all keys have been exhausted (cycled back
        to the starting key).
        """
        if len(self._keys) <= 1:
            logger.warning("GroqKeyPool: Only 1 key available, cannot rotate.")
            return self.get_client()

        old_idx = self._current_index
        self._current_index = (self._current_index + 1) % len(self._keys)

        new_key = self._keys[self._current_index]
        masked = new_key[:6] + "..." + new_key[-4:]
        logger.info(
            f"GroqKeyPool: Rotated from key #{old_idx + 1} → "
            f"key #{self._current_index + 1} ({masked})"
        )

        if self._current_index not in self._clients:
            self._clients[self._current_index] = Groq(
                api_key=self._keys[self._current_index]
            )

        return self._clients[self._current_index]

    def completion(self, **kwargs) -> object:
        """
        Call chat.completions.create() with automatic key rotation,
        exponential backoff with jitter, and performance metrics.

        Handles:
          - Rate-limit errors (429)
          - Server errors (500, 502, 503, 504)
          - Request-too-large (413)
          - Authentication errors (401)
          - Timeout errors
          - Token-limit errors
          - Network failures

        Args:
            **kwargs: Arguments passed to Groq chat.completions.create()
                      (model, messages, temperature, max_tokens, etc.)

        Returns:
            The Groq ChatCompletion response.
        """
        if not self._keys:
            raise RuntimeError(
                "No Groq API keys configured. Set GROQ_API_KEY in .env"
            )

        metrics = LLMCallMetrics(model=kwargs.get("model", "unknown"))
        collector = get_metrics_collector()
        t0 = time.time()

        last_error = None
        total_attempts = 0
        requested_model = kwargs.get("model", "")

        # Build ordered model fallback chain: requested -> configured fallback -> compact OSS
        candidate_models: list[str] = []
        for m in (requested_model, self._fallback_model, "openai/gpt-oss-20b"):
            if m and m not in candidate_models:
                candidate_models.append(m)

        # Prefer models not currently in daily-quota cooldown
        now = time.time()
        active_models = [m for m in candidate_models if self._model_cooldown.get(m, 0) <= now]
        if not active_models:
            active_models = candidate_models

        for model_name in active_models:
            call_kwargs = dict(kwargs)
            call_kwargs["model"] = model_name
            metrics.model = model_name
            skip_model = False

            for key_round in range(len(self._keys)):
                for retry in range(_MAX_RETRIES):
                    total_attempts += 1
                    client = self.get_client()

                    try:
                        response = client.chat.completions.create(**call_kwargs)

                        # Guard against empty output from reasoning models (e.g. gpt-oss-*)
                        resp_content = (
                            getattr(response.choices[0].message, "content", None) or ""
                            if getattr(response, "choices", None) else ""
                        )
                        if not resp_content.strip() and model_name != active_models[-1]:
                            logger.warning(
                                f"GroqKeyPool: Empty content from '{model_name}'. Falling back to next model..."
                            )
                            skip_model = True
                            break

                        # Record success metrics
                        elapsed_ms = (time.time() - t0) * 1000
                        metrics.latency_ms = round(elapsed_ms, 1)
                        metrics.retries = total_attempts - 1

                        # Extract token usage if available
                        usage = getattr(response, "usage", None)
                        if usage:
                            metrics.input_tokens = getattr(usage, "prompt_tokens", 0) or 0
                            metrics.output_tokens = getattr(usage, "completion_tokens", 0) or 0
                            metrics.total_tokens = getattr(usage, "total_tokens", 0) or 0

                        metrics.success = True
                        collector.record(metrics)

                        if model_name != requested_model:
                            logger.info(
                                f"GroqKeyPool: Fell back from '{requested_model}' "
                                f"→ '{model_name}' ({elapsed_ms:.0f}ms)"
                            )
                        elif total_attempts > 1:
                            logger.info(
                                f"GroqKeyPool: Succeeded after {total_attempts} attempts "
                                f"({elapsed_ms:.0f}ms, {metrics.total_tokens} tokens)"
                            )

                        return response

                    except Exception as e:
                        error_msg = str(e)
                        status_code = getattr(e, "status_code", None)
                        last_error = e

                        # ── Non-retryable errors: raise immediately ───────
                        if status_code == 401:
                            metrics.success = False
                            metrics.api_errors.append(f"401: {error_msg[:100]}")
                            metrics.latency_ms = round((time.time() - t0) * 1000, 1)
                            collector.record(metrics)
                            raise

                        if status_code == 413:
                            metrics.success = False
                            metrics.api_errors.append(f"413: {error_msg[:100]}")
                            metrics.latency_ms = round((time.time() - t0) * 1000, 1)
                            collector.record(metrics)
                            raise

                        if "token" in error_msg.lower() and (
                            "limit" in error_msg.lower()
                            or "exceeded" in error_msg.lower()
                            or "too many" in error_msg.lower()
                        ) and "rate_limit" not in error_msg.lower() and "429" not in error_msg:
                            metrics.success = False
                            metrics.api_errors.append(f"Token limit: {error_msg[:100]}")
                            metrics.latency_ms = round((time.time() - t0) * 1000, 1)
                            collector.record(metrics)
                            raise

                        # ── Model unavailable / decommissioned → try next model ──
                        if status_code == 404 or "model_not_found" in error_msg.lower():
                            logger.warning(
                                f"GroqKeyPool: Model '{model_name}' unavailable. Trying fallback..."
                            )
                            self._model_cooldown[model_name] = time.time() + 3600
                            break

                        # ── Retryable errors ──────────────────────────────
                        is_rate_limit = (
                            status_code == 429
                            or "429" in error_msg
                            or "rate_limit" in error_msg.lower()
                            or "rate limit" in error_msg.lower()
                        )
                        is_daily_limit = is_rate_limit and (
                            "per day" in error_msg.lower()
                            or "rpd" in error_msg.lower()
                            or "tpd" in error_msg.lower()
                        )
                        is_server_error = status_code in _RETRYABLE_STATUS_CODES
                        is_timeout = (
                            "timeout" in error_msg.lower()
                            or "timed out" in error_msg.lower()
                            or "connect" in error_msg.lower()
                        )
                        is_network = (
                            "network" in error_msg.lower()
                            or "connection" in error_msg.lower()
                            or "socket" in error_msg.lower()
                        )

                        if is_rate_limit or is_server_error or is_timeout or is_network:
                            key_num = self._current_index + 1
                            metrics.api_errors.append(
                                f"Attempt {total_attempts} model={model_name} key#{key_num}: "
                                f"status={status_code} {error_msg[:80]}"
                            )

                            # Daily quota (RPD/TPD) won't clear via sleep — rotate immediately
                            # or skip to fallback model once all keys were tried.
                            if is_daily_limit:
                                if key_round < len(self._keys) - 1:
                                    logger.warning(
                                        f"GroqKeyPool: Daily limit on '{model_name}' key #{key_num}. Rotating..."
                                    )
                                    self.rotate()
                                    break
                                logger.warning(
                                    f"GroqKeyPool: Daily limit exhausted for '{model_name}' across all keys. "
                                    f"Cooling down 5 min and trying next fallback model..."
                                )
                                self._model_cooldown[model_name] = time.time() + 300
                                break

                            # Short-term rate limit → try rotating to another key first
                            if is_rate_limit and key_round < len(self._keys) - 1:
                                logger.warning(
                                    f"GroqKeyPool: Key #{key_num} rate-limited on '{model_name}' "
                                    f"(status={status_code}). Rotating..."
                                )
                                self.rotate()
                                break

                            # Exponential backoff with jitter
                            delay = min(
                                _BASE_DELAY * (2 ** retry) + random.uniform(0, 1),
                                _MAX_DELAY,
                            )
                            logger.warning(
                                f"GroqKeyPool: Retryable error on '{model_name}' key #{key_num} "
                                f"(status={status_code}, attempt {retry + 1}/"
                                f"{_MAX_RETRIES}). Backing off {delay:.1f}s..."
                            )
                            time.sleep(delay)
                            continue
                        else:
                            metrics.success = False
                            metrics.api_errors.append(f"Non-retryable: {error_msg[:100]}")
                            metrics.latency_ms = round((time.time() - t0) * 1000, 1)
                            collector.record(metrics)
                            raise
                else:
                    if key_round < len(self._keys) - 1:
                        logger.warning(
                            f"GroqKeyPool: All retries exhausted for key "
                            f"#{self._current_index + 1} on '{model_name}'. Rotating..."
                        )
                        self.rotate()
                    continue

                # If model was put on cooldown or returned empty content, move to next model immediately
                if skip_model or self._model_cooldown.get(model_name, 0) > time.time():
                    break

        # All models, keys, and retries exhausted
        metrics.success = False
        metrics.retries = total_attempts - 1
        metrics.latency_ms = round((time.time() - t0) * 1000, 1)
        collector.record(metrics)

        logger.error(
            f"GroqKeyPool: All {len(active_models)} model(s) × {len(self._keys)} key(s) "
            f"exhausted ({total_attempts} total attempts)."
        )
        raise last_error


# ── Module-level singleton ────────────────────────────────────────────

_pool: Optional[GroqKeyPool] = None


def get_groq_pool() -> GroqKeyPool:
    """Return the singleton GroqKeyPool instance."""
    global _pool
    if _pool is None:
        _pool = GroqKeyPool()
    return _pool


def get_groq_client() -> Optional[Groq]:
    """Convenience: get the current Groq client from the pool."""
    return get_groq_pool().get_client()


def groq_completion(**kwargs) -> object:
    """
    Convenience: run a chat completion with automatic key rotation.

    Usage:
        response = groq_completion(
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.3,
            max_tokens=1024,
        )
    """
    return get_groq_pool().completion(**kwargs)
