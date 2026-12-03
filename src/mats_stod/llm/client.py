"""The client every pipeline actually uses.

`CachedLLM` wraps a provider with the disk cache, the call ledger and a
dry-run mode. Pipelines hold one of these and never see a provider directly,
which is what keeps the budget controls in a single place.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any

from .base import LLMClient, LLMResponse, Message
from .cache import LLMCache, cache_key
from .ledger import CallLedger

if TYPE_CHECKING:
    from ..io.workflow_trace import WorkflowTrace


class DryRunExhausted(RuntimeError):
    """A dry run reached a call that is not cached.

    Raised rather than returning a fake answer, because a dry run that
    silently invents responses would produce a report that looks real.
    """


class CachedLLM:
    """Caching, accounting wrapper around any `LLMClient`."""

    def __init__(
        self,
        provider: LLMClient,
        cache: LLMCache | None,
        ledger: CallLedger,
        dry_run: bool = False,
    ) -> None:
        self.provider = provider
        self.cache = cache
        self.ledger = ledger
        self.dry_run = dry_run
        self.trace: WorkflowTrace | None = None
        #: Calls a dry run would have had to make.
        self.dry_run_misses = 0

    @property
    def model(self) -> str:
        return self.provider.model

    def with_provider(self, provider: LLMClient) -> CachedLLM:                  # NEW
        """A client for another model that shares this one's cache, ledger and  # NEW
        trace, so its calls are cached, counted and traced in the same run."""  # NEW
        other = CachedLLM(provider, self.cache, self.ledger, dry_run=self.dry_run)  # NEW
        other.trace = self.trace                                                # NEW
        return other  

    def audit_stage(self, name: str, **context: Any) -> AbstractContextManager[dict[str, Any]]:
        if self.trace is None:
            return nullcontext({})
        return self.trace.stage(name, **context)

    def complete(
        self,
        messages: list[Message],
        schema: dict[str, Any] | None = None,
        purpose: str = "generic",
        *,
        trace_context: dict[str, Any] | None = None,
        **params: Any,
    ) -> LLMResponse:
        params = {**self.provider.request_defaults(), **params}
        trace = self.trace
        call_id = None
        if trace is not None:
            call_id = trace.start_call(
                purpose=purpose, provider=self.provider.provider, model=self.model,
                messages=[message.as_dict() for message in messages],
                response_schema=schema, request_parameters=params, **(trace_context or {}),
            )
        self.ledger.request_purposes.append(purpose)
        status = "cache_error"
        provider_invoked = False
        response: LLMResponse | None = None
        error: BaseException | None = None
        try:
            key = cache_key(self.provider.provider, self.provider.model, messages, schema, params)
            if self.cache is not None:
                response = self.cache.get(key)
                if response is not None:
                    status = "cache_hit"
                    self.ledger.record(
                        purpose, response.model or self.model,
                        response.tokens_in, response.tokens_out, cached=True,
                    )
                    return response

            if self.dry_run:
                status = "dry_run_miss"
                self.dry_run_misses += 1
                raise DryRunExhausted(
                    f"dry run: {purpose} call is not cached "
                    f"(model={self.model}, misses so far={self.dry_run_misses})"
                )

            started = time.perf_counter()
            self.ledger.provider_purposes.append(purpose)
            status = "provider_error"
            provider_invoked = True
            response = self.provider.complete(messages, schema=schema, **params)
            response.latency_s = time.perf_counter() - started
            response.cached = False

            if self.cache is not None:
                status = "cache_error"
                self.cache.put(key, self.provider.provider, self.model, response)
            self.ledger.record(
                purpose, response.model or self.model, response.tokens_in, response.tokens_out,
                cached=False, latency_s=response.latency_s,
            )
            status = "provider_response"
            return response
        except BaseException as exc:
            error = exc
            if isinstance(exc, KeyboardInterrupt):
                status = "interrupted"
            raise
        finally:
            if trace is not None and call_id is not None:
                outcome = {}
                if response is not None:
                    outcome.update(response_model=response.model or self.model,
                                   tokens_in=response.tokens_in, tokens_out=response.tokens_out,
                                   latency_s=response.latency_s)
                try:
                    trace.finish_call(call_id, status, provider_invoked=provider_invoked,
                                      error_type=type(error).__name__ if error else None,
                                      **outcome)
                except (OSError, sqlite3.Error) as trace_error:
                    if error is None:
                        raise
                    error.add_note(f"Could not record workflow request outcome: {trace_error}")

    def is_cached(
        self,
        messages: list[Message],
        schema: dict[str, Any] | None = None,
        **params: Any,
    ) -> bool:
        """Whether this exact call would be free.

        Used by dry runs to count and price the work without making it.
        """
        if self.cache is None:
            return False
        params = {**self.provider.request_defaults(), **params}
        key = cache_key(self.provider.provider, self.provider.model, messages, schema, params)
        return self.cache.get(key) is not None

    def discard_invalid(
        self, messages: list[Message], schema: dict[str, Any] | None = None, **params: Any,
    ) -> None:
        """Do not let a schema-invalid cached response prevent checkpoint recovery."""
        if self.cache is not None:
            params = {**self.provider.request_defaults(), **params}
            self.cache.discard(cache_key(
                self.provider.provider, self.provider.model, messages, schema, params,
            ))
