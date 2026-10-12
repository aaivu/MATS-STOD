"""The translation call.

One prompt template serves every strategy and both directions. The model is
asked for JSON with a single key so that a chatty preamble cannot end up in
the output, with one retry on a parse failure and a last-resort fallback that
records what happened rather than pretending it did not.
"""

from __future__ import annotations

import json
import time

from ..config import Settings
from ..io.text import estimate_tokens
from ..llm.base import LLMError, Message, ParseError, parse_json_response
from ..llm.client import CachedLLM
from ..prompts.registry import render
from ..schemas import Segment, TranslationRecord
from ..terminology.models import TerminologyRecord
from . import protect
from .context import ContextBlock
from .linebreaks import LINEBREAK_TOKEN, mask_linebreaks, unmask_linebreaks
from .memory import RequestCapacityError, check_request_capacity

#: Structured-output schema. Providers that support it are constrained; the
#: others still see the instruction in the prompt.
TRANSLATION_SCHEMA = {
    "type": "object",
    "properties": {"translation": {"type": "string"}},
    "required": ["translation"],
}


class Translator:
    """Translates one segment at a time under a given context."""

    def __init__(self, settings: Settings, llm: CachedLLM) -> None:
        self.settings = settings
        self.llm = llm

    def build_prompt(
        self,
        source_text: str,
        context: ContextBlock,
        terminology: TerminologyRecord | None = None,
    ) -> str:
        terminology_payload = terminology.prompt_payload() if terminology is not None else []
        prompt = render(
            self.settings.translation.prompt_version,
            source_lang=self.settings.langs.source_name,
            target_lang=self.settings.langs.target_name,
            domain_note=self.settings.translation.domain_note,
            context_block=("" if self.settings.translation.condition in {"fixed_context_translation_only", "fixed_context_e1"}
                           else context.text),
            segment=source_text,
            linebreak_token=LINEBREAK_TOKEN,
            context_mode=self.settings.translation.condition,
            terminology_block=(
                json.dumps(terminology_payload, ensure_ascii=False, sort_keys=True)
                if terminology_payload
                else ""
            ),
        )

        if self.settings.translation.condition in {"fixed_context_translation_only", "fixed_context_e1"}:
            prompt += (
                "\n\nFixed sentence context (source sentences only):\n"
                + context.text.partition("\n\nFollowing context:")[0]
                + "\n\nTarget sentence:\n" + source_text
                + "\n\nFollowing context:"
                + context.text.partition("\n\nFollowing context:")[2]
                + "\n\nTranslate ONLY the target sentence. Use the previous and following "
                "sentences only as context to understand meaning, references, pronouns, "
                "entities, and document-level consistency. Do not translate the previous "
                "or following context sentences. Do not add information from the context "
                "that is not present in the target sentence. Return only the target "
                'translation in the existing JSON object with key "translation".'
            )
        return prompt

    def translate_segment(
        self,
        segment: Segment,
        context: ContextBlock,
        strategy_name: str,
        terminology: TerminologyRecord | None = None,
    ) -> TranslationRecord:
        # Newlines inside the segment (paragraph breaks, letter-header lines,
        # list rows) survive as literal characters up to this point, but a
        # model asked to translate and return JSON has no reason to keep them
        # in place. Masking them as an opaque token round-trips them intact
        # instead of relying on the model's judgement.
        prompt = self.build_prompt(mask_linebreaks(segment.text), context, terminology)
        started = time.perf_counter()
        text, tokens_in, tokens_out, cached, parse_flags = self._call_with_retry(prompt)
        elapsed = time.perf_counter() - started
        text = unmask_linebreaks(text)

        flags = list(parse_flags)
        report = protect.check(segment.text, text, self.settings.translation.protect)
        flags.extend(report.flags)

        return TranslationRecord(
            seg_id=segment.seg_id,
            source_text=segment.text,
            target_text=text,
            context_strategy=strategy_name,
            context_seg_ids=list(context.seg_ids),
            model=self.llm.model,
            prompt_version=self.settings.translation.prompt_version,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cached=cached,
            latency_s=round(elapsed, 3),
            flags=flags,
            metadata={
                "context_truncated": context.truncated,
                "context_selected_seg_ids": context.selected_seg_ids,
                "context_dropped_seg_ids": context.dropped_seg_ids,
                "context_estimated_tokens_before": context.estimated_tokens_before,
                "context_estimated_tokens_after": context.estimated_tokens_after,
                "context_empty_reason": context.empty_reason,
                "terminology_entry_ids": (
                    list(dict.fromkeys(match.entry_id for match in terminology.matches))
                    if terminology is not None
                    else []
                ),
                "terminology_pairs": (
                    terminology.prompt_payload() if terminology is not None else []
                ),
                "prompt": prompt,
            },
        )

    def _call_with_retry(self, prompt: str) -> tuple[str, int, int, bool, list[str]]:
        """Call the model, retrying once on a parse failure.

        The retry appends a reminder rather than resending the same prompt,
        because an identical prompt would be served from the cache and produce
        the identical unparseable answer.
        """
        attempts = 1 + max(0, self.settings.translation.retry_on_parse_failure)
        flags: list[str] = []
        last_text = ""
        tokens_in = tokens_out = 0
        cached = False
        strict = self.settings.translation.condition in {"graft_baseline", "single_llm_document"}

        for attempt in range(attempts):
            body = prompt
            if attempt > 0:
                body = (
                    prompt
                    + '\n\nYour previous answer could not be parsed. Return only a JSON '
                    'object of the form {"translation": "..."}.'
                )
            if self.settings.translation.condition == "graft_baseline":
                check_request_capacity(body, self.settings.llm.max_output_tokens, self.settings)
            elif self.settings.translation.condition == "single_llm_document":
                estimated = estimate_tokens(
                    body, self.settings.translation.chars_per_token_estimate
                ) + self.settings.llm.max_output_tokens
                if estimated > self.settings.translation.request_token_limit:
                    raise RequestCapacityError(
                        f"Whole-document request estimate {estimated} exceeds "
                        "translation.request_token_limit="
                        f"{self.settings.translation.request_token_limit}. "
                        "No source text was truncated or split."
                    )
            response = self.llm.complete(
                [Message("user", body)],
                schema=TRANSLATION_SCHEMA,
                purpose="translation",
                max_output_tokens=self.settings.llm.max_output_tokens,
                temperature=self.settings.llm.temperature,
            )
            tokens_in += response.tokens_in
            tokens_out += response.tokens_out
            cached = response.cached if attempt == 0 else cached and response.cached
            last_text = response.text
            if self.settings.translation.condition == "single_llm_document" and any(
                marker in str(response.raw.get("finish_reason", "")).upper()
                for marker in ("MAX_TOKENS", "LENGTH")
            ):
                self.llm.discard_invalid(
                    [Message("user", body)], schema=TRANSLATION_SCHEMA,
                    max_output_tokens=self.settings.llm.max_output_tokens,
                    temperature=self.settings.llm.temperature,
                )
                raise LLMError(
                    "Whole-document translation reached the output token limit. "
                    "Increase llm.max_output_tokens and use a fresh --run-id."
                )
            try:
                value = parse_json_response(response.text, key="translation")
                if isinstance(value, str) and value.strip():
                    return value.strip(), tokens_in, tokens_out, cached, flags
                raise ParseError("translation value is empty")
            except ParseError as exc:
                flags.append(f"parse_failure_attempt_{attempt + 1}: {exc}")
                if strict:
                    self.llm.discard_invalid(
                        [Message("user", body)],
                        schema=TRANSLATION_SCHEMA,
                        max_output_tokens=self.settings.llm.max_output_tokens,
                        temperature=self.settings.llm.temperature,
                    )

        # Every attempt failed to produce JSON. Fall back to the raw text so
        # the pipeline continues and the failure is visible in the record,
        # rather than losing the document to an exception.
        flags.append("fell_back_to_raw_text")
        if strict:
            raise LLMError("Baseline translation failed JSON validation; refusing raw fallback.")
        return last_text.strip(), tokens_in, tokens_out, cached, flags
