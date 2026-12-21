"""The translation call.

One prompt template serves every strategy and both directions. The model is
asked for JSON with a single key so that a chatty preamble cannot end up in
the output, with one retry on a parse failure and a last-resort fallback that
records what happened rather than pretending it did not.
"""

from __future__ import annotations

import json
import time
import unicodedata
from typing import Any

from ..config import Settings
from ..io.text import estimate_tokens
from ..llm.base import LLMError, Message, ParseError, parse_json_response
from ..llm.client import CachedLLM
from ..ner.models import NerRecord
from ..prompts.registry import prompt_text, render
from ..schemas import Segment, TranslationRecord
from ..terminology.glossary import GlossaryStore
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

    def __init__(
        self, settings: Settings, llm: CachedLLM, glossary: GlossaryStore | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.glossary = glossary

    def build_prompt(
        self,
        source_text: str,
        context: ContextBlock,
        terminology: TerminologyRecord | None = None,
        ner: NerRecord | None = None,
    ) -> str:
        terminology_payload = terminology.prompt_payload() if terminology is not None else []
        ner_payload = ner.prompt_payload() if ner is not None else []
        version = self.settings.translation.prompt_version
        if ner_payload and "ner_block" not in prompt_text(version):
            raise ValueError(
                f"Prompt {version} has no ner_block slot, so detected entities would be "
                "silently dropped. Use translate/v1 or add the slot to this prompt."
            )
        return render(
            version,
            source_lang=self.settings.langs.source_name,
            target_lang=self.settings.langs.target_name,
            domain_note=self.settings.translation.domain_note,
            context_block=context.text,
            segment=source_text,
            linebreak_token=LINEBREAK_TOKEN,
            context_mode=("graft_baseline" if self.settings.translation.uses_graph_memory
                          else self.settings.translation.condition),
            terminology_block=(
                json.dumps(terminology_payload, ensure_ascii=False, sort_keys=True)
                if terminology_payload
                else ""
            ),
            ner_block=(
                json.dumps(ner_payload, ensure_ascii=False) if ner_payload else ""
            ),
        )

    def translate_segment(
        self,
        segment: Segment,
        context: ContextBlock,
        strategy_name: str,
        terminology: TerminologyRecord | None = None,
        ner: NerRecord | None = None,
    ) -> TranslationRecord:
        # Newlines inside the segment (paragraph breaks, letter-header lines,
        # list rows) survive as literal characters up to this point, but a
        # model asked to translate and return JSON has no reason to keep them
        # in place. Masking them as an opaque token round-trips them intact
        # instead of relying on the model's judgement.
        source = mask_linebreaks(segment.text)
        approved_pairs = terminology.prompt_payload() if terminology is not None else []
        with self.llm.audit_stage(
            "translation", doc_id=segment.doc_id, seg_id=segment.seg_id,
            context_seg_ids=list(context.seg_ids),
        ) as audit:
            prompt = self.build_prompt(source, context, terminology, ner)
            call_context: dict[str, Any] = {
                "doc_id": segment.doc_id, "seg_id": segment.seg_id,
                "prompt_version": self.settings.translation.prompt_version,
            }
            if self.llm.trace is not None:
                included_pairs = []
                if approved_pairs:
                    block = json.dumps(approved_pairs, ensure_ascii=False, sort_keys=True)
                    if block in prompt and prompt.count(block) > self.build_prompt(
                        source, context,
                    ).count(block):
                        included_pairs = approved_pairs
                call_context["glossary_pairs_in_prompt"] = included_pairs
                audit.update(approved_glossary_pairs=approved_pairs,
                             glossary_pairs_in_prompt=included_pairs)
                if terminology is not None:
                    call_context["glossary_sha256"] = terminology.glossary_hash
                    audit["glossary_sha256"] = terminology.glossary_hash
            started = time.perf_counter()
            text, tokens_in, tokens_out, cached, parse_flags = self._call_with_retry(
                prompt, call_context,
            )
            elapsed = time.perf_counter() - started
            text = unmask_linebreaks(text)

            flags = list(parse_flags)
            report = protect.check(segment.text, text, self.settings.translation.protect)
            flags.extend(report.flags)
            if self.llm.trace is not None:
                audit.update(flags=flags, target_term_evidence=self._target_term_evidence(
                    approved_pairs, text,
                ))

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
                "terminology_pairs": approved_pairs,
                "ner_entities": ner.prompt_payload() if ner is not None else [],
                "prompt": prompt,
            },
        )

    def _target_term_evidence(
        self, approved_pairs: list[dict[str, str]], target_text: str,
    ) -> list[dict[str, Any]]:
        normalized = unicodedata.normalize("NFC", target_text)
        evidence: list[dict[str, Any]] = []
        for pair in approved_pairs:
            entry = self.glossary.entries_by_id.get(pair["entry_id"]) if self.glossary else None
            aliases = entry.terms[self.settings.langs.target].aliases if entry else []
            forms = [(pair["target_preferred"], "preferred"), *(
                (alias, "alias") for alias in aliases
            )]
            matched = [
                {"form": form, "kind": kind}
                for form, kind in forms if unicodedata.normalize("NFC", form) in normalized
            ]
            evidence.append({
                "entry_id": pair["entry_id"], "source": pair["source"],
                "target_preferred": pair["target_preferred"], "matched_target_forms": matched,
            })
        return evidence

    def _call_with_retry(
        self, prompt: str, call_context: dict[str, Any],
    ) -> tuple[str, int, int, bool, list[str]]:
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
        condition = self.settings.translation.condition
        strict_segment = (self.settings.translation.uses_graph_memory
                          or condition == "independent_blocks")
        strict = strict_segment or condition == "single_llm_document"

        for attempt in range(attempts):
            body = prompt
            if attempt > 0:
                body = (
                    prompt
                    + '\n\nYour previous answer could not be parsed. Return only a JSON '
                    'object of the form {"translation": "..."}.'
                )
            if strict_segment:
                check_request_capacity(body, self.settings.llm.max_output_tokens, self.settings)
            elif condition == "single_llm_document":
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
                trace_context={**call_context, "attempt": attempt + 1},
                max_output_tokens=self.settings.llm.max_output_tokens,
                temperature=self.settings.llm.temperature,
            )
            tokens_in += response.tokens_in
            tokens_out += response.tokens_out
            cached = response.cached if attempt == 0 else cached and response.cached
            last_text = response.text
            if condition == "single_llm_document" and any(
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
