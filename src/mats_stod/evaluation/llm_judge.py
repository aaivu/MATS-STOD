"""LLM-as-judge scoring with interchangeable, versioned evaluation prompts."""

from __future__ import annotations

import math
from typing import Protocol

from pydantic import BaseModel, ConfigDict, field_validator

from ..config import EvaluationSettings
from ..llm.base import Message, parse_json_response
from ..llm.client import CachedLLM
from ..prompts.registry import render


class JudgeInput(Protocol):
    doc_id: str
    hypothesis: str
    reference: str | None
    source: str | None


GEMBA_PROMPTS = {
    "judge/v4_gemba_template_3",
    "judge/v6_gemba_template_6",
}


def score_range(prompt_version: str) -> tuple[int, int]:
    """Return the scale for the selected judge prompt."""
    return (0, 100) if prompt_version in GEMBA_PROMPTS else (1, 5)


def requires_reference(prompt_version: str) -> bool:
    """Whether this prompt compares the hypothesis with a human reference."""
    return prompt_version in GEMBA_PROMPTS


def _response_schema(prompt_version: str) -> dict[str, object]:
    low, high = score_range(prompt_version)
    if prompt_version in GEMBA_PROMPTS:
        score_schema = {"type": "number", "minimum": low, "maximum": high}
        required = ["score"]
        properties = {"score": score_schema}
    else:
        score_schema = {"type": "integer", "minimum": low, "maximum": high}
        required = ["score", "rationale"]
        properties = {"score": score_schema, "rationale": {"type": "string"}}
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


class JudgeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    score: int | float
    rationale: str = ""

    @field_validator("rationale")
    @classmethod
    def rationale_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            return ""
        return value


class JudgeAssessment(BaseModel):
    score: int | float
    rationale: str
    model: str
    prompt_version: str


def judge_document(
    document: JudgeInput,
    settings: EvaluationSettings,
    llm: CachedLLM,
    source_lang: str,
    target_lang: str,
) -> JudgeAssessment:
    """Score one source/hypothesis pair; a reference, when present, is advisory."""
    with llm.audit_stage("llm_judge", doc_id=document.doc_id) as audit:
        if document.source is None:
            raise ValueError(f"missing source text for {document.doc_id!r}")
        prompt = render(
            settings.llm_judge_prompt_version,
            source_lang=source_lang,
            target_lang=target_lang,
            source_seg=document.source,
            reference_seg=document.reference or "",
            target_seg=document.hypothesis,
            source=document.source,
            hypothesis=document.hypothesis,
            reference=document.reference,
        )
        low, high = score_range(settings.llm_judge_prompt_version)
        response = llm.complete(
            [Message("user", prompt)],
            schema=_response_schema(settings.llm_judge_prompt_version),
            purpose="llm_judge",
            trace_context={"doc_id": document.doc_id,
                           "prompt_version": settings.llm_judge_prompt_version, "attempt": 1},
            temperature=settings.llm_judge_temperature,
            max_output_tokens=settings.llm_judge_max_output_tokens,
            thinking_budget=0,
        )
        parsed = JudgeResponse.model_validate(parse_json_response(response.text))
        if (
            not math.isfinite(parsed.score)
            or not low <= parsed.score <= high
            or (
                settings.llm_judge_prompt_version not in GEMBA_PROMPTS
                and not isinstance(parsed.score, int)
            )
            or (settings.llm_judge_prompt_version not in GEMBA_PROMPTS and not parsed.rationale)
        ):
            score_type = ("a number" if settings.llm_judge_prompt_version in GEMBA_PROMPTS
                          else "an integer")
            raise ValueError(f"judge score must be {score_type} from {low} to {high}")
        audit.update(score=parsed.score)
        return JudgeAssessment(
            score=parsed.score,
            rationale=parsed.rationale,
            model=response.model or llm.model,
            prompt_version=settings.llm_judge_prompt_version,
        )
