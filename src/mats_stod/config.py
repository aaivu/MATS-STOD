"""Typed settings loaded from YAML.

Nothing in the pipeline may read a magic constant: every threshold, path,
prompt version and model name arrives through `Settings` so that an experiment
condition is fully described by the YAML that produced it, and that YAML is
copied into the run directory.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from .schemas import EDGE_TYPES

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


class LangSettings(BaseModel):
    source: str = "si"
    target: str = "ta"
    names: dict[str, str] = Field(
        default_factory=lambda: {"si": "Sinhala", "ta": "Tamil", "en": "English"}
    )

    @property
    def direction(self) -> str:
        return f"{self.source}-{self.target}"

    @property
    def source_name(self) -> str:
        return self.names.get(self.source, self.source)

    @property
    def target_name(self) -> str:
        return self.names.get(self.target, self.target)

    def flipped(self) -> LangSettings:
        return LangSettings(source=self.target, target=self.source, names=self.names)


class LLMSettings(BaseModel):
    provider: str = "gemini"
    backend: str = "vertex"  # vertex | ai_studio
    model: str = "gemini-2.5-flash"
    temperature: float = 0.0
    max_output_tokens: int = 4096
    top_p: float | None = None
    timeout_s: float = 120.0
    max_retries: int = 3
    #: Gemini 2.5+ reasons before answering and charges those tokens against
    #: max_output_tokens. None leaves the model's default; 0 disables it.
    #: Call sites may override per call.
    thinking_budget: int | None = None
    openai_enable_thinking: bool | None = None
    cache_path: str = ".cache/llm_cache.sqlite"
    use_cache: bool = True
    # Vertex specifics; values normally come from the environment, these are
    # only fallbacks so a config can pin a project for reproducibility.
    project: str | None = None
    location: str = "us-central1"

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        values = handler(self)
        if self.openai_enable_thinking is None:
            # Keep checkpoints and saved configs compatible when the option is unset.
            values.pop("openai_enable_thinking", None)
        return values


class SentenceSplitSettings(BaseModel):
    terminators: list[str] = Field(default_factory=lambda: [".", "?", "!", "।", "॥", "…"])
    #: Tokens that end in a terminator but do not end a sentence.
    abbreviations: list[str] = Field(
        default_factory=lambda: [
            "කි.මී.",
            "අ.පො.ස.",
            "ව.ප.",
            "අංක.",
            "රු.",
            "எ.கா.",
            "கி.மீ.",
            "அ.பொ.த.",
            "எண்.",
            "ரூ.",
            "Dr.",
            "Mr.",
            "Mrs.",
            "Ms.",
            "No.",
            "Rs.",
            "etc.",
        ]
    )
    min_sentence_chars: int = 2
    #: A line break inside a block ends a sentence when the line is at
    #: most this long; longer lines are treated as hard wrapping.
    newline_break_max_chars: int = 120


class SegmentationSettings(BaseModel):
    input_unit: Literal["auto", "sentence", "blank_line"] = "auto"
    min_segment_chars: int = 40
    max_segment_chars: int = 1200
    #: GRAFT's max_discourse_length analogue: a hard cap that forces a
    #: boundary regardless of what the LLM answers, so one runaway "yes" chain
    #: cannot swallow a document.
    max_discourse_chars: int | None = Field(default=None, gt=0)
    merge_short_blocks: bool = True
    split_long_blocks: bool = True
    #: Segment types that are never grown across by the GRAFT segmenter.
    atomic_types: list[str] = Field(
        default_factory=lambda: ["heading", "list_item", "table_cell", "caption"]
    )
    sentences: SentenceSplitSettings = Field(default_factory=SentenceSplitSettings)
    prompt_version: str = "discourse/v1"
    boundary_tolerance_chars: int = 2
    #: Output cap for one yes/no decision. Small, but not so small that a
    #: model which prefixes its answer gets truncated.
    decision_max_tokens: int = 16
    #: 0 disables reasoning for the yes/no call. Without this a thinking model
    #: spends the whole output budget reasoning and returns nothing, which
    #: would silently turn every decision into a segment boundary. Raise it to
    #: study whether reasoning improves boundary quality.
    decision_thinking_budget: int | None = 0

    @property
    def effective_input_unit(self) -> Literal["sentence", "blank_line"]:
        return "blank_line" if self.input_unit == "blank_line" else "sentence"


class GraphSettings(BaseModel):
    edge_types: list[str] = Field(default_factory=lambda: list(EDGE_TYPES))
    max_parents: int = 0
    parent_selection: Literal["nearest_by_order"] = "nearest_by_order"
    #: GRAFT's edge agent is quadratic. This is the per-document ceiling on
    #: pairwise calls; exceeding it aborts rather than silently spending the
    #: token budget.
    max_pairwise_calls_per_doc: int = Field(default=4000, ge=0)
    #: null keeps GRAFT faithful (every earlier segment is a candidate).
    max_pair_distance: int | None = Field(default=None, ge=0)
    transitive_reduction: bool = False
    prompt_version: str = "edge/v1"
    #: GRAFT's edge agent answers in one word. The cap is a little larger so a
    #: model that replies "Yes." rather than "yes" is not truncated.
    decision_max_tokens: int = 16
    #: 0 disables reasoning for the yes/no call. Without this a thinking model
    #: spends the whole output budget reasoning and returns nothing, which
    #: would silently turn every pair into "not connected" and produce an
    #: edgeless graph that still looks like a successful run.
    decision_thinking_budget: int | None = 0

    @field_validator("edge_types")
    @classmethod
    def _known_types(cls, v: list[str]) -> list[str]:
        unknown = [t for t in v if t not in EDGE_TYPES]
        if unknown:
            raise ValueError(f"unknown edge types in config: {unknown}")
        return v


class ProtectSettings(BaseModel):
    """Patterns whose content must survive translation unchanged."""

    enabled: bool = True
    patterns: list[str] = Field(
        default_factory=lambda: [
            r"\d[\d,./-]*",  # numbers, dates, reference numbers
            r"[A-Z]{2,}(?:/[A-Z0-9]+)+",  # MOF/2023/145
        ]
    )
    check_digits: bool = True


class TranslationSettings(BaseModel):
    condition: Literal[
        "graft_baseline", "dag_raw_context", "single_llm_document", "independent_blocks",
        "connected_blocks", "connected_blocks_raw_context",
    ] = "graft_baseline"
    prompt_version: str = "translate/v1"
    domain_note: str = "Official government document. Formal register."
    #: Rough characters-per-token for Sinhala/Tamil used only for budgeting
    #: decisions, never for reported token counts.
    chars_per_token_estimate: float = Field(default=2.5, gt=0)
    #: Token budget for the context shown alongside a segment. The furthest
    #: (earliest-order) ancestor is dropped first until the rendered context
    #: fits.
    context_token_budget: int = Field(default=2000, ge=0)
    #: How many hops up the discourse graph's parent edges a segment's
    #: context reaches (DiscourseGraph.ancestors' max_depth).
    dag_context_depth: int = Field(default=2, ge=0)
    retry_on_parse_failure: int = 1
    #: Whole-document requests fail above this estimated input + output budget.
    request_token_limit: int = Field(default=32000, gt=0)
    protect: ProtectSettings = Field(default_factory=ProtectSettings)

    @property
    def keeps_blank_line_blocks(self) -> bool:
        return self.condition in {"independent_blocks", "connected_blocks",
                                  "connected_blocks_raw_context"}

    @property
    def uses_graph_memory(self) -> bool:
        return self.condition in {"graft_baseline", "connected_blocks"}

    @property
    def uses_raw_parent_context(self) -> bool:
        """M4: each block's context is the complete source text and generated translation
        of its direct parents (no memory extraction, no ancestors, no truncation)."""
        return self.condition == "connected_blocks_raw_context"

    @property
    def uses_direct_parent_context(self) -> bool:
        """Conditions that translate in reading order with direct-parent context only and
        share the GRAFT graph contract (all approved edges, no parent cap, no structural
        edges): structured memory (graft_baseline, connected_blocks) or raw text (M4)."""
        return self.uses_graph_memory or self.uses_raw_parent_context


class MemorySettings(BaseModel):
    prompt_version: str = "memory/v1"
    max_output_tokens: int = Field(default=4096, gt=0)
    #: Memory extraction is a bounded structured task. Disable Gemini's
    #: optional reasoning so it cannot consume the response budget before the
    #: JSON object is complete.
    thinking_budget: int | None = 0
    retry_on_parse_failure: int = Field(default=1, ge=0)
    # Operational estimate for complete input + reserved output, not truncation.
    request_token_limit: int = Field(default=32000, gt=0)


class TerminologySettings(BaseModel):
    enabled: bool = True
    method: Literal["llm_exact", "python_scan", "llm_lookup_form", "hybrid"] = "hybrid"
    glossary_path: str = "data/glossaries/imported.si-ta.json"
    prompt_version: str = "terminology_v1"
    max_output_tokens: int = Field(default=1024, gt=0)
    thinking_budget: int | None = 0
    retry_on_parse_failure: int = Field(default=1, ge=0)
    request_token_limit: int = Field(default=32000, gt=0)
    enforcement: Literal["preferred_with_inflection"] = "preferred_with_inflection"


class EvaluationSettings(BaseModel):
    primary_metric: str = "chrf++"
    chrf_enabled: bool = True
    bleu_enabled: bool = True
    #: sacrebleu has no Sinhala or Tamil word tokeniser; see DECISIONS.md.
    bleu_tokenize: str = "none"
    chrf_word_order: int = 2
    chrf_char_order: int = 6
    chrf_beta: int = 2
    bootstrap_resamples: int = 1000
    bootstrap_seed: int = 12345
    comet_enabled: bool = False
    comet_model: str = "Unbabel/wmt22-comet-da"
    comet_batch_size: int = Field(default=8, gt=0)
    comet_gpus: int = Field(default=0, ge=0)
    xcomet_enabled: bool = False
    xcomet_model: str = "myyycroft/XCOMET-lite"
    xcomet_batch_size: int = Field(default=8, gt=0)
    xcomet_gpus: int = Field(default=0, ge=0)  # 0 = CPU
    xcomet_lite_repo: str = "vendor/xCOMET-lite"
    llm_judge_enabled: bool = False
    llm_judge_prompt_version: Literal[
        "judge/v1_holistic",
        "judge/v2_rubric",
        "judge/v3_error_focused",
        "judge/v4_gemba_template_3",
        "judge/v6_gemba_template_6",
    ] = "judge/v1_holistic"
    llm_judge_max_output_tokens: int = Field(default=512, gt=0)
    llm_judge_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    @model_validator(mode="after")
    def validate_primary(self) -> EvaluationSettings:
        primary = {"chrf++": "chrf", "chrf": "chrf", "bleu": "bleu",
                   "comet": "comet", "xcomet": "xcomet",
                   "llm_judge": "llm_judge"}.get(self.primary_metric.lower())
        if primary is None:
            raise ValueError(
                "primary_metric must be chrf++, bleu, comet, xcomet or llm_judge"
            )
        enabled = [name for name in ("chrf", "bleu", "comet", "xcomet", "llm_judge")
                   if getattr(self, f"{name}_enabled")]
        if enabled and primary not in enabled:
            raise ValueError("primary_metric must be enabled (or disable all metrics)")
        return self

class PathSettings(BaseModel):
    parallel: str = "data/parallel"
    samples: str = "data/samples"
    gold_segmentation: str = "data/gold/segmentation"
    gold_edges: str = "data/gold/edges"
    gold_terminology: str = "data/gold/terminology"
    runs: str = "runs"
    split_file: str = "data/splits.json"


class RelationSettings(BaseModel):
    """How contextual relationships are identified: the LLM (GRAFT), LaBSE similarity,
    the BGE cross-encoder reranker, or zero-shot NLI."""

    method: Literal["llm", "labse", "bge_reranker", "nli", "labse_dcba", "sequential",
                    "lexical_tfidf", "semantic_labse", "semantic_bge_m3",
                    "semantic_bge_reranker"] = "llm"
    model_name: str = "sentence-transformers/LaBSE"
    embedding_dim: int = 768
    #: Merge threshold (LaBSE: cosine; reranker: sigmoid score; NLI: entailment prob.).
    threshold: float = Field(default=0.60, ge=-1.0, le=1.0)
    #: Edge threshold; None = same as `threshold`.
    edge_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    normalize_embeddings: bool = True
    #: Reranker: apply sigmoid to the raw logit (exactly once) before thresholding.
    normalize_scores: bool = True
    #: Reranker / NLI: half-precision weights on GPU.
    use_fp16: bool = True
    #: LaBSE: per text. Reranker / NLI: per input pair incl. special tokens.
    max_seq_length: int = Field(default=256, gt=8)
    batch_size: int = Field(default=32, ge=1)
    seed: int = 42
    #: None = CUDA when available, otherwise CPU.
    device: str | None = None
    #: NLI: fixed English hypotheses (the premise holds the original Sinhala/Tamil text).
    nli_merge_hypothesis: str = "The two text blocks form a contextually coherent unit."
    nli_edge_hypothesis: str = (
        "The earlier segment provides useful contextual information for "
        "accurately translating the later segment."
    )
    #: DCBA (LaBSE + document-level block self-attention): softmax temperature T.
    dcba_temperature: float = Field(default=0.20, gt=0.0)
    #: DCBA: contextual contribution alpha; the original embedding keeps 1 - alpha.
    dcba_alpha: float = Field(default=0.30, ge=0.0, le=1.0)
    #: Lexical TF-IDF (L1-L4): "word" (Unicode-aware tokens, (1,1)) or "char_wb".
    lexical_analyzer: Literal["word", "char_wb"] = "word"
    lexical_ngram_range: tuple[int, int] = (1, 1)
    #: Lexical edge i -> j (i < j) when cosine similarity > this value (strictly).
    lexical_threshold: float = Field(default=0.10, ge=0.0, le=1.0)
    #: Semantic (S1 semantic_labse, S2 semantic_bge_m3): edge i -> j (i < j) when
    #: cosine > this value (strictly). S3 semantic_bge_reranker: when the sigmoid of the
    #: cross-encoder logit (query = Sj, passage = Si) > this value (strictly).
    semantic_threshold: float = Field(default=0.60, ge=-1.0, le=1.0)
    #: Semantic: hub commit of model_name; None = resolve the current one at load and record it.
    semantic_model_revision: str | None = None
    #: Semantic: None = the loaded model's own effective max_seq_length (its truncation).
    semantic_max_seq_length: int | None = Field(default=None, gt=8)
    #: Semantic: inference precision of the bi-encoder weights.
    semantic_precision: Literal["float32", "float16"] = "float32"
    #: Semantic: SQLite embedding cache (None = in-memory only).
    semantic_cache_path: str | None = None
    #: DCBA: attention aggregation layers (only one is implemented).
    dcba_layers: int = Field(default=1, ge=1, le=1)
    #: DCBA: a block may not attend to itself.
    dcba_self_mask: bool = True


class Settings(BaseModel):
    """The whole configuration of one run."""

    run_name: str = "default"
    seed: int = 12345
    langs: LangSettings = Field(default_factory=LangSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    graph_llm: LLMSettings | None = None
    relation: RelationSettings = Field(default_factory=RelationSettings)
    segmentation: SegmentationSettings = Field(default_factory=SegmentationSettings)
    graph: GraphSettings = Field(default_factory=GraphSettings)
    translation: TranslationSettings = Field(default_factory=TranslationSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    terminology: TerminologySettings = Field(default_factory=TerminologySettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    paths: PathSettings = Field(default_factory=PathSettings)

    @model_validator(mode="before")                                         
    @classmethod                                                           
    def _graph_llm_inherits_llm(cls, data: Any) -> Any:                   
        """Fill graph_llm's unspecified fields from llm (provider, timeout, thinking, ...).""" 
        if isinstance(data, dict) and isinstance(data.get("graph_llm"), dict): 
            base = data.get("llm") or {}                                
            if isinstance(base, LLMSettings):                         
                base = base.model_dump()                                  
            data = {**data, "graph_llm": {**base, **data["graph_llm"]}}     
        return data                                                      

    
    @property
    def segmentation_input_unit(self) -> Literal["sentence", "blank_line"]:
        if self.translation.keeps_blank_line_blocks:
            return "blank_line"
        return self.segmentation.effective_input_unit

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=True, allow_unicode=True)


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config {path} must be a mapping")
    return data


def load_settings(
    config_path: str | Path | None = None,
    overlays: list[str | Path] | None = None,
    overrides: dict[str, Any] | None = None,
) -> Settings:
    """Load default.yaml, then experiment overlays, then explicit overrides.

    Later sources win. Overlays exist so an experiment condition is a small
    diff against the default rather than a copy that silently drifts.
    """
    base_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    data = _read_yaml(base_path)
    for overlay in overlays or []:
        data = _deep_merge(data, _read_yaml(Path(overlay)))
    if overrides:
        data = _deep_merge(data, overrides)
    return Settings.model_validate(data)
