"""Parallel PDF discovery and Gemini-based, structure-preserving extraction."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import LLMSettings
from ..llm.base import parse_json_response
from ..llm.gemini import GeminiClient
from .parallel import DocPair, SkippedDocument, TranslationDiscovery

_LANGUAGE_SUFFIXES = {
    "si": {"si", "sinhala", "sin"},
    "ta": {"ta", "tamil", "tam"},
}
_SUPPORTED_BLOCK_TYPES = {
    "heading", "paragraph", "list_item", "table_cell", "caption", "other",
}


@dataclass(frozen=True)
class PdfPairPaths:
    doc_id: str
    files: dict[str, Path]


@dataclass
class PdfDiscovery:
    root: Path
    discovered_count: int
    pairs: list[PdfPairPaths]
    skipped: list[SkippedDocument]


@dataclass
class ExtractedPdf:
    text: str
    blocks: list[dict[str, Any]]
    model: str
    tokens_in: int
    tokens_out: int
    latency_s: float


def _document_and_language(stem: str) -> tuple[str, str] | None:
    match = re.fullmatch(
        r"(.+?)[_. -](sinhala|sin|si|tamil|tam|ta)",
        stem,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None

    name, suffix = match.groups()
    normalized = suffix.casefold()

    for language, aliases in _LANGUAGE_SUFFIXES.items():
        if normalized in aliases and name:
            return name, language

    return None

def discover_pdf_translation_inputs(
    root: str | Path,
    source_lang: str,
    target_lang: str,
    doc_ids: list[str] | None = None,
    max_docs: int | None = None,
) -> PdfDiscovery:
    """Find language-suffixed parallel PDFs, requiring both sides per document."""
    if (source_lang, target_lang) not in {("si", "ta"), ("ta", "si")}:
        raise ValueError("PDF translation supports si-ta or ta-si")
    if max_docs is not None and max_docs < 1:
        raise ValueError("max_docs must be at least 1")

    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"PDF input directory not found: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"PDF input path is not a directory: {root_path}")

    candidates: dict[str, dict[str, Path]] = {}
    skipped: list[SkippedDocument] = []
    invalid: set[str] = set()
    wanted = set(doc_ids) if doc_ids is not None else None
    for path in sorted(root_path.rglob("*")):
        if not path.is_file() or path.suffix.casefold() != ".pdf":
            continue
        parsed = _document_and_language(path.stem)
        if parsed is None:
            skipped.append(
                SkippedDocument(
                    path.stem, "PDF filename must end in _sinhala/_tamil or _si/_ta"
                )
            )
            continue
        name, language = parsed
        relative_parent = path.parent.relative_to(root_path)
        doc_id = "__".join((*relative_parent.parts, name)) if relative_parent.parts else name
        if wanted is not None and doc_id not in wanted:
            continue
        if doc_id in invalid:
            continue
        files = candidates.setdefault(doc_id, {})
        if language in files:
            skipped.append(
                SkippedDocument(doc_id, f"multiple {language} PDFs found for this document")
            )
            candidates.pop(doc_id, None)
            invalid.add(doc_id)
            continue
        files[language] = path

    pairs: list[PdfPairPaths] = []
    for doc_id, files in sorted(candidates.items()):
        missing = [lang for lang in (source_lang, target_lang) if lang not in files]
        if missing:
            skipped.append(
                SkippedDocument(
                    doc_id, f"missing parallel PDF for language(s): {', '.join(missing)}"
                )
            )
            continue
        pairs.append(PdfPairPaths(doc_id=doc_id, files=files))

    selected = pairs[:max_docs] if max_docs is not None else pairs
    return PdfDiscovery(
        root=root_path,
        discovered_count=len(candidates),
        pairs=selected,
        skipped=skipped,
    )


def extract_pdf(path: Path, settings: LLMSettings) -> ExtractedPdf:
    """Extract one PDF with the configured Gemini model and validate its layout."""
    client = GeminiClient(settings)
    response = client.extract_pdf(path.read_bytes())
    payload = parse_json_response(response.text)
    if not isinstance(payload, dict) or not isinstance(payload.get("pages"), list):
        raise ValueError(f"PDF extraction for {path} must return an object with a pages array")

    text_parts: list[str] = []
    text_length = 0
    blocks: list[dict[str, Any]] = []
    previous_page: int | None = None
    for page in payload["pages"]:
        if not isinstance(page, dict) or not isinstance(page.get("page_number"), int):
            raise ValueError(f"PDF extraction for {path} returned an invalid page")
        page_number = page["page_number"]
        page_blocks = page.get("blocks")
        if not isinstance(page_blocks, list):
            raise ValueError(
                f"PDF extraction for {path} returned invalid blocks on page {page_number}"
            )
        if previous_page is not None:
            text_parts.append("\n\f\n")
            text_length += 3
        previous_page = page_number
        for block in page_blocks:
            if not isinstance(block, dict):
                raise ValueError(f"PDF extraction for {path} returned an invalid block")
            block_type = block.get("type")
            block_text = block.get("text")
            if block_type not in _SUPPORTED_BLOCK_TYPES or not isinstance(block_text, str):
                raise ValueError(f"PDF extraction for {path} returned an invalid block")
            block_text = block_text.strip()
            if not block_text:
                continue
            if text_parts and (not text_parts[-1].endswith("\f\n")):
                text_parts.append("\n\n")
                text_length += 2
            start = text_length
            text_parts.append(block_text)
            end = start + len(block_text)
            text_length = end
            blocks.append({
                "block_id": f"{path.stem}-p{page_number:04d}-b{len(blocks):04d}",
                "type": block_type,
                "level": 0,
                "char_start": start,
                "char_end": end,
                "metadata": {"page_number": page_number},
            })

    raw_text = "".join(text_parts)
    if not raw_text.strip():
        raise ValueError(f"PDF extraction returned no text for {path}")
    for block in blocks:
        if block["char_start"] < 0 or block["char_end"] > len(raw_text):
            raise ValueError(f"PDF extraction returned invalid text spans for {path}")
    return ExtractedPdf(
        text=raw_text,
        blocks=blocks,
        model=response.model,
        tokens_in=response.tokens_in,
        tokens_out=response.tokens_out,
        latency_s=response.latency_s,
    )


def load_pdf_translation_inputs(
    discovery: PdfDiscovery,
    source_lang: str,
    target_lang: str,
    extracted_dir: str | Path,
    settings: LLMSettings,
    extractor: Callable[[Path, LLMSettings], ExtractedPdf] = extract_pdf,
) -> TranslationDiscovery:
    """Extract both PDFs to UTF-8 text, then adapt each pair to the TXT pipeline."""
    extracted_root = Path(extracted_dir)
    pairs: list[DocPair] = []
    for pdf_pair in discovery.pairs:
        source_path = pdf_pair.files[source_lang]
        reference_path = pdf_pair.files[target_lang]
        extracted: dict[str, ExtractedPdf] = {}
        for language, pdf_path in ((source_lang, source_path), (target_lang, reference_path)):
            result = extractor(pdf_path, settings)
            output_path = extracted_root / pdf_path.relative_to(discovery.root).with_suffix(".txt")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(result.text + "\n", encoding="utf-8")
            structure_path = output_path.with_suffix(".json")
            structure_path.write_text(
                json.dumps(
                    {
                        "pdf": str(pdf_path),
                        "language": language,
                        "model": result.model,
                        "tokens_in": result.tokens_in,
                        "tokens_out": result.tokens_out,
                        "blocks": result.blocks,
                    },
                    ensure_ascii=False,
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            extracted[language] = result

        pairs.append(
            DocPair(
                doc_id=pdf_pair.doc_id,
                source_lang=source_lang,
                target_lang=target_lang,
                source_text=extracted[source_lang].text,
                reference_text=extracted[target_lang].text,
                metadata={
                    "source_layout": extracted[source_lang].blocks,
                    "pdf_source": str(source_path),
                    "pdf_reference": str(reference_path),
                    "extractions": {
                        language: {
                            "pdf": str(pdf_path),
                            "text": str(
                                extracted_root
                                / pdf_path.relative_to(discovery.root).with_suffix(".txt")
                            ),
                            "structure": str(
                                extracted_root
                                / pdf_path.relative_to(discovery.root).with_suffix(".json")
                            ),
                            "model": extracted[language].model,
                            "tokens_in": extracted[language].tokens_in,
                            "tokens_out": extracted[language].tokens_out,
                            "latency_s": extracted[language].latency_s,
                        }
                        for language, pdf_path in (
                            (source_lang, source_path), (target_lang, reference_path)
                        )
                    },
                },
                source_path=source_path,
                reference_path=reference_path,
            )
        )

    return TranslationDiscovery(
        root=discovery.root,
        discovered_count=discovery.discovered_count,
        valid_count=len(discovery.pairs),
        pairs=pairs,
        skipped=discovery.skipped,
    )
