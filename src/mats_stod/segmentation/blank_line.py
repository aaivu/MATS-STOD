"""Use each nonempty blank-line block as a single translation segment."""

from __future__ import annotations

from ..parsing.plaintext import PlainTextParser
from ..schemas import Document
from .base import SegmentationResult, Segmenter, make_segment, segment_length_stats


class BlankLineSegmenter(Segmenter):
    name = "blank_line"

    def segment(self, document: Document) -> SegmentationResult:
        if not document.blocks:
            document = PlainTextParser().parse(
                document.raw_text, document.doc_id, document.source_lang,
            )
        segments = [
            make_segment(
                document, order, block.char_start, block.char_end, [block.block_id],
                seg_type=block.type, metadata={"segmenter": self.name, "n_sections": 1},
            )
            for order, block in enumerate(document.blocks)
        ]
        return SegmentationResult(segments, {
            **segment_length_stats(segments),
            "segmenter": self.name,
            "input_unit": "blank_line",
            "n_input_units": len(document.blocks),
            "llm_calls": 0,
            "llm_cache_hits": 0,
            "layout_detected": bool(document.metadata.get("layout_detected")),
        })
