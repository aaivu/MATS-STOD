"""Strict blank-line segmentation preserves source spans without model calls."""

import pytest

from mats_stod.io.parallel import load_source_file
from mats_stod.llm.factory import build_llm
from mats_stod.llm.fake import FakeLLM
from mats_stod.pipelines.segment_pipeline import segment_document


@pytest.mark.parametrize("sections", [
    ["ශ්‍රී ලංකාව\nකාර්යාලය"],
    ["ශ්‍රී ලංකාව\nකාර්යාලය", "විෂය", "1. අයදුම්පත\n2. වාර්තාව"],
])
def test_strict_blank_lines_preserve_sinhala_and_normalized_offsets(settings, tmp_path, sections):
    source = tmp_path / "Official Sinhala letter.txt"
    gap = "\n\t \n\n"
    original = "\n\n" + gap.join(sections) + "\n\n"
    source.write_bytes(original.replace("\n", "\r\n").encode("utf-8"))
    pair = load_source_file(source, "si", "ta")
    settings.segmentation.mode = "blank_line"
    scripted = FakeLLM()
    result = segment_document(pair, settings, build_llm(settings, provider=scripted))

    assert pair.source_text == original
    assert [segment.text for segment in result.segments] == sections
    assert [segment.order for segment in result.segments] == list(range(len(sections)))
    for segment, block in zip(result.segments, result.document.blocks, strict=True):
        assert segment.block_ids == [block.block_id]
        assert original[segment.char_start:segment.char_end] == segment.text
    assert "\u200d" in result.segments[0].text
    assert result.stats["n_input_units"] == result.stats["n_segments"] == len(sections)
    assert result.stats["llm_calls"] == scripted.call_count == 0
