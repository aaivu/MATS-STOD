"""PDF input pairing and text extraction structure."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from mats_stod.config import LLMSettings
from mats_stod.io import pdf
from mats_stod.llm.base import LLMResponse
from mats_stod.llm.gemini import GeminiClient


def test_gemini_pdf_call_sends_original_bytes_as_pdf_part():
    captured = {}

    class FakePart:
        @staticmethod
        def from_bytes(data, mime_type):
            captured["part"] = {"data": data, "mime_type": mime_type}
            return "pdf-part"

    class FakeModels:
        def generate_content(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                text='{"pages":[]}',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=3, candidates_token_count=4, thoughts_token_count=0
                ),
            )

    client = GeminiClient.__new__(GeminiClient)
    client.settings = LLMSettings(max_retries=1)
    client.model = "gemini-2.5-flash"
    client._types = SimpleNamespace(Part=FakePart)
    client._client = SimpleNamespace(models=FakeModels())
    client._config = lambda schema, params: "json-config"

    result = client.extract_pdf(b"original pdf bytes")

    assert captured["part"] == {
        "data": b"original pdf bytes",
        "mime_type": "application/pdf",
    }
    assert captured["contents"][1] == "pdf-part"
    assert captured["model"] == "gemini-2.5-flash"
    assert result.text == '{"pages":[]}'
    assert (result.tokens_in, result.tokens_out) == (3, 4)


def test_pdf_extraction_renders_page_breaks_and_layout_spans(tmp_path, monkeypatch):
    document = {
        "pages": [
            {"page_number": 1, "blocks": []},
            {
                "page_number": 2,
                "blocks": [
                    {"type": "heading", "text": "Annual report"},
                    {"type": "paragraph", "text": "First paragraph."},
                ],
            },
            {
                "page_number": 3,
                "blocks": [{"type": "table_cell", "text": "Budget: 100"}],
            },
            {"page_number": 4, "blocks": []},
        ]
    }

    class FakeGemini:
        def __init__(self, settings):
            pass

        def extract_pdf(self, data):
            assert data == b"pdf bytes"
            return LLMResponse(
                text=json.dumps(document),
                model="gemini-2.5-flash",
                tokens_in=25,
                tokens_out=13,
                latency_s=0.5,
            )

    monkeypatch.setattr(pdf, "GeminiClient", FakeGemini)
    path = tmp_path / "report_sinhala.pdf"
    path.write_bytes(b"pdf bytes")

    extracted = pdf.extract_pdf(path, LLMSettings())

    assert extracted.text == "\n\f\nAnnual report\n\nFirst paragraph.\n\f\nBudget: 100\n\f\n"
    assert [block["type"] for block in extracted.blocks] == [
        "heading", "paragraph", "table_cell",
    ]
    assert [
        extracted.text[block["char_start"]:block["char_end"]]
        for block in extracted.blocks
    ] == ["Annual report", "First paragraph.", "Budget: 100"]
    assert [block["metadata"]["page_number"] for block in extracted.blocks] == [2, 2, 3]
    assert extracted.tokens_in == 25 and extracted.tokens_out == 13


def test_parallel_pdf_input_extracts_by_direction_and_saves_both_txt_files(tmp_path):
    root = tmp_path / "pdfs"
    root.mkdir()
    sinhala_pdf = root / "test_Annual_sinhala.pdf"
    tamil_pdf = root / "test_Annual_tamil.pdf"
    sinhala_pdf.write_bytes(b"sinhala pdf")
    tamil_pdf.write_bytes(b"tamil pdf")
    extracted_dir = tmp_path / "extracted"

    def fake_extract(path: Path, settings: LLMSettings) -> pdf.ExtractedPdf:
        text = "සිංහල මූලාශ්‍රය." if path == sinhala_pdf else "தமிழ் குறிப்பு."
        return pdf.ExtractedPdf(
            text=text,
            blocks=[{
                "block_id": f"{path.stem}-b0000",
                "type": "paragraph",
                "level": 0,
                "char_start": 0,
                "char_end": len(text),
                "metadata": {"page_number": 1},
            }],
            model="fake",
            tokens_in=1,
            tokens_out=1,
            latency_s=0.0,
        )

    discovery = pdf.discover_pdf_translation_inputs(root, "ta", "si")
    result = pdf.load_pdf_translation_inputs(
        discovery, "ta", "si", extracted_dir, LLMSettings(), extractor=fake_extract
    )

    pair = result.pairs[0]
    assert pair.source_text == "தமிழ் குறிப்பு."
    assert pair.reference_text == "සිංහල මූලාශ්‍රය."
    assert pair.metadata["source_layout"][0]["char_end"] == len(pair.source_text)
    assert (extracted_dir / "test_Annual_sinhala.txt").read_text(
        encoding="utf-8"
    ).strip() == "සිංහල මූලාශ්‍රය."
    assert (extracted_dir / "test_Annual_tamil.txt").read_text(
        encoding="utf-8"
    ).strip() == "தமிழ் குறிப்பு."
    tamil_structure = json.loads(
        (extracted_dir / "test_Annual_tamil.json").read_text(encoding="utf-8")
    )
    assert tamil_structure["blocks"][0]["metadata"]["page_number"] == 1
