"""Experiment M4: sequential DAG + raw bilingual context (connected_blocks_raw_context).

M4 is L0 with one change: block Bi is shown the complete source text of B(i-1) and the
translation this run generated for it, instead of B(i-1)'s structured memory. These
tests run the real pipeline (segmentation, sequential DAG, LangGraph execution,
checkpoints, prompt rendering) with a scripted model, and check that L0 is unchanged.
"""

import json
import re

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from mats_stod.config import load_settings
from mats_stod.io.parallel import DocPair
from mats_stod.llm.base import LLMError, Message
from mats_stod.llm.factory import build_llm
from mats_stod.llm.fake import FakeLLM
from mats_stod.pipelines import dag_translate
from mats_stod.pipelines.graph_pipeline import build_document_graph
from mats_stod.translation.memory import RequestCapacityError

L0 = "configs/experiments/L0_sequential_only.yaml"
M4 = "configs/experiments/M4_sequential_raw_bilingual_si_ta.yaml"
MEMORY_PARAGRAPH = "The context is structured memory from direct predecessors."
GENERAL_CONTEXT = "Context from earlier parts of the same document, for consistency only."
# Four blank-line blocks; the third has an internal line break (a letter-header block).
TEXT = ("අංකය: ම/2024/15\n\n2024/11/04\n\nප්‍රාදේශීය ලේකම්,\nකොළඹ.\n\n"
        "ඉහත කරුණ සම්බන්ධයෙනි.")
BLOCKS = ["අංකය: ම/2024/15", "2024/11/04", "ප්‍රාදේශීය ලේකම්,\nකොළඹ.",
          "ඉහත කරුණ සම්බන්ධයෙනි."]
REFERENCE = "இலக்கம்: ம/2024/15\n\n2024/11/04\n\nபிரதேச செயலாளர்,\nகொழும்பு.\n\nமேற்படி விடயம் தொடர்பாக."


def settings_for(overlay, **translation):
    return load_settings(overlays=[overlay], overrides={
        "llm": {"provider": "fake", "use_cache": False},
        **({"translation": translation} if translation else {})})


def pair(text=TEXT):
    return DocPair(doc_id="d", source_lang="si", target_lang="ta", source_text=text,
                   reference_text=REFERENCE)


def source_of(prompt: str) -> str:
    return prompt.split("Source text (Sinhala):\n", 1)[1].split("\n\nReturn a JSON", 1)[0]


class Model:
    """Scripted Gemma: translation = 'TA<' + masked source + '>'; memory = fixed JSON.
    Records every prompt; can fail once on a given source block."""

    def __init__(self, fail_on: str | None = None, reply: str | None = None):
        self.prompts: list[str] = []
        self.fail_on = fail_on
        self.reply = reply

    def __call__(self, messages: list[Message], params) -> str:
        prompt = "\n\n".join(m.content for m in messages)
        self.prompts.append(prompt)
        if "Completed translation:" in prompt:
            return json.dumps({"noun_pronoun": [], "entities": [], "phrases": [],
                               "connectives": [], "summary": "memory"})
        if self.reply is not None:
            return self.reply
        src = source_of(prompt)
        if self.fail_on and self.fail_on in src:
            self.fail_on = None
            raise LLMError("interrupted")
        return json.dumps({"translation": f"TA<{src}>"}, ensure_ascii=False)

    @property
    def translation_prompts(self):
        return [p for p in self.prompts if "Completed translation:" not in p]

    @property
    def memory_prompts(self):
        return [p for p in self.prompts if "Completed translation:" in p]


def run(settings, model, saver=None):
    llm = build_llm(settings, provider=FakeLLM(responder=model))
    return dag_translate.translate_document(pair(), settings, llm, saver or InMemorySaver()), llm


def test_m4_configuration_differs_from_l0_only_in_the_context_condition():
    l0, m4 = load_settings(overlays=[L0]), load_settings(overlays=[M4])
    assert m4.translation.condition == "connected_blocks_raw_context"
    assert m4.translation.uses_raw_parent_context and not m4.translation.uses_graph_memory
    assert m4.translation.keeps_blank_line_blocks and m4.translation.uses_direct_parent_context
    a, b = l0.model_dump(mode="json"), m4.model_dump(mode="json")

    def flat(d, prefix=""):
        out = {}
        for k, v in d.items():
            out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
        return out

    fa, fb = flat(a), flat(b)
    diff = {k for k in fa.keys() | fb.keys() if fa.get(k) != fb.get(k)}
    # run name, cache namespace, held-out split file, the condition itself, and the
    # unused memory prompt (M4 extracts no memory). Model, decoding, limits, retry policy,
    # relation, segmentation, translation prompt and evaluation are identical.
    assert diff == {"run_name", "llm.cache_path", "paths.split_file", "translation.condition",
                    "memory.prompt_version"}
    assert fb["memory.request_token_limit"] == fa["memory.request_token_limit"] == 16000
    assert fb["llm.cache_path"] != fa["llm.cache_path"]


def test_blocks_and_dag_are_identical_to_l0():
    graphs = []
    for overlay in (L0, M4):
        s = settings_for(overlay)
        llm = build_llm(s, provider=FakeLLM(responder=Model()))
        graphs.append(build_document_graph(pair(), s, llm).graph)
    l0, m4 = graphs
    assert [x.model_dump() for x in m4.segments] == [x.model_dump() for x in l0.segments]
    assert sorted(e.key() for e in m4.edges) == sorted(e.key() for e in l0.edges)
    assert [s.text for s in m4.segments] == BLOCKS
    n = len(BLOCKS)
    assert len(m4.edges) == n - 1
    order = {s.seg_id: s.order for s in m4.segments}
    assert all(order[e.dst] - order[e.src] == 1 and e.relations == {"sequential": 1.0}
               for e in m4.edges)


def test_raw_bilingual_context_is_the_complete_predecessor_only():
    model = Model()
    result, llm = run(settings_for(M4), model)
    prompts = model.translation_prompts
    n = len(BLOCKS)
    # N logical translation requests, no memory extraction, in reading order.
    assert len(prompts) == n and model.memory_prompts == []
    assert [source_of(p) for p in prompts] == [b.replace("\n", "⟦¶⟧") for b in BLOCKS]
    assert result.memories == [] and result.memory_contexts == {}
    recs = result.records
    # B1: no context at all.
    assert "--- BEGIN CONTEXT ---" not in prompts[0] and recs[0].context_seg_ids == []
    for k in range(1, n):
        p = prompts[k]
        ctx = p.split("--- BEGIN CONTEXT ---\n", 1)[1].split("\n--- END CONTEXT ---", 1)[0]
        prev_src, prev_tgt = BLOCKS[k - 1], recs[k - 1].target_text
        # Exactly the predecessor's complete source and this run's own translation of it.
        assert ctx == f"[{k - 1}] source: {prev_src}\n[{k - 1}] translation: {prev_tgt}"
        assert prev_tgt == "TA<" + prev_src + ">"           # line breaks restored, not masked
        assert recs[k].context_seg_ids == [recs[k - 1].seg_id]
        for j in range(k - 1):                              # no earlier non-parent block
            assert BLOCKS[j] not in ctx and recs[j].target_text not in ctx
        # General context instructions only; the structured-memory paragraph is not rendered.
        assert GENERAL_CONTEXT in p and MEMORY_PARAGRAPH not in p
        assert "noun_pronoun" not in p and "summaries" not in p
        audit = result.raw_contexts[recs[k].seg_id]
        assert audit["parent_ids"] == [recs[k - 1].seg_id] and audit["prompt_context"] == ctx
        assert audit["truncated"] is False and audit["context_tokens_est"] > 0
    # No reference text in any prompt; reconstruction keeps the original separators.
    ref_only = [p for p in REFERENCE.split("\n") if p.strip() and p not in TEXT]
    assert len(ref_only) == 4
    for para in ref_only:
        assert all(para not in p for p in model.prompts)
    assert result.output_text == "\n\n".join(f"TA<{b}>" for b in BLOCKS)
    assert result.stats["document_reconstruction_s"] >= 0


def test_resume_uses_the_checkpointed_m4_translation_of_the_predecessor():
    s, saver = settings_for(M4), InMemorySaver()
    first = Model(fail_on=BLOCKS[2].split("\n")[0])
    with pytest.raises(LLMError, match="interrupted"):
        run(s, first, saver)
    assert len(first.translation_prompts) == 3            # B1, B2 done; B3 failed
    second = Model()
    result, _ = run(s, second, saver)
    # Resumed: B1 and B2 are not translated again; B3 sees B2's checkpointed translation.
    assert [source_of(p) for p in second.translation_prompts] == [
        b.replace("\n", "⟦¶⟧") for b in BLOCKS[2:]]
    assert f"[1] translation: TA<{BLOCKS[1]}>" in second.translation_prompts[0]
    assert result.output_text == "\n\n".join(f"TA<{b}>" for b in BLOCKS)
    assert second.memory_prompts == []


def test_checkpoints_and_prompts_are_isolated_from_l0():
    saver = InMemorySaver()
    l0_model, m4_model = Model(), Model()
    run(settings_for(L0), l0_model, saver)
    # Same thread id, different condition: the L0 checkpoint is never reused for M4.
    with pytest.raises(dag_translate.CheckpointCompatibilityError):
        run(settings_for(M4), m4_model, saver)
    run(settings_for(M4), m4_model, InMemorySaver())
    # B1 has no context in both conditions (identical request); every later prompt differs,
    # so cache keys (which hash the full request) separate structured-memory and raw context.
    assert l0_model.translation_prompts[0] == m4_model.translation_prompts[0]
    assert all(a != b for a, b in zip(l0_model.translation_prompts[1:],
                                      m4_model.translation_prompts[1:], strict=True))


def test_l0_behaviour_is_unchanged():
    model = Model()
    result, _ = run(settings_for(L0), model)
    n = len(BLOCKS)
    assert len(model.translation_prompts) == n and len(model.memory_prompts) == n
    assert result.raw_contexts == {} and len(result.memories) == n
    for p in model.translation_prompts[1:]:
        assert MEMORY_PARAGRAPH in p and '"summaries"' in p
        assert "] source: " not in p


def test_no_truncation_an_over_long_request_fails():
    long_block = "දීර්ඝ " * 20000
    model = Model()
    s = settings_for(M4)
    llm = build_llm(s, provider=FakeLLM(responder=model))
    with pytest.raises(RequestCapacityError, match="No context was truncated"):
        dag_translate.translate_document(pair("කෙටි.\n\n" + long_block), s, llm, InMemorySaver())


def test_invalid_json_fails_like_l0_no_raw_text_fallback():
    model = Model(reply="not json")
    with pytest.raises(LLMError, match="refusing raw fallback"):
        run(settings_for(M4), model)
    assert re.search("Your previous answer could not be parsed", model.prompts[-1])
