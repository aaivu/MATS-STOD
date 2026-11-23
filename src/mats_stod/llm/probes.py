"""Model-specific diagnostic requests, separate from pipeline prompts."""

from enum import StrEnum


class ProbeMode(StrEnum):
    auto = "auto"
    chat = "chat"
    translategemma = "translategemma"


def resolve_probe(mode: ProbeMode, model: str) -> ProbeMode:
    if mode != ProbeMode.auto:
        return mode
    return ProbeMode.translategemma if "translategemma" in model.lower() else ProbeMode.chat


def translation_probe_prompt(
    text: str, source: str, target: str, source_name: str, target_name: str,
) -> str:
    """Render a text-only TranslateGemma turn for the raw completions API.

    Prompt format: https://ollama.com/library/translategemma#prompt-guide
    Raw completion avoids vLLM's normalization of custom chat content fields:
    https://github.com/vllm-project/recipes/blob/main/Google/TranslateGemma.md
    This is a diagnostic, not a translation/extraction pipeline adapter.
    """
    return (
        "<bos><start_of_turn>user\n"
        f"You are a professional {source_name} ({source}) to {target_name} ({target}) "
        "translator. Your goal is to accurately convey the meaning and nuances of the "
        f"original {source_name} text while adhering to {target_name} grammar, vocabulary, "
        "and cultural sensitivities.\n"
        f"Produce only the {target_name} translation, without any additional explanations "
        f"or commentary. Please translate the following {source_name} text into {target_name}:"
        f"\n\n\n{text}<end_of_turn>\n<start_of_turn>model\n"
    )
