"""Offline diagnostic routing and the server payload that avoids chat templates."""

from types import SimpleNamespace

import pytest
import yaml
from typer.testing import CliRunner

from mats_stod.cli import app
from mats_stod.config import LLMSettings, Settings
from mats_stod.llm.base import Message
from mats_stod.llm.factory import build_llm
from mats_stod.llm.openai_compat import OpenAICompatClient


@pytest.fixture
def server(monkeypatch, tmp_path):
    import sys

    calls = []
    constructors = []
    state = {"text": "உங்கள் விண்ணப்பத்தைச் சமர்ப்பிக்கவும்.", "finish_reason": "stop"}

    def create(endpoint, **kwargs):
        calls.append((endpoint, kwargs))
        choice = SimpleNamespace(
            text=state["text"], message=SimpleNamespace(content=state["text"]),
            finish_reason=state["finish_reason"],
        )
        return SimpleNamespace(
            choices=[choice], usage=SimpleNamespace(prompt_tokens=55, completion_tokens=10),
        )

    def client(**kwargs):
        constructors.append(kwargs)
        return SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: create("completion", **kw)),
            chat=SimpleNamespace(completions=SimpleNamespace(
                create=lambda **kw: create("chat", **kw),
            )),
        )

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=client))
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret-do-not-print")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:18000/v1")
    settings = Settings(llm=LLMSettings(
        provider="openai_compat", model="google/translategemma-12b-it", max_retries=1,
    ))
    config = tmp_path / "server.yaml"
    config.write_text(settings.to_yaml())
    return SimpleNamespace(
        calls=calls, constructors=constructors, state=state, config=config,
    )


def invoke(server, *args):
    return CliRunner().invoke(app, ["check-llm", "--config", str(server.config), *args])


def test_no_send_does_not_contact_server(server):
    result = invoke(server)
    assert result.exit_code == 0, result.output
    assert "probe    : translategemma" in result.output
    assert "No call was made" in result.output
    assert not server.calls
    assert "test-secret-do-not-print" not in result.output


def test_translategemma_auto_probe_uses_raw_translation(server):
    result = invoke(server, "--send")
    assert result.exit_code == 0, result.output
    assert len(server.calls) == 1
    endpoint, request = server.calls[0]
    assert endpoint == "completion"
    assert "English (en) to Tamil (ta)" in request["prompt"]
    assert "\n\n\nPlease submit your application.<end_of_turn>" in request["prompt"]
    assert request["prompt"].startswith("<bos><start_of_turn>user\n")
    assert request["prompt"].endswith("<start_of_turn>model\n")
    assert request["extra_body"] == {"add_special_tokens": False}
    assert request["max_tokens"] == 128
    assert "messages" not in request and "response_format" not in request
    assert "full pipeline" in result.output
    assert "Call succeeded" in result.output
    assert server.constructors[0]["timeout"] == 120.0
    assert server.constructors[0]["max_retries"] == 0


def test_general_model_keeps_chat_probe(server):
    config = yaml.safe_load(server.config.read_text())
    config["llm"]["model"] = "google/gemma-3-4b-it"
    server.config.write_text(yaml.safe_dump(config))
    result = invoke(server, "--send")
    assert result.exit_code == 0, result.output
    endpoint, request = server.calls[0]
    assert endpoint == "chat"
    assert request["messages"] == [{"role": "user", "content": "Reply with the single word: ok"}]
    assert request["max_tokens"] == 128
    assert "extra_body" not in request


def test_openai_thinking_override_is_sent_and_uses_a_separate_cache_entry(server, tmp_path):
    settings = Settings(llm=LLMSettings(
        provider="openai_compat", cache_path=str(tmp_path / "llm.sqlite"),
    ))
    messages = [Message("user", "Reply yes")]
    default = build_llm(settings)
    default.complete(messages)
    assert "openai_enable_thinking" not in settings.model_dump()["llm"]

    settings.llm.openai_enable_thinking = False
    configured = build_llm(settings)
    assert not configured.is_cached(messages)
    configured.complete(messages)
    assert server.calls[-1][1]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert configured.complete(messages).cached
    assert len(server.calls) == 2
    configured.discard_invalid(messages)
    assert not configured.is_cached(messages)


def test_explicit_probe_handles_served_alias(server):
    config = yaml.safe_load(server.config.read_text())
    config["llm"]["model"] = "my-translation-model"
    server.config.write_text(yaml.safe_dump(config))
    result = invoke(server, "--probe", "translategemma", "--send")
    assert result.exit_code == 0, result.output
    assert server.calls[0][0] == "completion"


def test_custom_sinhala_probe_and_missing_source_text(server):
    result = invoke(server, "--source", "si", "--send")
    assert result.exit_code == 1
    assert "Provide --text" in result.output
    assert not server.calls
    result = invoke(server, "--source", "si", "--text", "ආයුබෝවන්", "--send")
    assert result.exit_code == 0, result.output
    prompt = server.calls[0][1]["prompt"]
    assert "Sinhala (si) to Tamil (ta)" in prompt
    assert "ආයුබෝවන්" in prompt


@pytest.mark.parametrize("text,finish_reason", [("", "stop"), ("partial", "length")])
def test_empty_or_truncated_probe_does_not_report_success(server, text, finish_reason):
    server.state.update(text=text, finish_reason=finish_reason)
    result = invoke(server, "--send")
    assert result.exit_code == 1
    assert "empty or truncated" in result.output
    assert "Call succeeded" not in result.output


def test_server_error_explains_raw_endpoint_requirement(server, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("404: completions endpoint unavailable")

    monkeypatch.setattr(OpenAICompatClient, "_request", fail)
    result = invoke(server, "--send")
    assert result.exit_code == 1
    assert "/v1/completions support" in result.output


def test_regular_structured_calls_still_use_chat(server):
    client = OpenAICompatClient(LLMSettings(max_retries=1))
    client.complete([Message("user", "Return JSON")], schema={"type": "object"})
    endpoint, request = server.calls[0]
    assert endpoint == "chat"
    assert request["response_format"] == {"type": "json_object"}
