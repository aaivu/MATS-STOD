# Connect a server-hosted model

The existing `openai_compat` provider can call a server implementing the
OpenAI chat-completions API. Confirm the API format with your server administrator;
an API key alone does not identify the protocol, address, or model.

You need your SSH login command, the API URL **as seen on the server**, the exact
served model ID, and the API key. Keep the key in the local, gitignored `.env`.

The university endpoint reported the served model ID
`google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0` on 19 October 2026.
`configs/server.yaml` selects this model for both translation and model-based
terminology detection, followed by deterministic glossary lookup (`hybrid`).
It uses whole-document translation without graph or memory calls.
The server overlay requests disabled thinking with llama.cpp's
`chat_template_kwargs.enable_thinking=false` and `reasoning_effort=none`.
These request options are saved in each run and included in cache identity.
Whole-document terminology extraction allows 4,096 output tokens and translation
allows 8,192. No segmentation or edge inference is performed in this mode.
Your SSH login is `ssh username@10.10.10.10` (substitute your real username).

## 1. Install the optional client

From the project root on your laptop:

```bash
uv sync --dev --extra openai --extra gemini --extra comet
```

This includes the project's other documented optional dependencies. If you only
need the server client and will skip evaluation, use `uv sync --dev --extra openai`.
Keep the extras you need on subsequent syncs because uv removes unselected extras.

## 2. Forward the server port over SSH

Your chat's successful test used the API base `http://127.0.0.1:8000/v1`
**on the server**. Replace `USER@SERVER` below with your actual SSH login.
Run this on your laptop in a dedicated terminal:

```bash
ssh -N -T \
  -L 127.0.0.1:18000:127.0.0.1:8000 \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  username@10.10.10.10
```

Leave it running; a quiet terminal is normal. Ctrl+C closes the tunnel.
Add your usual SSH options, such as `-p 2222` or `-i ~/.ssh/my_key`, if required.
An existing SSH host alias can replace `USER@SERVER`.

Your laptop's `127.0.0.1:18000` now forwards to the server's `127.0.0.1:8000`.
The first port is local; the last host and port are reached from the SSH server.
If the model lives on a different internal host, use that host in the last part
of `-L` instead. For an API already reachable from your laptop over HTTPS, use
its URL directly and skip the tunnel.

Reference: [OpenSSH local forwarding (`-L`) and forwarding-only mode (`-N`)](https://man.openbsd.org/ssh.1).

## 3. Set credentials and model

Edit your existing `.env` (create it from `.env.example` only if it is absent).
Add or update these two entries; do not overwrite existing credentials:

```dotenv
OPENAI_BASE_URL=http://127.0.0.1:18000/v1
OPENAI_API_KEY=YOUR_SERVER_API_KEY
```

The URL is an example for the tunnel above. Preserve the API path you were given;
do not append `/chat/completions`, because the client adds it. Shell exports
override `.env` values. The CLI automatically loads `.env` from the project root.

In `configs/server.yaml`, confirm `google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0` is still the exact
model ID supplied by the server. If the server supports listing models, you can
retrieve their IDs without generating text:

```bash
uv run --extra openai python - <<'PY'
import os
from openai import OpenAI
from mats_stod.io.env import load_env_file

load_env_file()
client = OpenAI(
    base_url=os.environ["OPENAI_BASE_URL"],
    api_key=os.environ["OPENAI_API_KEY"],
    timeout=15.0,
    max_retries=0,
)
for model in client.models.list().data:
    print(model.id)
PY
```

Your successful curl example did not send an Authorization header. If the server
still has authentication disabled, set `OPENAI_API_KEY=unused` because this
project requires a non-empty value. If authentication has since been enabled,
use the actual server-issued key.

## 4. Test, then translate one sample

In a second laptop terminal, from this project root:

```bash
uv run --extra openai mats-stod check-llm --config configs/server.yaml
uv run --extra openai mats-stod check-llm --config configs/server.yaml --send
```

The first command checks configuration and creates the client without contacting
the server. The second automatically chooses a diagnostic based on the model ID:

- General chat models: asks for `ok` via `/v1/chat/completions` (256-token cap).
- TranslateGemma: translates `Please submit your application.` from English to
  Tamil via `/v1/completions` (128-token cap). It renders a text-only translation
  prompt with Gemma turn delimiters locally, bypassing the server's chat template.

The original TranslateGemma language fields are not supported by the standard
vLLM chat interface; see the [vLLM recipe](https://github.com/vllm-project/recipes/blob/main/Google/TranslateGemma.md).
The diagnostic prompt follows [Ollama's TranslateGemma prompt guide](https://ollama.com/library/translategemma#prompt-guide).
The server must support raw completions and accept the rendered special tokens.
This is a connection/generation check; inspect the output to assess translation quality.
An empty reply or an output cut off by the token cap is reported as a failure.
Use `--max-output-tokens 1024` if the server needs more output tokens before
returning a final answer. This changes only the probe limit, not translation limits.

For a served alias without `translategemma` in its name, explicitly select the probe:

```bash
uv run --extra openai mats-stod check-llm --config configs/server.yaml \
  --probe translategemma --send
```

To separately test Sinhala input with this rendered prompt:

```bash
uv run --extra openai mats-stod check-llm --config configs/server.yaml \
  --source si --target ta --text 'ඔබගේ අයදුම්පත ඉදිරිපත් කරන්න.' --send
```

This does not establish official language support or research-quality translation.
The default English-to-Tamil check is separate from the pipeline's configured language pair.

**If you switch back to TranslateGemma, it is not yet a pipeline backend.** Its diagnostic does not adapt
system prompts, extraction, JSON schemas, terminology or graph calls. Its success
does not make the following `translate` command compatible with TranslateGemma.
The current Gemma instruction model uses the standard chat endpoint. Before
translation, place your validated glossary at
`data/glossaries/imported.si-ta.json`, or set `terminology.glossary_path` to its
actual location. The synthetic demo glossary is not a research glossary.
The same configured model performs terminology detection and translation.
Run one document with:

```bash
uv run --no-sync mats-stod translate \
  --experiment configs/server.yaml \
  --data data/parallel --doc-id Letter_0_07 --portion all \
  --source si --target ta
```

Results go into `runs/`. The server config enables glossary-assisted terminology
detection and disables the LLM cache for connection testing. `--experiment`
preserves the project's other default settings. BLEU, chrF++ and XCOMET-lite
run automatically after translation and are saved in the same run's `report.md`
and `results.json`. The translation is under `documents/<doc_id>/translation.txt`.
Use a fresh `--run-id` for each new experiment, or omit it for an automatic ID.
Use `--skip-evaluation` only for a translation-only diagnostic.
Keep the `comet` extra installed alongside `openai` and `gemini` when syncing
dependencies; `uv run --no-sync` uses the existing environment without removing them.
For the full GRAFT workflow, add `--experiment
configs/experiments/terminology_e3_hybrid.yaml` after the server overlay. This
also uses the university model for segmentation, graph and memory calls.
Check the resulting configuration with `show-config --experiment configs/server.yaml
--experiment PATH_TO_EXPERIMENT` before running a research condition.

## Troubleshooting

| Symptom | Check |
|---|---|
| SSH says local address is already in use | Choose another local port and update `OPENAI_BASE_URL` to match. |
| Connection refused / SSH channel open failed | Check the tunnel is running and the API actually listens on the remote host and port. A tunnel starting does not prove the remote service is available. |
| HTTP 401 or 403 | Check the server-issued API key and any stale shell exports. SSH login and API authentication are separate. |
| HTTP 404 | Check the API base path and that the service supports chat completions. |
| Model not found | Use the exact served ID; a deployment may expose an alias rather than the underlying model name. |
| `response_format` rejected | Translation requests use `response_format={"type":"json_object"}`. Confirm the server supports this option before adapting the provider. |
| Empty output / reasoning only | Check the model's reasoning settings. The current compatibility provider does not forward `thinking_budget` to the server. |

The compatibility client uses `llm.timeout_s` for each request and controls
retries through `llm.max_retries`, with the SDK's additional retries disabled.
