# Model benchmark: zero-shot vs few-shot, Sinhala ⇄ Tamil

This folder is separate from the main pipeline. It reads and writes only inside `benchmark/`. It never touches `runs/`, `configs/` or `data/`.

```
benchmark/
├── run_benchmark.py            # the runner
├── models.yaml                 # GPU deployments (one key per model)
├── prompts/
│   ├── zero_shot.txt           # prompt version 1
│   └── few_shot.txt            # prompt version 2 (5 examples)
├── data/
│   ├── sinhala/*.txt           # 390 Sinhala files   (you add)
│   ├── tamil/*.txt             # 390 Tamil files     (you add)
│   └── few_shot_examples.json  # 5 si/ta pairs       (you fill in)
├── outputs/<model>/<prompt>/<direction>/<doc>.json   # raw cache (git-ignored)
└── results/<model>/
    ├── <model>.xlsx            # 4 sheets, named after the model
    └── summary.csv             # corpus-level score per sheet
```

## 1. One-time setup

```powershell
uv sync --extra openai                 # add --extra comet if you want xCOMET/COMET
```

The endpoint and key come from the repo's `.env`, the same as for `configs/server.yaml`:

```
OPENAI_BASE_URL=http://<gpu-host>:<port>/v1
OPENAI_API_KEY=...
```

Add every deployed model to [models.yaml](models.yaml). The `model` value must be the exact ID that `GET <base_url>/models` returns. A model on a different server gets its own `base_url` / `api_key_env`.

## 2. Put the data in

- Copy the Sinhala files into `benchmark/data/sinhala/` and the Tamil files into `benchmark/data/tamil/`.
- Files are paired by name. Letter case, a trailing `_aligned` and the language marker are ignored, so each of these pairs:
  - `Letters(S)_1395_aligned.txt` ↔ `Letters(T)_1395_aligned.txt`
  - `DOC-L-545-S_aligned.txt` ↔ `DOC-L-545-T_aligned.txt`
  - `OL-12-7-006s_aligned.txt` ↔ `OL-12-7-006t_aligned.txt`

  At start-up the script reports how many files it paired and which ones it skipped.
- Fill [data/few_shot_examples.json](data/few_shot_examples.json) with **5 pairs taken from outside the 390 test files**. The script warns if any example text appears inside a test document. The same 5 pairs are used in both directions, swapped for ta→si.

## 3. Run

The prompt version is chosen on the command line: `--prompt zero_shot | few_shot | all`. `zero-shot` / `few-shot` also work.

```powershell
# Smoke test first: 3 documents, check the sheet looks right
uv run --extra openai python benchmark/run_benchmark.py --model gemma4-12b --prompt zero_shot --direction si-ta --limit 3

# Zero-shot, Sinhala -> Tamil
uv run --extra openai python benchmark/run_benchmark.py --model gemma4-12b --prompt zero_shot --direction si-ta

# Zero-shot, Tamil -> Sinhala
uv run --extra openai python benchmark/run_benchmark.py --model gemma4-12b --prompt zero_shot --direction ta-si

# Few-shot, both directions
uv run --extra openai python benchmark/run_benchmark.py --model gemma4-12b --prompt few_shot --direction both

# Everything at once (fills all 4 sheets)
uv run --extra openai python benchmark/run_benchmark.py --model gemma4-12b --prompt all --direction both

# Next model: same commands, different key; results go to results/<that model>/
uv run --extra openai python benchmark/run_benchmark.py --model llama3-8b --prompt all --direction both
```

Adding learned metrics (needs `--extra comet`; `--metric-gpus 1` runs them on the GPU):

```powershell
uv run --extra openai --extra comet python benchmark/run_benchmark.py --model gemma4-12b --prompt all --direction both --xcomet --metric-gpus 1
```

xCOMET-lite needs its code at `vendor/xCOMET-lite`, the same as the main pipeline.

Useful flags:

| flag | meaning |
|---|---|
| `--limit N` | only the first N documents |
| `--workers N` | parallel requests (default 4; raise for vLLM, use 1 for a single-slot llama.cpp server) |
| `--max-tokens N` | output cap per document (defaults to the setting in models.yaml) |
| `--score-only` | no LLM calls; rebuild the Excel/scores from the cache, e.g. to add `--xcomet` later |
| `--retry-truncated` | send fresh requests only for matching cached translations with `finish_reason=length`, then rebuild the selected sheets |
| `--overwrite` | ignore the cache and translate again |

Runs **resume**: each translation is cached, so if a run stops, re-run the same command and only the missing documents are sent. Editing a prompt file or the examples changes the prompt hash, so the affected documents are translated again automatically.

With `--retry-truncated`, rows without a matching cache entry are reported as missing. A regular run fills them.

## 4. Output

Each model gets `benchmark/results/<model>/<model>.xlsx` with 4 sheets:

| sheet | columns |
|---|---|
| `zero_shot_si-ta` | Document ID · **Sinhala** · **Tamil** (reference) · **Translated Tamil** · chrF++ · BLEU · [xCOMET-lite] · [COMET] · *request details (below)* · Error |
| `zero_shot_ta-si` | Document ID · **Tamil** · **Sinhala** (reference) · **Translated Sinhala** · … |
| `few_shot_si-ta` | same as `zero_shot_si-ta` |
| `few_shot_ta-si` | same as `zero_shot_ta-si` |

Request details, one row per document:

| column | meaning |
|---|---|
| Status | `ok` / `failed` / `truncated` (hit max tokens) / `empty` (model returned nothing) |
| Finish reason | as reported by the server (`stop`, `length`, `error`) |
| Latency (s) | time for the successful request |
| Total time incl. retries (s) | from first attempt to success, including retry waits |
| Attempts | 1 = no retry |
| Input / Output / Total tokens | from the server's `usage` field |
| Reasoning tokens | should be 0; non-zero means thinking was not suppressed |
| Output tokens/s | generation speed for that request |
| Max tokens | output cap used |
| Source / Reference / Translation chars | text lengths |
| Length ratio | translation chars ÷ reference chars; far from 1.0 suggests truncation, omission or added text |
| Requested at (UTC) | when the request was sent |
| From cache | `yes` if this run reused an earlier translation; timings and tokens are then from the original request |

Every sheet has filters on the header row, so you can sort by score or latency, or filter by Status.

Re-running one prompt/direction replaces only that sheet. `summary.csv` holds one row per sheet. Use it to compare models and prompts. It contains:
- **Scores:** corpus chrF++ and BLEU, mean chrF++, mean xCOMET/COMET.
- **Counts:** ok, failed, truncated, empty, and from cache.
- **Time:** total, mean, median, p95 and max latency, plus run wall-clock time and mean output tokens/s.
- **Tokens:** totals and per-document means, reasoning tokens, retries, and mean length ratio.
- **Settings used:** workers, max tokens and temperature.

Wall-clock time only reflects this run. If documents came from cache it's lower, so compare speed on full runs without cache, or use the latency columns.

Metric settings match the main project: chrF++ (char order 6, word order 2), and BLEU with `tokenize=none`, because sacrebleu has no Sinhala/Tamil tokeniser. Report chrF++ as the primary metric. xCOMET/COMET are paragraph-level means, using the project's own code.

## 5. Things to check

- **`finish_reason = length`** means the output was cut off. If output tokens reached the requested cap, raise `--max-tokens`. If input and output together reached the server's context limit, increase the server context (`-c` in llama.cpp) and check the context available per slot. Use `--retry-truncated` after adjusting the limit to retry matching cached truncations. If a retry fails or returns empty text, the original partial translation stays in the cache.
- **Thinking models**: `disable_thinking: true` suppresses reasoning output. If translations come back empty with `finish_reason=length`, the server is still reasoning.
- Excel cells hold at most 32,767 characters. Longer texts are truncated in the sheet only; the full text is always in `outputs/`.
- Keep `temperature: 0.0` so that zero-shot and few-shot are compared under the same conditions.
