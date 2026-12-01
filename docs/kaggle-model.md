# Use a model served from Kaggle

The system talks to any OpenAI-compatible server through the `openai_compat`
provider. [kaggle/serve_model.ipynb](../kaggle/serve_model.ipynb) runs Ollama
on a free Kaggle GPU and opens an HTTPS tunnel to it, so `mats-stod` on your
laptop can use that model with no code changes. Default model: Gemma 4 E4B
(`gemma4:e4b`).

```
your laptop: mats-stod ──HTTPS──▶ trycloudflare.com tunnel ──▶ Kaggle notebook: Ollama + GPU
```

## 1. Start the model on Kaggle

1. Upload `kaggle/serve_model.ipynb` to Kaggle (Create → Notebook → File → Import Notebook).
2. Settings → Accelerator → **GPU T4 x2**; Settings → **Internet on**.
3. Check `MODEL` in the first code cell. Confirm the tag exists at
   <https://ollama.com/library/gemma4>; change it if Ollama names it differently.
4. Run all cells. Cell 4 sends one test translation; cell 5 prints:

   ```
   OPENAI_BASE_URL=https://<random-words>.trycloudflare.com/v1
   OPENAI_API_KEY=ollama
   ```

Keep the tab open. The model and tunnel stop when the session ends (12 hours
at most), and the URL is new every session.

## 2. Point your laptop at it

1. Put the two printed lines in `.env` at the project root, replacing any
   existing `OPENAI_BASE_URL` / `OPENAI_API_KEY`. To switch back to the
   university server, restore its values. A shell `export` overrides `.env`.
2. Make sure `llm.model` in [configs/kaggle.yaml](../configs/kaggle.yaml)
   matches the notebook's `MODEL`. `check-llm` and `show-config` read the
   model from the config only; `translate` also accepts `--model`.

## 3. Test, then translate

```bash
uv run --extra openai mats-stod check-llm --config configs/kaggle.yaml
uv run --extra openai mats-stod check-llm --config configs/kaggle.yaml --send

uv run --extra openai mats-stod translate --config configs/kaggle.yaml \
  --data data/samples --portion all --max-docs 1 --source si --target ta --skip-evaluation
```

Add `--experiment configs/experiments/<name>.yaml` for a research condition.
Without one, `configs/kaggle.yaml` runs the default `graft_baseline`
condition, which makes many model calls per document; start with
`--max-docs 1`.

## Working as a group

Each member runs their own copy of the notebook on their own Kaggle account
(about 30 GPU hours per week each) and keeps their own tunnel URL in their own
`.env`, which is not committed. Nobody slows anyone else down, and each member
can test a different model or experiment. Use the same model tag and
temperature 0 when results will be compared.

## Notes

- **Anyone with the URL can use the model.** Ollama has no password; share the
  URL only within the group.
- **Slower than the university GPU**, and every call also crosses the tunnel.
  `configs/kaggle.yaml` raises `timeout_s` to 600 for that reason.
- **Cache:** `use_cache: true` keeps responses in `.cache/llm_cache.sqlite` on
  your laptop, so rerunning after a session ends skips calls already made.
- **GPU memory:** the notebook reserves `CONTEXT` (32768) tokens per parallel
  request. If the model fails to load, lower `PARALLEL` to 1 or `CONTEXT` to 16384.

## Troubleshooting

| Symptom | Check |
|---|---|
| Connection error / 502 / 530 | Notebook session ended or the tunnel stopped. Rerun cell 5 and update `.env` with the new URL. |
| 403 Forbidden | The tunnel was started without `--http-host-header localhost:11434`. |
| Model not found | `llm.model` in the config doesn't match the notebook's `MODEL` exactly. |
| Timeout | Long document on a slow GPU: raise `llm.timeout_s` in `configs/kaggle.yaml`. |
| Empty output, `finish_reason: length` | The model is spending its tokens on hidden thinking; cell 4 shows this too. Keep `thinking_budget: 0` and try a newer Ollama or a non-thinking tag. |
