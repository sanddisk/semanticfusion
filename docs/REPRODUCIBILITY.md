# Reproducing the workflow

## 1. Environment

- Python 3.10
- `pip install -r requirements.txt` (all versions pinned)
- Put API keys in `.streamlit/secrets.toml` (copy `.streamlit/secrets.toml.example`) or set `GEMINI_API_KEY`, `GROQ_API_KEY`, `PERPLEXITY_API_KEY`.

## 2. Check the settings

All settings are in `config.py`: model IDs, temperature 0.2, 512 output tokens, system prompt, summarizers, metrics and statistics. Do not change them if you want the protocol in `EXPERIMENT_PROTOCOL.md`.

## 3. Pilot run

```bash
python run_pipeline.py --experiment-id pilot --pilot
```

Sends one question per category to each model and runs every later step, to confirm the keys and settings work.

## 4. Full run

```bash
python run_pipeline.py --experiment-id my-run
```

Steps: `answers`, `summaries`, `score`, `stats`, `figures`. Run single steps with `--steps`, for example:

```bash
python run_pipeline.py --experiment-id my-run --steps score stats figures
```

If a run stops, run the same command again; finished requests are skipped. Add `--retry-failures` to retry failed requests.

## 5. Outputs

`results/my-run/` will contain `manifest.json` (settings, dataset hash, package versions), `dataset.csv`, `responses.csv`, `summaries.csv`, `scores.csv` and `analysis/` (statistics CSVs and 300 dpi figures). Column definitions: `DATA_DICTIONARY.md`.

## 6. Notes

- Hosted models change over time, so a new run can give different answers and scores from an earlier run.
- Scoring checks that `dataset.csv` matches the hash in `manifest.json`.
