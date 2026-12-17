# SemanticFusion

Multi-LLM question answering, summarization and semantic similarity evaluation.

SemanticFusion sends each question in parallel to three LLM providers (Google Gemini, Groq and Perplexity) with the same prompt and settings, combines their answers, summarizes the combined answers with extractive (LexRank, Luhn, LSA), abstractive (BART) and LLM-based (Gemini) summarizers, and measures lexical and semantic similarity between questions, answers and summaries. Results are summarized with descriptive statistics and paired significance tests.

## Pipeline

| Stage | Module | Details |
|---|---|---|
| Configuration | `config.py` | All model IDs, prompts, generation settings, summarizer and metric parameters |
| Answer generation | `experiment_pipeline.py`, `api_clients.py` | Gemini, Groq and Perplexity are queried in parallel (one thread per provider, so the three providers answer at the same time); every question x every model; one request each, no silent retries; append-only `responses.csv`; resumable; run manifest with dataset SHA-256 and package versions |
| Summarization | `summary_pipeline.py`, `summarizers/` | Five approaches on the same labeled source block: LexRank, Luhn, LSA (sumy, 2 sentences each); BART `facebook/bart-large-cnn`; LLM-based summary with Gemini |
| Similarity | `score_results.py` | TF-IDF cosine, cosine over Gensim TF-IDF bag-of-words vectors, SBERT cosine (`all-MiniLM-L6-v2`) |
| Statistics | `stats_analysis.py` | n, mean, SD, 95% t confidence interval; paired t-test, Wilcoxon signed-rank, Holm adjustment, 95% CI of the paired mean difference, paired d; saved as CSV |
| Figures | `visualize_results.py` | Mean answer-similarity matrices, heatmaps, bar charts with 95% CIs (300 dpi) |
| Interface | `experiment_app.py`, `run_pipeline.py` | Streamlit app and command-line runner for the same steps |

## Configuration

| Setting | Value |
|---|---|
| Gemini (Google Gemini API) | `gemini-3.8-flash` |
| Groq | `openai/gpt-oss-120b` |
| Perplexity (Agent API) | `perplexity/sonar` |
| Temperature | 0.2 |
| Max output tokens | 512 |
| System prompt | "Answer the question directly and accurately. If it is underspecified or you are uncertain, state the uncertainty. Do not invent facts." |
| Extractive summarizers | LexRank, Luhn, LSA, 2 sentences each |
| Abstractive summarizer | `facebook/bart-large-cnn`, CPU, 1024 input tokens |
| LLM-based summarizer | Gemini `gemini-3.8-flash` (temperature 0.2, max 512 output tokens) |
| TF-IDF | scikit-learn, English stop words, unigrams + bigrams, max 1000 features |
| SBERT | `all-MiniLM-L6-v2`, CPU |
| Statistics | 95% CI, paired t-test, Wilcoxon signed-rank, Holm |

Change any of these in `config.py`.

## Project structure

```
├── config.py                  # single configuration file
├── api_clients.py             # HTTP clients for Gemini, Groq and Perplexity
├── experiment_pipeline.py     # answer generation for every question x model
├── summary_pipeline.py        # extractive, BART and LLM summaries
├── summarizers/
│   ├── extractive.py          # LexRank, Luhn, LSA
│   └── abstractive.py         # BART
├── score_results.py           # similarity metrics
├── stats_analysis.py          # descriptive statistics and paired tests
├── visualize_results.py       # heatmaps and charts
├── run_pipeline.py            # command-line runner
├── experiment_app.py          # Streamlit runner
├── figures/                   # Fig. 1-3 of the paper, 300 dpi
├── docs/                      # protocol, algorithm, data dictionary, reproduction guide
├── data/
│   └── semanticfusion_query_dataset_3_columns.csv
├── .streamlit/secrets.toml.example
├── requirements.txt
└── LICENSE
```

## Setup

Python 3.10.

```bash
git clone <repo-url>
cd SemanticFusion
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

API keys go in `.streamlit/secrets.toml` (copy `.streamlit/secrets.toml.example`) or in the environment variables `GEMINI_API_KEY`, `GROQ_API_KEY` and `PERPLEXITY_API_KEY`. `secrets.toml` is ignored by git.

## Usage

Command line, all steps:

```bash
python run_pipeline.py --experiment-id my-run
```

Single steps, for example scoring and statistics on an existing run:

```bash
python run_pipeline.py --experiment-id my-run --steps score stats figures
```

Quick check with one question per category:

```bash
python run_pipeline.py --experiment-id pilot --pilot
```

Streamlit interface:

```bash
streamlit run experiment_app.py
```

Each run is saved in `results/<experiment-id>/`: `manifest.json`, `dataset.csv`, `responses.csv`, `summaries.csv`, `scores.csv`, and `analysis/` with `descriptive_statistics.csv`, `paired_comparisons.csv` and the figures.

## Documentation

| File | Contents |
|---|---|
| [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md) | Dataset, model settings, prompts and procedure |
| [`docs/ALGORITHM.md`](docs/ALGORITHM.md) | Pseudocode and complexity |
| [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) | Every dataset and result column |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | Steps to reproduce the workflow |

## Figures

`figures/` holds the three figures of the paper at 300 dpi:

| File | Figure |
|---|---|
| `Fig1_workflow_300dpi.png` | Fig. 1. SemanticFusion workflow |
| `Fig2_answer_similarity_heatmap_300dpi.png` | Fig. 2. Mean pairwise answer-to-answer SBERT cosine similarity |
| `Fig3_category_sbert_300dpi.png` | Fig. 3. Category-wise mean query-to-answer SBERT cosine similarity with 95% CIs |

`visualize_results.py` writes the corresponding charts for any run (`heatmap_sbert_cosine.png`, `category_query_to_answer_sbert.png`).

## Dataset

`data/semanticfusion_query_dataset_3_columns.csv`: 210 questions, 30 in each of seven categories (factoid, conversational/open-ended, analytical/quantitative reasoning, medical, legal, environmental, technical/AI). Columns: `query_id`, `category`, `query_text`.

## Notes

- API calls are billed by each provider.
- Similarity scores measure lexical or embedding overlap, not factual correctness.
- ROUGE, BLEU and BERTScore can be computed only when the dataset has a `gold_reference` column; install `rouge-score` and `bert-score` (listed as optional in `requirements.txt`).

## License

MIT. See [LICENSE](LICENSE).
