# Experiment protocol

This document describes the procedure the SemanticFusion code implements. Every value below is set in `config.py`.

## 1. Dataset

- File: `data/semanticfusion_query_dataset_3_columns.csv`
- 210 questions, 30 in each of seven categories: factoid, conversational/open-ended, analytical/quantitative reasoning, medical, legal, environmental, technical/AI.
- Columns: `query_id`, `category`, `query_text`. See `DATA_DICTIONARY.md`.
- At the start of a run the dataset is copied into the run folder as `dataset.csv`, and its SHA-256 hash is stored in `manifest.json`.

## 2. Answer generation

| Setting | Value |
|---|---|
| Google Gemini | `gemini-3.8-flash` (Gemini API `generateContent`) |
| Groq | `openai/gpt-oss-120b` (OpenAI-compatible chat completions) |
| Perplexity | `perplexity/sonar` (Perplexity Agent API) |
| Temperature | 0.2 |
| Maximum output tokens | 512 |
| System prompt | "Answer the question directly and accurately. If it is underspecified or you are uncertain, state the uncertainty. Do not invent facts." |
| Prompt version | `semanticfusion-study-v1` |
| Perplexity web search | Controlled by `PERPLEXITY_WEB_SEARCH` (default `False`) |
| Request timeout | 120 s |

Procedure:

1. Every question is sent to every model with the same system prompt and settings.
2. The three providers are queried in parallel, one thread per provider.
3. Requests to the same provider are spaced by a minimum interval (`PROVIDER_SPACING_SECONDS`: Perplexity 1.1 s, Groq 5.5 s, Gemini 4.0 s) to respect rate limits.
4. Each request is sent once. There are no automatic retries. A failed request is saved with `status = error` and can be retried later with `--retry-failures`.
5. Each result is appended to `responses.csv` as soon as it arrives, so an interrupted run can be resumed.

## 3. Summarization

For each question, the successful answers are joined into one labeled source block (`[provider | model_id]` followed by the answer). Five summarizers are applied to the same block:

| Method | Implementation | Settings |
|---|---|---|
| `lexrank` | sumy LexRank | 2 sentences |
| `luhn` | sumy Luhn | 2 sentences |
| `lsa` | sumy LSA | 2 sentences |
| `bart` | `facebook/bart-large-cnn`, CPU | 1024 input tokens, summary length 30–150 tokens, long inputs split into chunks |
| `gemini_summary` | Gemini `gemini-3.8-flash` | temperature 0.2, max 512 output tokens, `SUMMARY_PROMPT` in `config.py` |

## 4. Similarity scoring

Three metrics (`score_results.py`):

- `tfidf_cosine`: scikit-learn TF-IDF (English stop words, unigrams and bigrams, max 1000 features), cosine similarity.
- `gensim_tfidf_bow_cosine`: plain cosine over Gensim TF-IDF bag-of-words vectors. This is not Soft Cosine; no term-similarity matrix is used.
- `sbert_cosine`: Sentence-BERT `all-MiniLM-L6-v2` on CPU, cosine of normalized embeddings.

Four comparison targets:

- `query_to_answer`: question vs. each model's answer.
- `answer_to_answer`: each pair of model answers to the same question.
- `query_to_summary`: question vs. each summary.
- `summary_to_source_block`: summary vs. the source block it was made from.

TF-IDF and Gensim models are fitted over all texts of one target.

## 5. Statistics

`stats_analysis.py`, from the per-query scores:

- Descriptive: n, mean, sample SD, 95% t-based confidence interval.
- Paired comparisons between providers (and between summary methods): mean difference with its 95% CI, paired d, paired t-test, Wilcoxon signed-rank test, and Holm adjustment of the Wilcoxon p-values within each family (one metric, one target, one category).
- Output: `descriptive_statistics.csv` and `paired_comparisons.csv`.

## 6. Limits

- Similarity scores measure lexical or embedding overlap, not factual correctness.
- Provider APIs and hosted models change over time, so a new run may not reproduce earlier answers exactly.
