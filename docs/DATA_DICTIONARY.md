# Data dictionary

## `data/semanticfusion_query_dataset_3_columns.csv`

| Column | Description |
|---|---|
| `query_id` | Question ID, `SFQ001`–`SFQ210` |
| `category` | One of seven categories: `factoid`, `conversational_open_ended`, `analytical_quantitative_reasoning`, `medical`, `legal`, `environmental`, `technical_ai` |
| `query_text` | The question sent to the models |

An optional `gold_reference` column enables ROUGE, BLEU and BERTScore.

## `results/<experiment-id>/responses.csv`

One row per request. Column list: `config.RESPONSE_COLUMNS`.

| Column | Description |
|---|---|
| `experiment_id` | Run name |
| `query_id` | Question ID |
| `category` | Question category |
| `provider` | `google`, `groq` or `perplexity` |
| `model_id` | Model ID sent to the API |
| `prompt_version` | System prompt version |
| `temperature` | Temperature sent |
| `max_output_tokens` | Output token limit sent |
| `timestamp_utc` | Time the request was sent (UTC, ISO 8601) |
| `status` | `success` or `error` |
| `answer` | Answer text |
| `returned_model` | Model name returned by the API |
| `response_id` | Response ID returned by the API |
| `endpoint` | API endpoint called |
| `request_id` | Request ID returned by the API, if any |

## `results/<experiment-id>/summaries.csv`

One row per question and summarizer. Column list: `config.SUMMARY_COLUMNS`.

| Column | Description |
|---|---|
| `experiment_id` | Run name |
| `query_id` | Question ID |
| `category` | Question category |
| `method` | `lexrank`, `luhn`, `lsa`, `bart` or `gemini_summary` |
| `status` | `success` or `error` |
| `source_models` | Models whose answers formed the source block (JSON list) |
| `input_text` | Labeled source block |
| `summary_text` | Summary |
| `request_prompt` | Full prompt sent (LLM summarizer only) |
| `temperature` | Temperature (LLM summarizer only) |
| `max_output_tokens` | Output token limit (LLM summarizer only) |
| `duration_seconds` | Time taken |
| `usage_json` | Token usage returned by the API (LLM summarizer only) |
| `response_id` | Response ID returned by the API (LLM summarizer only) |
| `provider_response_json` | Raw API response (LLM summarizer only) |
| `error` | Error message, if any |
| `date` | Date the summary was made (UTC) |

## `results/<experiment-id>/scores.csv`

| Column | Description |
|---|---|
| `experiment_id`, `query_id`, `category` | As above |
| `provider` | Provider; `summary` for summary rows; `answer_pair` for answer-to-answer rows |
| `model_id` | Model ID; summary method for summary rows; `left__right` provider pair for answer-to-answer rows |
| `target` | `query_to_answer`, `answer_to_answer`, `query_to_summary` or `summary_to_source_block` |
| `metric` | `tfidf_cosine`, `gensim_tfidf_bow_cosine` or `sbert_cosine` |
| `score` | Similarity score |

## `results/<experiment-id>/analysis/descriptive_statistics.csv`

`category`, `provider`, `model_id`, `metric`, `target`, `n`, `mean`, `sd`, `ci95_low`, `ci95_high`.

## `results/<experiment-id>/analysis/paired_comparisons.csv`

| Column | Description |
|---|---|
| `category` | Category, or `all` |
| `metric`, `target` | As above |
| `left`, `right` | The two providers or summary methods compared |
| `n_pairs` | Number of questions with both scores |
| `mean_difference` | Mean of left − right |
| `mean_difference_ci95_low`, `mean_difference_ci95_high` | 95% CI of the mean difference |
| `paired_dz` | Paired effect size d |
| `paired_t_p` | Paired t-test p-value |
| `wilcoxon_p` | Wilcoxon signed-rank p-value |
| `wilcoxon_p_holm` | Holm-adjusted Wilcoxon p-value |
