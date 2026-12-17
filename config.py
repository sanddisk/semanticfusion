"""Central configuration for SemanticFusion.

Every model ID, generation setting, summarizer setting and metric parameter
used by the pipeline is defined here, so a run can be reproduced by reading
this one file.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "semanticfusion_query_dataset_3_columns.csv"
RESULTS_DIR = ROOT / "results"

# Columns written to results/<experiment-id>/responses.csv and summaries.csv, in this order.
RESPONSE_COLUMNS = ["experiment_id", "query_id", "category", "provider", "model_id", "prompt_version",
                    "temperature", "max_output_tokens", "timestamp_utc", "status", "answer",
                    "returned_model", "response_id", "endpoint", "request_id"]
SUMMARY_COLUMNS = ["experiment_id", "query_id", "category", "method", "status", "source_models",
                   "input_text", "summary_text", "request_prompt", "temperature", "max_output_tokens",
                   "duration_seconds", "usage_json", "response_id", "provider_response_json", "error", "date"]

# ---------------------------------------------------------------------------
# Answer generation (Section 3.2)
# ---------------------------------------------------------------------------
# provider -> model ID exactly as sent to each API.
MODELS: list[dict[str, str]] = [
    {"provider": "google", "model_id": "gemini-3.8-flash"},          # Google Gemini API
    {"provider": "groq", "model_id": "openai/gpt-oss-120b"},         # Groq (GPT-OSS 120B)
    {"provider": "perplexity", "model_id": "perplexity/sonar"},      # Perplexity Agent API
]

# Environment variable / secrets.toml key for each provider.
API_KEY_NAMES = {
    "google": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "perplexity": "PERPLEXITY_API_KEY",
}

SYSTEM_PROMPT = (
    "Answer the question directly and accurately. If it is underspecified or "
    "you are uncertain, state the uncertainty. Do not invent facts."
)
PROMPT_VERSION = "semanticfusion-study-v1"

TEMPERATURE = 0.2
MAX_OUTPUT_TOKENS = 512
REQUEST_TIMEOUT_SECONDS = 120

# Perplexity Agent API: web search tool off, so all three providers answer
# from the model alone. Set to True to let Perplexity search the web.
PERPLEXITY_WEB_SEARCH = False
PERPLEXITY_MAX_TOOL_CALLS = 1

# Minimum seconds between request starts, per provider. Providers run in
# parallel threads; requests to the same provider are spaced by these values.
PROVIDER_SPACING_SECONDS = {"perplexity": 1.1, "groq": 5.5, "google": 4.0}

# ---------------------------------------------------------------------------
# Summarization (Section 3.3)
# ---------------------------------------------------------------------------
EXTRACTIVE_METHODS = ["lexrank", "luhn", "lsa"]       # sumy
EXTRACTIVE_SENTENCES = 2

BART_MODEL = "facebook/bart-large-cnn"
BART_MAX_INPUT_TOKENS = 1024
BART_MAX_SUMMARY_LENGTH = 150
BART_MIN_SUMMARY_LENGTH = 30

# LLM-based summarizer: method name -> (provider, model ID).
LLM_SUMMARIZERS = {
    "gemini_summary": ("google", "gemini-3.8-flash"),     # Gemini
}
SUMMARY_TEMPERATURE = TEMPERATURE
SUMMARY_MAX_OUTPUT_TOKENS = MAX_OUTPUT_TOKENS

SUMMARY_METHODS = EXTRACTIVE_METHODS + ["bart"] + list(LLM_SUMMARIZERS)

SUMMARY_PROMPT = """You are summarizing several answers to one question. Produce a concise synthesis that preserves key information, states disagreements or uncertainty, and does not add unsupported facts. Do not choose a winner or claim correctness unless the source answers establish it.

Question:
{query}

Labeled model answers:
{answers}

Write the synthesis only."""

# ---------------------------------------------------------------------------
# Similarity metrics (Section 3.4)
# ---------------------------------------------------------------------------
METRICS = ["tfidf_cosine", "gensim_tfidf_bow_cosine", "sbert_cosine"]

# scikit-learn TfidfVectorizer settings. The vectorizer is fitted over all
# texts of one comparison type (e.g. all query-answer pairs).
TFIDF_PARAMS = {
    "max_features": 1000,
    "stop_words": "english",
    "ngram_range": (1, 2),
    "lowercase": True,
    "strip_accents": "unicode",
}

# Sentence-BERT model (run on CPU).
SBERT_MODEL = "all-MiniLM-L6-v2"
SBERT_DEVICE = "cpu"

# Comparison targets scored by score_results.py.
TARGETS = ["query_to_answer", "query_to_summary", "summary_to_source_block", "answer_to_answer"]

# ---------------------------------------------------------------------------
# Statistics (Section 3.5)
# ---------------------------------------------------------------------------
CONFIDENCE_LEVEL = 0.95
# Paired tests: paired t-test and Wilcoxon signed-rank; Holm adjustment is
# applied within each family (all pairs of providers or summary methods for
# one metric, one target and one category).
MULTIPLE_COMPARISON_CORRECTION = "holm"
