"""Streamlit front end for the SemanticFusion batch experiment workflow."""
from __future__ import annotations

from pathlib import Path
import streamlit as st

from experiment_pipeline import run_experiment
from score_results import score_file
from summary_pipeline import run_summaries
from judge_baselines import run_judges, summarize_pairwise, export_geval_scores
from stats_analysis import analyze_file

ROOT = Path(__file__).parent
OUTPUT_ROOT = ROOT / "results"

st.set_page_config(page_title="SemanticFusion Experiment Runner", layout="wide")
st.title("SemanticFusion — Experiment Runner")
st.warning("No API request occurs until you start a run. The 7-query pilot can make up to 70 calls when summaries and both judge baselines are selected. API providers receive the generic query prompts; provider charges may apply.")
st.info("Optional reference metrics (ROUGE, BLEU, BERTScore) are available when your CSV includes reviewed answers in a `gold_reference` column. Blank references are never generated or treated as ground truth.")

uploaded = st.file_uploader("Study query CSV", type="csv")
# Default dataset shipped with the repository.
default_data = ROOT / "semanticfusion_query_dataset_3_columns.csv"
if uploaded:
    import pandas as pd
    df = pd.read_csv(uploaded)
    st.dataframe(df.head(10), use_container_width=True)
    dataset_path = OUTPUT_ROOT / "_uploaded_dataset.csv"
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.write_bytes(uploaded.getvalue())
elif default_data.exists():
    dataset_path = default_data
    st.info(f"Using prepared dataset: {default_data.name}")
else:
    dataset_path = None

st.subheader("Provider and model configuration")
cols = st.columns(3)
providers = [
    ("google", "gemini-3.8-flash", "GEMINI_API_KEY"),
    ("groq", "openai/gpt-oss-120b", "GROQ_API_KEY"),
    ("perplexity", "perplexity/sonar", "PERPLEXITY_API_KEY"),
]
models = []
for col, (provider, default_model, key_name) in zip(cols, providers):
    with col:
        enabled = st.checkbox(f"Enable {provider.title()}", value=True)
        model_id = st.text_input(f"{provider.title()} model ID", value=default_model)
        st.caption(f"Credential needed in environment: `{key_name}`")
        if enabled:
            models.append({"provider": provider, "model_id": model_id.strip()})

experiment_id = st.text_input("Experiment ID", value="run-1")
pilot_only = st.checkbox("Pilot first: one query from each category (21 provider calls)", value=True)
temperature = st.number_input("Temperature", min_value=0.0, max_value=2.0, value=0.2, step=0.1)
st.caption("No output-token limit is applied; each provider uses its model's own maximum output length.")
web_search = st.checkbox("Enable Perplexity web search", value=True)
retry_failures = st.checkbox("Retry previously failed records in this run")

if st.button("Start / resume experiment", type="primary", disabled=(dataset_path is None or not models)):
    progress = st.progress(0.0)
    status = st.empty()
    def on_progress(done, total, record):
        progress.progress(min(done / max(total, 1), 1.0))
        status.write(f"{done}/{total}: {record['provider']} / {record['query_id']} — {record['status']}")
    try:
        if pilot_only:
            import pandas as pd
            source_df = pd.read_csv(dataset_path, dtype={"query_id": str})
            pilot_ids = source_df.groupby("category", sort=True).head(1).query_id.tolist()
        else:
            pilot_ids = None
        run_dir = run_experiment(dataset_path, OUTPUT_ROOT, experiment_id.strip(), models,
                                 temperature=temperature, max_output_tokens=None,
                                 perplexity_web_search=web_search, retry_failures=retry_failures,
                                 selected_query_ids=pilot_ids,
                                 on_progress=on_progress)
        # Preserve exact input beside records for later offline scoring.
        import shutil
        target = run_dir / "dataset.csv"
        if Path(dataset_path).resolve() != target.resolve():
            shutil.copyfile(dataset_path, target)
        st.success(f"Run records saved in {run_dir}")
    except Exception as exc:
        st.error(f"Run could not start or resume: {type(exc).__name__}: {exc}")

run_dirs = sorted([p for p in OUTPUT_ROOT.iterdir() if p.is_dir() and (p / "responses.csv").exists()], reverse=True) if OUTPUT_ROOT.exists() else []
selected = st.selectbox("Run folder for summaries/scoring", run_dirs, format_func=lambda p: p.name) if run_dirs else None

st.subheader("Summary ablations")
st.caption("Each selected summarizer receives the same labeled concatenation of successful answers for a query. This is a one-method-at-a-time comparison; it does not claim a causal gain from dropping a component.")
summary_methods = []
summary_cols = st.columns(5)
for col, method, label, default in zip(summary_cols, ["lexrank", "luhn", "lsa", "bart", "gemini_summary"],
                                      ["LexRank (local)", "Luhn (local)", "LSA (local)",
                                       "BART (cached local model; CPU)", "Gemini LLM summary"],
                                      [True, True, True, True, True]):
    with col:
        if st.checkbox(label, value=default, key=f"summary_{method}"):
            summary_methods.append(method)
if selected and st.button("Run / resume selected summaries", disabled=not summary_methods):
    progress = st.progress(0.0)
    status = st.empty()
    def summary_progress(done, total, record):
        progress.progress(min(done / max(total, 1), 1.0))
        status.write(f"{done}/{total}: {record['method']} / {record['query_id']} — {record['status']}")
    try:
        result_path = run_summaries(selected, summary_methods, retry_failures=retry_failures,
                                    on_progress=summary_progress)
        st.success(f"Summary alternatives and errors saved in {result_path.name}")
    except Exception as exc:
        st.error(f"Summary run failed: {type(exc).__name__}: {exc}")

st.subheader("Automated LLM-judge baselines")
st.caption("G-Eval-style rubric scores each response. MT-Bench-style judging compares each model pair with randomized A/B order. These use an LLM judge, not human/expert ratings, and are not external fact checks.")
judge_provider = st.selectbox("Judge provider", ["google", "groq", "perplexity"], index=0)
judge_model = st.text_input("Judge model ID", value={"google": "gemini-3.8-flash", "groq": "openai/gpt-oss-120b", "perplexity": "perplexity/sonar"}[judge_provider])
if selected:
    judge_geval = st.checkbox("Run G-Eval-style ratings (one judge call per successful answer)", value=True)
    judge_pairwise = st.checkbox("Run pairwise judge comparisons (one call per model pair/query)", value=True)
    st.warning("If the judge is also one of the evaluated models, judge self-bias is possible. Record the judge identity and interpret these as exploratory automated baselines.")
    if st.button("Run / resume selected judge baselines", disabled=not (judge_geval or judge_pairwise)):
        progress = st.progress(0.0); status = st.empty()
        def judge_progress(done, total, record):
            progress.progress(min(done / max(total, 1), 1.0))
            status.write(f"{done}/{total}: {record.get('query_id')} — {record['status']}")
        try:
            gp, pp = run_judges(selected, judge_provider=judge_provider, judge_model=judge_model,
                                run_geval=judge_geval, run_pairwise=judge_pairwise,
                                retry_failures=retry_failures, on_progress=judge_progress)
            st.success(f"Judge records saved: {gp.name} and {pp.name}")
            if gp.exists() and gp.stat().st_size:
                geval_scores = export_geval_scores(gp, selected / "geval_scores.csv")
                if not geval_scores.empty:
                    analyze_file(str(selected / "geval_scores.csv"), str(selected / "geval_analysis"))
                    st.caption("G-Eval descriptive and paired analysis saved. Scores represent the selected judge's rubric, not verified correctness.")
            if pp.exists() and pp.stat().st_size:
                pair_summary = summarize_pairwise(pp, selected / "pairwise_summary.csv")
                st.dataframe(pair_summary, use_container_width=True)
        except Exception as exc:
            st.error(f"Judge baseline failed: {type(exc).__name__}: {exc}")

st.subheader("Offline scoring and analysis")
score_metrics = st.multiselect("Offline metrics (no provider calls)",
                               ["tfidf_cosine", "gensim_tfidf_bow_cosine", "sbert_cosine"],
                               default=["tfidf_cosine", "gensim_tfidf_bow_cosine", "sbert_cosine"])
reference_metrics = st.multiselect("Optional gold-reference metrics (requires reviewed `gold_reference` answers)",
                                   ["rouge", "bleu", "bertscore"], default=[])
if selected and st.button("Score successful answers"):
    try:
        score_path = selected / "scores.csv"
        scored = score_file(str(selected / "responses.csv"), str(score_path),
                            include_tfidf="tfidf_cosine" in score_metrics,
                            include_gensim="gensim_tfidf_bow_cosine" in score_metrics,
                            include_sbert="sbert_cosine" in score_metrics,
                            reference_metrics=reference_metrics)
        st.success(f"Saved {len(scored)} metric records to {score_path.name}")
    except Exception as exc:
        st.error(f"Scoring failed: {type(exc).__name__}: {exc}")
if selected and (selected / "scores.csv").exists() and st.button("Calculate descriptive and paired statistics"):
    try:
        desc, paired = analyze_file(str(selected / "scores.csv"), str(selected / "analysis"))
        st.success("Analysis files saved.")
        st.download_button("Download descriptive statistics", Path(desc).read_bytes(), file_name=Path(desc).name)
        st.download_button("Download paired comparisons", Path(paired).read_bytes(), file_name=Path(paired).name)
    except Exception as exc:
        st.error(f"Analysis failed: {type(exc).__name__}: {exc}")
