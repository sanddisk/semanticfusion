# SemanticFusion

Multi-LLM question answering, summarization and semantic evaluation.

SemanticFusion sends each question to several large language models (Google Gemini, Groq and Perplexity), combines their answers, summarizes them with several methods, and measures how similar the answers and summaries are to the question and to each other.

## Features

- **Multi-model answering:** the same question and settings for Gemini, Groq and Perplexity
- **Summarization:** LexRank, Luhn and LSA (extractive), BART (abstractive) and a Gemini LLM summary
- **Similarity metrics:** TF-IDF cosine, cosine over Gensim TF-IDF bag-of-words vectors, and Sentence-BERT cosine (`all-MiniLM-L6-v2`)
- **LLM-judge baselines:** G-Eval-style 1 to 5 rubric scoring and blinded pairwise comparison
- **Statistics:** means with 95% confidence intervals, paired t-tests, Wilcoxon signed-rank tests with Holm correction
- **Resumable runs:** every response is saved as it arrives, so an interrupted run can continue where it stopped
- **Interactive dashboard:** ask a single question and compare the answers, summaries and similarity heatmaps

## Project structure

```
├── experiment_app.py        # Streamlit batch experiment runner (main entry point)
├── api_clients.py           # HTTP clients for Gemini, Groq and Perplexity
├── experiment_pipeline.py   # Runs every query against every selected model
├── summary_pipeline.py      # LexRank, Luhn, LSA, BART and Gemini summaries
├── score_results.py         # Similarity scoring
├── stats_analysis.py        # Descriptive statistics and paired tests
├── judge_baselines.py       # LLM-judge rubric and pairwise comparisons
├── visualize_results.py     # Heatmaps and charts
├── app.py                   # Interactive single-question dashboard
├── pages/                   # Adds the dashboard as a page of the runner
├── apis/                    # Provider wrappers used by the dashboard
├── summarizers/             # Extractive, abstractive and LLM summarizers
├── utils/                   # Similarity and helper functions
├── semanticfusion_query_dataset_3_columns.csv   # Query dataset
├── .streamlit/
│   └── secrets.toml.example # Template for your API keys
└── requirements.txt
```

## Setup

1. Clone the repository and install the dependencies (Python 3.10 or later):

   ```bash
   git clone <your-repo-url>
   cd <repo-folder>
   python -m venv venv
   venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Add your API keys. Copy the template and fill in your own keys:

   ```bash
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml     # Windows: copy .streamlit\secrets.toml.example .streamlit\secrets.toml
   ```

   You can also set them as environment variables: `GEMINI_API_KEY`, `GROQ_API_KEY`, `PERPLEXITY_API_KEY`, and `HF_TOKEN` (dashboard only). `secrets.toml` is ignored by git, so your keys stay on your computer.

## Usage

Start the experiment runner:

```bash
streamlit run experiment_app.py
```

1. The app loads `semanticfusion_query_dataset_3_columns.csv` by default. You can upload any CSV with the columns `query_id`, `category` and `query_text`.
2. Choose the models and settings, then press **Start / resume experiment**. Leave "Pilot first" ticked to test with one query per category before a full run.
3. Run the summaries, the LLM-judge baselines, scoring and statistics from the sections below.
4. Results are saved in `results/<experiment_id>/`.

To make charts from a scored run:

```bash
python visualize_results.py results/<experiment_id>/scores.csv results/<experiment_id>/analysis
```

The interactive dashboard is available as the **Legacy Interactive Dashboard** page of the runner, or on its own with `streamlit run app.py`.

## Dataset

`semanticfusion_query_dataset_3_columns.csv` contains 210 questions, 30 in each of seven categories: factoid, conversational/open-ended, analytical/quantitative reasoning, medical, legal, environmental, and technical/AI.

## Notes

- API calls are billed by each provider.
- Similarity scores measure lexical or embedding overlap. They do not prove that an answer is factually correct.
- LLM-judge scores are automated and are not a substitute for human evaluation.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
