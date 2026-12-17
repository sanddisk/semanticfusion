"""Command-line runner for the full SemanticFusion pipeline.

Steps (each can be run on its own):
  answers    query every model in config.MODELS for every question
  summaries  summarize the combined answers with config.SUMMARY_METHODS
  score      TF-IDF cosine, Gensim TF-IDF/BOW cosine and SBERT cosine
  stats      descriptive statistics and paired tests (CSV)
  figures    heatmaps and bar charts

Examples:
  python run_pipeline.py --experiment-id my-run                 # all steps
  python run_pipeline.py --experiment-id my-run --steps score stats figures
  python run_pipeline.py --experiment-id my-run --pilot         # 1 query per category
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import config

STEPS = ["answers", "summaries", "score", "stats", "figures"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment-id", required=True, help="Name of the run folder under results/")
    parser.add_argument("--dataset", default=str(config.DATA_PATH))
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS)
    parser.add_argument("--summary-methods", nargs="+", choices=config.SUMMARY_METHODS,
                        default=config.SUMMARY_METHODS)
    parser.add_argument("--pilot", action="store_true", help="Use only the first query of each category")
    parser.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args()

    run_dir = config.RESULTS_DIR / args.experiment_id

    if "answers" in args.steps:
        from experiment_pipeline import run_experiment
        pilot_ids = None
        if args.pilot:
            data = pd.read_csv(args.dataset, dtype={"query_id": str})
            pilot_ids = data.groupby("category", sort=True).head(1).query_id.tolist()

        def progress(done, total, record):
            print(f"[answers] {done}/{total} {record['provider']} {record['query_id']} {record['status']}"
                  + (f" ({record['error']})" if record.get("error") else ""))

        run_dir = run_experiment(args.dataset, config.RESULTS_DIR, args.experiment_id,
                                 retry_failures=args.retry_failures,
                                 selected_query_ids=pilot_ids, on_progress=progress)

    if "summaries" in args.steps:
        from summary_pipeline import run_summaries

        def progress(done, total, record):
            print(f"[summaries] {done}/{total} {record['method']} {record['query_id']} {record['status']}")

        run_summaries(run_dir, args.summary_methods, retry_failures=args.retry_failures,
                      on_progress=progress)

    if "score" in args.steps:
        from score_results import score_file
        scored = score_file(str(run_dir / "responses.csv"), str(run_dir / "scores.csv"))
        print(f"[score] {len(scored)} rows -> {run_dir / 'scores.csv'}")

    if "stats" in args.steps:
        from stats_analysis import analyze_file
        desc, paired = analyze_file(str(run_dir / "scores.csv"), str(run_dir / "analysis"))
        print(f"[stats] {desc}\n[stats] {paired}")

    if "figures" in args.steps:
        from visualize_results import export
        export(run_dir / "scores.csv", run_dir / "analysis")
        print(f"[figures] saved in {Path(run_dir) / 'analysis'}")


if __name__ == "__main__":
    main()
