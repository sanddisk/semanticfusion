"""Export per-query answer similarity matrices and descriptive study plots."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

PROVIDERS = ["google", "groq", "perplexity"]
DISPLAY = {"google": "Gemini", "groq": "Groq", "perplexity": "Perplexity"}
METRICS = ["tfidf_cosine", "gensim_tfidf_bow_cosine", "sbert_cosine"]


def _mean_ci(group: pd.DataFrame) -> tuple[float, float]:
    values = pd.to_numeric(group.score, errors="coerce").dropna().to_numpy(float)
    if len(values) < 2:
        return (float(np.mean(values)) if len(values) else np.nan, 0.0)
    return float(np.mean(values)), float(stats.t.ppf(.975, len(values) - 1) * stats.sem(values))


def _heatmap(matrix: pd.DataFrame, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5), layout="constrained")
    data = matrix.to_numpy(float)
    im = ax.imshow(data, cmap="viridis", vmin=0, vmax=1)
    labels = [DISPLAY.get(str(x), str(x)) for x in matrix.columns]
    ax.set_xticks(range(len(labels)), labels=labels, rotation=25, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_title(title)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center", color="white" if data[i, j] < .65 else "black")
    fig.colorbar(im, ax=ax, label="Cosine similarity")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def export(scores_csv: str | Path, output_dir: str | Path) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(scores_csv)
    run_dir = Path(scores_csv).parent

    # Reconstruct the symmetric 3x3 output-by-output matrix for every query.
    pairs = scores[scores.target.eq("answer_to_answer")].copy()
    matrix_rows = []
    for (query_id, metric), group in pairs.groupby(["query_id", "metric"], sort=True):
        matrix = pd.DataFrame(np.eye(len(PROVIDERS)), index=PROVIDERS, columns=PROVIDERS)
        for _, row in group.iterrows():
            left, _, right = str(row.model_id).partition("__")
            if left in PROVIDERS and right in PROVIDERS and pd.notna(row.score):
                matrix.loc[left, right] = matrix.loc[right, left] = float(row.score)
        for left in PROVIDERS:
            for right in PROVIDERS:
                matrix_rows.append({"query_id": query_id, "metric": metric,
                                    "left_provider": left, "right_provider": right,
                                    "score": matrix.loc[left, right]})
    pd.DataFrame(matrix_rows).to_csv(out / "answer_similarity_matrices_per_query.csv", index=False)

    # Aggregate and plot once per metric, outside the per-query reconstruction.
    for metric in METRICS:
        mean_matrix = (pairs[pairs.metric.eq(metric)]
                       .assign(_left=lambda d: d.model_id.str.split("__").str[0],
                               _right=lambda d: d.model_id.str.split("__").str[-1])
                       .groupby(["_left", "_right"]).score.mean())
        aggregate = pd.DataFrame(np.eye(len(PROVIDERS)), index=PROVIDERS, columns=PROVIDERS)
        for (left, right), value in mean_matrix.items():
            if left in PROVIDERS and right in PROVIDERS:
                aggregate.loc[left, right] = aggregate.loc[right, left] = value
        aggregate.index.name = "provider"
        aggregate.to_csv(out / f"mean_answer_similarity_matrix_{metric}.csv")
        _heatmap(aggregate, f"Mean answer similarity — {metric}", out / f"heatmap_{metric}.png")

    # Query-to-answer similarity is a descriptive association, not correctness.
    q2a = scores[scores.target.eq("query_to_answer")]
    if not q2a.empty:
        fig, axes = plt.subplots(1, len(METRICS), figsize=(14, 4.8), sharey=True, layout="constrained")
        for ax, metric in zip(axes, METRICS):
            block = q2a[q2a.metric.eq(metric)]
            means, errors = [], []
            for provider in PROVIDERS:
                m, e = _mean_ci(block[block.provider.eq(provider)])
                means.append(m); errors.append(e)
            ax.bar([DISPLAY[p] for p in PROVIDERS], means, yerr=errors, capsize=4, color=["#4666a5", "#d98236", "#4e9562"])
            ax.set_title(metric.replace("_", " "))
            ax.set_ylim(0, 1)
            ax.tick_params(axis="x", rotation=25)
        axes[0].set_ylabel("Mean query-to-answer cosine similarity (95% CI)")
        fig.suptitle("Answer similarity to query — descriptive, not an accuracy score")
        fig.savefig(out / "query_to_answer_similarity.png", dpi=180)
        plt.close(fig)

    # Compare summary methods against their questions and source blocks.
    for target, filename, title in [
        ("query_to_summary", "query_to_summary_by_method.png", "Summary similarity to query"),
        ("summary_to_source_block", "summary_to_source_similarity_by_method.png", "Summary similarity to source answer block"),
    ]:
        block = scores[scores.target.eq(target)]
        if block.empty:
            continue
        methods = sorted(block.model_id.dropna().unique())
        fig, axes = plt.subplots(1, len(METRICS), figsize=(max(12, len(methods) * 1.2), 5), sharey=True, layout="constrained")
        for ax, metric in zip(axes, METRICS):
            metric_block = block[block.metric.eq(metric)]
            means, errors = [], []
            for method in methods:
                m, e = _mean_ci(metric_block[metric_block.model_id.eq(method)])
                means.append(m); errors.append(e)
            ax.bar(range(len(methods)), means, yerr=errors, capsize=3, color="#567ca8")
            ax.set_xticks(range(len(methods)), methods, rotation=40, ha="right")
            ax.set_ylim(0, 1)
            ax.set_title(metric.replace("_", " "))
        axes[0].set_ylabel("Mean cosine similarity (95% CI)")
        fig.suptitle(title + " — descriptive, not an accuracy score")
        fig.savefig(out / filename, dpi=180)
        plt.close(fig)

    # Plots for the automated LLM-judge baselines, when present.
    geval_path = run_dir / "geval_scores.csv"
    if geval_path.exists():
        pilot = pd.read_csv(geval_path)
        fig, ax = plt.subplots(figsize=(6.5, 4.8), layout="constrained")
        means, errors = [], []
        for provider in PROVIDERS:
            mean, error = _mean_ci(pilot[pilot.provider.eq(provider)])
            means.append(mean); errors.append(error)
        ax.bar([DISPLAY[p] for p in PROVIDERS], means, yerr=errors, capsize=4,
               color=["#4666a5", "#d98236", "#4e9562"])
        ax.set_ylim(0, 5.5)
        ax.set_ylabel("Mean automated rubric score (1–5), 95% CI")
        ax.set_title("LLM-judge rubric scores (automated, not human validation)")
        fig.savefig(out / "geval_scores.png", dpi=180)
        plt.close(fig)

    pairwise_path = run_dir / "pairwise_summary.csv"
    if pairwise_path.exists():
        pairwise = (pd.read_csv(pairwise_path)
                    .groupby(["left_provider", "right_provider"], as_index=False)[["left_wins", "right_wins", "ties"]].sum())
        labels = [f"{DISPLAY.get(r.left_provider, r.left_provider)} vs {DISPLAY.get(r.right_provider, r.right_provider)}"
                  for r in pairwise.itertuples()]
        x = np.arange(len(pairwise)); width = .24
        fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
        ax.bar(x - width, pairwise.left_wins, width, label="Left model wins", color="#4666a5")
        ax.bar(x, pairwise.right_wins, width, label="Right model wins", color="#d98236")
        ax.bar(x + width, pairwise.ties, width, label="Ties", color="#8b8b8b")
        ax.set_xticks(x, labels, rotation=20, ha="right")
        ax.set_ylabel("Wins across judged queries")
        ax.set_title("Randomized pairwise LLM judge — descriptive counts")
        ax.legend()
        fig.savefig(out / "pairwise_wins.png", dpi=180)
        plt.close(fig)

    print(f"Visualization outputs saved in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scores_csv")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    export(args.scores_csv, args.output_dir)
