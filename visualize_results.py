"""Export per-query answer similarity matrices and descriptive study plots."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import config

PROVIDERS = ["google", "groq", "perplexity"]
DISPLAY = {"google": "Gemini", "groq": "Groq", "perplexity": "Perplexity"}
METRICS = config.METRICS


def _mean_ci(group: pd.DataFrame) -> tuple[float, float]:
    values = pd.to_numeric(group.score, errors="coerce").dropna().to_numpy(float)
    if len(values) < 2:
        return (float(np.mean(values)) if len(values) else np.nan, 0.0)
    return float(np.mean(values)), float(stats.t.ppf(.975, len(values) - 1) * stats.sem(values))


METRIC_NAMES = {"tfidf_cosine": "TF-IDF cosine", "gensim_tfidf_bow_cosine": "Gensim TF-IDF/BOW cosine",
                "sbert_cosine": "SBERT cosine"}


def _heatmap(matrix: pd.DataFrame, title: str, path: Path) -> None:
    """Annotated provider-by-provider heatmap, 3.9 x 3.3 in at 300 dpi (Fig. 2 layout)."""
    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(figsize=(3.9, 3.3), layout="constrained")
        data = matrix.to_numpy(float)
        im = ax.imshow(data, cmap="viridis", vmin=0, vmax=1)
        labels = [DISPLAY.get(str(x), str(x)) for x in matrix.columns]
        ax.set_xticks(range(len(labels)), labels=labels, rotation=25, ha="right")
        ax.set_yticks(range(len(labels)), labels=labels)
        ax.set_title(title, fontsize=9)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center",
                        color="white" if data[i, j] < .65 else "black")
        fig.colorbar(im, ax=ax)
        fig.savefig(path, dpi=300)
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
        # Treat "a__b" and "b__a" as the same unordered provider pair, so every
        # query contributes to the pair mean whatever order its answers came in.
        metric_pairs = pairs[pairs.metric.eq(metric)].copy()
        split = metric_pairs.model_id.str.split("__")
        metric_pairs["_left"] = [min(x[0], x[-1]) for x in split]
        metric_pairs["_right"] = [max(x[0], x[-1]) for x in split]
        mean_matrix = metric_pairs.groupby(["_left", "_right"]).score.mean()
        aggregate = pd.DataFrame(np.eye(len(PROVIDERS)), index=PROVIDERS, columns=PROVIDERS)
        for (left, right), value in mean_matrix.items():
            if left in PROVIDERS and right in PROVIDERS:
                aggregate.loc[left, right] = aggregate.loc[right, left] = value
        aggregate.index.name = "provider"
        aggregate.to_csv(out / f"mean_answer_similarity_matrix_{metric}.csv")
        _heatmap(aggregate, f"Mean answer similarity — {METRIC_NAMES.get(metric, metric)}", out / f"heatmap_{metric}.png")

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
        fig.savefig(out / "query_to_answer_similarity.png", dpi=300)
        plt.close(fig)

    # Category-wise query-to-answer SBERT similarity with 95% CIs (Fig. 3).
    sbert_q2a = q2a[q2a.metric.eq("sbert_cosine")] if not q2a.empty else q2a
    if not sbert_q2a.empty:
        categories = list(dict.fromkeys(sbert_q2a.category.dropna().astype(str)))
        x = np.arange(len(categories)); width = 0.26
        fig, ax = plt.subplots(figsize=(10, 5.4), layout="constrained")
        colors = ["#4666a5", "#d98236", "#4e9562"]
        for i, provider in enumerate(PROVIDERS):
            means, errors = [], []
            for category in categories:
                m, e = _mean_ci(sbert_q2a[sbert_q2a.provider.eq(provider) & sbert_q2a.category.eq(category)])
                means.append(m); errors.append(e)
            ax.bar(x + (i - 1) * width, means, width, yerr=errors, capsize=3,
                   label=DISPLAY[provider], color=colors[i])
        ax.set_xticks(x, [c.replace("_", " ") for c in categories], rotation=20, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean query-to-answer SBERT cosine (95% CI)")
        ax.set_title("Category-wise query-to-answer SBERT similarity")
        ax.legend()
        fig.savefig(out / "category_query_to_answer_sbert.png", dpi=300)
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
        fig.savefig(out / filename, dpi=300)
        plt.close(fig)

    print(f"Visualization outputs saved in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Heatmaps and bar charts from scores.csv (300 dpi).")
    parser.add_argument("scores_csv")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    export(args.scores_csv, args.output_dir)
