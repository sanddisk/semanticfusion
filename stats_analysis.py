"""Statistics over per-query scores.

Descriptive: n, mean, sample SD and t-based confidence interval
(config.CONFIDENCE_LEVEL, 95%). Paired: paired t-test, Wilcoxon signed-rank,
Holm adjustment of the Wilcoxon p-values within each family, and paired d.
Both tables are written to CSV.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import config


def descriptive(scores: pd.DataFrame, group_columns: list[str] | None = None) -> pd.DataFrame:
    group_columns = group_columns or ["category", "provider", "model_id", "metric", "target"]
    rows = []
    for keys, group in scores.groupby(group_columns, dropna=False):
        values = pd.to_numeric(group.score, errors="coerce").dropna().to_numpy(dtype=float)
        n = len(values)
        mean = float(np.mean(values)) if n else np.nan
        sd = float(np.std(values, ddof=1)) if n > 1 else np.nan
        sem = sd / np.sqrt(n) if n > 1 else np.nan
        margin = float(stats.t.ppf(0.5 + config.CONFIDENCE_LEVEL / 2, n - 1) * sem) if n > 1 else np.nan
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        rows.append({**dict(zip(group_columns, key_tuple)), "n": n, "mean": mean, "sd": sd,
                     "ci95_low": mean - margin if n > 1 else np.nan,
                     "ci95_high": mean + margin if n > 1 else np.nan})
    return pd.DataFrame(rows)


def paired_comparisons(scores: pd.DataFrame, *, metric: str, target: str,
                       model_column: str = "provider", category: str | None = None) -> pd.DataFrame:
    subset = scores[(scores.metric == metric) & (scores.target == target)]
    if category is not None:
        subset = subset[subset.category == category]
    wide = subset.pivot_table(index="query_id", columns=model_column, values="score", aggfunc="mean")
    names = list(wide.columns)
    rows = []
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            pair = wide[[left, right]].dropna()
            diff = pair[left].to_numpy() - pair[right].to_numpy()
            n = len(diff)
            if n < 2:
                continue
            t_result = stats.ttest_rel(pair[left], pair[right], nan_policy="omit")
            try:
                w_result = stats.wilcoxon(pair[left], pair[right], zero_method="wilcox", alternative="two-sided")
                w_p = float(w_result.pvalue)
            except ValueError:
                w_p = 1.0
            sd = float(np.std(diff, ddof=1))
            margin = float(stats.t.ppf(0.5 + config.CONFIDENCE_LEVEL / 2, n - 1) * sd / np.sqrt(n))
            rows.append({"category": category or "all", "metric": metric, "target": target, "left": left, "right": right, "n_pairs": n,
                         "mean_difference": float(np.mean(diff)),
                         "mean_difference_ci95_low": float(np.mean(diff)) - margin,
                         "mean_difference_ci95_high": float(np.mean(diff)) + margin,
                         "paired_dz": float(np.mean(diff) / sd) if sd else np.nan,
                         "paired_t_p": float(t_result.pvalue), "wilcoxon_p": w_p})
    out = pd.DataFrame(rows)
    if not out.empty:
        # Holm step-down adjustment within this requested family.
        order = np.argsort(out.wilcoxon_p.to_numpy())
        raw = out.wilcoxon_p.to_numpy()
        adjusted = np.empty(len(raw)); running = 0.0; m = len(raw)
        for rank, idx in enumerate(order):
            running = max(running, min(1.0, (m - rank) * raw[idx]))
            adjusted[idx] = running
        out["wilcoxon_p_holm"] = adjusted
    return out


def analyze_file(input_csv: str, output_dir: str) -> tuple[str, str]:
    scores = pd.read_csv(input_csv)
    required = {"query_id", "provider", "model_id", "metric", "target", "score"}
    missing = required - set(scores.columns)
    if missing:
        raise ValueError(f"Score file is missing columns: {sorted(missing)}")
    from pathlib import Path
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    desc = descriptive(scores); desc_path = out / "descriptive_statistics.csv"; desc.to_csv(desc_path, index=False)
    comparisons = []
    for metric in scores.metric.dropna().unique():
        for target in scores.target.dropna().unique():
            for category in [None, *scores.category.dropna().unique()]:
                comparisons.append(paired_comparisons(scores, metric=metric, target=target, category=category))
            # Summary alternatives share provider="summary"; compare them by
            # their method id so the paired per-query tests are not omitted.
            if target in {"query_to_summary", "summary_to_source_block"}:
                for category in [None, *scores.category.dropna().unique()]:
                    comparisons.append(paired_comparisons(
                        scores, metric=metric, target=target,
                        model_column="model_id", category=category))
    paired = pd.concat([x for x in comparisons if not x.empty], ignore_index=True) if any(not x.empty for x in comparisons) else pd.DataFrame()
    paired_path = out / "paired_comparisons.csv"; paired.to_csv(paired_path, index=False)
    return str(desc_path), str(paired_path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Descriptive statistics and paired tests from scores.csv.")
    parser.add_argument("scores_csv")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    desc_path, paired_path = analyze_file(args.scores_csv, args.output_dir)
    print(f"Saved {desc_path}\nSaved {paired_path}")
